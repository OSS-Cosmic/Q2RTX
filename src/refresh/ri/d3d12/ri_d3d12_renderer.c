#include "d3d12/ri_d3d12.h"

#if DEVICE_IMPL_D3D12

// D3D12 halves of RIQueue::submit and of the RICmd copy / clear / dynamic-
// rendering commands. In Soma these bodies sit inline in the
// #if (DEVICE_IMPL_D3D12) blocks of RIRenderer.cpp; ri_renderer.c keeps the
// branch and calls in here for the long ones (declared in ri_d3d12.h).

#include "ri_command.h"
#include "ri_command_ring_buffer.h"
#include "ri_device.h"
#include "ri_format.h"
#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_texture.h"
#include "ri_texture_view.h"
#include "ri_timeline.h"

#include <limits.h>
#include <stdlib.h>

// The lambda `fillOps` of the original. `*heap` is the heap fallback for more
// than `stackCount` ops; the caller frees it.
static const struct RID3D12FenceOp *
ri_d3d12_fillOps(const struct RITimelineOp *src, uint32_t count,
                 struct RID3D12FenceOp *stack, uint32_t stackCount,
                 struct RID3D12FenceOp **heap) {
  struct RID3D12FenceOp *w = stack;
  if (count > stackCount) {
    *heap = (struct RID3D12FenceOp *)calloc(count, sizeof(**heap));
    w = *heap;
  }
  for (uint32_t i = 0; i < count; ++i) {
    w[i].fence = src[i].timeline ? src[i].timeline->d3d12.fence : NULL;
    w[i].value = src[i].value;
  }
  return w;
}

enum RIResult_e RID3D12_QueueSubmitRI(struct RIDevice *device,
                                      struct RIQueue *queue,
                                      const struct RISubmitDesc *desc) {
  // Marshal RICmd/RITimelineOp arrays into raw DX12 pointers on the stack
  // for small counts; heap-fallback otherwise.
  ID3D12CommandList *stackLists[16];
  struct RID3D12FenceOp stackWaits[8];
  struct RID3D12FenceOp stackSignals[8];

  ID3D12CommandList **heapLists = NULL;
  struct RID3D12FenceOp *heapWaits = NULL;
  struct RID3D12FenceOp *heapSignals = NULL;

  ID3D12CommandList **lists = stackLists;

  if (desc->cmdCount > (sizeof(stackLists) / sizeof(stackLists[0]))) {
    heapLists = (ID3D12CommandList **)calloc(desc->cmdCount, sizeof(*heapLists));
    lists = heapLists;
  }
  for (uint32_t i = 0; i < desc->cmdCount; ++i)
    lists[i] = desc->cmds[i]
                   ? (ID3D12CommandList *)desc->cmds[i]->d3d12.cmdList
                   : NULL;

  const struct RID3D12FenceOp *waits = ri_d3d12_fillOps(
      desc->waits, desc->waitCount, stackWaits, 8, &heapWaits);
  const struct RID3D12FenceOp *signals = ri_d3d12_fillOps(
      desc->signals, desc->signalCount, stackSignals, 8, &heapSignals);

  struct RID3D12SubmitDesc dxDesc = {0};
  dxDesc.lists = (ID3D12CommandList *const *)lists;
  dxDesc.listCount = desc->cmdCount;
  dxDesc.waits = waits;
  dxDesc.waitCount = desc->waitCount;
  dxDesc.signals = signals;
  dxDesc.signalCount = desc->signalCount;
  dxDesc.completionFence = NULL;
  dxDesc.completionValue = 0;
  uint64_t stampedValue = 0;
  if (desc->completion) {
    // Reserve a fresh monotonic value on the queue's fence for this submit.
    stampedValue = ++queue->d3d12.nextFenceValue;
    dxDesc.completionFence = queue->d3d12.fence;
    dxDesc.completionValue = stampedValue;
  }
  enum RIResult_e rc = RID3D12_QueueSubmit(device, queue, &dxDesc);
  if (rc == RI_SUCCESS && desc->completion) {
    // Keep the queue fence/value write strictly post-submit: an unsuccessful
    // submit must leave an acquired or previously completed pool token
    // unchanged. The ring-side element points at the pool's aggregate token;
    // acquired elements only carry a view of that token.
    desc->completion->d3d12.fence = queue->d3d12.fence;
    desc->completion->d3d12.value = stampedValue;
    if (desc->completion->d3d12.backingFence)
      *desc->completion->d3d12.backingFence = queue->d3d12.fence;
    if (desc->completion->d3d12.backingValue)
      *desc->completion->d3d12.backingValue = stampedValue;
  }
  free(heapLists);
  free(heapWaits);
  free(heapSignals);
  return rc;
}

// The lambdas `reject`, `mipExtent`, `regionFits` and `alignedOrEdge` of the
// original copyImage.
static void ri_d3d12_rejectCopyImage(const char *reason) {
  RI_Warning("Graphics", false, "RI D3D12: copyImage rejected: %s", reason);
}

struct RID3D12CopyExtent {
  uint64_t width, height, depth;
};

static struct RID3D12CopyExtent
ri_d3d12_mipExtent(const D3D12_RESOURCE_DESC *resourceDesc, uint32_t mip) {
  struct RID3D12CopyExtent extent = {
      resourceDesc->Width, resourceDesc->Height,
      resourceDesc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
          ? resourceDesc->DepthOrArraySize
          : 1u};
  for (uint32_t i = 0; i < mip; ++i) {
    extent.width = extent.width > 1 ? extent.width / 2 : 1;
    extent.height = extent.height > 1 ? extent.height / 2 : 1;
    extent.depth = extent.depth > 1 ? extent.depth / 2 : 1;
  }
  return extent;
}

static bool ri_d3d12_regionFits(int32_t x, int32_t y, int32_t z, uint32_t width,
                                uint32_t height, uint32_t depth,
                                const struct RID3D12CopyExtent *extent) {
  return (uint64_t)(x) + (uint64_t)(width) <= extent->width &&
         (uint64_t)(y) + (uint64_t)(height) <= extent->height &&
         (uint64_t)(z) + (uint64_t)(depth) <= extent->depth;
}

static bool ri_d3d12_alignedOrEdge(int32_t start, uint64_t end,
                                   uint64_t resourceExtent) {
  return ((uint32_t)(start) % 4u == 0) &&
         (end % 4u == 0 || end == resourceExtent);
}

void RID3D12_CmdCopyBufferToTexture(struct RICmd *self, struct RIDevice *device,
                                    struct RIBuffer *src, struct RITexture *dst,
                                    const struct RIBufferTextureCopyDesc *desc) {
  RI_Assert(self->d3d12.cmdList && src && dst && src->d3d12.resource &&
         dst->d3d12.resource);

  uint32_t rowPitch = desc->bytesPerRow;
  if (rowPitch == 0) {
    uint32_t riFormat = RI_FORMAT_UNKNOWN;
    switch ((DXGI_FORMAT)(dst->d3d12.format)) {
    case DXGI_FORMAT_B8G8R8A8_UNORM:
      riFormat = RI_FORMAT_BGRA8_UNORM;
      break;
    case DXGI_FORMAT_R8G8B8A8_UNORM:
      riFormat = RI_FORMAT_RGBA8_UNORM;
      break;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
      riFormat = RI_FORMAT_RGBA16_SFLOAT;
      break;
    case DXGI_FORMAT_R32_FLOAT:
      riFormat = RI_FORMAT_R32_SFLOAT;
      break;
    case DXGI_FORMAT_R8_UNORM:
      riFormat = RI_FORMAT_R8_UNORM;
      break;
    case DXGI_FORMAT_D32_FLOAT:
      riFormat = RI_FORMAT_D32_SFLOAT;
      break;
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
      riFormat = RI_FORMAT_D24_UNORM_S8_UINT;
      break;
    default:
      break;
    }
    const struct RIFormatProps *props = GetRIFormatProps(riFormat);
    const uint32_t rowLength = desc->bufferRowLength ? desc->bufferRowLength
                                                     : desc->width;
    rowPitch = RIFormatBlockCount(rowLength, props->blockWidth) *
               props->stride;
  }
  // These were asserts, which NDEBUG removes from the Release build that
  // ships -- so a misaligned footprint produced a silently wrong copy
  // (garbage texels) in exactly the configuration nobody could diagnose.
  // D3D12 requires the placed-footprint row pitch to be a multiple of 256
  // and the buffer offset a multiple of 512; skipping the copy leaves the
  // destination untouched, which is both visible and reportable.
  if (rowPitch == 0 ||
      rowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0) {
    RI_Warning("Graphics", false, "RI D3D12: copyBufferToTexture rejected: row pitch %u is "
                 "zero or not a multiple of %u",
                 rowPitch, (unsigned)(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    return;
  }
  if (desc->bufferOffset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0) {
    RI_Warning("Graphics", false, "RI D3D12: copyBufferToTexture rejected: buffer offset "
                 "%llu is not a multiple of %u",
                 (unsigned long long)desc->bufferOffset,
                 (unsigned)(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
    return;
  }

  D3D12_TEXTURE_COPY_LOCATION srcLoc = {0};
  srcLoc.pResource = src->d3d12.resource;
  srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  srcLoc.PlacedFootprint.Offset = desc->bufferOffset;
  srcLoc.PlacedFootprint.Footprint.Format =
      (DXGI_FORMAT)(dst->d3d12.format);
  srcLoc.PlacedFootprint.Footprint.Width = desc->width;
  srcLoc.PlacedFootprint.Footprint.Height = desc->height;
  srcLoc.PlacedFootprint.Footprint.Depth = desc->depth;
  srcLoc.PlacedFootprint.Footprint.RowPitch = rowPitch;

  D3D12_TEXTURE_COPY_LOCATION dstLoc = {0};
  dstLoc.pResource = dst->d3d12.resource;
  dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  // D3D12CalcSubresource is provided by d3dx12.h, not by the Windows SDK's
  // d3d12.h included by this project. Plane 0 has this equivalent formula.
  dstLoc.SubresourceIndex = desc->mipLevel +
                            desc->arrayLayer * dst->d3d12.mipNum;
  ID3D12GraphicsCommandList_CopyTextureRegion(self->d3d12.cmdList, &dstLoc, (uint32_t)(desc->x),
                                   (uint32_t)(desc->y), (uint32_t)(desc->z),
                                   &srcLoc, NULL);
}

void RID3D12_CmdCopyTextureToBuffer(struct RICmd *self, struct RIDevice *device,
                                    struct RITexture *src, struct RIBuffer *dst,
                                    const struct RIBufferTextureCopyDesc *desc) {
  RI_Assert(self->d3d12.cmdList && src && dst && src->d3d12.resource &&
         dst->d3d12.resource);
  // Checked in Release as well, see copyBufferToTexture.
  if (desc->bytesPerRow == 0 ||
      desc->bytesPerRow % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0 ||
      desc->bufferOffset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0) {
    RI_Warning("Graphics", false, "RI D3D12: copyTextureToBuffer rejected: row pitch %u or "
                 "buffer offset %llu is not aligned",
                 desc->bytesPerRow, (unsigned long long)desc->bufferOffset);
    return;
  }

  D3D12_TEXTURE_COPY_LOCATION srcLoc = {0};
  srcLoc.pResource = src->d3d12.resource;
  srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  srcLoc.SubresourceIndex = desc->mipLevel +
                            desc->arrayLayer * src->d3d12.mipNum;

  D3D12_TEXTURE_COPY_LOCATION dstLoc = {0};
  dstLoc.pResource = dst->d3d12.resource;
  dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dstLoc.PlacedFootprint.Offset = desc->bufferOffset;
  dstLoc.PlacedFootprint.Footprint.Format =
      (DXGI_FORMAT)(src->d3d12.format);
  dstLoc.PlacedFootprint.Footprint.Width = desc->width;
  dstLoc.PlacedFootprint.Footprint.Height = desc->height;
  dstLoc.PlacedFootprint.Footprint.Depth = desc->depth;
  dstLoc.PlacedFootprint.Footprint.RowPitch = desc->bytesPerRow;

  D3D12_BOX box = {0};
  box.left = (uint32_t)(desc->x);
  box.top = (uint32_t)(desc->y);
  box.front = (uint32_t)(desc->z);
  box.right = box.left + desc->width;
  box.bottom = box.top + desc->height;
  box.back = box.front + desc->depth;
  ID3D12GraphicsCommandList_CopyTextureRegion(self->d3d12.cmdList, &dstLoc, 0, 0, 0, &srcLoc, &box);
}

void RID3D12_CmdCopyImage(struct RICmd *self, struct RIDevice *device,
                          struct RITexture *src, struct RITexture *dst,
                          const struct RIImageCopyDesc *desc) {
  (void)device;
  if (!self->d3d12.cmdList || !src || !dst || !src->d3d12.resource ||
      !dst->d3d12.resource) {
    ri_d3d12_rejectCopyImage("missing command list or texture resource");
    return;
  }

  D3D12_RESOURCE_DESC srcResourceDesc;
  D3D12_RESOURCE_DESC dstResourceDesc;
  ID3D12Resource_GetDesc(src->d3d12.resource, &srcResourceDesc);
  ID3D12Resource_GetDesc(dst->d3d12.resource, &dstResourceDesc);
  if (srcResourceDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
      srcResourceDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
    ri_d3d12_rejectCopyImage("only 2D and 3D texture resources are supported");
    return;
  }
  if (srcResourceDesc.Format == DXGI_FORMAT_UNKNOWN ||
      srcResourceDesc.Format != dstResourceDesc.Format ||
      src->d3d12.format != (uint32_t)(srcResourceDesc.Format) ||
      dst->d3d12.format != (uint32_t)(dstResourceDesc.Format)) {
    ri_d3d12_rejectCopyImage("source and destination formats are not identical or supported");
    return;
  }
  if (srcResourceDesc.Dimension != dstResourceDesc.Dimension ||
      src->d3d12.width != srcResourceDesc.Width ||
      dst->d3d12.width != dstResourceDesc.Width ||
      src->d3d12.height != srcResourceDesc.Height ||
      dst->d3d12.height != dstResourceDesc.Height) {
    ri_d3d12_rejectCopyImage("source and destination resource dimensions differ");
    return;
  }
  if (srcResourceDesc.SampleDesc.Count != 1 ||
      dstResourceDesc.SampleDesc.Count != 1 ||
      src->d3d12.sampleCount != srcResourceDesc.SampleDesc.Count ||
      dst->d3d12.sampleCount != dstResourceDesc.SampleDesc.Count) {
    ri_d3d12_rejectCopyImage("multisampled textures are unsupported");
    return;
  }

  const bool is3D = srcResourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  const uint32_t srcMipCount = srcResourceDesc.MipLevels;
  const uint32_t dstMipCount = dstResourceDesc.MipLevels;
  const uint32_t srcLayerCount = is3D ? 1u : srcResourceDesc.DepthOrArraySize;
  const uint32_t dstLayerCount = is3D ? 1u : dstResourceDesc.DepthOrArraySize;
  if (srcMipCount == 0 || dstMipCount == 0 ||
      src->d3d12.mipNum != srcMipCount || dst->d3d12.mipNum != dstMipCount ||
      (!is3D && (src->d3d12.layerNum != srcLayerCount ||
                 dst->d3d12.layerNum != dstLayerCount)) ||
      (is3D && (src->d3d12.depth != srcResourceDesc.DepthOrArraySize ||
                dst->d3d12.depth != dstResourceDesc.DepthOrArraySize))) {
    ri_d3d12_rejectCopyImage("texture metadata does not match the D3D12 resource descriptor");
    return;
  }
  if (srcMipCount == 0 || dstMipCount == 0 ||
      desc->srcMipLevel >= srcMipCount || desc->dstMipLevel >= dstMipCount ||
      desc->srcArrayLayer >= srcLayerCount ||
      desc->dstArrayLayer >= dstLayerCount ||
      (is3D && (desc->srcArrayLayer != 0 || desc->dstArrayLayer != 0))) {
    ri_d3d12_rejectCopyImage("mip or array layer is out of range");
    return;
  }
  if (desc->width == 0 || desc->height == 0 || desc->depth == 0 ||
      desc->srcX < 0 || desc->srcY < 0 || desc->srcZ < 0 || desc->dstX < 0 ||
      desc->dstY < 0 || desc->dstZ < 0) {
    ri_d3d12_rejectCopyImage("copy region has zero extent or negative coordinates");
    return;
  }

  const struct RID3D12CopyExtent srcExtent = ri_d3d12_mipExtent(&srcResourceDesc, desc->srcMipLevel);
  const struct RID3D12CopyExtent dstExtent = ri_d3d12_mipExtent(&dstResourceDesc, desc->dstMipLevel);
  if (!is3D && (desc->srcZ != 0 || desc->dstZ != 0 || desc->depth != 1)) {
    ri_d3d12_rejectCopyImage("array copies must address exactly one 2D slice");
    return;
  }
  if (!ri_d3d12_regionFits(desc->srcX, desc->srcY, desc->srcZ, desc->width, desc->height,
                  desc->depth, &srcExtent) ||
      !ri_d3d12_regionFits(desc->dstX, desc->dstY, desc->dstZ, desc->width, desc->height,
                  desc->depth, &dstExtent)) {
    ri_d3d12_rejectCopyImage("copy region is outside the selected mip bounds");
    return;
  }

  const uint64_t srcSubresource =
      (uint64_t)(desc->srcMipLevel) +
      (uint64_t)(is3D ? 0u : desc->srcArrayLayer) * srcMipCount;
  const uint64_t dstSubresource =
      (uint64_t)(desc->dstMipLevel) +
      (uint64_t)(is3D ? 0u : desc->dstArrayLayer) * dstMipCount;
  if (src->d3d12.resource == dst->d3d12.resource &&
      srcSubresource == dstSubresource) {
    ri_d3d12_rejectCopyImage("source and destination subresources must differ");
    return;
  }
  // RIImageCopyDesc is deliberately a single color-region contract. Plane
  // selection is not represented, so depth/stencil resources are rejected
  // instead of silently treating them as color or whole-subresource copies.
  if ((srcResourceDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 ||
      (dstResourceDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0) {
    ri_d3d12_rejectCopyImage("depth-stencil image copies are unsupported");
    return;
  }

  // BC boxes operate on 4x4 blocks. Starts must be block aligned; an
  // unaligned end is valid only when that end is the subresource edge.
  const uint64_t srcRight = (uint64_t)(desc->srcX) + desc->width;
  const uint64_t srcBottom = (uint64_t)(desc->srcY) + desc->height;
  const uint64_t dstRight = (uint64_t)(desc->dstX) + desc->width;
  const uint64_t dstBottom = (uint64_t)(desc->dstY) + desc->height;
  if (srcRight > UINT_MAX || srcBottom > UINT_MAX ||
      (uint64_t)(desc->srcZ) + desc->depth > UINT_MAX || dstRight > UINT_MAX ||
      dstBottom > UINT_MAX || (uint64_t)(desc->dstZ) + desc->depth > UINT_MAX) {
    ri_d3d12_rejectCopyImage("copy coordinates cannot be represented by D3D12");
    return;
  }
  if (srcSubresource > UINT_MAX || dstSubresource > UINT_MAX) {
    ri_d3d12_rejectCopyImage("subresource index cannot be represented by D3D12");
    return;
  }
  const bool isBC =
      srcResourceDesc.Format == DXGI_FORMAT_BC1_UNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC1_UNORM_SRGB ||
      srcResourceDesc.Format == DXGI_FORMAT_BC2_UNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC2_UNORM_SRGB ||
      srcResourceDesc.Format == DXGI_FORMAT_BC3_UNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC3_UNORM_SRGB ||
      srcResourceDesc.Format == DXGI_FORMAT_BC4_UNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC4_SNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC5_UNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC5_SNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC6H_UF16 ||
      srcResourceDesc.Format == DXGI_FORMAT_BC6H_SF16 ||
      srcResourceDesc.Format == DXGI_FORMAT_BC7_UNORM ||
      srcResourceDesc.Format == DXGI_FORMAT_BC7_UNORM_SRGB;
  if (isBC) {
    if (!ri_d3d12_alignedOrEdge(desc->srcX, srcRight, srcExtent.width) ||
        !ri_d3d12_alignedOrEdge(desc->srcY, srcBottom, srcExtent.height) ||
        !ri_d3d12_alignedOrEdge(desc->dstX, dstRight, dstExtent.width) ||
        !ri_d3d12_alignedOrEdge(desc->dstY, dstBottom, dstExtent.height)) {
      ri_d3d12_rejectCopyImage("BC copy coordinates and extents must be block aligned");
      return;
    }
  }

  D3D12_TEXTURE_COPY_LOCATION srcLoc = {0};
  srcLoc.pResource = src->d3d12.resource;
  srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  srcLoc.SubresourceIndex = (UINT)(srcSubresource);

  D3D12_TEXTURE_COPY_LOCATION dstLoc = {0};
  dstLoc.pResource = dst->d3d12.resource;
  dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  dstLoc.SubresourceIndex = (UINT)(dstSubresource);

  D3D12_BOX sourceBox = {(UINT)(desc->srcX),
                         (UINT)(desc->srcY),
                         (UINT)(desc->srcZ),
                         (UINT)(srcRight),
                         (UINT)(srcBottom),
                         (UINT)((uint64_t)(desc->srcZ) + desc->depth)};
  ID3D12GraphicsCommandList_CopyTextureRegion(self->d3d12.cmdList, &dstLoc, (UINT)(desc->dstX),
                                   (UINT)(desc->dstY),
                                   (UINT)(desc->dstZ), &srcLoc,
                                   &sourceBox);
}

void RID3D12_CmdClearStorageImage(struct RICmd *self, struct RIDevice *device,
                                  struct RITexture *image, const float color[4]) {
  if (!self->d3d12.cmdList || !device->d3d12.device || !image ||
      !image->d3d12.resource)
    return;
  // A simultaneous-access texture's layout is pinned to COMMON, and
  // ClearUnorderedAccessView* requires UNORDERED_ACCESS, so the two can never
  // be combined. Say so rather than letting the debug layer report it as an
  // incompatible layout far from the cause.
  if (image->d3d12.usage & RI_USAGE_SIMULTANEOUS_ACCESS) {
    RI_Error("Graphics", false, "D3D12 clearStorageImage: a RI_USAGE_SIMULTANEOUS_ACCESS "
               "texture cannot be UAV-cleared (its layout is pinned to "
               "COMMON); initialize it with a copy or a shader write");
    return;
  }
  if (!self->d3d12.uavClearCpuHeap || !self->d3d12.uavClearGpuHeap ||
      self->d3d12.uavClearCount >= RI_D3D12_UAV_CLEAR_DESCRIPTOR_CAPACITY) {
    RI_Error("Graphics", false, "D3D12 clearStorageImage: no UAV-clear descriptor slot "
               "available (%u used of %u)",
               self->d3d12.uavClearCount, RI_D3D12_UAV_CLEAR_DESCRIPTOR_CAPACITY);
    return;
  }
  // Full first-mip, first-layer clear, matching the Vulkan path's
  // subresource range of {COLOR, mip 0, 1 level, layer 0, 1 layer}.
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {0};
  uav.Format = (DXGI_FORMAT)(image->d3d12.format);
  if (image->d3d12.layerNum > 1) {
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    uav.Texture2DArray.MipSlice = 0;
    uav.Texture2DArray.FirstArraySlice = 0;
    uav.Texture2DArray.ArraySize = image->d3d12.layerNum;
  } else {
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    uav.Texture2D.MipSlice = 0;
  }

  // The same descriptor has to exist in both heaps: the API reads the clear
  // parameters through the CPU handle and addresses the resource through the
  // GPU one.
  const uint32_t slot = self->d3d12.uavClearCount++;
  const SIZE_T offset = (SIZE_T)slot * self->d3d12.uavClearDescriptorSize;
  D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = self->d3d12.uavClearCpuStart;
  cpuHandle.ptr += offset;
  D3D12_CPU_DESCRIPTOR_HANDLE gpuHeapCpuHandle =
      self->d3d12.uavClearGpuHeapCpuStart;
  gpuHeapCpuHandle.ptr += offset;
  D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle = self->d3d12.uavClearGpuStart;
  gpuHandle.ptr += (UINT64)offset;
  ID3D12Device_CreateUnorderedAccessView(device->d3d12.device, image->d3d12.resource,
                                                  NULL, &uav, cpuHandle);
  ID3D12Device_CreateUnorderedAccessView(device->d3d12.device, 
      image->d3d12.resource, NULL, &uav, gpuHeapCpuHandle);

  // ClearUnorderedAccessView* reads the GPU handle out of the *currently
  // bound* heap, so swap to the clear heap and put the caller's heaps back
  // afterwards. RID3D12_SetDescriptorHeaps invalidates descriptor-table root
  // arguments on a heap change, so the next dispatch rebinds its tables.
  ID3D12DescriptorHeap *previousResourceHeap = self->d3d12.boundResourceHeap;
  ID3D12DescriptorHeap *previousSamplerHeap = self->d3d12.boundSamplerHeap;
  RID3D12_SetDescriptorHeaps(self, self->d3d12.uavClearGpuHeap,
                             previousSamplerHeap);
  // An integer-format UAV must be cleared through the Uint entry point; the
  // float one is undefined on it. Every current caller clears a float format.
  const struct RIFormatProps *props = GetRIFormatProps(image->format);
  if (props && props->isInteger) {
    const UINT value[4] = {(UINT)(color[0]), (UINT)(color[1]), (UINT)(color[2]),
                           (UINT)(color[3])};
    ID3D12GraphicsCommandList_ClearUnorderedAccessViewUint(self->d3d12.cmdList, 
        gpuHandle, cpuHandle, image->d3d12.resource, value, 0, NULL);
  } else {
    ID3D12GraphicsCommandList_ClearUnorderedAccessViewFloat(self->d3d12.cmdList, 
        gpuHandle, cpuHandle, image->d3d12.resource, color, 0, NULL);
  }
  if (previousResourceHeap)
    RID3D12_SetDescriptorHeaps(self, previousResourceHeap,
                               previousSamplerHeap);
}

static bool ri_d3d12_attachmentRange(const struct RITextureView *view,
                                     D3D12_RESOURCE_DESC *resourceDesc,
                                     uint32_t *outMipCount, uint32_t *outLayerCount) {
  if (!view->d3d12.resource || view->d3d12.viewType < RI_VIEWTYPE_COLOR_ATTACHMENT ||
      view->d3d12.viewType > RI_VIEWTYPE_DEPTH_STENCIL_READONLY)
    return false;
  ID3D12Resource_GetDesc(view->d3d12.resource, resourceDesc);
  if (resourceDesc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
      view->d3d12.baseMip >= resourceDesc->MipLevels)
    return false;
  const uint32_t mipCount = view->d3d12.mipNum ? view->d3d12.mipNum : resourceDesc->MipLevels - view->d3d12.baseMip;
  if (!mipCount || mipCount != 1 || view->d3d12.baseMip + mipCount > resourceDesc->MipLevels)
    return false; // an attachment view is a single mip in D3D12
  *outMipCount = mipCount;
  const uint32_t resourceLayers = resourceDesc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                       ? (((uint32_t)(resourceDesc->DepthOrArraySize) >> view->d3d12.baseMip) ?
                                          ((uint32_t)(resourceDesc->DepthOrArraySize) >> view->d3d12.baseMip) : 1)
                                       : resourceDesc->DepthOrArraySize;
  if (!resourceLayers || view->d3d12.baseLayer >= resourceLayers)
    return false;
  const uint32_t layerCount = view->d3d12.layerNum ? view->d3d12.layerNum : resourceLayers - view->d3d12.baseLayer;
  *outLayerCount = layerCount;
  return layerCount && view->d3d12.baseLayer + layerCount <= resourceLayers;
}

static bool ri_d3d12_renderAreaValid(const struct RITextureView *view,
                                     const struct RIRect *area) {
  D3D12_RESOURCE_DESC resourceDesc;
  ID3D12Resource_GetDesc(view->d3d12.resource, &resourceDesc);
  const uint64_t mipWidth = resourceDesc.Width >> view->d3d12.baseMip;
  const uint32_t mipHeight = resourceDesc.Height >> view->d3d12.baseMip;
  const uint64_t width = mipWidth ? mipWidth : 1;
  const uint32_t height = mipHeight ? mipHeight : 1;
  const uint64_t right = (uint64_t)(area->x) + (uint64_t)(area->width);
  const uint64_t bottom = (uint64_t)(area->y) + (uint64_t)(area->height);
  return area->x >= 0 && area->y >= 0 && area->width > 0 && area->height > 0 &&
         right <= width && bottom <= height && right <= (uint64_t)(LONG_MAX) &&
         bottom <= (uint64_t)(LONG_MAX);
}

static bool ri_d3d12_renderAreaCoversView(const struct RITextureView *view,
                                          const struct RIRect *area) {
  D3D12_RESOURCE_DESC resourceDesc;
  ID3D12Resource_GetDesc(view->d3d12.resource, &resourceDesc);
  const uint64_t width = RI_MAX((uint64_t)1, resourceDesc.Width >> view->d3d12.baseMip);
  const uint32_t height = RI_MAX((uint32_t)1, resourceDesc.Height >> view->d3d12.baseMip);
  return area->x == 0 && area->y == 0 && (uint64_t)(area->width) == width &&
         area->height == height;
}

static bool ri_d3d12_formatHasStencil(DXGI_FORMAT format) {
  return format == DXGI_FORMAT_D24_UNORM_S8_UINT ||
         format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
         format == DXGI_FORMAT_X24_TYPELESS_G8_UINT ||
         format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;
}

static bool ri_d3d12_makeRTV(struct RICmd *cmd, struct RIDevice *device,
                             const struct RIRenderingAttachment *attachment,
                             D3D12_CPU_DESCRIPTOR_HANDLE *handle) {
  if (!cmd->d3d12.rtvHeap || cmd->d3d12.rtvCount >= RI_D3D12_RTV_DESCRIPTOR_CAPACITY ||
      attachment->view.d3d12.viewType != RI_VIEWTYPE_COLOR_ATTACHMENT)
    return false;
  D3D12_RESOURCE_DESC resourceDesc = {0};
  uint32_t mipCount = 0, layerCount = 0;
  if (!ri_d3d12_attachmentRange(&attachment->view, &resourceDesc, &mipCount, &layerCount))
    return false;
  if (!(resourceDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
    return false;
  D3D12_RENDER_TARGET_VIEW_DESC vd = {0};
  vd.Format = (DXGI_FORMAT)attachment->view.d3d12.format;
  const bool msaa = resourceDesc.SampleDesc.Count > 1;
  const bool arrayResource = resourceDesc.DepthOrArraySize > 1;
  if (resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) {
    if (!arrayResource) { vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D; vd.Texture1D.MipSlice = attachment->view.d3d12.baseMip; }
    else { vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY; vd.Texture1DArray.MipSlice = attachment->view.d3d12.baseMip; vd.Texture1DArray.FirstArraySlice = attachment->view.d3d12.baseLayer; vd.Texture1DArray.ArraySize = layerCount; }
  } else if (resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
    vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
    vd.Texture3D.MipSlice = attachment->view.d3d12.baseMip;
    vd.Texture3D.FirstWSlice = attachment->view.d3d12.baseLayer;
    vd.Texture3D.WSize = layerCount;
  } else if (msaa) {
    if (!arrayResource) vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
    else { vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY; vd.Texture2DMSArray.FirstArraySlice = attachment->view.d3d12.baseLayer; vd.Texture2DMSArray.ArraySize = layerCount; }
  } else if (!arrayResource) {
    vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    vd.Texture2D.MipSlice = attachment->view.d3d12.baseMip;
  } else {
    vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
    vd.Texture2DArray.MipSlice = attachment->view.d3d12.baseMip;
    vd.Texture2DArray.FirstArraySlice = attachment->view.d3d12.baseLayer;
    vd.Texture2DArray.ArraySize = layerCount;
    vd.Texture2DArray.PlaneSlice = 0;
  }
  *handle = cmd->d3d12.rtvStart;
  handle->ptr += (SIZE_T)(cmd->d3d12.rtvCount++) * cmd->d3d12.rtvDescriptorSize;
  ID3D12Device_CreateRenderTargetView(device->d3d12.device, attachment->view.d3d12.resource, &vd, *handle);
  return true;
}

static bool ri_d3d12_makeDSV(struct RICmd *cmd, struct RIDevice *device,
                             const struct RIRenderingAttachment *attachment,
                             D3D12_CPU_DESCRIPTOR_HANDLE *handle) {
  if (!cmd->d3d12.dsvHeap || cmd->d3d12.dsvCount >= RI_D3D12_DSV_DESCRIPTOR_CAPACITY ||
      attachment->view.d3d12.viewType < RI_VIEWTYPE_DEPTH_STENCIL_ATTACHMENT ||
      attachment->view.d3d12.viewType > RI_VIEWTYPE_DEPTH_STENCIL_READONLY)
    return false;
  D3D12_RESOURCE_DESC resourceDesc = {0};
  uint32_t mipCount = 0, layerCount = 0;
  if (!ri_d3d12_attachmentRange(&attachment->view, &resourceDesc, &mipCount, &layerCount) ||
      cmd->d3d12.dsvDescriptorSize == 0 || resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ||
      !(resourceDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
    return false;
  const DXGI_FORMAT format = (DXGI_FORMAT)attachment->view.d3d12.format;
  if ((attachment->hasStencil || attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_READONLY_STENCIL_ATTACHMENT ||
       attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_ATTACHMENT_STENCIL_READONLY ||
       attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_STENCIL_READONLY) &&
      !ri_d3d12_formatHasStencil(format))
    return false;
  D3D12_DEPTH_STENCIL_VIEW_DESC vd = {0};
  vd.Format = format;
  const bool readOnlyDepth = attachment->readOnly || attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_READONLY_STENCIL_ATTACHMENT ||
                             attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_STENCIL_READONLY;
  const bool readOnlyStencil = ri_d3d12_formatHasStencil(format) &&
                               (!attachment->hasStencil || attachment->readOnly ||
                                attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_ATTACHMENT_STENCIL_READONLY ||
                                attachment->view.d3d12.viewType == RI_VIEWTYPE_DEPTH_STENCIL_READONLY);
  if (readOnlyDepth) vd.Flags |= D3D12_DSV_FLAG_READ_ONLY_DEPTH;
  if (readOnlyStencil) vd.Flags |= D3D12_DSV_FLAG_READ_ONLY_STENCIL;
  const bool msaa = resourceDesc.SampleDesc.Count > 1;
  const bool arrayResource = resourceDesc.DepthOrArraySize > 1;
  if (msaa) {
    if (!arrayResource) vd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS;
    else { vd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY; vd.Texture2DMSArray.FirstArraySlice = attachment->view.d3d12.baseLayer; vd.Texture2DMSArray.ArraySize = layerCount; }
  } else if (!arrayResource) {
    vd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    vd.Texture2D.MipSlice = attachment->view.d3d12.baseMip;
  } else {
    vd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
    vd.Texture2DArray.MipSlice = attachment->view.d3d12.baseMip;
    vd.Texture2DArray.FirstArraySlice = attachment->view.d3d12.baseLayer;
    vd.Texture2DArray.ArraySize = layerCount;
  }
  *handle = cmd->d3d12.dsvStart;
  handle->ptr += (SIZE_T)(cmd->d3d12.dsvCount++) * cmd->d3d12.dsvDescriptorSize;
  ID3D12Device_CreateDepthStencilView(device->d3d12.device, attachment->view.d3d12.resource, &vd, *handle);
  return true;
}

static bool ri_d3d12_depthWritable(const struct RIRenderingAttachment *a) {
  return !a->readOnly && a->view.d3d12.viewType != RI_VIEWTYPE_DEPTH_READONLY_STENCIL_ATTACHMENT &&
         a->view.d3d12.viewType != RI_VIEWTYPE_DEPTH_STENCIL_READONLY;
}

static bool ri_d3d12_stencilWritable(const struct RIRenderingAttachment *a) {
  return a->hasStencil && !a->readOnly &&
         a->view.d3d12.viewType != RI_VIEWTYPE_DEPTH_ATTACHMENT_STENCIL_READONLY &&
         a->view.d3d12.viewType != RI_VIEWTYPE_DEPTH_STENCIL_READONLY;
}

static bool ri_d3d12_validOp(uint8_t loadOp, uint8_t storeOp) {
  return loadOp <= RI_ATTACHMENT_LOAD_OP_DONT_CARE &&
         storeOp <= RI_ATTACHMENT_STORE_OP_DONT_CARE;
}

static void ri_d3d12_reject(const char *reason) {
  RI_Error("Graphics", false, "D3D12 beginRendering rejected: %s", reason);
  RI_Assert(false, "D3D12 beginRendering rejected");
}

// A positive RIViewport height is Vulkan's Y-down mapping, which D3D12 cannot
// express: RSSetViewports takes a positive extent and always maps NDC y=+1 to
// the top, so both signs collapse to the same D3D12_VIEWPORT. Shared draws must
// use the engine's {0, H, W, -H} form. Warn once instead of per frame; the
// viewport is still programmed, because skipping it would leave the previous
// one bound, which is harder to diagnose than a flipped image.
void RID3D12_WarnViewportConvention(void) {
  static bool warned = false;
  if (warned)
    return;
  warned = true;
  RI_Error("Graphics", false, "D3D12 setViewport: positive-height viewport has no D3D12 "
             "equivalent; expected the engine's {0, H, W, -H} form. Image will "
             "be Y-flipped.");
}

// Note: there is deliberately no beginRendering-time fallback for an attachment
// that never received its initializing discard (see
// RITexture::d3d12.needsInitialization). Reaching the owning RITexture from here
// would mean following RITextureView::resource, and that back-pointer is not
// safe to dereference -- RITextureView::create stores the address it was handed,
// and callers such as CreateViewportColorTexture pass a stack temporary that is
// copied into a RISharedPointer afterwards. RID3D12_ResourceBarrier is the one
// place that holds a live RITexture, so it is the only place that discards.

// Discards the depth plane, the stencil plane, or both. A combined
// depth/stencil resource is two D3D12 planes and each is its own subresource,
// so the two aspects discard independently -- the only thing that is genuinely
// subresource-wide is a single plane. (For a color attachment there is one
// plane and `discardDepth` is simply "discard it".)
static void ri_d3d12_discard(struct RICmd *cmd,
                             const struct RID3D12ActiveAttachment *a,
                             bool discardDepth, bool discardStencil) {
  if (!a->resource || (!discardDepth && !discardStencil)) return;
  D3D12_RESOURCE_DESC rd;
  ID3D12Resource_GetDesc(a->resource, &rd);
  const uint32_t mipLevels = rd.MipLevels;
  const uint32_t arraySize = rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                 ? 1u : rd.DepthOrArraySize;
  const uint32_t count = rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                             ? 1u : (a->layerNum ? a->layerNum : arraySize - a->baseLayer);
  // Only a whole-subresource discard (no rects) counts as initialization of a
  // not-zeroed render target / depth resource; a rect-limited discard on a
  // freshly allocated one is itself an invalid use (debug layer id 1422).
  const uint64_t mipWidth = RI_MAX((uint64_t)1, rd.Width >> a->baseMip);
  const uint32_t mipHeight = RI_MAX((uint32_t)1, rd.Height >> a->baseMip);
  const bool wholeSubresource = a->x == 0 && a->y == 0 &&
                                (uint64_t)(a->width) >= mipWidth &&
                                a->height >= mipHeight;
  // A 3D texture is never planar; anything else is two planes only when the
  // resource format carries stencil.
  const uint32_t planeCount =
      rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
          ? 1u : RI_MAX((uint32_t)1, (uint32_t)a->planeCount);
  for (uint32_t plane = 0; plane < planeCount; ++plane) {
    // Plane 1 exists only on depth/stencil, where it is the stencil aspect.
    const bool discardPlane = (planeCount > 1 && plane == 1) ? discardStencil
                                                             : discardDepth;
    if (!discardPlane)
      continue;
    for (uint32_t i = 0; i < count; ++i) {
      UINT subresource = a->baseMip +
                         (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                              ? 0u : (a->baseLayer + i) * mipLevels) +
                         plane * mipLevels * arraySize;
      D3D12_DISCARD_REGION region = {0};
      const int64_t right = (int64_t)(a->x) +
                            (int64_t)(a->width);
      const int64_t bottom = (int64_t)(a->y) +
                             (int64_t)(a->height);
      D3D12_RECT rect = {a->x, a->y, (LONG)(right),
                         (LONG)(bottom)};
      region.NumRects = wholeSubresource ? 0u : 1u;
      region.pRects = wholeSubresource ? NULL : &rect;
      region.NumSubresources = 1;
      region.FirstSubresource = subresource;
      ID3D12GraphicsCommandList_DiscardResource(cmd->d3d12.cmdList, a->resource, &region);
    }
  }
}

void RID3D12_CmdBeginRendering(struct RICmd *self, struct RIDevice *device,
                               const struct RIBeginRenderingDesc *desc) {
  if (!self->d3d12.cmdList || !device->d3d12.device)
    {
    ri_d3d12_reject("command list or device is unavailable");
    return;
  }
  if (self->d3d12.activeColorCount || self->d3d12.activeDepth)
    {
    ri_d3d12_reject("nested rendering scopes are not supported");
    return;
  }
  if (desc->colorCount > RI_D3D12_MAX_COLOR_ATTACHMENTS ||
      (desc->colorCount && !desc->colors))
    {
    ri_d3d12_reject("invalid color attachment count or array");
    return;
  }
  if (desc->renderArea.x < 0 || desc->renderArea.y < 0 ||
      desc->renderArea.width <= 0 || desc->renderArea.height <= 0)
    {
    ri_d3d12_reject("render area is invalid");
    return;
  }
  if (desc->colorCount > RI_D3D12_RTV_DESCRIPTOR_CAPACITY ||
      (desc->depthStencil ? 1u : 0u) > RI_D3D12_DSV_DESCRIPTOR_CAPACITY)
    {
    ri_d3d12_reject("dynamic rendering descriptor arena exhausted");
    return;
  }
  for (uint32_t i = 0; i < desc->colorCount; ++i) {
    if (!ri_d3d12_validOp(desc->colors[i].loadOp, desc->colors[i].storeOp))
      {
    ri_d3d12_reject("invalid color load/store operation");
    return;
  }
    // Three distinct failures; keep them apart, because "wrong view type"
    // (a sampled view bound as a render target) and "render area overruns
    // the mip" are diagnosed very differently.
    const struct RITextureView *view = &desc->colors[i].view;
    if (view->d3d12.viewType != RI_VIEWTYPE_COLOR_ATTACHMENT) {
      RI_Error("Graphics", false, "D3D12 beginRendering: color attachment %u has view type %u, "
                 "expected RI_VIEWTYPE_COLOR_ATTACHMENT (%u); a sampled view "
                 "cannot be bound as a render target",
                 i, view->d3d12.viewType,
                 (unsigned)(RI_VIEWTYPE_COLOR_ATTACHMENT));
      {
    ri_d3d12_reject("color attachment view is not a color-attachment view");
    return;
  }
    }
    if (!view->d3d12.resource) {
      RI_Error("Graphics", false, "D3D12 beginRendering: color attachment %u has no native "
                 "resource (texture creation failed?)", i);
      {
    ri_d3d12_reject("color attachment has no native resource");
    return;
  }
    }
    if (!ri_d3d12_renderAreaValid(view, &desc->renderArea)) {
      D3D12_RESOURCE_DESC rd;
      ID3D12Resource_GetDesc(view->d3d12.resource, &rd);
      RI_Error("Graphics", false, "D3D12 beginRendering: color attachment %u render area "
                 "(%d,%d %dx%d) does not fit mip %u of the %llux%u resource",
                 i, desc->renderArea.x, desc->renderArea.y, desc->renderArea.width,
                 desc->renderArea.height, view->d3d12.baseMip,
                 (unsigned long long)rd.Width, rd.Height);
      {
    ri_d3d12_reject("color attachment render area is invalid");
    return;
  }
    }
  }
  if (desc->depthStencil) {
    const struct RIRenderingAttachment *a = desc->depthStencil;
    if (!ri_d3d12_validOp(a->loadOp, a->storeOp) ||
        (a->hasStencil &&
         !ri_d3d12_validOp(a->stencilLoadOp, a->stencilStoreOp)))
      {
    ri_d3d12_reject("invalid depth/stencil load/store operation");
    return;
  }
    const bool depthWritable = ri_d3d12_depthWritable(a);
    const bool stencilWritable = ri_d3d12_stencilWritable(a);
    if ((!depthWritable && a->loadOp == RI_ATTACHMENT_LOAD_OP_CLEAR) ||
        (a->hasStencil && !stencilWritable &&
         a->stencilLoadOp == RI_ATTACHMENT_LOAD_OP_CLEAR) ||
        !ri_d3d12_renderAreaValid(&a->view, &desc->renderArea))
      {
    ri_d3d12_reject("clear or render area targets a read-only/invalid aspect");
    return;
  }
    D3D12_RESOURCE_DESC rd = {0};
    uint32_t mips = 0, layers = 0;
    if (!ri_d3d12_attachmentRange(&a->view, &rd, &mips, &layers) ||
        (a->hasStencil &&
         !ri_d3d12_formatHasStencil((DXGI_FORMAT)a->view.d3d12.format)))
      {
    ri_d3d12_reject("invalid depth/stencil attachment view");
    return;
  }
  }
  // RTV/DSV descriptors are CPU-only: Clear*View and OMSetRenderTargets
  // consume them while recording. Previous scopes no longer need these
  // slots, even before GPU execution. Keep distinct slots within this scope.
  // Shader-visible descriptors (including UAV-clear GPU handles) cannot use
  // this lifetime rule.
  self->d3d12.rtvCount = 0;
  self->d3d12.dsvCount = 0;
  D3D12_CPU_DESCRIPTOR_HANDLE colors[RI_D3D12_MAX_COLOR_ATTACHMENTS];
  memset(colors, 0, sizeof(colors));
  for (uint32_t i = 0; i < desc->colorCount; ++i) {
    if (!ri_d3d12_makeRTV(self, device, &desc->colors[i], &colors[i]))
      {
    ri_d3d12_reject("failed to allocate RTV descriptor");
    return;
  }
  }
  D3D12_CPU_DESCRIPTOR_HANDLE depth = {0};
  if (desc->depthStencil && !ri_d3d12_makeDSV(self, device, desc->depthStencil, &depth))
    {
    ri_d3d12_reject("failed to allocate DSV descriptor");
    return;
  }
  const int64_t right = (int64_t)(desc->renderArea.x) +
                        (int64_t)(desc->renderArea.width);
  const int64_t bottom = (int64_t)(desc->renderArea.y) +
                         (int64_t)(desc->renderArea.height);
  D3D12_RECT clearRect = {desc->renderArea.x, desc->renderArea.y,
                          (LONG)(right), (LONG)(bottom)};
  for (uint32_t i = 0; i < desc->colorCount; ++i) {
    struct RID3D12ActiveAttachment *active = &self->d3d12.activeColors[i];
    active->resource = desc->colors[i].view.d3d12.resource;
    active->x = desc->renderArea.x; active->y = desc->renderArea.y;
    active->width = desc->renderArea.width; active->height = desc->renderArea.height;
    active->baseMip = desc->colors[i].view.d3d12.baseMip;
    active->baseLayer = desc->colors[i].view.d3d12.baseLayer;
    active->layerNum = desc->colors[i].view.d3d12.layerNum;
    active->loadOp = desc->colors[i].loadOp;
    active->storeOp = desc->colors[i].storeOp;
    active->hasStencil = false;
    active->planeCount = 1;
    ri_d3d12_discard(self, active, active->loadOp == RI_ATTACHMENT_LOAD_OP_DONT_CARE, false);
    if (active->loadOp == RI_ATTACHMENT_LOAD_OP_CLEAR) {
      const bool clearWholeView =
          ri_d3d12_renderAreaCoversView(&desc->colors[i].view, &desc->renderArea);
      ID3D12GraphicsCommandList_ClearRenderTargetView(self->d3d12.cmdList, 
          colors[i], desc->colors[i].clearValue.color,
          clearWholeView ? 0u : 1u, clearWholeView ? NULL : &clearRect);
    }
  }
  self->d3d12.activeColorCount = desc->colorCount;
  if (desc->depthStencil) {
    const struct RIRenderingAttachment *a = desc->depthStencil;
    struct RID3D12ActiveAttachment *active = &self->d3d12.activeDepthAttachment;
    active->resource = a->view.d3d12.resource;
    active->x = desc->renderArea.x; active->y = desc->renderArea.y;
    active->width = desc->renderArea.width; active->height = desc->renderArea.height;
    active->baseMip = a->view.d3d12.baseMip;
    active->baseLayer = a->view.d3d12.baseLayer;
    active->layerNum = a->view.d3d12.layerNum;
    active->loadOp = a->loadOp;
    active->storeOp = a->storeOp;
    active->stencilLoadOp = a->stencilLoadOp;
    active->stencilStoreOp = a->stencilStoreOp;
    // hasStencil stays the caller's: it says whether the stencil load/store
    // ops are meaningful. The resource's plane count is tracked separately,
    // because ri_d3d12_discard addresses planes and a stencil-capable format
    // has two of them whether or not the pass binds the aspect.
    active->hasStencil = a->hasStencil;
    active->planeCount =
        ri_d3d12_formatHasStencil((DXGI_FORMAT)a->view.d3d12.format) ? 2 : 1;
    active->depthWritable = ri_d3d12_depthWritable(a);
    active->stencilWritable = ri_d3d12_stencilWritable(a);
    ri_d3d12_discard(self, active,
                     active->depthWritable && active->loadOp == RI_ATTACHMENT_LOAD_OP_DONT_CARE,
                     active->stencilWritable && active->stencilLoadOp == RI_ATTACHMENT_LOAD_OP_DONT_CARE);
    const bool clearDepth = active->depthWritable && a->loadOp == RI_ATTACHMENT_LOAD_OP_CLEAR;
    const bool clearStencil = active->stencilWritable && a->stencilLoadOp == RI_ATTACHMENT_LOAD_OP_CLEAR;
    if (clearDepth || clearStencil) {
      D3D12_CLEAR_FLAGS flags = (D3D12_CLEAR_FLAGS)0;
      if (clearDepth) flags |= D3D12_CLEAR_FLAG_DEPTH;
      if (clearStencil) flags |= D3D12_CLEAR_FLAG_STENCIL;
      const bool clearWholeView =
          ri_d3d12_renderAreaCoversView(&a->view, &desc->renderArea);
      ID3D12GraphicsCommandList_ClearDepthStencilView(self->d3d12.cmdList, 
          depth, flags, a->clearValue.depth, (UINT8)a->clearValue.stencil,
          clearWholeView ? 0u : 1u, clearWholeView ? NULL : &clearRect);
    }
    self->d3d12.activeDepth = true;
  }
  ID3D12GraphicsCommandList_OMSetRenderTargets(self->d3d12.cmdList, desc->colorCount, desc->colorCount ? colors : NULL,
                                    FALSE, desc->depthStencil ? &depth : NULL);
}

void RID3D12_CmdEndRendering(struct RICmd *self, struct RIDevice *device) {
  if (!self->d3d12.cmdList)
    {
    ri_d3d12_reject("endRendering called without a command list");
    return;
  }
  if (!self->d3d12.activeColorCount && !self->d3d12.activeDepth)
    {
    ri_d3d12_reject("endRendering called without an active scope");
    return;
  }
  for (uint32_t i = 0; i < self->d3d12.activeColorCount; ++i) {
    const struct RID3D12ActiveAttachment *a = &self->d3d12.activeColors[i];
    ri_d3d12_discard(self, a, a->storeOp == RI_ATTACHMENT_STORE_OP_DONT_CARE, false);
  }
  if (self->d3d12.activeDepth) {
    const struct RID3D12ActiveAttachment *a = &self->d3d12.activeDepthAttachment;
    ri_d3d12_discard(self, a,
                     a->depthWritable && a->storeOp == RI_ATTACHMENT_STORE_OP_DONT_CARE,
                     a->stencilWritable && a->stencilStoreOp == RI_ATTACHMENT_STORE_OP_DONT_CARE);
  }
  self->d3d12.activeColorCount = 0;
  self->d3d12.activeDepth = false;
}

#endif // DEVICE_IMPL_D3D12
