#include "ri_d3d12_mip_generation.h"
#if DEVICE_IMPL_D3D12
#include "ri_command.h"
#include "ri_device.h"
#include "ri_format.h"
#include "ri_resource_uploader.h"
#include "ri_stb_ds.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

// The two compute shaders (d3d12/ri_d3d12_mips.slang, entries mip2DArray and
// mip3D) are compiled to DXIL at build time and embedded by
// d3d12/ri_d3d12_embed.cmake into ri_d3d12_mips.h, which defines
// ri_d3d12_mips_2d_array_dxil[] and ri_d3d12_mips_3d_dxil[]. A build without
// slangc leaves RI_D3D12_EMBEDDED_MIP_SHADERS undefined; init() then fails and
// isReady() stays false, the same state as a failed init in Soma.
#if defined(RI_D3D12_EMBEDDED_MIP_SHADERS)
#include "ri_d3d12_mips.h"
#endif

#define kConstantBufferSize (1024u * 1024u)
#define kConstantBufferAlignment                                               \
  ((uint32_t)D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT)
#define kMaxMipDispatches (kConstantBufferSize / kConstantBufferAlignment)
#define kDescriptorsPerDispatch 2u
static_assert(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 256u,
              "D3D12 root CBV offsets must remain 256-byte aligned");

struct MipFormat {
  DXGI_FORMAT target, scratch;
  uint32_t riScratch;
};
static bool mipFormat(uint32_t f, struct MipFormat *o) {
  switch (f) {
  case RI_FORMAT_RGBA8_UNORM:
    *o = (struct MipFormat){DXGI_FORMAT_R8G8B8A8_UNORM,
                            DXGI_FORMAT_R8G8B8A8_UNORM, RI_FORMAT_RGBA8_UNORM};
    return true;
  case RI_FORMAT_RGBA8_SRGB:
    *o = (struct MipFormat){DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                            DXGI_FORMAT_R8G8B8A8_UNORM, RI_FORMAT_RGBA8_UNORM};
    return true;
  case RI_FORMAT_RGBA16_SFLOAT:
    *o = (struct MipFormat){DXGI_FORMAT_R16G16B16A16_FLOAT,
                            DXGI_FORMAT_R16G16B16A16_FLOAT,
                            RI_FORMAT_RGBA16_SFLOAT};
    return true;
  case RI_FORMAT_RGBA32_SFLOAT:
    *o = (struct MipFormat){DXGI_FORMAT_R32G32B32A32_FLOAT,
                            DXGI_FORMAT_R32G32B32A32_FLOAT,
                            RI_FORMAT_RGBA32_SFLOAT};
    return true;
  default:
    return false;
  }
}
static bool supports(ID3D12Device *d, DXGI_FORMAT f, D3D12_FORMAT_SUPPORT1 dim,
                     bool uav) {
  D3D12_FEATURE_DATA_FORMAT_SUPPORT s = {0};
  s.Format = f;
  if (FAILED(ID3D12Device_CheckFeatureSupport(d, D3D12_FEATURE_FORMAT_SUPPORT,
                                              &s, sizeof(s))))
    return false;
  const D3D12_FORMAT_SUPPORT1 sample =
      D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
  return (s.Support1 & dim) == dim && (s.Support1 & sample) == sample &&
         (!uav || (s.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE));
}
static bool copyCompatible(DXGI_FORMAT target, DXGI_FORMAT scratch) {
  return (target == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB &&
          scratch == DXGI_FORMAT_R8G8B8A8_UNORM) ||
         target == scratch;
}
static void barrier(struct RICmd *c, struct RITexture *t, uint32_t before,
                    uint32_t after, uint32_t bs, uint32_t as, uint32_t mip,
                    uint32_t layer, uint32_t layers) {
  struct RITextureBarrier b = {0};
  b.texture = t;
  b.before = before;
  b.after = after;
  b.beforeStages = bs;
  b.afterStages = as;
  b.aspect = RI_BARRIER_ASPECT_COLOR;
  b.baseMip = (uint16_t)(mip);
  b.mipCount = 1;
  b.baseLayer = (uint16_t)(layer);
  b.layerCount = (uint16_t)(layers);
  ri_cmd_texture_barrier(c, b);
}
static void views(struct RIDevice *d, struct RID3D12MipScratch *s,
                  uint32_t srcMip, uint32_t dstMip, bool is3d, uint32_t layers,
                  D3D12_CPU_DESCRIPTOR_HANDLE cpu, uint32_t stride) {
  struct RITexture *source = (srcMip & 1) ? &s->intermediate : &s->source;
  struct RITexture *intermediate = (srcMip & 1) ? &s->source : &s->intermediate;
  const DXGI_FORMAT f = (DXGI_FORMAT)(source->d3d12.format);
  D3D12_SHADER_RESOURCE_VIEW_DESC srv = {0};
  srv.Format = f;
  srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {0};
  uav.Format = f;
  if (is3d) {
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    srv.Texture3D.MostDetailedMip = srcMip;
    srv.Texture3D.MipLevels = 1;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
    uav.Texture3D.MipSlice = dstMip;
    uav.Texture3D.FirstWSlice = 0;
    uav.Texture3D.WSize = UINT_MAX;
  } else {
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    srv.Texture2DArray.MostDetailedMip = srcMip;
    srv.Texture2DArray.MipLevels = 1;
    srv.Texture2DArray.FirstArraySlice = 0;
    srv.Texture2DArray.ArraySize = layers;
    srv.Texture2DArray.PlaneSlice = 0;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    uav.Texture2DArray.MipSlice = dstMip;
    uav.Texture2DArray.FirstArraySlice = 0;
    uav.Texture2DArray.ArraySize = layers;
    uav.Texture2DArray.PlaneSlice = 0;
  }
  ID3D12Device_CreateShaderResourceView(d->d3d12.device, source->d3d12.resource,
                                        &srv, cpu);
  cpu.ptr += stride;
  ID3D12Device_CreateUnorderedAccessView(
      d->d3d12.device, intermediate->d3d12.resource, NULL, &uav, cpu);
}
static void copyMip(ID3D12GraphicsCommandList *l, struct RITexture *src,
                    struct RITexture *dst, uint32_t sm, uint32_t dm,
                    uint32_t srcLayer, uint32_t dstLayer, uint32_t layers,
                    uint32_t w, uint32_t h, uint32_t depth, bool is3d) {
  for (uint32_t n = 0; n < (is3d ? 1u : layers); ++n) {
    D3D12_TEXTURE_COPY_LOCATION a = {0};
    a.pResource = src->d3d12.resource;
    a.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    a.SubresourceIndex = sm + (is3d ? 0u : (srcLayer + n) * src->d3d12.mipNum);
    D3D12_TEXTURE_COPY_LOCATION b = {0};
    b.pResource = dst->d3d12.resource;
    b.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    b.SubresourceIndex = dm + (is3d ? 0u : (dstLayer + n) * dst->d3d12.mipNum);
    D3D12_BOX box = {0, 0, 0, w, h, depth};
    ID3D12GraphicsCommandList_CopyTextureRegion(l, &b, 0, 0, 0, &a, &box);
  }
}

// Soma's RID3D12MipGeneration() constructor zero-initializes every member; in C
// the owner zero-initializes the struct (see the header).

bool RID3D12_MipFormatSupported(struct RIDevice *d, uint32_t f, bool is3d) {
  struct MipFormat m = {0};
  if (!d->d3d12.device || !mipFormat(f, &m) ||
      !copyCompatible(m.target, m.scratch))
    return false;
  D3D12_FORMAT_SUPPORT1 dim =
      is3d ? D3D12_FORMAT_SUPPORT1_TEXTURE3D : D3D12_FORMAT_SUPPORT1_TEXTURE2D;
  return supports(d->d3d12.device, m.target, dim, false) &&
         supports(d->d3d12.device, m.scratch, dim, true);
}

#if defined(RI_D3D12_EMBEDDED_MIP_SHADERS)
// (a lambda capturing the device and root signature in Soma)
static HRESULT pso(struct RID3D12MipGeneration *self, struct RIDevice *d,
                   const unsigned char *data, size_t size,
                   ID3D12PipelineState **o) {
  D3D12_COMPUTE_PIPELINE_STATE_DESC x = {0};
  x.pRootSignature = self->root_signature;
  x.CS.pShaderBytecode = data;
  x.CS.BytecodeLength = size;
  return ID3D12Device_CreateComputePipelineState(
      d->d3d12.device, &x, &IID_ID3D12PipelineState, (void **)o);
}
#endif

bool ri_d3d12_mip_generation_init(struct RID3D12MipGeneration *self,
                                  struct RIDevice *d) {
  if (!d->d3d12.device || !d->d3d12.allocator)
    return false;
#if !defined(RI_D3D12_EMBEDDED_MIP_SHADERS)
  RI_WarningOnce("Graphics", false,
                 "RI D3D12: built without the embedded mip shaders "
                 "(ri_d3d12_mips.slang); GPU mip generation is unavailable");
  (void)self;
  return false;
#else
  D3D12_DESCRIPTOR_RANGE r[2] = {0};
  r[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  r[0].NumDescriptors = 1;
  r[0].BaseShaderRegister = 0;
  r[0].RegisterSpace = 0;
  r[0].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  r[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  r[1].NumDescriptors = 1;
  r[1].BaseShaderRegister = 0;
  r[1].RegisterSpace = 1;
  r[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  D3D12_ROOT_PARAMETER p[3] = {0};
  p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  p[0].DescriptorTable.NumDescriptorRanges = 1;
  p[0].DescriptorTable.pDescriptorRanges = &r[0];
  p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  p[1].DescriptorTable.NumDescriptorRanges = 1;
  p[1].DescriptorTable.pDescriptorRanges = &r[1];
  p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  p[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  p[2].Descriptor.ShaderRegister = 0;
  p[2].Descriptor.RegisterSpace = 0;
  D3D12_ROOT_SIGNATURE_DESC sd = {3, p, 0, NULL,
                                  D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ID3DBlob *b = NULL, *e = NULL;
  if (FAILED(D3D12SerializeRootSignature(&sd, D3D_ROOT_SIGNATURE_VERSION_1, &b,
                                         &e))) {
    if (e)
      ID3D10Blob_Release(e);
    return false;
  }
  HRESULT hr = ID3D12Device_CreateRootSignature(
      d->d3d12.device, 0, ID3D10Blob_GetBufferPointer(b),
      ID3D10Blob_GetBufferSize(b), &IID_ID3D12RootSignature,
      (void **)&self->root_signature);
  ID3D10Blob_Release(b);
  if (e)
    ID3D10Blob_Release(e);
  if (FAILED(hr))
    return false;
  if (FAILED(pso(self, d, ri_d3d12_mips_2d_array_dxil,
                 sizeof(ri_d3d12_mips_2d_array_dxil),
                 &self->pipeline_2d_array)) ||
      FAILED(pso(self, d, ri_d3d12_mips_3d_dxil, sizeof(ri_d3d12_mips_3d_dxil),
                 &self->pipeline_3d))) {
    ri_d3d12_mip_generation_dispose(self, d);
    return false;
  }
  D3D12_DESCRIPTOR_HEAP_DESC hd = {0};
  hd.NumDescriptors = kMaxMipDispatches * kDescriptorsPerDispatch;
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  for (uint32_t i = 0; i < 2; ++i) {
    if (FAILED(ID3D12Device_CreateDescriptorHeap(
            d->d3d12.device, &hd, &IID_ID3D12DescriptorHeap,
            (void **)&self->descriptor_heap[i]))) {
      ri_d3d12_mip_generation_dispose(self, d);
      return false;
    }
    self->descriptor_capacity[i] = hd.NumDescriptors;
  }
  self->descriptor_size = ID3D12Device_GetDescriptorHandleIncrementSize(
      d->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  for (uint32_t i = 0; i < 2; ++i) {
    D3D12_RESOURCE_DESC rd = {0};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = kConstantBufferSize;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.SampleDesc.Quality = 0;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    struct RID3D12MAAllocationDesc ad = {0};
    ad.Flags = RI_D3D12MA_ALLOCATION_FLAG_NONE;
    ad.HeapType = D3D12_HEAP_TYPE_UPLOAD;
    ad.ExtraHeapFlags = D3D12_HEAP_FLAG_NONE;
    if (!D3D12_WrapResult(ri_d3d12ma_allocator_create_resource(
            d->d3d12.allocator, &ad, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
            NULL, &self->constant_allocation[i], &IID_ID3D12Resource,
            (void **)&self->constant_buffer[i]))) {
      ri_d3d12_mip_generation_dispose(self, d);
      return false;
    }
    if (!D3D12_WrapResult(ID3D12Resource_Map(
            self->constant_buffer[i], 0, NULL,
            (void **)(&self->constant_data[i])))) {
      ri_d3d12_mip_generation_dispose(self, d);
      return false;
    }
    self->constant_mapped[i] = true;
  }
  self->initialized = true;
  return true;
#endif
}
void ri_d3d12_mip_generation_reclaim(struct RID3D12MipGeneration *self,
                                     struct RIDevice *d, uint32_t set) {
  if (set >= RI_RESOURCE_MAX_SETS)
    return;
  for (size_t i = 0; i < (size_t)arrlen(self->scratch[set]); ++i) {
    struct RID3D12MipScratch *s = &self->scratch[set][i];
    ri_texture_dispose(&s->source, d);
    ri_texture_dispose(&s->intermediate, d);
  }
  // clear() in Soma keeps the vector's capacity; keep the stb_ds block too.
  if (self->scratch[set])
    arrsetlen(self->scratch[set], 0);
  self->constant_offset[set] = 0;
  self->descriptor_offset[set] = 0;
}
void ri_d3d12_mip_generation_dispose(struct RID3D12MipGeneration *self,
                                     struct RIDevice *d) {
  ri_d3d12_mip_generation_reclaim(self, d, 0);
  ri_d3d12_mip_generation_reclaim(self, d, 1);
  for (uint32_t i = 0; i < 2; ++i) {
    // The vectors are destroyed with the object in Soma; here dispose is the
    // only teardown point.
    arrfree(self->scratch[i]);
    if (self->constant_buffer[i]) {
      if (self->constant_mapped[i])
        ID3D12Resource_Unmap(self->constant_buffer[i], 0, NULL);
      ID3D12Resource_Release(self->constant_buffer[i]);
      self->constant_buffer[i] = NULL;
    }
    if (self->constant_allocation[i]) {
      ri_d3d12ma_allocation_release(self->constant_allocation[i]);
      self->constant_allocation[i] = NULL;
    }
    self->constant_data[i] = NULL;
    self->constant_mapped[i] = false;
  }
  for (uint32_t i = 0; i < 2; ++i) {
    if (self->descriptor_heap[i])
      ID3D12DescriptorHeap_Release(self->descriptor_heap[i]);
    self->descriptor_heap[i] = NULL;
    self->descriptor_capacity[i] = 0;
  }
  if (self->pipeline_3d)
    ID3D12PipelineState_Release(self->pipeline_3d);
  if (self->pipeline_2d_array)
    ID3D12PipelineState_Release(self->pipeline_2d_array);
  if (self->root_signature)
    ID3D12RootSignature_Release(self->root_signature);
  self->pipeline_3d = self->pipeline_2d_array = NULL;
  self->root_signature = NULL;
  self->descriptor_size = 0;
  self->initialized = false;
}
bool ri_d3d12_mip_generation_generate(struct RID3D12MipGeneration *self,
                                      struct RIDevice *d, struct RICmd *cmd,
                                      uint32_t set,
                                      const struct RIGenerateMipsDesc *x) {
  struct MipFormat mf = {0};
  bool is3d = x->depth > 1;
  uint32_t layers = x->layerNum ? x->layerNum : 1;
  if (!self->initialized || set >= RI_RESOURCE_MAX_SETS ||
      !mipFormat(x->format, &mf) ||
      !RID3D12_MipFormatSupported(d, x->format, is3d) ||
      !x->target.d3d12.resource || !x->mipNum || x->mipNum < 2 ||
      x->mipNum > x->target.d3d12.mipNum ||
      (!is3d && (layers > x->target.d3d12.layerNum ||
                 x->arrayOffset > x->target.d3d12.layerNum - layers)))
    return false;
  const uint32_t dispatches = x->mipNum - 1;
  if (dispatches > kMaxMipDispatches || !cmd->d3d12.cmdList ||
      !self->descriptor_heap[set] || !self->constant_buffer[set] ||
      !self->constant_data[set] || !self->descriptor_size ||
      dispatches * kDescriptorsPerDispatch > self->descriptor_capacity[set] ||
      self->constant_offset[set] >
          kConstantBufferSize - dispatches * kConstantBufferAlignment ||
      self->descriptor_offset[set] >
          self->descriptor_capacity[set] - dispatches * kDescriptorsPerDispatch)
    return false;
  struct RID3D12MipScratch s = {0};
  s.format = mf.riScratch;
  s.width = x->width;
  s.height = x->height;
  s.depth = is3d ? x->depth : 1;
  s.mipNum = x->mipNum;
  s.layerNum = is3d ? 1 : layers;
  s.is3d = is3d;
  struct RITextureDesc td = {0};
  td.type = is3d ? RI_TEXTURE_3D : RI_TEXTURE_2D;
  td.format = s.format;
  td.width = x->width;
  td.height = x->height;
  td.depth = s.depth;
  td.mipNum = x->mipNum;
  td.layerNum = s.layerNum;
  td.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_SHADER_RESOURCE_STORAGE |
             RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST;
  s.source = ri_texture_create(d, &td, 0);
  s.intermediate = ri_texture_create(d, &td, 0);
  if (ri_texture_is_empty(&s.source) || ri_texture_is_empty(&s.intermediate)) {
    ri_texture_dispose(&s.source, d);
    ri_texture_dispose(&s.intermediate, d);
    return false;
  }
  arrput(self->scratch[set], s);
  struct RID3D12MipScratch *sc = &arrlast(self->scratch[set]);
  // The caller's target is const in Soma's signature and const_cast for the
  // barriers; a local shallow copy of the handle serves the same purpose.
  struct RITexture target = x->target;
  ID3D12GraphicsCommandList *l = (ID3D12GraphicsCommandList *)cmd->d3d12.cmdList;
  // This pass drives its own private heap and root signature on the caller's
  // command list, so it goes through the shadowed setters: leaving the
  // program-level cache claiming the arena heaps are still bound would make a
  // later bindPipeline skip a root-signature set it actually needs.
  RID3D12_SetDescriptorHeaps(cmd, self->descriptor_heap[set], NULL);
  RID3D12_SetComputeRootSignature(cmd, self->root_signature);
  // This pass owns its root signature rather than an RIProgram, so it declares
  // its own root-argument contract: the two tables it sets per dispatch.
  cmd->d3d12.computePipelineBound = true;
  RID3D12_NoteBoundProgramRootArgs(cmd, true, 0x3ull, "RID3D12MipGeneration");
  ID3D12GraphicsCommandList_SetPipelineState(
      l, is3d ? self->pipeline_3d : self->pipeline_2d_array);
  barrier(cmd, &target, x->currentState, RI_RESOURCE_STATE_COPY_SRC,
          x->currentStages, RI_STAGE_COPY, 0, x->arrayOffset,
          is3d ? 1 : layers);
  barrier(cmd, &sc->source, RI_RESOURCE_STATE_UNDEFINED,
          RI_RESOURCE_STATE_COPY_DST, RI_STAGE_NONE, RI_STAGE_COPY, 0, 0,
          sc->layerNum);
  copyMip(l, &target, &sc->source, 0, 0, x->arrayOffset, 0, layers, x->width,
          x->height, is3d ? x->depth : 1, is3d);
  barrier(cmd, &sc->source, RI_RESOURCE_STATE_COPY_DST,
          RI_RESOURCE_STATE_SHADER_RESOURCE, RI_STAGE_COPY, RI_STAGE_COMPUTE, 0,
          0, sc->layerNum);
  struct RITexture *src = &sc->source, *dst = &sc->intermediate;
  for (uint32_t mip = 1; mip < x->mipNum; ++mip) {
    uint32_t sw = RI_MAX(1u, x->width >> (mip - 1)),
             sh = RI_MAX(1u, x->height >> (mip - 1)),
             sd = RI_MAX(1u, x->depth >> (mip - 1)),
             dw = RI_MAX(1u, x->width >> mip),
             dh = RI_MAX(1u, x->height >> mip),
             dd = RI_MAX(1u, x->depth >> mip);
    barrier(cmd, dst, RI_RESOURCE_STATE_UNDEFINED,
            RI_RESOURCE_STATE_STORAGE_WRITE, RI_STAGE_NONE, RI_STAGE_COMPUTE,
            mip, 0, is3d ? 1 : layers);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu;
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(
        self->descriptor_heap[set], &cpu);
    cpu.ptr += self->descriptor_offset[set] * self->descriptor_size;
    views(d, sc, mip - 1, mip, sc->is3d, is3d ? 1 : layers, cpu,
          self->descriptor_size);
    D3D12_GPU_DESCRIPTOR_HANDLE gpu;
    ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(
        self->descriptor_heap[set], &gpu);
    gpu.ptr += self->descriptor_offset[set] * self->descriptor_size;
    D3D12_GPU_DESCRIPTOR_HANDLE uav = gpu;
    uav.ptr += self->descriptor_size;
    RID3D12_SetComputeRootDescriptorTable(cmd, 0, gpu);
    RID3D12_SetComputeRootDescriptorTable(cmd, 1, uav);
    uint32_t c[8] = {sw,
                     sh,
                     sd,
                     0,
                     dw,
                     dh,
                     is3d ? dd : layers,
                     x->format == RI_FORMAT_RGBA8_SRGB};
    memcpy(self->constant_data[set] + self->constant_offset[set], c, sizeof(c));
    ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(
        l, 2,
        ID3D12Resource_GetGPUVirtualAddress(self->constant_buffer[set]) +
            self->constant_offset[set]);
    self->constant_offset[set] += kConstantBufferAlignment;
    self->descriptor_offset[set] += kDescriptorsPerDispatch;
    ri_cmd_dispatch(cmd, d, (dw + 7) / 8, (dh + 7) / 8, is3d ? dd : layers);
    barrier(cmd, dst, RI_RESOURCE_STATE_STORAGE_WRITE,
            RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE, RI_STAGE_COPY, mip, 0,
            is3d ? 1 : layers);
    barrier(cmd, &target, RI_RESOURCE_STATE_UNDEFINED,
            RI_RESOURCE_STATE_COPY_DST, RI_STAGE_NONE, RI_STAGE_COPY, mip,
            x->arrayOffset, is3d ? 1 : layers);
    copyMip(l, dst, &target, mip, mip, 0, x->arrayOffset, layers, dw, dh,
            is3d ? dd : 1, is3d);
    if (mip + 1 < x->mipNum)
      barrier(cmd, dst, RI_RESOURCE_STATE_COPY_SRC,
              RI_RESOURCE_STATE_SHADER_RESOURCE, RI_STAGE_COPY,
              RI_STAGE_COMPUTE, mip, 0, is3d ? 1 : layers);
    struct RITexture *swap = src;
    src = dst;
    dst = swap;
  }
  if (x->postState != RI_RESOURCE_STATE_UNDEFINED)
    for (uint32_t mip = 0; mip < x->mipNum; ++mip)
      barrier(cmd, &target,
              mip ? RI_RESOURCE_STATE_COPY_DST : RI_RESOURCE_STATE_COPY_SRC,
              x->postState, RI_STAGE_COPY, x->postStages, mip, x->arrayOffset,
              is3d ? 1 : layers);
  return true;
}
#endif
