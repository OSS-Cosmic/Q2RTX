/* Small backend-dispatching functions that Soma kept inline in its headers
 * (RIDevice.h, RICommand.h), plus the wrappers that present host-owned Vulkan
 * objects as RI resources. */

#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_types.h"

#if (DEVICE_IMPL_VULKAN)
#include "ri_vk.h"
#endif

/* ------------------------------------------------------------------ */
/* isEmpty                                                              */
/* ------------------------------------------------------------------ */

bool ri_texture_is_empty(const struct RITexture *texture) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return texture->vk.image == VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_TextureIsEmpty(texture);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return mtlc_texture_is_nil(texture->mtl.texture);
#endif
  RI_Assert(false, "unhandled backend");
  return true;
}

bool ri_buffer_is_empty(const struct RIBuffer *buffer) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return buffer->vk.buffer == VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_BufferIsEmpty(buffer);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return mtlc_buffer_is_nil(buffer->mtl.buffer);
#endif
  RI_Assert(false, "unhandled backend");
  return true;
}

bool ri_texture_view_is_empty(const struct RITextureView *view) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return view->vk.image == VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_TextureViewIsEmpty(view);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return mtlc_texture_is_nil(view->mtl.texture);
#endif
  RI_Assert(false, "unhandled backend");
  return true;
}

bool ri_cmd_is_empty(const struct RICmd *cmd) {
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return cmd->d3d12.cmdList == NULL || cmd->d3d12.allocator == NULL;
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return cmd->vk.cmd == VK_NULL_HANDLE || (cmd->vk.pool == VK_NULL_HANDLE && !cmd->vk.borrowed);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return mtlc_command_queue_is_nil(cmd->mtl.queue);
#endif
  RI_Assert(false, "unhandled backend");
  return true;
}

/* ------------------------------------------------------------------ */
/* Samplers                                                             */
/* ------------------------------------------------------------------ */

#if (DEVICE_IMPL_VULKAN)
static VkSamplerAddressMode ri_vk_sampler_address(uint8_t mode) {
  switch ((enum RISamplerAddressMode_e)mode) {
  case RI_SAMPLER_ADDRESS_REPEAT:
    return VK_SAMPLER_ADDRESS_MODE_REPEAT;
  case RI_SAMPLER_ADDRESS_MIRRORED_REPEAT:
    return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
  case RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE:
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  case RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER:
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
  }
  RI_Assert(false);
  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}

/* A layered driver (MoltenVK) may be unable to bias the level of detail:
 * VkPhysicalDevicePortabilitySubsetFeaturesKHR::samplerMipLodBias. The struct is
 * a provisional one (vulkan_beta.h), hence the local mirror of its layout. */
static bool ri_vk_sampler_mip_bias_supported(struct RIDevice *device) {
  bool portability = false;
  for (uint32_t i = 0; i < device->vk.enabledExtensionCount; i++)
    if (strcmp(device->vk.enabledExtensionNames[i], "VK_KHR_portability_subset") == 0)
      portability = true;
  if (!portability)
    return true;
  struct {
    VkStructureType sType;
    void *pNext;
    VkBool32 constantAlphaColorBlendFactors, events, imageViewFormatReinterpretation,
        imageViewFormatSwizzle, imageView2DOn3DImage, multisampleArrayImage,
        mutableComparisonSamplers, pointPolygons, samplerMipLodBias, separateStencilMaskRef,
        shaderSampleRateInterpolationFunctions, tessellationIsolines, tessellationPointMode,
        triangleFans, vertexAttributeAccessBeyondStride;
  } subset;
  memset(&subset, 0, sizeof(subset));
  subset.sType = (VkStructureType)1000163000; /* ..._PORTABILITY_SUBSET_FEATURES_KHR */
  VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  features.pNext = &subset;
  vkGetPhysicalDeviceFeatures2(device->physicalAdapter.vk.physicalDevice, &features);
  return subset.samplerMipLodBias != VK_FALSE;
}

static bool ri_vk_sampler_create(struct RIDevice *device, const struct RISamplerDesc *desc,
                                 struct RISampler *out) {
  const struct RIPhysicalAdapter *adapter = &device->physicalAdapter;
  VkSamplerCreateInfo info = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  VkSamplerReductionModeCreateInfo reduction = {
      VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
  if (desc->reduction != RI_SAMPLER_REDUCTION_AVERAGE) {
    // Vulkan 1.2 samplerFilterMinmax (VK_EXT_sampler_filter_minmax). The device
    // enables every feature the adapter reports, so the adapter bit is the test.
    if (!adapter->isTextureFilterMinMaxSupported) {
      RI_Warning("Graphics", false,
                 "RI VK: sampler reduction mode %u (min/max) needs samplerFilterMinmax, "
                 "which this device does not have",
                 (unsigned)desc->reduction);
      return false;
    }
    if (desc->compareFunc != RI_COMPARE_NONE) {
      RI_Warning("Graphics", false,
                 "RI VK: a comparison sampler cannot also use min/max reduction");
      return false;
    }
    reduction.reductionMode = desc->reduction == RI_SAMPLER_REDUCTION_MIN
                                  ? VK_SAMPLER_REDUCTION_MODE_MIN
                                  : VK_SAMPLER_REDUCTION_MODE_MAX;
    info.pNext = &reduction;
  }
  info.minFilter = desc->minFilter == RI_SAMPLER_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  info.magFilter = desc->magFilter == RI_SAMPLER_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  info.mipmapMode = desc->mipFilter == RI_SAMPLER_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                                : VK_SAMPLER_MIPMAP_MODE_NEAREST;
  info.addressModeU = ri_vk_sampler_address(desc->addressU);
  info.addressModeV = ri_vk_sampler_address(desc->addressV);
  info.addressModeW = ri_vk_sampler_address(desc->addressW);
  switch ((enum RISamplerBorderColor_e)desc->borderColor) {
  case RI_SAMPLER_BORDER_TRANSPARENT_BLACK:
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    break;
  case RI_SAMPLER_BORDER_OPAQUE_BLACK:
    info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    break;
  case RI_SAMPLER_BORDER_OPAQUE_WHITE:
    info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    break;
  }
  float aniso = desc->maxAnisotropy;
  if (aniso > adapter->samplerAnisotropyMax)
    aniso = adapter->samplerAnisotropyMax; /* 0 when samplerAnisotropy is absent */
  info.anisotropyEnable = aniso > 1.0f ? VK_TRUE : VK_FALSE;
  info.maxAnisotropy = aniso > 1.0f ? aniso : 1.0f;
  info.compareEnable = desc->compareFunc != RI_COMPARE_NONE ? VK_TRUE : VK_FALSE;
  info.compareOp = ri_vk_RICompareOpToVK((enum RICompareFunc_e)desc->compareFunc);
  info.mipLodBias = desc->mipBias;
  if (info.mipLodBias != 0.0f && !ri_vk_sampler_mip_bias_supported(device)) {
    RI_WarningOnce("Graphics", false,
                   "RI VK: this device cannot bias sampler LOD (portability subset "
                   "samplerMipLodBias); the mip bias (%g) is ignored",
                   (double)desc->mipBias);
    info.mipLodBias = 0.0f;
  }
  if (info.mipLodBias < adapter->samplerLodBiasMin)
    info.mipLodBias = adapter->samplerLodBiasMin;
  if (info.mipLodBias > adapter->samplerLodBiasMax)
    info.mipLodBias = adapter->samplerLodBiasMax;
  info.minLod = desc->minLod > 0.0f ? desc->minLod : 0.0f;
  info.maxLod = desc->maxLod != 0.0f ? desc->maxLod : VK_LOD_CLAMP_NONE;
  return VK_WrapResult(vkCreateSampler(device->vk.device, &info, NULL, &out->vk.sampler));
}
#endif

struct RISampler ri_sampler_create(struct RIDevice *device, const struct RISamplerDesc *desc) {
  struct RISampler sampler;
  memset(&sampler, 0, sizeof(sampler));
  if (!device || !desc)
    return sampler;
  if (desc->minFilter > RI_SAMPLER_FILTER_LINEAR || desc->magFilter > RI_SAMPLER_FILTER_LINEAR ||
      desc->mipFilter > RI_SAMPLER_FILTER_LINEAR ||
      desc->addressU > RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER ||
      desc->addressV > RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER ||
      desc->addressW > RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER ||
      desc->borderColor > RI_SAMPLER_BORDER_OPAQUE_WHITE ||
      desc->reduction > RI_SAMPLER_REDUCTION_MAX || desc->compareFunc > RI_COMPARE_GREATER_EQUAL ||
      (desc->maxLod != 0.0f && desc->maxLod < desc->minLod)) {
    RI_Error("Graphics", false, "ri_sampler_create: invalid RISamplerDesc");
    return sampler;
  }

  bool created = false;
  bool handled = false;
#if (DEVICE_IMPL_MTL)
  if (!handled && RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    handled = true;
    created = RIMTL_CreateSampler(device, desc, &sampler) == RI_SUCCESS;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (!handled && RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    handled = true;
    created = RID3D12_CreateSampler(device, desc, &sampler) == RI_SUCCESS;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!handled && RIIsTargetSelected(RI_DEVICE_API_VK)) {
    handled = true;
    created = ri_vk_sampler_create(device, desc, &sampler);
  }
#endif
  RI_Assert(handled, "unhandled backend");
  if (!created) {
    memset(&sampler, 0, sizeof(sampler));
    return sampler;
  }

  /* The legacy wrap / filter summary carried on sampler descriptors. */
  static const uint8_t wrap[] = {RI_TEXTURE_WRAP_REPEAT, RI_TEXTURE_WRAP_REPEAT,
                                 RI_TEXTURE_WRAP_CLAMP_TO_EDGE, RI_TEXTURE_WRAP_CLAMP_TO_BORDER};
  sampler.wrapS = wrap[desc->addressU];
  sampler.wrapT = wrap[desc->addressV];
  sampler.wrapR = wrap[desc->addressW];
  sampler.filter = desc->magFilter != RI_SAMPLER_FILTER_LINEAR
                       ? RI_TEXTURE_FILTER_NEAREST
                       : (desc->mipFilter == RI_SAMPLER_FILTER_LINEAR ? RI_TEXTURE_FILTER_TRILINEAR
                                                                      : RI_TEXTURE_FILTER_BILINEAR);
  sampler.cookie = hash_random();
  return sampler;
}

bool ri_sampler_is_empty(const struct RISampler *sampler) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return sampler->vk.sampler == VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_SamplerIsEmpty(sampler);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return mtlc_sampler_state_is_nil(sampler->mtl.sampler);
#endif
  RI_Assert(false, "unhandled backend");
  return true;
}

bool ri_accel_structure_is_empty(const struct RIAccelStructure *accel) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return accel->vk.handle == VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_AccelStructureIsEmpty(accel);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return mtlc_acceleration_structure_is_nil(accel->mtl.structure);
#endif
  RI_Assert(false, "unhandled backend");
  return true;
}

/* ------------------------------------------------------------------ */
/* Queue                                                                */
/* ------------------------------------------------------------------ */

uint32_t ri_queue_get_flags(const struct RIQueue *queue) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return queue->mtl.flags;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // Flags are set at queue creation from D3D12_COMMAND_LIST_TYPE.
    return queue->d3d12.flags;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    const VkQueueFlags f = queue->vk.queueFlags;
    return (f & VK_QUEUE_GRAPHICS_BIT ? RI_QUEUE_GRAPHICS_BIT : 0) |
           (f & VK_QUEUE_COMPUTE_BIT ? RI_QUEUE_COMPUTE_BIT : 0) |
           (f & VK_QUEUE_TRANSFER_BIT ? RI_QUEUE_TRANSFER_BIT : 0) |
           (f & VK_QUEUE_SPARSE_BINDING_BIT ? RI_QUEUE_SPARSE_BINDING_BIT : 0) |
           (f & VK_QUEUE_VIDEO_DECODE_BIT_KHR ? RI_QUEUE_VIDEO_DECODE_BIT : 0) |
           (f & VK_QUEUE_VIDEO_ENCODE_BIT_KHR ? RI_QUEUE_VIDEO_ENCODE_BIT : 0) |
           (f & VK_QUEUE_PROTECTED_BIT ? RI_QUEUE_PROTECTED_BIT : 0) |
           (f & VK_QUEUE_OPTICAL_FLOW_BIT_NV ? RI_QUEUE_OPTICAL_FLOW_BIT_NV : 0);
  }
#endif
  RI_Assert(false, "unhandled backend");
  return 0;
}

/* ------------------------------------------------------------------ */
/* Barriers                                                             */
/* ------------------------------------------------------------------ */

#if (DEVICE_IMPL_VULKAN)

/* Barrier batches are small; anything past the stack arrays goes to the heap. */
#define RI_BARRIER_STACK 16

static void ri__barrier_stages(const struct RICmd *cmd, uint32_t beforeStages, uint32_t before,
                               uint32_t afterStages, uint32_t after, const char *what,
                               VkPipelineStageFlags2 *srcStage, VkAccessFlags2 *srcAccess,
                               VkPipelineStageFlags2 *dstStage, VkAccessFlags2 *dstAccess) {
  bool valid = true;
  *srcStage = ri_vk_RIStageBitsToVK(beforeStages, before, cmd->barrierCapabilities, &valid);
  if (!valid)
    RI_Fatal("Graphics", "RI: unsupported %s barrier source state/stage", what);
  *srcAccess = ri_vk_RISourceAccess(before, beforeStages);
  valid = true;
  *dstStage = ri_vk_RIStageBitsToVK(afterStages, after, cmd->barrierCapabilities, &valid);
  if (!valid)
    RI_Fatal("Graphics", "RI: unsupported %s barrier destination state/stage", what);
  *dstAccess = ri_vk_RIResourceStateToAccess(after);
}

#endif

void ri_cmd_resource_barrier(struct RICmd *cmd, uint32_t memoryBarrierNum,
                             const struct RIMemoryBarrier *memoryBarriers,
                             uint32_t bufferBarrierNum,
                             const struct RIBufferBarrier *bufferBarriers,
                             uint32_t textureBarrierNum,
                             const struct RITextureBarrier *textureBarriers) {
  if (memoryBarrierNum + bufferBarrierNum + textureBarrierNum == 0)
    return;

#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ResourceBarrier(cmd, memoryBarrierNum, memoryBarriers,
                          bufferBarrierNum, bufferBarriers,
                          textureBarrierNum, textureBarriers);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_ResourceBarrier(cmd, memoryBarrierNum, memoryBarriers,
                            bufferBarrierNum, bufferBarriers,
                            textureBarrierNum, textureBarriers);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkMemoryBarrier2 memStack[RI_BARRIER_STACK];
    VkBufferMemoryBarrier2 bufStack[RI_BARRIER_STACK];
    VkImageMemoryBarrier2 imgStack[RI_BARRIER_STACK];
    VkMemoryBarrier2 *mem = memoryBarrierNum <= RI_BARRIER_STACK
                                ? memStack
                                : (VkMemoryBarrier2 *)malloc(memoryBarrierNum * sizeof(*mem));
    VkBufferMemoryBarrier2 *buf =
        bufferBarrierNum <= RI_BARRIER_STACK
            ? bufStack
            : (VkBufferMemoryBarrier2 *)malloc(bufferBarrierNum * sizeof(*buf));
    VkImageMemoryBarrier2 *img =
        textureBarrierNum <= RI_BARRIER_STACK
            ? imgStack
            : (VkImageMemoryBarrier2 *)malloc(textureBarrierNum * sizeof(*img));

    for (uint32_t i = 0; i < memoryBarrierNum; i++) {
      const struct RIMemoryBarrier *src = &memoryBarriers[i];
      VkMemoryBarrier2 *dst = &mem[i];
      memset(dst, 0, sizeof(*dst));
      dst->sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
      ri__barrier_stages(cmd, src->beforeStages, src->before, src->afterStages, src->after,
                         "memory", &dst->srcStageMask, &dst->srcAccessMask, &dst->dstStageMask,
                         &dst->dstAccessMask);
    }

    for (uint32_t i = 0; i < bufferBarrierNum; i++) {
      const struct RIBufferBarrier *src = &bufferBarriers[i];
      VkBufferMemoryBarrier2 *dst = &buf[i];
      memset(dst, 0, sizeof(*dst));
      dst->sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
      ri__barrier_stages(cmd, src->beforeStages, src->before, src->afterStages, src->after,
                         "buffer", &dst->srcStageMask, &dst->srcAccessMask, &dst->dstStageMask,
                         &dst->dstAccessMask);
      dst->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      dst->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      dst->buffer = src->buffer->vk.buffer;
      dst->offset = src->offset;
      dst->size = src->size ? src->size : VK_WHOLE_SIZE;
    }

    for (uint32_t i = 0; i < textureBarrierNum; i++) {
      const struct RITextureBarrier *src = &textureBarriers[i];
      VkImageMemoryBarrier2 *dst = &img[i];
      memset(dst, 0, sizeof(*dst));
      dst->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
      ri__barrier_stages(cmd, src->beforeStages, src->before, src->afterStages, src->after,
                         "image", &dst->srcStageMask, &dst->srcAccessMask, &dst->dstStageMask,
                         &dst->dstAccessMask);
      dst->oldLayout = ri_vk_RIResourceStateToImageLayoutForAspect(src->before, src->aspect);
      dst->newLayout = ri_vk_RIResourceStateToImageLayoutForAspect(src->after, src->aspect);
      dst->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      dst->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      dst->image = src->texture->vk.image;
      dst->subresourceRange.aspectMask = ri_vk_RIBarrierAspectToVK(src->aspect);
      dst->subresourceRange.baseMipLevel = src->baseMip;
      dst->subresourceRange.levelCount = src->mipCount ? src->mipCount : VK_REMAINING_MIP_LEVELS;
      dst->subresourceRange.baseArrayLayer = src->baseLayer;
      dst->subresourceRange.layerCount =
          src->layerCount ? src->layerCount : VK_REMAINING_ARRAY_LAYERS;
    }

    VkDependencyInfo dependencyInfo = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependencyInfo.memoryBarrierCount = memoryBarrierNum;
    dependencyInfo.pMemoryBarriers = mem;
    dependencyInfo.bufferMemoryBarrierCount = bufferBarrierNum;
    dependencyInfo.pBufferMemoryBarriers = buf;
    dependencyInfo.imageMemoryBarrierCount = textureBarrierNum;
    dependencyInfo.pImageMemoryBarriers = img;
    vkCmdPipelineBarrier2(cmd->vk.cmd, &dependencyInfo);

    if (mem != memStack)
      free(mem);
    if (buf != bufStack)
      free(buf);
    if (img != imgStack)
      free(img);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_bind_vertex_buffers(struct RICmd *cmd, uint32_t firstBinding, uint32_t count,
                                struct RIBuffer *const *buffers, const RIDeviceSize *offsets) {
  RI_Assert(count <= RI_MAX_VERTEX_BINDINGS);
  RI_Assert(buffers || count == 0);
  if (count == 0)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_BindVertexBuffers(cmd, firstBinding, count, buffers, offsets);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // A NULL `offsets` means all zero, as on the Vulkan path below.
    static const uint64_t zeroOffsets[RI_MAX_VERTEX_BINDINGS] = {0};
    RID3D12_BindVertexBuffers(cmd, firstBinding, count, buffers,
                              offsets ? offsets : zeroOffsets,
                              cmd->d3d12.vertexBindingStrides);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    static const VkDeviceSize zeroOffsets[RI_MAX_VERTEX_BINDINGS] = {0};
    VkBuffer vkBufs[RI_MAX_VERTEX_BINDINGS];
    for (uint32_t i = 0; i < count; ++i)
      vkBufs[i] = buffers[i] ? buffers[i]->vk.buffer : VK_NULL_HANDLE;
    vkCmdBindVertexBuffers(cmd->vk.cmd, firstBinding, count, vkBufs,
                           offsets ? offsets : zeroOffsets);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

/* ------------------------------------------------------------------ */
/* Host-owned Vulkan objects                                            */
/* ------------------------------------------------------------------ */

#if (DEVICE_IMPL_VULKAN)

/* Every wrapper gets a fresh random cookie: Vulkan may hand a destroyed object's
 * handle value to a new object, so the handle is not a safe identity for the
 * descriptor-set cache. The host should therefore wrap once per object lifetime
 * and keep the wrapper; wrapping the same handle every frame defeats the cache. */

struct RIBuffer ri_buffer_wrap_vk(VkBuffer buffer, void *mappedAddress) {
  struct RIBuffer result;
  memset(&result, 0, sizeof(result));
  result.vk.buffer = buffer;
  result.vk.borrowed = 1;
  result.mappedAddress = mappedAddress;
  result.cookie = hash_random();
  return result;
}

struct RITexture ri_texture_wrap_vk(VkImage image, uint32_t format, enum RITextureType_e type) {
  struct RITexture result;
  memset(&result, 0, sizeof(result));
  result.vk.image = image;
  result.vk.borrowed = 1;
  result.format = format;
  result.type = (uint32_t)type;
  result.cookie = hash_random();
  return result;
}

struct RITextureView ri_texture_view_wrap_vk(VkImageView view, const struct RITexture *resource,
                                             const struct RITextureViewDesc *desc) {
  struct RITextureView result;
  memset(&result, 0, sizeof(result));
  result.vk.image = view;
  result.vk.borrowed = 1;
  result.resource = resource;
  result.dimension = resource ? resource->type : (uint32_t)RI_TEXTURE_2D;
  result.format = desc->format;
  result.viewType = (uint32_t)desc->viewType;
  result.baseMip = desc->baseMip;
  result.mipNum = desc->mipNum;
  result.baseLayer = desc->baseLayer;
  result.layerNum = desc->layerNum;
  result.cookie = hash_random();
  return result;
}

struct RIAccelStructure ri_accel_wrap_vk(VkAccelerationStructureKHR handle,
                                         enum RIAccelStructureType_e type) {
  struct RIAccelStructure result;
  memset(&result, 0, sizeof(result));
  result.type = type;
  result.vk.handle = handle;
  result.vk.borrowed = 1;
  result.cookie = hash_random();
  return result;
}

struct RICmd ri_cmd_wrap_vk(struct RIDevice *device, VkCommandBuffer cmd) {
  struct RICmd result;
  memset(&result, 0, sizeof(result));
  result.barrierCapabilities.rayTracingPipelineEnabled = device->rayTracingPipelineEnabled;
  result.barrierCapabilities.accelerationStructureEnabled = device->accelerationStructureEnabled;
  result.vk.cmd = cmd;
  result.vk.borrowed = 1;
  return result;
}

#endif
