#include "ri_platform.h"
#include "ri_renderer.h" // VK_ConfigureBufferQueueFamilies, RI_QUEUE_LEN
#include "ri_types.h"
#include "ri_vk.h" // ri_vk_RIBufferUsageToVK
#if (DEVICE_IMPL_MTL)
#include "mtl/ri_mtl.h"
#include "mtl/ri_mtl_internal.h"
#endif

void ri_buffer_set_debug_object_name(struct RIBuffer *self, struct RIDevice *device, const char *name) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_SetBufferDebugName(device, self, name);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (vkSetDebugUtilsObjectNameEXT && self->vk.buffer) {
      VkDebugUtilsObjectNameInfoEXT nameInfo = {
          VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, NULL,
          VK_OBJECT_TYPE_BUFFER, (uint64_t)self->vk.buffer, name};
      VK_WrapResult(vkSetDebugUtilsObjectNameEXT(device->vk.device, &nameInfo));
    }
    // Name the allocation too, not just the VkBuffer. VMA copies the string.
    if (self->vk.allocation && name)
      vmaSetAllocationName(device->vk.vmaAllocator, self->vk.allocation, name);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_SetBufferDebugName(device, self, name);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}
void ri_buffer_dispose(struct RIBuffer *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    RIMTL_DisposeBuffer(device, self);
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.buffer && !self->vk.borrowed)
      vkDestroyBuffer(device->vk.device, self->vk.buffer, NULL);
    if (self->vk.allocation && !self->vk.borrowed)
      vmaFreeMemory(device->vk.vmaAllocator, self->vk.allocation);
    self->vk.borrowed = 0;
    self->vk.buffer = VK_NULL_HANDLE;
    self->vk.allocation = NULL;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    RID3D12_DisposeBuffer(device, self);
#endif
  self->mappedAddress = NULL;
  self->cookie = 0;
}

struct RIBuffer ri_buffer_create(struct RIDevice *device,
                                 const struct RIBufferDesc *desc,
                                 hash_t hash) {
  struct RIBuffer buf = {0};
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    buf.cookie = (hash ? hash : hash_random());
    if (RIMTL_CreateBuffer(device, desc, &buf) != RI_SUCCESS)
      return (struct RIBuffer){0};
    return buf;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    uint32_t queueFamilies[RI_QUEUE_LEN] = {0};
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    VK_ConfigureBufferQueueFamilies(&bci, device->queues, RI_QUEUE_LEN,
                                    queueFamilies, RI_QUEUE_LEN);
    bci.size = desc->size;
    bci.usage = ri_vk_RIBufferUsageToVK(desc->usage);

    VmaAllocationCreateInfo aci = {0};
    if (desc->location == RI_MEMORY_HOST_UPLOAD) {
      aci.usage = VMA_MEMORY_USAGE_AUTO;
      aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    } else if (desc->location == RI_MEMORY_HOST_READBACK) {
      aci.usage = VMA_MEMORY_USAGE_AUTO;
      aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                  VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    } else {
      aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    }

    VmaAllocationInfo allocationInfo = {0};
    bool created = false;
    if (desc->alignment > 0) {
      created = VK_WrapResult(vmaCreateBufferWithAlignment(
          device->vk.vmaAllocator, &bci, &aci, desc->alignment, &buf.vk.buffer,
          &buf.vk.allocation, &allocationInfo));
    } else {
      created = VK_WrapResult(
          vmaCreateBuffer(device->vk.vmaAllocator, &bci, &aci, &buf.vk.buffer,
                          &buf.vk.allocation, &allocationInfo));
    }
    if (!created)
      return (struct RIBuffer){0};
    buf.mappedAddress = (desc->location == RI_MEMORY_HOST_UPLOAD ||
                         desc->location == RI_MEMORY_HOST_READBACK)
                            ? allocationInfo.pMappedData
                            : NULL;
    buf.cookie = (hash ? hash : hash_random());
    return buf;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // Stamp the cookie before backend registration so the D3D12 registry can
    // deduplicate by the caller's stable identity plus native resource.
    buf.cookie = (hash ? hash : hash_random());
    if (RID3D12_CreateBuffer(device, desc, &buf) != RI_SUCCESS)
      return (struct RIBuffer){0};
    return buf;
  }
#endif
  (void)device;
  (void)desc;
  RI_Assert(false, "unhandled backend");
  return (struct RIBuffer){0};
}

uint64_t ri_buffer_get_device_handle(struct RIBuffer *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    if (self->mtl.resident)
      RIMTL_ResidencyAddressed(device, self->mtl.buffer.obj);
    return self->mtl.gpuAddress; // 0 below Metal 3, where BDA is unavailable
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (!self->vk.buffer)
      return 0;
    VkBufferDeviceAddressInfo info = {
        VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = self->vk.buffer;
    return vkGetBufferDeviceAddress(device->vk.device, &info);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_BufferGpuAddress(device, self);
#endif
  RI_Assert(false, "unhandled backend");
  return 0;
}

uint64_t ri_buffer_get_shader_resource_handle(const struct RIBuffer *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Metal shaders read geometry through raw device pointers, as Vulkan BDA.
    if (self->mtl.resident)
      RIMTL_ResidencyAddressed(device, self->mtl.buffer.obj);
    return self->mtl.gpuAddress;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    // Preserve the existing Vulkan BDA geometry path exactly. The const
    // façade is safe because vkGetBufferDeviceAddress does not mutate the
    // RIBuffer; GetDeviceHandle owns the backend implementation.
    return ri_buffer_get_device_handle((struct RIBuffer *)self, device);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.resource || self->d3d12.shaderResourceIndex == UINT32_MAX)
      return 0;
    // Zero is the missing-stream sentinel; the shader subtracts one from the
    // upper word when decoding the raw SRV index.
    return ((uint64_t)self->d3d12.shaderResourceIndex + 1ull) << 32;
  }
#endif
  RI_Assert(false, "unhandled backend");
  return 0;
}

void ri_buffer_flush_mapped_range(struct RIBuffer *self, struct RIDevice *device, uint64_t offset,
                                uint64_t size) {
  if (ri_buffer_is_empty(self) || self->mappedAddress == NULL)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_FlushBufferRange(device, self, offset, size);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vmaFlushAllocation(device->vk.vmaAllocator, self->vk.allocation, offset,
                       size == 0 ? VK_WHOLE_SIZE : size);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    RID3D12_FlushBufferRange(device, self, offset, size);
#endif
}

void ri_buffer_invalidate_mapped_range(struct RIBuffer *self, struct RIDevice *device, uint64_t offset,
                                     uint64_t size) {
  if (ri_buffer_is_empty(self) || self->mappedAddress == NULL)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_InvalidateBufferRange(device, self, offset, size);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vmaInvalidateAllocation(device->vk.vmaAllocator, self->vk.allocation, offset,
                            size == 0 ? VK_WHOLE_SIZE : size);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    RID3D12_InvalidateBufferRange(device, self, offset, size);
#endif
}
