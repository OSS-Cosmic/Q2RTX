#include "ri_types.h"
#include "ri_platform.h"


void ri_accel_structure_dispose(struct RIAccelStructure *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DisposeAccelStructure(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_DisposeAccelStructure(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.handle != VK_NULL_HANDLE && !self->vk.borrowed) {
      vkDestroyAccelerationStructureKHR(device->vk.device, self->vk.handle, NULL);
      self->vk.handle = VK_NULL_HANDLE;
    }
  }
#endif
}

void ri_accel_structure_set_debug_object_name(struct RIAccelStructure *self, struct RIDevice *device,
                                            const char *name) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_SetAccelStructureDebugName(device, self, name);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (vkSetDebugUtilsObjectNameEXT && self->vk.handle && name) {
      VkDebugUtilsObjectNameInfoEXT nameInfo = {
          VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, NULL,
          VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, (uint64_t)self->vk.handle, name};
      VK_WrapResult(vkSetDebugUtilsObjectNameEXT(device->vk.device, &nameInfo));
    }
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_SetAccelStructureDebugName(device, self, name);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}


