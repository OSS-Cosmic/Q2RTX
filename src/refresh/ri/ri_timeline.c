#include "ri_timeline.h"
#include "ri_device.h"
#include "ri_platform.h"


void ri_timeline_init(struct RITimeline *self, struct RIDevice *device) {
  self->signalValue = 0;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    self->mtl.event = mtlc_device_new_shared_event(device->mtl.device);
    if (!mtlc_shared_event_is_nil(self->mtl.event))
      mtlc_shared_event_set_signaled_value(self->mtl.event, 0);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    self->d3d12.fence = NULL;
    self->d3d12.event = NULL;
    if (!D3D12_WrapResult(ID3D12Device_CreateFence(
            device->d3d12.device, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence,
            (void **)&self->d3d12.fence))) {
      self->d3d12.fence = NULL;
      return;
    }
    self->d3d12.event = CreateEventEx(NULL, NULL, CREATE_EVENT_MANUAL_RESET,
                                      EVENT_MODIFY_STATE | SYNCHRONIZE);
    if (!self->d3d12.event) {
      RI_Info("Graphics", "RI: failed to create D3D12 timeline event");
      ID3D12Fence_Release(self->d3d12.fence);
      self->d3d12.fence = NULL;
    }
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    self->vk.semaphore = VK_NULL_HANDLE;
    VkSemaphoreTypeCreateInfo timelineInfo = {
        VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    timelineInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timelineInfo.initialValue = 0;
    VkSemaphoreCreateInfo createInfo = {
        VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    createInfo.pNext = &timelineInfo;
    VK_WrapResult(
        vkCreateSemaphore(device->vk.device, &createInfo, NULL, &self->vk.semaphore));
    return;
  }
#endif
}

void ri_timeline_dispose(struct RITimeline *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)device;
    if (!mtlc_shared_event_is_nil(self->mtl.event))
      mtlc_shared_event_release(self->mtl.event);
    self->mtl.event = mtlc_shared_event_from_id(NULL);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (self->d3d12.fence) {
      ID3D12Fence_Release(self->d3d12.fence);
      self->d3d12.fence = NULL;
    }
    if (self->d3d12.event) {
      CloseHandle(self->d3d12.event);
      self->d3d12.event = NULL;
    }
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.semaphore) {
      vkDestroySemaphore(device->vk.device, self->vk.semaphore, NULL);
      self->vk.semaphore = VK_NULL_HANDLE;
    }
  }
#else
  (void)device;
#endif
}

uint64_t ri_timeline_completed(const struct RITimeline *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)device;
    return mtlc_shared_event_is_nil(self->mtl.event)
               ? 0
               : mtlc_shared_event_signaled_value(self->mtl.event);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    uint64_t value =
        self->d3d12.fence ? ID3D12Fence_GetCompletedValue(self->d3d12.fence) : 0;
    if (value == UINT64_MAX)
      RI_Warning("Graphics", false, "RI: D3D12 timeline detected device removal");
    return value;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    uint64_t value = 0;
    if (!VK_WrapResult(vkGetSemaphoreCounterValue(device->vk.device,
                                                  self->vk.semaphore, &value)))
      return 0;
    return value;
  }
#endif
  (void)device;
  return 0;
}

void ri_timeline_wait(const struct RITimeline *self, struct RIDevice *device, uint64_t value) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)device;
    if (mtlc_shared_event_is_nil(self->mtl.event))
      return;
    // Wait in bounded slices so a hung GPU shows up in the log instead of
    // as a silent freeze.
    uint32_t slices = 0;
    while (!mtlc_shared_event_wait_until_signaled_value(self->mtl.event, value, 1000))
      if (++slices % 5 == 0)
        RI_Warning("Graphics", false, "RI MTL: timeline wait for %llu still pending after %us",
                   (unsigned long long)value, slices);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.fence ||
        ID3D12Fence_GetCompletedValue(self->d3d12.fence) >= value)
      return;
    if (!D3D12_WrapResult(ID3D12Fence_SetEventOnCompletion(
            self->d3d12.fence, value, self->d3d12.event))) {
      RI_Warning("Graphics", false, "RI: failed to set D3D12 timeline wait event");
      return;
    }
    WaitForSingleObject(self->d3d12.event, INFINITE);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkSemaphoreWaitInfo waitInfo = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    waitInfo.semaphoreCount = 1;
    waitInfo.pSemaphores = &self->vk.semaphore;
    waitInfo.pValues = &value;
    VK_WrapResult(vkWaitSemaphores(device->vk.device, &waitInfo, UINT64_MAX));
    return;
  }
#endif
  (void)device;
  (void)value;
}

