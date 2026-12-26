#include "ri_command_ring_buffer.h"

#include "ri_renderer.h"

void ri_command_ring_buffer_init(struct RICommandRingBuffer *self, struct RIDevice *device,
                                 struct RIQueue *queue, uint32_t poolCount, uint32_t cmdPerPool,
                                 bool syncPrimitives) {
  RI_Assert(poolCount > 0 && poolCount <= RI_COMMAND_RING_POOL_COUNT);
  RI_Assert(cmdPerPool > 0 && cmdPerPool <= RI_COMMAND_RING_CMD_PER_POOL);
  memset(self, 0, sizeof(*self));
  self->poolCount = poolCount;
  self->cmdPerPool = cmdPerPool;
  self->syncPrimitive = syncPrimitives;

  for (uint32_t poolIdx = 0; poolIdx < poolCount; poolIdx++) {
    ri_pool_init(&self->pools[poolIdx], device, queue);
    for (uint32_t cmdIdx = 0; cmdIdx < cmdPerPool; cmdIdx++) {
      ri_cmd_init(&self->cmds[poolIdx][cmdIdx], device, &self->pools[poolIdx]);
#if (DEVICE_IMPL_VULKAN)
      if (RIIsTargetSelected(RI_DEVICE_API_VK) && syncPrimitives) {
        VkSemaphoreCreateInfo semaphoreCreateInfo = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_WrapResult(vkCreateSemaphore(device->vk.device, &semaphoreCreateInfo, NULL,
                                        &self->vk.semaphores[poolIdx][cmdIdx]));

        // Created signalled so the first wait on a never-submitted slot returns.
        VkFenceCreateInfo fenceCreateInfo = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceCreateInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VK_WrapResult(vkCreateFence(device->vk.device, &fenceCreateInfo, NULL,
                                    &self->vk.fences[poolIdx][cmdIdx]));
      }
#endif
    }
  }
}

void ri_command_ring_buffer_dispose(struct RICommandRingBuffer *self, struct RIDevice *device) {
  for (uint32_t poolIdx = 0; poolIdx < self->poolCount; poolIdx++) {
    for (uint32_t cmdIdx = 0; cmdIdx < self->cmdPerPool; cmdIdx++) {
      ri_cmd_dispose(&self->cmds[poolIdx][cmdIdx], device);
#if (DEVICE_IMPL_VULKAN)
      if (RIIsTargetSelected(RI_DEVICE_API_VK) && self->syncPrimitive) {
        vkDestroySemaphore(device->vk.device, self->vk.semaphores[poolIdx][cmdIdx], NULL);
        vkDestroyFence(device->vk.device, self->vk.fences[poolIdx][cmdIdx], NULL);
      }
#endif
    }
    ri_pool_dispose(&self->pools[poolIdx], device);
  }
  memset(self, 0, sizeof(*self));
}

void ri_command_ring_buffer_rewind(struct RICommandRingBuffer *self, uint32_t poolIndex) {
  self->poolIndex = poolIndex % self->poolCount;
  self->cmdIndex = 0;
  self->fenceIndex = 0;
}

void ri_command_ring_buffer_advance(struct RICommandRingBuffer *self) {
  self->poolIndex = (self->poolIndex + 1) % self->poolCount;
  self->cmdIndex = 0;
  self->fenceIndex = 0;
}

struct RICommandRingElement ri_command_ring_buffer_acquire(struct RICommandRingBuffer *self,
                                                           struct RIDevice *device,
                                                           uint32_t numCmds) {
  (void)device;
  struct RICommandRingElement result;
  memset(&result, 0, sizeof(result));

  RI_Assert(numCmds <= self->cmdPerPool);
  RI_Assert(numCmds + self->cmdIndex <= self->cmdPerPool);

  result.cmds = &self->cmds[self->poolIndex][self->cmdIndex];
  result.numCmds = numCmds;
  result.pool = &self->pools[self->poolIndex];
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && self->syncPrimitive) {
    // One fence/semaphore pair per acquire, not per command buffer.
    result.vk.semaphore = self->vk.semaphores[self->poolIndex][self->fenceIndex];
    result.vk.fence = self->vk.fences[self->poolIndex][self->fenceIndex];
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    result.d3d12.backingFence = &self->d3d12.fences[self->poolIndex];
    result.d3d12.backingValue = &self->d3d12.values[self->poolIndex];
    result.d3d12.fence = *result.d3d12.backingFence;
    result.d3d12.value = *result.d3d12.backingValue;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    result.mtl.backingEvent = &self->mtl.events[self->poolIndex];
    result.mtl.backingValue = &self->mtl.values[self->poolIndex];
    result.mtl.event = *result.mtl.backingEvent;
    result.mtl.value = *result.mtl.backingValue;
  }
#endif

  self->fenceIndex += 1;
  self->cmdIndex += numCmds;
  return result;
}
