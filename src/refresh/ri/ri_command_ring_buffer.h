#ifndef RI_COMMAND_RING_BUFFER_H
#define RI_COMMAND_RING_BUFFER_H

// Depends on the command types (RICmd/RIPool/RIQueue) and the device (RIDevice +
// RIIsTargetSelected / VK_WrapResult) directly, not the umbrella — RITypes.h
// includes THIS header, so pulling the umbrella back in would be a cycle.
#include "ri_command.h"
#include "ri_platform.h"
#include "ri_device.h"
#include <string.h>

// Compile-time maximums; runtime poolCount/cmdPerPool are passed to
// RICommandRingBuffer::init.
#define RI_COMMAND_RING_POOL_COUNT 8
/* Sizes arrays inside RICommandRingBuffer: override it for the whole build (a
 * PUBLIC compile definition of the ri target), never per translation unit. */
#ifndef RI_COMMAND_RING_CMD_PER_POOL
#define RI_COMMAND_RING_CMD_PER_POOL 32
#endif

struct RICommandRingElement {
  // Blocks until the element's fence signals (no-op without sync primitives).
  struct RICmd *cmds;
  uint32_t numCmds;
  struct RIPool *pool;
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkSemaphore semaphore;
      VkFence fence;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      // Borrowed from RIQueue::d3d12.fence — captured on a successful submit
      // shared by every element in the pool. The monotonic value covers every
      // successful submit using that pool before it is reset. Value 0 means
      // the pool has not been submitted yet, so wait() no-ops.
      // The ring buffer never releases this pointer.
      ID3D12Fence *fence;
      uint64_t value;
      ID3D12Fence **backingFence;
      uint64_t *backingValue;
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      // Same scheme as d3d12: a borrowed queue event plus the value the last
      // submit through this pool signals. Value 0 = never submitted.
      struct mtlc_shared_event event;
      uint64_t value;
      struct mtlc_shared_event *backingEvent;
      uint64_t *backingValue;
    } mtl;
#endif
  };
};

struct RICommandRingBuffer {
  uint32_t poolIndex;
  uint32_t cmdIndex;
  uint32_t fenceIndex;

  uint32_t poolCount;
  uint32_t cmdPerPool;
  bool syncPrimitive;

  struct RIPool pools[RI_COMMAND_RING_POOL_COUNT];
  struct RICmd cmds[RI_COMMAND_RING_POOL_COUNT][RI_COMMAND_RING_CMD_PER_POOL];

  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkFence fences[RI_COMMAND_RING_POOL_COUNT][RI_COMMAND_RING_CMD_PER_POOL];
      VkSemaphore semaphores[RI_COMMAND_RING_POOL_COUNT][RI_COMMAND_RING_CMD_PER_POOL];
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      // One borrowed monotonic completion token per pool. Each acquired
      // element in a pool binds to the same token so its wait covers all
      // successful submissions made through that pool before reset.
      ID3D12Fence *fences[RI_COMMAND_RING_POOL_COUNT];
      uint64_t values[RI_COMMAND_RING_POOL_COUNT];
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      struct mtlc_shared_event events[RI_COMMAND_RING_POOL_COUNT];
      uint64_t values[RI_COMMAND_RING_POOL_COUNT];
    } mtl;
#endif
  };
};


/* Blocks until the work submitted with this element has finished. */
void ri_command_ring_element_wait(struct RICommandRingElement *element, struct RIDevice *device);

/* `poolCount` <= RI_COMMAND_RING_POOL_COUNT, `cmdPerPool` <= RI_COMMAND_RING_CMD_PER_POOL.
 * `syncPrimitives` creates a fence and semaphore per command slot (Vulkan). */
void ri_command_ring_buffer_init(struct RICommandRingBuffer *ring, struct RIDevice *device,
                                 struct RIQueue *queue, uint32_t poolCount, uint32_t cmdPerPool,
                                 bool syncPrimitives);
void ri_command_ring_buffer_dispose(struct RICommandRingBuffer *ring, struct RIDevice *device);
/* Points the ring at `poolIndex` and makes all of that pool's slots available again.
 * For a host that ties pools to its own frame index. The caller guarantees that
 * nothing recorded from that pool is still pending. */
void ri_command_ring_buffer_rewind(struct RICommandRingBuffer *ring, uint32_t poolIndex);
/* Moves to the next pool; call once per frame. */
void ri_command_ring_buffer_advance(struct RICommandRingBuffer *ring);
struct RICommandRingElement ri_command_ring_buffer_acquire(struct RICommandRingBuffer *ring,
                                                           struct RIDevice *device,
                                                           uint32_t numCmds);

#endif
