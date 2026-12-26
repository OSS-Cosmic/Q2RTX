#ifndef RI_TIMELINE_H
#define RI_TIMELINE_H

#include "ri_preamble.h"

#include <stdint.h>

struct RIDevice;


struct RITimeline {
  uint64_t signalValue;
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkSemaphore semaphore;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12Fence *fence; // owned; init creates, dispose releases
      HANDLE event;       // owned; manual-reset Win32 event for wait()
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      struct mtlc_shared_event event; // owned; init creates, dispose releases
    } mtl;
#endif
  };
};


void ri_timeline_init(struct RITimeline *timeline, struct RIDevice *device);
void ri_timeline_dispose(struct RITimeline *timeline, struct RIDevice *device);
/* Reserves the next value to signal. */
static inline uint64_t ri_timeline_next(struct RITimeline *timeline) {
  return ++timeline->signalValue;
}
/* The last value handed out by ri_timeline_next. */
static inline uint64_t ri_timeline_pending(const struct RITimeline *timeline) {
  return timeline->signalValue;
}
/* The highest value the GPU has signalled so far. */
uint64_t ri_timeline_completed(const struct RITimeline *timeline, struct RIDevice *device);
void ri_timeline_wait(const struct RITimeline *timeline, struct RIDevice *device, uint64_t value);

#endif
