#ifndef RI_DEFERRED_FREE_H
#define RI_DEFERRED_FREE_H

/* Frame-delayed destruction. A resource the GPU may still be reading is pushed
 * here instead of being destroyed; its callback runs once `framesInFlight` later
 * frames have begun, i.e. after every frame that could reference it has retired.
 * Not thread safe: push and advance from the render thread. */

#include <stdint.h>

struct RIDevice;

typedef void (*RIDeferredFreeFn)(struct RIDevice *device, void *payload);

struct RIDeferredFreeItem {
  uint64_t frame;
  RIDeferredFreeFn fn;
  void *payload;
};

struct RIDeferredFree {
  uint64_t frame;                   /* current frame number */
  uint32_t framesInFlight;          /* delay, in frames; 0 behaves as 1 */
  struct RIDeferredFreeItem *items; /* stb_ds array, oldest first */
};

void ri_deferred_free_init(struct RIDeferredFree *queue, uint32_t framesInFlight);
/* Queue fn(device, payload) for a later frame. */
void ri_deferred_free_push(struct RIDeferredFree *queue, RIDeferredFreeFn fn, void *payload);
/* Call once at the start of each frame: runs every callback that is now safe. */
void ri_deferred_free_advance(struct RIDeferredFree *queue, struct RIDevice *device);
/* Runs everything still queued. The caller must have idled the device first. */
void ri_deferred_free_dispose(struct RIDeferredFree *queue, struct RIDevice *device);

#endif
