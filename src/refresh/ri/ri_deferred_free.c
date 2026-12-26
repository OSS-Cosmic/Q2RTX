#include "ri_deferred_free.h"

#include <stddef.h>

#include "ri_stb_ds.h"

void ri_deferred_free_init(struct RIDeferredFree *queue, uint32_t framesInFlight) {
  queue->frame = 0;
  queue->framesInFlight = framesInFlight;
  queue->items = NULL;
}

void ri_deferred_free_push(struct RIDeferredFree *queue, RIDeferredFreeFn fn, void *payload) {
  const struct RIDeferredFreeItem item = {queue->frame, fn, payload};
  arrput(queue->items, item);
}

static void ri__deferred_free_run(struct RIDeferredFree *queue, struct RIDevice *device,
                                  size_t count) {
  /* Callbacks may push again, which can reallocate `items`: index, never hold a pointer. */
  for (size_t i = 0; i < count; i++) {
    const struct RIDeferredFreeItem item = queue->items[i];
    item.fn(device, item.payload);
  }
  if (count > 0)
    arrdeln(queue->items, 0, count);
}

void ri_deferred_free_advance(struct RIDeferredFree *queue, struct RIDevice *device) {
  const uint64_t delay = queue->framesInFlight ? queue->framesInFlight : 1;
  queue->frame++;
  size_t ready = 0;
  const size_t total = (size_t)arrlen(queue->items);
  while (ready < total && queue->items[ready].frame + delay <= queue->frame)
    ready++;
  ri__deferred_free_run(queue, device, ready);
}

void ri_deferred_free_dispose(struct RIDeferredFree *queue, struct RIDevice *device) {
  /* Loop: a callback may queue further work. */
  while (arrlen(queue->items) > 0)
    ri__deferred_free_run(queue, device, (size_t)arrlen(queue->items));
  arrfree(queue->items);
  queue->items = NULL;
}
