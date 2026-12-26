/* CPU-only checks of the per-frame segment allocator. */
#include <stdio.h>

#include "ri_segment_alloc.h"

static int g_failed;
#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
      g_failed = 1;                                                              \
    }                                                                            \
  } while (0)

int main(void) {
  struct RISegmentAlloc alloc;
  const struct RISegmentAllocDesc desc = {4, 2, 100};
  ri_segment_alloc_init(&alloc, &desc);
  struct RISegmentReq req;

  /* Frame 1: two requests are laid out back to back. */
  CHECK(ri_segment_alloc_request(&alloc, 1, 40, &req));
  CHECK(req.elementOffset == 0 && req.numElements == 40 && req.elementStride == 4);
  CHECK(ri_segment_alloc_request(&alloc, 1, 40, &req));
  CHECK(req.elementOffset == 40);

  /* Frame 2: 30 does not fit in the 20 left before the end, and frame 1 is still
   * live, so the request must fail rather than overwrite it. */
  CHECK(!ri_segment_alloc_request(&alloc, 2, 30, &req));
  CHECK(ri_segment_alloc_request(&alloc, 2, 20, &req));
  CHECK(req.elementOffset == 80);

  /* Frame 3: frame 1 (2 segments old) is reclaimed, so its space is reusable. */
  CHECK(ri_segment_alloc_request(&alloc, 3, 60, &req));
  CHECK(req.elementOffset == 0);

  /* Larger than the whole ring: never satisfiable. */
  CHECK(!ri_segment_alloc_request(&alloc, 3, 101, &req));

  /* A range is contiguous: with 5 elements free before the end, a request for 20
   * forfeits that tail and restarts at 0. */
  ri_segment_alloc_init(&alloc, &desc);
  CHECK(ri_segment_alloc_request(&alloc, 1, 90, &req));
  CHECK(ri_segment_alloc_request(&alloc, 3, 5, &req));
  CHECK(req.elementOffset == 90);
  CHECK(ri_segment_alloc_request(&alloc, 5, 20, &req));
  CHECK(req.elementOffset == 0);

  if (!g_failed)
    printf("ri_segment_alloc: ok\n");
  return g_failed;
}
