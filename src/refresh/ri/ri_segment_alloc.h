#ifndef RI_SEGMENT_ALLOC_H
#define RI_SEGMENT_ALLOC_H

/* Per-frame ring sub-allocator. Elements requested in a frame are grouped into a
 * segment; a segment is reclaimed once `numSegments` frames have passed, so the GPU
 * is done reading it. The backing storage (a buffer of maxElements * elementStride
 * bytes) belongs to the caller; this only hands out element ranges. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ri_platform.h"

#define RI_SEGMENT_ALLOC_MAX_SEGMENTS 16

struct RISegmentAllocDesc {
  uint16_t elementStride;
  uint16_t numSegments; /* 1..RI_SEGMENT_ALLOC_MAX_SEGMENTS */
  uint32_t maxElements; /* element count; requests can exceed 65535 */
};

struct RISegmentReq {
  uint16_t elementStride;
  uint32_t elementOffset;
  uint32_t numElements;
};

struct RISegment {
  uint64_t frameNum;
  size_t numElements; /* size of the generation */
};

struct RISegmentAlloc {
  uint16_t elementStride;
  uint16_t numSegments;
  uint32_t maxElements;

  int16_t tail;
  int16_t head;
  uint32_t numElements;
  size_t elementOffset;
  struct RISegment segment[RI_SEGMENT_ALLOC_MAX_SEGMENTS];
};

/* Must be called before the first request; a zeroed struct is not valid. */
void ri_segment_alloc_init(struct RISegmentAlloc *alloc, const struct RISegmentAllocDesc *desc);

/* Reserves a contiguous run of `numElements` for frame `frameIndex`. Returns false
 * when the ring has no room; the caller must then grow its backing storage and
 * re-init. `frameIndex` must never decrease. */
bool ri_segment_alloc_request(struct RISegmentAlloc *alloc, uint32_t frameIndex,
                              size_t numElements, struct RISegmentReq *req);

static inline bool IsRISegmentBufferContinous(size_t currentOffset, size_t currentNumElements,
                                              size_t nextOffset) {
  return currentOffset + currentNumElements == nextOffset;
}

#endif
