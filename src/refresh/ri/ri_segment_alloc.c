#include "ri_segment_alloc.h"

#include <string.h>

void ri_segment_alloc_init(struct RISegmentAlloc *alloc, const struct RISegmentAllocDesc *desc) {
  RI_Assert(desc);
  memset(alloc, 0, sizeof(*alloc));
  alloc->elementStride = desc->elementStride;
  alloc->tail = 0;
  alloc->head = 1;
  alloc->numSegments = desc->numSegments;
  alloc->maxElements = desc->maxElements;
  RI_Assert(alloc->numSegments != 0);
  RI_Assert(alloc->numSegments <= RI_SEGMENT_ALLOC_MAX_SEGMENTS);
  RI_Assert(alloc->elementStride > 0);
}

bool ri_segment_alloc_request(struct RISegmentAlloc *alloc, uint32_t frameIndex,
                              size_t reqElements, struct RISegmentReq *req) {
  struct RISegment *segment = alloc->segment;
  if (alloc->maxElements == 0)
    return false;

  /* Reclaim segments old enough that no frame in flight still reads them. */
  while (alloc->tail != alloc->head &&
         frameIndex >= (segment[alloc->tail].frameNum + alloc->numSegments)) {
    RI_Assert(alloc->numElements >= segment[alloc->tail].numElements);
    alloc->numElements -= (uint32_t)segment[alloc->tail].numElements;
    alloc->elementOffset =
        (alloc->elementOffset + segment[alloc->tail].numElements) % alloc->maxElements;
    segment[alloc->tail].numElements = 0;
    segment[alloc->tail].frameNum = 0;
    alloc->tail = (int16_t)((alloc->tail + 1) % RI_SEGMENT_ALLOC_MAX_SEGMENTS);
  }

  if (frameIndex != segment[alloc->head].frameNum) {
    alloc->head = (int16_t)((alloc->head + 1) % RI_SEGMENT_ALLOC_MAX_SEGMENTS);
    segment[alloc->head].frameNum = frameIndex;
    segment[alloc->head].numElements = 0;
    RI_Assert(alloc->head != alloc->tail);
  }

  if (reqElements > alloc->maxElements)
    return false;

  size_t elementEndOffset = (alloc->elementOffset + alloc->numElements) % alloc->maxElements;
  RI_Assert(alloc->elementOffset < alloc->maxElements);
  RI_Assert(elementEndOffset < alloc->maxElements);

  const size_t remainingSpace = alloc->maxElements - alloc->numElements;

  /* A range must be contiguous, so one that will not fit before the end of the
   * buffer forfeits the tail and restarts at 0. The forfeited elements are charged
   * to this frame's segment, so they are reclaimed along with it, and they are paid
   * for out of the same free space as the request itself. */
  size_t forfeited = 0;
  if (elementEndOffset + reqElements > alloc->maxElements)
    forfeited = alloc->maxElements - elementEndOffset;

  if (reqElements + forfeited > remainingSpace)
    return false;

  if (forfeited > 0) {
    segment[alloc->head].numElements += forfeited;
    alloc->numElements += (uint32_t)forfeited;
    elementEndOffset = 0;
    RI_Assert((alloc->elementOffset + alloc->numElements) % alloc->maxElements == 0);
  }
  segment[alloc->head].numElements += reqElements;
  alloc->numElements += (uint32_t)reqElements;
  RI_Assert(alloc->numElements <= alloc->maxElements);

  req->elementOffset = (uint32_t)elementEndOffset;
  req->elementStride = alloc->elementStride;
  req->numElements = (uint32_t)reqElements;
  return true;
}
