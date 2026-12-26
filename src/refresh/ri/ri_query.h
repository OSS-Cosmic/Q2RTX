#ifndef RI_QUERY_H
#define RI_QUERY_H

#include "ri_buffer.h"
#include "ri_defines.h"
#include "ri_preamble.h"
#include <stdbool.h>
#include <stdint.h>

struct RIDevice;

// What a pool's queries count. Both occlusion variants come from the same
// backend heap; the distinction is made at begin/end/resolve time
// (VK_QUERY_CONTROL_PRECISE_BIT / D3D12_QUERY_TYPE_{,BINARY_}OCCLUSION).
enum RIQueryType_e {
  // Exact number of samples that passed. Vulkan needs
  // RIDevice::occlusionQueryPreciseEnabled; init downgrades to _BINARY and
  // republishes the effective type in RIQueryPool::type when it is absent.
  // D3D12 always supports it.
  RI_QUERY_TYPE_OCCLUSION,
  // "Did any sample pass" -- the result is 0 or a non-zero value with no
  // defined magnitude.
  RI_QUERY_TYPE_OCCLUSION_BINARY,
  // [vk] Size in bytes an acceleration structure built with
  // RI_ACCEL_BUILD_ALLOW_COMPACTION would occupy after a compacting copy.
  // Written by RICmd::vk_writeAccelCompactedSize instead of begin/end. Init
  // fails on the other backends, and on a device without acceleration
  // structures.
  RI_QUERY_TYPE_ACCEL_COMPACTED_SIZE,
  // GPU clock samples written by ri_cmd_write_timestamp (not begin/end). A
  // result is in ticks of ri_query_pool_timestamp_period_ns; 0 means "no
  // sample" (Metal: no encoder ran on that side of the mark). Only differences
  // between results of one device are meaningful.
  //   Vulkan  VK_QUERY_TYPE_TIMESTAMP; init fails when the graphics queue has
  //           no timestamp bits. Reset before writing, as for occlusion.
  //   D3D12   a TIMESTAMP query heap; resolve before reading.
  //   Metal   Apple GPUs sample only at encoder boundaries, so a mark resolves
  //           to the start of the next encoder (RI_TIMESTAMP_BEGIN) or the end
  //           of the previous one (RI_TIMESTAMP_END) of the same command buffer:
  //           a BEGIN/END pair around a pass measures first-encoder-start to
  //           last-encoder-end of that pass, which is what a per-pass profiler
  //           wants, but two marks with no encoder between them cannot be told
  //           apart, and work inside one encoder cannot be subdivided. The GPU
  //           also runs independent encoders concurrently, so marks of
  //           different pairs are not ordered in time (a pass can start before
  //           the one recorded ahead of it has ended): treat each pair as a
  //           span, clamp a negative one to 0, and do not sum spans to get a
  //           frame time. The
  //           samples live in a buffer of RI_MTL_TIMESTAMP_POOL_ENCODERS
  //           encoders owned by the pool (or in RIGpuProfiler's buffer when a
  //           profiler frame is open on the command buffer); a pool serves one
  //           command buffer at a time, frames in flight included, as long as
  //           each frame writes its own query range. Init fails when the device
  //           has no stage-boundary timestamps.
  RI_QUERY_TYPE_TIMESTAMP,
};

// Metal caps a counter sample buffer at 32 KiB = 4096 samples = 2048 encoders. A
// command buffer always has at least a quarter of that left to itself.
#define RI_MTL_TIMESTAMP_POOL_ENCODERS 2048u

struct RIQueryPoolDesc {
  enum RIQueryType_e type;
  uint32_t queryCount;
};

// A pool of GPU queries with a backend-neutral host read. Results are 64-bit
// and only meaningful once the submit that recorded them has completed on the
// graphics timeline -- the caller gates on that, as RIGpuProfiler and
// cLightProbeQuery already do.
//
// Backend asymmetry, all of it contained here:
//   Vulkan  reads the pool directly, and requires every query be RESET on a
//           command buffer before it is begun.
//   D3D12   has no reset (EndQuery overwrites the slot) but cannot be read at
//           all until the data has been RESOLVED into a buffer, so this owns an
//           8-byte-per-query RI_MEMORY_HOST_READBACK buffer that
//           RICmd::vk_d3d12_resolveQueryPool drains into. Readback-heap
//           resources live permanently in COPY_DEST, so the resolve needs no
//           barrier.
// Record both vk_d3d12_resetQueryPool and vk_d3d12_resolveQueryPool on every
// backend; each is a no-op on the backend that does not need it.
//
// The backend members are parallel #if blocks rather than a union because
// RIBuffer has a non-trivial default constructor, which an anonymous union
// member would delete.
struct RIQueryPool {
  // Creates the VkQueryPool / ID3D12QueryHeap (+ the D3D12 readback buffer).
  // Returns false and leaves the pool empty on failure, or on a backend with no
  // occlusion-query support; every caller must degrade gracefully.
  uint32_t queryCount;
  // End of the furthest range resolved so far. Frames in flight resolve one
  // range each, so a later resolve of a lower range does not take it back; which
  // queries of a frame were written is the caller's to know. Vulkan leaves
  // it at queryCount (the pool is always readable); D3D12 uses it to reject a
  // getResults for a range no resolve has ever filled.
  uint32_t resolvedCount;
  uint8_t type; // RIQueryType_e, as granted
#if (DEVICE_IMPL_VULKAN)
  struct {
    VkQueryPool pool;
  } vk;
#endif
#if (DEVICE_IMPL_D3D12)
  struct {
    ID3D12QueryHeap *heap; // owned; released in dispose
    struct RIBuffer readback; // 8 B/query, RI_MEMORY_HOST_READBACK
    uint64_t *mapped;      // persistently mapped readback memory
  } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
  struct {
    // Byte offset of this pool's range in RIDevice::mtl.visibilityBuffer
    // (8 B/query). UINT32_MAX when not allocated.
    uint32_t base;
    // RI_QUERY_TYPE_TIMESTAMP only (ri_mtl_commands.c); owned.
    struct RIMTLTimestampPool *timestamps;
  } mtl;
#endif
};

/* A zeroed RIQueryPool is empty. init returns false when the device cannot provide
 * the pool; `type` then reports what was granted (precise occlusion may fall back to
 * binary). */
bool ri_query_pool_init(struct RIQueryPool *pool, struct RIDevice *device,
                        const struct RIQueryPoolDesc *desc);
void ri_query_pool_dispose(struct RIQueryPool *pool, struct RIDevice *device);
void ri_query_pool_set_debug_object_name(struct RIQueryPool *pool, struct RIDevice *device,
                                         const char *name);
bool ri_query_pool_is_empty(const struct RIQueryPool *pool);
static inline bool ri_query_pool_is_timestamp(const struct RIQueryPool *pool) {
  return pool->type == RI_QUERY_TYPE_TIMESTAMP;
}
/* Nanoseconds per tick of an RI_QUERY_TYPE_TIMESTAMP result (0 when unknown). */
double ri_query_pool_timestamp_period_ns(const struct RIDevice *device);
static inline bool ri_query_pool_is_precise(const struct RIQueryPool *pool) {
  return pool->type == RI_QUERY_TYPE_OCCLUSION;
}
/* Copies `count` 64-bit results starting at `first`; false if they are not ready. */
bool ri_query_pool_get_results(struct RIQueryPool *pool, struct RIDevice *device, uint32_t first,
                               uint32_t count, uint64_t *results);

#endif
