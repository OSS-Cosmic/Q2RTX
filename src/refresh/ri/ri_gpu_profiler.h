#ifndef RI_GPU_PROFILER_H
#define RI_GPU_PROFILER_H

/* Per-pass GPU timing from timestamp queries.
 *
 * Each frame in flight owns a slot. Scopes are recorded on the frame's command
 * buffer between begin_frame and end_frame; resolve() reads back the slots whose
 * submission has completed and publishes the newest as `lastResults`. Results
 * therefore lag the frame being recorded by at least one frame. All calls are
 * render-thread only. When the device has no usable timestamps init leaves the
 * profiler disabled and every call is a cheap no-op (debug labels are still
 * emitted). */

#include <stdbool.h>
#include <stdint.h>

#include "ri_buffer.h"
#include "ri_config.h"
#include "ri_types.h"

#define RI_GPU_PROFILER_MAX_QUERIES 512
#define RI_GPU_PROFILER_NAME_LEN 48
#define RI_GPU_PROFILER_MTL_MAX_ENCODERS 2048
#define RI_GPU_PROFILER_MTL_MAX_AUX_ENCODERS 64

struct RIGpuPassTiming {
  char name[RI_GPU_PROFILER_NAME_LEN]; /* truncated scope name */
  float ms;       /* wall-clock span: first start to last end */
  uint32_t depth; /* nesting level; 0 = the per-frame "Frame" scope */
  float busyMs;   /* [mtl] summed encoder time; 0 elsewhere */
  uint32_t encoders;
  uint32_t unsampled;
};

struct RIGpuProfilerScope {
  char name[RI_GPU_PROFILER_NAME_LEN];
  uint32_t depth;
  uint32_t beginIdx; /* query index; UINT32_MAX when the query cap was exceeded */
  uint32_t endIdx;
};

struct RIGpuProfilerSlot {
  uint64_t timelineValue; /* 0 = never used */
  bool resolved;
  uint32_t queryCount;
  struct RIGpuProfilerScope *scopes; /* stb_ds array */
  bool auxBegun;   /* begin_aux wrote the begin timestamp */
  bool auxWritten; /* end_aux wrote the end; read on resolve */
#if (DEVICE_IMPL_VULKAN)
  VkQueryPool pool;
  VkQueryPool auxPool; /* 2 queries: auxiliary (BLAS) command buffer begin/end */
#endif
#if (DEVICE_IMPL_MTL)
  /* RI_GPU_PROFILER_MTL_MAX_ENCODERS encoders; scopes store first/last encoder index. */
  struct mtlc_counter_sample_buffer samples;
  struct mtlc_counter_sample_buffer auxSamples; /* BLAS buffer's encoders */
  uint32_t encoderCount;
  uint32_t auxEncoderCount;
#endif
#if (DEVICE_IMPL_D3D12)
  ID3D12QueryHeap *queryHeap;
  struct RIBuffer readback;
  uint64_t *mapped; /* persistently mapped readback memory */
#endif
};

struct RIGpuProfiler {
#if (DEVICE_IMPL_MTL)
  struct RIDevice *mtlDevice;
  /* sampleTimestamps anchor: GPU ticks against monotonic-clock nanoseconds. */
  uint64_t mtlAnchorGpu;
  int64_t mtlAnchorNs;
  int64_t mtlLastCalibNs;
  uint64_t *mtlScratch; /* stb_ds array */
  /* Scope names as stable C strings for RICmd::mtl.encoderLabel; one entry per
   * distinct name, kept for the process. */
  char **labelNames;       /* stb_ds array of owned strings */
  const char **labelStack; /* stb_ds array */
#endif
  struct RIGpuProfilerSlot slots[RI_NUMBER_FRAMES_FLIGHT];
  uint32_t *openStack; /* stb_ds array: indices into the active slot's scopes */
  uint32_t openLabelCount;
  bool frameScopeOpen; /* "Frame" scope opened by begin_frame */
  uint64_t prevFrameTimeline;
  uint64_t prevFrameEndTick;
  float lastGapMs;  /* idle GPU time between the last two consecutive frames */
  float lastBlasMs; /* duration of the last resolved aux span */
  uint32_t auxSlot;
  uint32_t activeSlot;
  bool enabled;          /* false until init succeeds */
  double ticksToMs;      /* 1000 / timestampFrequencyHz */
  uint64_t validBitsMask; /* queue timestampValidBits mask */
  struct RIGpuPassTiming *lastResults; /* stb_ds array; replaced by resolve */
  float lastTotalMs;                   /* sum of depth-0 scopes */
};

/* `profiler` must be zeroed before its first init. init may be called again to
 * rebuild after a device change; it disposes first. */
void ri_gpu_profiler_init(struct RIGpuProfiler *profiler, struct RIDevice *device);
void ri_gpu_profiler_dispose(struct RIGpuProfiler *profiler, struct RIDevice *device);

/* `slot` is the frame-in-flight index (< RI_NUMBER_FRAMES_FLIGHT) and
 * `timelineValue` the non-zero, increasing value that identifies this frame's
 * submission to resolve(). */
void ri_gpu_profiler_begin_frame(struct RIGpuProfiler *profiler, struct RICmd *cmd, uint32_t slot,
                                 uint64_t timelineValue);
/* Pass willSubmit = false when the command buffer is abandoned; the slot is then
 * never read back. */
void ri_gpu_profiler_end_frame(struct RIGpuProfiler *profiler, struct RICmd *cmd, bool willSubmit);

/* Scopes nest and must be closed in reverse order on the same command buffer. */
void ri_gpu_profiler_begin_scope(struct RIGpuProfiler *profiler, struct RICmd *cmd,
                                 const char *name);
void ri_gpu_profiler_end_scope(struct RIGpuProfiler *profiler, struct RICmd *cmd);

/* One extra span per frame, for a second command buffer submitted with the frame. */
void ri_gpu_profiler_begin_aux(struct RIGpuProfiler *profiler, struct RICmd *cmd, uint32_t slot);
void ri_gpu_profiler_end_aux(struct RIGpuProfiler *profiler, struct RICmd *cmd);

/* Reads back every slot whose timelineValue <= completedTimeline. Never blocks. */
void ri_gpu_profiler_resolve(struct RIGpuProfiler *profiler, struct RIDevice *device,
                             uint64_t completedTimeline);

#endif // RI_GPU_PROFILER_H
