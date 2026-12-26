#ifndef RI_TEMPORAL_CAMERA_H
#define RI_TEMPORAL_CAMERA_H

/* C port of Soma's TemporalCamera.h.
 *
 * Temporal-camera convention:
 *
 * Pixel coordinates use a top-left origin. pixelUV = (pixel + 0.5) /
 * renderExtent, with y increasing downwards. jitterPixels is the sample offset
 * from that pixel center, in render-extent pixels, and each component is in
 * [-0.5, 0.5]. jitterUV = jitterPixels / renderExtent, also top-left and
 * y-down. A pinhole ray for a pixel passes through pixelUV + jitterUV.
 *
 * A rasterizer with a flipped viewport,
 *     ndc = float2(2, -2) * uv + float2(-1, 1)
 * applies the clip-space offset (-2 * jitterUV.x, +2 * jitterUV.y) * clip.w to
 * its projection. Geometry consequently moves by -jitter, so sampling the
 * center of a jittered raster pixel samples pixelUV + jitterUV in the
 * unjittered image. A ray tracer simply offsets the ray by +jitterPixels.
 *
 * Matrices are float[16], column-major, and use column-vector math. To add a
 * per-clip-w offset, ri_temporal_apply_jitter_to_projection adds the
 * projection's output-w row ([3], [7], [11], [15]) to the output-x/output-y
 * rows. For a conventional perspective matrix this changes [8] and [9], not
 * [12] and [13]: [12]/[13] multiply the input homogeneous w. */

#include <stdbool.h>
#include <stdint.h>

struct RITemporalJitter {
  float x;
  float y;
};

/* Returns a Halton(2, 3) sample remapped from [0, 1] to [-0.5, 0.5]. A
 * phaseCount of zero or one selects the single first phase; otherwise the
 * caller-supplied phase is index % phaseCount. */
struct RITemporalJitter ri_temporal_halton_jitter(uint32_t index, uint32_t phaseCount);

void ri_temporal_jitter_to_uv(struct RITemporalJitter px, uint32_t width, uint32_t height,
                              float outUV[2]);

/* Applies the signed clip-space offset required by the flipped viewport. */
void ri_temporal_apply_jitter_to_projection(const float unjitteredProj[16],
                                            const float jitterUV[2], float outProj[16]);

bool ri_temporal_invert_matrix4x4(const float m[16], float out[16]);

struct RITemporalViewportState {
  float prevViewMat[16];
  float prevUnjitteredProjMat[16];
  float prevJitterPixels[2];
  uint32_t sequenceIndex; /* The phase index the next frame will use. */
  bool hasPrev;
  /* These fields support extent-discontinuity detection. They are not camera
   * matrices and are kept here so each viewport advances independently. */
  uint32_t prevRenderWidth;
  uint32_t prevRenderHeight;
};

void ri_temporal_viewport_state_reset(struct RITemporalViewportState *state);

struct RITemporalFrameDesc {
  const float *viewMat;
  const float *unjitteredProjMat;
  uint32_t renderWidth;
  uint32_t renderHeight;
  float jitterPixels[2];
  bool forceHistoryReset;
};

struct RITemporalFrameSnapshot {
  float viewMat[16];
  float projMat[16];
  float invProjMat[16];
  float unjitteredProjMat[16];
  float prevViewMat[16];
  float prevUnjitteredProjMat[16];
  float jitterPixels[2];
  float jitterUV[2];
  float prevJitterPixels[2];
  float prevJitterUV[2];
  uint32_t renderWidth;
  uint32_t renderHeight;
  uint32_t sequenceIndex;
  /* Advisory camera-cut hint: true when the unjittered projection changed
   * beyond the comparison tolerance. This does not reset temporal history;
   * comparing unjittered projections keeps a new sample offset from looking
   * like a projection discontinuity. */
  bool projectionDiscontinuity;
  bool historyReset;
};

struct RITemporalFrameSnapshot ri_temporal_begin_frame(struct RITemporalViewportState *state,
                                                       const struct RITemporalFrameDesc *desc);

/* Returns the jitter selected by the state without changing the state. */
struct RITemporalJitter ri_temporal_pending_jitter(const struct RITemporalViewportState *state,
                                                   uint32_t phaseCount);

#endif /* RI_TEMPORAL_CAMERA_H */
