/* C port of Soma's TemporalCamera.cpp. */

#include "ri_temporal_camera.h"

#include <math.h>
#include <string.h>

static float halton(uint32_t index, uint32_t base) {
  float result = 0.0f;
  float fraction = 1.0f;
  while (index != 0) {
    fraction /= (float)base;
    result += (float)(index % base) * fraction;
    index /= base;
  }
  return result;
}

static bool matrices_nearly_equal(const float a[16], const float b[16]) {
  for (uint32_t i = 0; i < 16; ++i) {
    const float av = a[i];
    const float bv = b[i];
    const float scale = 1.0f + (fabsf(av) > fabsf(bv) ? fabsf(av) : fabsf(bv));
    if (!isfinite(av) || !isfinite(bv) || fabsf(av - bv) > 1.0e-4f * scale)
      return false;
  }
  return true;
}

struct RITemporalJitter ri_temporal_halton_jitter(uint32_t index, uint32_t phaseCount) {
  /* Halton(0) is the singular all-zero endpoint. Numbering samples from one
   * gives the first stable phase while still making phase zero deterministic. */
  const uint32_t phase = phaseCount > 1 ? index % phaseCount : 0;
  const uint32_t sample = phase + 1;
  struct RITemporalJitter jitter = { halton(sample, 2) - 0.5f, halton(sample, 3) - 0.5f };
  return jitter;
}

void ri_temporal_jitter_to_uv(struct RITemporalJitter px, uint32_t width, uint32_t height,
                              float outUV[2]) {
  outUV[0] = width == 0 ? 0.0f : px.x / (float)width;
  outUV[1] = height == 0 ? 0.0f : px.y / (float)height;
}

void ri_temporal_apply_jitter_to_projection(const float unjitteredProj[16],
                                            const float jitterUV[2], float outProj[16]) {
  float source[16];
  memcpy(source, unjitteredProj, sizeof(source));
  memcpy(outProj, source, sizeof(source));

  /* Column-major, column-vector layout: row three is clip.w, at [3], [7],
   * [11], [15]. Adding offset * clip.w therefore adds that row to the x/y
   * rows. This is the (-2*x, +2*y) flipped-viewport offset. Merely changing
   * [12]/[13] would multiply the input homogeneous w instead of clip.w. */
  if (jitterUV[0] != 0.0f || jitterUV[1] != 0.0f) {
    const float offsetX = -2.0f * jitterUV[0];
    const float offsetY = 2.0f * jitterUV[1];
    for (uint32_t col = 0; col < 4; ++col) {
      const uint32_t index = col * 4;
      outProj[index + 0] += offsetX * source[index + 3];
      outProj[index + 1] += offsetY * source[index + 3];
    }
  }
}

bool ri_temporal_invert_matrix4x4(const float m[16], float out[16]) {
  float augmented[4][8];
  float scale = 0.0f;
  memset(augmented, 0, sizeof(augmented));
  for (uint32_t row = 0; row < 4; ++row) {
    for (uint32_t col = 0; col < 4; ++col) {
      const float value = m[col * 4 + row];
      if (!isfinite(value))
        return false;
      augmented[row][col] = value;
      const float absolute = fabsf(value);
      if (absolute > scale)
        scale = absolute;
    }
    augmented[row][4 + row] = 1.0f;
  }
  if (scale == 0.0f)
    return false;

  const float pivotTolerance = scale * 1.0e-8f;
  for (uint32_t col = 0; col < 4; ++col) {
    uint32_t pivotRow = col;
    float pivotAbsolute = fabsf(augmented[pivotRow][col]);
    for (uint32_t row = col + 1; row < 4; ++row) {
      const float candidate = fabsf(augmented[row][col]);
      if (candidate > pivotAbsolute) {
        pivotAbsolute = candidate;
        pivotRow = row;
      }
    }
    if (pivotAbsolute <= pivotTolerance)
      return false;

    if (pivotRow != col) {
      for (uint32_t i = 0; i < 8; ++i) {
        const float temporary = augmented[col][i];
        augmented[col][i] = augmented[pivotRow][i];
        augmented[pivotRow][i] = temporary;
      }
    }

    const float pivot = augmented[col][col];
    for (uint32_t i = 0; i < 8; ++i)
      augmented[col][i] /= pivot;

    for (uint32_t row = 0; row < 4; ++row) {
      if (row == col)
        continue;
      const float factor = augmented[row][col];
      if (factor == 0.0f)
        continue;
      for (uint32_t i = 0; i < 8; ++i)
        augmented[row][i] -= factor * augmented[col][i];
    }
  }

  for (uint32_t row = 0; row < 4; ++row)
    for (uint32_t col = 0; col < 4; ++col)
      out[col * 4 + row] = augmented[row][4 + col];
  return true;
}

void ri_temporal_viewport_state_reset(struct RITemporalViewportState *state) {
  memset(state, 0, sizeof(*state));
}

struct RITemporalFrameSnapshot ri_temporal_begin_frame(struct RITemporalViewportState *state,
                                                       const struct RITemporalFrameDesc *desc) {
  struct RITemporalFrameSnapshot snapshot;
  memset(&snapshot, 0, sizeof(snapshot));
  snapshot.renderWidth = desc->renderWidth;
  snapshot.renderHeight = desc->renderHeight;
  snapshot.sequenceIndex = state->sequenceIndex;
  memcpy(snapshot.viewMat, desc->viewMat, sizeof(snapshot.viewMat));
  memcpy(snapshot.unjitteredProjMat, desc->unjitteredProjMat, sizeof(snapshot.unjitteredProjMat));
  snapshot.jitterPixels[0] = desc->jitterPixels[0];
  snapshot.jitterPixels[1] = desc->jitterPixels[1];

  const struct RITemporalJitter jitter = { snapshot.jitterPixels[0], snapshot.jitterPixels[1] };
  ri_temporal_jitter_to_uv(jitter, desc->renderWidth, desc->renderHeight, snapshot.jitterUV);
  ri_temporal_apply_jitter_to_projection(snapshot.unjitteredProjMat, snapshot.jitterUV,
                                         snapshot.projMat);
  if (!ri_temporal_invert_matrix4x4(snapshot.projMat, snapshot.invProjMat))
    memset(snapshot.invProjMat, 0, sizeof(snapshot.invProjMat));

  const bool extentChanged = state->hasPrev && (state->prevRenderWidth != desc->renderWidth ||
                                                state->prevRenderHeight != desc->renderHeight);
  const bool projectionChanged =
      state->hasPrev &&
      !matrices_nearly_equal(state->prevUnjitteredProjMat, snapshot.unjitteredProjMat);

  /* This is advisory only. Comparing unjittered projections prevents a new
   * sample offset from looking like a projection discontinuity, and a
   * projection change by itself must not reset temporal history. */
  snapshot.projectionDiscontinuity = projectionChanged;
  snapshot.historyReset = desc->forceHistoryReset || !state->hasPrev || extentChanged;

  /* Only the first frame has no real previous values to copy. A forced or
   * extent reset sets historyReset but preserves the actual previous frame so
   * consumers that inspect these fields still receive correct motion data. */
  if (!state->hasPrev) {
    memcpy(snapshot.prevViewMat, snapshot.viewMat, sizeof(snapshot.prevViewMat));
    memcpy(snapshot.prevUnjitteredProjMat, snapshot.unjitteredProjMat,
           sizeof(snapshot.prevUnjitteredProjMat));
    snapshot.prevJitterPixels[0] = snapshot.jitterPixels[0];
    snapshot.prevJitterPixels[1] = snapshot.jitterPixels[1];
  } else {
    memcpy(snapshot.prevViewMat, state->prevViewMat, sizeof(snapshot.prevViewMat));
    memcpy(snapshot.prevUnjitteredProjMat, state->prevUnjitteredProjMat,
           sizeof(snapshot.prevUnjitteredProjMat));
    snapshot.prevJitterPixels[0] = state->prevJitterPixels[0];
    snapshot.prevJitterPixels[1] = state->prevJitterPixels[1];
  }

  /* The previous jitter is stored in pixels; converting it using this frame's
   * extent preserves the existing extent handling for prevJitterUV. */
  const struct RITemporalJitter prevJitter = { snapshot.prevJitterPixels[0],
                                               snapshot.prevJitterPixels[1] };
  ri_temporal_jitter_to_uv(prevJitter, desc->renderWidth, desc->renderHeight,
                           snapshot.prevJitterUV);

  /* Update only after every previous-frame field has been copied into the
   * snapshot. sequenceIndex is the value consumed by this frame and is
   * advanced exactly once here, for this viewport only. */
  memcpy(state->prevViewMat, snapshot.viewMat, sizeof(state->prevViewMat));
  memcpy(state->prevUnjitteredProjMat, snapshot.unjitteredProjMat,
         sizeof(state->prevUnjitteredProjMat));
  state->prevJitterPixels[0] = snapshot.jitterPixels[0];
  state->prevJitterPixels[1] = snapshot.jitterPixels[1];
  state->prevRenderWidth = desc->renderWidth;
  state->prevRenderHeight = desc->renderHeight;
  state->hasPrev = true;
  ++state->sequenceIndex;

  return snapshot;
}

struct RITemporalJitter ri_temporal_pending_jitter(const struct RITemporalViewportState *state,
                                                   uint32_t phaseCount) {
  return ri_temporal_halton_jitter(state->sequenceIndex, phaseCount);
}
