/* C port of Soma's TemporalReactiveMaskMath.cpp. */

#include "ri_reactive_mask_math.h"

#include <math.h>
#include <stddef.h>

static float sanitize_component(float value) { return isfinite(value) ? value : 0.0f; }

static double clamp_unit(double value) {
  if (!(value > 0.0))
    return 0.0;
  return value < 1.0 ? value : 1.0;
}

static double positive_floor(float value) {
  if (isfinite(value) && value > 0.0f)
    return value;
  return 1.0e-3;
}

struct RIReactiveMaskParams ri_reactive_mask_base_params(void) {
  struct RIReactiveMaskParams params = { 1.0e-3f, 1.0f, 0.75f, 0.25f, 1.0e-4f };
  return params;
}

struct RIReactiveMaskParams ri_reactive_mask_default_params(enum RIUpscalerProvider_e provider,
                                                            bool standardRenderer,
                                                            float sceneExposure) {
  struct RIReactiveMaskParams params = ri_reactive_mask_base_params();
  /* MetalFX consumes a jittered [0, 1] reactive mask. */
  if (provider == RI_UPSCALER_PROVIDER_METALFX && standardRenderer) {
    const float exposure = isfinite(sceneExposure) && sceneExposure > 0.0f ? sceneExposure : 1.0f;
    const float floor = 0.05f / exposure;
    params.luminanceFloor = isfinite(floor) && floor > 0.0f ? floor : 0.05f;
    params.reactiveScale = 0.5f;
    /* A same-frame transparency difference is not evidence that the opaque
     * detail beneath a flame needs its history protection removed as well. */
    params.compositionScale = 0.0f;
  }
  return params;
}

struct RIReactiveMaskSample ri_reactive_mask_evaluate(const float opaqueRgb[3],
                                                      const float finalRgb[3],
                                                      const struct RIReactiveMaskParams *params) {
  const struct RIReactiveMaskParams base = ri_reactive_mask_base_params();
  if (params == NULL)
    params = &base;

  double numerator = 0.0;
  double denominator = positive_floor(params->luminanceFloor);
  for (uint32_t channel = 0; channel < 3; ++channel) {
    const double opaque = sanitize_component(opaqueRgb[channel]);
    const double final = sanitize_component(finalRgb[channel]);
    const double opaqueMagnitude = fabs(opaque);
    const double finalMagnitude = fabs(final);
    numerator += fabs(final - opaque);
    denominator += opaqueMagnitude > finalMagnitude ? opaqueMagnitude : finalMagnitude;
  }

  const double relative = clamp_unit(numerator / denominator);
  struct RIReactiveMaskSample result = { 0.0f, 0.0f };
  result.reactive = (float)clamp_unit(relative * (double)params->reactiveScale);
  if (relative > (double)params->changeEpsilon) {
    const double knee = (isfinite(params->compositionKnee) && params->compositionKnee > 0.0f)
                            ? (double)params->compositionKnee
                            : 1.0;
    const double kneeRatio = clamp_unit(relative / knee);
    result.composition = (float)clamp_unit((double)params->compositionScale * kneeRatio);
  }
  return result;
}

void ri_reactive_mask_unjittered_sample_uv(uint32_t x, uint32_t y, struct RIUpscalerExtent extent,
                                           const float jitterPixels[2], float outUV[2]) {
  if (extent.width == 0 || extent.height == 0) {
    outUV[0] = 0.0f;
    outUV[1] = 0.0f;
    return;
  }
  outUV[0] = ((float)x + 0.5f - jitterPixels[0]) / (float)extent.width;
  outUV[1] = ((float)y + 0.5f - jitterPixels[1]) / (float)extent.height;
}
