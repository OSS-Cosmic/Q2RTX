#ifndef RI_REACTIVE_MASK_MATH_H
#define RI_REACTIVE_MASK_MATH_H

/* C port of Soma's TemporalReactiveMaskMath.h: the reference definition of
 * the reactive / composition masks handed to the upscalers. */

#include "ri_upscaler_types.h"

struct RIReactiveMaskParams {
  float luminanceFloor;
  float reactiveScale;
  float compositionScale;
  float compositionKnee;
  float changeEpsilon;
};

/* luminanceFloor 1e-3, reactiveScale 1, compositionScale 0.75,
 * compositionKnee 0.25, changeEpsilon 1e-4. */
struct RIReactiveMaskParams ri_reactive_mask_base_params(void);

/* A renderer whose unlit colours reach the scene as linear colour divided by
 * sceneExposure ("standard renderer" in Soma) gets, for MetalFX, a
 * colour-difference mask that affects accumulation without independently
 * removing detail protection across additive halos. Other renderer/provider
 * combinations retain the base defaults. Invalid exposure or an
 * unrepresentable floor falls back to a 0.05 scene-linear floor. */
struct RIReactiveMaskParams ri_reactive_mask_default_params(enum RIUpscalerProvider_e provider,
                                                            bool standardRenderer,
                                                            float sceneExposure);

struct RIReactiveMaskSample {
  float reactive;
  float composition;
};

/* Reference mask contract, evaluated from the same linear HDR values before
 * any later tone-map exposure or gamma:
 *
 *   num = sum_c |final_c - opaque_c|
 *   den = sum_c max(|opaque_c|, |final_c|) + luminanceFloor
 *   relative = clamp(num / den, 0, 1)
 *   reactive = clamp(relative * reactiveScale, 0, 1)
 *   composition = (relative > changeEpsilon)
 *       ? clamp(compositionScale * clamp(relative / compositionKnee, 0, 1),
 *               0, 1)
 *       : 0
 *
 * Non-finite input components are treated as zero. With the positive default
 * luminance floor, den is always greater than zero, including on a black
 * background, and identical images produce exactly zero for both outputs.
 * This is a per-channel L1 ratio rather than a luminance difference, so an
 * equal-luminance chromatic change still responds. Composition strength is
 * independent and conservative: marking every changed pixel fully unreliable
 * would throw away detail on lightly tinted water, so the composition mask
 * ramps to compositionScale (< 1) instead of forcing full history rejection.
 * `params` may be NULL for the base parameters. */
struct RIReactiveMaskSample ri_reactive_mask_evaluate(const float opaqueRgb[3],
                                                      const float finalRgb[3],
                                                      const struct RIReactiveMaskParams *params);

/* `x` and `y` are UNJITTERED mask pixel coordinates. Returns the UV at which
 * to sample the JITTERED render-extent scene mask. Geometry in the jittered
 * image moves by -jitter, so recovering the unjittered grid subtracts
 * jitterPixels/extent:
 *   outUV = ((pixel + 0.5) - jitterPixels) / extent. */
void ri_reactive_mask_unjittered_sample_uv(uint32_t x, uint32_t y, struct RIUpscalerExtent extent,
                                           const float jitterPixels[2], float outUV[2]);

#endif /* RI_REACTIVE_MASK_MATH_H */
