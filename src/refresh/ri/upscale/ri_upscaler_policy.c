/* C port of Soma's TemporalUpscalerPolicy.cpp. */

#include "ri_upscaler_policy.h"

#include <math.h>
#include <string.h>

static bool is_non_native_development_scale(float scale) {
  return scale > 0.0f && scale < 1.0f;
}

static uint32_t scaled_dimension(uint32_t display, float scale) {
  /* Only reached for positive values below one. Adding one half before
   * truncation matches round-to-nearest for that domain. */
  const uint32_t scaled = (uint32_t)((float)display * scale + 0.5f);
  if (scaled < 1u)
    return 1u;
  return scaled > display ? display : scaled;
}

static struct RIRenderExtentDecision set_extent(const struct RIRenderExtentState *current,
                                                enum RIRenderExtentOwner_e owner,
                                                struct RIUpscalerExtent extent,
                                                bool forceHistoryReset) {
  struct RIRenderExtentDecision decision;
  memset(&decision, 0, sizeof(decision));
  decision.state.owner = owner;
  decision.state.extent = extent;
  decision.ownershipChanged = current->owner != owner;
  decision.historyReset = forceHistoryReset || decision.ownershipChanged ||
                          !ri_upscaler_extent_equal(current->extent, extent);
  return decision;
}

bool ri_upscaler_negotiated_extent_valid(struct RIUpscalerExtent render,
                                         struct RIUpscalerExtent display,
                                         enum RIUpscalerQuality_e quality) {
  if (render.width == 0 || render.height == 0 || display.width == 0 || display.height == 0)
    return false;
  if (render.width > display.width || render.height > display.height)
    return false;
  if (quality == RI_UPSCALER_QUALITY_NATIVE_AA && !ri_upscaler_extent_equal(render, display))
    return false;
  return true;
}

float ri_upscaler_material_mip_bias(struct RIUpscalerExtent render,
                                    struct RIUpscalerExtent display, bool providerPrepared) {
  if (!providerPrepared)
    return 0.0f;
  if (display.width == 0 || display.height == 0 || render.width == 0 || render.height == 0)
    return 0.0f;
  if (render.width >= display.width)
    return 0.0f;
  return log2f((float)render.width / (float)display.width) - 1.0f;
}

struct RIRenderExtentDecision ri_upscaler_resolve_render_extent(
    const struct RIRenderExtentResolution *input) {
  const struct RIUpscalerExtent none = { 0, 0 };
  if (input->providerPrepared) {
    struct RIRenderExtentDecision decision = set_extent(
        &input->current, RI_RENDER_EXTENT_OWNER_PROVIDER, input->negotiatedExtent, false);
    decision.devRenderScaleIgnored = is_non_native_development_scale(input->devRenderScale);
    return decision;
  }

  if (is_non_native_development_scale(input->devRenderScale) && input->displayExtent.width != 0 &&
      input->displayExtent.height != 0) {
    const struct RIUpscalerExtent scaled = {
      scaled_dimension(input->displayExtent.width, input->devRenderScale),
      scaled_dimension(input->displayExtent.height, input->devRenderScale)
    };
    return set_extent(&input->current, RI_RENDER_EXTENT_OWNER_DEV_RENDER_SCALE, scaled, false);
  }

  /* A degenerate display is handled by the caller. The native sentinel keeps
   * the raw policy state aligned with the display fallback. */
  return set_extent(&input->current, RI_RENDER_EXTENT_OWNER_NATIVE, none, false);
}

struct RIRenderExtentDecision ri_upscaler_claim_provider_render_extent(
    const struct RIRenderExtentState *current, struct RIUpscalerExtent negotiatedExtent) {
  return set_extent(current, RI_RENDER_EXTENT_OWNER_PROVIDER, negotiatedExtent, false);
}

struct RIRenderExtentDecision ri_upscaler_release_provider_render_extent(
    const struct RIRenderExtentState *current) {
  const struct RIUpscalerExtent none = { 0, 0 };
  return set_extent(current, RI_RENDER_EXTENT_OWNER_NATIVE, none, false);
}

struct RIRenderExtentDecision ri_upscaler_consume_provider_failure(
    const struct RIRenderExtentState *current) {
  const struct RIUpscalerExtent none = { 0, 0 };
  return set_extent(current, RI_RENDER_EXTENT_OWNER_NATIVE, none, true);
}

bool ri_upscaler_failure_key_matches(const struct RIProviderFailureKey *left,
                                     const struct RIProviderFailureKey *right) {
  return left->provider == right->provider && left->quality == right->quality &&
         ri_upscaler_extent_equal(left->displayExtent, right->displayExtent);
}

bool ri_upscaler_failure_suppressed(const struct RIProviderFailureState *state,
                                    const struct RIProviderFailureKey *key) {
  return state->latched && ri_upscaler_failure_key_matches(&state->key, key);
}

void ri_upscaler_latch_failure(struct RIProviderFailureState *state,
                               const struct RIProviderFailureKey *key) {
  state->latched = true;
  state->key = *key;
}

void ri_upscaler_clear_failure(struct RIProviderFailureState *state) {
  memset(state, 0, sizeof(*state));
}

bool ri_upscaler_history_reset_required(const struct RIHistoryResetTriggers *triggers) {
  return triggers->firstFrame || triggers->inputExtentChanged || triggers->outputExtentChanged ||
         triggers->providerChanged || triggers->qualityChanged || triggers->worldReplaced ||
         triggers->cameraReplaced || triggers->missedRenderedFrames || triggers->cameraCut ||
         triggers->providerFailure;
}
