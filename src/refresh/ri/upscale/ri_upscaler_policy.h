#ifndef RI_UPSCALER_POLICY_H
#define RI_UPSCALER_POLICY_H

/* C port of Soma's TemporalUpscalerPolicy.h: who owns the render extent,
 * when a failed provider is retried, and what resets temporal history. Pure
 * logic, no device. */

#include "ri_upscaler_types.h"

/* A provider's negotiated input extent must be a non-empty subextent of the
 * display. NATIVE_AA is the one quality mode that must use the whole display. */
bool ri_upscaler_negotiated_extent_valid(struct RIUpscalerExtent render,
                                         struct RIUpscalerExtent display,
                                         enum RIUpscalerQuality_e quality);

/* Material texture mip bias for a frame whose scene/input extent is smaller
 * than the display extent. Vendor guidance is
 * log2(renderWidth / displayWidth) - 1.0, applied to material sampling only.
 * Returns 0 unless a provider is prepared AND the render extent is genuinely
 * reduced, so OFF, NATIVE_AA, and any native-extent frame are unbiased.
 * A reduced extent owned by the development scale is also unbiased: the
 * override has no reconstruction behind it. */
float ri_upscaler_material_mip_bias(struct RIUpscalerExtent render,
                                    struct RIUpscalerExtent display, bool providerPrepared);

enum RIRenderExtentOwner_e {
  RI_RENDER_EXTENT_OWNER_NATIVE = 0,
  RI_RENDER_EXTENT_OWNER_DEV_RENDER_SCALE,
  RI_RENDER_EXTENT_OWNER_PROVIDER
};

struct RIRenderExtentState {
  enum RIRenderExtentOwner_e owner;
  struct RIUpscalerExtent extent;
};

struct RIRenderExtentDecision {
  struct RIRenderExtentState state;
  bool historyReset;
  bool ownershipChanged;
  bool devRenderScaleIgnored;
};

struct RIRenderExtentResolution {
  bool providerPrepared;
  struct RIUpscalerExtent negotiatedExtent;
  float devRenderScale; /* 1 = native */
  struct RIUpscalerExtent displayExtent;
  struct RIRenderExtentState current;
};

/* Resolves the owner for the current evaluation. A prepared provider wins
 * even when its negotiated extent is NATIVE_AA/display-sized. The development
 * scale is rounded to nearest and clamped to [1, display]. */
struct RIRenderExtentDecision ri_upscaler_resolve_render_extent(
    const struct RIRenderExtentResolution *input);

/* These transitions are intentionally separate so a headless caller can model
 * preparation and teardown without a renderer. */
struct RIRenderExtentDecision ri_upscaler_claim_provider_render_extent(
    const struct RIRenderExtentState *current, struct RIUpscalerExtent negotiatedExtent);
struct RIRenderExtentDecision ri_upscaler_release_provider_render_extent(
    const struct RIRenderExtentState *current);
struct RIRenderExtentDecision ri_upscaler_consume_provider_failure(
    const struct RIRenderExtentState *current);

struct RIProviderFailureKey {
  enum RIUpscalerProvider_e provider;
  enum RIUpscalerQuality_e quality;
  struct RIUpscalerExtent displayExtent;
};

struct RIProviderFailureState {
  bool latched;
  struct RIProviderFailureKey key;
};

bool ri_upscaler_failure_key_matches(const struct RIProviderFailureKey *left,
                                     const struct RIProviderFailureKey *right);
bool ri_upscaler_failure_suppressed(const struct RIProviderFailureState *state,
                                    const struct RIProviderFailureKey *key);
void ri_upscaler_latch_failure(struct RIProviderFailureState *state,
                               const struct RIProviderFailureKey *key);
void ri_upscaler_clear_failure(struct RIProviderFailureState *state);

struct RIHistoryResetTriggers {
  bool firstFrame;
  bool inputExtentChanged;
  bool outputExtentChanged;
  bool providerChanged;
  bool qualityChanged;
  bool worldReplaced;
  bool cameraReplaced;
  bool missedRenderedFrames;
  bool cameraCut;
  bool providerFailure;

  /* Deliberately not reset causes. They are named here so callers and tests
   * can make the contract explicit: normal movement and a new Halton sample
   * preserve history. */
  bool ordinaryCameraMovement;
  bool haltonSampleChanged;
};

bool ri_upscaler_history_reset_required(const struct RIHistoryResetTriggers *triggers);

#endif /* RI_UPSCALER_POLICY_H */
