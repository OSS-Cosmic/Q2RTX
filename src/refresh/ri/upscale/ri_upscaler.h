#ifndef RI_UPSCALER_H
#define RI_UPSCALER_H

/* C port of Soma's TemporalUpscaler.h: the contract of a
 * temporal upscaler (MetalFX on macOS). Implementations contain all SDK and backend details; this interface
 * exposes only engine-neutral resource bindings and command-buffer
 * declarations.
 *
 * Where Soma reaches the engine through cGraphics, the C port takes an
 * RIUpscalerHost: the RI device plus the frame-delayed free queue of the
 * renderer that owns it. */

#include "ri_upscaler_types.h"

#include "ri_barrier.h"
#include "ri_deferred_free.h"
#include "ri_format.h"

struct RICmd;
struct RIDevice;
struct RITexture;
struct RITextureView;

struct RIUpscalerHost {
  struct RIDevice *device;
  /* Borrowed. A replaced or destroyed SDK context and its GPU resources are
   * pushed here and never disposed mid-frame. NULL: the caller guarantees the
   * device is idle whenever a context is replaced or destroyed. */
  struct RIDeferredFree *deferred;
};

/* A BORROWED texture binding. The caller owns the RITexture and RITextureView
 * and their lifetime; an implementation must not dispose either resource. The
 * caller declares the subresource's entryState, and the implementation must
 * leave that subresource in exitState when it returns. */
struct RIUpscalerTextureBinding {
  /* The backing RITexture (and therefore its backend image), not an image-view
   * handle reinterpreted as an image. */
  struct RITexture *texture;
  struct RITextureView *view;
  enum RI_Format_e format;
  struct RIUpscalerExtent extent;
  uint32_t mipOffset;
  uint32_t mipCount;   /* 0 is read as 1 */
  uint32_t layerOffset;
  uint32_t layerCount; /* 0 is read as 1 */
  enum RIResourceState_e entryState;
  enum RIResourceState_e exitState;
  uint32_t entryStage; /* RI_STAGE_* */
  uint32_t exitStage;
};

static inline bool ri_upscaler_binding_valid(const struct RIUpscalerTextureBinding *b) {
  return b->texture != NULL && b->view != NULL && b->format != RI_FORMAT_UNKNOWN &&
         b->extent.width != 0 && b->extent.height != 0;
}

struct RIUpscalerFrameInput {
  /* HDR color, depth and motion hold the frame in their top-left `render`
   * rectangle (the extent passed to record_resolve). A binding's own extent is
   * the size of the texture, which may be LARGER than the render extent: this
   * renderer allocates its targets once and shades into a sub-rectangle.
   * Providers must hand the SDK the render extent as the content size and the
   * binding extent as the resource size, and never assume the two are equal.
   * The same holds for the masks; the output is exactly the output extent in
   * its top-left rectangle and may likewise be a larger texture.
   *
   * Motion, after multiplying the stored texel by motionScale, is CURRENT
   * minus PREVIOUS unjittered UV motion, in normalized top-left UV space
   * belonging to the render extent. */
  struct RIUpscalerTextureBinding color;
  struct RIUpscalerTextureBinding depth;
  struct RIUpscalerTextureBinding motionVectors;

  /* Opaque-only color binding at the render extent, used for reactivity. It
   * may be absent (an invalid binding) when the renderer has no separate
   * opaque color view. */
  struct RIUpscalerTextureBinding opaqueColor;

  /* Caller-produced mask inputs, already written before record_resolve is
   * called. The implementation only reads these bindings and must not write
   * them. The two *Jittered masks use the ORIGINAL JITTERED input grid:
   * reactiveMaskJittered is the reactive mask and
   * compositionMaskJittered is the transparency-and-composition mask.
   * responsiveMaskUnjittered is in UNJITTERED image coordinates and is the
   * responsive mask. When any mask is valid, the provider must use it and
   * must not generate its own automatic reactive mask. When all are invalid,
   * the provider falls back to its documented default automatic behavior,
   * whose neutral response is the fallback. */
  struct RIUpscalerTextureBinding reactiveMaskJittered;
  struct RIUpscalerTextureBinding compositionMaskJittered;
  struct RIUpscalerTextureBinding responsiveMaskUnjittered;

  /* Caller-owned writable HDR destination at the output extent. On success,
   * the implementation writes this binding and leaves it in output.exitState;
   * the caller retains ownership. */
  struct RIUpscalerTextureBinding output;

  struct RICmd *cmd;
  uint32_t frameIndex;
  float deltaTimeMs;

  /* Jitter is the sample offset relative to pixel center in INPUT
   * (render-extent) pixels. Coordinates are top-left pixel coordinates and
   * each component must be in [-0.5, 0.5]. These conventions are also
   * defined by ri_temporal_camera.h; that header uses
   * jitterUV = jitterPixels / renderExtent. */
  float jitterPixels[2];
  float prevJitterPixels[2];

  /* Unjittered camera matrices, column-major and column-vector. The current
   * and previous matrices correspond to the current and previous camera poses
   * respectively. */
  float viewMat[16];
  float unjitteredProjMat[16];
  float prevViewMat[16];
  float prevUnjitteredProjMat[16];
  float zNear;
  float zFar;
  float verticalFovRadians;
  bool resetHistory;

  /* Per-axis factor that turns the stored motion texel into the contract's
   * motion (see above). {0, 0} is read as {1, 1}; a renderer that stores
   * PREVIOUS minus CURRENT passes {-1, -1}. Providers fold it into the SDK's
   * own motion-vector scale. */
  float motionScale[2];

  /* The depth binding stores this kind of depth. Soma's depth is always
   * device depth; the path-traced G-buffer of this renderer has none, so the
   * host converts and says which convention it produced. */
  bool depthInverted;  /* 1 at the near plane, 0 at the far plane */
  /* World units per metre is 1 / this. 0 is
   * read as 1. */
  float viewSpaceToMetersFactor;

  /* The HDR color view is pre-exposed by this scalar. MetalFX
   * consumes it as metadata; this contract intentionally has no
   * exposure-texture field. A value of 1 means no pre-exposure; 0 is read as 1. */
  float preExposure;
};

struct RIUpscalerOutput {
  bool success;
  /* On success, result identifies the caller-owned binding that actually holds
   * the HDR result at the prepared output extent. On failure, result is
   * invalid and no output contents may be consumed. */
  struct RIUpscalerTextureBinding result;
  /* The actual state in which result was left; normally result.exitState. */
  enum RIResourceState_e resultState;
  uint32_t resultStage;
};

struct RIUpscaler;

/* One provider. Every function receives the adapter it belongs to. */
struct RIUpscalerVTable {
  bool (*supports)(const struct RIUpscaler *self, enum RIUpscalerProvider_e provider,
                   enum RIUpscalerQuality_e quality);

  struct RIUpscalerExtent (*recommended_render_extent)(const struct RIUpscaler *self,
                                                       struct RIUpscalerExtent output,
                                                       enum RIUpscalerQuality_e quality);

  /* The phase count is for the prepared render/output extent pair. The
   * renderer should cycle phases using frameIndex and pass the resulting
   * jitter through RIUpscalerFrameInput. */
  uint32_t (*jitter_phase_count)(const struct RIUpscaler *self, struct RIUpscalerExtent render,
                                 struct RIUpscalerExtent output);

  /* This must succeed before the renderer is allowed to reduce render
   * resolution or enable camera jitter. If replacing a prepared SDK context,
   * the implementation must defer destruction of the entire old context and
   * all of its GPU resources through host.deferred; it must never dispose
   * them mid-frame. On failure the caller must fall back to native extent
   * with zero jitter and reset temporal history on the next frame. */
  bool (*prepare_context)(struct RIUpscaler *self, const struct RIUpscalerSettings *settings,
                          struct RIUpscalerExtent render, struct RIUpscalerExtent output);

  /* Records the temporal upscale/resolve into input->cmd and returns the HDR
   * output binding. prepare_context must have succeeded for this same extent
   * pair. If this returns success == false, NOTHING in input->output may be
   * assumed written; the caller must fall back to native extent with zero
   * jitter and reset temporal history on the next frame. */
  struct RIUpscalerOutput (*record_resolve)(struct RIUpscaler *self, struct RIUpscalerExtent render,
                                            struct RIUpscalerExtent output,
                                            const struct RIUpscalerFrameInput *input);

  /* Releases the adapter. A prepared context goes through host.deferred. */
  void (*destroy)(struct RIUpscaler *self);
};

struct RIUpscaler {
  const struct RIUpscalerVTable *vt;
  enum RIUpscalerProvider_e provider;
  struct RIUpscalerHost host;
  void *impl; /* provider state */
};

static inline bool ri_upscaler_supports(const struct RIUpscaler *u, enum RIUpscalerProvider_e provider,
                                        enum RIUpscalerQuality_e quality) {
  return u->vt->supports(u, provider, quality);
}
static inline struct RIUpscalerExtent ri_upscaler_recommended_render_extent(
    const struct RIUpscaler *u, struct RIUpscalerExtent output, enum RIUpscalerQuality_e quality) {
  return u->vt->recommended_render_extent(u, output, quality);
}
static inline uint32_t ri_upscaler_jitter_phase_count(const struct RIUpscaler *u,
                                                      struct RIUpscalerExtent render,
                                                      struct RIUpscalerExtent output) {
  return u->vt->jitter_phase_count(u, render, output);
}
static inline bool ri_upscaler_prepare_context(struct RIUpscaler *u,
                                               const struct RIUpscalerSettings *settings,
                                               struct RIUpscalerExtent render,
                                               struct RIUpscalerExtent output) {
  return u->vt->prepare_context(u, settings, render, output);
}
static inline struct RIUpscalerOutput ri_upscaler_record_resolve(
    struct RIUpscaler *u, struct RIUpscalerExtent render, struct RIUpscalerExtent output,
    const struct RIUpscalerFrameInput *input) {
  return u->vt->record_resolve(u, render, output, input);
}

/* Static, side-effect-free availability. Creates no context, allocates no GPU
 * resource and records no command. OFF is logically available to
 * ri_upscaler_query because it needs no adapter, but this function returns
 * false with "provider disabled" for OFF so its result means that no provider
 * should be created. `host` may be NULL (no device yet). */
bool ri_upscaler_available(const struct RIUpscalerHost *host, enum RIUpscalerProvider_e provider,
                           const char **outReason);

/* Writes the qualities this build/platform can actually use for `provider`
 * into `outQualities` (capacity `maxQualities`); returns how many were written. */
uint32_t ri_upscaler_available_qualities(const struct RIUpscalerHost *host,
                                         enum RIUpscalerProvider_e provider,
                                         enum RIUpscalerQuality_e *outQualities,
                                         uint32_t maxQualities);

/* Resolves a desired setting to what would actually run. Never creates a
 * context, allocates a GPU resource or records a command; safe to call from a
 * menu callback. An unavailable provider or unsupported quality resolves to
 * OFF with a reason rather than silently changing provider or quality. */
struct RIUpscalerStatus ri_upscaler_query(const struct RIUpscalerHost *host,
                                          const struct RIUpscalerSettings *desired);

/* Creates the adapter for a provider, or NULL for OFF / unavailable. This
 * allocates the adapter object only; prepare_context still owns SDK setup. */
struct RIUpscaler *ri_upscaler_create(const struct RIUpscalerHost *host,
                                      enum RIUpscalerProvider_e provider);
/* NULL is accepted. */
void ri_upscaler_destroy(struct RIUpscaler *upscaler);

/* ---- providers ----------------------------------------------------------
 * Each is compiled only when its RI_UPSCALE_* definition is set, and each
 * allocates only CPU-side state: no SDK context, GPU resource or command.
 * `*_unavailable_reason` returns NULL when the provider can run on `host`. */
#if defined(RI_UPSCALE_METALFX)
struct RIUpscaler *ri_metalfx_upscaler_create(const struct RIUpscalerHost *host);
const char *ri_metalfx_upscaler_unavailable_reason(const struct RIUpscalerHost *host);
#endif

#endif /* RI_UPSCALER_H */
