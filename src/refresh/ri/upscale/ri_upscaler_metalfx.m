/* Apple MetalFX temporal upscaler (macOS, Metal backend). C port of Soma's
 * MetalFxUpscaler.mm / MetalFxUpscaler.h.
 *
 * Objective-C against <MetalFX/MetalFX.h> directly rather than through
 * metal-c: the MetalFX surface is small, and metal-c handles are plain
 * { void *obj } wrappers around the same objects, so `.obj` casts to the id
 * types used here. Compiled with manual retain/release, like metal-c itself.
 *
 * MetalFX bakes texture formats and the input/output extents into the scaler
 * object, so the scaler is created in prepare_context from the formats the
 * presentation owner is expected to bind, and recreated in record_resolve if
 * the bindings it actually receives differ. Every retired scaler is released
 * through RIUpscalerHost::deferred, never mid-frame.
 *
 * Beyond Soma, whose bindings are always exactly the render and output
 * extents, the contract here lets a binding be a texture LARGER than the frame
 * it holds in its top-left rectangle:
 *  - Inputs. The scaler is then built for the texture size with MetalFX's
 *    dynamic-resolution content properties, and the render extent is passed as
 *    the input content size. MetalFX requires color, depth, motion and the
 *    reactive mask to be textures of one size.
 *  - Output. MetalFX has no output content size and insists that the output
 *    texture is exactly the scaler's output size, so a larger output binding
 *    is resolved into a provider-owned texture of the output extent and copied
 *    into the binding's top-left rectangle. */

#if __has_feature(objc_arc)
#error "ri_upscaler_metalfx.m uses manual retain/release; build it without -fobjc-arc"
#endif

#include "ri_upscaler.h"

#include "ri_command.h"
#include "ri_device.h"
#include "ri_platform.h"
#include "ri_texture.h"
#include "ri_texture_view.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !(DEVICE_IMPL_MTL)
#error "ri_upscaler_metalfx.m requires the RI Metal backend (RI_SUPPORT_METAL)"
#endif

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

/* The formats prepare_context builds its first scaler for: the ones Soma's
 * presentation owner binds (cGraphics::PogoColorFormat, DepthFormat and
 * VelocityFormat). The upscaler contract carries no formats at prepare time;
 * a host that binds others gets its scaler rebuilt on the first resolve. */
#define RI_METALFX_EXPECTED_COLOR_FORMAT RI_FORMAT_RGBA16_SFLOAT
#define RI_METALFX_EXPECTED_DEPTH_FORMAT RI_FORMAT_D32_SFLOAT_S8_UINT
#define RI_METALFX_EXPECTED_MOTION_FORMAT RI_FORMAT_RG16_SFLOAT

/* The formats (MTLPixelFormat values) and extents a scaler was built for. */
struct RIMetalFxScalerKey {
  uint32_t colorFormat;
  uint32_t depthFormat;
  uint32_t motionFormat;
  uint32_t outputFormat;
  uint32_t reactiveFormat; /* 0 = no reactive mask */
  struct RIUpscalerExtent render;
  struct RIUpscalerExtent output;
  /* Size of the input textures. Equal to `render` unless the bindings are
   * larger than the frame, which selects dynamic-resolution content. */
  struct RIUpscalerExtent inputTexture;
};

struct RIMetalFxUpscaler {
  struct RIUpscaler base;

  void *scaler; /* id<MTLFXTemporalScaler>, retained */
  struct RIMetalFxScalerKey scalerKey;
  /* id<MTLTexture>, retained: resolve target of scalerKey.output /
   * outputFormat, created on demand when the output binding is a larger
   * texture. Lives and dies with the scaler. */
  void *outputScratch;
  bool needsReset;

  bool prepared;
  enum RIUpscalerQuality_e preparedQuality;
  struct RIUpscalerExtent preparedRender;
  struct RIUpscalerExtent preparedOutput;
};

static bool ri_metalfx_is_non_zero_extent(struct RIUpscalerExtent e) {
  return e.width != 0 && e.height != 0;
}

static bool ri_metalfx_key_equal(const struct RIMetalFxScalerKey *a,
                                 const struct RIMetalFxScalerKey *b) {
  return a->colorFormat == b->colorFormat && a->depthFormat == b->depthFormat &&
         a->motionFormat == b->motionFormat && a->outputFormat == b->outputFormat &&
         a->reactiveFormat == b->reactiveFormat && ri_upscaler_extent_equal(a->render, b->render) &&
         ri_upscaler_extent_equal(a->output, b->output) &&
         ri_upscaler_extent_equal(a->inputTexture, b->inputTexture);
}

static bool ri_metalfx_extent_covers(struct RIUpscalerExtent outer, struct RIUpscalerExtent inner) {
  return outer.width >= inner.width && outer.height >= inner.height;
}

static struct RIUpscalerExtent ri_metalfx_texture_extent(id<MTLTexture> texture) {
  return (struct RIUpscalerExtent){(uint32_t)[texture width], (uint32_t)[texture height]};
}

/* Upscale ratios per quality, the table the vendors share. */
static bool ri_metalfx_quality_ratio(enum RIUpscalerQuality_e quality, float *out) {
  switch (quality) {
  case RI_UPSCALER_QUALITY_NATIVE_AA:
    *out = 1.0f;
    return true;
  case RI_UPSCALER_QUALITY_QUALITY:
    *out = 1.5f;
    return true;
  case RI_UPSCALER_QUALITY_BALANCED:
    *out = 1.7f;
    return true;
  case RI_UPSCALER_QUALITY_PERFORMANCE:
    *out = 2.0f;
    return true;
  case RI_UPSCALER_QUALITY_ULTRA_PERFORMANCE:
    *out = 3.0f;
    return true;
  default:
    break;
  }
  return false;
}

static id<MTLDevice> ri_metalfx_device(const struct RIUpscalerHost *host) {
  if (!host || !host->device || !RIIsTargetSelected(RI_DEVICE_API_MTL))
    return nil;
  return (id<MTLDevice>)host->device->mtl.device.obj;
}

/* The device's supported upscale range. macOS 13 has no query; Apple
 * documents 1x-2x there. */
static void ri_metalfx_scale_range(id<MTLDevice> device, float *outMin, float *outMax) {
  *outMin = 1.0f;
  *outMax = 2.0f;
  if (@available(macOS 14.0, *)) {
    *outMin = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
    *outMax = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
  }
}

/* The MTLTexture a binding names: the view when there is one (it carries the
 * bound subresource and format), else the backing texture. */
static id<MTLTexture> ri_metalfx_binding_texture(const struct RIUpscalerTextureBinding *binding) {
  if (binding->view && binding->view->mtl.texture.obj)
    return (id<MTLTexture>)binding->view->mtl.texture.obj;
  if (binding->texture && binding->texture->mtl.texture.obj)
    return (id<MTLTexture>)binding->texture->mtl.texture.obj;
  return nil;
}

static bool ri_metalfx_has_usage(id<MTLTexture> texture, MTLTextureUsage required) {
  return ([texture usage] & required) == required;
}

static bool ri_metalfx_reactive_mask_supported(void) {
  if (@available(macOS 14.4, *))
    return true;
  return false;
}

/* Null when MetalFX can run on this host's device; otherwise a static string
 * literal naming why not. Creates nothing. */
const char *ri_metalfx_upscaler_unavailable_reason(const struct RIUpscalerHost *host) {
  if (@available(macOS 13.0, *)) {
  } else {
    return "MetalFX requires macOS 13 or newer";
  }
  if (!host || !host->device)
    return "MetalFX graphics device is unavailable";
  if (!RIIsTargetSelected(RI_DEVICE_API_MTL))
    return "MetalFX requires the Metal renderer";
  id<MTLDevice> device = ri_metalfx_device(host);
  if (!device)
    return "Metal device is unavailable";
  if (![MTLFXTemporalScalerDescriptor supportsDevice:device])
    return "MetalFX temporal scaling is not supported on this GPU";
  return NULL;
}

static void ri_metalfx_release_object(struct RIDevice *device, void *payload) {
  (void)device;
  [(id)payload release];
}

/* A command buffer still in flight may reference the object; release it only
 * once the graphics timeline has passed it. Without a deferred queue the host
 * guarantees the device is idle. */
static void ri_metalfx_retire_object(struct RIMetalFxUpscaler *self, void *object) {
  if (!object)
    return;
  if (self->base.host.deferred)
    ri_deferred_free_push(self->base.host.deferred, ri_metalfx_release_object, object);
  else
    [(id)object release];
}

static void ri_metalfx_retire_scaler(struct RIMetalFxUpscaler *self) {
  void *scratch = self->outputScratch;
  self->outputScratch = NULL;
  ri_metalfx_retire_object(self, scratch);

  void *scaler = self->scaler;
  if (!scaler)
    return;
  self->scaler = NULL;
  memset(&self->scalerKey, 0, sizeof(self->scalerKey));
  self->needsReset = true;
  /* A command buffer still in flight may reference the scaler's internal
   * resources; release it only once the graphics timeline has passed them. */
  ri_metalfx_retire_object(self, scaler);
}

static bool ri_metalfx_create_scaler(struct RIMetalFxUpscaler *self,
                                     const struct RIMetalFxScalerKey *key) {
  ri_metalfx_retire_scaler(self);
  id<MTLDevice> device = ri_metalfx_device(&self->base.host);
  if (!device) {
    RI_Info("Graphics", "MetalFX: scaler creation failed: Metal device is unavailable");
    return false;
  }

  id<MTLFXTemporalScaler> scaler = nil;
  @autoreleasepool {
    MTLFXTemporalScalerDescriptor *desc = [[MTLFXTemporalScalerDescriptor alloc] init];
    desc.colorTextureFormat = (MTLPixelFormat)key->colorFormat;
    desc.depthTextureFormat = (MTLPixelFormat)key->depthFormat;
    desc.motionTextureFormat = (MTLPixelFormat)key->motionFormat;
    desc.outputTextureFormat = (MTLPixelFormat)key->outputFormat;
    desc.inputWidth = key->inputTexture.width;
    desc.inputHeight = key->inputTexture.height;
    desc.outputWidth = key->output.width;
    desc.outputHeight = key->output.height;
    desc.autoExposureEnabled = NO; /* the engine supplies preExposure */
    if (ri_upscaler_extent_equal(key->inputTexture, key->render)) {
      desc.inputContentPropertiesEnabled = NO;
    } else {
      /* The frame is the top-left `render` rectangle of larger textures:
       * dynamic-resolution content. Without these properties MetalFX derives
       * the only scale it accepts from inputWidth/Height, and rejects the
       * real content scale (output / render). */
      const float scaleX = (float)key->output.width / (float)key->render.width;
      const float scaleY = (float)key->output.height / (float)key->render.height;
      float minScale = 1.0f, maxScale = 2.0f;
      ri_metalfx_scale_range(device, &minScale, &maxScale);
      const float lo = (scaleX < scaleY ? scaleX : scaleY) * 0.99f;
      const float hi = (scaleX > scaleY ? scaleX : scaleY) * 1.01f;
      desc.inputContentPropertiesEnabled = YES;
      desc.inputContentMinScale = lo > minScale ? lo : minScale;
      desc.inputContentMaxScale = hi < maxScale ? hi : maxScale;
    }
    if (key->reactiveFormat != 0) {
      if (@available(macOS 14.4, *)) {
        desc.reactiveMaskTextureEnabled = YES;
        desc.reactiveMaskTextureFormat = (MTLPixelFormat)key->reactiveFormat;
      }
    }
    scaler = [desc newTemporalScalerWithDevice:device]; /* +1 */
    [desc release];
  }
  if (!scaler) {
    RI_Info("Graphics",
            "MetalFX: newTemporalScalerWithDevice failed (color %u, depth %u, motion %u, "
            "output %u, reactive %u, %ux%u in %ux%u -> %ux%u)",
            key->colorFormat, key->depthFormat, key->motionFormat, key->outputFormat,
            key->reactiveFormat, key->render.width, key->render.height, key->inputTexture.width,
            key->inputTexture.height, key->output.width, key->output.height);
    return false;
  }

  self->scaler = scaler;
  self->scalerKey = *key;
  self->needsReset = true;
  return true;
}

static bool ri_metalfx_supports(const struct RIUpscaler *base, enum RIUpscalerProvider_e provider,
                                enum RIUpscalerQuality_e quality) {
  if (provider != RI_UPSCALER_PROVIDER_METALFX)
    return false;
  float ratio = 1.0f;
  if (!ri_metalfx_quality_ratio(quality, &ratio))
    return false;
  if (ri_metalfx_upscaler_unavailable_reason(&base->host))
    return false;
  float minScale = 1.0f, maxScale = 1.0f;
  ri_metalfx_scale_range(ri_metalfx_device(&base->host), &minScale, &maxScale);
  const float kEpsilon = 1.0e-3f;
  return ratio >= minScale - kEpsilon && ratio <= maxScale + kEpsilon;
}

static struct RIUpscalerExtent ri_metalfx_recommended_render_extent(
    const struct RIUpscaler *base, struct RIUpscalerExtent output,
    enum RIUpscalerQuality_e quality) {
  (void)base;
  if (!ri_metalfx_is_non_zero_extent(output))
    return (struct RIUpscalerExtent){0, 0};
  float ratio = 1.0f;
  if (!ri_metalfx_quality_ratio(quality, &ratio) || ratio <= 1.0f)
    return output;
  struct RIUpscalerExtent render;
  render.width = (uint32_t)((float)output.width / ratio);
  render.height = (uint32_t)((float)output.height / ratio);
  if (render.width == 0)
    render.width = 1;
  if (render.height == 0)
    render.height = 1;
  return render;
}

static uint32_t ri_metalfx_jitter_phase_count(const struct RIUpscaler *base,
                                              struct RIUpscalerExtent render,
                                              struct RIUpscalerExtent output) {
  (void)base;
  if (!ri_metalfx_is_non_zero_extent(render) || !ri_metalfx_is_non_zero_extent(output))
    return 8;
  /* The common vendor rule: eight Halton samples scaled by the square of the
   * upscale factor, never fewer than eight. */
  const double upscale = (double)output.width / (double)render.width;
  const double requested = ceil(8.0 * upscale * upscale);
  if (requested <= 8.0)
    return 8;
  if (requested >= (double)UINT32_MAX)
    return UINT32_MAX;
  return (uint32_t)requested;
}

static bool ri_metalfx_prepare_context(struct RIUpscaler *base,
                                       const struct RIUpscalerSettings *settings,
                                       struct RIUpscalerExtent render,
                                       struct RIUpscalerExtent output) {
  struct RIMetalFxUpscaler *self = (struct RIMetalFxUpscaler *)base->impl;
  if (!settings) {
    RI_Info("Graphics", "MetalFX: PrepareContext failed: settings are null");
    return false;
  }
  if (!ri_metalfx_is_non_zero_extent(render) || !ri_metalfx_is_non_zero_extent(output)) {
    RI_Info("Graphics", "MetalFX: PrepareContext failed: render/output extent is zero");
    return false;
  }
  if (!ri_metalfx_supports(base, settings->provider, settings->quality)) {
    const char *reason = ri_metalfx_upscaler_unavailable_reason(&base->host);
    RI_Info("Graphics", "MetalFX: PrepareContext failed: %s",
            reason ? reason : "quality level is outside the device's scale range");
    ri_metalfx_retire_scaler(self);
    self->prepared = false;
    return false;
  }

  if (self->prepared && self->scaler && ri_upscaler_extent_equal(self->preparedRender, render) &&
      ri_upscaler_extent_equal(self->preparedOutput, output) &&
      self->preparedQuality == settings->quality)
    return true;

  /* Build the scaler now from the formats the presentation owner binds, so an
   * unsupported configuration fails here (where the caller can fall back to
   * native) rather than on the first resolve. record_resolve rebuilds it if
   * the real bindings differ. */
  struct RIMetalFxScalerKey key;
  memset(&key, 0, sizeof(key));
  key.colorFormat = (uint32_t)RIFormatToMTL(RI_METALFX_EXPECTED_COLOR_FORMAT);
  key.depthFormat = (uint32_t)RIFormatToMTL(RI_METALFX_EXPECTED_DEPTH_FORMAT);
  key.motionFormat = (uint32_t)RIFormatToMTL(RI_METALFX_EXPECTED_MOTION_FORMAT);
  key.outputFormat = (uint32_t)RIFormatToMTL(RI_METALFX_EXPECTED_COLOR_FORMAT);
  key.reactiveFormat = ri_metalfx_reactive_mask_supported() ? (uint32_t)MTLPixelFormatR8Unorm : 0u;
  key.render = render;
  key.output = output;
  key.inputTexture = render;
  if (!ri_metalfx_create_scaler(self, &key)) {
    self->prepared = false;
    return false;
  }

  self->prepared = true;
  self->preparedRender = render;
  self->preparedOutput = output;
  self->preparedQuality = settings->quality;
  return true;
}

static struct RIUpscalerOutput ri_metalfx_fail(const char *why) {
  struct RIUpscalerOutput failure;
  memset(&failure, 0, sizeof(failure));
  RI_Info("Graphics", "MetalFX: RecordResolve failed: %s", why);
  return failure;
}

static struct RIUpscalerOutput ri_metalfx_record_resolve(struct RIUpscaler *base,
                                                         struct RIUpscalerExtent render,
                                                         struct RIUpscalerExtent output,
                                                         const struct RIUpscalerFrameInput *input) {
  struct RIMetalFxUpscaler *self = (struct RIMetalFxUpscaler *)base->impl;

  if (!self->prepared || !ri_upscaler_extent_equal(render, self->preparedRender) ||
      !ri_upscaler_extent_equal(output, self->preparedOutput))
    return ri_metalfx_fail("PrepareContext has not succeeded for this extent pair");
  if (!input)
    return ri_metalfx_fail("frame input is null");
  if (!input->cmd)
    return ri_metalfx_fail("command buffer is null");
  if (!ri_upscaler_binding_valid(&input->color) || !ri_upscaler_binding_valid(&input->depth) ||
      !ri_upscaler_binding_valid(&input->motionVectors) ||
      !ri_upscaler_binding_valid(&input->output))
    return ri_metalfx_fail("a required binding is invalid");
  /* A binding's extent is its texture size, which may exceed the frame. */
  if (!ri_metalfx_extent_covers(input->color.extent, render) ||
      !ri_metalfx_extent_covers(input->depth.extent, render) ||
      !ri_metalfx_extent_covers(input->motionVectors.extent, render) ||
      !ri_metalfx_extent_covers(input->output.extent, output))
    return ri_metalfx_fail("a binding is smaller than the prepared extents");
  if (!(input->jitterPixels[0] >= -0.5f && input->jitterPixels[0] <= 0.5f &&
        input->jitterPixels[1] >= -0.5f && input->jitterPixels[1] <= 0.5f))
    return ri_metalfx_fail("jitter is outside the contract's [-0.5, 0.5] range");
  /* The contract reads a pre-exposure of 0 as 1 (no pre-exposure). */
  const float preExposure = input->preExposure == 0.0f ? 1.0f : input->preExposure;
  if (!isfinite(preExposure) || preExposure <= 0.0f)
    return ri_metalfx_fail("pre-exposure is not a positive finite value");

  /* {0, 0} is read as {1, 1}: the texel already is the contract's motion. */
  float motionScale[2] = {input->motionScale[0], input->motionScale[1]};
  if (motionScale[0] == 0.0f && motionScale[1] == 0.0f)
    motionScale[0] = motionScale[1] = 1.0f;
  if (!isfinite(motionScale[0]) || !isfinite(motionScale[1]))
    return ri_metalfx_fail("motion scale is not finite");

  struct RICmd *cmd = input->cmd;
  if (!mtlc_render_command_encoder_is_nil(cmd->mtl.render))
    return ri_metalfx_fail("called inside a rendering scope");

  id<MTLTexture> color = ri_metalfx_binding_texture(&input->color);
  id<MTLTexture> depth = ri_metalfx_binding_texture(&input->depth);
  id<MTLTexture> motion = ri_metalfx_binding_texture(&input->motionVectors);
  id<MTLTexture> outTex = ri_metalfx_binding_texture(&input->output);
  if (!color || !depth || !motion || !outTex)
    return ri_metalfx_fail("a required binding has no Metal texture");

  /* The Metal textures are the authority on size. MetalFX wants every input
   * to be the same size, and only the content rectangle may be smaller. */
  const struct RIUpscalerExtent inputTexture = ri_metalfx_texture_extent(color);
  const struct RIUpscalerExtent outputTexture = ri_metalfx_texture_extent(outTex);
  if (!ri_metalfx_extent_covers(inputTexture, render) ||
      !ri_metalfx_extent_covers(outputTexture, output))
    return ri_metalfx_fail("a bound Metal texture is smaller than the prepared extents");
  if (!ri_upscaler_extent_equal(ri_metalfx_texture_extent(depth), inputTexture) ||
      !ri_upscaler_extent_equal(ri_metalfx_texture_extent(motion), inputTexture))
    return ri_metalfx_fail("color, depth and motion textures differ in size, which MetalFX "
                           "does not accept");

  id<MTLTexture> reactive = nil;
  if (ri_metalfx_reactive_mask_supported() &&
      ri_upscaler_binding_valid(&input->reactiveMaskJittered) &&
      ri_metalfx_extent_covers(input->reactiveMaskJittered.extent, render)) {
    reactive = ri_metalfx_binding_texture(&input->reactiveMaskJittered);
    if (reactive && !ri_upscaler_extent_equal(ri_metalfx_texture_extent(reactive), inputTexture))
      return ri_metalfx_fail("the reactive mask texture is not the size of the color texture, "
                             "which MetalFX does not accept");
  }

  struct RIMetalFxScalerKey key;
  memset(&key, 0, sizeof(key));
  key.colorFormat = (uint32_t)[color pixelFormat];
  key.depthFormat = (uint32_t)[depth pixelFormat];
  key.motionFormat = (uint32_t)[motion pixelFormat];
  key.outputFormat = (uint32_t)[outTex pixelFormat];
  key.reactiveFormat = reactive ? (uint32_t)[reactive pixelFormat] : 0u;
  key.render = render;
  key.output = output;
  key.inputTexture = inputTexture;
  if (!self->scaler || !ri_metalfx_key_equal(&key, &self->scalerKey)) {
    if (!ri_metalfx_create_scaler(self, &key))
      return ri_metalfx_fail("could not create a scaler for the bound formats");
  }

  id<MTLFXTemporalScaler> scaler = (id<MTLFXTemporalScaler>)self->scaler;
  /* MetalFX only writes a texture of exactly its output size. A larger
   * output binding is resolved into a texture of our own and copied over. */
  const bool viaScratch = !ri_upscaler_extent_equal(outputTexture, output);
  id<MTLTexture> resolveTex = outTex;
  if (viaScratch) {
    if (!self->outputScratch) {
      @autoreleasepool {
        MTLTextureDescriptor *td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)key.outputFormat
                                                               width:output.width
                                                              height:output.height
                                                           mipmapped:NO];
        td.usage = [scaler outputTextureUsage];
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> scratch =
            [ri_metalfx_device(&self->base.host) newTextureWithDescriptor:td]; /* +1 */
        [scratch setLabel:@"MetalFX output (exact extent)"];
        self->outputScratch = scratch;
      }
      if (!self->outputScratch)
        return ri_metalfx_fail("could not create the exact-extent output texture");
    }
    resolveTex = (id<MTLTexture>)self->outputScratch;
  }

  if (!ri_metalfx_has_usage(color, [scaler colorTextureUsage]) ||
      !ri_metalfx_has_usage(depth, [scaler depthTextureUsage]) ||
      !ri_metalfx_has_usage(motion, [scaler motionTextureUsage]) ||
      !ri_metalfx_has_usage(resolveTex, [scaler outputTextureUsage]))
    return ri_metalfx_fail("a binding lacks the texture usage MetalFX requires");
  if (reactive) {
    if (@available(macOS 14.4, *)) {
      if (!ri_metalfx_has_usage(reactive, [scaler reactiveTextureUsage]))
        return ri_metalfx_fail("a binding lacks the texture usage MetalFX requires");
    }
  }

  /* MetalFX encodes its own passes into the command buffer, so no RI encoder
   * may be open around it. */
  RIMTL_CloseTransientEncoder(cmd);

  @autoreleasepool {
    scaler.colorTexture = color;
    scaler.depthTexture = depth;
    scaler.motionTexture = motion;
    scaler.outputTexture = resolveTex;
    if (@available(macOS 14.4, *))
      scaler.reactiveMaskTexture = reactive;
    scaler.inputContentWidth = render.width;
    scaler.inputContentHeight = render.height;

    /* Conversions from RI's conventions: jitter is
     * negated into the SDK's projection-offset convention, and
     * current-minus-previous UV motion becomes previous-minus-current render
     * pixels. */
    scaler.jitterOffsetX = -input->jitterPixels[0];
    scaler.jitterOffsetY = -input->jitterPixels[1];
    scaler.motionVectorScaleX = -(float)render.width * motionScale[0];
    scaler.motionVectorScaleY = -(float)render.height * motionScale[1];
    /* Soma's depth is always finite and non-reversed; here the host says
     * which convention its depth binding holds. */
    scaler.depthReversed = input->depthInverted ? YES : NO;
    scaler.preExposure = preExposure;
    scaler.reset = (input->resetHistory || self->needsReset) ? YES : NO;

    id<MTLCommandBuffer> commandBuffer = (id<MTLCommandBuffer>)cmd->mtl.cmdBuffer.obj;
    [scaler encodeToCommandBuffer:commandBuffer];

    if (viaScratch) {
      id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
      [blit copyFromTexture:resolveTex
                sourceSlice:0
                sourceLevel:0
               sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(output.width, output.height, 1)
                  toTexture:outTex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
      [blit endEncoding];
    }

    /* The bindings are borrowed; do not keep them alive past this frame. */
    scaler.colorTexture = nil;
    scaler.depthTexture = nil;
    scaler.motionTexture = nil;
    scaler.outputTexture = nil;
    if (@available(macOS 14.4, *))
      scaler.reactiveMaskTexture = nil;
  }
  self->needsReset = false;

  /* Metal's automatic hazard tracking orders this against surrounding work,
   * so the declared entry/exit states need no explicit transitions. */
  struct RIUpscalerOutput result;
  memset(&result, 0, sizeof(result));
  result.success = true;
  result.result = input->output;
  result.resultState = input->output.exitState;
  result.resultStage = input->output.exitStage;
  return result;
}

static void ri_metalfx_destroy(struct RIUpscaler *base) {
  struct RIMetalFxUpscaler *self = (struct RIMetalFxUpscaler *)base->impl;
  ri_metalfx_retire_scaler(self);
  free(self);
}

static const struct RIUpscalerVTable ri_metalfx_vtable = {
    .supports = ri_metalfx_supports,
    .recommended_render_extent = ri_metalfx_recommended_render_extent,
    .jitter_phase_count = ri_metalfx_jitter_phase_count,
    .prepare_context = ri_metalfx_prepare_context,
    .record_resolve = ri_metalfx_record_resolve,
    .destroy = ri_metalfx_destroy,
};

/* Allocates the adapter only; prepare_context owns the scaler. */
struct RIUpscaler *ri_metalfx_upscaler_create(const struct RIUpscalerHost *host) {
  struct RIMetalFxUpscaler *self = (struct RIMetalFxUpscaler *)calloc(1, sizeof(*self));
  if (!self)
    return NULL;
  self->base.vt = &ri_metalfx_vtable;
  self->base.provider = RI_UPSCALER_PROVIDER_METALFX;
  if (host)
    self->base.host = *host;
  self->base.impl = self;
  self->needsReset = true;
  self->preparedQuality = RI_UPSCALER_QUALITY_NATIVE_AA;
  return &self->base;
}
