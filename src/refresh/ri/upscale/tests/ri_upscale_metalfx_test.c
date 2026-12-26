/* End-to-end check of the MetalFX provider on a real Metal device: static
 * availability, the quality/extent/jitter queries, scaler creation in
 * prepare_context, and four recorded, submitted and awaited resolves:
 *   frame 0  bindings exactly the render/output extents; the scaler is rebuilt
 *            for the formats actually bound and the first one is retired
 *            through the deferred-free queue
 *   frame 1  the same bindings; the scaler is kept
 *   frame 2  textures LARGER than the render/output extents (the frame is their
 *            top-left rectangle); the scaler is rebuilt for dynamic-resolution
 *            content and the output goes through the provider's own texture
 *   frame 3  the same larger bindings; the scaler is kept
 * plus the rejection paths.
 *
 * Exit codes: 0 pass, 1 fail, 77 skipped (no Metal device, or the GPU has no
 * MetalFX temporal scaler). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"
#include "ri_types.h"
#include "ri_upscaler.h"

#define RENDER_W 960
#define RENDER_H 540
#define OUTPUT_W 1920
#define OUTPUT_H 1080
/* Allocation sizes of the larger-than-frame case. */
#define BIG_RENDER_W 1280
#define BIG_RENDER_H 768
#define BIG_OUTPUT_W 2048
#define BIG_OUTPUT_H 1152

static int g_errors;

static void log_sink(enum RILogLevel_e level, const char *message, void *user) {
  (void)user;
  static const char *names[] = {"info", "warn", "error", "fatal"};
  fprintf(stderr, "[ri %s] %s\n", names[level], message);
  if (level >= RI_LOG_ERROR)
    g_errors++;
  if (level == RI_LOG_FATAL)
    exit(1);
}

#define CHECK(cond, ...)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      fprintf(stderr, "ri_upscale_metalfx_test: FAIL: " __VA_ARGS__); \
      fprintf(stderr, "\n");                                          \
      return 1;                                                       \
    }                                                                 \
  } while (0)

struct Target {
  struct RITexture texture;
  struct RITextureView view;
  enum RI_Format_e format;
  uint32_t width, height;
};

static bool target_create(struct RIDevice *device, struct Target *t, enum RI_Format_e format,
                          uint32_t width, uint32_t height, uint32_t usage, const char *name) {
  memset(t, 0, sizeof(*t));
  t->format = format;
  t->width = width;
  t->height = height;

  struct RITextureDesc desc = {0};
  desc.type = RI_TEXTURE_2D;
  desc.format = format;
  desc.width = width;
  desc.height = height;
  desc.usage = usage;
  t->texture = ri_texture_create(device, &desc, 0);
  if (ri_texture_is_empty(&t->texture))
    return false;
  ri_texture_set_debug_object_name(&t->texture, device, name);

  struct RITextureViewDesc viewDesc = {0};
  viewDesc.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D;
  viewDesc.format = format;
  viewDesc.mipNum = 1;
  viewDesc.layerNum = 1;
  t->view = ri_texture_view_create(device, &t->texture, &viewDesc, 0);
  return !ri_texture_view_is_empty(&t->view);
}

static void target_dispose(struct RIDevice *device, struct Target *t) {
  ri_texture_view_dispose(&t->view, device);
  ri_texture_dispose(&t->texture, device);
}

/* The binding's extent is the texture's allocation size. */
static struct RIUpscalerTextureBinding target_binding(struct Target *t, enum RIResourceState_e state) {
  struct RIUpscalerTextureBinding b;
  memset(&b, 0, sizeof(b));
  b.texture = &t->texture;
  b.view = &t->view;
  b.format = t->format;
  b.extent.width = t->width;
  b.extent.height = t->height;
  b.mipCount = 1;
  b.layerCount = 1;
  b.entryState = state;
  b.exitState = state;
  b.entryStage = RI_STAGE_COMPUTE;
  b.exitStage = RI_STAGE_COMPUTE;
  return b;
}

struct TargetSet {
  struct Target color, depth, motion, out;
};

static bool target_set_create(struct RIDevice *device, struct TargetSet *s, uint32_t inW,
                              uint32_t inH, uint32_t outW, uint32_t outH) {
  /* Depth is plain D32 where prepare_context assumes Soma's D32S8, so the
   * first resolve has to replace the scaler. */
  return target_create(device, &s->color, RI_FORMAT_RGBA16_SFLOAT, inW, inH,
                       RI_USAGE_SHADER_RESOURCE | RI_USAGE_COLOR_ATTACHMENT, "metalfx.color") &&
         target_create(device, &s->depth, RI_FORMAT_D32_SFLOAT, inW, inH,
                       RI_USAGE_SHADER_RESOURCE | RI_USAGE_DEPTH_STENCIL_ATTACHMENT,
                       "metalfx.depth") &&
         target_create(device, &s->motion, RI_FORMAT_RG16_SFLOAT, inW, inH,
                       RI_USAGE_SHADER_RESOURCE | RI_USAGE_COLOR_ATTACHMENT, "metalfx.motion") &&
         target_create(device, &s->out, RI_FORMAT_RGBA16_SFLOAT, outW, outH,
                       RI_USAGE_SHADER_RESOURCE | RI_USAGE_SHADER_RESOURCE_STORAGE |
                           RI_USAGE_COLOR_ATTACHMENT,
                       "metalfx.output");
}

static void target_set_dispose(struct RIDevice *device, struct TargetSet *s) {
  target_dispose(device, &s->out);
  target_dispose(device, &s->motion);
  target_dispose(device, &s->depth);
  target_dispose(device, &s->color);
}

static void target_set_bind(struct TargetSet *s, struct RIUpscalerFrameInput *input) {
  input->color = target_binding(&s->color, RI_RESOURCE_STATE_SHADER_RESOURCE);
  input->depth = target_binding(&s->depth, RI_RESOURCE_STATE_SHADER_RESOURCE);
  input->motionVectors = target_binding(&s->motion, RI_RESOURCE_STATE_SHADER_RESOURCE);
  input->output = target_binding(&s->out, RI_RESOURCE_STATE_STORAGE_WRITE);
}

static void identity(float m[16]) {
  memset(m, 0, 16 * sizeof(float));
  m[0] = m[5] = m[10] = m[15] = 1.0f;
}

int main(void) {
  ri_set_log_sink(log_sink, NULL);

  struct RIBackendInit backend;
  memset(&backend, 0, sizeof(backend));
  backend.applicationName = "ri_upscale_metalfx_test";
  backend.api = RI_DEVICE_API_MTL;
  backend.mtl.enableValidation = 1;

  /* Before any renderer exists the provider must say so, not crash. */
  CHECK(ri_metalfx_upscaler_unavailable_reason(NULL) != NULL, "available without a host");

  if (InitRIRenderer(&backend) != RI_SUCCESS) {
    fprintf(stderr, "ri_upscale_metalfx_test: SKIP: no Metal instance\n");
    return 77;
  }
  uint32_t adapterCount = 0;
  EnumerateRIAdapters(NULL, &adapterCount);
  if (adapterCount == 0) {
    fprintf(stderr, "ri_upscale_metalfx_test: SKIP: no Metal adapter\n");
    ShutdownRIRenderer();
    return 77;
  }
  struct RIPhysicalAdapter *adapters =
      (struct RIPhysicalAdapter *)calloc(adapterCount, sizeof(*adapters));
  EnumerateRIAdapters(adapters, &adapterCount);

  struct RIDevice device;
  memset(&device, 0, sizeof(device));
  struct RIDeviceDesc deviceDesc;
  memset(&deviceDesc, 0, sizeof(deviceDesc));
  deviceDesc.physicalAdapter = &adapters[0];
  if (ri_device_init(&device, &deviceDesc) != RI_SUCCESS || !RIDeviceIsValid(&device)) {
    fprintf(stderr, "ri_upscale_metalfx_test: SKIP: adapter 0 cannot create an RI device\n");
    ShutdownRIRenderer();
    return 77;
  }

  struct RIDeferredFree deferred;
  ri_deferred_free_init(&deferred, 2);
  const struct RIUpscalerHost host = {&device, &deferred};

  const char *reason = ri_metalfx_upscaler_unavailable_reason(&host);
  if (reason) {
    fprintf(stderr, "ri_upscale_metalfx_test: SKIP: %s\n", reason);
    ri_device_dispose(&device);
    ShutdownRIRenderer();
    return 77;
  }
  g_errors = 0; /* from here on any RI error fails the test */

  struct RIUpscaler *upscaler = ri_metalfx_upscaler_create(&host);
  CHECK(upscaler != NULL, "ri_metalfx_upscaler_create");
  CHECK(upscaler->provider == RI_UPSCALER_PROVIDER_METALFX, "provider id");

  /* --- queries --- */
  CHECK(!ri_upscaler_supports(upscaler, RI_UPSCALER_PROVIDER_OFF, RI_UPSCALER_QUALITY_QUALITY),
        "claims to support another provider");
  CHECK(!ri_upscaler_supports(upscaler, RI_UPSCALER_PROVIDER_METALFX, RI_UPSCALER_QUALITY_COUNT),
        "claims to support an out-of-range quality");
  CHECK(ri_upscaler_supports(upscaler, RI_UPSCALER_PROVIDER_METALFX, RI_UPSCALER_QUALITY_NATIVE_AA),
        "NativeAA unsupported");
  CHECK(ri_upscaler_supports(upscaler, RI_UPSCALER_PROVIDER_METALFX,
                             RI_UPSCALER_QUALITY_PERFORMANCE),
        "Performance (2x) unsupported");
  printf("ri_upscale_metalfx_test: qualities:");
  static const char *qualityNames[RI_UPSCALER_QUALITY_COUNT] = {"NativeAA", "Quality", "Balanced",
                                                                "Performance", "UltraPerformance"};
  for (int q = 0; q < RI_UPSCALER_QUALITY_COUNT; q++)
    if (ri_upscaler_supports(upscaler, RI_UPSCALER_PROVIDER_METALFX, (enum RIUpscalerQuality_e)q))
      printf(" %s", qualityNames[q]);
  printf("\n");

  const struct RIUpscalerExtent output = {OUTPUT_W, OUTPUT_H};
  const struct RIUpscalerExtent zero = {0, 0};
  struct RIUpscalerExtent e;
  e = ri_upscaler_recommended_render_extent(upscaler, output, RI_UPSCALER_QUALITY_NATIVE_AA);
  CHECK(e.width == 1920 && e.height == 1080, "NativeAA extent %ux%u", e.width, e.height);
  e = ri_upscaler_recommended_render_extent(upscaler, output, RI_UPSCALER_QUALITY_QUALITY);
  CHECK(e.width == 1280 && e.height == 720, "Quality extent %ux%u", e.width, e.height);
  e = ri_upscaler_recommended_render_extent(upscaler, output, RI_UPSCALER_QUALITY_BALANCED);
  CHECK(e.width == 1129 && e.height == 635, "Balanced extent %ux%u", e.width, e.height);
  e = ri_upscaler_recommended_render_extent(upscaler, output, RI_UPSCALER_QUALITY_ULTRA_PERFORMANCE);
  CHECK(e.width == 640 && e.height == 360, "UltraPerformance extent %ux%u", e.width, e.height);
  e = ri_upscaler_recommended_render_extent(upscaler, zero, RI_UPSCALER_QUALITY_QUALITY);
  CHECK(e.width == 0 && e.height == 0, "zero output extent %ux%u", e.width, e.height);
  const struct RIUpscalerExtent render =
      ri_upscaler_recommended_render_extent(upscaler, output, RI_UPSCALER_QUALITY_PERFORMANCE);
  CHECK(render.width == RENDER_W && render.height == RENDER_H, "Performance extent %ux%u",
        render.width, render.height);

  CHECK(ri_upscaler_jitter_phase_count(upscaler, output, output) == 8, "native phase count");
  CHECK(ri_upscaler_jitter_phase_count(upscaler, render, output) == 32, "2x phase count %u",
        ri_upscaler_jitter_phase_count(upscaler, render, output));
  CHECK(ri_upscaler_jitter_phase_count(upscaler, zero, output) == 8, "zero-extent phase count");

  /* --- prepare --- */
  const struct RIUpscalerSettings settings = {RI_UPSCALER_PROVIDER_METALFX,
                                              RI_UPSCALER_QUALITY_PERFORMANCE};
  const struct RIUpscalerSettings wrongProvider = {RI_UPSCALER_PROVIDER_OFF,
                                                   RI_UPSCALER_QUALITY_PERFORMANCE};
  fprintf(stderr, "ri_upscale_metalfx_test: (two expected PrepareContext failures follow)\n");
  CHECK(!ri_upscaler_prepare_context(upscaler, &settings, zero, output), "prepared a zero extent");
  CHECK(!ri_upscaler_prepare_context(upscaler, &wrongProvider, render, output),
        "prepared another provider");
  CHECK(ri_upscaler_prepare_context(upscaler, &settings, render, output), "prepare_context");
  CHECK(ri_upscaler_prepare_context(upscaler, &settings, render, output), "repeated prepare_context");
  CHECK(arrlen(deferred.items) == 0, "prepare retired a scaler it should have kept");

  /* --- resources --- */
  struct TargetSet exact, big;
  CHECK(target_set_create(&device, &exact, RENDER_W, RENDER_H, OUTPUT_W, OUTPUT_H),
        "exact-extent textures");
  CHECK(target_set_create(&device, &big, BIG_RENDER_W, BIG_RENDER_H, BIG_OUTPUT_W, BIG_OUTPUT_H),
        "larger-than-frame textures");

  /* --- record --- */
  struct RIQueue *queue = &device.queues[RI_QUEUE_GRAPHICS];
  struct RIPool pool;
  struct RICmd cmd;
  memset(&pool, 0, sizeof(pool));
  memset(&cmd, 0, sizeof(cmd));
  ri_pool_init(&pool, &device, queue);
  ri_cmd_init(&cmd, &device, &pool);
  CHECK(!ri_cmd_is_empty(&cmd), "command buffer");

  struct RIUpscalerFrameInput input;
  memset(&input, 0, sizeof(input));
  input.cmd = &cmd;
  input.deltaTimeMs = 16.6f;
  identity(input.viewMat);
  identity(input.unjitteredProjMat);
  identity(input.prevViewMat);
  identity(input.prevUnjitteredProjMat);
  input.zNear = 0.1f;
  input.zFar = 1000.0f;
  input.verticalFovRadians = 1.0f;
  input.depthInverted = true;
  input.viewSpaceToMetersFactor = 1.0f;
  input.preExposure = 1.0f;
  input.motionScale[0] = -1.0f; /* previous-minus-current storage */
  input.motionScale[1] = -1.0f;

  /* Scalers (and the exact-extent output texture) awaiting deferred release
   * once each frame's resolve has been recorded; see the header comment. */
  static const int expectedDeferred[4] = {1, 1, 1, 1};

  for (uint32_t frame = 0; frame < 4; frame++) {
    struct TargetSet *set = frame < 2 ? &exact : &big;
    ri_deferred_free_advance(&deferred, &device);
    ri_cmd_begin(&cmd, &device);

    target_set_bind(set, &input);
    input.frameIndex = frame;
    input.prevJitterPixels[0] = input.jitterPixels[0];
    input.prevJitterPixels[1] = input.jitterPixels[1];
    input.jitterPixels[0] = (frame & 1) ? -0.25f : 0.25f;
    input.jitterPixels[1] = (frame & 1) ? 0.125f : -0.375f;
    input.resetHistory = frame == 0;

    if (frame == 0) {
      /* Rejections record nothing and leave the prepared scaler alone. */
      fprintf(stderr, "ri_upscale_metalfx_test: (five expected RecordResolve failures follow)\n");
      struct RIUpscalerOutput bad = ri_upscaler_record_resolve(upscaler, output, output, &input);
      CHECK(!bad.success, "resolved an extent pair that was never prepared");
      struct RIUpscalerFrameInput broken = input;
      broken.jitterPixels[0] = 0.75f;
      bad = ri_upscaler_record_resolve(upscaler, render, output, &broken);
      CHECK(!bad.success, "accepted jitter outside [-0.5, 0.5]");
      broken = input;
      broken.depth.texture = NULL;
      bad = ri_upscaler_record_resolve(upscaler, render, output, &broken);
      CHECK(!bad.success && bad.result.texture == NULL, "accepted an invalid depth binding");
      /* A binding smaller than the frame it is said to hold. */
      broken = input;
      broken.color.extent.width = RENDER_W - 1;
      bad = ri_upscaler_record_resolve(upscaler, render, output, &broken);
      CHECK(!bad.success, "accepted a color binding smaller than the render extent");
      /* Inputs of different sizes: MetalFX takes one size for all of them. */
      broken = input;
      broken.color = target_binding(&big.color, RI_RESOURCE_STATE_SHADER_RESOURCE);
      bad = ri_upscaler_record_resolve(upscaler, render, output, &broken);
      CHECK(!bad.success, "accepted color and depth textures of different sizes");
      CHECK(arrlen(deferred.items) == 0, "a rejected resolve retired the scaler");
    }

    const struct RIUpscalerOutput resolved =
        ri_upscaler_record_resolve(upscaler, render, output, &input);
    CHECK(resolved.success, "record_resolve (frame %u)", frame);
    CHECK(resolved.result.texture == &set->out.texture && resolved.result.view == &set->out.view,
          "frame %u: result is not the caller's output binding", frame);
    CHECK(resolved.resultState == RI_RESOURCE_STATE_STORAGE_WRITE &&
              resolved.resultStage == RI_STAGE_COMPUTE,
          "result state %u stage %u", (unsigned)resolved.resultState, resolved.resultStage);
    CHECK(arrlen(deferred.items) == expectedDeferred[frame],
          "frame %u: %d object(s) awaiting deferred release, expected %d", frame,
          (int)arrlen(deferred.items), expectedDeferred[frame]);

    ri_cmd_end(&cmd, &device);
    struct RICmd *cmds[1] = {&cmd};
    struct RISubmitDesc submit;
    memset(&submit, 0, sizeof(submit));
    submit.cmds = cmds;
    submit.cmdCount = 1;
    CHECK(ri_queue_submit(queue, &device, &submit) == RI_SUCCESS, "submit (frame %u)", frame);
    ri_queue_wait_idle(queue, &device);
    printf("ri_upscale_metalfx_test: frame %u resolved %ux%u (in %ux%u) -> %ux%u (in %ux%u)\n",
           frame, render.width, render.height, set->color.width, set->color.height, output.width,
           output.height, set->out.width, set->out.height);
  }

  /* The scaler retired in frame 2 is released once two later frames have begun. */
  ri_deferred_free_advance(&deferred, &device);
  CHECK(arrlen(deferred.items) == 0, "the retired scaler was not released on schedule");

  /* --- teardown: the live scaler and its exact-extent output texture go
   * through the queue as well --- */
  ri_upscaler_destroy(upscaler);
  CHECK(arrlen(deferred.items) == 2, "destroy deferred %d release(s), expected 2",
        (int)arrlen(deferred.items));
  ri_queue_wait_idle(queue, &device);
  ri_deferred_free_dispose(&deferred, &device);

  /* Without a queue the scaler is released on the spot. */
  const struct RIUpscalerHost immediateHost = {&device, NULL};
  upscaler = ri_metalfx_upscaler_create(&immediateHost);
  CHECK(upscaler != NULL, "second ri_metalfx_upscaler_create");
  CHECK(ri_upscaler_prepare_context(upscaler, &settings, render, output),
        "prepare_context without a deferred queue");
  ri_upscaler_destroy(upscaler);

  ri_cmd_dispose(&cmd, &device);
  ri_pool_dispose(&pool, &device);
  target_set_dispose(&device, &big);
  target_set_dispose(&device, &exact);
  ri_device_dispose(&device);
  ShutdownRIRenderer();
  free(adapters);

  CHECK(g_errors == 0, "%d RI error(s) were logged", g_errors);
  printf("ri_upscale_metalfx_test: ok\n");
  return 0;
}
