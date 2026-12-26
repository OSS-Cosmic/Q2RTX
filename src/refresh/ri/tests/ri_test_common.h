/* Shared scaffolding of the RI device tests (ri_raster_test, ri_commands_test):
 * backend selection from argv, device bring-up, a log sink that counts errors, the
 * shader loader, and small create / record / readback helpers.
 *
 * `<test> metal` runs on the Metal backend, no argument on Vulkan.
 * Exit codes: 0 pass, 1 fail, 77 skipped (no usable adapter / backend not built). */

#ifndef RI_TEST_COMMON_H
#define RI_TEST_COMMON_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_program.h"
#include "ri_program_helpers.h"
#include "ri_query.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"
#include "ri_swapchain.h"
#include "ri_timeline.h"
#include "ri_types.h"

#ifndef RI_TEST_NAME
#define RI_TEST_NAME "ri_test"
#endif

static int g_errors;   /* RI errors and validation messages logged */
static int g_warnings; /* RI warnings logged */
static int g_failures; /* failed EXPECTs */

static void rt_log_sink(enum RILogLevel_e level, const char *message, void *user) {
  (void)user;
  static const char *names[] = {"info", "warn", "error", "fatal"};
  if (level >= RI_LOG_WARNING)
    fprintf(stderr, "[ri %s] %s\n", names[level], message);
  if (level == RI_LOG_WARNING)
    g_warnings++;
  if (level >= RI_LOG_ERROR)
    g_errors++;
  if (level == RI_LOG_FATAL)
    exit(1);
}

static void *rt_load_shader(void *user, const char *name, size_t *outSize) {
  (void)user;
  char path[1024];
  snprintf(path, sizeof(path), "%s/%s", RI_TEST_SHADER_DIR, name);
  *outSize = 0;
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  fseek(f, 0, SEEK_END);
  const long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *data = len > 0 ? malloc((size_t)len) : NULL;
  if (data && fread(data, 1, (size_t)len, f) == (size_t)len)
    *outSize = (size_t)len;
  fclose(f);
  return data;
}

/* Fatal: the test cannot continue. */
#define CHECK(cond, ...)                                  \
  do {                                                    \
    if (!(cond)) {                                        \
      fprintf(stderr, RI_TEST_NAME ": FAIL: " __VA_ARGS__); \
      fprintf(stderr, "\n");                              \
      return 1;                                           \
    }                                                     \
  } while (0)

/* Non-fatal: recorded, the remaining checks still run. */
#define EXPECT(cond, ...)                                 \
  do {                                                    \
    if (!(cond)) {                                        \
      if (g_failures < 40) {                              \
        fprintf(stderr, RI_TEST_NAME ": FAIL: " __VA_ARGS__); \
        fprintf(stderr, "\n");                            \
      }                                                   \
      g_failures++;                                       \
    }                                                     \
  } while (0)

struct RITest {
  bool metal;
  struct RIPhysicalAdapter *adapters;
  struct RIDevice device;
  struct RIQueue *queue;
  struct RIPool pool;
  struct RICmd cmd;
};

/* 0 ok, 77 skip. */
static int rt_init(struct RITest *t, int argc, char **argv) {
  memset(t, 0, sizeof(*t));
  ri_set_log_sink(rt_log_sink, NULL);
  ri_set_shader_loader(rt_load_shader, NULL);
  t->metal = argc > 1 && strcmp(argv[1], "metal") == 0;

  struct RIBackendInit backend;
  memset(&backend, 0, sizeof(backend));
  backend.applicationName = RI_TEST_NAME;
  if (t->metal) {
#if (DEVICE_IMPL_MTL)
    backend.api = RI_DEVICE_API_MTL;
    backend.mtl.enableValidation = 1;
#else
    fprintf(stderr, RI_TEST_NAME ": SKIP: built without the Metal backend\n");
    return 77;
#endif
  } else {
#if (DEVICE_IMPL_VULKAN)
    backend.api = RI_DEVICE_API_VK;
    backend.vk.enableValidationLayer = 1;
#else
    fprintf(stderr, RI_TEST_NAME ": SKIP: built without the Vulkan backend\n");
    return 77;
#endif
  }
  if (InitRIRenderer(&backend) != RI_SUCCESS) {
    fprintf(stderr, RI_TEST_NAME ": SKIP: no %s instance\n", t->metal ? "Metal" : "Vulkan");
    return 77;
  }
  uint32_t adapterCount = 0;
  EnumerateRIAdapters(NULL, &adapterCount);
  if (adapterCount == 0) {
    fprintf(stderr, RI_TEST_NAME ": SKIP: no adapter\n");
    ShutdownRIRenderer();
    return 77;
  }
  t->adapters = (struct RIPhysicalAdapter *)calloc(adapterCount, sizeof(*t->adapters));
  EnumerateRIAdapters(t->adapters, &adapterCount);
  struct RIDeviceDesc deviceDesc;
  memset(&deviceDesc, 0, sizeof(deviceDesc));
  deviceDesc.physicalAdapter = &t->adapters[0];
  if (ri_device_init(&t->device, &deviceDesc) != RI_SUCCESS || !RIDeviceIsValid(&t->device)) {
    fprintf(stderr, RI_TEST_NAME ": SKIP: adapter 0 cannot create an RI device\n");
    ShutdownRIRenderer();
    return 77;
  }
  t->queue = &t->device.queues[RI_QUEUE_GRAPHICS];
  ri_pool_init(&t->pool, &t->device, t->queue);
  ri_cmd_init(&t->cmd, &t->device, &t->pool);
  g_errors = 0; /* from here on any RI error or validation message fails the test */
  g_warnings = 0;
  return 0;
}

static void rt_shutdown(struct RITest *t) {
  ri_cmd_dispose(&t->cmd, &t->device);
  ri_pool_dispose(&t->pool, &t->device);
  ri_device_dispose(&t->device);
  ShutdownRIRenderer();
  free(t->adapters);
}

static bool rt_submit_and_wait(struct RITest *t) {
  struct RICmd *cmds[1] = {&t->cmd};
  struct RISubmitDesc submit;
  memset(&submit, 0, sizeof(submit));
  submit.cmds = cmds;
  submit.cmdCount = 1;
  if (ri_queue_submit(t->queue, &t->device, &submit) != RI_SUCCESS)
    return false;
  ri_queue_wait_idle(t->queue, &t->device);
  return true;
}

static struct RIBuffer rt_buffer(struct RITest *t, uint64_t size, uint32_t usage,
                                 enum RIMemoryLocation_e location) {
  struct RIBufferDesc desc = {0};
  desc.size = size;
  desc.usage = usage;
  desc.location = location;
  return ri_buffer_create(&t->device, &desc, 0);
}

static struct RIBuffer rt_readback(struct RITest *t, uint64_t size) {
  struct RIBuffer b = rt_buffer(t, size, RI_BUFFER_USAGE_TRANSFER_DST, RI_MEMORY_HOST_READBACK);
  if (b.mappedAddress)
    memset(b.mappedAddress, 0xcd, (size_t)size);
  return b;
}

static struct RITexture rt_texture(struct RITest *t, uint32_t format, uint32_t width,
                                   uint32_t height, uint32_t mips, uint32_t layers,
                                   uint32_t usage) {
  struct RITextureDesc desc = {0};
  desc.type = RI_TEXTURE_2D;
  desc.format = format;
  desc.width = width;
  desc.height = height;
  desc.mipNum = mips;
  desc.layerNum = layers;
  desc.usage = usage;
  return ri_texture_create(&t->device, &desc, 0);
}

static struct RITextureView rt_view(struct RITest *t, struct RITexture *texture,
                                    enum RITextureViewType_e type, uint32_t baseMip,
                                    uint32_t mipNum, uint32_t baseLayer, uint32_t layerNum) {
  struct RITextureViewDesc desc = {0};
  desc.viewType = type;
  desc.format = texture->format;
  desc.baseMip = baseMip;
  desc.mipNum = mipNum;
  desc.baseLayer = baseLayer;
  desc.layerNum = layerNum;
  return ri_texture_view_create(&t->device, texture, &desc, 0);
}

static void rt_barrier(struct RITest *t, struct RITexture *texture, uint32_t before,
                       uint32_t after) {
  struct RITextureBarrier b = ri_texture_barrier(texture, before, after, 0, 0);
  if (GetRIFormatProps(texture->format)->isDepth)
    b.aspect = RI_BARRIER_ASPECT_DEPTH;
  ri_cmd_texture_barrier(&t->cmd, b);
}

/* Copies one mip / layer of `texture` (in COPY_SRC state) into `dst` at `offset`. */
static void rt_copy_to_buffer(struct RITest *t, struct RITexture *texture, uint32_t mip,
                              uint32_t layer, uint32_t width, uint32_t height,
                              struct RIBuffer *dst, uint64_t offset) {
  const uint32_t stride = GetRIFormatProps(texture->format)->stride;
  struct RIBufferTextureCopyDesc copy = {0};
  copy.bufferOffset = offset;
  copy.bufferRowLength = width;
  copy.bufferImageHeight = height;
  copy.bytesPerRow = width * stride;
  copy.bytesPerImage = width * height * stride;
  copy.mipLevel = mip;
  copy.arrayLayer = layer;
  copy.width = width;
  copy.height = height;
  copy.depth = 1;
  ri_cmd_copy_texture_to_buffer(&t->cmd, &t->device, texture, dst, &copy);
}

static bool rt_rgba8_near(const uint8_t *p, int r, int g, int b, int a) {
  return abs((int)p[0] - r) <= 2 && abs((int)p[1] - g) <= 2 && abs((int)p[2] - b) <= 2 &&
         abs((int)p[3] - a) <= 2;
}

#endif /* RI_TEST_COMMON_H */
