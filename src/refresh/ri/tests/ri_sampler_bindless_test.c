/* ri_sampler_create and a game-sized bindless block, checked on a real device.
 *
 * A compute shader reads a `gBindless` block of 8192 textures, 4 samplers and 64
 * structured buffers, indexing all three from a query buffer, and writes what it
 * sampled to a storage buffer. Only slots 0, 1, 4097 and 8191 (textures) and
 * 0, 1, 33 and 63 (buffers) are populated. Every sampler comes from
 * ri_sampler_create and each result is compared with the value its filter,
 * address mode, border colour and LOD clamp must produce. One texture / sampler
 * pair is bound discretely by name. A second pass rewrites the sampler slots.
 *
 * `ri_sampler_bindless_test metal` runs on the Metal backend, no argument on
 * Vulkan. Exit codes: 0 pass, 1 fail, 77 skipped (no usable adapter). */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_program.h"
#include "ri_program_helpers.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"
#include "ri_timeline.h"
#include "ri_types.h"

/* Mirrors ri_sampler_bindless_test.slang. */
#define TEXTURE_COUNT 8192
#define SAMPLER_COUNT 4
#define BUFFER_COUNT 64
#define QUERY_COUNT 32
#define DISCRETE 0xffffffffu

#define BUFFER_ELEMENTS 16
#define TEX_NUM 5 /* four bindless + one discrete */
#define BUF_NUM 4

struct Query {
  uint32_t texture, sampler, buffer, element;
  float uv[2];
  float lod;
  uint32_t pad;
};

struct Result {
  float color[4];
  uint32_t value;
  uint32_t pad[3];
};

struct Expect {
  float color[4];
  uint32_t value;
  const char *what;
};

static const uint32_t kTextureSlots[TEX_NUM - 1] = {0, 1, 4097, 8191};
static const uint32_t kBufferSlots[BUF_NUM] = {0, 1, 33, 63};
/* Blue channel of every texel of texture i: tells the textures apart. */
static const uint8_t kTextureTag[TEX_NUM] = {40, 80, 120, 160, 200};
/* Mip 1 (1x1) of the texture in slot 8191. */
static const uint8_t kMip1[4] = {10, 20, 250, 255};

static int g_errors;

static void log_sink(enum RILogLevel_e level, const char *message, void *user) {
  (void)user;
  static const char *names[] = {"info", "warn", "error", "fatal"};
  if (level >= RI_LOG_WARNING)
    fprintf(stderr, "[ri %s] %s\n", names[level], message);
  if (level >= RI_LOG_ERROR)
    g_errors++;
  if (level == RI_LOG_FATAL)
    exit(1);
}

static void *load_shader(void *user, const char *name, size_t *outSize) {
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

#define CHECK(cond, ...)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      fprintf(stderr, "ri_sampler_bindless_test: FAIL: " __VA_ARGS__); \
      fprintf(stderr, "\n");                                          \
      return 1;                                                       \
    }                                                                 \
  } while (0)

static uint32_t buffer_value(uint32_t slot, uint32_t element) { return 1000u * (slot + 1u) + element; }

/* Texel (x, y) of the 2x2 base level of texture `t`: red is x, green is y. */
static void set_query(struct Query *q, struct Expect *e, const char *what, uint32_t texture,
                      uint32_t sampler, float u, float v, float lod, uint32_t bufferSlot,
                      uint32_t element, float r, float g, float b, float a) {
  q->texture = texture;
  q->sampler = sampler;
  q->buffer = bufferSlot;
  q->element = element;
  q->uv[0] = u;
  q->uv[1] = v;
  q->lod = lod;
  q->pad = 0;
  e->color[0] = r;
  e->color[1] = g;
  e->color[2] = b;
  e->color[3] = a;
  e->value = buffer_value(bufferSlot, element);
  e->what = what;
}

static struct RISampler make_sampler(struct RIDevice *device, enum RISamplerFilter_e filter,
                                     enum RISamplerAddressMode_e address,
                                     enum RISamplerBorderColor_e border, float maxLod) {
  struct RISamplerDesc desc;
  memset(&desc, 0, sizeof(desc));
  desc.minFilter = desc.magFilter = (uint8_t)filter;
  desc.addressU = desc.addressV = desc.addressW = (uint8_t)address;
  desc.borderColor = (uint8_t)border;
  desc.maxLod = maxLod;
  return ri_sampler_create(device, &desc);
}

struct Scene {
  struct RIDevice *device;
  struct RIQueue *queue;
  struct RIProgram *program;
  struct RIBindlessDescriptorSet *bindless;
  struct RIBuffer *queries;
  struct RIBuffer *results;
  struct RITextureView *discreteView;
};

/* Fills in the queries, dispatches, and compares every result. */
static int run_pass(struct Scene *s, const char *passName, const struct Query *queries,
                    const struct Expect *expect, struct RISampler *discreteSampler) {
  struct RIDevice *device = s->device;
  memcpy(s->queries->mappedAddress, queries, sizeof(struct Query) * QUERY_COUNT);
  ri_buffer_flush_mapped_range(s->queries, device, 0, 0);
  memset(s->results->mappedAddress, 0xee, sizeof(struct Result) * QUERY_COUNT);
  ri_buffer_flush_mapped_range(s->results, device, 0, 0);

  struct RIPool pool;
  struct RICmd cmd;
  memset(&pool, 0, sizeof(pool));
  memset(&cmd, 0, sizeof(cmd));
  ri_pool_init(&pool, device, s->queue);
  ri_cmd_init(&cmd, device, &pool);
  CHECK(!ri_cmd_is_empty(&cmd), "%s: command buffer", passName);
  ri_cmd_begin(&cmd, device);
  ri_program_bind_compute_pipeline(s->program, device, &cmd, 1, "sampler_bindless.pipeline");
  CHECK(ri_program_bind_bindless_descriptor_set(s->program, &cmd, s->bindless, 0,
                                                RI_BIND_POINT_COMPUTE),
        "%s: binding the bindless set at set 0", passName);
  const struct RIProgramDescriptorBinding bindings[] = {
      ri_program_binding("gQueries",
                         ri_descriptor_storage_buffer(device, s->queries, 0,
                                                      sizeof(struct Query) * QUERY_COUNT,
                                                      sizeof(struct Query), false, true)),
      ri_program_binding("gResults",
                         ri_descriptor_storage_buffer(device, s->results, 0,
                                                      sizeof(struct Result) * QUERY_COUNT,
                                                      sizeof(struct Result), false, true)),
      ri_program_binding("gDiscreteTexture",
                         ri_descriptor_sampled_image(device, s->discreteView,
                                                     RI_RESOURCE_STATE_SHADER_RESOURCE)),
      ri_program_binding("gDiscreteSampler", ri_descriptor_sampler(device, discreteSampler)),
  };
  ri_program_bind_descriptors(s->program, device, &cmd, 0, bindings, ARRAY_COUNT(bindings),
                              RI_BIND_POINT_COMPUTE);
  ri_cmd_dispatch(&cmd, device, 1, 1, 1);
  ri_cmd_end(&cmd, device);

  struct RICmd *cmds[1] = {&cmd};
  struct RISubmitDesc submit;
  memset(&submit, 0, sizeof(submit));
  submit.cmds = cmds;
  submit.cmdCount = 1;
  CHECK(ri_queue_submit(s->queue, device, &submit) == RI_SUCCESS, "%s: submit", passName);
  ri_queue_wait_idle(s->queue, device);
  ri_cmd_dispose(&cmd, device);
  ri_pool_dispose(&pool, device);

  ri_buffer_invalidate_mapped_range(s->results, device, 0, 0);
  const struct Result *results = (const struct Result *)s->results->mappedAddress;
  int failures = 0;
  for (uint32_t i = 0; i < QUERY_COUNT; i++) {
    const struct Result *r = &results[i];
    const struct Expect *e = &expect[i];
    bool ok = r->value == e->value;
    /* 8-bit texels and the fixed-point filter weights GPUs use. */
    for (int c = 0; c < 4; c++)
      ok = ok && fabsf(r->color[c] - e->color[c]) <= 0.02f;
    if (!ok) {
      fprintf(stderr,
              "ri_sampler_bindless_test: FAIL: %s query %u (%s): got (%.3f %.3f %.3f %.3f) "
              "value %u, expected (%.3f %.3f %.3f %.3f) value %u\n",
              passName, i, e->what, r->color[0], r->color[1], r->color[2], r->color[3], r->value,
              e->color[0], e->color[1], e->color[2], e->color[3], e->value);
      failures++;
    }
  }
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  ri_set_log_sink(log_sink, NULL);
  ri_set_shader_loader(load_shader, NULL);

  const bool metal = argc > 1 && strcmp(argv[1], "metal") == 0;
  const char *backendName = metal ? "metal" : "vulkan";

  struct RIBackendInit backend;
  memset(&backend, 0, sizeof(backend));
  backend.applicationName = "ri_sampler_bindless_test";
  if (metal) {
#if (DEVICE_IMPL_MTL)
    backend.api = RI_DEVICE_API_MTL;
    backend.mtl.enableValidation = 1;
#else
    fprintf(stderr, "ri_sampler_bindless_test: SKIP: built without the Metal backend\n");
    return 77;
#endif
  } else {
#if (DEVICE_IMPL_VULKAN)
    backend.api = RI_DEVICE_API_VK;
    backend.vk.enableValidationLayer = 1;
#else
    fprintf(stderr, "ri_sampler_bindless_test: SKIP: built without the Vulkan backend\n");
    return 77;
#endif
  }
  if (InitRIRenderer(&backend) != RI_SUCCESS) {
    fprintf(stderr, "ri_sampler_bindless_test: SKIP: no %s instance\n", backendName);
    return 77;
  }
  uint32_t adapterCount = 0;
  EnumerateRIAdapters(NULL, &adapterCount);
  if (adapterCount == 0) {
    fprintf(stderr, "ri_sampler_bindless_test: SKIP: no %s adapter\n", backendName);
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
    fprintf(stderr, "ri_sampler_bindless_test: SKIP: adapter 0 cannot create an RI device\n");
    ShutdownRIRenderer();
    return 77;
  }
  if (!metal && !device.physicalAdapter.bindlessTier) {
    fprintf(stderr, "ri_sampler_bindless_test: SKIP: no descriptor indexing\n");
    ri_device_dispose(&device);
    ShutdownRIRenderer();
    return 77;
  }
  g_errors = 0; /* from here on any RI error or validation message fails the test */
  struct RIQueue *queue = &device.queues[RI_QUEUE_GRAPHICS];

  /* --- samplers: every field of the desc is exercised at least at creation --- */
  enum { S_NEAREST_CLAMP, S_LINEAR_CLAMP, S_BORDER_WHITE, S_NEAREST_REPEAT, S_MIRROR,
         S_BORDER_TRANSPARENT, S_BORDER_BLACK, S_BASE_LEVEL_ONLY, S_LINEAR_REPEAT, S_NUM };
  struct RISampler samplers[S_NUM];
  samplers[S_NEAREST_CLAMP] = make_sampler(&device, RI_SAMPLER_FILTER_NEAREST,
                                           RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE, 0, 0.0f);
  samplers[S_LINEAR_CLAMP] = make_sampler(&device, RI_SAMPLER_FILTER_LINEAR,
                                          RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE, 0, 0.0f);
  samplers[S_BORDER_WHITE] = make_sampler(&device, RI_SAMPLER_FILTER_NEAREST,
                                          RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER,
                                          RI_SAMPLER_BORDER_OPAQUE_WHITE, 0.0f);
  samplers[S_NEAREST_REPEAT] =
      make_sampler(&device, RI_SAMPLER_FILTER_NEAREST, RI_SAMPLER_ADDRESS_REPEAT, 0, 0.0f);
  samplers[S_MIRROR] = make_sampler(&device, RI_SAMPLER_FILTER_NEAREST,
                                    RI_SAMPLER_ADDRESS_MIRRORED_REPEAT, 0, 0.0f);
  samplers[S_BORDER_TRANSPARENT] = make_sampler(&device, RI_SAMPLER_FILTER_NEAREST,
                                                RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER,
                                                RI_SAMPLER_BORDER_TRANSPARENT_BLACK, 0.0f);
  samplers[S_BORDER_BLACK] = make_sampler(&device, RI_SAMPLER_FILTER_NEAREST,
                                          RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER,
                                          RI_SAMPLER_BORDER_OPAQUE_BLACK, 0.0f);
  samplers[S_BASE_LEVEL_ONLY] = make_sampler(&device, RI_SAMPLER_FILTER_NEAREST,
                                             RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE, 0, 0.25f);
  samplers[S_LINEAR_REPEAT] =
      make_sampler(&device, RI_SAMPLER_FILTER_LINEAR, RI_SAMPLER_ADDRESS_REPEAT, 0, 0.0f);
  for (int i = 0; i < S_NUM; i++)
    CHECK(!ri_sampler_is_empty(&samplers[i]) && samplers[i].cookie != 0, "sampler %d", i);

  /* Created and disposed only: anisotropy, trilinear + LOD range + bias, comparison. */
  {
    struct RISamplerDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.minFilter = desc.magFilter = desc.mipFilter = RI_SAMPLER_FILTER_LINEAR;
    desc.maxAnisotropy = 8.0f;
    desc.minLod = 1.0f;
    desc.maxLod = 4.0f;
    struct RISampler aniso = ri_sampler_create(&device, &desc);
    CHECK(!ri_sampler_is_empty(&aniso), "anisotropic sampler");
    ri_sampler_dispose(&aniso, &device);

    memset(&desc, 0, sizeof(desc));
    desc.minFilter = desc.magFilter = RI_SAMPLER_FILTER_LINEAR;
    desc.addressU = desc.addressV = desc.addressW = RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
    desc.compareFunc = RI_COMPARE_LESS_EQUAL;
    struct RISampler compare = ri_sampler_create(&device, &desc);
    CHECK(!ri_sampler_is_empty(&compare), "comparison sampler");
    ri_sampler_dispose(&compare, &device);

    /* Metal before macOS 26 and MoltenVK (portability subset) drop the bias with
     * a warning; the sampler still exists. */
    memset(&desc, 0, sizeof(desc));
    desc.mipBias = 1.0f;
    struct RISampler biased = ri_sampler_create(&device, &desc);
    CHECK(!ri_sampler_is_empty(&biased), "mip-biased sampler");
    ri_sampler_dispose(&biased, &device);

    /* Min / max reduction: created where the adapter has it, otherwise an empty
     * sampler and no error. */
    memset(&desc, 0, sizeof(desc));
    desc.minFilter = desc.magFilter = RI_SAMPLER_FILTER_LINEAR;
    desc.reduction = RI_SAMPLER_REDUCTION_MAX;
    const bool wantMinMax = device.physicalAdapter.isTextureFilterMinMaxSupported != 0;
    CHECK(!(metal && wantMinMax), "Metal must not advertise min/max reduction");
    struct RISampler reduced = ri_sampler_create(&device, &desc);
    CHECK(ri_sampler_is_empty(&reduced) == !wantMinMax,
          "min/max reduction sampler: adapter says %s, creation %s",
          wantMinMax ? "supported" : "unsupported",
          ri_sampler_is_empty(&reduced) ? "failed" : "succeeded");
    fprintf(stderr, "ri_sampler_bindless_test: min/max reduction %s on %s\n",
            wantMinMax ? "created" : "reported unsupported", backendName);
    if (!ri_sampler_is_empty(&reduced))
      ri_sampler_dispose(&reduced, &device);

    /* A desc that makes no sense is an error, and yields nothing. */
    memset(&desc, 0, sizeof(desc));
    desc.minLod = 4.0f;
    desc.maxLod = 1.0f;
    const int before = g_errors;
    struct RISampler invalid = ri_sampler_create(&device, &desc);
    CHECK(ri_sampler_is_empty(&invalid) && g_errors == before + 1, "inverted LOD range accepted");
    g_errors = before;
  }

  /* --- textures: 2x2 RGBA8; the one in slot 8191 also has a 1x1 mip --- */
  struct RIBufferDesc stagingDesc = {0};
  stagingDesc.size = TEX_NUM * 16 + 4;
  stagingDesc.usage = RI_BUFFER_USAGE_TRANSFER_SRC;
  stagingDesc.location = RI_MEMORY_HOST_UPLOAD;
  struct RIBuffer staging = ri_buffer_create(&device, &stagingDesc, 0);
  CHECK(!ri_buffer_is_empty(&staging) && staging.mappedAddress, "staging buffer");
  uint8_t *texels = (uint8_t *)staging.mappedAddress;
  for (uint32_t t = 0; t < TEX_NUM; t++)
    for (uint32_t y = 0; y < 2; y++)
      for (uint32_t x = 0; x < 2; x++) {
        uint8_t *p = &texels[t * 16 + (y * 2 + x) * 4];
        p[0] = x ? 255 : 0;
        p[1] = y ? 255 : 0;
        p[2] = kTextureTag[t];
        p[3] = 255;
      }
  memcpy(&texels[TEX_NUM * 16], kMip1, 4);
  ri_buffer_flush_mapped_range(&staging, &device, 0, 0);

  struct RITexture textures[TEX_NUM];
  struct RITextureView views[TEX_NUM];
  for (uint32_t t = 0; t < TEX_NUM; t++) {
    struct RITextureDesc texDesc = {0};
    texDesc.type = RI_TEXTURE_2D;
    texDesc.format = RI_FORMAT_RGBA8_UNORM;
    texDesc.width = 2;
    texDesc.height = 2;
    texDesc.mipNum = t == 3 ? 2 : 1;
    texDesc.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_DST;
    textures[t] = ri_texture_create(&device, &texDesc, 0);
    CHECK(!ri_texture_is_empty(&textures[t]), "texture %u", t);
    struct RITextureViewDesc viewDesc = {0};
    viewDesc.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D;
    viewDesc.format = RI_FORMAT_RGBA8_UNORM;
    viewDesc.mipNum = texDesc.mipNum;
    viewDesc.layerNum = 1;
    views[t] = ri_texture_view_create(&device, &textures[t], &viewDesc, 0);
    CHECK(!ri_texture_view_is_empty(&views[t]), "texture view %u", t);
  }
  {
    struct RIPool pool;
    struct RICmd cmd;
    memset(&pool, 0, sizeof(pool));
    memset(&cmd, 0, sizeof(cmd));
    ri_pool_init(&pool, &device, queue);
    ri_cmd_init(&cmd, &device, &pool);
    ri_cmd_begin(&cmd, &device);
    for (uint32_t t = 0; t < TEX_NUM; t++) {
      ri_cmd_texture_barrier(&cmd, ri_texture_barrier(&textures[t], RI_RESOURCE_STATE_UNDEFINED,
                                                      RI_RESOURCE_STATE_COPY_DST, RI_STAGE_NONE,
                                                      RI_STAGE_COPY));
      const uint32_t mips = t == 3 ? 2 : 1;
      for (uint32_t m = 0; m < mips; m++) {
        const uint32_t size = 2u >> m;
        struct RIBufferTextureCopyDesc copy = {0};
        copy.bufferOffset = m == 0 ? t * 16 : TEX_NUM * 16;
        copy.bufferRowLength = size;
        copy.bufferImageHeight = size;
        copy.bytesPerRow = size * 4;
        copy.bytesPerImage = size * size * 4;
        copy.mipLevel = m;
        copy.width = size;
        copy.height = size;
        copy.depth = 1;
        ri_cmd_copy_buffer_to_texture(&cmd, &device, &staging, &textures[t], &copy);
      }
      ri_cmd_texture_barrier(&cmd, ri_texture_barrier(&textures[t], RI_RESOURCE_STATE_COPY_DST,
                                                      RI_RESOURCE_STATE_SHADER_RESOURCE,
                                                      RI_STAGE_COPY, RI_STAGE_COMPUTE));
    }
    ri_cmd_end(&cmd, &device);
    struct RICmd *cmds[1] = {&cmd};
    struct RISubmitDesc submit;
    memset(&submit, 0, sizeof(submit));
    submit.cmds = cmds;
    submit.cmdCount = 1;
    CHECK(ri_queue_submit(queue, &device, &submit) == RI_SUCCESS, "upload submit");
    ri_queue_wait_idle(queue, &device);
    ri_cmd_dispose(&cmd, &device);
    ri_pool_dispose(&pool, &device);
  }

  /* --- buffers --- */
  struct RIBuffer dataBuffers[BUF_NUM];
  for (uint32_t b = 0; b < BUF_NUM; b++) {
    struct RIBufferDesc desc = {0};
    desc.size = BUFFER_ELEMENTS * sizeof(uint32_t);
    desc.usage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE;
    desc.location = RI_MEMORY_HOST_UPLOAD;
    dataBuffers[b] = ri_buffer_create(&device, &desc, 0);
    CHECK(!ri_buffer_is_empty(&dataBuffers[b]) && dataBuffers[b].mappedAddress, "data buffer %u", b);
    uint32_t *values = (uint32_t *)dataBuffers[b].mappedAddress;
    for (uint32_t e = 0; e < BUFFER_ELEMENTS; e++)
      values[e] = buffer_value(kBufferSlots[b], e);
    ri_buffer_flush_mapped_range(&dataBuffers[b], &device, 0, 0);
  }
  struct RIBufferDesc queryDesc = {0};
  queryDesc.size = sizeof(struct Query) * QUERY_COUNT;
  queryDesc.usage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE;
  queryDesc.location = RI_MEMORY_HOST_UPLOAD;
  struct RIBuffer queryBuffer = ri_buffer_create(&device, &queryDesc, 0);
  CHECK(!ri_buffer_is_empty(&queryBuffer) && queryBuffer.mappedAddress, "query buffer");
  struct RIBufferDesc resultDesc = {0};
  resultDesc.size = sizeof(struct Result) * QUERY_COUNT;
  resultDesc.usage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE;
  resultDesc.location = RI_MEMORY_HOST_READBACK;
  struct RIBuffer resultBuffer = ri_buffer_create(&device, &resultDesc, 0);
  CHECK(!ri_buffer_is_empty(&resultBuffer) && resultBuffer.mappedAddress, "result buffer");

  /* --- the bindless set: members of gBindless in order --- */
  const VkDescriptorBindingFlags bindlessFlags =
      VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
  const struct RIBindlessBinding bindlessBindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, TEXTURE_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, bindlessFlags},
      {1, VK_DESCRIPTOR_TYPE_SAMPLER, SAMPLER_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, bindlessFlags},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, BUFFER_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, bindlessFlags},
  };
  const VkDescriptorPoolSize poolSizes[] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, TEXTURE_COUNT},
      {VK_DESCRIPTOR_TYPE_SAMPLER, SAMPLER_COUNT},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, BUFFER_COUNT},
  };
  struct RIBindlessDescriptorSet bindless;
  ri_bindless_descriptor_set_initialize(&bindless, &device, bindlessBindings,
                                        ARRAY_COUNT(bindlessBindings), poolSizes,
                                        ARRAY_COUNT(poolSizes));

  struct RIBindlessWriteBinding writes[(TEX_NUM - 1) + SAMPLER_COUNT + BUF_NUM];
  memset(writes, 0, sizeof(writes));
  uint32_t writeCount = 0;
  for (uint32_t t = 0; t < TEX_NUM - 1; t++) {
    writes[writeCount].binding = 0;
    writes[writeCount].arrayElement = kTextureSlots[t];
    writes[writeCount++].descriptor =
        ri_descriptor_sampled_image(&device, &views[t], RI_RESOURCE_STATE_SHADER_RESOURCE);
  }
  for (uint32_t i = 0; i < SAMPLER_COUNT; i++) {
    writes[writeCount].binding = 1;
    writes[writeCount].arrayElement = i;
    writes[writeCount++].descriptor = ri_descriptor_sampler(&device, &samplers[i]);
  }
  for (uint32_t b = 0; b < BUF_NUM; b++) {
    writes[writeCount].binding = 2;
    writes[writeCount].arrayElement = kBufferSlots[b];
    writes[writeCount++].descriptor = ri_descriptor_storage_buffer(
        &device, &dataBuffers[b], 0, BUFFER_ELEMENTS * sizeof(uint32_t), sizeof(uint32_t), false,
        true);
  }
  CHECK(ri_bindless_descriptor_set_write_descriptors(&bindless, &device, writes, writeCount, NULL),
        "bindless writes");
  {
    /* Out-of-range elements must be refused, not written past the table. Vulkan
     * leaves that to the validation layer, so only Metal is asked. */
    if (metal) {
      struct RIBindlessWriteBinding bad = writes[0];
      bad.arrayElement = TEXTURE_COUNT;
      const int before = g_errors;
      CHECK(!ri_bindless_descriptor_set_write_descriptors(&bindless, &device, &bad, 1, NULL),
            "write past the end of the texture table was accepted");
      g_errors = before;
    }
  }

  /* --- program: gBindless is set 0 and caller-owned --- */
  struct RIProgram program;
  memset(&program, 0, sizeof(program));
  const struct RIBindlessLayout externalLayouts[1] = {ri_bindless_descriptor_set_layout(&bindless)};
  ri_load_slang_compute(&device, &program, "ri_sampler_bindless_test", "csMain", externalLayouts, 1);

  struct Scene scene = {&device, queue, &program, &bindless, &queryBuffer, &resultBuffer,
                        &views[4]};
  struct Query queries[QUERY_COUNT];
  struct Expect expect[QUERY_COUNT];
  const float tag0 = kTextureTag[0] / 255.0f, tag1 = kTextureTag[1] / 255.0f,
              tag2 = kTextureTag[2] / 255.0f, tag3 = kTextureTag[3] / 255.0f,
              tagD = kTextureTag[4] / 255.0f;
  const float mipR = kMip1[0] / 255.0f, mipG = kMip1[1] / 255.0f, mipB = kMip1[2] / 255.0f;
  uint32_t n;
  int failed = 0;

  /* Pass A. Sampler slots: nearest clamp, linear clamp, border white, nearest repeat. */
#define Q(what, tex, smp, u, v, lod, buf, el, r, g, b, a) \
  set_query(&queries[n], &expect[n], what, tex, smp, u, v, lod, buf, el, r, g, b, a), n++
  n = 0;
  Q("slot 0, nearest, texel (0,0)", 0, 0, 0.25f, 0.25f, 0, 0, 0, 0, 0, tag0, 1);
  Q("slot 1, nearest, texel (1,0)", 1, 0, 0.75f, 0.25f, 0, 1, 3, 1, 0, tag1, 1);
  Q("slot 4097, nearest, texel (0,1)", 4097, 0, 0.25f, 0.75f, 0, 33, 5, 0, 1, tag2, 1);
  Q("slot 8191, nearest, texel (1,1)", 8191, 0, 0.75f, 0.75f, 0, 63, 15, 1, 1, tag3, 1);
  Q("linear at the centre", 0, 1, 0.5f, 0.5f, 0, 0, 1, 0.5f, 0.5f, tag0, 1);
  Q("linear off centre", 4097, 1, 0.4f, 0.4f, 0, 33, 0, 0.3f, 0.3f, tag2, 1);
  Q("nearest off centre", 4097, 0, 0.4f, 0.4f, 0, 33, 1, 0, 0, tag2, 1);
  Q("border, opaque white", 1, 2, 1.5f, 0.25f, 0, 1, 0, 1, 1, 1, 1);
  Q("clamp to edge outside", 1, 0, 1.5f, 0.25f, 0, 1, 1, 1, 0, tag1, 1);
  Q("linear clamp to edge outside", 1, 1, 1.5f, 0.5f, 0, 1, 2, 1, 0.5f, tag1, 1);
  Q("repeat", 1, 3, 1.25f, 0.25f, 0, 63, 0, 0, 0, tag1, 1);
  Q("discrete texture, mirrored repeat", 0, DISCRETE, 1.25f, 0.25f, 0, 0, 2, 1, 0, tagD, 1);
  Q("discrete texture, inside", 0, DISCRETE, 0.25f, 0.75f, 0, 63, 14, 0, 1, tagD, 1);
  Q("mip 1, no LOD clamp, nearest", 8191, 0, 0.75f, 0.25f, 1, 63, 1, mipR, mipG, mipB, 1);
  Q("mip 1, no LOD clamp, linear", 8191, 1, 0.5f, 0.5f, 1, 63, 2, mipR, mipG, mipB, 1);
  while (n < QUERY_COUNT) {
    /* Threads spread over all populated slots. */
    const uint32_t k = n % 4;
    const float tags[4] = {tag0, tag1, tag2, tag3};
    Q("fill", kTextureSlots[k], 0, 0.75f, 0.75f, 0, kBufferSlots[3 - k], n % BUFFER_ELEMENTS, 1, 1,
      tags[k], 1);
  }
  failed |= run_pass(&scene, "pass A", queries, expect, &samplers[S_MIRROR]);

  /* Pass B rewrites the sampler slots: border transparent, border opaque black,
   * base level only, linear repeat. The GPU is idle (run_pass waits). */
  {
    const int slots[SAMPLER_COUNT] = {S_BORDER_TRANSPARENT, S_BORDER_BLACK, S_BASE_LEVEL_ONLY,
                                      S_LINEAR_REPEAT};
    struct RIBindlessWriteBinding rewrite[SAMPLER_COUNT];
    memset(rewrite, 0, sizeof(rewrite));
    for (uint32_t i = 0; i < SAMPLER_COUNT; i++) {
      rewrite[i].binding = 1;
      rewrite[i].arrayElement = i;
      rewrite[i].descriptor = ri_descriptor_sampler(&device, &samplers[slots[i]]);
    }
    CHECK(ri_bindless_descriptor_set_write_descriptors(&bindless, &device, rewrite, SAMPLER_COUNT,
                                                       NULL),
          "bindless sampler rewrite");
  }
  n = 0;
  Q("border, transparent black", 0, 0, -0.5f, 0.25f, 0, 0, 4, 0, 0, 0, 0);
  Q("border, opaque black", 0, 1, 0.25f, 1.5f, 0, 1, 4, 0, 0, 0, 1);
  Q("border sampler, inside", 4097, 0, 0.25f, 0.25f, 0, 33, 7, 0, 0, tag2, 1);
  Q("LOD clamp keeps mip 0", 8191, 2, 0.75f, 0.25f, 1, 63, 3, 1, 0, tag3, 1);
  Q("linear repeat across the seam", 1, 3, 0.0f, 0.25f, 0, 1, 5, 0.5f, 0, tag1, 1);
  Q("discrete texture, linear clamp", 0, DISCRETE, 0.5f, 0.5f, 0, 33, 9, 0.5f, 0.5f, tagD, 1);
  while (n < QUERY_COUNT) {
    const uint32_t k = n % 4;
    const float tags[4] = {tag0, tag1, tag2, tag3};
    Q("fill", kTextureSlots[k], 2, 0.25f, 0.25f, 0, kBufferSlots[k], n % BUFFER_ELEMENTS, 0, 0,
      tags[k], 1);
  }
#undef Q
  failed |= run_pass(&scene, "pass B", queries, expect, &samplers[S_LINEAR_CLAMP]);

  /* --- teardown --- */
  ri_program_dispose(&program, &device);
  ri_bindless_descriptor_set_destroy(&bindless, &device);
  ri_buffer_dispose(&resultBuffer, &device);
  ri_buffer_dispose(&queryBuffer, &device);
  for (uint32_t b = 0; b < BUF_NUM; b++)
    ri_buffer_dispose(&dataBuffers[b], &device);
  for (uint32_t t = 0; t < TEX_NUM; t++) {
    ri_texture_view_dispose(&views[t], &device);
    ri_texture_dispose(&textures[t], &device);
  }
  ri_buffer_dispose(&staging, &device);
  for (int i = 0; i < S_NUM; i++) {
    ri_sampler_dispose(&samplers[i], &device);
    CHECK(ri_sampler_is_empty(&samplers[i]), "sampler %d not empty after dispose", i);
  }
  ri_device_dispose(&device);
  ShutdownRIRenderer();
  free(adapters);

  CHECK(!failed, "sampled values differ (see above)");
  CHECK(g_errors == 0, "%d RI error / validation message(s) were logged", g_errors);
  printf("ri_sampler_bindless_test: ok (%s)\n", backendName);
  return 0;
}
