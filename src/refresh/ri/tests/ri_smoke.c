/* End-to-end check of the RI Vulkan backend on a real device: renderer and device
 * bring-up, buffer / texture / view creation, a compute program reflected from
 * SPIR-V, descriptor binding by name, push constants, dispatch, barriers, an
 * image-to-buffer copy, submit, and readback.
 *
 * Exit codes: 0 pass, 1 fail, 77 skipped (no usable Vulkan adapter). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_program.h"
#include "ri_program_helpers.h"
#include "ri_stb_ds.h"
#include "ri_renderer.h"
#include "ri_timeline.h"
#include "ri_types.h"

#define GRID 8
#define COUNT (GRID * GRID)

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
  snprintf(path, sizeof(path), "%s/%s", RI_SMOKE_SHADER_DIR, name);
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

#define CHECK(cond, ...)                                  \
  do {                                                    \
    if (!(cond)) {                                        \
      fprintf(stderr, "ri_smoke: FAIL: " __VA_ARGS__);    \
      fprintf(stderr, "\n");                              \
      return 1;                                           \
    }                                                     \
  } while (0)

int main(int argc, char **argv) {
  ri_set_log_sink(log_sink, NULL);
  ri_set_shader_loader(load_shader, NULL);

  /* `ri_smoke metal` runs the same sequence on the Metal backend. */
  const bool metal = argc > 1 && strcmp(argv[1], "metal") == 0;
  const bool vulkan = !metal;

  struct RIBackendInit backend;
  memset(&backend, 0, sizeof(backend));
  backend.applicationName = "ri_smoke";
  if (metal) {
#if (DEVICE_IMPL_MTL)
    backend.api = RI_DEVICE_API_MTL;
    backend.mtl.enableValidation = 1;
#else
    fprintf(stderr, "ri_smoke: SKIP: built without the Metal backend\n");
    return 77;
#endif
  } else {
#if (DEVICE_IMPL_VULKAN)
    backend.api = RI_DEVICE_API_VK;
    backend.vk.enableValidationLayer = 1;
#else
    fprintf(stderr, "ri_smoke: SKIP: built without the Vulkan backend\n");
    return 77;
#endif
  }
  if (InitRIRenderer(&backend) != RI_SUCCESS) {
    fprintf(stderr, "ri_smoke: SKIP: no %s instance\n", metal ? "Metal" : "Vulkan");
    return 77;
  }

  uint32_t adapterCount = 0;
  EnumerateRIAdapters(NULL, &adapterCount);
  if (adapterCount == 0) {
    fprintf(stderr, "ri_smoke: SKIP: no Vulkan adapter\n");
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
    fprintf(stderr, "ri_smoke: SKIP: adapter 0 cannot create an RI device\n");
    ShutdownRIRenderer();
    return 77;
  }
  g_errors = 0; /* from here on any RI error or validation message fails the test */

  /* --- resources --- */
  struct RIBufferDesc outDesc = {0};
  outDesc.size = COUNT * sizeof(uint32_t);
  outDesc.usage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE;
  outDesc.location = RI_MEMORY_HOST_READBACK;
  struct RIBuffer outBuffer = ri_buffer_create(&device, &outDesc, 0);
  CHECK(!ri_buffer_is_empty(&outBuffer) && outBuffer.mappedAddress, "output buffer");
  ri_buffer_set_debug_object_name(&outBuffer, &device, "smoke.out");
  memset(outBuffer.mappedAddress, 0xff, COUNT * sizeof(uint32_t));

  struct RIBufferDesc readbackDesc = {0};
  readbackDesc.size = COUNT * 4;
  readbackDesc.usage = RI_BUFFER_USAGE_TRANSFER_DST;
  readbackDesc.location = RI_MEMORY_HOST_READBACK;
  struct RIBuffer readback = ri_buffer_create(&device, &readbackDesc, 0);
  CHECK(!ri_buffer_is_empty(&readback) && readback.mappedAddress, "readback buffer");

  struct RITextureDesc texDesc = {0};
  texDesc.type = RI_TEXTURE_2D;
  texDesc.format = RI_FORMAT_RGBA8_UNORM;
  texDesc.width = GRID;
  texDesc.height = GRID;
  texDesc.usage = RI_USAGE_SHADER_RESOURCE_STORAGE | RI_USAGE_TRANSFER_SRC;
  struct RITexture texture = ri_texture_create(&device, &texDesc, 0);
  CHECK(!ri_texture_is_empty(&texture), "texture");
  ri_texture_set_debug_object_name(&texture, &device, "smoke.image");

  struct RITextureViewDesc viewDesc = {0};
  viewDesc.viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D;
  viewDesc.format = RI_FORMAT_RGBA8_UNORM;
  viewDesc.mipNum = 1;
  viewDesc.layerNum = 1;
  struct RITextureView view = ri_texture_view_create(&device, &texture, &viewDesc, 0);
  CHECK(!ri_texture_view_is_empty(&view), "texture view");

  /* --- program --- */
  struct RIProgram program;
  memset(&program, 0, sizeof(program));
  ri_load_slang_compute(&device, &program, "ri_smoke", "csMain", NULL, 0);
  const struct DescriptorBindingID outId = CreateDescriptorBindingID("gOut");
  const struct DescriptorBindingID imageId = CreateDescriptorBindingID("gImage");
  /* The reflection table and push-constant range are the Vulkan program's; Metal
   * keeps its slot table behind the backend (its bindings are checked by the
   * readback below). */
#if (DEVICE_IMPL_VULKAN)
  if (vulkan) {
    CHECK(ri_program_find_reflection(&program, &outId), "gOut was not reflected");
    CHECK(ri_program_find_reflection(&program, &imageId), "gImage was not reflected");
    CHECK(program.hasPushConstant && program.vk.pushConstant.size >= 8,
          "push constant block: present %d, size %u", (int)program.hasPushConstant,
          program.vk.pushConstant.size);
  } else
#endif
  {
    (void)outId;
    (void)imageId;
  }

  /* --- record --- */
  struct RIQueue *queue = &device.queues[RI_QUEUE_GRAPHICS];
  struct RIPool pool;
  struct RICmd cmd;
  memset(&pool, 0, sizeof(pool));
  memset(&cmd, 0, sizeof(cmd));
  ri_pool_init(&pool, &device, queue);
  ri_cmd_init(&cmd, &device, &pool);
  CHECK(!ri_cmd_is_empty(&cmd), "command buffer");

  ri_cmd_begin(&cmd, &device);
  ri_cmd_texture_barrier(&cmd, ri_texture_barrier(&texture, RI_RESOURCE_STATE_UNDEFINED,
                                                  RI_RESOURCE_STATE_STORAGE_WRITE, RI_STAGE_NONE,
                                                  RI_STAGE_COMPUTE));

  /* Bind twice: the second call must hit the pipeline and descriptor-set caches. */
  for (int pass = 0; pass < 2; pass++) {
    ri_program_bind_compute_pipeline(&program, &device, &cmd, 1, "smoke.pipeline");
    const struct RIProgramDescriptorBinding bindings[] = {
        ri_program_binding("gOut", ri_descriptor_storage_buffer(&device, &outBuffer, 0, outDesc.size,
                                                                sizeof(uint32_t), false, true)),
        ri_program_binding("gImage", ri_descriptor_storage_image(&device, &view)),
        /* Not in this shader: must be ignored. */
        ri_program_binding("gNotThere", ri_descriptor_storage_image(&device, &view)),
    };
    ri_program_bind_descriptors(&program, &device, &cmd, 0, bindings, ARRAY_COUNT(bindings),
                                RI_BIND_POINT_COMPUTE);
  }
  if (vulkan)
    CHECK(hmlen(program.pipeline) == 1, "expected one cached pipeline, got %d",
          (int)hmlen(program.pipeline));

  const uint32_t params[2] = {3, 7};
  ri_cmd_set_push_constants(&cmd, &device, &program, 0, sizeof(params), params);
  ri_cmd_dispatch(&cmd, &device, 1, 1, 1);

  ri_cmd_texture_barrier(&cmd, ri_texture_barrier(&texture, RI_RESOURCE_STATE_STORAGE_WRITE,
                                                  RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE,
                                                  RI_STAGE_COPY));
  struct RIBufferTextureCopyDesc copy = {0};
  copy.bufferRowLength = GRID;
  copy.bufferImageHeight = GRID;
  copy.bytesPerRow = GRID * 4;
  copy.bytesPerImage = COUNT * 4;
  copy.width = GRID;
  copy.height = GRID;
  copy.depth = 1;
  ri_cmd_copy_texture_to_buffer(&cmd, &device, &texture, &readback, &copy);
  ri_cmd_end(&cmd, &device);

  /* --- submit and wait --- */
  struct RICmd *cmds[1] = {&cmd};
  struct RISubmitDesc submit;
  memset(&submit, 0, sizeof(submit));
  submit.cmds = cmds;
  submit.cmdCount = 1;
  CHECK(ri_queue_submit(queue, &device, &submit) == RI_SUCCESS, "submit");
  ri_queue_wait_idle(queue, &device);

  /* --- verify --- */
  ri_buffer_invalidate_mapped_range(&outBuffer, &device, 0, 0);
  ri_buffer_invalidate_mapped_range(&readback, &device, 0, 0);
  const uint32_t *out = (const uint32_t *)outBuffer.mappedAddress;
  for (uint32_t i = 0; i < COUNT; i++)
    CHECK(out[i] == i * 3 + 7, "buffer[%u] = %u, expected %u", i, out[i], i * 3 + 7);
  const uint8_t *pixels = (const uint8_t *)readback.mappedAddress;
  for (uint32_t y = 0; y < GRID; y++) {
    for (uint32_t x = 0; x < GRID; x++) {
      const uint8_t *p = &pixels[(y * GRID + x) * 4];
      const int r = (int)(x * 255.0f / 7.0f + 0.5f), g = (int)(y * 255.0f / 7.0f + 0.5f);
      CHECK(abs((int)p[0] - r) <= 1 && abs((int)p[1] - g) <= 1 && p[2] == 0 && p[3] == 255,
            "pixel (%u,%u) = %u,%u,%u,%u", x, y, p[0], p[1], p[2], p[3]);
    }
  }

  /* --- teardown --- */
  ri_program_dispose(&program, &device);
  ri_cmd_dispose(&cmd, &device);
  ri_pool_dispose(&pool, &device);
  ri_texture_view_dispose(&view, &device);
  ri_texture_dispose(&texture, &device);
  ri_buffer_dispose(&readback, &device);
  ri_buffer_dispose(&outBuffer, &device);
  ri_device_dispose(&device);
  ShutdownRIRenderer();
  free(adapters);

  CHECK(g_errors == 0, "%d RI error / validation message(s) were logged", g_errors);
  printf("ri_smoke: ok (%s)\n", metal ? "metal" : "vulkan");
  return 0;
}
