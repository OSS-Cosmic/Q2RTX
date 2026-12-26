/* End-to-end check of the RI D3D12 backend on a real device; the D3D12 counterpart of
 * ri_smoke.c. Renderer and device bring-up, buffer / texture / view creation, a compute
 * program built from a DXIL artifact (`.dxil` + `.meta` sidecar + Slang reflection
 * JSON), descriptor binding by name, root constants, dispatch, barriers, buffer and
 * image readback copies, submit, and readback.
 *
 * Differences from the Vulkan test that D3D12 imposes: a readback-heap buffer cannot
 * be a UAV, so the shader writes a device buffer that is then copied to a readback
 * buffer; and texture rows in a buffer are aligned to the adapter's row-pitch
 * alignment (256 bytes).
 *
 * Exit codes: 0 pass, 1 fail, 77 skipped (no usable D3D12 adapter). */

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

#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      fprintf(stderr, "ri_smoke_d3d12: FAIL: " __VA_ARGS__); \
      fprintf(stderr, "\n");                                 \
      return 1;                                              \
    }                                                        \
  } while (0)

int main(void) {
  ri_set_log_sink(log_sink, NULL);
  ri_set_shader_loader(load_shader, NULL);

  struct RIBackendInit backend;
  memset(&backend, 0, sizeof(backend));
  backend.api = RI_DEVICE_API_D3D12;
  backend.applicationName = "ri_smoke_d3d12";
  backend.d3d12.validationLevel = RI_D3D12_VALIDATION_LEVEL_STANDARD;
  if (InitRIRenderer(&backend) != RI_SUCCESS) {
    fprintf(stderr, "ri_smoke_d3d12: SKIP: no DXGI factory\n");
    return 77;
  }

  uint32_t adapterCount = 0;
  EnumerateRIAdapters(NULL, &adapterCount);
  if (adapterCount == 0) {
    fprintf(stderr, "ri_smoke_d3d12: SKIP: no D3D12 adapter\n");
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
    fprintf(stderr, "ri_smoke_d3d12: SKIP: adapter 0 cannot create an RI device\n");
    ShutdownRIRenderer();
    return 77;
  }
  g_errors = 0; /* from here on any RI error or validation message fails the test */

  /* --- resources --- */
  const uint64_t outSize = COUNT * sizeof(uint32_t);
  struct RIBufferDesc outDesc = {0};
  outDesc.size = outSize;
  outDesc.usage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE | RI_BUFFER_USAGE_TRANSFER_SRC;
  outDesc.location = RI_MEMORY_DEVICE;
  struct RIBuffer outBuffer = ri_buffer_create(&device, &outDesc, 0);
  CHECK(!ri_buffer_is_empty(&outBuffer), "output buffer");
  ri_buffer_set_debug_object_name(&outBuffer, &device, "smoke.out");

  struct RIBufferDesc outReadDesc = {0};
  outReadDesc.size = outSize;
  outReadDesc.usage = RI_BUFFER_USAGE_TRANSFER_DST;
  outReadDesc.location = RI_MEMORY_HOST_READBACK;
  struct RIBuffer outRead = ri_buffer_create(&device, &outReadDesc, 0);
  CHECK(!ri_buffer_is_empty(&outRead) && outRead.mappedAddress, "output readback buffer");

  uint32_t rowAlign = device.physicalAdapter.uploadBufferTextureRowAlignment;
  if (rowAlign == 0)
    rowAlign = 1;
  const uint32_t rowPitch = ((GRID * 4 + rowAlign - 1) / rowAlign) * rowAlign;
  struct RIBufferDesc readbackDesc = {0};
  readbackDesc.size = (uint64_t)rowPitch * GRID;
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
  CHECK(ri_program_find_reflection(&program, &outId), "gOut was not reflected");
  CHECK(ri_program_find_reflection(&program, &imageId), "gImage was not reflected");
  CHECK(ri_program_get_d3d12_root_signature(&program) != NULL, "no root signature");
  CHECK(program.hasPushConstant &&
            ri_program_get_d3d12_push_constant_root_parameter(&program) != UINT32_MAX &&
            ri_program_get_d3d12_push_constant_size(&program) >= 8,
        "root constants: present %d, parameter %u, size %u", (int)program.hasPushConstant,
        ri_program_get_d3d12_push_constant_root_parameter(&program),
        ri_program_get_d3d12_push_constant_size(&program));

  /* --- record --- */
  struct RIQueue *queue = &device.queues[RI_QUEUE_GRAPHICS];
  struct RIPool pool;
  struct RICmd cmd;
  memset(&pool, 0, sizeof(pool));
  memset(&cmd, 0, sizeof(cmd));
  ri_pool_init(&pool, &device, queue);
  ri_cmd_init(&cmd, &device, &pool);
  CHECK(!ri_cmd_is_empty(&cmd), "command list");

  ri_cmd_begin(&cmd, &device);
  ri_cmd_texture_barrier(&cmd, ri_texture_barrier(&texture, RI_RESOURCE_STATE_UNDEFINED,
                                                  RI_RESOURCE_STATE_STORAGE_WRITE, RI_STAGE_NONE,
                                                  RI_STAGE_COMPUTE));
  ri_cmd_buffer_barrier(&cmd, ri_buffer_barrier(&outBuffer, RI_RESOURCE_STATE_UNDEFINED,
                                                RI_RESOURCE_STATE_STORAGE_WRITE, RI_STAGE_NONE,
                                                RI_STAGE_COMPUTE));

  /* Bind twice: the second call must hit the pipeline and descriptor-table caches. */
  for (int pass = 0; pass < 2; pass++) {
    ri_program_bind_compute_pipeline(&program, &device, &cmd, 1, "smoke.pipeline");
    const struct RIProgramDescriptorBinding bindings[] = {
        ri_program_binding("gOut", ri_descriptor_storage_buffer(&device, &outBuffer, 0, outSize,
                                                                sizeof(uint32_t), false, true)),
        ri_program_binding("gImage", ri_descriptor_storage_image(&device, &view)),
        /* Not in this shader: must be ignored. */
        ri_program_binding("gNotThere", ri_descriptor_storage_image(&device, &view)),
    };
    ri_program_bind_descriptors(&program, &device, &cmd, 0, bindings, ARRAY_COUNT(bindings),
                                RI_BIND_POINT_COMPUTE);
  }
  CHECK(ri_program_get_d3d12_pipeline_cache_size(&program) == 1,
        "expected one cached pipeline, got %d",
        (int)ri_program_get_d3d12_pipeline_cache_size(&program));
  CHECK(ri_program_get_d3d12_descriptor_cache_size(&program) == 1,
        "expected one cached descriptor table, got %d",
        (int)ri_program_get_d3d12_descriptor_cache_size(&program));

  const uint32_t params[2] = {3, 7};
  ri_cmd_set_push_constants(&cmd, &device, &program, 0, sizeof(params), params);
  ri_cmd_dispatch(&cmd, &device, 1, 1, 1);

  ri_cmd_buffer_barrier(&cmd, ri_buffer_barrier(&outBuffer, RI_RESOURCE_STATE_STORAGE_WRITE,
                                                RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE,
                                                RI_STAGE_COPY));
  ri_cmd_copy_buffer(&cmd, &device, &outBuffer, 0, &outRead, 0, outSize);

  ri_cmd_texture_barrier(&cmd, ri_texture_barrier(&texture, RI_RESOURCE_STATE_STORAGE_WRITE,
                                                  RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE,
                                                  RI_STAGE_COPY));
  struct RIBufferTextureCopyDesc copy = {0};
  copy.bufferRowLength = rowPitch / 4;
  copy.bufferImageHeight = GRID;
  copy.bytesPerRow = rowPitch;
  copy.bytesPerImage = rowPitch * GRID;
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
  ri_buffer_invalidate_mapped_range(&outRead, &device, 0, 0);
  ri_buffer_invalidate_mapped_range(&readback, &device, 0, 0);
  const uint32_t *out = (const uint32_t *)outRead.mappedAddress;
  for (uint32_t i = 0; i < COUNT; i++)
    CHECK(out[i] == i * 3 + 7, "buffer[%u] = %u, expected %u", i, out[i], i * 3 + 7);
  const uint8_t *pixels = (const uint8_t *)readback.mappedAddress;
  for (uint32_t y = 0; y < GRID; y++) {
    for (uint32_t x = 0; x < GRID; x++) {
      const uint8_t *p = &pixels[(size_t)y * rowPitch + x * 4];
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
  ri_buffer_dispose(&outRead, &device);
  ri_buffer_dispose(&outBuffer, &device);
  ri_device_dispose(&device);
  ShutdownRIRenderer();
  free(adapters);

  CHECK(g_errors == 0, "%d RI error / validation message(s) were logged", g_errors);
  printf("ri_smoke_d3d12: ok\n");
  return 0;
}
