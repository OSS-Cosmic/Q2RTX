/* Rasterization through RI on a real device, the same call sequence on Vulkan and
 * Metal, every result checked by reading pixels back:
 *
 *   (a) instanced 4-vertex triangle strip, per-instance data from a storage buffer
 *       (no vertex buffers), alpha blending, RGBA8 target
 *   (b) vertex buffer + 16-bit index buffer, firstIndex / vertexOffset, pipeline and
 *       buffers bound before the rendering scope opens
 *   (c) depth-only pass into layer 1 of a D32 2-layer array, vertex stage only, push
 *       constants, depth test; read back by a compute pass and by a copy
 *   (d) LOAD vs CLEAR load ops
 *   (e) viewport + scissor
 *   (f) line-list topology
 *   (g) Y orientation, winding / culling and the fragment position, under RI's
 *       negative-height viewport convention; and what a positive height does
 *   (h) rendering into a swapchain image (a headless CAMetalLayer)
 *
 * All but (h) are recorded into ONE command buffer, so render scopes, compute
 * dispatches and copies alternate the way a frame does. */

#define RI_TEST_NAME "ri_raster_test"
#include "ri_test_common.h"

#if (DEVICE_IMPL_MTL)
#include "metal-c/quartzcore.h"
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#define W 32
#define H 16
#define DEPTH_DIM 16

struct Params {
  float rect[4];
  float color[4];
  float misc[4];
};

struct Vertex {
  float pos[2];
  float color[4];
};

struct Target {
  struct RITexture texture;
  struct RITextureView view;
  struct RIBuffer readback;
  const uint8_t *pixels;
};

static bool target_create(struct RITest *t, struct Target *target, const char *name) {
  target->texture = rt_texture(t, RI_FORMAT_RGBA8_UNORM, W, H, 1, 1,
                               RI_USAGE_COLOR_ATTACHMENT | RI_USAGE_TRANSFER_SRC);
  if (ri_texture_is_empty(&target->texture))
    return false;
  ri_texture_set_debug_object_name(&target->texture, &t->device, name);
  target->view = rt_view(t, &target->texture, RI_VIEWTYPE_COLOR_ATTACHMENT, 0, 1, 0, 1);
  target->readback = rt_readback(t, W * H * 4);
  target->pixels = (const uint8_t *)target->readback.mappedAddress;
  return !ri_texture_view_is_empty(&target->view) && target->pixels;
}

static void target_dispose(struct RITest *t, struct Target *target) {
  ri_buffer_dispose(&target->readback, &t->device);
  ri_texture_view_dispose(&target->view, &t->device);
  ri_texture_dispose(&target->texture, &t->device);
}

/* Opens a scope on the whole colour target and sets the full, Y-flipped viewport. */
static void begin_color(struct RITest *t, struct RITextureView *view, uint32_t width,
                        uint32_t height, uint8_t loadOp, float r, float g, float b, float a) {
  struct RIRenderingAttachment color;
  memset(&color, 0, sizeof(color));
  color.view = *view;
  color.loadOp = loadOp;
  color.storeOp = RI_ATTACHMENT_STORE_OP_STORE;
  color.clearValue.color[0] = r;
  color.clearValue.color[1] = g;
  color.clearValue.color[2] = b;
  color.clearValue.color[3] = a;
  struct RIBeginRenderingDesc desc;
  memset(&desc, 0, sizeof(desc));
  desc.renderArea.width = width;
  desc.renderArea.height = height;
  desc.colorCount = 1;
  desc.colors = &color;
  ri_cmd_begin_rendering(&t->cmd, &t->device, &desc);
  const struct RIViewport viewport = {0.0f, (float)height, (float)width, -(float)height, 0.0f, 1.0f, false};
  const struct RIRect scissor = {0, 0, width, height};
  ri_cmd_set_viewport(&t->cmd, &t->device, &viewport);
  ri_cmd_set_scissor(&t->cmd, &t->device, &scissor);
}

/* Ends the scope and copies the target into its readback buffer. */
static void end_color_and_read(struct RITest *t, struct Target *target, struct RIBuffer *into) {
  ri_cmd_end_rendering(&t->cmd, &t->device);
  rt_barrier(t, &target->texture, RI_RESOURCE_STATE_RENDER_TARGET, RI_RESOURCE_STATE_COPY_SRC);
  rt_copy_to_buffer(t, &target->texture, 0, 0, W, H, into ? into : &target->readback, 0);
}

static const uint8_t *px(const uint8_t *pixels, uint32_t x, uint32_t y) {
  return &pixels[(y * W + x) * 4];
}

/* Every pixel inside [x0,x1) x [y0,y1) is `in`, every other pixel `out`. */
static void expect_rect(const char *what, const uint8_t *pixels, uint32_t x0, uint32_t y0,
                        uint32_t x1, uint32_t y1, const int in[4], const int out[4]) {
  for (uint32_t y = 0; y < H; y++) {
    for (uint32_t x = 0; x < W; x++) {
      const bool inside = x >= x0 && x < x1 && y >= y0 && y < y1;
      const int *e = inside ? in : out;
      const uint8_t *p = px(pixels, x, y);
      EXPECT(rt_rgba8_near(p, e[0], e[1], e[2], e[3]),
             "%s: pixel (%u,%u) = %u,%u,%u,%u, expected %d,%d,%d,%d", what, x, y, p[0], p[1], p[2],
             p[3], e[0], e[1], e[2], e[3]);
    }
  }
}

static void expect_px(const char *what, const uint8_t *pixels, uint32_t x, uint32_t y, int r,
                      int g, int b, int a) {
  const uint8_t *p = px(pixels, x, y);
  EXPECT(rt_rgba8_near(p, r, g, b, a), "%s: pixel (%u,%u) = %u,%u,%u,%u, expected %d,%d,%d,%d",
         what, x, y, p[0], p[1], p[2], p[3], r, g, b, a);
}

static const char *g_shaderBase;
static bool g_metal;

/* Vulkan has one SPIR-V module per entry point; Metal one .metal for the file. */
static const char *shader_name(const char *entry) {
  static char names[8][128];
  static int next;
  if (g_metal)
    return g_shaderBase;
  char *name = names[next++ % 8];
  snprintf(name, 128, "%s.%s", g_shaderBase, entry);
  return name;
}

static void load_graphics(struct RITest *t, struct RIProgram *program, const char *vs,
                          const char *ps) {
  memset(program, 0, sizeof(*program));
  if (ps) {
    ri_load_slang_graphics(&t->device, program, shader_name(vs), shader_name(ps), vs, ps, NULL, 0);
    return;
  }
  struct RIShaderArtifact bin = ri_program_load_shader_artifact(shader_name(vs), vs);
  const struct RIProgramModuleStage stages[1] = {
      ri_program_module_stage_from_artifact(RI_PROGRAM_STAGE_VERTEX, &bin, vs),
  };
  ri_program_initialize(program, &t->device, stages, 1, NULL, 0, vs);
  ri_shader_artifact_free(&bin);
}

static struct RIGraphicsPipelineDesc color_pipeline(enum RITopology_e topology) {
  struct RIGraphicsPipelineDesc desc = ri_graphics_pipeline_desc_default();
  desc.topology = topology;
  desc.blendCount = 1;
  desc.renderTarget.colorCount = 1;
  desc.renderTarget.colorFormats[0] = RI_FORMAT_RGBA8_UNORM;
  return desc;
}

static void vertex_layout(struct RIGraphicsPipelineDesc *desc) {
  desc->vertexInput.bindingCount = 1;
  desc->vertexInput.bindings[0].binding = 0;
  desc->vertexInput.bindings[0].stride = sizeof(struct Vertex);
  desc->vertexInput.bindings[0].inputRate = RI_VERTEX_INPUT_RATE_VERTEX;
  desc->vertexInput.attributeCount = 2;
  desc->vertexInput.attributes[0] =
      (struct RIVertexAttributeDesc){0, 0, RI_FORMAT_RG32_SFLOAT, offsetof(struct Vertex, pos)};
  desc->vertexInput.attributes[1] =
      (struct RIVertexAttributeDesc){1, 0, RI_FORMAT_RGBA32_SFLOAT, offsetof(struct Vertex, color)};
}

/* Pixel coordinates to clip space under the RI convention (y = +1 at the top). */
static float ndc_x(float pixel) { return pixel / (float)W * 2.0f - 1.0f; }
static float ndc_y(float pixel) { return 1.0f - pixel / (float)H * 2.0f; }

static void draw_rect(struct RITest *t, struct RIProgram *program, float x, float y, float w,
                      float h, float r, float g, float b, float a, float depth) {
  const struct Params params = {{x, y, w, h}, {r, g, b, a}, {depth, 0.0f, (float)W, (float)H}};
  ri_cmd_set_push_constants(&t->cmd, &t->device, program, 0, sizeof(params), &params);
  ri_cmd_draw(&t->cmd, &t->device, 4, 1, 0, 0);
}

static int test_swapchain(struct RITest *t, struct RIProgram *rectProgram);

int main(int argc, char **argv) {
  struct RITest test;
  struct RITest *t = &test;
  const int init = rt_init(t, argc, argv);
  if (init)
    return init;
  struct RIDevice *device = &t->device;
  struct RICmd *cmd = &t->cmd;
  g_metal = t->metal;
  g_shaderBase = "ri_raster_test";
  static const int kBlack[4] = {0, 0, 0, 255};

  /* --- programs --- */
  struct RIProgram instancedProgram, vertexProgram, rectProgram, fragCoordProgram, depthProgram,
      readDepthProgram;
  load_graphics(t, &instancedProgram, "vsInstanced", "psColor");
  load_graphics(t, &vertexProgram, "vsVertex", "psColor");
  load_graphics(t, &rectProgram, "vsRect", "psColor");
  load_graphics(t, &fragCoordProgram, "vsRect", "psFragCoord");
  load_graphics(t, &depthProgram, "vsDepth", NULL);
  memset(&readDepthProgram, 0, sizeof(readDepthProgram));
  ri_load_slang_compute(device, &readDepthProgram, shader_name("csReadDepth"), "csReadDepth", NULL, 0);

  /* --- resources --- */
  enum { T_INSTANCED, T_INDEXED, T_LOAD, T_VIEWPORT, T_LINES, T_YFLIP, T_YPOSITIVE, T_FRAGCOORD, T_COUNT };
  static const char *kTargetNames[T_COUNT] = {"raster.instanced", "raster.indexed", "raster.load",
                                              "raster.viewport",  "raster.lines",   "raster.yflip",
                                              "raster.ypositive", "raster.fragcoord"};
  struct Target targets[T_COUNT];
  memset(targets, 0, sizeof(targets));
  for (int i = 0; i < T_COUNT; i++)
    CHECK(target_create(t, &targets[i], kTargetNames[i]), "target %s", kTargetNames[i]);
  struct RIBuffer loadReadbackA = rt_readback(t, W * H * 4);
  CHECK(loadReadbackA.mappedAddress, "readback");

  /* (a) two instances: an opaque red left half, a half-transparent green centre. */
  struct Instance {
    float rect[4];
    float color[4];
  };
  struct RIBuffer instances = rt_buffer(t, 2 * sizeof(struct Instance),
                                        RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE, RI_MEMORY_HOST_UPLOAD);
  CHECK(instances.mappedAddress, "instance buffer");
  {
    const struct Instance data[2] = {{{0.0f, 0.0f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
                                     {{0.25f, 0.25f, 0.5f, 0.5f}, {0.0f, 1.0f, 0.0f, 0.5f}}};
    memcpy(instances.mappedAddress, data, sizeof(data));
    ri_buffer_flush_mapped_range(&instances, device, 0, 0);
  }

  /* (b) a blue quad over x [8,24) y [0,8). Two junk vertices and three junk indices
   * come first, skipped with vertexOffset and firstIndex.
   * (f) two lines. (g) the upper-left triangle TL, TR, BL: clockwise on screen. */
  enum { V_QUAD = 0, V_LINES = 6, V_TRIANGLE = 10, V_COUNT = 13 };
  struct RIBuffer vertices = rt_buffer(t, V_COUNT * sizeof(struct Vertex), RI_BUFFER_USAGE_VERTEX_BUFFER,
                                       RI_MEMORY_HOST_UPLOAD);
  struct RIBuffer indices =
      rt_buffer(t, 16 * sizeof(uint16_t), RI_BUFFER_USAGE_INDEX_BUFFER, RI_MEMORY_HOST_UPLOAD);
  CHECK(vertices.mappedAddress && indices.mappedAddress, "vertex / index buffers");
  {
    const struct Vertex data[V_COUNT] = {
        {{5.0f, 5.0f}, {1, 1, 1, 1}},
        {{-5.0f, 5.0f}, {1, 1, 1, 1}},
        {{ndc_x(8), ndc_y(0)}, {0, 0, 1, 1}},
        {{ndc_x(24), ndc_y(0)}, {0, 0, 1, 1}},
        {{ndc_x(8), ndc_y(8)}, {0, 0, 1, 1}},
        {{ndc_x(24), ndc_y(8)}, {0, 0, 1, 1}},
        /* horizontal line along row 5, pixel centres 2..14 */
        {{ndc_x(2.5f), ndc_y(5.5f)}, {1, 1, 0, 1}},
        {{ndc_x(14.5f), ndc_y(5.5f)}, {1, 1, 0, 1}},
        /* vertical line along column 20, pixel centres 2..12 */
        {{ndc_x(20.5f), ndc_y(2.5f)}, {0, 1, 1, 1}},
        {{ndc_x(20.5f), ndc_y(12.5f)}, {0, 1, 1, 1}},
        /* clip-space top-left, top-right, bottom-left */
        {{-1.0f, 1.0f}, {1, 1, 1, 1}},
        {{1.0f, 1.0f}, {1, 1, 1, 1}},
        {{-1.0f, -1.0f}, {1, 1, 1, 1}},
    };
    memcpy(vertices.mappedAddress, data, sizeof(data));
    ri_buffer_flush_mapped_range(&vertices, device, 0, 0);
    const uint16_t idx[9] = {0, 0, 0, 0, 1, 2, 2, 1, 3};
    memcpy(indices.mappedAddress, idx, sizeof(idx));
    ri_buffer_flush_mapped_range(&indices, device, 0, 0);
  }

  /* (c) depth array, one attachment view per layer and a sampled view of both. */
  struct RITexture depth =
      rt_texture(t, RI_FORMAT_D32_SFLOAT, DEPTH_DIM, DEPTH_DIM, 1, 2,
                 RI_USAGE_DEPTH_STENCIL_ATTACHMENT | RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_SRC);
  CHECK(!ri_texture_is_empty(&depth), "depth texture");
  ri_texture_set_debug_object_name(&depth, device, "raster.depth");
  struct RITextureView depthLayer[2] = {
      rt_view(t, &depth, RI_VIEWTYPE_DEPTH_STENCIL_ATTACHMENT, 0, 1, 0, 1),
      rt_view(t, &depth, RI_VIEWTYPE_DEPTH_STENCIL_ATTACHMENT, 0, 1, 1, 1),
  };
  struct RITextureView depthSampled = rt_view(t, &depth, RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY, 0, 1, 0, 2);
  CHECK(!ri_texture_view_is_empty(&depthLayer[0]) && !ri_texture_view_is_empty(&depthLayer[1]) &&
            !ri_texture_view_is_empty(&depthSampled),
        "depth views");
  const uint32_t depthTexels = DEPTH_DIM * DEPTH_DIM;
  struct RIBuffer depthOut = rt_buffer(t, 2 * depthTexels * sizeof(float),
                                       RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE, RI_MEMORY_HOST_READBACK);
  struct RIBuffer depthCopy = rt_readback(t, depthTexels * sizeof(float));
  CHECK(depthOut.mappedAddress && depthCopy.mappedAddress, "depth readback buffers");
  memset(depthOut.mappedAddress, 0, 2 * depthTexels * sizeof(float));

  /* ================= record: one command buffer ================= */
  ri_cmd_begin(cmd, device);
  for (int i = 0; i < T_COUNT; i++)
    rt_barrier(t, &targets[i].texture, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_RENDER_TARGET);
  rt_barrier(t, &depth, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_DEPTH_WRITE);

  /* --- (c) first, so a compute pass and a copy sit between render scopes --- */
  struct RIGraphicsPipelineDesc depthDesc = ri_graphics_pipeline_desc_default();
  depthDesc.topology = RI_TOPOLOGY_TRIANGLE_STRIP;
  depthDesc.depthStencil.depthTest = true;
  depthDesc.depthStencil.depthWrite = true;
  depthDesc.depthStencil.depthCompare = RI_COMPARE_LESS_EQUAL;
  depthDesc.renderTarget.depthFormat = RI_FORMAT_D32_SFLOAT;
  for (uint32_t layer = 0; layer < 2; layer++) {
    struct RIRenderingAttachment attachment;
    memset(&attachment, 0, sizeof(attachment));
    attachment.view = depthLayer[layer];
    attachment.loadOp = RI_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = RI_ATTACHMENT_STORE_OP_STORE;
    attachment.clearValue.depth = layer == 0 ? 0.25f : 1.0f;
    struct RIBeginRenderingDesc pass;
    memset(&pass, 0, sizeof(pass));
    pass.renderArea.width = DEPTH_DIM;
    pass.renderArea.height = DEPTH_DIM;
    pass.depthStencil = &attachment;
    ri_cmd_begin_rendering(cmd, device, &pass);
    if (layer == 1) {
      const struct RIViewport viewport = {0.0f, DEPTH_DIM, DEPTH_DIM, -(float)DEPTH_DIM, 0.0f, 1.0f, false};
      const struct RIRect scissor = {0, 0, DEPTH_DIM, DEPTH_DIM};
      ri_cmd_set_viewport(cmd, device, &viewport);
      ri_cmd_set_scissor(cmd, device, &scissor);
      ri_program_bind_pipeline(&depthProgram, device, cmd, 1, "raster.depth", &depthDesc);
      /* 0.5 over x,y [4,12); then 0.75 over [0,8), which loses the depth test where
       * the two overlap. */
      draw_rect(t, &depthProgram, 0.25f, 0.25f, 0.5f, 0.5f, 0, 0, 0, 0, 0.5f);
      draw_rect(t, &depthProgram, 0.0f, 0.0f, 0.5f, 0.5f, 0, 0, 0, 0, 0.75f);
    }
    ri_cmd_end_rendering(cmd, device);
  }
  rt_barrier(t, &depth, RI_RESOURCE_STATE_DEPTH_WRITE, RI_RESOURCE_STATE_SHADER_RESOURCE);
  ri_program_bind_compute_pipeline(&readDepthProgram, device, cmd, 1, "raster.readDepth");
  {
    const struct RIProgramDescriptorBinding bindings[] = {
        ri_program_binding("gDepth", ri_descriptor_sampled_image(device, &depthSampled,
                                                                 RI_RESOURCE_STATE_SHADER_RESOURCE)),
        ri_program_binding("gDepthOut",
                           ri_descriptor_storage_buffer(device, &depthOut, 0, 2 * depthTexels * sizeof(float),
                                                        sizeof(float), false, true)),
    };
    ri_program_bind_descriptors(&readDepthProgram, device, cmd, 0, bindings, ARRAY_COUNT(bindings),
                                RI_BIND_POINT_COMPUTE);
  }
  ri_cmd_dispatch(cmd, device, DEPTH_DIM / 8, DEPTH_DIM / 8, 1);
  rt_barrier(t, &depth, RI_RESOURCE_STATE_SHADER_RESOURCE, RI_RESOURCE_STATE_COPY_SRC);
  rt_copy_to_buffer(t, &depth, 0, 1, DEPTH_DIM, DEPTH_DIM, &depthCopy, 0);

  /* --- (a) instanced strip with alpha blending, straight after the copy --- */
  begin_color(t, &targets[T_INSTANCED].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
  {
    struct RIGraphicsPipelineDesc desc = color_pipeline(RI_TOPOLOGY_TRIANGLE_STRIP);
    desc.blend[0].blendEnable = true;
    desc.blend[0].srcColor = RI_BLEND_SRC_ALPHA;
    desc.blend[0].dstColor = RI_BLEND_ONE_MINUS_SRC_ALPHA;
    desc.blend[0].srcAlpha = RI_BLEND_ONE;
    desc.blend[0].dstAlpha = RI_BLEND_ONE_MINUS_SRC_ALPHA;
    ri_program_bind_pipeline(&instancedProgram, device, cmd, 1, "raster.instanced", &desc);
    const struct RIProgramDescriptorBinding bindings[] = {
        ri_program_binding("gInstances",
                           ri_descriptor_storage_buffer(device, &instances, 0, 2 * sizeof(struct Instance),
                                                        sizeof(struct Instance), false, true)),
    };
    ri_program_bind_descriptors(&instancedProgram, device, cmd, 0, bindings, ARRAY_COUNT(bindings),
                                RI_BIND_POINT_GRAPHICS);
    ri_cmd_draw(cmd, device, 4, 2, 0, 0);
  }
  end_color_and_read(t, &targets[T_INSTANCED], NULL);

  /* --- (b) indexed draw; pipeline, vertex and index buffers bound BEFORE the scope --- */
  {
    struct RIGraphicsPipelineDesc desc = color_pipeline(RI_TOPOLOGY_TRIANGLE_LIST);
    vertex_layout(&desc);
    ri_program_bind_pipeline(&vertexProgram, device, cmd, 1, "raster.indexed", &desc);
    struct RIBuffer *vbs[1] = {&vertices};
    ri_cmd_bind_vertex_buffers(cmd, 0, 1, vbs, NULL);
    ri_cmd_bind_index_buffer(cmd, device, &indices, 0, RI_INDEX_TYPE_16);
    begin_color(t, &targets[T_INDEXED].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
    ri_cmd_draw_indexed(cmd, device, 6, 1, 3, 2, 0);
    end_color_and_read(t, &targets[T_INDEXED], NULL);
  }

  /* --- (d) CLEAR with no draw, then LOAD + a draw, then CLEAR again --- */
  struct RIGraphicsPipelineDesc rectDesc = color_pipeline(RI_TOPOLOGY_TRIANGLE_STRIP);
  begin_color(t, &targets[T_LOAD].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0.2f, 0.4f, 0.6f, 1.0f);
  ri_cmd_end_rendering(cmd, device);
  begin_color(t, &targets[T_LOAD].view, W, H, RI_ATTACHMENT_LOAD_OP_LOAD, 1, 1, 1, 1);
  ri_program_bind_pipeline(&rectProgram, device, cmd, 1, "raster.rect", &rectDesc);
  draw_rect(t, &rectProgram, 0.0f, 0.0f, 0.25f, 1.0f, 1, 0, 0, 1, 0.0f);
  end_color_and_read(t, &targets[T_LOAD], &loadReadbackA);
  rt_barrier(t, &targets[T_LOAD].texture, RI_RESOURCE_STATE_COPY_SRC, RI_RESOURCE_STATE_RENDER_TARGET);
  begin_color(t, &targets[T_LOAD].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 1.0f, 1.0f, 0.0f, 1.0f);
  end_color_and_read(t, &targets[T_LOAD], NULL);

  /* --- (e) a full-target rectangle through a sub-viewport, cut by the scissor --- */
  begin_color(t, &targets[T_VIEWPORT].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
  {
    /* Pixel rectangle x 8, y 4, 16 x 8, in RI's form {x, y + h, w, -h}. */
    const struct RIViewport viewport = {8.0f, 12.0f, 16.0f, -8.0f, 0.0f, 1.0f, false};
    const struct RIRect scissor = {12, 0, 20, 10};
    ri_cmd_set_viewport(cmd, device, &viewport);
    ri_cmd_set_scissor(cmd, device, &scissor);
    ri_program_bind_pipeline(&rectProgram, device, cmd, 1, "raster.rect", &rectDesc);
    draw_rect(t, &rectProgram, 0.0f, 0.0f, 1.0f, 1.0f, 1, 1, 1, 1, 0.0f);
  }
  end_color_and_read(t, &targets[T_VIEWPORT], NULL);

  /* --- (f) line list --- */
  begin_color(t, &targets[T_LINES].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
  {
    struct RIGraphicsPipelineDesc desc = color_pipeline(RI_TOPOLOGY_LINE_LIST);
    vertex_layout(&desc);
    ri_program_bind_pipeline(&vertexProgram, device, cmd, 2, "raster.lines", &desc);
    ri_cmd_draw(cmd, device, 4, 1, V_LINES, 0);
  }
  end_color_and_read(t, &targets[T_LINES], NULL);

  /* --- (g) orientation and winding. Left 16x16: cull back faces, front = clockwise:
   * the triangle shows. Right 16x16: cull front faces: nothing. --- */
  struct RIGraphicsPipelineDesc triDesc = color_pipeline(RI_TOPOLOGY_TRIANGLE_LIST);
  vertex_layout(&triDesc);
  triDesc.raster.frontFace = RI_FRONT_FACE_CLOCKWISE;
  begin_color(t, &targets[T_YFLIP].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
  for (int half = 0; half < 2; half++) {
    const struct RIViewport viewport = {half * 16.0f, 16.0f, 16.0f, -16.0f, 0.0f, 1.0f, false};
    ri_cmd_set_viewport(cmd, device, &viewport);
    triDesc.raster.cullMode = half == 0 ? RI_CULL_MODE_BACK : RI_CULL_MODE_FRONT;
    ri_program_bind_pipeline(&vertexProgram, device, cmd, 3 + half, "raster.triangle", &triDesc);
    ri_cmd_draw(cmd, device, 3, 1, V_TRIANGLE, 0);
  }
  end_color_and_read(t, &targets[T_YFLIP], NULL);

  /* The same triangle through a POSITIVE-height viewport: the form RI tells callers
   * not to use, recorded here to pin down what each backend does with it. */
  begin_color(t, &targets[T_YPOSITIVE].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
  {
    const struct RIViewport viewport = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f, false};
    ri_cmd_set_viewport(cmd, device, &viewport);
    triDesc.raster.cullMode = RI_CULL_MODE_NONE;
    ri_program_bind_pipeline(&vertexProgram, device, cmd, 5, "raster.triangle", &triDesc);
    ri_cmd_draw(cmd, device, 3, 1, V_TRIANGLE, 0);
  }
  end_color_and_read(t, &targets[T_YPOSITIVE], NULL);

  /* Fragment position: (0.5, 0.5) at the top-left pixel on every backend. */
  begin_color(t, &targets[T_FRAGCOORD].view, W, H, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 0, 1);
  ri_program_bind_pipeline(&fragCoordProgram, device, cmd, 1, "raster.fragcoord", &rectDesc);
  draw_rect(t, &fragCoordProgram, 0.0f, 0.0f, 1.0f, 1.0f, 0, 0, 0, 0, 0.0f);
  end_color_and_read(t, &targets[T_FRAGCOORD], NULL);

  ri_cmd_end(cmd, device);
  CHECK(rt_submit_and_wait(t), "submit");

  /* ================= verify ================= */
  for (int i = 0; i < T_COUNT; i++)
    ri_buffer_invalidate_mapped_range(&targets[i].readback, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&loadReadbackA, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&depthOut, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&depthCopy, device, 0, 0);

  /* (a) */
  for (uint32_t y = 0; y < H; y++) {
    for (uint32_t x = 0; x < W; x++) {
      const bool red = x < 16;
      const bool green = x >= 8 && x < 24 && y >= 4 && y < 12;
      const int r = red ? (green ? 128 : 255) : 0;
      const int g = green ? 128 : 0;
      expect_px("(a) instanced + blend", targets[T_INSTANCED].pixels, x, y, r, g, 0, 255);
    }
  }
  /* (b) */
  {
    static const int blue[4] = {0, 0, 255, 255};
    expect_rect("(b) indexed", targets[T_INDEXED].pixels, 8, 0, 24, 8, blue, kBlack);
  }
  /* (c) */
  {
    const float *viaCompute = (const float *)depthOut.mappedAddress;
    const float *viaCopy = (const float *)depthCopy.mappedAddress;
    for (uint32_t y = 0; y < DEPTH_DIM; y++) {
      for (uint32_t x = 0; x < DEPTH_DIM; x++) {
        const uint32_t i = y * DEPTH_DIM + x;
        const bool inner = x >= 4 && x < 12 && y >= 4 && y < 12;
        const bool corner = x < 8 && y < 8;
        const float expected = inner ? 0.5f : (corner ? 0.75f : 1.0f);
        EXPECT(fabsf(viaCompute[i] - 0.25f) < 1e-5f, "(c) layer 0 (%u,%u) = %f, expected the 0.25 clear",
               x, y, viaCompute[i]);
        EXPECT(fabsf(viaCompute[depthTexels + i] - expected) < 1e-5f,
               "(c) layer 1 via compute (%u,%u) = %f, expected %f", x, y, viaCompute[depthTexels + i],
               expected);
        EXPECT(fabsf(viaCopy[i] - expected) < 1e-5f, "(c) layer 1 via copy (%u,%u) = %f, expected %f",
               x, y, viaCopy[i], expected);
      }
    }
  }
  /* (d) */
  {
    static const int red[4] = {255, 0, 0, 255}, cleared[4] = {51, 102, 153, 255},
                     yellow[4] = {255, 255, 0, 255};
    expect_rect("(d) LOAD keeps the cleared pixels", (const uint8_t *)loadReadbackA.mappedAddress, 0, 0,
                8, H, red, cleared);
    expect_rect("(d) CLEAR replaces everything", targets[T_LOAD].pixels, 0, 0, 0, 0, yellow, yellow);
  }
  /* (e) viewport x [8,24) y [4,12) intersected with scissor x [12,32) y [0,10). */
  {
    static const int white[4] = {255, 255, 255, 255};
    expect_rect("(e) viewport + scissor", targets[T_VIEWPORT].pixels, 12, 4, 24, 10, white, kBlack);
  }
  /* (f) Interior pixels of each line are lit, their neighbours are not. The end
   * pixels are left out: the diamond-exit rule decides them. */
  {
    const uint8_t *p = targets[T_LINES].pixels;
    for (uint32_t x = 3; x <= 13; x++) {
      expect_px("(f) horizontal line", p, x, 5, 255, 255, 0, 255);
      expect_px("(f) above the line", p, x, 4, 0, 0, 0, 255);
      expect_px("(f) below the line", p, x, 6, 0, 0, 0, 255);
    }
    expect_px("(f) before the line", p, 1, 5, 0, 0, 0, 255);
    expect_px("(f) after the line", p, 16, 5, 0, 0, 0, 255);
    for (uint32_t y = 3; y <= 11; y++) {
      expect_px("(f) vertical line", p, 20, y, 0, 255, 255, 255);
      expect_px("(f) left of the line", p, 19, y, 0, 0, 0, 255);
      expect_px("(f) right of the line", p, 21, y, 0, 0, 0, 255);
    }
    expect_px("(f) above the vertical line", p, 20, 1, 0, 0, 0, 255);
    expect_px("(f) below the vertical line", p, 20, 14, 0, 0, 0, 255);
  }
  /* (g) Clip-space (-1,+1) is the top-left pixel: the triangle TL, TR, BL covers
   * every pixel with x + y < 15 of the left square (those on the diagonal are
   * left unchecked), and it is front-facing as CLOCKWISE. */
  {
    const uint8_t *p = targets[T_YFLIP].pixels;
    for (uint32_t y = 0; y < 16; y++) {
      for (uint32_t x = 0; x < 16; x++) {
        if (x + y == 15)
          continue;
        const int v = x + y < 15 ? 255 : 0;
        expect_px("(g) negative-height viewport, cull back", p, x, y, v, v, v, 255);
        expect_px("(g) negative-height viewport, cull front", p, 16 + x, y, 0, 0, 0, 255);
      }
    }
    /* Positive height: Vulkan puts clip y = +1 at the BOTTOM, so the triangle fills
     * the lower-left; Metal has no such mode and renders it as before, upper-left. */
    p = targets[T_YPOSITIVE].pixels;
    const int topRight = t->metal ? 255 : 0, bottomRight = t->metal ? 0 : 255;
    expect_px("(g) positive height, top-left", p, 1, 1, 255, 255, 255, 255);
    expect_px("(g) positive height, bottom-left", p, 1, H - 2, 255, 255, 255, 255);
    expect_px("(g) positive height, top-right", p, W - 6, 1, topRight, topRight, topRight, 255);
    expect_px("(g) positive height, bottom-right", p, W - 6, H - 2, bottomRight, bottomRight,
              bottomRight, 255);
    if (t->metal)
      EXPECT(g_warnings >= 1, "(g) Metal did not warn about the positive-height viewport");
    /* Fragment position. */
    p = targets[T_FRAGCOORD].pixels;
    for (uint32_t y = 0; y < H; y++)
      for (uint32_t x = 0; x < W; x++)
        expect_px("(g) fragment position", p, x, y, (int)((x + 0.5f) / W * 255.0f + 0.5f),
                  (int)((y + 0.5f) / H * 255.0f + 0.5f), 0, 255);
  }

  /* (h) */
  const int swapchainResult = test_swapchain(t, &rectProgram);

  /* --- teardown --- */
  ri_program_dispose(&instancedProgram, device);
  ri_program_dispose(&vertexProgram, device);
  ri_program_dispose(&rectProgram, device);
  ri_program_dispose(&fragCoordProgram, device);
  ri_program_dispose(&depthProgram, device);
  ri_program_dispose(&readDepthProgram, device);
  for (int i = 0; i < T_COUNT; i++)
    target_dispose(t, &targets[i]);
  ri_buffer_dispose(&loadReadbackA, device);
  ri_buffer_dispose(&instances, device);
  ri_buffer_dispose(&vertices, device);
  ri_buffer_dispose(&indices, device);
  ri_buffer_dispose(&depthOut, device);
  ri_buffer_dispose(&depthCopy, device);
  ri_texture_view_dispose(&depthSampled, device);
  ri_texture_view_dispose(&depthLayer[0], device);
  ri_texture_view_dispose(&depthLayer[1], device);
  ri_texture_dispose(&depth, device);
  rt_shutdown(t);

  CHECK(g_failures == 0, "%d check(s) failed", g_failures);
  CHECK(g_errors == 0, "%d RI error / validation message(s) were logged", g_errors);
  printf("ri_raster_test: ok (%s; swapchain: %s)\n", t->metal ? "metal" : "vulkan",
         swapchainResult == 0 ? "rendered and read back" : "not available, skipped");
  return 0;
}

/* (h) A swapchain needs a window surface. On macOS a CAMetalLayer that is attached
 * to no window still vends drawables, which is enough to create a swapchain, render into
 * the acquired image and read it back. Returns 0 when the image was rendered and
 * checked, 1 when no swapchain could be made here. */
static int test_swapchain(struct RITest *t, struct RIProgram *rectProgram) {
#if (DEVICE_IMPL_MTL)
  struct RIDevice *device = &t->device;
  struct RICmd *cmd = &t->cmd;
  enum { SW = 64, SH = 32 };
  struct ca_metal_layer layer = ca_metal_layer_new();
  if (ca_metal_layer_is_nil(layer))
    return 1;
  struct cg_size size = {SW, SH};
  ca_metal_layer_set_drawable_size(layer, size);
  /* A layer that is in no window has empty bounds: give it some. */
  {
    struct { double x, y, w, h; } bounds = {0.0, 0.0, SW, SH};
    typedef void (*SetBoundsFn)(void *, SEL, __typeof__(bounds));
    ((SetBoundsFn)objc_msgSend)(layer.obj, sel_registerName("setBounds:"), bounds);
    ((void (*)(void *, SEL, double))objc_msgSend)(layer.obj, sel_registerName("setContentsScale:"), 1.0);
  }

  struct RISwapchainDesc desc;
  memset(&desc, 0, sizeof(desc));
  desc.format = RI_SWAPCHAIN_BT709_G22_8BIT;
  desc.requestImageCount = 2;
  desc.queue = t->queue;
  desc.width = SW;
  desc.height = SH;
  desc.vsync = false;
  desc.sourceType = RI_SWAPCHAIN_SOURCE_WINDOW;
  desc.source.window.type = RI_WINDOW_METAL;
  desc.source.window.metal.caMetalLayer = layer.obj;
  struct RISwapchain swapchain = ri_swapchain_create(device, &desc);
  if (!ri_swapchain_is_valid(&swapchain)) {
    fprintf(stderr, "ri_raster_test: no swapchain on a headless CAMetalLayer\n");
    ri_swapchain_dispose(&swapchain, device);
    ca_metal_layer_release(layer);
    return 1;
  }
  EXPECT(swapchain.width == SW && swapchain.height == SH, "(h) swapchain is %ux%u, expected %ux%u",
         swapchain.width, swapchain.height, SW, SH);
  uint32_t index = 0;
  const enum RISwapchainStatus_e acquired = RISwapchainAcquireNextTexture(device, &swapchain, &index);
  if (acquired != RI_SWAPCHAIN_STATUS_OK && acquired != RI_SWAPCHAIN_STATUS_SUBOPTIMAL) {
    fprintf(stderr, "ri_raster_test: swapchain acquire returned %d\n", (int)acquired);
    ri_swapchain_dispose(&swapchain, device);
    return 1;
  }
  const struct RIFormatProps *props = GetRIFormatProps(swapchain.format);
  struct RIBuffer readback = rt_readback(t, SW * SH * 4);

  ri_cmd_begin(cmd, device);
  rt_barrier(t, &swapchain.textures[index], RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_RENDER_TARGET);
  begin_color(t, &swapchain.views[index], SW, SH, RI_ATTACHMENT_LOAD_OP_CLEAR, 0, 0, 1, 1);
  struct RIGraphicsPipelineDesc pipeline = color_pipeline(RI_TOPOLOGY_TRIANGLE_STRIP);
  pipeline.renderTarget.colorFormats[0] = (enum RI_Format_e)swapchain.format;
  ri_program_bind_pipeline(rectProgram, device, cmd, 77, "raster.swapchain", &pipeline);
  /* Red over the left half of the top half. */
  draw_rect(t, rectProgram, 0.0f, 0.0f, 0.5f, 0.5f, 1, 0, 0, 1, 0.0f);
  ri_cmd_end_rendering(cmd, device);
  rt_barrier(t, &swapchain.textures[index], RI_RESOURCE_STATE_RENDER_TARGET, RI_RESOURCE_STATE_COPY_SRC);
  rt_copy_to_buffer(t, &swapchain.textures[index], 0, 0, SW, SH, &readback, 0);
  rt_barrier(t, &swapchain.textures[index], RI_RESOURCE_STATE_COPY_SRC, RI_RESOURCE_STATE_PRESENT);
  ri_cmd_end(cmd, device);
  struct RISwapchainSubmitSync sync;
  ri_swapchain_submit_sync(&swapchain, &sync);
  struct RICmd *cmds[1] = {cmd};
  struct RISubmitDesc submit;
  memset(&submit, 0, sizeof(submit));
  submit.cmds = cmds;
  submit.cmdCount = 1;
  submit.waits = &sync.wait;
  submit.waitCount = sync.count;
  submit.signals = &sync.signal;
  submit.signalCount = sync.count;
  EXPECT(ri_queue_submit(t->queue, device, &submit) == RI_SUCCESS, "(h) submit");
  const enum RISwapchainStatus_e presented = RISwapchainPresent(device, &swapchain);
  EXPECT(presented == RI_SWAPCHAIN_STATUS_OK || presented == RI_SWAPCHAIN_STATUS_SUBOPTIMAL,
         "(h) present returned %d", (int)presented);
  ri_queue_wait_idle(t->queue, device);

  ri_buffer_invalidate_mapped_range(&readback, device, 0, 0);
  const uint8_t *pixels = (const uint8_t *)readback.mappedAddress;
  const int redChannel = props->isBgr ? 2 : 0, blueChannel = props->isBgr ? 0 : 2;
  for (uint32_t y = 0; y < SH; y++) {
    for (uint32_t x = 0; x < SW; x++) {
      const uint8_t *p = &pixels[(y * SW + x) * 4];
      const bool red = x < SW / 2 && y < SH / 2;
      EXPECT(p[redChannel] == (red ? 255 : 0) && p[1] == 0 && p[blueChannel] == (red ? 0 : 255) &&
                 p[3] == 255,
             "(h) swapchain pixel (%u,%u) = %u,%u,%u,%u (format %s)", x, y, p[0], p[1], p[2], p[3],
             props->name);
    }
  }
  ri_buffer_dispose(&readback, device);
  ri_swapchain_dispose(&swapchain, device);
  ca_metal_layer_release(layer);
  return 0;
#else
  (void)t;
  (void)rectProgram;
  return 1;
#endif
}
