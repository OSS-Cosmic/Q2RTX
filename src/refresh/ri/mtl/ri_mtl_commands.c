// Metal backend: command recording (render passes, draws, dispatches, copies,
// queries). RIRenderer.cpp forwards each RICmd method here.
#include "ri_mtl.h"

#if DEVICE_IMPL_MTL

#include "ri_mtl_internal.h"
#include "ri_buffer.h"
#include "ri_command.h"
#include "ri_format.h"
#include "ri_query.h"
#include "ri_texture.h"
#include "ri_texture_view.h"
#include "ri_platform.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static enum mtlc_load_action ri_mtl_load(uint8_t op) {
  switch (op) {
  case RI_ATTACHMENT_LOAD_OP_LOAD: return MTLC_LOAD_ACTION_LOAD;
  case RI_ATTACHMENT_LOAD_OP_CLEAR: return MTLC_LOAD_ACTION_CLEAR;
  default: return MTLC_LOAD_ACTION_DONT_CARE;
  }
}

static enum mtlc_store_action ri_mtl_store(uint8_t op) {
  return op == RI_ATTACHMENT_STORE_OP_STORE ? MTLC_STORE_ACTION_STORE
                                            : MTLC_STORE_ACTION_DONT_CARE;
}

// =============================================================================
// Rendering scope
// =============================================================================

void RIMTL_BeginRecording(struct RIDevice *device, struct RICmd *cmd,
                          const struct RIBeginRenderingDesc *desc) {
  (void)device;
  RI_Assert(mtlc_render_command_encoder_is_nil(cmd->mtl.render), "nested beginRendering");
  RIMTL_CloseTransientEncoder(cmd);
  void *arp = RI_MTL_POOL_PUSH();
  struct RIMTLCmdState *s = &cmd->mtl;

  struct mtlc_render_pass_descriptor rp = mtlc_render_pass_descriptor_new();
  struct mtlc_render_pass_color_attachment_descriptor_array colors =
      mtlc_render_pass_descriptor_color_attachments(rp);
  uint32_t width = 0, height = 0, layers = 1, samples = 1;

  s->colorCount = 0;
  memset(s->colorFormats, 0, sizeof(s->colorFormats));
  const uint32_t colorCount = ri_mtl_min_u32(desc->colorCount, RI_MTL_MAX_COLOR_ATTACHMENTS);
  for (uint32_t i = 0; i < colorCount; ++i) {
    const struct RIRenderingAttachment *a = &desc->colors[i];
    struct mtlc_texture tex = a->view.mtl.texture;
    if (mtlc_texture_is_nil(tex))
      continue;
    struct mtlc_render_pass_color_attachment_descriptor ca =
        mtlc_render_pass_color_attachment_descriptor_array_object(colors, i);
    mtlc_render_pass_color_attachment_descriptor_set_texture(ca, tex);
    if (mtlc_texture_texture_type(tex) == MTLC_TEXTURE_TYPE_3D)
      mtlc_render_pass_color_attachment_descriptor_set_depth_plane(ca, a->view.mtl.baseLayer);
    mtlc_render_pass_color_attachment_descriptor_set_load_action(ca, ri_mtl_load(a->loadOp));
    mtlc_render_pass_color_attachment_descriptor_set_store_action(ca, ri_mtl_store(a->storeOp));
    struct mtlc_clear_color cc = {a->clearValue.color[0], a->clearValue.color[1],
                                  a->clearValue.color[2], a->clearValue.color[3]};
    mtlc_render_pass_color_attachment_descriptor_set_clear_color(ca, cc);
    s->colorFormats[i] = (uint32_t)mtlc_texture_pixel_format(tex);
    s->colorCount = (uint8_t)(i + 1);
    width = (uint32_t)mtlc_texture_width(tex);
    height = (uint32_t)mtlc_texture_height(tex);
    samples = (uint32_t)mtlc_texture_sample_count(tex);
    layers = ri_mtl_max_u32(layers, a->view.mtl.layerNum);
  }

  s->depthFormat = 0;
  s->stencilFormat = 0;
  if (desc->depthStencil && !mtlc_texture_is_nil(desc->depthStencil->view.mtl.texture)) {
    const struct RIRenderingAttachment *a = desc->depthStencil;
    struct mtlc_texture tex = a->view.mtl.texture;
    const enum mtlc_pixel_format fmt = mtlc_texture_pixel_format(tex);
    if (RIMTL_FormatHasDepth(fmt)) {
      struct mtlc_render_pass_depth_attachment_descriptor da =
          mtlc_render_pass_descriptor_depth_attachment(rp);
      mtlc_render_pass_depth_attachment_descriptor_set_texture(da, tex);
      mtlc_render_pass_depth_attachment_descriptor_set_load_action(da, ri_mtl_load(a->loadOp));
      mtlc_render_pass_depth_attachment_descriptor_set_store_action(da, ri_mtl_store(a->storeOp));
      mtlc_render_pass_depth_attachment_descriptor_set_clear_depth(da, a->clearValue.depth);
      s->depthFormat = (uint32_t)fmt;
    }
    if (RIMTL_FormatHasStencil(fmt)) {
      // Metal requires the stencil plane to be attached whenever the pipeline
      // names a stencil format, so a combined target always attaches it; a
      // pass that did not declare stencil preserves its contents.
      struct mtlc_render_pass_stencil_attachment_descriptor sa =
          mtlc_render_pass_descriptor_stencil_attachment(rp);
      mtlc_render_pass_stencil_attachment_descriptor_set_texture(sa, tex);
      mtlc_render_pass_stencil_attachment_descriptor_set_load_action(
          sa, a->hasStencil ? ri_mtl_load(a->stencilLoadOp) : MTLC_LOAD_ACTION_LOAD);
      mtlc_render_pass_stencil_attachment_descriptor_set_store_action(
          sa, a->hasStencil ? ri_mtl_store(a->stencilStoreOp) : MTLC_STORE_ACTION_STORE);
      mtlc_render_pass_stencil_attachment_descriptor_set_clear_stencil(sa, a->clearValue.stencil);
      s->stencilFormat = (uint32_t)fmt;
    }
    width = (uint32_t)mtlc_texture_width(tex);
    height = (uint32_t)mtlc_texture_height(tex);
    samples = (uint32_t)mtlc_texture_sample_count(tex);
    layers = ri_mtl_max_u32(layers, a->view.mtl.layerNum);
  }

  if (width == 0 || height == 0) {
    width = desc->renderArea.width;
    height = desc->renderArea.height;
  }
  mtlc_render_pass_descriptor_set_render_target_width(rp, width);
  mtlc_render_pass_descriptor_set_render_target_height(rp, height);
  if (layers > 1)
    mtlc_render_pass_descriptor_set_render_target_array_length(rp, layers);
  if (s->colorCount == 0 && s->depthFormat == 0 && s->stencilFormat == 0)
    mtlc_render_pass_descriptor_set_default_raster_sample_count(rp, 1);
  if (!mtlc_buffer_is_nil(s->visibilityBuffer))
    mtlc_render_pass_descriptor_set_visibility_result_buffer(rp, s->visibilityBuffer);

  mtlc_uinteger tsStart, tsEnd;
  if (RIMTL_NextTimestampPair(cmd, &tsStart, &tsEnd))
    mtlc_render_pass_descriptor_set_timestamp_samples(rp, s->tsBuffer, tsStart, tsEnd);
  s->render = mtlc_command_buffer_render_command_encoder(s->cmdBuffer, rp);
  mtlc_render_command_encoder_retain(s->render);
  if (s->encoderLabel)
    mtlc_render_command_encoder_set_label(s->render, ri_mtl_str(s->encoderLabel));
  ++s->encoderEpoch;
  s->renderWidth = width;
  s->renderHeight = height;
  s->sampleCount = (uint8_t)samples;
  // A new encoder starts with nothing bound.
  for (uint32_t i = 0; i < RI_MTL_MAX_VERTEX_BUFFERS; ++i)
    if (!mtlc_buffer_is_nil(s->vertexBuffers[i]))
      s->vertexDirtyMask |= 1u << i;
  RIMTL_InvalidateBindings(cmd);

  // RI's renderArea limits rendering like a scissor on the other backends'
  // dynamic-rendering paths only by convention; seed the scissor with it so a
  // pass that never calls setScissor still stays inside the area.
  if (desc->renderArea.width && desc->renderArea.height) {
    struct mtlc_scissor_rect rect = {
        (mtlc_uinteger)(desc->renderArea.x > 0 ? desc->renderArea.x : 0),
        (mtlc_uinteger)(desc->renderArea.y > 0 ? desc->renderArea.y : 0),
        desc->renderArea.width, desc->renderArea.height};
    if (rect.x + rect.width <= width && rect.y + rect.height <= height)
      mtlc_render_command_encoder_set_scissor_rect(s->render, rect);
  }
  RI_MTL_POOL_POP(arp);
}

void RIMTL_EndRecording(struct RIDevice *device, struct RICmd *cmd) {
  (void)device;
  if (mtlc_render_command_encoder_is_nil(cmd->mtl.render))
    return;
  mtlc_render_command_encoder_end_encoding(cmd->mtl.render);
  mtlc_render_command_encoder_release(cmd->mtl.render);
  cmd->mtl.render = mtlc_render_command_encoder_from_id(NULL);
  cmd->mtl.renderWidth = cmd->mtl.renderHeight = 0;
}

void RIMTL_SetViewport(struct RICmd *cmd, const struct RIViewport *viewport) {
  if (mtlc_render_command_encoder_is_nil(cmd->mtl.render))
    return;
  if (viewport->originBottomLeft || !isfinite(viewport->width) ||
      !isfinite(viewport->height) || viewport->width <= 0.0f || viewport->height == 0.0f)
    return;
  // Metal, like D3D12, takes a positive extent with a top-left origin and always
  // maps NDC y = +1 to the top; RI's Vulkan-style negative height asks for
  // exactly that, with y naming the lower endpoint. A positive height is
  // Vulkan's y-down NDC, which Metal cannot express without the shader's help:
  // the image comes out flipped relative to Vulkan (see RIViewport).
  if (viewport->height > 0.0f) {
    static bool warned;
    if (!warned) {
      warned = true;
      RI_Warning("Graphics", false,
                 "RI MTL: viewport with a positive height renders vertically flipped relative "
                 "to Vulkan; use {x, y + h, w, -h} (see RIViewport in ri_command.h)");
    }
  }
  const float topLeftY = viewport->height < 0.0f ? viewport->y + viewport->height : viewport->y;
  struct mtlc_viewport vp = {viewport->x, topLeftY, viewport->width, fabsf(viewport->height),
                             viewport->depthMin, viewport->depthMax};
  mtlc_render_command_encoder_set_viewport(cmd->mtl.render, vp);
}

void RIMTL_SetScissor(struct RICmd *cmd, const struct RIRect *scissor) {
  if (mtlc_render_command_encoder_is_nil(cmd->mtl.render) || !scissor->width || !scissor->height)
    return;
  // Metal rejects a scissor that leaves the render target; clamp it.
  const int64_t w = cmd->mtl.renderWidth, h = cmd->mtl.renderHeight;
  int64_t x0 = scissor->x < 0 ? 0 : scissor->x;
  int64_t y0 = scissor->y < 0 ? 0 : scissor->y;
  int64_t x1 = (int64_t)scissor->x + scissor->width;
  int64_t y1 = (int64_t)scissor->y + scissor->height;
  if (w && x1 > w) x1 = w;
  if (h && y1 > h) y1 = h;
  if (x1 <= x0 || y1 <= y0) {
    // Fully clipped: Metal has no zero-area scissor, so use a 1x1 corner and
    // rely on the caller expecting no visible output.
    x0 = y0 = 0;
    x1 = y1 = 1;
  }
  struct mtlc_scissor_rect rect = {(mtlc_uinteger)x0, (mtlc_uinteger)y0,
                                   (mtlc_uinteger)(x1 - x0), (mtlc_uinteger)(y1 - y0)};
  mtlc_render_command_encoder_set_scissor_rect(cmd->mtl.render, rect);
}

// =============================================================================
// Vertex / index input
// =============================================================================

void RIMTL_BindVertexBuffers(struct RICmd *cmd, uint32_t firstBinding, uint32_t count,
                             struct RIBuffer *const *buffers, const uint64_t *offsets) {
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t slot = firstBinding + i;
    if (slot >= RI_MTL_MAX_VERTEX_BUFFERS) {
      RI_Assert(false, "vertex binding beyond Metal slot budget");
      break;
    }
    cmd->mtl.vertexBuffers[slot] =
        buffers && buffers[i] ? buffers[i]->mtl.buffer : mtlc_buffer_from_id(NULL);
    cmd->mtl.vertexOffsets[slot] = offsets ? offsets[i] : 0;
    cmd->mtl.vertexDirtyMask |= 1u << slot;
  }
}

void RIMTL_BindIndexBuffer(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset,
                           enum RIIndexType_e indexType) {
  cmd->mtl.indexBuffer = buffer ? buffer->mtl.buffer : mtlc_buffer_from_id(NULL);
  cmd->mtl.indexOffset = offset;
  cmd->mtl.indexType = (uint8_t)ri_mtl_RIIndexTypeToMTL(indexType);
}

static bool ri_mtl_prepare_draw(struct RICmd *cmd) {
  struct RIMTLCmdState *s = &cmd->mtl;
  if (mtlc_render_command_encoder_is_nil(s->render)) {
    RI_Assert(false, "draw outside a rendering scope");
    return false;
  }
  for (uint32_t mask = s->vertexDirtyMask; mask; mask &= mask - 1) {
    const uint32_t i = (uint32_t)__builtin_ctz(mask);
    if (!mtlc_buffer_is_nil(s->vertexBuffers[i]))
      mtlc_render_command_encoder_set_vertex_buffer(s->render, s->vertexBuffers[i],
                                                    s->vertexOffsets[i],
                                                    RI_MTL_VERTEX_BUFFER_BASE + i);
  }
  s->vertexDirtyMask = 0;
  RIMTL_FlushRenderBindings(cmd);
  return true;
}

static uint32_t ri_mtl_index_size(const struct RIMTLCmdState *s) {
  return s->indexType == MTLC_INDEX_TYPE_UINT16 ? 2u : 4u;
}

void RIMTL_Draw(struct RICmd *cmd, uint32_t vertexCount, uint32_t instanceCount,
                uint32_t firstVertex, uint32_t firstInstance) {
  if (!vertexCount || !instanceCount || !ri_mtl_prepare_draw(cmd))
    return;
  mtlc_render_command_encoder_draw_primitives(
      cmd->mtl.render, (enum mtlc_primitive_type)cmd->mtl.primitiveType, firstVertex, vertexCount,
      instanceCount, firstInstance);
}

void RIMTL_DrawIndexed(struct RICmd *cmd, uint32_t indexCount, uint32_t instanceCount,
                       uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
  if (!indexCount || !instanceCount || mtlc_buffer_is_nil(cmd->mtl.indexBuffer) ||
      !ri_mtl_prepare_draw(cmd))
    return;
  const struct RIMTLCmdState *s = &cmd->mtl;
  mtlc_render_command_encoder_draw_indexed_primitives(
      s->render, (enum mtlc_primitive_type)s->primitiveType, indexCount,
      (enum mtlc_index_type)s->indexType, s->indexBuffer,
      s->indexOffset + (uint64_t)firstIndex * ri_mtl_index_size(s), instanceCount, vertexOffset,
      firstInstance);
}

// The Vulkan indirect argument structs RI writes are layout-identical to
// MTLDraw(Indexed)PrimitivesIndirectArguments and
// MTLDispatchThreadgroupsIndirectArguments.
void RIMTL_DrawIndirect(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset,
                        uint32_t drawCount, uint32_t stride) {
  if (!buffer || !drawCount || !ri_mtl_prepare_draw(cmd))
    return;
  if (!stride)
    stride = 16;
  for (uint32_t i = 0; i < drawCount; ++i)
    mtlc_render_command_encoder_draw_primitives_indirect(
        cmd->mtl.render, (enum mtlc_primitive_type)cmd->mtl.primitiveType, buffer->mtl.buffer,
        offset + (uint64_t)i * stride);
}

void RIMTL_DrawIndexedIndirect(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset,
                               uint32_t drawCount, uint32_t stride) {
  if (!buffer || !drawCount || mtlc_buffer_is_nil(cmd->mtl.indexBuffer) ||
      !ri_mtl_prepare_draw(cmd))
    return;
  if (!stride)
    stride = 20;
  const struct RIMTLCmdState *s = &cmd->mtl;
  for (uint32_t i = 0; i < drawCount; ++i)
    mtlc_render_command_encoder_draw_indexed_primitives_indirect(
        s->render, (enum mtlc_primitive_type)s->primitiveType, (enum mtlc_index_type)s->indexType,
        s->indexBuffer, s->indexOffset, buffer->mtl.buffer, offset + (uint64_t)i * stride);
}

// =============================================================================
// Compute
// =============================================================================

static struct mtlc_size ri_mtl_threads(const struct RICmd *cmd) {
  struct mtlc_size t = {ri_mtl_max_u32(cmd->mtl.threadsPerThreadgroup[0], 1),
                        ri_mtl_max_u32(cmd->mtl.threadsPerThreadgroup[1], 1),
                        ri_mtl_max_u32(cmd->mtl.threadsPerThreadgroup[2], 1)};
  return t;
}

void RIMTL_Dispatch(struct RICmd *cmd, uint32_t x, uint32_t y, uint32_t z) {
  if (!x || !y || !z)
    return;
  struct mtlc_compute_command_encoder enc = RIMTL_ComputeEncoder(cmd);
  RIMTL_FlushComputeBindings(cmd);
  struct mtlc_size groups = {x, y, z};
  mtlc_compute_command_encoder_dispatch_threadgroups(enc, groups, ri_mtl_threads(cmd));
}

void RIMTL_DispatchIndirect(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset) {
  if (!buffer)
    return;
  struct mtlc_compute_command_encoder enc = RIMTL_ComputeEncoder(cmd);
  RIMTL_FlushComputeBindings(cmd);
  mtlc_compute_command_encoder_dispatch_threadgroups_indirect(enc, buffer->mtl.buffer, offset,
                                                              ri_mtl_threads(cmd));
}

// Hazards on tracked resources are resolved by Metal between encoders and
// between dispatches of a serial compute encoder. What it cannot see are
// accesses through argument buffers and raw gpuAddress pointers, so an RI
// barrier inside an open compute encoder becomes a memory barrier.
void RIMTL_ResourceBarrier(struct RICmd *cmd, uint32_t memoryBarrierNum,
                           const struct RIMemoryBarrier *memoryBarriers,
                           uint32_t bufferBarrierNum, const struct RIBufferBarrier *bufferBarriers,
                           uint32_t textureBarrierNum,
                           const struct RITextureBarrier *textureBarriers) {
  (void)memoryBarriers;
  (void)bufferBarriers;
  (void)textureBarriers;
  if (memoryBarrierNum + bufferBarrierNum + textureBarrierNum == 0)
    return;
  if (!mtlc_compute_command_encoder_is_nil(cmd->mtl.compute))
    mtlc_compute_command_encoder_memory_barrier_with_scope(
        cmd->mtl.compute, MTLC_BARRIER_SCOPE_BUFFERS | MTLC_BARRIER_SCOPE_TEXTURES);
}

// =============================================================================
// Copies / clears / mips
// =============================================================================

void RIMTL_CopyBuffer(struct RICmd *cmd, struct RIBuffer *src, uint64_t srcOffset,
                      struct RIBuffer *dst, uint64_t dstOffset, uint64_t size) {
  if (!src || !dst || !size)
    return;
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  mtlc_blit_command_encoder_copy_buffer_to_buffer(blit, src->mtl.buffer, srcOffset,
                                                  dst->mtl.buffer, dstOffset, size);
  if (cmd->mtl.device && dst->mtl.resident)
    RIMTL_ResidencyWritten(cmd->mtl.device, dst->mtl.buffer.obj, false);
}

// Cube textures address faces as slices; cube arrays as cube*6+face, which
// is exactly RI's flat layer index.
void RIMTL_CopyBufferToTexture(struct RICmd *cmd, struct RIBuffer *src, struct RITexture *dst,
                               const struct RIBufferTextureCopyDesc *desc) {
  if (!src || !dst || mtlc_texture_is_nil(dst->mtl.texture))
    return;
  const struct RIFormatProps *props = GetRIFormatProps(dst->format);
  const uint32_t blockW = props->blockWidth ? props->blockWidth : 1;
  const uint32_t blockH = props->blockHeight ? props->blockHeight : 1;
  uint32_t bytesPerRow = desc->bytesPerRow;
  if (!bytesPerRow) {
    const uint32_t rowTexels = desc->bufferRowLength ? desc->bufferRowLength : desc->width;
    bytesPerRow = RIFormatBlockCount(rowTexels, blockW) * props->stride;
  }
  const bool is3D = dst->mtl.textureType == MTLC_TEXTURE_TYPE_3D;
  uint32_t bytesPerImage = 0;
  if (is3D) {
    bytesPerImage = desc->bytesPerImage;
    if (!bytesPerImage) {
      const uint32_t rows = desc->bufferImageHeight ? desc->bufferImageHeight : desc->height;
      bytesPerImage = RIFormatBlockCount(rows, blockH) * bytesPerRow;
    }
  }
  struct mtlc_size size = {desc->width, desc->height ? desc->height : 1u,
                           is3D ? (desc->depth ? desc->depth : 1u) : 1u};
  struct mtlc_origin origin = {(mtlc_uinteger)desc->x, (mtlc_uinteger)desc->y,
                               is3D ? (mtlc_uinteger)desc->z : 0u};
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  mtlc_blit_command_encoder_copy_buffer_to_texture(blit, src->mtl.buffer, desc->bufferOffset,
                                                   bytesPerRow, bytesPerImage, size,
                                                   dst->mtl.texture, is3D ? 0 : desc->arrayLayer,
                                                   desc->mipLevel, origin);
  if (cmd->mtl.device)
    RIMTL_ResidencyWritten(cmd->mtl.device, dst->mtl.texture.obj, false);
}

void RIMTL_CopyTextureToBuffer(struct RICmd *cmd, struct RITexture *src, struct RIBuffer *dst,
                               const struct RIBufferTextureCopyDesc *desc) {
  if (!src || !dst || mtlc_texture_is_nil(src->mtl.texture))
    return;
  const struct RIFormatProps *props = GetRIFormatProps(src->format);
  const uint32_t blockW = props->blockWidth ? props->blockWidth : 1;
  const uint32_t blockH = props->blockHeight ? props->blockHeight : 1;
  uint32_t bytesPerRow = desc->bytesPerRow;
  if (!bytesPerRow) {
    const uint32_t rowTexels = desc->bufferRowLength ? desc->bufferRowLength : desc->width;
    bytesPerRow = RIFormatBlockCount(rowTexels, blockW) * props->stride;
  }
  const bool is3D = src->mtl.textureType == MTLC_TEXTURE_TYPE_3D;
  uint32_t bytesPerImage = desc->bytesPerImage;
  if (!bytesPerImage) {
    const uint32_t rows = desc->bufferImageHeight ? desc->bufferImageHeight : desc->height;
    bytesPerImage = RIFormatBlockCount(rows, blockH) * bytesPerRow;
  }
  struct mtlc_size size = {desc->width, desc->height ? desc->height : 1u,
                           is3D ? (desc->depth ? desc->depth : 1u) : 1u};
  struct mtlc_origin origin = {(mtlc_uinteger)desc->x, (mtlc_uinteger)desc->y,
                               is3D ? (mtlc_uinteger)desc->z : 0u};
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  mtlc_blit_command_encoder_copy_texture_to_buffer(blit, src->mtl.texture,
                                                   is3D ? 0 : desc->arrayLayer, desc->mipLevel,
                                                   origin, size, dst->mtl.buffer,
                                                   desc->bufferOffset, bytesPerRow, bytesPerImage);
}

void RIMTL_CopyImage(struct RICmd *cmd, struct RITexture *src, struct RITexture *dst,
                     const struct RIImageCopyDesc *desc) {
  if (!src || !dst || mtlc_texture_is_nil(src->mtl.texture) || mtlc_texture_is_nil(dst->mtl.texture))
    return;
  const bool src3D = src->mtl.textureType == MTLC_TEXTURE_TYPE_3D;
  const bool dst3D = dst->mtl.textureType == MTLC_TEXTURE_TYPE_3D;
  struct mtlc_origin so = {(mtlc_uinteger)desc->srcX, (mtlc_uinteger)desc->srcY,
                           src3D ? (mtlc_uinteger)desc->srcZ : 0u};
  struct mtlc_origin dO = {(mtlc_uinteger)desc->dstX, (mtlc_uinteger)desc->dstY,
                           dst3D ? (mtlc_uinteger)desc->dstZ : 0u};
  struct mtlc_size size = {desc->width, desc->height ? desc->height : 1u,
                           (src3D && dst3D) ? (desc->depth ? desc->depth : 1u) : 1u};
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  mtlc_blit_command_encoder_copy_texture_to_texture(
      blit, src->mtl.texture, src3D ? 0 : desc->srcArrayLayer, desc->srcMipLevel, so, size,
      dst->mtl.texture, dst3D ? 0 : desc->dstArrayLayer, desc->dstMipLevel, dO);
  if (cmd->mtl.device)
    RIMTL_ResidencyWritten(cmd->mtl.device, dst->mtl.texture.obj, false);
}

// One load-action clear pass over a single mip / slice (or 3D depth plane).
static void ri_mtl_clear_pass(struct RICmd *cmd, struct mtlc_texture texture, uint32_t level,
                              uint32_t slice, uint32_t depthPlane, struct mtlc_clear_color cc) {
  struct mtlc_render_pass_descriptor rp = mtlc_render_pass_descriptor_new();
  struct mtlc_render_pass_color_attachment_descriptor ca =
      mtlc_render_pass_color_attachment_descriptor_array_object(
          mtlc_render_pass_descriptor_color_attachments(rp), 0);
  mtlc_render_pass_color_attachment_descriptor_set_texture(ca, texture);
  mtlc_render_pass_color_attachment_descriptor_set_level(ca, level);
  mtlc_render_pass_color_attachment_descriptor_set_slice(ca, slice);
  mtlc_render_pass_color_attachment_descriptor_set_depth_plane(ca, depthPlane);
  mtlc_render_pass_color_attachment_descriptor_set_load_action(ca, MTLC_LOAD_ACTION_CLEAR);
  mtlc_render_pass_color_attachment_descriptor_set_store_action(ca, MTLC_STORE_ACTION_STORE);
  mtlc_render_pass_color_attachment_descriptor_set_clear_color(ca, cc);
  mtlc_uinteger tsStart, tsEnd;
  if (RIMTL_NextTimestampPair(cmd, &tsStart, &tsEnd))
    mtlc_render_pass_descriptor_set_timestamp_samples(rp, cmd->mtl.tsBuffer, tsStart, tsEnd);
  struct mtlc_render_command_encoder enc =
      mtlc_command_buffer_render_command_encoder(cmd->mtl.cmdBuffer, rp);
  if (cmd->mtl.encoderLabel)
    mtlc_render_command_encoder_set_label(enc, ri_mtl_str(cmd->mtl.encoderLabel));
  mtlc_render_command_encoder_end_encoding(enc);
  ++cmd->mtl.encoderEpoch;
}

// Metal has no clear command: a render pass whose load action clears and that
// draws nothing stands in for vkCmdClearColorImage / a UAV clear. Storage
// textures carry RenderTarget usage for this (see RIMTL_CreateTexture).
void RIMTL_ClearTexture(struct RIDevice *device, struct RICmd *cmd, struct RITexture *texture,
                        const struct RIClearTextureDesc *desc) {
  (void)device;
  if (!texture || mtlc_texture_is_nil(texture->mtl.texture))
    return;
  RI_Assert(mtlc_render_command_encoder_is_nil(cmd->mtl.render), "texture clear inside a rendering scope");
  if (!mtlc_render_command_encoder_is_nil(cmd->mtl.render))
    return;
  if (!texture->mtl.borrowed &&
      !(texture->mtl.usage & (RI_USAGE_COLOR_ATTACHMENT | RI_USAGE_SHADER_RESOURCE_STORAGE))) {
    RI_Error("Graphics", false,
             "RI MTL: clearing a texture needs RI_USAGE_COLOR_ATTACHMENT or "
             "RI_USAGE_SHADER_RESOURCE_STORAGE (usage 0x%x)",
             texture->mtl.usage);
    return;
  }
  const bool is3D = texture->mtl.textureType == MTLC_TEXTURE_TYPE_3D;
  if (desc->mipLevel >= texture->mtl.mipNum || (!is3D && desc->arrayLayer >= texture->mtl.layerNum)) {
    RI_Error("Graphics", false, "RI MTL: clear of mip %u layer %u is outside the texture (%u mips, %u layers)",
             desc->mipLevel, desc->arrayLayer, texture->mtl.mipNum, texture->mtl.layerNum);
    return;
  }
  const struct RIFormatProps *props = GetRIFormatProps(texture->format);
  struct mtlc_clear_color cc;
  if (props->isInteger && props->isSigned)
    cc = (struct mtlc_clear_color){desc->color.i[0], desc->color.i[1], desc->color.i[2], desc->color.i[3]};
  else if (props->isInteger)
    cc = (struct mtlc_clear_color){desc->color.u[0], desc->color.u[1], desc->color.u[2], desc->color.u[3]};
  else
    cc = (struct mtlc_clear_color){desc->color.f[0], desc->color.f[1], desc->color.f[2], desc->color.f[3]};
  RIMTL_CloseTransientEncoder(cmd);
  void *arp = RI_MTL_POOL_PUSH();
  if (is3D) {
    const uint32_t planes = ri_mtl_max_u32(1u, (uint32_t)texture->mtl.depth >> desc->mipLevel);
    for (uint32_t z = 0; z < planes; ++z)
      ri_mtl_clear_pass(cmd, texture->mtl.texture, desc->mipLevel, 0, z, cc);
  } else {
    ri_mtl_clear_pass(cmd, texture->mtl.texture, desc->mipLevel, desc->arrayLayer, 0, cc);
  }
  if (cmd->mtl.device)
    RIMTL_ResidencyWritten(cmd->mtl.device, texture->mtl.texture.obj, false);
  RI_MTL_POOL_POP(arp);
}

void RIMTL_ClearStorageImage(struct RIDevice *device, struct RICmd *cmd, struct RITexture *image,
                             const float color[4]) {
  struct RIClearTextureDesc desc;
  memset(&desc, 0, sizeof(desc));
  // The legacy entry point takes floats whatever the format.
  const struct RIFormatProps *props = image ? GetRIFormatProps(image->format) : NULL;
  for (int i = 0; i < 4; ++i) {
    if (props && props->isInteger && props->isSigned)
      desc.color.i[i] = (int32_t)color[i];
    else if (props && props->isInteger)
      desc.color.u[i] = color[i] > 0.0f ? (uint32_t)color[i] : 0u;
    else
      desc.color.f[i] = color[i];
  }
  RIMTL_ClearTexture(device, cmd, image, &desc);
}

// vkCmdFillBuffer takes a 32-bit word, -[MTLBlitCommandEncoder fillBuffer:] a
// byte. A word of four equal bytes fills directly; anything else is copied
// from a short-lived pattern buffer, which the command buffer keeps alive.
void RIMTL_FillBuffer(struct RIDevice *device, struct RICmd *cmd, struct RIBuffer *buffer,
                      uint64_t offset, uint64_t size, uint32_t value) {
  if (!buffer || mtlc_buffer_is_nil(buffer->mtl.buffer) || !size)
    return;
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  const uint8_t b0 = (uint8_t)value;
  if (((value >> 8) & 0xff) == b0 && ((value >> 16) & 0xff) == b0 && (value >> 24) == b0) {
    struct ns_range range = {(mtlc_uinteger)offset, (mtlc_uinteger)size};
    mtlc_blit_command_encoder_fill_buffer(blit, buffer->mtl.buffer, range, b0);
  } else {
    const uint64_t chunk = size < 65536u ? size : 65536u;
    struct mtlc_buffer pattern =
        mtlc_device_new_buffer(device->mtl.device, (mtlc_uinteger)chunk, MTLC_RESOURCE_STORAGE_MODE_SHARED);
    if (mtlc_buffer_is_nil(pattern)) {
      RI_Error("Graphics", false, "RI MTL: fill-buffer pattern allocation failed");
      return;
    }
    uint32_t *words = (uint32_t *)mtlc_buffer_contents(pattern);
    for (uint64_t i = 0; i < chunk / 4; ++i)
      words[i] = value;
    for (uint64_t done = 0; done < size; done += chunk) {
      const uint64_t n = size - done < chunk ? size - done : chunk;
      mtlc_blit_command_encoder_copy_buffer_to_buffer(blit, pattern, 0, buffer->mtl.buffer,
                                                      offset + done, n);
    }
    mtlc_buffer_release(pattern); // retained by the command buffer until it completes
  }
  if (cmd->mtl.device && buffer->mtl.resident)
    RIMTL_ResidencyWritten(cmd->mtl.device, buffer->mtl.buffer.obj, false);
}

// =============================================================================
// Scaled blit
// =============================================================================
//
// Metal's blit encoder only copies 1:1, so ri_cmd_blit_image draws a
// viewport-sized triangle that samples the source subresource into the
// destination subresource. One pipeline per (destination format, sample
// class), built on first use and kept for the device's lifetime.

static const char kRIMTLBlitSource[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RIBlitParams { float4 uvRect; };\n"
    "struct RIBlitVSOut { float4 pos [[position]]; float2 uv; };\n"
    "vertex RIBlitVSOut ri_blit_vs(uint vid [[vertex_id]], constant RIBlitParams &p [[buffer(0)]]) {\n"
    "  float2 t = float2(float((vid << 1) & 2), float(vid & 2));\n"
    "  RIBlitVSOut o;\n"
    "  o.pos = float4(t.x * 2.0 - 1.0, 1.0 - t.y * 2.0, 0.0, 1.0);\n"
    "  o.uv = p.uvRect.xy + t * p.uvRect.zw;\n"
    "  return o;\n"
    "}\n"
    "fragment float4 ri_blit_fs_f(RIBlitVSOut in [[stage_in]], texture2d<float> src [[texture(0)]],\n"
    "                             sampler smp [[sampler(0)]]) {\n"
    "  return src.sample(smp, in.uv, level(0));\n"
    "}\n"
    "fragment uint4 ri_blit_fs_u(RIBlitVSOut in [[stage_in]], texture2d<uint> src [[texture(0)]]) {\n"
    "  float2 size = float2(src.get_width(), src.get_height());\n"
    "  return src.read(uint2(clamp(in.uv * size, float2(0.0), size - 1.0)), 0);\n"
    "}\n"
    "fragment int4 ri_blit_fs_i(RIBlitVSOut in [[stage_in]], texture2d<int> src [[texture(0)]]) {\n"
    "  float2 size = float2(src.get_width(), src.get_height());\n"
    "  return src.read(uint2(clamp(in.uv * size, float2(0.0), size - 1.0)), 0);\n"
    "}\n";

enum { RI_MTL_BLIT_FLOAT, RI_MTL_BLIT_UINT, RI_MTL_BLIT_SINT, RI_MTL_BLIT_CLASSES };

struct RIMTLBlitPipelineEntry {
  uint64_t key; // (pixel format << 2) | class
  struct mtlc_render_pipeline_state value;
};

struct RIMTLBlitState {
  bool failed;
  struct mtlc_library library;
  struct mtlc_function vs;
  struct mtlc_function fs[RI_MTL_BLIT_CLASSES];
  struct mtlc_sampler_state samplers[2];     // RIBlitFilter_e
  struct RIMTLBlitPipelineEntry *pipelines; // stb_ds hash map
};

static struct RIMTLBlitState *ri_mtl_blit_state(struct RIDevice *device) {
  if (device->mtl.blit)
    return device->mtl.blit->failed ? NULL : device->mtl.blit;
  struct RIMTLBlitState *b = (struct RIMTLBlitState *)calloc(1, sizeof(*b));
  device->mtl.blit = b;
  struct mtlc_compile_options options = mtlc_compile_options_init();
  struct ns_error err = ns_error_from_id(NULL);
  b->library = mtlc_device_new_library_with_source(
      device->mtl.device, ns_string_from_utf8_slice(kRIMTLBlitSource, sizeof(kRIMTLBlitSource) - 1),
      options, &err);
  mtlc_compile_options_release(options);
  if (mtlc_library_is_nil(b->library)) {
    RI_Error("Graphics", false, "RI MTL: blit shader compile failed: %s",
             ns_error_is_nil(err) ? "unknown error"
                                  : ns_string_utf8(ns_error_localized_description(err)));
    b->failed = true;
    return NULL;
  }
  static const char *const kFragment[RI_MTL_BLIT_CLASSES] = {"ri_blit_fs_f", "ri_blit_fs_u",
                                                             "ri_blit_fs_i"};
  b->vs = mtlc_library_new_function(b->library, ri_mtl_str("ri_blit_vs"));
  for (int i = 0; i < RI_MTL_BLIT_CLASSES; ++i)
    b->fs[i] = mtlc_library_new_function(b->library, ri_mtl_str(kFragment[i]));
  for (int i = 0; i < 2; ++i) {
    struct mtlc_sampler_descriptor sd = mtlc_sampler_descriptor_init();
    const enum mtlc_sampler_min_mag_filter f =
        i == RI_BLIT_FILTER_LINEAR ? MTLC_SAMPLER_MIN_MAG_FILTER_LINEAR : MTLC_SAMPLER_MIN_MAG_FILTER_NEAREST;
    mtlc_sampler_descriptor_set_min_filter(sd, f);
    mtlc_sampler_descriptor_set_mag_filter(sd, f);
    mtlc_sampler_descriptor_set_address_mode_s(sd, MTLC_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    mtlc_sampler_descriptor_set_address_mode_t(sd, MTLC_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    b->samplers[i] = mtlc_device_new_sampler_state(device->mtl.device, sd);
    mtlc_sampler_descriptor_release(sd);
  }
  if (mtlc_function_is_nil(b->vs) || mtlc_function_is_nil(b->fs[0]) ||
      mtlc_sampler_state_is_nil(b->samplers[0]) || mtlc_sampler_state_is_nil(b->samplers[1])) {
    RI_Error("Graphics", false, "RI MTL: blit helper setup failed");
    b->failed = true;
    return NULL;
  }
  return b;
}

void RIMTL_BlitStateDestroy(struct RIDevice *device) {
  struct RIMTLBlitState *b = device->mtl.blit;
  if (!b)
    return;
  for (ptrdiff_t i = 0; i < hmlen(b->pipelines); ++i)
    mtlc_render_pipeline_state_release(b->pipelines[i].value);
  hmfree(b->pipelines);
  for (int i = 0; i < 2; ++i)
    if (!mtlc_sampler_state_is_nil(b->samplers[i]))
      mtlc_sampler_state_release(b->samplers[i]);
  for (int i = 0; i < RI_MTL_BLIT_CLASSES; ++i)
    if (!mtlc_function_is_nil(b->fs[i]))
      mtlc_function_release(b->fs[i]);
  if (!mtlc_function_is_nil(b->vs))
    mtlc_function_release(b->vs);
  if (!mtlc_library_is_nil(b->library))
    mtlc_library_release(b->library);
  free(b);
  device->mtl.blit = NULL;
}

static bool ri_mtl_blit_pipeline(struct RIDevice *device, struct RIMTLBlitState *b,
                                 enum mtlc_pixel_format format, int cls,
                                 struct mtlc_render_pipeline_state *out) {
  const uint64_t key = ((uint64_t)format << 2) | (uint64_t)cls;
  const ptrdiff_t it = hmgeti(b->pipelines, key);
  if (it >= 0) {
    *out = b->pipelines[it].value;
    return true;
  }
  struct mtlc_render_pipeline_descriptor pd = mtlc_render_pipeline_descriptor_init();
  mtlc_render_pipeline_descriptor_set_label(pd, ri_mtl_str("RI blit"));
  mtlc_render_pipeline_descriptor_set_vertex_function(pd, b->vs);
  mtlc_render_pipeline_descriptor_set_fragment_function(pd, b->fs[cls]);
  mtlc_render_pipeline_color_attachment_descriptor_set_pixel_format(
      mtlc_render_pipeline_color_attachment_descriptor_array_object(
          mtlc_render_pipeline_descriptor_color_attachments(pd), 0),
      format);
  struct ns_error err = ns_error_from_id(NULL);
  struct mtlc_render_pipeline_state pso =
      mtlc_device_new_render_pipeline_state(device->mtl.device, pd, &err);
  mtlc_render_pipeline_descriptor_release(pd);
  if (mtlc_render_pipeline_state_is_nil(pso)) {
    RI_Error("Graphics", false, "RI MTL: blit pipeline for pixel format %u failed: %s", (unsigned)format,
             ns_error_is_nil(err) ? "unknown error"
                                  : ns_string_utf8(ns_error_localized_description(err)));
    return false;
  }
  hmput(b->pipelines, key, pso);
  *out = pso;
  return true;
}

static int ri_mtl_blit_class(const struct RIFormatProps *props) {
  if (!props->isInteger)
    return RI_MTL_BLIT_FLOAT;
  return props->isSigned ? RI_MTL_BLIT_SINT : RI_MTL_BLIT_UINT;
}

void RIMTL_BlitImage(struct RIDevice *device, struct RICmd *cmd, struct RITexture *src,
                     struct RITexture *dst, const struct RIImageBlitDesc *desc) {
  if (!src || !dst || mtlc_texture_is_nil(src->mtl.texture) || mtlc_texture_is_nil(dst->mtl.texture))
    return;
  RI_Assert(mtlc_render_command_encoder_is_nil(cmd->mtl.render), "blit inside a rendering scope");
  if (!mtlc_render_command_encoder_is_nil(cmd->mtl.render))
    return;
  const struct RIFormatProps *srcProps = GetRIFormatProps(src->format);
  const struct RIFormatProps *dstProps = GetRIFormatProps(dst->format);
  const int cls = ri_mtl_blit_class(srcProps);
  const char *why = NULL;
  if (srcProps->isDepth || srcProps->isStencil || dstProps->isDepth || dstProps->isStencil ||
      srcProps->isCompressed || dstProps->isCompressed)
    why = "depth/stencil and compressed formats are not supported";
  else if (cls != ri_mtl_blit_class(dstProps))
    why = "source and destination must both be float/normalized, both UINT or both SINT";
  else if (cls != RI_MTL_BLIT_FLOAT && desc->filter != RI_BLIT_FILTER_NEAREST)
    why = "integer formats need RI_BLIT_FILTER_NEAREST";
  else if (src->mtl.textureType == MTLC_TEXTURE_TYPE_3D || dst->mtl.textureType == MTLC_TEXTURE_TYPE_3D ||
           src->mtl.textureType == MTLC_TEXTURE_TYPE_1D ||
           src->mtl.textureType == MTLC_TEXTURE_TYPE_1D_ARRAY || src->mtl.sampleCount > 1 ||
           dst->mtl.sampleCount > 1)
    why = "only single-sampled 2D / 2D-array / cube textures are supported";
  else if (!dst->mtl.borrowed &&
           !(dst->mtl.usage & (RI_USAGE_COLOR_ATTACHMENT | RI_USAGE_SHADER_RESOURCE_STORAGE)))
    why = "the destination needs RI_USAGE_COLOR_ATTACHMENT or RI_USAGE_SHADER_RESOURCE_STORAGE";
  else if (!(src->mtl.usage & (RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_SRC |
                               RI_USAGE_SHADER_RESOURCE_STORAGE)))
    why = "the source needs RI_USAGE_SHADER_RESOURCE or RI_USAGE_TRANSFER_SRC";
  else if (desc->srcMipLevel >= src->mtl.mipNum || desc->srcArrayLayer >= src->mtl.layerNum ||
           desc->dstMipLevel >= dst->mtl.mipNum || desc->dstArrayLayer >= dst->mtl.layerNum)
    why = "mip or layer out of range";
  const uint32_t srcMipW = ri_mtl_max_u32(1u, src->mtl.width >> desc->srcMipLevel);
  const uint32_t srcMipH = ri_mtl_max_u32(1u, src->mtl.height >> desc->srcMipLevel);
  const uint32_t dstMipW = ri_mtl_max_u32(1u, dst->mtl.width >> desc->dstMipLevel);
  const uint32_t dstMipH = ri_mtl_max_u32(1u, dst->mtl.height >> desc->dstMipLevel);
  if (!why && (!desc->srcWidth || !desc->srcHeight || !desc->dstWidth || !desc->dstHeight ||
               desc->srcX < 0 || desc->srcY < 0 || desc->dstX < 0 || desc->dstY < 0 ||
               (uint64_t)desc->srcX + desc->srcWidth > srcMipW ||
               (uint64_t)desc->srcY + desc->srcHeight > srcMipH ||
               (uint64_t)desc->dstX + desc->dstWidth > dstMipW ||
               (uint64_t)desc->dstY + desc->dstHeight > dstMipH))
    why = "empty rectangle, or one that leaves its mip";
  if (why) {
    RI_Error("Graphics", false, "RI MTL: ri_cmd_blit_image (%s -> %s): %s", srcProps->name,
             dstProps->name, why);
    return;
  }

  struct RIMTLBlitState *b = NULL;
  struct mtlc_render_pipeline_state pso = mtlc_render_pipeline_state_from_id(NULL);
  void *arp = RI_MTL_POOL_PUSH();
  b = ri_mtl_blit_state(device);
  if (!b || !ri_mtl_blit_pipeline(device, b, mtlc_texture_pixel_format(dst->mtl.texture), cls, &pso)) {
    RI_MTL_POOL_POP(arp);
    return;
  }
  // The source subresource as a plain 2D texture, so one shader serves every
  // mip and layer of 2D, array and cube textures.
  struct mtlc_texture srcView = src->mtl.texture;
  bool ownView = false;
  if (src->mtl.textureType != MTLC_TEXTURE_TYPE_2D || src->mtl.mipNum > 1) {
    struct ns_range levels = {desc->srcMipLevel, 1};
    struct ns_range slices = {desc->srcArrayLayer, 1};
    srcView = mtlc_texture_new_texture_view(src->mtl.texture, mtlc_texture_pixel_format(src->mtl.texture),
                                            MTLC_TEXTURE_TYPE_2D, levels, slices);
    ownView = true;
    if (mtlc_texture_is_nil(srcView)) {
      RI_Error("Graphics", false, "RI MTL: ri_cmd_blit_image could not view mip %u layer %u of the source",
               desc->srcMipLevel, desc->srcArrayLayer);
      RI_MTL_POOL_POP(arp);
      return;
    }
  }
  RIMTL_CloseTransientEncoder(cmd);

  const bool whole = desc->dstX == 0 && desc->dstY == 0 && desc->dstWidth == dstMipW &&
                     desc->dstHeight == dstMipH;
  struct mtlc_render_pass_descriptor rp = mtlc_render_pass_descriptor_new();
  struct mtlc_render_pass_color_attachment_descriptor ca =
      mtlc_render_pass_color_attachment_descriptor_array_object(
          mtlc_render_pass_descriptor_color_attachments(rp), 0);
  mtlc_render_pass_color_attachment_descriptor_set_texture(ca, dst->mtl.texture);
  mtlc_render_pass_color_attachment_descriptor_set_level(ca, desc->dstMipLevel);
  mtlc_render_pass_color_attachment_descriptor_set_slice(ca, desc->dstArrayLayer);
  mtlc_render_pass_color_attachment_descriptor_set_load_action(
      ca, whole ? MTLC_LOAD_ACTION_DONT_CARE : MTLC_LOAD_ACTION_LOAD);
  mtlc_render_pass_color_attachment_descriptor_set_store_action(ca, MTLC_STORE_ACTION_STORE);
  mtlc_uinteger tsStart, tsEnd;
  if (RIMTL_NextTimestampPair(cmd, &tsStart, &tsEnd))
    mtlc_render_pass_descriptor_set_timestamp_samples(rp, cmd->mtl.tsBuffer, tsStart, tsEnd);
  struct mtlc_render_command_encoder enc =
      mtlc_command_buffer_render_command_encoder(cmd->mtl.cmdBuffer, rp);
  if (cmd->mtl.encoderLabel)
    mtlc_render_command_encoder_set_label(enc, ri_mtl_str(cmd->mtl.encoderLabel));
  ++cmd->mtl.encoderEpoch;

  const float params[4] = {(float)desc->srcX / (float)srcMipW, (float)desc->srcY / (float)srcMipH,
                           (float)desc->srcWidth / (float)srcMipW,
                           (float)desc->srcHeight / (float)srcMipH};
  struct mtlc_viewport vp = {(double)desc->dstX, (double)desc->dstY, (double)desc->dstWidth,
                             (double)desc->dstHeight, 0.0, 1.0};
  struct mtlc_scissor_rect sc = {(mtlc_uinteger)desc->dstX, (mtlc_uinteger)desc->dstY,
                                 desc->dstWidth, desc->dstHeight};
  mtlc_render_command_encoder_set_render_pipeline_state(enc, pso);
  mtlc_render_command_encoder_set_viewport(enc, vp);
  mtlc_render_command_encoder_set_scissor_rect(enc, sc);
  mtlc_render_command_encoder_set_vertex_bytes(enc, params, sizeof(params), 0);
  mtlc_render_command_encoder_set_fragment_texture(enc, srcView, 0);
  mtlc_render_command_encoder_set_fragment_sampler_state(
      enc, b->samplers[desc->filter == RI_BLIT_FILTER_LINEAR ? RI_BLIT_FILTER_LINEAR : RI_BLIT_FILTER_NEAREST], 0);
  mtlc_render_command_encoder_draw_primitives(enc, MTLC_PRIMITIVE_TYPE_TRIANGLE, 0, 3, 1, 0);
  mtlc_render_command_encoder_end_encoding(enc);
  if (ownView)
    mtlc_texture_release(srcView); // retained by the command buffer
  if (cmd->mtl.device)
    RIMTL_ResidencyWritten(cmd->mtl.device, dst->mtl.texture.obj, false);
  RI_MTL_POOL_POP(arp);
}

void RIMTL_GenerateMipmaps(struct RICmd *cmd, struct RITexture *texture) {
  if (!texture || mtlc_texture_is_nil(texture->mtl.texture) || texture->mtl.mipNum <= 1)
    return;
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  mtlc_blit_command_encoder_generate_mipmaps(blit, texture->mtl.texture);
  if (cmd->mtl.device)
    RIMTL_ResidencyWritten(cmd->mtl.device, texture->mtl.texture.obj, false);
}

// =============================================================================
// Timestamp queries
// =============================================================================
//
// Apple GPUs sample the clock at encoder boundaries only. Every encoder RI
// opens while cmd->mtl.tsBuffer is set writes its start and end into samples
// 2i / 2i+1 of that buffer (RIMTL_NextTimestampPair), so a timestamp query is
// a note of "which encoder, which side", resolved when the results are read:
//   BEGIN  start of the first encoder opened after the mark
//   END    end of the last encoder opened before the mark
// The buffer is the pool's own unless an RIGpuProfiler frame already attached
// its buffer to the command buffer, in which case the marks point into that.

#define RI_MTL_TIMESTAMP_GENERATIONS 8u

struct RIMTLTimestampMark {
  void *buffer;       // id<MTLCounterSampleBuffer> the mark points into; NULL = unwritten
  uint32_t encoder;   // cmd->mtl.tsEncoderCount when the mark was recorded
  uint32_t first;     // first encoder index of the mark's command buffer in `buffer`
  uint32_t generation;
  uint8_t edge;       // RITimestampEdge_e
};

struct RIMTLTimestampPool {
  struct mtlc_counter_sample_buffer samples; // owned, RI_MTL_TIMESTAMP_POOL_ENCODERS encoders
  struct mtlc_counter_sample_buffer foreign; // retained: the profiler buffer marks point into
  uint32_t cursor;      // next free encoder index in `samples`
  uint32_t generation;  // bumped per command buffer the pool is used on
  uint32_t first;       // first encoder index of the current generation
  void *lastBuffer;     // buffer of the current generation
  uint32_t lastCount;
  // Encoder count of each recent generation at its last mark: how far a BEGIN
  // may look for the encoder that follows it.
  struct {
    uint32_t generation;
    uint32_t limit;
  } limits[RI_MTL_TIMESTAMP_GENERATIONS];
  struct RIMTLTimestampMark *marks; // queryCount
  uint32_t queryCount;
};

bool RIMTL_TimestampPoolInit(struct RIDevice *device, struct RIQueryPool *pool, uint32_t queryCount) {
  if (!queryCount || !mtlc_device_supports_stage_boundary_timestamps(device->mtl.device))
    return false;
  struct RIMTLTimestampPool *t = (struct RIMTLTimestampPool *)calloc(1, sizeof(*t));
  t->samples = mtlc_device_new_timestamp_sample_buffer(
      device->mtl.device, 2 * RI_MTL_TIMESTAMP_POOL_ENCODERS, "RI timestamp queries");
  if (mtlc_counter_sample_buffer_is_nil(t->samples)) {
    free(t);
    return false;
  }
  t->marks = (struct RIMTLTimestampMark *)calloc(queryCount, sizeof(*t->marks));
  t->queryCount = queryCount;
  pool->mtl.timestamps = t;
  pool->mtl.base = UINT32_MAX;
  return true;
}

void RIMTL_TimestampPoolDispose(struct RIQueryPool *pool) {
  struct RIMTLTimestampPool *t = pool->mtl.timestamps;
  if (!t)
    return;
  if (!mtlc_counter_sample_buffer_is_nil(t->samples))
    mtlc_counter_sample_buffer_release(t->samples);
  if (!mtlc_counter_sample_buffer_is_nil(t->foreign))
    mtlc_counter_sample_buffer_release(t->foreign);
  free(t->marks);
  free(t);
  pool->mtl.timestamps = NULL;
}

void RIMTL_WriteTimestamp(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t index, uint8_t edge) {
  struct RIMTLTimestampPool *t = pool->mtl.timestamps;
  struct RIMTLCmdState *s = &cmd->mtl;
  if (!t || index >= t->queryCount)
    return;
  // The mark falls between encoders: whatever is open ends here. (Inside a
  // rendering scope the mark is attributed to the scope's own encoder.)
  const bool inRender = !mtlc_render_command_encoder_is_nil(s->render);
  if (!inRender)
    RIMTL_CloseTransientEncoder(cmd);
  bool attached = false;
  if (mtlc_counter_sample_buffer_is_nil(s->tsBuffer)) {
    // Nothing samples this command buffer yet: use the pool's buffer, carrying
    // on after the encoders of the previous command buffer so frames in flight
    // do not overwrite each other's samples.
    if (RI_MTL_TIMESTAMP_POOL_ENCODERS - t->cursor < RI_MTL_TIMESTAMP_POOL_ENCODERS / 4)
      t->cursor = 0;
    s->tsBuffer = t->samples;
    s->tsEncoderCount = t->cursor;
    s->tsEncoderCap = RI_MTL_TIMESTAMP_POOL_ENCODERS;
    attached = true;
  }
  void *buffer = s->tsBuffer.obj;
  if (attached || buffer != t->lastBuffer || s->tsEncoderCount < t->lastCount) {
    ++t->generation;
    t->first = buffer == t->samples.obj ? t->cursor : 0;
    t->lastBuffer = buffer;
    if (buffer != t->samples.obj && buffer != t->foreign.obj) {
      // Marks into the previous foreign buffer can no longer be resolved.
      for (uint32_t i = 0; i < t->queryCount; ++i)
        if (t->marks[i].buffer && t->marks[i].buffer == t->foreign.obj)
          t->marks[i].buffer = NULL;
      if (!mtlc_counter_sample_buffer_is_nil(t->foreign))
        mtlc_counter_sample_buffer_release(t->foreign);
      t->foreign = s->tsBuffer;
      mtlc_counter_sample_buffer_retain(t->foreign);
    }
  }
  // An open render encoder took its sample pair when it was created: it counts
  // as "after" a BEGIN recorded inside it and "before" an END.
  uint32_t count = s->tsEncoderCount;
  struct RIMTLTimestampMark *m = &t->marks[index];
  m->buffer = buffer;
  m->encoder = (inRender && edge == RI_TIMESTAMP_BEGIN && count > t->first) ? count - 1 : count;
  m->first = t->first;
  m->generation = t->generation;
  m->edge = edge;
  t->lastCount = count;
  if (buffer == t->samples.obj)
    t->cursor = count;
  t->limits[t->generation % RI_MTL_TIMESTAMP_GENERATIONS].generation = t->generation;
  t->limits[t->generation % RI_MTL_TIMESTAMP_GENERATIONS].limit = count;
}

static bool ri_mtl_timestamp_valid(uint64_t v) { return v != 0 && v != MTLC_COUNTER_ERROR_VALUE; }

static bool ri_mtl_timestamp_results(struct RIQueryPool *pool, uint32_t first, uint32_t count,
                                     uint64_t *results) {
  struct RIMTLTimestampPool *t = pool->mtl.timestamps;
  uint64_t pair[2];
  for (uint32_t q = 0; q < count; ++q) {
    const struct RIMTLTimestampMark *m = &t->marks[first + q];
    results[q] = 0;
    if (!m->buffer)
      continue;
    struct mtlc_counter_sample_buffer buffer = mtlc_counter_sample_buffer_from_id(m->buffer);
    if (m->edge == RI_TIMESTAMP_BEGIN) {
      // An open render scope the END was recorded in has its samples too.
      uint32_t limit = m->encoder;
      const uint32_t slot = m->generation % RI_MTL_TIMESTAMP_GENERATIONS;
      if (t->limits[slot].generation == m->generation)
        limit = ri_mtl_max_u32(limit, t->limits[slot].limit);
      for (uint32_t e = m->encoder; e < limit && !results[q]; ++e)
        if (mtlc_counter_sample_buffer_resolve(buffer, 2 * (mtlc_uinteger)e, 1, pair) == 1 &&
            ri_mtl_timestamp_valid(pair[0]))
          results[q] = pair[0];
    } else {
      for (uint32_t e = m->encoder; e > m->first && !results[q]; --e)
        if (mtlc_counter_sample_buffer_resolve(buffer, 2 * (mtlc_uinteger)(e - 1) + 1, 1, pair) == 1 &&
            ri_mtl_timestamp_valid(pair[0]))
          results[q] = pair[0];
    }
  }
  return true;
}

// =============================================================================
// Occlusion queries
// =============================================================================

bool RIMTL_QueryPoolInit(struct RIDevice *device, struct RIQueryPool *pool, uint32_t queryCount) {
  const uint64_t bytes = (uint64_t)queryCount * sizeof(uint64_t);
  if (mtlc_buffer_is_nil(device->mtl.visibilityBuffer) || !queryCount ||
      device->mtl.visibilityUsed + bytes > device->mtl.visibilityCapacity) {
    RI_Warning("Graphics", false, "RI MTL: visibility buffer exhausted (%u queries requested)", queryCount);
    return false;
  }
  pool->mtl.base = device->mtl.visibilityUsed;
  device->mtl.visibilityUsed += (uint32_t)bytes;
  memset((uint8_t *)mtlc_buffer_contents(device->mtl.visibilityBuffer) + pool->mtl.base, 0, bytes);
  return true;
}

void RIMTL_QueryPoolDispose(struct RIDevice *device, struct RIQueryPool *pool) {
  (void)device;
  pool->mtl.base = UINT32_MAX;
  RIMTL_TimestampPoolDispose(pool);
}

bool RIMTL_QueryPoolResults(struct RIDevice *device, struct RIQueryPool *pool, uint32_t first,
                            uint32_t count, uint64_t *results) {
  if (pool->mtl.timestamps)
    return ri_mtl_timestamp_results(pool, first, count, results);
  if (pool->mtl.base == UINT32_MAX || mtlc_buffer_is_nil(device->mtl.visibilityBuffer) || !results)
    return false;
  const uint8_t *base = (const uint8_t *)mtlc_buffer_contents(device->mtl.visibilityBuffer);
  memcpy(results, base + pool->mtl.base + (uint64_t)first * sizeof(uint64_t),
         (size_t)count * sizeof(uint64_t));
  return true;
}

void RIMTL_ResetQueryPool(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t first,
                          uint32_t count) {
  if (pool->mtl.timestamps) {
    memset(&pool->mtl.timestamps->marks[first], 0, (size_t)count * sizeof(struct RIMTLTimestampMark));
    return;
  }
  if (pool->mtl.base == UINT32_MAX || mtlc_buffer_is_nil(cmd->mtl.visibilityBuffer))
    return;
  struct mtlc_blit_command_encoder blit = RIMTL_BlitEncoder(cmd);
  struct ns_range range = {pool->mtl.base + (mtlc_uinteger)first * sizeof(uint64_t),
                           (mtlc_uinteger)count * sizeof(uint64_t)};
  mtlc_blit_command_encoder_fill_buffer(blit, cmd->mtl.visibilityBuffer, range, 0);
}

void RIMTL_BeginQuery(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t index) {
  if (mtlc_render_command_encoder_is_nil(cmd->mtl.render) || pool->mtl.base == UINT32_MAX)
    return;
  mtlc_render_command_encoder_set_visibility_result_mode(
      cmd->mtl.render,
      ri_query_pool_is_precise(pool) ? MTLC_VISIBILITY_RESULT_MODE_COUNTING : MTLC_VISIBILITY_RESULT_MODE_BOOLEAN,
      pool->mtl.base + (mtlc_uinteger)index * sizeof(uint64_t));
}

void RIMTL_EndQuery(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t index) {
  (void)pool;
  (void)index;
  if (mtlc_render_command_encoder_is_nil(cmd->mtl.render))
    return;
  mtlc_render_command_encoder_set_visibility_result_mode(cmd->mtl.render,
                                                         MTLC_VISIBILITY_RESULT_MODE_DISABLED, 0);
}

#endif // DEVICE_IMPL_MTL
