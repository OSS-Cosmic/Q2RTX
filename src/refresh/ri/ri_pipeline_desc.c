#include "ri_pipeline_desc.h"

#include <stdbool.h>
#include <string.h>

static hash_t hashBool(hash_t hash, bool value) {
  return hash_u32(hash, value ? 1u : 0u);
}

static hash_t hashVertexInput(hash_t hash, const struct RIVertexInputDesc *vi) {
  hash = hash_u32(hash, vi->bindingCount);
  for (uint32_t i = 0; i < vi->bindingCount; ++i) {
    const struct RIVertexBindingDesc *b = &vi->bindings[i];
    hash = hash_u32(hash, b->binding);
    hash = hash_u32(hash, b->stride);
    hash = hash_u32(hash, (uint32_t)b->inputRate);
  }
  hash = hash_u32(hash, vi->attributeCount);
  for (uint32_t i = 0; i < vi->attributeCount; ++i) {
    const struct RIVertexAttributeDesc *a = &vi->attributes[i];
    hash = hash_u32(hash, a->location);
    hash = hash_u32(hash, a->binding);
    hash = hash_u32(hash, a->offset);
    hash = hash_u32(hash, (uint32_t)a->format);
  }
  return hash;
}

static hash_t hashStencilFace(hash_t hash, const struct RIStencilFaceDesc *face) {
  hash = hash_u32(hash, (uint32_t)face->failOp);
  hash = hash_u32(hash, (uint32_t)face->passOp);
  hash = hash_u32(hash, (uint32_t)face->depthFailOp);
  hash = hash_u32(hash, (uint32_t)face->compareFunc);
  hash = hash_u32(hash, face->compareMask);
  hash = hash_u32(hash, face->writeMask);
  return hash;
}

hash_t RIHashGraphicsPipelineDesc(hash_t seed,
                                  const struct RIGraphicsPipelineDesc *desc) {
  // Walks the fields rather than hashing the object's bytes: the struct has
  // padding, and the trailing entries of the fixed-capacity arrays are not
  // part of the state when the matching count is lower.
  hash_t hash = hashVertexInput(seed, &desc->vertexInput);

  hash = hash_u32(hash, (uint32_t)desc->topology);
  hash = hashBool(hash, desc->primitiveRestart);

  const struct RIRasterizationDesc *rs = &desc->raster;
  hash = hash_u32(hash, (uint32_t)rs->polygonMode);
  hash = hash_u32(hash, (uint32_t)rs->cullMode);
  hash = hash_u32(hash, (uint32_t)rs->frontFace);
  hash = hashBool(hash, rs->depthClamp);
  hash = hashBool(hash, rs->depthBiasEnable);
  hash = hash_f32(hash, rs->depthBiasConstant);
  hash = hash_f32(hash, rs->depthBiasClamp);
  hash = hash_f32(hash, rs->depthBiasSlope);
  hash = hash_f32(hash, rs->lineWidth);

  hash = hash_u32(hash, desc->sampleCount);
  hash = hashBool(hash, desc->alphaToCoverage);

  const struct RIDepthStencilDesc *ds = &desc->depthStencil;
  hash = hashBool(hash, ds->depthTest);
  hash = hashBool(hash, ds->depthWrite);
  hash = hash_u32(hash, (uint32_t)ds->depthCompare);
  hash = hashBool(hash, ds->stencilTest);
  hash = hash_u32(hash, ds->stencilReference);
  hash = hashStencilFace(hash, &ds->front);
  hash = hashStencilFace(hash, &ds->back);

  hash = hash_u32(hash, desc->blendCount);
  for (uint32_t i = 0; i < desc->blendCount; ++i) {
    const struct RIBlendAttachmentDesc *b = &desc->blend[i];
    hash = hashBool(hash, b->blendEnable);
    hash = hash_u32(hash, (uint32_t)b->srcColor);
    hash = hash_u32(hash, (uint32_t)b->dstColor);
    hash = hash_u32(hash, (uint32_t)b->colorOp);
    hash = hash_u32(hash, (uint32_t)b->srcAlpha);
    hash = hash_u32(hash, (uint32_t)b->dstAlpha);
    hash = hash_u32(hash, (uint32_t)b->alphaOp);
    hash = hash_u32(hash, (uint32_t)b->writeMask);
  }

  const struct RIRenderTargetDesc *rt = &desc->renderTarget;
  hash = hash_u32(hash, rt->colorCount);
  for (uint32_t i = 0; i < rt->colorCount; ++i)
    hash = hash_u32(hash, (uint32_t)rt->colorFormats[i]);
  hash = hash_u32(hash, (uint32_t)rt->depthFormat);
  hash = hash_u32(hash, (uint32_t)rt->stencilFormat);

  return hash;
}

struct RIBlendAttachmentDesc ri_blend_attachment_desc_default(void) {
  struct RIBlendAttachmentDesc blend;
  memset(&blend, 0, sizeof(blend));
  blend.srcColor = RI_BLEND_ONE;
  blend.dstColor = RI_BLEND_ZERO;
  blend.colorOp = RI_BLEND_OP_ADD;
  blend.srcAlpha = RI_BLEND_ONE;
  blend.dstAlpha = RI_BLEND_ZERO;
  blend.alphaOp = RI_BLEND_OP_ADD;
  blend.writeMask = RI_COLOR_WRITE_RGBA;
  return blend;
}

static struct RIStencilFaceDesc stencilFaceDefault(void) {
  struct RIStencilFaceDesc face;
  memset(&face, 0, sizeof(face));
  face.failOp = RI_STENCIL_OP_KEEP;
  face.passOp = RI_STENCIL_OP_KEEP;
  face.depthFailOp = RI_STENCIL_OP_KEEP;
  face.compareFunc = RI_COMPARE_ALWAYS;
  return face;
}

struct RIGraphicsPipelineDesc ri_graphics_pipeline_desc_default(void) {
  struct RIGraphicsPipelineDesc desc;
  memset(&desc, 0, sizeof(desc));
  for (uint32_t i = 0; i < RI_MAX_VERTEX_BINDINGS; ++i)
    desc.vertexInput.bindings[i].inputRate = RI_VERTEX_INPUT_RATE_VERTEX;
  desc.topology = RI_TOPOLOGY_TRIANGLE_LIST;
  desc.raster.polygonMode = RI_POLYGON_MODE_FILL;
  desc.raster.cullMode = RI_CULL_MODE_NONE;
  desc.raster.frontFace = RI_FRONT_FACE_CLOCKWISE;
  desc.raster.lineWidth = 1.0f;
  desc.sampleCount = 1;
  desc.depthStencil.depthCompare = RI_COMPARE_LESS_EQUAL;
  desc.depthStencil.front = stencilFaceDefault();
  desc.depthStencil.back = stencilFaceDefault();
  for (uint32_t i = 0; i < RI_MAX_COLOR_ATTACHMENTS; ++i)
    desc.blend[i] = ri_blend_attachment_desc_default();
  return desc;
}

struct RIRayTracingPipelineDesc ri_ray_tracing_pipeline_desc_default(void) {
  struct RIRayTracingPipelineDesc desc;
  desc.maxRecursionDepth = 1;
  desc.maxPayloadSize = 0;
  desc.maxAttributeSize = 2 * sizeof(float);
  return desc;
}
