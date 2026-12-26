#include "ri_program.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_config.h"
#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_types.h"
#include "spirv_reflect.h"
#include "ri_stb_ds.h"

#if (DEVICE_IMPL_VULKAN)
#include "ri_vk.h" // RIFormatToVK + the ri_vk_RI*ToVK pipeline translators
#endif
#if (DEVICE_IMPL_D3D12)
#include "d3d12/ri_d3d12_program_internal.h"
#include "ri_shader_reflection.h"
#endif
#if (DEVICE_IMPL_MTL)
#include "mtl/ri_mtl_internal.h"
#include "ri_shader_reflection.h"
#endif

/* ------------------------------------------------------------------ */
/* Shader artifacts                                                     */
/* ------------------------------------------------------------------ */

static RIShaderLoadFn g_shaderLoad;
static void *g_shaderLoadUser;

void ri_set_shader_loader(RIShaderLoadFn load, void *user) {
  g_shaderLoad = load;
  g_shaderLoadUser = user;
}

uint8_t ri_detect_shader_format(const void *data, size_t size) {
  if (data && size >= 4) {
    uint32_t magic = 0;
    memcpy(&magic, data, sizeof(magic));
    if (magic == 0x07230203u || magic == 0x03022307u)
      return RI_SHADER_ARTIFACT_SPIRV;
    if (memcmp(data, "DXBC", 4) == 0)
      return RI_SHADER_ARTIFACT_DXIL;
  }
  return RI_SHADER_ARTIFACT_UNKNOWN;
}

static void *ri__load_file(const char *name, size_t *outSize) {
  *outSize = 0;
  FILE *f = fopen(name, "rb");
  if (!f)
    return NULL;
  void *data = NULL;
  if (fseek(f, 0, SEEK_END) == 0) {
    const long len = ftell(f);
    if (len > 0 && fseek(f, 0, SEEK_SET) == 0) {
      data = malloc((size_t)len);
      if (data && fread(data, 1, (size_t)len, f) == (size_t)len) {
        *outSize = (size_t)len;
      } else {
        free(data);
        data = NULL;
      }
    }
  }
  fclose(f);
  return data;
}

#if (DEVICE_IMPL_D3D12)
/* RIShaderReadFileFn over the host loader, for the sidecar reader. */
static void *ri__read_shader_file(void *user, const char *name, size_t *outSize) {
  (void)user;
  *outSize = 0;
  return g_shaderLoad ? g_shaderLoad(g_shaderLoadUser, name, outSize)
                      : ri__load_file(name, outSize);
}
#endif

#if (DEVICE_IMPL_MTL)
/* RIShaderReadFileFn over the host loader, for the sidecar reader. */
static void *ri__read_shader_file_mtl(void *user, const char *name, size_t *outSize) {
  (void)user;
  *outSize = 0;
  return g_shaderLoad ? g_shaderLoad(g_shaderLoadUser, name, outSize)
                      : ri__load_file(name, outSize);
}
#endif

struct RIShaderArtifact ri_program_load_shader_artifact(const char *name, const char *entryPoint) {
  (void)entryPoint; /* only D3D12 has per-entry artifacts */
  struct RIShaderArtifact artifact = {0};
  /* Callers name shaders logically; the active backend picks the extension. */
  const char *extension = ".spv";
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    extension = ".metal";
#endif
  char artifactName[512];
  snprintf(artifactName, sizeof(artifactName), "%s%s", name, extension);

  size_t size = 0;
  void *bytes = NULL;
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    snprintf(artifactName, sizeof(artifactName), "%s.dxil", name);
    // A multi-entry D3D12 source also emits a per-entry executable beside the
    // lib_6_8 library, because graphics and compute PSOs cannot consume a
    // library. Prefer it when one exists.
    if (entryPoint && *entryPoint) {
      char perEntry[512];
      snprintf(perEntry, sizeof(perEntry), "%s.%s.dxil", name, entryPoint);
      bytes = ri__read_shader_file(NULL, perEntry, &size);
      if (bytes)
        snprintf(artifactName, sizeof(artifactName), "%s", perEntry);
    }
  }
#endif
  if (!bytes)
    bytes = g_shaderLoad ? g_shaderLoad(g_shaderLoadUser, artifactName, &size)
                         : ri__load_file(artifactName, &size);
  if (!bytes || size == 0) {
    free(bytes);
    RI_Fatal("Graphics", "RIProgram: couldn't load shader artifact '%s'", artifactName);
    return artifact;
  }
  artifact.bytes = (char *)bytes;
  artifact.size = size;
  artifact.format = ri_detect_shader_format(bytes, size);
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    char *reflectionJson = NULL;
    size_t reflectionJsonSize = 0;
    struct RIShaderArtifactMeta *artifactMeta =
        (struct RIShaderArtifactMeta *)calloc(1, sizeof(*artifactMeta));
    const uint8_t format = ri_readShaderMetadata(ri__read_shader_file, NULL, artifactName, size,
                                                 &reflectionJson, &reflectionJsonSize,
                                                 artifactMeta);
    if (format != RI_SHADER_ARTIFACT_DXIL)
      RI_Fatal("Graphics",
               "RIProgram: shader metadata format does not match active backend for '%s'",
               artifactName);
    if (ri_detect_shader_format(bytes, size) != format)
      RI_Fatal("Graphics", "RIProgram: shader artifact bytes do not match metadata for '%s'",
               artifactName);
    artifact.format = format;
    // A production DXIL library can contain several entry points. Retain the
    // validated document without selecting one here; initialize() has the
    // requested entry name and stage and performs the strict, unique match.
    if (reflectionJson && reflectionJsonSize)
      artifact.reflection = ri_shader_reflection_create(reflectionJson, reflectionJsonSize);
    free(reflectionJson);
    // Retained alongside the reflection: initialize() cross-checks each
    // requested (entry, stage) pair against this map, which is the only stage
    // record a ray-tracing library has.
    artifact.meta = artifactMeta;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // MSL is text; the sidecar alone identifies it. One .metal holds every
    // entry of its source file, and initialize() picks the function by name.
    char *reflectionJson = NULL;
    size_t reflectionJsonSize = 0;
    struct RIShaderArtifactMeta *artifactMeta =
        (struct RIShaderArtifactMeta *)calloc(1, sizeof(*artifactMeta));
    const uint8_t format =
        ri_readShaderMetadata(ri__read_shader_file_mtl, NULL, artifactName, size, &reflectionJson,
                              &reflectionJsonSize, artifactMeta);
    if (format != RI_SHADER_ARTIFACT_MSL)
      RI_Fatal("Graphics",
               "RIProgram: shader metadata format does not match active backend for '%s'",
               artifactName);
    artifact.format = format;
    if (reflectionJson && reflectionJsonSize)
      artifact.reflection = ri_shader_reflection_create(reflectionJson, reflectionJsonSize);
    free(reflectionJson);
    artifact.meta = artifactMeta;
  }
#endif
  return artifact;
}

void ri_shader_artifact_free(struct RIShaderArtifact *artifact) {
#if (DEVICE_IMPL_D3D12)
  ri_shader_reflection_release(artifact->reflection);
  if (artifact->meta) {
    ri_shader_artifact_meta_free(artifact->meta);
    free(artifact->meta);
  }
#endif
#if (DEVICE_IMPL_MTL) && !(DEVICE_IMPL_D3D12)
  ri_shader_reflection_release(artifact->reflection);
  if (artifact->meta) {
    ri_shader_artifact_meta_free(artifact->meta);
    free(artifact->meta);
  }
#endif
  artifact->reflection = NULL;
  artifact->meta = NULL;
  free(artifact->bytes);
  artifact->bytes = NULL;
  artifact->size = 0;
  artifact->format = RI_SHADER_ARTIFACT_UNKNOWN;
}

/* ------------------------------------------------------------------ */
/* Descriptor translation                                               */
/* ------------------------------------------------------------------ */

static VkDescriptorType ri_vk_BindlessDescriptorType(uint8_t t) {
  switch ((enum RIDescriptorType_e)t) {
  case RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  case RI_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  case RI_DESCRIPTOR_TYPE_SAMPLER:
    return VK_DESCRIPTOR_TYPE_SAMPLER;
  case RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  case RI_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  case RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE:
    return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  }
  RI_Fatal("Graphics", "Invalid RIDescriptor type: %u", (unsigned)t);
  return VK_DESCRIPTOR_TYPE_MAX_ENUM;
}

#if (DEVICE_IMPL_VULKAN)

/* Payload storage for one VkWriteDescriptorSet; must outlive vkUpdateDescriptorSets. */
struct RIVkWritePayload {
  VkWriteDescriptorSetAccelerationStructureKHR accelWrite;
  VkDescriptorImageInfo imageInfo;
  VkDescriptorBufferInfo bufferInfo;
  VkAccelerationStructureKHR accelHandle;
};

/* Fills `write` (already zeroed, with dstSet/dstBinding/dstArrayElement set) from
 * a non-empty descriptor. */
static void ri_vk_fill_write(VkWriteDescriptorSet *write, struct RIVkWritePayload *payload,
                             const struct RIDescriptor *d) {
  write->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write->descriptorCount = 1;
  write->descriptorType = ri_vk_BindlessDescriptorType(d->type);
  switch ((enum RIDescriptorType_e)d->type) {
  case RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
  case RI_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    payload->bufferInfo.buffer = ri_descriptor_vk_buffer(d);
    payload->bufferInfo.offset = d->payload.buffer.offset;
    payload->bufferInfo.range = d->payload.buffer.range;
    write->pBufferInfo = &payload->bufferInfo;
    break;
  case RI_DESCRIPTOR_TYPE_SAMPLER:
  case RI_DESCRIPTOR_TYPE_STORAGE_IMAGE:
  case RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    payload->imageInfo = d->vk.image;
    write->pImageInfo = &payload->imageInfo;
    break;
  case RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE:
    payload->accelHandle = ri_descriptor_vk_accel(d);
    memset(&payload->accelWrite, 0, sizeof(payload->accelWrite));
    payload->accelWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    payload->accelWrite.accelerationStructureCount = 1;
    payload->accelWrite.pAccelerationStructures = &payload->accelHandle;
    write->pNext = &payload->accelWrite;
    break;
  default:
    RI_Assert(false, "unsupported descriptor type");
    break;
  }
}

static VkShaderStageFlags ri_vk_stage_bit(uint8_t stage) {
  switch (stage) {
  case RI_PROGRAM_STAGE_VERTEX:
    return VK_SHADER_STAGE_VERTEX_BIT;
  case RI_PROGRAM_STAGE_FRAGMENT:
    return VK_SHADER_STAGE_FRAGMENT_BIT;
  case RI_PROGRAM_STAGE_COMPUTE:
    return VK_SHADER_STAGE_COMPUTE_BIT;
  case RI_PROGRAM_STAGE_RAYGEN:
    return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
  case RI_PROGRAM_STAGE_MISS:
    return VK_SHADER_STAGE_MISS_BIT_KHR;
  case RI_PROGRAM_STAGE_CLOSEST_HIT:
    return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
  case RI_PROGRAM_STAGE_ANY_HIT:
    return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
  case RI_PROGRAM_STAGE_INTERSECTION:
    return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
  case RI_PROGRAM_STAGE_CALLABLE:
    return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  default:
    RI_Assert(false, "invalid program stage");
    return 0;
  }
}

/* RIDescriptorSetAlloc callback: the cache ran dry, so add one pool and
 * DESCRIPTOR_MAX_SIZE sets of this slot's layout to the reserve. */
static void vkDescriptorSetAlloc(struct RIDevice *device, struct RIDescriptorSetAlloc *alloc) {
  struct RIProgramDescriptorSetSlot *programDescriptor =
      ri_container_of(alloc, struct RIProgramDescriptorSetSlot, alloc);
  VkDescriptorPoolSize descriptorPoolSize[16];
  uint32_t descriptorPoolLen = 0;
#define RI_POOL_SIZE(vkType, count)                                                        \
  if ((count) > 0)                                                                         \
    descriptorPoolSize[descriptorPoolLen++] =                                              \
        (VkDescriptorPoolSize){(vkType), (uint32_t)(count) * DESCRIPTOR_MAX_SIZE}
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_SAMPLER, programDescriptor->samplerMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               programDescriptor->combinedImageSamplerMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, programDescriptor->constantBufferMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
               programDescriptor->dynamicConstantBufferMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, programDescriptor->textureMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, programDescriptor->storageTextureMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, programDescriptor->bufferMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, programDescriptor->storageBufferMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               (uint32_t)programDescriptor->structuredBufferMaxNum +
                   (uint32_t)programDescriptor->storageStructuredBufferMaxNum);
  RI_POOL_SIZE(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
               programDescriptor->accelerationStructureMaxNum);
#undef RI_POOL_SIZE
  RI_Assert(descriptorPoolLen < ARRAY_COUNT(descriptorPoolSize));

  const VkDescriptorPoolCreateInfo poolInfo = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      NULL,
      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      DESCRIPTOR_MAX_SIZE,
      descriptorPoolLen,
      descriptorPoolSize};
  struct RIDescriptorPoolAllocSlot poolSlot = {0};
  VK_WrapResult(vkCreateDescriptorPool(device->vk.device, &poolInfo, NULL, &poolSlot.vk.handle));
  arrpush(alloc->pools, poolSlot);
  for (size_t i = 0; i < DESCRIPTOR_MAX_SIZE; i++) {
    struct RIDescriptorSetSlot *slot = allocDescriptorSetSlot(alloc);
    VkDescriptorSetAllocateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = poolSlot.vk.handle;
    info.descriptorSetCount = 1;
    RI_Assert(programDescriptor->vk.setLayout != VK_NULL_HANDLE);
    info.pSetLayouts = &programDescriptor->vk.setLayout;
    VK_WrapResult(vkAllocateDescriptorSets(device->vk.device, &info, &slot->vk.handle));
    arrpush(alloc->reservedSlots, slot);
  }
}

/* ------------------------------------------------------------------ */
/* Graphics pipeline translation                                        */
/* ------------------------------------------------------------------ */

/* Owns every sub-struct a VkGraphicsPipelineCreateInfo points at, so the pointer
 * chain stays valid for as long as the scratch lives. Do not copy after building. */
struct RIVkGraphicsPipelineScratch {
  VkVertexInputBindingDescription bindings[RI_MAX_VERTEX_BINDINGS];
  VkVertexInputAttributeDescription attributes[RI_MAX_VERTEX_ATTRIBUTES];
  VkPipelineVertexInputStateCreateInfo vertexInput;
  VkPipelineInputAssemblyStateCreateInfo inputAssembly;
  VkPipelineRasterizationStateCreateInfo rasterization;
  VkDynamicState dynamicStates[2];
  VkPipelineDynamicStateCreateInfo dynamic;
  VkPipelineViewportStateCreateInfo viewport;
  VkPipelineMultisampleStateCreateInfo multisample;
  VkPipelineDepthStencilStateCreateInfo depthStencil;
  VkPipelineColorBlendAttachmentState blend[RI_MAX_COLOR_ATTACHMENTS];
  VkPipelineColorBlendStateCreateInfo colorBlend;
  VkFormat colorFormats[RI_MAX_COLOR_ATTACHMENTS];
  VkPipelineRenderingCreateInfo rendering;
  VkGraphicsPipelineCreateInfo createInfo;
};

static VkStencilOpState ri_vk_stencilFace(const struct RIStencilFaceDesc *face,
                                          uint32_t reference) {
  VkStencilOpState out = {0};
  out.failOp = ri_vk_RIStencilOpToVK(face->failOp);
  out.passOp = ri_vk_RIStencilOpToVK(face->passOp);
  out.depthFailOp = ri_vk_RIStencilOpToVK(face->depthFailOp);
  out.compareOp = ri_vk_RICompareOpToVK(face->compareFunc);
  out.compareMask = face->compareMask;
  out.writeMask = face->writeMask;
  // Vulkan carries a reference per face; the RI desc has one for both, since
  // D3D12's OMSetStencilRef is not per-face.
  out.reference = reference;
  return out;
}

static void ri_vk_buildGraphicsPipeline(const struct RIGraphicsPipelineDesc *desc,
                                        struct RIVkGraphicsPipelineScratch *out) {
  memset(out, 0, sizeof(*out));
  out->vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  out->inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  out->rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  out->dynamicStates[0] = VK_DYNAMIC_STATE_VIEWPORT;
  out->dynamicStates[1] = VK_DYNAMIC_STATE_SCISSOR;
  out->dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  out->viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  out->multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  out->depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  out->colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  out->rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
  out->createInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;

  RI_Assert(desc->vertexInput.bindingCount <= RI_MAX_VERTEX_BINDINGS);
  RI_Assert(desc->vertexInput.attributeCount <= RI_MAX_VERTEX_ATTRIBUTES);
  RI_Assert(desc->blendCount <= RI_MAX_COLOR_ATTACHMENTS);
  RI_Assert(desc->renderTarget.colorCount <= RI_MAX_COLOR_ATTACHMENTS);
  // A colour attachment without a matching blend state (or vice versa) is a
  // pipeline that cannot be created on D3D12 and is almost always a call-site
  // slip on Vulkan. Catch it here rather than in a backend validation layer.
  RI_Assert(desc->blendCount == desc->renderTarget.colorCount,
            "blendCount must match renderTarget.colorCount");

  for (uint32_t i = 0; i < desc->vertexInput.bindingCount; ++i) {
    const struct RIVertexBindingDesc *b = &desc->vertexInput.bindings[i];
    out->bindings[i].binding = b->binding;
    out->bindings[i].stride = b->stride;
    out->bindings[i].inputRate = ri_vk_RIVertexInputRateToVK(b->inputRate);
  }
  for (uint32_t i = 0; i < desc->vertexInput.attributeCount; ++i) {
    const struct RIVertexAttributeDesc *a = &desc->vertexInput.attributes[i];
    out->attributes[i].location = a->location;
    out->attributes[i].binding = a->binding;
    out->attributes[i].offset = a->offset;
    out->attributes[i].format = RIFormatToVK(a->format);
  }
  out->vertexInput.vertexBindingDescriptionCount = desc->vertexInput.bindingCount;
  out->vertexInput.pVertexBindingDescriptions =
      desc->vertexInput.bindingCount ? out->bindings : NULL;
  out->vertexInput.vertexAttributeDescriptionCount = desc->vertexInput.attributeCount;
  out->vertexInput.pVertexAttributeDescriptions =
      desc->vertexInput.attributeCount ? out->attributes : NULL;

  out->inputAssembly.topology = ri_vk_RITopologyToVK(desc->topology);
  out->inputAssembly.primitiveRestartEnable = desc->primitiveRestart ? VK_TRUE : VK_FALSE;

  const struct RIRasterizationDesc *rs = &desc->raster;
  out->rasterization.depthClampEnable = rs->depthClamp ? VK_TRUE : VK_FALSE;
  out->rasterization.rasterizerDiscardEnable = VK_FALSE;
  out->rasterization.polygonMode = ri_vk_RIPolygonModeToVK(rs->polygonMode);
  out->rasterization.cullMode = ri_vk_RICullModeToVK(rs->cullMode);
  out->rasterization.frontFace = ri_vk_RIFrontFaceToVK(rs->frontFace);
  out->rasterization.depthBiasEnable = rs->depthBiasEnable ? VK_TRUE : VK_FALSE;
  out->rasterization.depthBiasConstantFactor = rs->depthBiasConstant;
  out->rasterization.depthBiasClamp = rs->depthBiasClamp;
  out->rasterization.depthBiasSlopeFactor = rs->depthBiasSlope;
  out->rasterization.lineWidth = rs->lineWidth;

  out->dynamic.dynamicStateCount = (uint32_t)ARRAY_COUNT(out->dynamicStates);
  out->dynamic.pDynamicStates = out->dynamicStates;
  out->viewport.viewportCount = 1;
  out->viewport.scissorCount = 1;

  out->multisample.rasterizationSamples = ri_vk_RISampleCountToVK(desc->sampleCount);
  out->multisample.alphaToCoverageEnable = desc->alphaToCoverage ? VK_TRUE : VK_FALSE;

  const struct RIDepthStencilDesc *ds = &desc->depthStencil;
  out->depthStencil.depthTestEnable = ds->depthTest ? VK_TRUE : VK_FALSE;
  out->depthStencil.depthWriteEnable = ds->depthWrite ? VK_TRUE : VK_FALSE;
  out->depthStencil.depthCompareOp = ri_vk_RICompareOpToVK(ds->depthCompare);
  out->depthStencil.depthBoundsTestEnable = VK_FALSE;
  out->depthStencil.stencilTestEnable = ds->stencilTest ? VK_TRUE : VK_FALSE;
  out->depthStencil.front = ri_vk_stencilFace(&ds->front, ds->stencilReference);
  out->depthStencil.back = ri_vk_stencilFace(&ds->back, ds->stencilReference);

  for (uint32_t i = 0; i < desc->blendCount; ++i) {
    const struct RIBlendAttachmentDesc *b = &desc->blend[i];
    out->blend[i].blendEnable = b->blendEnable ? VK_TRUE : VK_FALSE;
    out->blend[i].srcColorBlendFactor = ri_vk_RIBlendFactorToVK(b->srcColor);
    out->blend[i].dstColorBlendFactor = ri_vk_RIBlendFactorToVK(b->dstColor);
    out->blend[i].colorBlendOp = ri_vk_RIBlendOpToVK(b->colorOp);
    out->blend[i].srcAlphaBlendFactor = ri_vk_RIBlendFactorToVK(b->srcAlpha);
    out->blend[i].dstAlphaBlendFactor = ri_vk_RIBlendFactorToVK(b->dstAlpha);
    out->blend[i].alphaBlendOp = ri_vk_RIBlendOpToVK(b->alphaOp);
    out->blend[i].colorWriteMask = ri_vk_RIColorWriteMaskToVK(b->writeMask);
  }
  out->colorBlend.logicOpEnable = VK_FALSE;
  out->colorBlend.attachmentCount = desc->blendCount;
  out->colorBlend.pAttachments = desc->blendCount ? out->blend : NULL;

  const struct RIRenderTargetDesc *rt = &desc->renderTarget;
  for (uint32_t i = 0; i < rt->colorCount; ++i)
    out->colorFormats[i] = RIFormatToVK(rt->colorFormats[i]);
  out->rendering.colorAttachmentCount = rt->colorCount;
  out->rendering.pColorAttachmentFormats = rt->colorCount ? out->colorFormats : NULL;
  out->rendering.depthAttachmentFormat =
      rt->depthFormat == RI_FORMAT_UNKNOWN ? VK_FORMAT_UNDEFINED : RIFormatToVK(rt->depthFormat);
  out->rendering.stencilAttachmentFormat = rt->stencilFormat == RI_FORMAT_UNKNOWN
                                               ? VK_FORMAT_UNDEFINED
                                               : RIFormatToVK(rt->stencilFormat);

  out->createInfo.pNext = &out->rendering;
  out->createInfo.pVertexInputState = &out->vertexInput;
  out->createInfo.pInputAssemblyState = &out->inputAssembly;
  out->createInfo.pRasterizationState = &out->rasterization;
  out->createInfo.pDynamicState = &out->dynamic;
  out->createInfo.pViewportState = &out->viewport;
  out->createInfo.pMultisampleState = &out->multisample;
  out->createInfo.pDepthStencilState = &out->depthStencil;
  out->createInfo.pColorBlendState = &out->colorBlend;
}

static VkShaderModule ri_vk_create_module(struct RIDevice *device,
                                          const struct RIProgramShaderBinary *bin) {
  VkShaderModule module = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = bin->size;
  info.pCode = (const uint32_t *)bin->buf;
  VK_WrapResult(vkCreateShaderModule(device->vk.device, &info, NULL, &module));
  return module;
}

static void ri_vk_name_pipeline(struct RIDevice *device, VkPipeline pipeline,
                                const char *debugName) {
  if (vkSetDebugUtilsObjectNameEXT && debugName && pipeline != VK_NULL_HANDLE) {
    VkDebugUtilsObjectNameInfoEXT debugExt = {VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
                                              NULL, VK_OBJECT_TYPE_PIPELINE, (uint64_t)pipeline,
                                              debugName};
    VK_WrapResult(vkSetDebugUtilsObjectNameEXT(device->vk.device, &debugExt));
  }
}

#endif // DEVICE_IMPL_VULKAN

/* ------------------------------------------------------------------ */
/* Pipelines                                                            */
/* ------------------------------------------------------------------ */

void ri_program_bind_pipeline(struct RIProgram *self, struct RIDevice *device, struct RICmd *cmd,
                              hash_t pipelineHashIn, const char *debugName,
                              const struct RIGraphicsPipelineDesc *desc) {
  // The full pipeline state participates in the cache key, so the caller's hash
  // is only a variant tag and two distinct descs cannot collide on it.
  const hash_t pipelineHash = RIHashGraphicsPipelineDesc(pipelineHashIn, desc);
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_program_bind_d3d12_pipeline(self, device, cmd, pipelineHash, debugName, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ProgramBindPipeline(device, self->mtl.state, cmd, pipelineHash, debugName, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  RI_Assert(self->shaderBin[RI_PROGRAM_STAGE_COMPUTE].size == 0,
            "compute-only programs must use ri_program_bind_compute_pipeline");
  VkPipeline pipelineHandle = VK_NULL_HANDLE;
  const ptrdiff_t found = hmgeti(self->pipeline, pipelineHash);
  if (found < 0) {
    struct RIVkGraphicsPipelineScratch scratch;
    ri_vk_buildGraphicsPipeline(desc, &scratch);
    VkGraphicsPipelineCreateInfo *pipelineCreateInfo = &scratch.createInfo;

    const struct RIProgramShaderBinary *vert = &self->shaderBin[RI_PROGRAM_STAGE_VERTEX];
    const struct RIProgramShaderBinary *frag = &self->shaderBin[RI_PROGRAM_STAGE_FRAGMENT];
    VkShaderModule modules[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipelineShaderStageCreateInfo stageCreateInfo[2];
    memset(stageCreateInfo, 0, sizeof(stageCreateInfo));
    // The fragment stage is optional: a vertex-only program is a depth-only
    // pipeline (no colour attachments).
    if (vert->size > 0) {
      modules[0] = ri_vk_create_module(device, vert);
      stageCreateInfo[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stageCreateInfo[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
      stageCreateInfo[0].module = modules[0];
      stageCreateInfo[0].pName = vert->entryPoint;
      pipelineCreateInfo->stageCount = 1;
      if (frag->size > 0) {
        modules[1] = ri_vk_create_module(device, frag);
        stageCreateInfo[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stageCreateInfo[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stageCreateInfo[1].module = modules[1];
        stageCreateInfo[1].pName = frag->entryPoint;
        pipelineCreateInfo->stageCount = 2;
      } else {
        RI_Assert(desc->renderTarget.colorCount == 0,
                  "a program without a fragment stage cannot write colour attachments");
      }
    } else {
      RI_Assert(false, "graphics program needs a vertex stage");
    }
    pipelineCreateInfo->pStages = stageCreateInfo;
    pipelineCreateInfo->basePipelineIndex = -1;
    pipelineCreateInfo->layout = self->vk.pipelineLayout;
    struct RIProgramPipelineSlot slot = {0};
    VK_WrapResult(vkCreateGraphicsPipelines(device->vk.device, VK_NULL_HANDLE, 1,
                                            pipelineCreateInfo, NULL, &slot.vk.handle));
    ri_vk_name_pipeline(device, slot.vk.handle, debugName);
    pipelineHandle = slot.vk.handle;
    hmput(self->pipeline, pipelineHash, slot);
    for (size_t i = 0; i < ARRAY_COUNT(modules); i++) {
      if (modules[i] != VK_NULL_HANDLE)
        vkDestroyShaderModule(device->vk.device, modules[i], NULL);
    }
  } else {
    pipelineHandle = self->pipeline[found].value.vk.handle;
  }
  vkCmdBindPipeline(cmd->vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineHandle);
#else
  (void)self; (void)device; (void)cmd; (void)debugName; (void)pipelineHash;
#endif
}

void ri_program_bind_compute_pipeline(struct RIProgram *self, struct RIDevice *device,
                                      struct RICmd *cmd, hash_t pipelineHash,
                                      const char *debugName) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)pipelineHash;
    RIMTL_ProgramBindComputePipeline(device, self->mtl.state, cmd, debugName);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_program_bind_d3d12_compute_pipeline(self, device, cmd, pipelineHash, debugName);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  VkPipeline pipelineHandle = VK_NULL_HANDLE;
  const ptrdiff_t found = hmgeti(self->pipeline, pipelineHash);
  if (found < 0) {
    const struct RIProgramShaderBinary *bin = &self->shaderBin[RI_PROGRAM_STAGE_COMPUTE];
    RI_Assert(bin->size > 0, "no compute shader binary");
    VkShaderModule module = ri_vk_create_module(device, bin);

    // A compute pipeline carries no caller state: the stage and layout are all of it.
    VkComputePipelineCreateInfo pipelineCreateInfo = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipelineCreateInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineCreateInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineCreateInfo.stage.module = module;
    pipelineCreateInfo.stage.pName = bin->entryPoint;
    pipelineCreateInfo.layout = self->vk.pipelineLayout;
    pipelineCreateInfo.basePipelineIndex = -1;

    struct RIProgramPipelineSlot slot = {0};
    VK_WrapResult(vkCreateComputePipelines(device->vk.device, VK_NULL_HANDLE, 1,
                                           &pipelineCreateInfo, NULL, &slot.vk.handle));
    ri_vk_name_pipeline(device, slot.vk.handle, debugName);
    pipelineHandle = slot.vk.handle;
    hmput(self->pipeline, pipelineHash, slot);
    vkDestroyShaderModule(device->vk.device, module, NULL);
  } else {
    pipelineHandle = self->pipeline[found].value.vk.handle;
  }
  vkCmdBindPipeline(cmd->vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineHandle);
#else
  (void)self; (void)device; (void)cmd; (void)debugName; (void)pipelineHash;
#endif
}

#if (DEVICE_IMPL_VULKAN)

#define RI_RT_STAGE_COUNT 6
#define RI_RT_MAX_GROUPS 5

static void ri_vk_push_general_group(VkRayTracingShaderGroupCreateInfoKHR *groups,
                                     uint32_t *groupCount, int32_t shader) {
  VkRayTracingShaderGroupCreateInfoKHR *g = &groups[(*groupCount)++];
  g->sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
  g->type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
  g->generalShader = (uint32_t)shader;
  g->closestHitShader = VK_SHADER_UNUSED_KHR;
  g->anyHitShader = VK_SHADER_UNUSED_KHR;
  g->intersectionShader = VK_SHADER_UNUSED_KHR;
}

static VkDeviceSize ri_vk_align_up(VkDeviceSize x, VkDeviceSize a) {
  return (x + a - 1) & ~(a - 1);
}

static void ri_vk_write_sbt_region(uint8_t *dst, const uint8_t *handles, VkDeviceSize handleSize,
                                   VkDeviceSize handleStride, uint32_t groupOffset,
                                   uint32_t count) {
  for (uint32_t i = 0; i < count; i++) {
    memcpy(dst + (VkDeviceSize)i * handleStride,
           handles + (size_t)(groupOffset + i) * (size_t)handleSize, (size_t)handleSize);
  }
}

#endif

void ri_program_bind_ray_tracing_pipeline(struct RIProgram *self, struct RIDevice *device,
                                          struct RICmd *cmd, hash_t pipelineHash,
                                          const char *debugName,
                                          const struct RIRayTracingPipelineDesc *desc) {
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_program_bind_d3d12_ray_tracing_pipeline(self, device, cmd, pipelineHash, debugName, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  VkPipeline pipelineHandle = VK_NULL_HANDLE;
  const ptrdiff_t found = hmgeti(self->rtPipeline, pipelineHash);
  if (found < 0) {
    // Query SBT alignment/size requirements for this physical device.
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &rtProps;
    vkGetPhysicalDeviceProperties2(device->physicalAdapter.vk.physicalDevice, &props2);

    // RT stage table: parallel to the populated shaderBin[] slots.
    static const struct {
      uint8_t programStage;
      VkShaderStageFlagBits vkStage;
    } kRTStages[RI_RT_STAGE_COUNT] = {
        {RI_PROGRAM_STAGE_RAYGEN, VK_SHADER_STAGE_RAYGEN_BIT_KHR},
        {RI_PROGRAM_STAGE_MISS, VK_SHADER_STAGE_MISS_BIT_KHR},
        {RI_PROGRAM_STAGE_CLOSEST_HIT, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR},
        {RI_PROGRAM_STAGE_ANY_HIT, VK_SHADER_STAGE_ANY_HIT_BIT_KHR},
        {RI_PROGRAM_STAGE_INTERSECTION, VK_SHADER_STAGE_INTERSECTION_BIT_KHR},
        {RI_PROGRAM_STAGE_CALLABLE, VK_SHADER_STAGE_CALLABLE_BIT_KHR},
    };

    VkShaderModule modules[RI_RT_STAGE_COUNT] = {VK_NULL_HANDLE};
    VkPipelineShaderStageCreateInfo stages[RI_RT_STAGE_COUNT];
    memset(stages, 0, sizeof(stages));
    int32_t stageIdx[RI_RT_STAGE_COUNT];
    uint32_t stageCount = 0;
    for (uint32_t i = 0; i < RI_RT_STAGE_COUNT; i++)
      stageIdx[i] = -1;
    for (uint32_t i = 0; i < RI_RT_STAGE_COUNT; i++) {
      const struct RIProgramShaderBinary *bin = &self->shaderBin[kRTStages[i].programStage];
      if (bin->size == 0)
        continue;
      modules[stageCount] = ri_vk_create_module(device, bin);
      stages[stageCount].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[stageCount].stage = kRTStages[i].vkStage;
      stages[stageCount].module = modules[stageCount];
      stages[stageCount].pName = bin->entryPoint;
      stageIdx[i] = (int32_t)stageCount;
      stageCount++;
    }
    RI_Assert(stageIdx[0] >= 0, "ray-tracing pipeline requires a raygen shader");

    // Group layout: 1 raygen, 1 miss (optional), hit groups (optional),
    // 1 callable (optional). Hit group 0 is always the triangles group
    // (closest-hit + any-hit). With an intersection shader a second,
    // procedural group follows at hit index 1: the same closest-hit plus the
    // intersection shader (no any-hit). TLAS instances pick it with
    // instanceShaderBindingTableRecordOffset = 1; the closest-hit tells the
    // two apart by HitKind().
    VkRayTracingShaderGroupCreateInfoKHR groups[RI_RT_MAX_GROUPS];
    memset(groups, 0, sizeof(groups));
    uint32_t groupCount = 0;
    uint32_t raygenGroupOffset = 0, raygenGroupCount = 0;
    uint32_t missGroupOffset = 0, missGroupCount = 0;
    uint32_t hitGroupOffset = 0, hitGroupCount = 0;
    uint32_t callableGroupOffset = 0, callableGroupCount = 0;

    raygenGroupOffset = groupCount;
    ri_vk_push_general_group(groups, &groupCount, stageIdx[0]);
    raygenGroupCount = 1;

    missGroupOffset = groupCount;
    if (stageIdx[1] >= 0) {
      ri_vk_push_general_group(groups, &groupCount, stageIdx[1]);
      missGroupCount = 1;
    }

    hitGroupOffset = groupCount;
    if (stageIdx[2] >= 0 || stageIdx[3] >= 0) {
      VkRayTracingShaderGroupCreateInfoKHR *g = &groups[groupCount++];
      g->sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
      g->type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
      g->generalShader = VK_SHADER_UNUSED_KHR;
      g->closestHitShader = stageIdx[2] >= 0 ? (uint32_t)stageIdx[2] : VK_SHADER_UNUSED_KHR;
      g->anyHitShader = stageIdx[3] >= 0 ? (uint32_t)stageIdx[3] : VK_SHADER_UNUSED_KHR;
      g->intersectionShader = VK_SHADER_UNUSED_KHR;
      hitGroupCount++;
    }
    if (stageIdx[4] >= 0) {
      RI_Assert(hitGroupCount == 1,
                "a procedural hit group needs the triangles group at hit index 0");
      VkRayTracingShaderGroupCreateInfoKHR *g = &groups[groupCount++];
      g->sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
      g->type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
      g->generalShader = VK_SHADER_UNUSED_KHR;
      g->closestHitShader = stageIdx[2] >= 0 ? (uint32_t)stageIdx[2] : VK_SHADER_UNUSED_KHR;
      g->anyHitShader = VK_SHADER_UNUSED_KHR;
      g->intersectionShader = (uint32_t)stageIdx[4];
      hitGroupCount++;
    }

    callableGroupOffset = groupCount;
    if (stageIdx[5] >= 0) {
      ri_vk_push_general_group(groups, &groupCount, stageIdx[5]);
      callableGroupCount = 1;
    }

    // Stages, groups and layout come from the program; recursion depth is the
    // only thing the caller supplies.
    VkRayTracingPipelineCreateInfoKHR pipelineCreateInfo = {
        VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    pipelineCreateInfo.stageCount = stageCount;
    pipelineCreateInfo.pStages = stages;
    pipelineCreateInfo.groupCount = groupCount;
    pipelineCreateInfo.pGroups = groups;
    pipelineCreateInfo.layout = self->vk.pipelineLayout;
    pipelineCreateInfo.maxPipelineRayRecursionDepth =
        desc->maxRecursionDepth ? desc->maxRecursionDepth : 1;
    pipelineCreateInfo.basePipelineIndex = -1;

    struct RIProgramRTPipelineSlot slot;
    memset(&slot, 0, sizeof(slot));
    VK_WrapResult(vkCreateRayTracingPipelinesKHR(device->vk.device, VK_NULL_HANDLE,
                                                 VK_NULL_HANDLE, 1, &pipelineCreateInfo, NULL,
                                                 &slot.vk.handle));

    // SBT: one record per group, each padded to handleAlignment; each region
    // (raygen/miss/hit/callable) starts on a baseAlignment offset.
    const VkDeviceSize handleSize = rtProps.shaderGroupHandleSize;
    const VkDeviceSize handleStride =
        ri_vk_align_up(handleSize, rtProps.shaderGroupHandleAlignment);
    const VkDeviceSize baseAlign = rtProps.shaderGroupBaseAlignment;
    const VkDeviceSize raygenRegionSize = ri_vk_align_up(handleStride * raygenGroupCount, baseAlign);
    const VkDeviceSize missRegionSize = ri_vk_align_up(handleStride * missGroupCount, baseAlign);
    const VkDeviceSize hitRegionSize = ri_vk_align_up(handleStride * hitGroupCount, baseAlign);
    const VkDeviceSize callableRegionSize =
        ri_vk_align_up(handleStride * callableGroupCount, baseAlign);
    const VkDeviceSize sbtSize =
        raygenRegionSize + missRegionSize + hitRegionSize + callableRegionSize;

    struct RIBufferDesc sbtDesc = {0};
    sbtDesc.size = (uint64_t)sbtSize;
    sbtDesc.usage = RI_BUFFER_USAGE_BINDING_TABLE | RI_BUFFER_USAGE_DEVICE_ADDRESS |
                    RI_BUFFER_USAGE_TRANSFER_DST;
    sbtDesc.location = RI_MEMORY_HOST_UPLOAD;
    sbtDesc.alignment = (uint32_t)baseAlign;
    struct RIBuffer sbtBuf = ri_buffer_create(device, &sbtDesc, 0);
    // The slot keeps the raw handles and frees them in dispose.
    slot.vk.sbtBuffer = sbtBuf.vk.buffer;
    slot.vk.sbtAlloc = sbtBuf.vk.allocation;

    const size_t handlesSize = (size_t)handleSize * groupCount;
    uint8_t *handles = (uint8_t *)malloc(handlesSize ? handlesSize : 1);
    VK_WrapResult(vkGetRayTracingShaderGroupHandlesKHR(device->vk.device, slot.vk.handle, 0,
                                                       groupCount, handlesSize, handles));
    uint8_t *sbtMapped = (uint8_t *)sbtBuf.mappedAddress;
    if (sbtMapped) {
      ri_vk_write_sbt_region(sbtMapped, handles, handleSize, handleStride, raygenGroupOffset,
                             raygenGroupCount);
      ri_vk_write_sbt_region(sbtMapped + raygenRegionSize, handles, handleSize, handleStride,
                             missGroupOffset, missGroupCount);
      ri_vk_write_sbt_region(sbtMapped + raygenRegionSize + missRegionSize, handles, handleSize,
                             handleStride, hitGroupOffset, hitGroupCount);
      ri_vk_write_sbt_region(sbtMapped + raygenRegionSize + missRegionSize + hitRegionSize,
                             handles, handleSize, handleStride, callableGroupOffset,
                             callableGroupCount);
    } else {
      RI_Fatal("Graphics", "RIProgram(%s): shader binding table allocation failed",
               debugName ? debugName : self->debugName);
    }
    free(handles);

    VkBufferDeviceAddressInfo bdaInfo = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdaInfo.buffer = slot.vk.sbtBuffer;
    const VkDeviceAddress sbtBase = vkGetBufferDeviceAddress(device->vk.device, &bdaInfo);

    slot.vk.raygenRegion.deviceAddress = sbtBase;
    // raygen region stride MUST equal size per the spec.
    slot.vk.raygenRegion.stride = raygenRegionSize;
    slot.vk.raygenRegion.size = raygenRegionSize;
    slot.vk.missRegion.deviceAddress = sbtBase + raygenRegionSize;
    slot.vk.missRegion.stride = missGroupCount ? handleStride : 0;
    slot.vk.missRegion.size = missRegionSize;
    slot.vk.hitRegion.deviceAddress = sbtBase + raygenRegionSize + missRegionSize;
    slot.vk.hitRegion.stride = hitGroupCount ? handleStride : 0;
    slot.vk.hitRegion.size = hitRegionSize;
    slot.vk.callableRegion.deviceAddress =
        sbtBase + raygenRegionSize + missRegionSize + hitRegionSize;
    slot.vk.callableRegion.stride = callableGroupCount ? handleStride : 0;
    slot.vk.callableRegion.size = callableRegionSize;

    ri_vk_name_pipeline(device, slot.vk.handle, debugName);
    pipelineHandle = slot.vk.handle;
    hmput(self->rtPipeline, pipelineHash, slot);
    for (uint32_t i = 0; i < stageCount; i++)
      vkDestroyShaderModule(device->vk.device, modules[i], NULL);
  } else {
    pipelineHandle = self->rtPipeline[found].value.vk.handle;
  }
  vkCmdBindPipeline(cmd->vk.cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelineHandle);
#else
  (void)self; (void)device; (void)cmd; (void)pipelineHash; (void)debugName; (void)desc;
  RI_Fatal("Graphics", "RIProgram: no ray-tracing pipeline implementation for the active backend");
#endif
}

void ri_program_trace_rays(struct RIProgram *self, struct RICmd *cmd, hash_t pipelineHash,
                           uint32_t width, uint32_t height, uint32_t depth) {
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_program_trace_d3d12_rays(self, cmd, pipelineHash, width, height, depth);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  const ptrdiff_t found = hmgeti(self->rtPipeline, pipelineHash);
  RI_Assert(found >= 0, "trace_rays called before bind_ray_tracing_pipeline");
  if (found < 0)
    return;
  const struct RIProgramRTPipelineSlot *slot = &self->rtPipeline[found].value;
  vkCmdTraceRaysKHR(cmd->vk.cmd, &slot->vk.raygenRegion, &slot->vk.missRegion,
                    &slot->vk.hitRegion, &slot->vk.callableRegion, width, height, depth);
#else
  (void)self; (void)cmd; (void)pipelineHash; (void)width; (void)height; (void)depth;
#endif
}

#if (DEVICE_IMPL_VULKAN)
void ri_program_trace_rays_indirect(struct RIProgram *self, struct RICmd *cmd, hash_t pipelineHash,
                                    VkDeviceAddress indirectAddress) {
#if (DEVICE_IMPL_D3D12)
  // Runtime, not #if: with both backends compiled a D3D12 run would otherwise
  // fall straight into vkCmdTraceRaysIndirectKHR with a reinterpreted
  // command-list pointer.
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    (void)self; (void)cmd; (void)pipelineHash; (void)indirectAddress;
    RI_Fatal("Graphics", "RIProgram: traceRaysIndirect requires the Vulkan backend");
    return;
  }
#endif
  const ptrdiff_t found = hmgeti(self->rtPipeline, pipelineHash);
  RI_Assert(found >= 0, "trace_rays_indirect called before bind_ray_tracing_pipeline");
  if (found < 0)
    return;
  const struct RIProgramRTPipelineSlot *slot = &self->rtPipeline[found].value;
  vkCmdTraceRaysIndirectKHR(cmd->vk.cmd, &slot->vk.raygenRegion, &slot->vk.missRegion,
                            &slot->vk.hitRegion, &slot->vk.callableRegion, indirectAddress);
}
#endif

/* ------------------------------------------------------------------ */
/* Descriptors                                                          */
/* ------------------------------------------------------------------ */

const struct RIProgramBindingReflection *
ri_program_find_reflection(const struct RIProgram *self, const struct DescriptorBindingID *handle) {
  for (ptrdiff_t i = 0; i < arrlen(self->bindingReflection); i++) {
    if (self->bindingReflection[i].hash == handle->hash)
      return &self->bindingReflection[i];
  }
  return NULL;
}

const struct RIProgramBindingReflection *
ri_program_find_reflection_by_slot(const struct RIProgram *self, uint32_t set, uint32_t binding) {
  for (ptrdiff_t i = 0; i < arrlen(self->bindingReflection); i++) {
    if (self->bindingReflection[i].set == set &&
        self->bindingReflection[i].baseRegisterIndex == binding)
      return &self->bindingReflection[i];
  }
  return NULL;
}

static const struct RIProgramBindingReflection *
ri__find_binding_reflection(const struct RIProgram *self,
                            const struct RIProgramDescriptorBinding *binding) {
  return binding->useSlot
             ? ri_program_find_reflection_by_slot(self, binding->slotSet, binding->slotBinding)
             : ri_program_find_reflection(self, &binding->handle);
}

#if (DEVICE_IMPL_VULKAN) && !defined(NDEBUG)
// A binding the shader reflects but nobody wrote is a descriptor the shader reads
// undefined. Report it once per program; never assert: the warm-up frames before
// the first TLAS / world-buffer build hit this legitimately and must stay runnable.
static void ri__report_unwritten(struct RIProgram *self, uint32_t setIndex,
                                 const struct RIProgramDescriptorBinding *bindings,
                                 size_t bindingCount, bool setNeverBound) {
  for (ptrdiff_t r = 0; r < arrlen(self->bindingReflection); r++) {
    struct RIProgramBindingReflection *refl = &self->bindingReflection[r];
    // Array bindings are laid out PARTIALLY_BOUND, so unwritten elements are legal.
    if ((uint32_t)refl->set != setIndex || refl->isArray || refl->reportedUnwritten)
      continue;
    bool covered = false;
    bool supplied = false;
    bool allOptional = true;
    for (size_t i = 0; i < bindingCount; i++) {
      if (ri__find_binding_reflection(self, &bindings[i]) != refl)
        continue;
      supplied = true;
      allOptional = allOptional && bindings[i].optional;
      if (!ri_descriptor_is_empty(&bindings[i].descriptor))
        covered = true;
    }
    if (covered || (supplied && allOptional))
      continue;
    refl->reportedUnwritten = true;
    ri_log(RI_LOG_ERROR,
           "RIProgram(%s): descriptor set %u binding %u '%s' is reflected by the shader but "
           "was never written%s; the shader will read an undefined descriptor "
           "(VUID-vkCmdDrawIndexed-None-08114). Add it to the binding list, or use "
           "ri_program_binding_optional if it may legitimately be empty.",
           self->debugName, setIndex, (unsigned)refl->baseRegisterIndex, refl->debugName,
           setNeverBound ? " (nothing at all was supplied for this set, so it is never bound)"
                         : "");
  }
}
#endif

#if (DEVICE_IMPL_VULKAN)
static VkPipelineBindPoint ri__vk_bind_point(enum RIBindPoint_e bindPoint) {
  switch (bindPoint) {
  case RI_BIND_POINT_COMPUTE:
    return VK_PIPELINE_BIND_POINT_COMPUTE;
  case RI_BIND_POINT_RAY_TRACING:
    return VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
  case RI_BIND_POINT_GRAPHICS:
  default:
    return VK_PIPELINE_BIND_POINT_GRAPHICS;
  }
}
#endif

void ri_program_bind_descriptors(struct RIProgram *self, struct RIDevice *device,
                                 struct RICmd *cmd, uint32_t frameIndex,
                                 const struct RIProgramDescriptorBinding *bindings,
                                 size_t bindingCount, enum RIBindPoint_e bindPoint) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)frameIndex;
    (void)bindPoint;
    if (!device || !cmd || !self->mtl.state)
      return;
    for (size_t i = 0; i < bindingCount; ++i) {
      const struct RIProgramDescriptorBinding *b = &bindings[i];
      if (b->useSlot) {
        // Slot-addressed bindings only come from NRD, which Metal lacks.
        RI_Assert(false, "ri_program_bind_descriptors (Metal): slot bindings are unsupported");
        continue;
      }
      // Discrete Metal bindings carry no arrays.
      RI_Assert(b->registerOffset == 0,
                "ri_program_bind_descriptors (Metal): arrayed discrete binding");
      if (ri_descriptor_is_empty(&b->descriptor))
        continue;
      RIMTL_ProgramBindDescriptor(self->mtl.state, cmd, b->handle.hash, &b->descriptor);
    }
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_program_bind_d3d12_descriptors(self, device, cmd, frameIndex, bindings, bindingCount,
                                      bindPoint);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  VkDescriptorSet setsToBind[RI_PROGRAM_DESCRIPTOR_SET_MAX] = {VK_NULL_HANDLE};
  uint32_t firstSetToBind = 0;
  uint32_t setsToBindCount = 0;

  for (uint32_t setIndex = 0; setIndex < RI_PROGRAM_DESCRIPTOR_SET_MAX; setIndex++) {
    // External sets are bound by the caller. Skip alloc/write/bind here.
    if (self->programDescriptors[setIndex].isExternal)
      continue;

    // The set's identity is everything written into it: which bindings, at which
    // element, with which resource (cookie).
    hash_t hash = HASH_INITIAL_VALUE;
    for (size_t i = 0; i < bindingCount; i++) {
      const struct RIProgramBindingReflection *refl =
          ri__find_binding_reflection(self, &bindings[i]);
      if (!refl || setIndex != refl->set || ri_descriptor_is_empty(&bindings[i].descriptor))
        continue;
      hash = hash_u64(hash, refl->hash);
      hash = hash_u64(hash, bindings[i].registerOffset);
      RI_Assert(bindings[i].descriptor.cookie != 0);
      hash = hash_u64(hash, bindings[i].descriptor.cookie);
    }
#if !defined(NDEBUG)
    ri__report_unwritten(self, setIndex, bindings, bindingCount, hash == HASH_INITIAL_VALUE);
#endif
    if (hash == HASH_INITIAL_VALUE)
      continue;

    struct RIProgramDescriptorSetSlot *info = &self->programDescriptors[setIndex];
    struct RIDescriptorSetResult result =
        resolveDescriptorSetAlloc(device, &info->alloc, frameIndex, hash);
    if (!result.found) {
      // Cache miss: `result.set` is a recycled or fresh set; write all of it.
      uint32_t numWrites = 0;
      VkWriteDescriptorSet descriptorWrite[32];
      struct RIVkWritePayload payloads[32];
      for (size_t i = 0; i < bindingCount; i++) {
        const struct RIProgramBindingReflection *refl =
            ri__find_binding_reflection(self, &bindings[i]);
        if (!refl || setIndex != refl->set || ri_descriptor_is_empty(&bindings[i].descriptor))
          continue;

        if (numWrites == ARRAY_COUNT(descriptorWrite)) {
          vkUpdateDescriptorSets(device->vk.device, numWrites, descriptorWrite, 0, NULL);
          numWrites = 0;
        }
        const uint32_t w = numWrites++;
        VkWriteDescriptorSet *vkDesc = &descriptorWrite[w];
        memset(vkDesc, 0, sizeof(*vkDesc));
        vkDesc->dstSet = result.set->vk.handle;
        if (refl->isArray) {
          vkDesc->dstBinding = refl->baseRegisterIndex;
          vkDesc->dstArrayElement = bindings[i].registerOffset;
        } else {
          vkDesc->dstBinding = refl->baseRegisterIndex + bindings[i].registerOffset;
          vkDesc->dstArrayElement = 0;
        }
        ri_vk_fill_write(vkDesc, &payloads[w], &bindings[i].descriptor);
      }
      if (numWrites > 0)
        vkUpdateDescriptorSets(device->vk.device, numWrites, descriptorWrite, 0, NULL);
    }

    // Bind contiguous runs of set indices with one call each.
    if (setsToBindCount > 0 && firstSetToBind + setsToBindCount != setIndex) {
      vkCmdBindDescriptorSets(cmd->vk.cmd, ri__vk_bind_point(bindPoint), self->vk.pipelineLayout, firstSetToBind,
                              setsToBindCount, setsToBind, 0, NULL);
      setsToBindCount = 0;
    }
    if (setsToBindCount == 0)
      firstSetToBind = setIndex;
    setsToBind[setsToBindCount++] = result.set->vk.handle;
  }
  if (setsToBindCount > 0) {
    vkCmdBindDescriptorSets(cmd->vk.cmd, ri__vk_bind_point(bindPoint), self->vk.pipelineLayout, firstSetToBind,
                            setsToBindCount, setsToBind, 0, NULL);
  }
#else
  (void)self; (void)device; (void)cmd; (void)frameIndex; (void)bindings; (void)bindingCount;
  (void)bindPoint;
#endif
}

bool ri_program_bind_bindless_descriptor_set(struct RIProgram *self, struct RICmd *cmd,
                                             const struct RIBindlessDescriptorSet *bindless,
                                             uint32_t setIndex, enum RIBindPoint_e bindPoint) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Set 0 is the only argument-buffer set the Metal shaders declare.
    (void)bindPoint;
    if (!cmd || !bindless || setIndex != 0)
      return false;
    return RIMTL_ProgramBindBindless(self->mtl.state, cmd, bindless->mtl.state);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // The D3D12 bind records hasBeenBound on the set (Soma takes it non-const).
    return ri_program_bind_bindless_descriptor_set_d3d12(
        self, cmd, (struct RIBindlessDescriptorSet *)bindless, setIndex, bindPoint);
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!cmd || !bindless || setIndex >= RI_PROGRAM_DESCRIPTOR_SET_MAX ||
      !self->programDescriptors[setIndex].isExternal || bindless->vk.set == VK_NULL_HANDLE)
    return false;
  vkCmdBindDescriptorSets(cmd->vk.cmd, ri__vk_bind_point(bindPoint), self->vk.pipelineLayout, setIndex, 1,
                          &bindless->vk.set, 0, NULL);
  return true;
#else
  (void)self; (void)cmd; (void)bindless; (void)setIndex; (void)bindPoint;
  return false;
#endif
}

/* ------------------------------------------------------------------ */
/* Bindless descriptor set                                              */
/* ------------------------------------------------------------------ */

struct RIBindlessLayout ri_bindless_descriptor_set_layout(const struct RIBindlessDescriptorSet *set) {
  struct RIBindlessLayout result = {0};
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    result.vk = set->vk.layout;
#else
  (void)set;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    result.d3d12 = ri_bindless_descriptor_set_layout_d3d12(set);
#endif
  return result;
}

#if (DEVICE_IMPL_VULKAN)
struct RIBindlessDescriptorSet ri_bindless_descriptor_set_wrap_vk(VkDescriptorSetLayout layout,
                                                                  VkDescriptorSet set) {
  struct RIBindlessDescriptorSet result;
  memset(&result, 0, sizeof(result));
  result.vk.layout = layout;
  result.vk.set = set;
  result.vk.borrowed = 1;
  return result;
}
#endif

void ri_bindless_descriptor_set_initialize(struct RIBindlessDescriptorSet *self,
                                           struct RIDevice *device,
                                           const struct RIBindlessBinding *bindings,
                                           size_t bindingCount,
                                           const VkDescriptorPoolSize *poolSizes,
                                           size_t poolSizeCount) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)poolSizes;
    (void)poolSizeCount;
    memset(self, 0, sizeof(*self));
    struct RIMTLBindlessBinding *mtlBindings = (struct RIMTLBindlessBinding *)calloc(
        bindingCount ? bindingCount : 1, sizeof(*mtlBindings));
    for (size_t i = 0; i < bindingCount; ++i) {
      mtlBindings[i].binding = bindings[i].binding;
      mtlBindings[i].descriptorCount = bindings[i].descriptorCount;
      mtlBindings[i].descriptorType = (uint32_t)bindings[i].descriptorType;
    }
    self->mtl.state = RIMTL_BindlessCreate(device, mtlBindings, bindingCount);
    free(mtlBindings);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  memset(self, 0, sizeof(*self));
  VkDescriptorSetLayoutBinding *lbBindings =
      (VkDescriptorSetLayoutBinding *)calloc(bindingCount ? bindingCount : 1, sizeof(*lbBindings));
  VkDescriptorBindingFlags *lbFlags =
      (VkDescriptorBindingFlags *)calloc(bindingCount ? bindingCount : 1, sizeof(*lbFlags));
  for (size_t i = 0; i < bindingCount; ++i) {
    lbBindings[i].binding = bindings[i].binding;
    lbBindings[i].descriptorType = bindings[i].descriptorType;
    lbBindings[i].descriptorCount = bindings[i].descriptorCount;
    lbBindings[i].stageFlags = bindings[i].stageFlags;
    lbBindings[i].pImmutableSamplers = NULL;
    lbFlags[i] = bindings[i].flags;
  }

  VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
  flagsInfo.bindingCount = (uint32_t)bindingCount;
  flagsInfo.pBindingFlags = lbFlags;

  VkDescriptorSetLayoutCreateInfo layoutInfo = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layoutInfo.bindingCount = (uint32_t)bindingCount;
  layoutInfo.pBindings = lbBindings;
  layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
  layoutInfo.pNext = &flagsInfo;
  VK_WrapResult(
      vkCreateDescriptorSetLayout(device->vk.device, &layoutInfo, NULL, &self->vk.layout));
  free(lbBindings);
  free(lbFlags);

  VkDescriptorPoolCreateInfo poolInfo = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
  poolInfo.maxSets = 1;
  poolInfo.poolSizeCount = (uint32_t)poolSizeCount;
  poolInfo.pPoolSizes = poolSizes;
  VK_WrapResult(vkCreateDescriptorPool(device->vk.device, &poolInfo, NULL, &self->vk.pool));

  VkDescriptorSetAllocateInfo setAlloc = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  setAlloc.descriptorPool = self->vk.pool;
  setAlloc.descriptorSetCount = 1;
  setAlloc.pSetLayouts = &self->vk.layout;
  VK_WrapResult(vkAllocateDescriptorSets(device->vk.device, &setAlloc, &self->vk.set));
#else
  (void)self; (void)device; (void)bindings; (void)bindingCount; (void)poolSizes;
  (void)poolSizeCount;
#endif
}

void ri_bindless_descriptor_set_initialize_ranges(struct RIBindlessDescriptorSet *self,
                                                  struct RIDevice *device,
                                                  const struct RIBindlessRange *ranges,
                                                  size_t rangeCount) {
  const size_t slots = rangeCount ? rangeCount : 1;
  struct RIBindlessBinding *bindings = (struct RIBindlessBinding *)calloc(slots, sizeof(*bindings));
  VkDescriptorPoolSize *poolSizes = (VkDescriptorPoolSize *)calloc(slots, sizeof(*poolSizes));
  for (size_t i = 0; i < rangeCount; ++i) {
    bindings[i].binding = (uint32_t)i;
    bindings[i].descriptorType = ri_vk_BindlessDescriptorType(ranges[i].type);
    bindings[i].descriptorCount = ranges[i].count;
    bindings[i].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[i].flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    /* A pool may name the same type more than once; the counts add up. */
    poolSizes[i].type = bindings[i].descriptorType;
    poolSizes[i].descriptorCount = ranges[i].count;
  }
  ri_bindless_descriptor_set_initialize(self, device, bindings, rangeCount, poolSizes, rangeCount);
  free(bindings);
  free(poolSizes);
}

void ri_bindless_descriptor_set_destroy(struct RIBindlessDescriptorSet *self,
                                        struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (self->mtl.state) {
    RIMTL_BindlessDestroy(device, self->mtl.state);
    self->mtl.state = NULL;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_bindless_descriptor_set_destroy_d3d12(self, device);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (self->vk.borrowed) {
    memset(self, 0, sizeof(*self));
    return;
  }
  if (self->vk.pool != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(device->vk.device, self->vk.pool, NULL);
    self->vk.pool = VK_NULL_HANDLE;
    self->vk.set = VK_NULL_HANDLE;
  }
  if (self->vk.layout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device->vk.device, self->vk.layout, NULL);
    self->vk.layout = VK_NULL_HANDLE;
  }
#else
  (void)self; (void)device;
#endif
}

bool ri_bindless_descriptor_set_write_descriptors(struct RIBindlessDescriptorSet *self,
                                                  struct RIDevice *device,
                                                  const struct RIBindlessWriteBinding *writes,
                                                  size_t writeCount,
                                                  const struct RIDescriptorArenaFence *completionFence) {
  (void)completionFence;
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (writeCount == 0)
      return true;
    // Payloads must outlive vkUpdateDescriptorSets; both arrays are sized for the
    // worst case up front so the pointers stored below stay valid.
    VkWriteDescriptorSet *vkWrites =
        (VkWriteDescriptorSet *)calloc(writeCount, sizeof(*vkWrites));
    struct RIVkWritePayload *payloads =
        (struct RIVkWritePayload *)calloc(writeCount, sizeof(*payloads));
    // An empty descriptor RELEASES a slot, which on Vulkan is a no-op: the set
    // keeps no per-slot reference, and bindless array bindings are
    // PARTIALLY_BOUND, so an element no shader indexes is never read. Skipping
    // is required, not an optimization: an empty RIDescriptor's type is 0
    // (SAMPLED_IMAGE), and writing it would submit a null image view.
    uint32_t count = 0;
    for (size_t i = 0; i < writeCount; ++i) {
      const struct RIDescriptor *d = &writes[i].descriptor;
      if (ri_descriptor_is_empty(d))
        continue;
      VkWriteDescriptorSet *vkDesc = &vkWrites[count];
      vkDesc->dstSet = self->vk.set;
      vkDesc->dstBinding = writes[i].binding;
      vkDesc->dstArrayElement = writes[i].arrayElement;
      ri_vk_fill_write(vkDesc, &payloads[count], d);
      ++count;
    }
    if (count > 0)
      vkUpdateDescriptorSets(device->vk.device, count, vkWrites, 0, NULL);
    free(vkWrites);
    free(payloads);
    return true;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return ri_bindless_descriptor_set_write_descriptors_d3d12(self, device, writes, writeCount,
                                                              completionFence);
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    if (!self->mtl.state)
      return false;
    // Validate the whole batch first so a rejected write leaves the argument
    // buffer untouched, matching the D3D12 arm's all-or-nothing contract.
    for (size_t i = 0; i < writeCount; ++i)
      if (!RIMTL_BindlessWrite(device, self->mtl.state, writes[i].binding, writes[i].arrayElement,
                               &writes[i].descriptor, true)) {
        RI_Error("Graphics", false,
                 "ri_bindless_descriptor_set_write_descriptors (Metal): rejected write to "
                 "binding %u element %u",
                 writes[i].binding, writes[i].arrayElement);
        return false;
      }
    for (size_t i = 0; i < writeCount; ++i)
      RIMTL_BindlessWrite(device, self->mtl.state, writes[i].binding, writes[i].arrayElement,
                          &writes[i].descriptor, false);
    return true;
  }
#endif
  (void)self; (void)device; (void)writes; (void)writeCount;
  return false;
}

/* ------------------------------------------------------------------ */
/* Initialize / dispose                                                 */
/* ------------------------------------------------------------------ */

void ri_program_initialize(struct RIProgram *self, struct RIDevice *device,
                           const struct RIProgramModuleStage *stages, size_t stageCount,
                           const struct RIBindlessLayout *externalLayouts,
                           size_t externalLayoutCount, const char *debugName) {
  RI_Assert(device);
  self->device = device;
  snprintf(self->debugName, sizeof(self->debugName), "%s",
           debugName ? debugName : "<unnamed program>");

#if (DEVICE_IMPL_D3D12)
  // RIProgram's SPIR-V reflection and pipeline code are Vulkan-specific; never
  // pass a DXBC/DXIL container to SPIRV-Reflect.
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    ri_program_initialize_d3d12(self, device, stages, stageCount, externalLayouts,
                                externalLayoutCount, debugName);
    return;
  }
#endif

#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)externalLayouts; // Metal binds set 0 through the argument buffer
    (void)externalLayoutCount;
    struct RIMTLProgramStage mtlStages[RI_PROGRAM_STAGES_MAX];
    size_t mtlStageCount = 0;
    for (size_t s = 0; s < stageCount && mtlStageCount < RI_PROGRAM_STAGES_MAX; s++) {
      const struct RIProgramModuleStage *init = &stages[s];
      if (init->stage >= RI_PROGRAM_STAGES_MAX) {
        RI_Fatal("Graphics", "RIProgram: Metal shader stage index is out of range");
        return;
      }
      if (init->format != RI_SHADER_ARTIFACT_MSL || !init->artifact ||
          !init->artifact->reflection || !init->artifact->reflection->json) {
        RI_Fatal("Graphics", "RIProgram '%s': Metal programs need MSL artifacts with reflection",
                 self->debugName);
        return;
      }
      struct RIProgramShaderBinary *bin = &self->shaderBin[init->stage];
      free(bin->buf);
      bin->buf = (char *)malloc(init->size ? init->size : 1);
      memcpy(bin->buf, init->data, init->size);
      bin->size = init->size;
      ri_shader_reflection_release(bin->reflection);
      bin->reflection = ri_shader_reflection_retain(init->artifact->reflection);
      // A .metal holds every entry of its source file. Callers that leave the
      // default "main" get the file's sole entry for the requested stage.
      const char *entry = init->entryPoint && *init->entryPoint ? init->entryPoint : "main";
      const char *wantStage = ri_stageName(init->stage);
      const struct RIShaderArtifactMeta *meta = init->artifact->meta;
      if (meta && !ri_shader_artifact_meta_stage_for_entry(meta, entry)) {
        const struct RIShaderArtifactEntry *match = NULL;
        for (ptrdiff_t e = 0; e < arrlen(meta->entries); ++e) {
          const struct RIShaderArtifactEntry *candidate = &meta->entries[e];
          if (wantStage && candidate->stage && strcmp(candidate->stage, wantStage) == 0) {
            if (match)
              RI_Fatal("Graphics",
                       "RIProgram '%s': several '%s' entries in one MSL artifact; name the "
                       "entry point",
                       self->debugName, wantStage);
            match = candidate;
          }
        }
        if (match)
          entry = match->entry;
      }
      snprintf(bin->entryPoint, sizeof(bin->entryPoint), "%s", entry);
      struct RIMTLProgramStage *st = &mtlStages[mtlStageCount++];
      st->stage = init->stage;
      st->entryPoint = bin->entryPoint;
      st->source = bin->buf;
      st->sourceSize = bin->size;
      st->reflectionJson = bin->reflection->json;
      st->reflectionJsonSize = bin->reflection->jsonSize;
    }
    self->mtl.state = RIMTL_ProgramCreate(device, mtlStages, mtlStageCount, debugName);
    return;
  }
#endif

#if (DEVICE_IMPL_VULKAN)
  // Reaching here on a backend that is not Vulkan means no arm initializes the
  // program; name that here instead of failing anonymously at the first draw.
  if (!RIIsTargetSelected(RI_DEVICE_API_VK))
    RI_Fatal("Graphics", "RIProgram '%s': active backend %u has no initialize path",
             self->debugName, (unsigned)RIActiveBackendApi());

  // Layout bindings accumulated across stages, per set (stb_ds arrays, parallel).
  VkDescriptorSetLayoutBinding *layoutBindings[RI_PROGRAM_DESCRIPTOR_SET_MAX] = {NULL};
  VkDescriptorBindingFlags *layoutFlags[RI_PROGRAM_DESCRIPTOR_SET_MAX] = {NULL};
  VkDescriptorSetLayout setLayouts[RI_PROGRAM_DESCRIPTOR_SET_MAX] = {VK_NULL_HANDLE};
  VkPushConstantRange pushConstantRange = {0};

  for (size_t s = 0; s < stageCount; s++) {
    const struct RIProgramModuleStage *init = &stages[s];
    RI_Assert(init->stage < RI_PROGRAM_STAGES_MAX);
    const uint8_t format = init->format != RI_SHADER_ARTIFACT_UNKNOWN
                               ? init->format
                               : ri_detect_shader_format(init->data, init->size);
    if (format != RI_SHADER_ARTIFACT_SPIRV)
      RI_Fatal("Graphics", "RIProgram '%s': Vulkan program requires SPIR-V shader artifacts",
               self->debugName);

    struct RIProgramShaderBinary *bin = &self->shaderBin[init->stage];
    free(bin->buf);
    bin->buf = (char *)malloc(init->size);
    memcpy(bin->buf, init->data, init->size);
    bin->size = init->size;
    snprintf(bin->entryPoint, sizeof(bin->entryPoint), "%s",
             (init->entryPoint && *init->entryPoint) ? init->entryPoint : "main");

    const VkShaderStageFlags stageBit = ri_vk_stage_bit(init->stage);

    SpvReflectShaderModule module;
    memset(&module, 0, sizeof(module));
    SpvReflectResult result = spvReflectCreateShaderModule(init->size, init->data, &module);
    if (result != SPV_REFLECT_RESULT_SUCCESS) {
      RI_Fatal("Graphics", "RIProgram '%s': SPIR-V reflection failed for stage %u (%d)",
               self->debugName, (unsigned)init->stage, (int)result);
      continue;
    }

    {
      uint32_t pushConstantCount = 0;
      result = spvReflectEnumeratePushConstantBlocks(&module, &pushConstantCount, NULL);
      RI_Assert(result == SPV_REFLECT_RESULT_SUCCESS);
      if (pushConstantCount > 1) {
        RI_Fatal("Graphics",
                 "RIProgram '%s': stage %u declares %u push constant blocks; only 1 is "
                 "supported per stage",
                 self->debugName, (unsigned)init->stage, pushConstantCount);
      } else if (pushConstantCount == 1) {
        SpvReflectBlockVariable *blocks[1] = {NULL};
        result = spvReflectEnumeratePushConstantBlocks(&module, &pushConstantCount, blocks);
        RI_Assert(result == SPV_REFLECT_RESULT_SUCCESS);

        // One range shared by every stage that declares a block, sized to the largest.
        pushConstantRange.stageFlags |= stageBit;
        pushConstantRange.size = RI_MAX(pushConstantRange.size, blocks[0]->size);
        pushConstantRange.offset = 0;
        self->vk.pushConstant.shaderStageFlags |= stageBit;
        self->vk.pushConstant.size = RI_MAX(self->vk.pushConstant.size, blocks[0]->size);
        self->hasPushConstant = true;
      }
    }

    if (init->stage == RI_PROGRAM_STAGE_VERTEX) {
      for (uint32_t i = 0; i < module.input_variable_count; i++) {
        const uint32_t location = module.input_variables[i]->location;
        if (location >= RI_PROGRAM_MAX_VERTEX_ATTRIBUTES)
          continue; /* built-ins report location ~0 */
        self->vertex_input_mask |= (1u << location);
        self->vertex_input_format[location] = (uint32_t)module.input_variables[i]->format;
      }
    }

    uint32_t reflectionDescriptorCount = 0;
    result = spvReflectEnumerateDescriptorSets(&module, &reflectionDescriptorCount, NULL);
    RI_Assert(result == SPV_REFLECT_RESULT_SUCCESS);
    SpvReflectDescriptorSet **reflectionDescSets = (SpvReflectDescriptorSet **)calloc(
        reflectionDescriptorCount ? reflectionDescriptorCount : 1, sizeof(*reflectionDescSets));
    result = spvReflectEnumerateDescriptorSets(&module, &reflectionDescriptorCount,
                                               reflectionDescSets);
    RI_Assert(result == SPV_REFLECT_RESULT_SUCCESS);

    for (uint32_t i_set = 0; i_set < reflectionDescriptorCount; i_set++) {
      const SpvReflectDescriptorSet *spv_reflection = reflectionDescSets[i_set];
      const uint32_t setIndex = spv_reflection->set;
      if (setIndex >= RI_PROGRAM_DESCRIPTOR_SET_MAX) {
        RI_Fatal("Graphics", "RIProgram '%s': descriptor set %u exceeds the limit of %u",
                 self->debugName, setIndex, (unsigned)RI_PROGRAM_DESCRIPTOR_SET_MAX);
        continue;
      }
      struct RIProgramDescriptorSetSlot *program_desc = &self->programDescriptors[setIndex];
      program_desc->alloc.descriptor_alloc_handle = vkDescriptorSetAlloc;
      program_desc->alloc.framesInFlight = RI_NUMBER_FRAMES_FLIGHT;
      for (uint32_t i_binding = 0; i_binding < spv_reflection->binding_count; i_binding++) {
        const SpvReflectDescriptorBinding *reflectionBinding = spv_reflection->bindings[i_binding];
        RI_Assert(reflectionBinding->array.dims_count <= 1); // no multi-dim arrays
        const char *bindingName = reflectionBinding->name ? reflectionBinding->name : "";
        const struct DescriptorBindingID reflID = CreateDescriptorBindingID(bindingName);

        // The same resource seen from a second stage reuses its entry.
        struct RIProgramBindingReflection *reflc = NULL;
        for (ptrdiff_t r = 0; r < arrlen(self->bindingReflection); r++) {
          if (self->bindingReflection[r].hash == reflID.hash) {
            reflc = &self->bindingReflection[r];
            break;
          }
        }
        if (reflc == NULL) {
          struct RIProgramBindingReflection empty;
          memset(&empty, 0, sizeof(empty));
          arrput(self->bindingReflection, empty);
          reflc = &arrlast(self->bindingReflection);
        }

        const uint32_t bindingCount = RI_MAX(reflectionBinding->count, 1u);
        reflc->hash = reflID.hash;
        reflc->set = setIndex;
        reflc->baseRegisterIndex = (uint16_t)reflectionBinding->binding;
        reflc->isArray = reflectionBinding->count > 1;
        reflc->dimCount = bindingCount > 255 ? 255 : bindingCount;
#if !defined(NDEBUG)
        snprintf(reflc->debugName, sizeof(reflc->debugName), "%s",
                 *bindingName ? bindingName : "<unnamed>");
#endif

        ptrdiff_t layoutIndex = -1;
        for (ptrdiff_t i = 0; i < arrlen(layoutBindings[setIndex]); i++) {
          if (layoutBindings[setIndex][i].binding == reflectionBinding->binding)
            layoutIndex = i;
        }
        const bool isNewBinding = layoutIndex < 0;
        if (isNewBinding) {
          const VkDescriptorSetLayoutBinding emptyBinding = {0};
          const VkDescriptorBindingFlags emptyFlags = 0;
          arrput(layoutBindings[setIndex], emptyBinding);
          arrput(layoutFlags[setIndex], emptyFlags);
          layoutIndex = arrlen(layoutBindings[setIndex]) - 1;
        }
        VkDescriptorSetLayoutBinding *layoutBinding = &layoutBindings[setIndex][layoutIndex];
        VkDescriptorBindingFlags *bindingFlags = &layoutFlags[setIndex][layoutIndex];

        // Scene TLAS bindings can be absent before the first world build. A shader
        // guard prevents dynamic access, but PARTIALLY_BOUND is what makes an
        // unwritten, dynamically unused descriptor legal in Vulkan.
        if (reflc->isArray || reflectionBinding->descriptor_type ==
                                  SPV_REFLECT_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
          *bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        }

        layoutBinding->binding = reflectionBinding->binding;
        layoutBinding->descriptorCount = bindingCount;
        layoutBinding->stageFlags |= stageBit;

        // Pool sizing counts each binding once, however many stages declare it.
        const uint16_t poolCount = isNewBinding ? (uint16_t)bindingCount : 0;
        switch (reflectionBinding->descriptor_type) {
        case SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLER:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
          program_desc->samplerMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
          program_desc->textureMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
          program_desc->bufferMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          program_desc->storageTextureMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
          program_desc->storageBufferMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
          program_desc->constantBufferMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          program_desc->structuredBufferMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          program_desc->combinedImageSamplerMaxNum += poolCount;
          break;
        case SPV_REFLECT_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
          layoutBinding->descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
          program_desc->accelerationStructureMaxNum += poolCount;
          break;
        default:
          RI_Fatal("Graphics", "RIProgram '%s': unsupported descriptor type %d for '%s'",
                   self->debugName, (int)reflectionBinding->descriptor_type, bindingName);
          break;
        }
      }
    }

    // Everything needed has been folded into bindingReflection / vertex input
    // masks / the accumulated layout bindings; free the reflection tree.
    free(reflectionDescSets);
    spvReflectDestroyShaderModule(&module);
  }

  uint32_t numLayoutCount = 0;
  for (uint32_t setIndex = 0; setIndex < RI_PROGRAM_DESCRIPTOR_SET_MAX; setIndex++) {
    const VkDescriptorSetLayout external =
        setIndex < externalLayoutCount ? externalLayouts[setIndex].vk : VK_NULL_HANDLE;
    if (arrlen(layoutBindings[setIndex]) > 0 || external != VK_NULL_HANDLE)
      numLayoutCount = setIndex + 1;
  }

  for (uint32_t setIndex = 0; setIndex < numLayoutCount; setIndex++) {
    const VkDescriptorSetLayout external =
        setIndex < externalLayoutCount ? externalLayouts[setIndex].vk : VK_NULL_HANDLE;
    if (external != VK_NULL_HANDLE) {
      // Caller-owned layout. Use it directly; mark the slot external so
      // bind_descriptors skips alloc/write/bind for this set.
      setLayouts[setIndex] = external;
      self->programDescriptors[setIndex].isExternal = true;
    } else {
      // A gap in the set indices still needs a (binding-less) layout.
      VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
      bindingFlagsInfo.bindingCount = (uint32_t)arrlen(layoutFlags[setIndex]);
      bindingFlagsInfo.pBindingFlags = layoutFlags[setIndex];

      VkDescriptorSetLayoutCreateInfo createSetLayoutInfo = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      createSetLayoutInfo.bindingCount = (uint32_t)arrlen(layoutBindings[setIndex]);
      createSetLayoutInfo.pBindings = layoutBindings[setIndex];
      if (createSetLayoutInfo.bindingCount > 0)
        R_VK_ADD_STRUCT(&createSetLayoutInfo, &bindingFlagsInfo);

      VK_WrapResult(vkCreateDescriptorSetLayout(device->vk.device, &createSetLayoutInfo, NULL,
                                                &setLayouts[setIndex]));
    }
    self->programDescriptors[setIndex].vk.setLayout = setLayouts[setIndex];
  }

  VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pipelineLayoutCreateInfo.pSetLayouts = setLayouts;
  pipelineLayoutCreateInfo.setLayoutCount = numLayoutCount;
  if (pushConstantRange.stageFlags != 0) {
    pipelineLayoutCreateInfo.pushConstantRangeCount = 1;
    pipelineLayoutCreateInfo.pPushConstantRanges = &pushConstantRange;
  }
  VK_WrapResult(vkCreatePipelineLayout(device->vk.device, &pipelineLayoutCreateInfo, NULL,
                                       &self->vk.pipelineLayout));

  for (uint32_t setIndex = 0; setIndex < RI_PROGRAM_DESCRIPTOR_SET_MAX; setIndex++) {
    arrfree(layoutBindings[setIndex]);
    arrfree(layoutFlags[setIndex]);
  }

  // Tag the pipeline layout + owned set layouts so the validation layer reports
  // the owning program by name when it flags a leak at vkDestroyDevice.
  if (debugName && vkSetDebugUtilsObjectNameEXT) {
    char nameBuf[128];
    snprintf(nameBuf, sizeof(nameBuf), "%s.pipelineLayout", debugName);
    VkDebugUtilsObjectNameInfoEXT nameInfo = {VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
                                              NULL, VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                                              (uint64_t)self->vk.pipelineLayout, nameBuf};
    vkSetDebugUtilsObjectNameEXT(device->vk.device, &nameInfo);
    for (uint32_t setIndex = 0; setIndex < numLayoutCount; setIndex++) {
      if (self->programDescriptors[setIndex].isExternal ||
          setLayouts[setIndex] == VK_NULL_HANDLE)
        continue;
      snprintf(nameBuf, sizeof(nameBuf), "%s.setLayout[%u]", debugName, setIndex);
      VkDebugUtilsObjectNameInfoEXT setInfo = {
          VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, NULL,
          VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, (uint64_t)setLayouts[setIndex], nameBuf};
      vkSetDebugUtilsObjectNameEXT(device->vk.device, &setInfo);
    }
  }
#else
  (void)stages; (void)stageCount; (void)externalLayouts; (void)externalLayoutCount;
#endif // DEVICE_IMPL_VULKAN
}

void ri_program_dispose(struct RIProgram *self, struct RIDevice *device) {
  RI_Assert(device);
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // Also releases what the tail of this function does (shader bytes, reflection).
    ri_program_dispose_d3d12(self, device);
    return;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ProgramDestroy(device, self->mtl.state);
    self->mtl.state = NULL;
    for (size_t i = 0; i < RI_PROGRAM_STAGES_MAX; i++) {
      free(self->shaderBin[i].buf);
      ri_shader_reflection_release(self->shaderBin[i].reflection);
      memset(&self->shaderBin[i], 0, sizeof(self->shaderBin[i]));
    }
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  for (ptrdiff_t i = 0; i < hmlen(self->pipeline); i++) {
    if (self->pipeline[i].value.vk.handle != VK_NULL_HANDLE)
      vkDestroyPipeline(device->vk.device, self->pipeline[i].value.vk.handle, NULL);
  }
  hmfree(self->pipeline);
  self->pipeline = NULL;
  for (ptrdiff_t i = 0; i < hmlen(self->rtPipeline); i++) {
    struct RIProgramRTPipelineSlot *slot = &self->rtPipeline[i].value;
    if (slot->vk.handle != VK_NULL_HANDLE)
      vkDestroyPipeline(device->vk.device, slot->vk.handle, NULL);
    if (slot->vk.sbtBuffer != VK_NULL_HANDLE)
      vmaDestroyBuffer(device->vk.vmaAllocator, slot->vk.sbtBuffer, slot->vk.sbtAlloc);
  }
  hmfree(self->rtPipeline);
  self->rtPipeline = NULL;
  for (size_t i = 0; i < RI_PROGRAM_DESCRIPTOR_SET_MAX; i++) {
    struct RIProgramDescriptorSetSlot *slot = &self->programDescriptors[i];
    freeDescriptorSetAlloc(device, &slot->alloc);
    if (!slot->isExternal && slot->vk.setLayout != VK_NULL_HANDLE)
      vkDestroyDescriptorSetLayout(device->vk.device, slot->vk.setLayout, NULL);
    memset(slot, 0, sizeof(*slot));
  }
  if (self->vk.pipelineLayout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device->vk.device, self->vk.pipelineLayout, NULL);
    self->vk.pipelineLayout = VK_NULL_HANDLE;
  }
  self->vk.pushConstant.shaderStageFlags = 0;
  self->vk.pushConstant.size = 0;
#endif
  for (size_t i = 0; i < RI_PROGRAM_STAGES_MAX; i++) {
    free(self->shaderBin[i].buf);
    memset(&self->shaderBin[i], 0, sizeof(self->shaderBin[i]));
  }
  arrfree(self->bindingReflection);
  self->bindingReflection = NULL;
  self->vertex_input_mask = 0;
  self->hasPushConstant = false;
  self->device = NULL;
}
