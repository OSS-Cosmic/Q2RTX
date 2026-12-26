// D3D12 pipelines of RIProgram (Soma: RID3D12Program.cpp): graphics and compute
// PSOs, DXR state objects with their shader binding table, and DispatchRays.
// Soma's private RIProgram methods are the functions declared in
// ri_d3d12_program_internal.h; ri_program.c dispatches to them.
#include "ri_command.h"
#include "ri_d3d12.h"
#include "ri_d3d12_program_internal.h"
#include "ri_device.h"
#include "ri_platform.h"
#include "ri_program.h"
#include "ri_shader_reflection.h"
#include "ri_stb_ds.h"

#include <stdio.h>
#include <string.h>

#if DEVICE_IMPL_D3D12

// D3D12 names objects and DXR exports in wide characters while RI carries them
// as ASCII. Every name involved is an identifier or a debug label, so the
// widening is a straight per-character copy; it truncates at `capacity - 1`.
static void ri_d3d12_widen(const char *text, wchar_t *out, size_t capacity) {
  const size_t n = text ? strlen(text) : 0;
  size_t i = 0;
  for (; i < n && i + 1 < capacity; ++i)
    out[i] = (wchar_t)(unsigned char)text[i];
  out[i] = L'\0';
}

static bool ri_d3d12_isSystemSemantic(const char *semanticName) {
  return strncmp(semanticName, "SV_", 3) == 0;
}

// Creates the PSO, names it, and caches it under `cacheKey`.
static void ri_program_create_d3d12_graphics_pipeline(struct RIProgram *self,
                                                      struct RIDevice *device, hash_t cacheKey,
                                                      const char *debugName,
                                                      D3D12_GRAPHICS_PIPELINE_STATE_DESC *desc,
                                                      struct RIProgramPipelineSlot *slot) {
  const HRESULT psoResult = ID3D12Device_CreateGraphicsPipelineState(
      device->d3d12.device, desc, &IID_ID3D12PipelineState, (void **)&slot->d3d12.handle);
  if (!D3D12_WrapResult(psoResult)) {
    // The debug layer reports the field that D3D12 rejected.  Drain it
    // before the fatal error aborts so a scene-specific PSO failure is
    // actionable even when the callback interface is unavailable.
    RID3D12_DrainDeviceMessages(device);
    // A device lost earlier fails every PSO creation; report the loss
    // rather than blaming this pipeline's description.
    RID3D12_CheckDeviceRemoved(device, debugName ? debugName : "CreateGraphicsPipelineState");
    // The render-target formats and the input layout are the two parts D3D12
    // rejects most often and the two the caller cannot infer from the counts
    // alone, so spell them out: a mismatch against the shader signatures is
    // otherwise invisible without the debug layer.
    char rtvFormats[128];
    char layout[1024];
    size_t used = 0;
    rtvFormats[0] = '\0';
    for (UINT i = 0; i < desc->NumRenderTargets && used < sizeof(rtvFormats); ++i) {
      const int n = snprintf(rtvFormats + used, sizeof(rtvFormats) - used, "%s%u", i ? " " : "",
                             (unsigned)desc->RTVFormats[i]);
      if (n < 0)
        break;
      used += (size_t)n;
    }
    used = 0;
    layout[0] = '\0';
    for (UINT i = 0; i < desc->InputLayout.NumElements && used < sizeof(layout); ++i) {
      const D3D12_INPUT_ELEMENT_DESC *e = &desc->InputLayout.pInputElementDescs[i];
      const int n = snprintf(layout + used, sizeof(layout) - used, "%s%s%u@slot%u", i ? " " : "",
                             e->SemanticName ? e->SemanticName : "<null>",
                             (unsigned)e->SemanticIndex, (unsigned)e->InputSlot);
      if (n < 0)
        break;
      used += (size_t)n;
    }
    RI_Fatal("Graphics",
             "RIProgram: CreateGraphicsPipelineState failed for '%s' "
             "(HRESULT 0x%08lX, RTs=%u [%s], DSV=%u, samples=%u, "
             "topology=%u, inputs=%u [%s])\n"
             "RI D3D12: rerun with the D3D12 debug layer enabled for the "
             "message naming the rejected field",
             debugName ? debugName : "<unnamed>", (unsigned long)psoResult,
             (unsigned)desc->NumRenderTargets, rtvFormats, (unsigned)desc->DSVFormat,
             (unsigned)desc->SampleDesc.Count, (unsigned)desc->PrimitiveTopologyType,
             (unsigned)desc->InputLayout.NumElements, layout);
  }
  if (debugName && slot->d3d12.handle) {
    wchar_t name[256];
    ri_d3d12_widen(debugName, name, ARRAY_COUNT(name));
    ID3D12PipelineState_SetName(slot->d3d12.handle, name);
  }
  hmput(self->pipeline, cacheKey, *slot);
}

// Binds the cached slot along with the root signature, vertex strides,
// primitive topology and stencil reference.
static void ri_program_apply_d3d12_graphics_pipeline(struct RIProgram *self, struct RICmd *cmd,
                                                     const struct RIProgramPipelineSlot *slot,
                                                     const char *debugName) {
  ID3D12GraphicsCommandList_SetPipelineState(cmd->d3d12.cmdList, slot->d3d12.handle);
  RID3D12_SetGraphicsRootSignature(cmd, self->d3d12.rootSignature);
  RID3D12_NoteBoundProgramRootArgs(cmd, false, self->d3d12.rootArgumentMask, debugName);
  cmd->d3d12.vertexBindingCount = slot->d3d12.vertexBindingCount;
  memcpy(cmd->d3d12.vertexBindingStrides, slot->d3d12.vertexBindingStrides,
         sizeof(cmd->d3d12.vertexBindingStrides));
  self->d3d12VertexBindingCount = slot->d3d12.vertexBindingCount;
  memcpy(self->d3d12VertexBindingStrides, slot->d3d12.vertexBindingStrides,
         sizeof(slot->d3d12.vertexBindingStrides));
  RID3D12_RebindCachedVertexBuffers(cmd);
  cmd->d3d12.computePipelineBound = false;
  ID3D12GraphicsCommandList_IASetPrimitiveTopology(cmd->d3d12.cmdList,
                                                   (D3D12_PRIMITIVE_TOPOLOGY)slot->d3d12.topology);
  // Not PSO state in D3D12; set unconditionally so a pipeline that does not
  // use stencil resets the reference a previous one left behind.
  ID3D12GraphicsCommandList_OMSetStencilRef(cmd->d3d12.cmdList, slot->d3d12.stencilRef);
}

void ri_program_bind_d3d12_pipeline(struct RIProgram *self, struct RIDevice *device,
                                    struct RICmd *cmd, hash_t pipelineHash, const char *debugName,
                                    const struct RIGraphicsPipelineDesc *pipelineDesc) {
  if (!device || !cmd || !cmd->d3d12.cmdList) {
    RI_Fatal("Graphics", "RIProgram: invalid D3D12 graphics pipeline bind arguments");
    return;
  }
  if (!self->d3d12.rootSignature)
    RI_Fatal("Graphics", "RIProgram: D3D12 graphics pipeline has no initialized root signature");

  const struct RIRenderTargetDesc *rt = &pipelineDesc->renderTarget;
  if (rt->colorCount > RI_MAX_COLOR_ATTACHMENTS) {
    RI_Fatal("Graphics", "RIProgram: too many color attachments for D3D12 PSO");
    return;
  }
  if (pipelineDesc->blendCount != rt->colorCount)
    RI_Fatal("Graphics",
             "RIProgram: blend attachment count (%u) does not match "
             "render-target count (%u)",
             pipelineDesc->blendCount, rt->colorCount);

  // The caller-supplied hash is only a variant tag; ri_program_bind_pipeline has
  // already folded the whole pipeline state into it via
  // RIHashGraphicsPipelineDesc, so it identifies this PSO on its own. The
  // shader bytes deliberately stay out of the key: `pipeline` is a per-program
  // member map that dispose() clears, so a reload cannot leave a stale PSO
  // behind for a rebuilt program to find, and folding half a megabyte of DXIL
  // and reflection JSON in here would run once per draw.
  const hash_t cacheKey = pipelineHash;
  ptrdiff_t it = hmgeti(self->pipeline, cacheKey);
  if (it < 0) {
    const struct RIProgramShaderBinary *vs = &self->shaderBin[RI_PROGRAM_STAGE_VERTEX];
    const struct RIProgramShaderBinary *ps = &self->shaderBin[RI_PROGRAM_STAGE_FRAGMENT];
    if (vs->size == 0 || ps->size == 0) {
      RI_Fatal("Graphics", "RIProgram: D3D12 graphics PSO requires vertex and fragment DXIL");
      return;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc;
    struct RIProgramPipelineSlot slot;
    memset(&desc, 0, sizeof(desc));
    memset(&slot, 0, sizeof(slot));
    desc.pRootSignature = self->d3d12.rootSignature;
    desc.VS.pShaderBytecode = vs->buf;
    desc.VS.BytecodeLength = vs->size;
    desc.PS.pShaderBytecode = ps->buf;
    desc.PS.BytecodeLength = ps->size;
    desc.PrimitiveTopologyType = ri_d3d12_RITopologyTypeToD3D12(pipelineDesc->topology);
    slot.d3d12.topology = ri_d3d12_RITopologyToD3D12(pipelineDesc->topology);
    slot.d3d12.stencilRef = pipelineDesc->depthStencil.stencilReference;

    // Input layout. D3D12 identifies vertex inputs by HLSL semantic, so each
    // RI attribute location is resolved through the vertex shader's
    // reflection.
    D3D12_INPUT_ELEMENT_DESC inputs[RI_MAX_VERTEX_ATTRIBUTES];
    memset(inputs, 0, sizeof(inputs));
    {
      const struct RIVertexInputDesc *in = &pipelineDesc->vertexInput;
      if (in->bindingCount > RI_MAX_VERTEX_BINDINGS ||
          in->attributeCount > RI_MAX_VERTEX_ATTRIBUTES) {
        RI_Fatal("Graphics", "RIProgram: D3D12 vertex input exceeds RI capacity");
        return;
      }
      for (uint32_t b = 0; b < in->bindingCount; ++b) {
        const struct RIVertexBindingDesc *binding = &in->bindings[b];
        if (binding->binding >= RI_PROGRAM_MAX_VERTEX_ATTRIBUTES) {
          RI_Fatal("Graphics", "RIProgram: D3D12 vertex binding index is out of range");
          return;
        }
        slot.d3d12.vertexBindingStrides[binding->binding] = binding->stride;
        slot.d3d12.vertexBindingCount =
            RI_MAX(slot.d3d12.vertexBindingCount, binding->binding + 1);
      }
      for (uint32_t i = 0; i < in->attributeCount; ++i) {
        const struct RIVertexAttributeDesc *a = &in->attributes[i];
        const struct RIVertexBindingDesc *binding = NULL;
        for (uint32_t b = 0; b < in->bindingCount; ++b)
          if (in->bindings[b].binding == a->binding)
            binding = &in->bindings[b];
        if (!binding) {
          RI_Fatal("Graphics", "RIProgram: D3D12 vertex attribute references missing binding");
          return;
        }
        if (!vs->reflection) {
          RI_Fatal("Graphics", "RIProgram: D3D12 vertex shader has no reflection metadata");
          return;
        }
        const struct RIShaderVertexInputReflection *semantic = NULL;
        for (ptrdiff_t v = 0; v < arrlen(vs->reflection->vertexInputs) && !semantic; ++v)
          if (vs->reflection->vertexInputs[v].location == a->location)
            semantic = &vs->reflection->vertexInputs[v];
        if (!semantic || !semantic->semanticName[0] ||
            ri_d3d12_isSystemSemantic(semantic->semanticName)) {
          RI_Fatal("Graphics",
                   "RIProgram: D3D12 vertex attribute location %u has no "
                   "reflected user semantic",
                   a->location);
          return;
        }
        const DXGI_FORMAT format = RIFormatToD3D12(a->format);
        if (format == DXGI_FORMAT_UNKNOWN)
          RI_Fatal("Graphics", "RIProgram: unsupported RI vertex format %u for D3D12",
                   (unsigned)a->format);
        const bool perInstance = binding->inputRate == RI_VERTEX_INPUT_RATE_INSTANCE;
        D3D12_INPUT_ELEMENT_DESC *out = &inputs[i];
        out->SemanticName = semantic->semanticName;
        out->SemanticIndex = semantic->semanticIndex;
        out->Format = format;
        out->InputSlot = a->binding;
        out->AlignedByteOffset = a->offset;
        out->InputSlotClass = ri_d3d12_RIVertexInputRateToD3D12(binding->inputRate);
        out->InstanceDataStepRate = perInstance ? 1 : 0;
      }
      // D3D12 requires an input-layout element for every entry in the vertex
      // shader's input signature, including one the shader never reads
      // (ReadWriteMask == 0) -- DXC keeps such an input in the signature where
      // Slang's SPIR-V backend prunes it, so a layout that satisfies Vulkan can
      // be short here. Unchecked, that surfaces only as a bare E_INVALIDARG
      // from CreateGraphicsPipelineState; name the missing semantic instead.
      if (vs->reflection) {
        for (ptrdiff_t v = 0; v < arrlen(vs->reflection->vertexInputs); ++v) {
          const struct RIShaderVertexInputReflection *input = &vs->reflection->vertexInputs[v];
          if (!input->semanticName[0] || ri_d3d12_isSystemSemantic(input->semanticName))
            continue;
          bool covered = false;
          for (uint32_t i = 0; i < in->attributeCount && !covered; ++i)
            covered = in->attributes[i].location == input->location;
          if (!covered)
            RI_Fatal("Graphics",
                     "RIProgram: D3D12 input layout for '%s' omits vertex "
                     "shader input '%s%u' (location %u); D3D12 requires an "
                     "element for every input-signature entry, including one "
                     "the shader never reads",
                     debugName ? debugName : "<unnamed>", input->semanticName,
                     input->semanticIndex, input->location);
        }
      }
      desc.InputLayout.pInputElementDescs = in->attributeCount ? inputs : NULL;
      desc.InputLayout.NumElements = (UINT)in->attributeCount;
    }

    const struct RIRasterizationDesc *r = &pipelineDesc->raster;
    desc.RasterizerState.FillMode = ri_d3d12_RIPolygonModeToD3D12(r->polygonMode);
    desc.RasterizerState.CullMode = ri_d3d12_RICullModeToD3D12(r->cullMode);
    desc.RasterizerState.FrontCounterClockwise = r->frontFace == RI_FRONT_FACE_COUNTER_CLOCKWISE;
    desc.RasterizerState.DepthBias = r->depthBiasEnable ? (INT)r->depthBiasConstant : 0;
    desc.RasterizerState.DepthBiasClamp = r->depthBiasClamp;
    desc.RasterizerState.SlopeScaledDepthBias = r->depthBiasSlope;
    desc.RasterizerState.DepthClipEnable = !r->depthClamp;
    desc.RasterizerState.AntialiasedLineEnable = FALSE;

    const uint32_t sampleCount = pipelineDesc->sampleCount ? pipelineDesc->sampleCount : 1u;
    if ((sampleCount & (sampleCount - 1)) || sampleCount > 16)
      RI_Fatal("Graphics", "RIProgram: unsupported sample count %u for D3D12", sampleCount);
    desc.RasterizerState.MultisampleEnable = sampleCount != 1;
    desc.SampleDesc.Count = sampleCount;
    desc.SampleMask = 0xffffffffu;

    desc.BlendState.AlphaToCoverageEnable = pipelineDesc->alphaToCoverage;
    desc.BlendState.IndependentBlendEnable = pipelineDesc->blendCount > 1;
    for (uint32_t i = 0; i < pipelineDesc->blendCount; ++i) {
      const struct RIBlendAttachmentDesc *a = &pipelineDesc->blend[i];
      D3D12_RENDER_TARGET_BLEND_DESC *o = &desc.BlendState.RenderTarget[i];
      o->BlendEnable = a->blendEnable;
      o->SrcBlend = ri_d3d12_RIBlendFactorToD3D12(a->srcColor);
      o->DestBlend = ri_d3d12_RIBlendFactorToD3D12(a->dstColor);
      o->BlendOp = ri_d3d12_RIBlendOpToD3D12(a->colorOp);
      o->SrcBlendAlpha = ri_d3d12_RIBlendFactorToD3D12Alpha(a->srcAlpha);
      o->DestBlendAlpha = ri_d3d12_RIBlendFactorToD3D12Alpha(a->dstAlpha);
      o->BlendOpAlpha = ri_d3d12_RIBlendOpToD3D12(a->alphaOp);
      o->RenderTargetWriteMask = ri_d3d12_RIColorWriteMaskToD3D12(a->writeMask);
    }

    desc.NumRenderTargets = rt->colorCount;
    for (uint32_t i = 0; i < rt->colorCount; ++i) {
      desc.RTVFormats[i] = RIFormatToD3D12(rt->colorFormats[i]);
      if (desc.RTVFormats[i] == DXGI_FORMAT_UNKNOWN)
        RI_Fatal("Graphics", "RIProgram: unsupported D3D12 render-target format %u",
                 (unsigned)rt->colorFormats[i]);
    }
    // D3D12 has one DSV format for both aspects; a depth format wins when
    // present.
    const enum RI_Format_e dsFormat =
        rt->depthFormat != RI_FORMAT_UNKNOWN ? rt->depthFormat : rt->stencilFormat;
    desc.DSVFormat = dsFormat == RI_FORMAT_UNKNOWN ? DXGI_FORMAT_UNKNOWN : RIFormatToD3D12(dsFormat);
    if (dsFormat != RI_FORMAT_UNKNOWN && desc.DSVFormat == DXGI_FORMAT_UNKNOWN)
      RI_Fatal("Graphics", "RIProgram: unsupported D3D12 depth/stencil format %u",
               (unsigned)dsFormat);

    const struct RIDepthStencilDesc *d = &pipelineDesc->depthStencil;
    desc.DepthStencilState.DepthEnable = d->depthTest;
    desc.DepthStencilState.DepthWriteMask =
        d->depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    desc.DepthStencilState.DepthFunc = ri_d3d12_RICompareFuncToD3D12(d->depthCompare);
    desc.DepthStencilState.StencilEnable = d->stencilTest;
    // D3D12 has a single read/write mask pair shared by both faces; the front
    // face supplies it.
    desc.DepthStencilState.StencilReadMask = (UINT8)d->front.compareMask;
    desc.DepthStencilState.StencilWriteMask = (UINT8)d->front.writeMask;
    desc.DepthStencilState.FrontFace.StencilFailOp = ri_d3d12_RIStencilOpToD3D12(d->front.failOp);
    desc.DepthStencilState.FrontFace.StencilDepthFailOp =
        ri_d3d12_RIStencilOpToD3D12(d->front.depthFailOp);
    desc.DepthStencilState.FrontFace.StencilPassOp = ri_d3d12_RIStencilOpToD3D12(d->front.passOp);
    desc.DepthStencilState.FrontFace.StencilFunc =
        ri_d3d12_RICompareFuncToD3D12(d->front.compareFunc);
    desc.DepthStencilState.BackFace.StencilFailOp = ri_d3d12_RIStencilOpToD3D12(d->back.failOp);
    desc.DepthStencilState.BackFace.StencilDepthFailOp =
        ri_d3d12_RIStencilOpToD3D12(d->back.depthFailOp);
    desc.DepthStencilState.BackFace.StencilPassOp = ri_d3d12_RIStencilOpToD3D12(d->back.passOp);
    desc.DepthStencilState.BackFace.StencilFunc =
        ri_d3d12_RICompareFuncToD3D12(d->back.compareFunc);

    ri_program_create_d3d12_graphics_pipeline(self, device, cacheKey, debugName, &desc, &slot);
    it = hmgeti(self->pipeline, cacheKey);
    if (it < 0)
      return;
  }
  ri_program_apply_d3d12_graphics_pipeline(self, cmd, &self->pipeline[it].value, debugName);
}

void ri_program_bind_d3d12_compute_pipeline(struct RIProgram *self, struct RIDevice *device,
                                            struct RICmd *cmd, hash_t pipelineHash,
                                            const char *debugName) {
  if (!device || !cmd || !cmd->d3d12.cmdList || !self->d3d12.rootSignature) {
    RI_Fatal("Graphics", "RIProgram: invalid D3D12 compute pipeline bind state");
    return;
  }
  // The shader size is folded in purely as a domain tag, so a compute key
  // cannot collide with a graphics one in this program's shared pipeline map.
  // The DXIL itself stays out for the same reason as the graphics path: the
  // map is per-program and dispose() clears it.
  const hash_t cacheKey = hash_u64(pipelineHash, self->shaderBin[RI_PROGRAM_STAGE_COMPUTE].size);
  ptrdiff_t it = hmgeti(self->pipeline, cacheKey);
  if (it < 0) {
    const struct RIProgramShaderBinary *cs = &self->shaderBin[RI_PROGRAM_STAGE_COMPUTE];
    if (cs->size == 0) {
      RI_Fatal("Graphics", "RIProgram: D3D12 compute PSO requires DXIL");
      return;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.pRootSignature = self->d3d12.rootSignature;
    desc.CS.pShaderBytecode = cs->buf;
    desc.CS.BytecodeLength = cs->size;
    struct RIProgramPipelineSlot slot;
    memset(&slot, 0, sizeof(slot));
    if (!D3D12_WrapResult(ID3D12Device_CreateComputePipelineState(
            device->d3d12.device, &desc, &IID_ID3D12PipelineState,
            (void **)&slot.d3d12.handle))) {
      RID3D12_DrainDeviceMessages(device);
      RID3D12_CheckDeviceRemoved(device, debugName ? debugName : "CreateComputePipelineState");
      RI_Fatal("Graphics", "RIProgram: CreateComputePipelineState failed for '%s'",
               debugName ? debugName : "<unnamed>");
      return;
    }
    if (debugName && slot.d3d12.handle) {
      wchar_t name[256];
      ri_d3d12_widen(debugName, name, ARRAY_COUNT(name));
      ID3D12PipelineState_SetName(slot.d3d12.handle, name);
    }
    hmput(self->pipeline, cacheKey, slot);
    it = hmgeti(self->pipeline, cacheKey);
  }
  ID3D12GraphicsCommandList_SetPipelineState(cmd->d3d12.cmdList,
                                             self->pipeline[it].value.d3d12.handle);
  RID3D12_SetComputeRootSignature(cmd, self->d3d12.rootSignature);
  RID3D12_NoteBoundProgramRootArgs(cmd, true, self->d3d12.rootArgumentMask, debugName);
  cmd->d3d12.computePipelineBound = true;
}

// The ray-tracing stages a state object can carry, in SBT region order:
// raygen, then miss, then the three that make up the hit group, then
// callable. Parallel to the populated shaderBin[] slots, and to the Vulkan
// path's stage table in ri_program.c.
static const uint8_t kRtStages[] = {
    RI_PROGRAM_STAGE_RAYGEN,       RI_PROGRAM_STAGE_MISS,    RI_PROGRAM_STAGE_CLOSEST_HIT,
    RI_PROGRAM_STAGE_ANY_HIT,      RI_PROGRAM_STAGE_INTERSECTION, RI_PROGRAM_STAGE_CALLABLE,
};
#define kRtStageCount (sizeof(kRtStages) / sizeof(kRtStages[0]))

// Index into kRtStages, named so the group assembly below reads as intent
// rather than as subscripts.
enum RtStageIndex {
  kRtRaygen = 0,
  kRtMiss = 1,
  kRtClosestHit = 2,
  kRtAnyHit = 3,
  kRtIntersection = 4,
  kRtCallable = 5,
};

// The hit group needs a name of its own to be referenced from the SBT. It
// must not collide with a shader export, and a Slang identifier cannot
// contain '.', so this cannot clash with an entry point.
static const wchar_t kRtHitGroupName[] = L"ri.hitGroup";
// Second, procedural hit group (closest-hit + intersection) at hit index 1;
// present only when the program has an intersection shader. Mirrors the
// Vulkan group layout in ri_program.c.
static const wchar_t kRtProceduralHitGroupName[] = L"ri.hitGroupProcedural";

static uint64_t ri_d3d12_alignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

// Writes one SBT record at `*regionOffset` and advances past its region.
static void ri_d3d12_writeSbtRecord(uint8_t *mapped, uint64_t *regionOffset,
                                    const void *identifier, uint64_t regionSize) {
  if (identifier)
    memcpy(mapped + *regionOffset, identifier, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
  *regionOffset += regionSize;
}

// Fills `slot` with a fresh state object plus its shader binding table.
static void ri_program_create_d3d12_ray_tracing_pipeline(
    struct RIProgram *self, struct RIDevice *device, const char *debugName,
    const struct RIRayTracingPipelineDesc *desc, struct RIProgramRTPipelineSlot *slot) {
  // Every ray-tracing stage of a Slang source compiles to one lib_6_8 DXIL
  // library, and initialize() copies that same library into each stage's
  // shaderBin. Emitting one library subobject per distinct blob therefore
  // normally yields exactly one, with all the entry points as its exports --
  // but the grouping is done by content rather than assumed, so a program
  // assembled from separate libraries still builds.
  wchar_t exportNames[kRtStageCount][RI_PROGRAM_ENTRY_POINT_LEN];
  D3D12_EXPORT_DESC exportDescs[kRtStageCount];
  D3D12_DXIL_LIBRARY_DESC libraries[kRtStageCount];
  // Which library each stage's exports landed in, and how many exports that
  // library has so far. Exports for one library must be contiguous, so they
  // are gathered per library first and flattened afterwards.
  uint32_t exportsPerLibrary[kRtStageCount];
  uint32_t libraryOfStage[kRtStageCount];
  int32_t stagePresent[kRtStageCount];
  uint32_t libraryCount = 0;
  memset(exportNames, 0, sizeof(exportNames));
  memset(exportDescs, 0, sizeof(exportDescs));
  memset(libraries, 0, sizeof(libraries));
  memset(exportsPerLibrary, 0, sizeof(exportsPerLibrary));
  memset(libraryOfStage, 0, sizeof(libraryOfStage));
  for (size_t i = 0; i < kRtStageCount; ++i)
    stagePresent[i] = -1;

  for (size_t i = 0; i < kRtStageCount; ++i) {
    const struct RIProgramShaderBinary *bin = &self->shaderBin[kRtStages[i]];
    if (bin->size == 0)
      continue;
    uint32_t library = UINT32_MAX;
    for (uint32_t existing = 0; existing < libraryCount; ++existing) {
      const D3D12_SHADER_BYTECODE *blob = &libraries[existing].DXILLibrary;
      if (blob->BytecodeLength == bin->size &&
          memcmp(blob->pShaderBytecode, bin->buf, bin->size) == 0) {
        library = existing;
        break;
      }
    }
    if (library == UINT32_MAX) {
      library = libraryCount++;
      libraries[library].DXILLibrary.pShaderBytecode = bin->buf;
      libraries[library].DXILLibrary.BytecodeLength = bin->size;
    }
    ri_d3d12_widen(bin->entryPoint, exportNames[i], RI_PROGRAM_ENTRY_POINT_LEN);
    if (exportNames[i][0] == L'\0')
      RI_Fatal("Graphics",
               "RIProgram: D3D12 ray-tracing stage of '%s' has no entry "
               "point name to export",
               debugName ? debugName : "<unnamed>");
    libraryOfStage[i] = library;
    exportsPerLibrary[library]++;
    stagePresent[i] = (int32_t)i;
  }
  if (stagePresent[kRtRaygen] < 0) {
    RI_Fatal("Graphics", "RIProgram: D3D12 ray-tracing pipeline '%s' requires a raygen shader",
             debugName ? debugName : "<unnamed>");
    return;
  }

  // Flatten the exports so each library points at a contiguous run.
  uint32_t exportCursor = 0;
  for (uint32_t library = 0; library < libraryCount; ++library) {
    const uint32_t first = exportCursor;
    for (size_t i = 0; i < kRtStageCount; ++i) {
      if (stagePresent[i] < 0 || libraryOfStage[i] != library)
        continue;
      exportDescs[exportCursor].Name = exportNames[i];
      // No renaming and no flags: the export keeps the entry point's own name,
      // which is what the SBT lookups below ask for.
      exportDescs[exportCursor].ExportToRename = NULL;
      exportDescs[exportCursor].Flags = D3D12_EXPORT_FLAG_NONE;
      exportCursor++;
    }
    libraries[library].NumExports = exportsPerLibrary[library];
    libraries[library].pExports = &exportDescs[first];
  }

  // Hit index 0: the triangles group (closest-hit + any-hit). Hit index 1,
  // only with an intersection shader: a procedural group sharing the same
  // closest-hit (it dispatches on HitKind()) -- AABB instances select it with
  // InstanceContributionToHitGroupIndex = 1.
  D3D12_HIT_GROUP_DESC hitGroup;
  memset(&hitGroup, 0, sizeof(hitGroup));
  const bool hasHitGroup = stagePresent[kRtClosestHit] >= 0 || stagePresent[kRtAnyHit] >= 0;
  if (hasHitGroup) {
    hitGroup.HitGroupExport = kRtHitGroupName;
    hitGroup.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;
    if (stagePresent[kRtClosestHit] >= 0)
      hitGroup.ClosestHitShaderImport = exportNames[kRtClosestHit];
    if (stagePresent[kRtAnyHit] >= 0)
      hitGroup.AnyHitShaderImport = exportNames[kRtAnyHit];
  }
  D3D12_HIT_GROUP_DESC proceduralHitGroup;
  memset(&proceduralHitGroup, 0, sizeof(proceduralHitGroup));
  const bool hasProceduralHitGroup = hasHitGroup && stagePresent[kRtIntersection] >= 0;
  if (hasProceduralHitGroup) {
    proceduralHitGroup.HitGroupExport = kRtProceduralHitGroupName;
    proceduralHitGroup.Type = D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE;
    if (stagePresent[kRtClosestHit] >= 0)
      proceduralHitGroup.ClosestHitShaderImport = exportNames[kRtClosestHit];
    proceduralHitGroup.IntersectionShaderImport = exportNames[kRtIntersection];
  }

  // Payload and attribute sizes cannot be recovered from the DXIL the way
  // Vulkan recovers them from SPIR-V, so they come from the caller's desc.
  D3D12_RAYTRACING_SHADER_CONFIG shaderConfig;
  memset(&shaderConfig, 0, sizeof(shaderConfig));
  shaderConfig.MaxPayloadSizeInBytes = desc->maxPayloadSize;
  shaderConfig.MaxAttributeSizeInBytes =
      desc->maxAttributeSize ? desc->maxAttributeSize : D3D12_RAYTRACING_MAX_ATTRIBUTE_SIZE_IN_BYTES;
  if (shaderConfig.MaxPayloadSizeInBytes == 0)
    RI_Fatal("Graphics",
             "RIProgram: D3D12 ray-tracing pipeline '%s' declares a zero "
             "payload size; set RIRayTracingPipelineDesc::maxPayloadSize to "
             "the size of the payload struct the shaders use",
             debugName ? debugName : "<unnamed>");

  D3D12_RAYTRACING_PIPELINE_CONFIG pipelineConfig;
  memset(&pipelineConfig, 0, sizeof(pipelineConfig));
  pipelineConfig.MaxTraceRecursionDepth = desc->maxRecursionDepth ? desc->maxRecursionDepth : 1;

  // The program's root signature is built by the reflected path precisely so
  // it can serve as the global root signature here. There is no local root
  // signature: the SBT carries shader identifiers only, with no per-record
  // data.
  D3D12_GLOBAL_ROOT_SIGNATURE globalRootSignature;
  memset(&globalRootSignature, 0, sizeof(globalRootSignature));
  globalRootSignature.pGlobalRootSignature = self->d3d12.rootSignature;

  // Subobjects are left unassociated, which in DXR means they apply to every
  // export in the state object. With exactly one shader config, one pipeline
  // config and one global root signature, that default is what we want, and
  // it saves the explicit association subobjects.
  D3D12_STATE_SUBOBJECT subobjects[kRtStageCount + 5];
  uint32_t subobjectCount = 0;
  memset(subobjects, 0, sizeof(subobjects));
  for (uint32_t library = 0; library < libraryCount; ++library) {
    subobjects[subobjectCount].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[subobjectCount++].pDesc = &libraries[library];
  }
  if (hasHitGroup) {
    subobjects[subobjectCount].Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
    subobjects[subobjectCount++].pDesc = &hitGroup;
  }
  if (hasProceduralHitGroup) {
    subobjects[subobjectCount].Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
    subobjects[subobjectCount++].pDesc = &proceduralHitGroup;
  }
  subobjects[subobjectCount].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
  subobjects[subobjectCount++].pDesc = &shaderConfig;
  subobjects[subobjectCount].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
  subobjects[subobjectCount++].pDesc = &pipelineConfig;
  subobjects[subobjectCount].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
  subobjects[subobjectCount++].pDesc = &globalRootSignature;

  D3D12_STATE_OBJECT_DESC stateObjectDesc;
  memset(&stateObjectDesc, 0, sizeof(stateObjectDesc));
  stateObjectDesc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
  stateObjectDesc.NumSubobjects = subobjectCount;
  stateObjectDesc.pSubobjects = subobjects;

  const HRESULT stateObjectResult = ID3D12Device5_CreateStateObject(
      device->d3d12.device5, &stateObjectDesc, &IID_ID3D12StateObject,
      (void **)&slot->d3d12.handle);
  if (!D3D12_WrapResult(stateObjectResult)) {
    // Same diagnostic ordering as the PSO paths: the debug layer names the
    // rejected subobject, and a device already lost fails every creation.
    RID3D12_DrainDeviceMessages(device);
    RID3D12_CheckDeviceRemoved(device, debugName ? debugName : "CreateStateObject");
    RI_Fatal("Graphics",
             "RIProgram: CreateStateObject failed for '%s' (HRESULT "
             "0x%08lX, libraries=%u, exports=%u, payload=%u, attribs=%u, "
             "recursion=%u)",
             debugName ? debugName : "<unnamed>", (unsigned long)stateObjectResult, libraryCount,
             exportCursor, (unsigned)shaderConfig.MaxPayloadSizeInBytes,
             (unsigned)shaderConfig.MaxAttributeSizeInBytes,
             (unsigned)pipelineConfig.MaxTraceRecursionDepth);
    return;
  }
  if (debugName && slot->d3d12.handle) {
    wchar_t name[256];
    ri_d3d12_widen(debugName, name, ARRAY_COUNT(name));
    ID3D12StateObject_SetName(slot->d3d12.handle, name);
  }

  // Shader identifiers stand in for Vulkan's shader group handles.
  ID3D12StateObjectProperties *properties = NULL;
  if (!D3D12_WrapResult(ID3D12StateObject_QueryInterface(
          slot->d3d12.handle, &IID_ID3D12StateObjectProperties, (void **)&properties)) ||
      !properties) {
    RI_Fatal("Graphics", "RIProgram: ID3D12StateObjectProperties unavailable for '%s'",
             debugName ? debugName : "<unnamed>");
    return;
  }

  const void *raygenId =
      ID3D12StateObjectProperties_GetShaderIdentifier(properties, exportNames[kRtRaygen]);
  const void *missId =
      stagePresent[kRtMiss] >= 0
          ? ID3D12StateObjectProperties_GetShaderIdentifier(properties, exportNames[kRtMiss])
          : NULL;
  const void *hitGroupId =
      hasHitGroup ? ID3D12StateObjectProperties_GetShaderIdentifier(properties, kRtHitGroupName)
                  : NULL;
  const void *proceduralHitGroupId =
      hasProceduralHitGroup ? ID3D12StateObjectProperties_GetShaderIdentifier(
                                  properties, kRtProceduralHitGroupName)
                            : NULL;
  const void *callableId =
      stagePresent[kRtCallable] >= 0
          ? ID3D12StateObjectProperties_GetShaderIdentifier(properties, exportNames[kRtCallable])
          : NULL;
  // The identifiers point into the state object, which outlives this function.
  ID3D12StateObjectProperties_Release(properties);

  // A null identifier means the export never made it into the state object,
  // which CreateStateObject does not itself reject. Catching it here beats a
  // DispatchRays that reads a zeroed record.
  if (!raygenId || (stagePresent[kRtMiss] >= 0 && !missId) || (hasHitGroup && !hitGroupId) ||
      (hasProceduralHitGroup && !proceduralHitGroupId) ||
      (stagePresent[kRtCallable] >= 0 && !callableId)) {
    RI_Fatal("Graphics",
             "RIProgram: state object '%s' is missing a shader identifier; "
             "an entry point name does not match the compiled library",
             debugName ? debugName : "<unnamed>");
    return;
  }

  // SBT layout: one record per group, each padded to the record alignment,
  // and each region starting on the table alignment. Mirrors the Vulkan SBT,
  // with DXR's fixed constants in place of the device-queried ones.
  const uint64_t kIdentifierSize = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES;
  const uint64_t kRecordAlign = D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT;
  const uint64_t kTableAlign = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;
  const uint64_t recordStride = ri_d3d12_alignUp(kIdentifierSize, kRecordAlign);
  const uint64_t raygenRegionSize = ri_d3d12_alignUp(recordStride, kTableAlign);
  const uint64_t missRegionSize = missId ? ri_d3d12_alignUp(recordStride, kTableAlign) : 0;
  const uint64_t hitRecordNum = (hitGroupId ? 1u : 0u) + (proceduralHitGroupId ? 1u : 0u);
  const uint64_t hitRegionSize =
      hitRecordNum ? ri_d3d12_alignUp(recordStride * hitRecordNum, kTableAlign) : 0;
  const uint64_t callableRegionSize = callableId ? ri_d3d12_alignUp(recordStride, kTableAlign) : 0;
  const uint64_t sbtSize = raygenRegionSize + missRegionSize + hitRegionSize + callableRegionSize;

  // Host-upload so the identifiers can be memcpy'd straight in: an upload-heap
  // resource is readable by DispatchRays as-is, so there is no staging copy
  // and no barrier. RI_BUFFER_USAGE_DEVICE_ADDRESS is deliberately absent --
  // on D3D12 it would register the buffer in the shared geometry raw-SRV
  // arena, and ri_buffer_get_device_handle already returns the GPU VA without
  // it.
  struct RIBufferDesc sbtDesc;
  memset(&sbtDesc, 0, sizeof(sbtDesc));
  sbtDesc.size = sbtSize;
  sbtDesc.usage = RI_BUFFER_USAGE_BINDING_TABLE;
  sbtDesc.location = RI_MEMORY_HOST_UPLOAD;
  sbtDesc.alignment = kTableAlign;
  slot->sbt = ri_buffer_create(device, &sbtDesc, 0);
  if (ri_buffer_is_empty(&slot->sbt) || !slot->sbt.mappedAddress) {
    RI_Fatal("Graphics", "RIProgram: failed to allocate a %llu-byte shader binding table for '%s'",
             (unsigned long long)sbtSize, debugName ? debugName : "<unnamed>");
    return;
  }
  if (debugName)
    ri_buffer_set_debug_object_name(&slot->sbt, device, debugName);

  uint8_t *mapped = (uint8_t *)slot->sbt.mappedAddress;
  memset(mapped, 0, (size_t)sbtSize);
  uint64_t regionOffset = 0;
  const D3D12_GPU_VIRTUAL_ADDRESS sbtBase = ri_buffer_get_device_handle(&slot->sbt, device);
  ri_d3d12_writeSbtRecord(mapped, &regionOffset, raygenId, raygenRegionSize);
  ri_d3d12_writeSbtRecord(mapped, &regionOffset, missId, missRegionSize);
  if (proceduralHitGroupId)
    memcpy(mapped + regionOffset + recordStride, proceduralHitGroupId, (size_t)kIdentifierSize);
  ri_d3d12_writeSbtRecord(mapped, &regionOffset, hitGroupId, hitRegionSize);
  ri_d3d12_writeSbtRecord(mapped, &regionOffset, callableId, callableRegionSize);

  // An unused table is left as a null range; DXR reads a table only when a
  // trace actually references it, and a zero-size range says so explicitly.
  slot->d3d12.raygenRange.StartAddress = sbtBase;
  slot->d3d12.raygenRange.SizeInBytes = raygenRegionSize;
  slot->d3d12.missRange.StartAddress = missId ? sbtBase + raygenRegionSize : 0;
  slot->d3d12.missRange.SizeInBytes = missRegionSize;
  slot->d3d12.missRange.StrideInBytes = missId ? recordStride : 0;
  slot->d3d12.hitRange.StartAddress = hitGroupId ? sbtBase + raygenRegionSize + missRegionSize : 0;
  slot->d3d12.hitRange.SizeInBytes = hitRegionSize;
  slot->d3d12.hitRange.StrideInBytes = hitGroupId ? recordStride : 0;
  slot->d3d12.callableRange.StartAddress =
      callableId ? sbtBase + raygenRegionSize + missRegionSize + hitRegionSize : 0;
  slot->d3d12.callableRange.SizeInBytes = callableRegionSize;
  slot->d3d12.callableRange.StrideInBytes = callableId ? recordStride : 0;
}

void ri_program_bind_d3d12_ray_tracing_pipeline(struct RIProgram *self, struct RIDevice *device,
                                                struct RICmd *cmd, hash_t pipelineHash,
                                                const char *debugName,
                                                const struct RIRayTracingPipelineDesc *desc) {
  if (!device || !cmd || !cmd->d3d12.cmdList || !self->d3d12.rootSignature) {
    RI_Fatal("Graphics", "RIProgram: invalid D3D12 ray-tracing pipeline bind state");
    return;
  }
  // SetPipelineState1 and DispatchRays arrived with ID3D12GraphicsCommandList4,
  // which cmdList7 subsumes -- the same handle the acceleration-structure
  // builds use.
  if (!ri_d3d12_dxrAvailable(device) || !cmd->d3d12.cmdList7) {
    RI_Fatal("Graphics",
             "RIProgram: ray-tracing pipeline '%s' bound on a device without DXR support",
             debugName ? debugName : "<unnamed>");
    return;
  }

  // What the state object is actually built from. The map stays keyed by the
  // caller's variant tag, because traceRays is handed nothing else to look the
  // slot up with; this is compared against the cached slot instead, so a desc
  // change behind a reused tag rebuilds in place. Only the desc fields and the
  // entry-point identifiers go in -- they are the parts that genuinely vary
  // under one tag, and they are tiny. The DXIL itself is excluded: rtPipeline
  // is a per-program member map that dispose() clears, so a reload cannot
  // leave a stale state object behind for a rebuilt program to find.
  hash_t contentKey = hash_u64(pipelineHash, desc->maxRecursionDepth);
  contentKey = hash_u64(contentKey, desc->maxPayloadSize);
  contentKey = hash_u64(contentKey, desc->maxAttributeSize);
  for (size_t i = 0; i < kRtStageCount; ++i) {
    const struct RIProgramShaderBinary *bin = &self->shaderBin[kRtStages[i]];
    if (bin->size == 0)
      continue;
    contentKey = hash_data(contentKey, bin->entryPoint, strlen(bin->entryPoint));
  }

  ptrdiff_t it = hmgeti(self->rtPipeline, pipelineHash);
  if (it >= 0 && self->rtPipeline[it].value.d3d12.contentKey != contentKey) {
    struct RIProgramRTPipelineSlot *stale = &self->rtPipeline[it].value;
    if (stale->d3d12.handle)
      ID3D12StateObject_Release(stale->d3d12.handle);
    ri_buffer_dispose(&stale->sbt, device);
    (void)hmdel(self->rtPipeline, pipelineHash);
    it = -1;
  }
  if (it < 0) {
    struct RIProgramRTPipelineSlot slot;
    memset(&slot, 0, sizeof(slot));
    ri_program_create_d3d12_ray_tracing_pipeline(self, device, debugName, desc, &slot);
    slot.d3d12.contentKey = contentKey;
    hmput(self->rtPipeline, pipelineHash, slot);
    it = hmgeti(self->rtPipeline, pipelineHash);
  }

  ID3D12GraphicsCommandList7_SetPipelineState1(cmd->d3d12.cmdList7,
                                               self->rtPipeline[it].value.d3d12.handle);
  RID3D12_SetComputeRootSignature(cmd, self->d3d12.rootSignature);
  RID3D12_NoteBoundProgramRootArgs(cmd, true, self->d3d12.rootArgumentMask, debugName);
  // DispatchRays consumes the compute root arguments, so the descriptor and
  // push-constant paths must take their compute branch from here on.
  cmd->d3d12.computePipelineBound = true;
}

void ri_program_trace_d3d12_rays(struct RIProgram *self, struct RICmd *cmd, hash_t pipelineHash,
                                 uint32_t width, uint32_t height, uint32_t depth) {
  const ptrdiff_t it = hmgeti(self->rtPipeline, pipelineHash);
  RI_Assert(it >= 0, "traceRays called before bindRayTracingPipeline");
  if (it < 0) {
    RI_Fatal("Graphics", "RIProgram: traceRays called before bindRayTracingPipeline");
    return;
  }
  if (!cmd->d3d12.cmdList7) {
    RI_Fatal("Graphics", "RIProgram: traceRays requires a DXR-capable command list");
    return;
  }
  const struct RIProgramRTPipelineSlot *slot = &self->rtPipeline[it].value;
  D3D12_DISPATCH_RAYS_DESC dispatch;
  memset(&dispatch, 0, sizeof(dispatch));
  dispatch.RayGenerationShaderRecord = slot->d3d12.raygenRange;
  dispatch.MissShaderTable = slot->d3d12.missRange;
  dispatch.HitGroupTable = slot->d3d12.hitRange;
  dispatch.CallableShaderTable = slot->d3d12.callableRange;
  dispatch.Width = width;
  dispatch.Height = height;
  dispatch.Depth = depth;
  ID3D12GraphicsCommandList7_DispatchRays(cmd->d3d12.cmdList7, &dispatch);
}

#endif
