// D3D12 half of ri_program_initialize / ri_program_dispose: the #if
// (DEVICE_IMPL_D3D12) blocks of RIProgram::initialize and RIProgram::dispose in
// Soma's RIProgram.cpp, plus ri_create_reflected_d3d12_root_signature and its
// helpers. ri_program.c dispatches here when the D3D12 backend is selected.
#include "ri_d3d12_program_internal.h"

#if (DEVICE_IMPL_D3D12)

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <d3dcompiler.h> // D3DGetBlobPart

#include "ri_d3d12.h"
#include "ri_renderer.h"
#include "ri_shader_reflection.h"
#include "ri_stb_ds.h"

// Completion fence for a descriptor-arena range that graphics work may still
// reference: the next value the graphics queue will signal. Every signal
// pre-increments nextFenceValue, so a command list recording right now is
// submitted at or before that signal. (Same as ri_d3d12_graphics_retire_fence
// on the bind path.)
static struct RIDescriptorArenaFence ri_d3d12_program_retire_fence(struct RIDevice *device) {
  const struct RIQueue *queue = &device->queues[RI_QUEUE_GRAPHICS];
  struct RIDescriptorArenaFence fence;
  fence.fence = queue->d3d12.fence;
  fence.value = queue->d3d12.nextFenceValue + 1;
  return fence;
}

static uint8_t ri_d3d12_reflectedClass(uint8_t cls) {
  switch (cls) {
  case RI_SHADER_REGISTER_CBV:
    return RI_BINDLESS_REGISTER_CBV;
  case RI_SHADER_REGISTER_SRV:
    return RI_BINDLESS_REGISTER_SRV;
  case RI_SHADER_REGISTER_UAV:
    return RI_BINDLESS_REGISTER_UAV;
  case RI_SHADER_REGISTER_SAMPLER:
    return RI_BINDLESS_REGISTER_SAMPLER;
  default:
    return RI_BINDLESS_REGISTER_SRV;
  }
}

static D3D12_DESCRIPTOR_RANGE_TYPE ri_d3d12_rangeType(uint8_t cls) {
  return cls == RI_SHADER_REGISTER_CBV   ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
         : cls == RI_SHADER_REGISTER_SRV ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV
         : cls == RI_SHADER_REGISTER_UAV ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                         : D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
}

// The geometry raw-SRV table: an unbounded SRV range at t4, space3.
static bool ri_d3d12_isGeometryResource(const struct RIShaderResourceReflection *r) {
  return r->registerClass == RI_SHADER_REGISTER_SRV && r->registerIndex == 4 &&
         r->registerSpace == 3 && r->unbounded;
}

// Two stages reflecting the same resource name must agree on its shape.
static bool ri_d3d12_shapeConflict(const struct RIShaderResourceReflection *prior,
                                   const struct RIShaderResourceReflection *r) {
  return prior->registerClass != r->registerClass || prior->registerIndex != r->registerIndex ||
         prior->registerSpace != r->registerSpace || prior->arrayCount != r->arrayCount ||
         prior->unbounded != r->unbounded ||
         (prior->stride && r->stride && prior->stride != r->stride) ||
         (prior->size && r->size && prior->size != r->size) ||
         (prior->type[0] && r->type[0] && strcmp(prior->type, r->type) != 0) ||
         (prior->format[0] && r->format[0] && strcmp(prior->format, r->format) != 0);
}

// Soma keeps the first reflection of each resource name in an unordered_map; a
// program has a handful of resources, so a linear scan over borrowed pointers
// does the same job.
static const struct RIShaderResourceReflection *
ri_d3d12_findMerged(const struct RIShaderResourceReflection **merged, const char *name) {
  for (ptrdiff_t i = 0; i < arrlen(merged); i++)
    if (strcmp(merged[i]->name, name) == 0)
      return merged[i];
  return NULL;
}

// The external-layout binding that covers `resource`, or NULL. A resource
// matched by more than one layout is fatal.
static const struct RIBindlessD3D12Binding *
ri_d3d12_findExternal(const struct RIBindlessLayout *externalLayouts, size_t externalLayoutCount,
                      const struct RIShaderResourceReflection *resource, bool checkCount,
                      uint32_t *setOut) {
  const struct RIBindlessD3D12Binding *bindingOut = NULL;
  const uint8_t registerClass = ri_d3d12_reflectedClass(resource->registerClass);
  for (uint32_t set = 0; set < externalLayoutCount && set < RI_PROGRAM_DESCRIPTOR_SET_MAX; ++set) {
    const struct RIBindlessD3D12Layout *layout = &externalLayouts[set].d3d12;
    for (size_t i = 0; i < layout->bindingCount; ++i) {
      const struct RIBindlessD3D12Binding *binding = &layout->bindings[i];
      if (binding->registerClass != registerClass ||
          binding->registerIndex != resource->registerIndex ||
          binding->registerSpace != resource->registerSpace)
        continue;
      if (checkCount) {
        const uint32_t needed = resource->unbounded ? 1u : RI_MAX(1u, resource->arrayCount);
        if (!binding->descriptorCount ||
            (binding->descriptorCount != UINT_MAX && binding->descriptorCount < needed))
          RI_Fatal("Graphics",
                   "RIProgram: external D3D12 binding '%s' has insufficient descriptors",
                   resource->name);
      }
      if (bindingOut)
        RI_Fatal("Graphics",
                 "RIProgram: reflected D3D12 resource '%s' matches multiple external layouts",
                 resource->name);
      *setOut = set;
      bindingOut = binding;
    }
  }
  return bindingOut;
}

// Program-wide push-constant range, merged across stages. A D3D12 root
// signature is shared by every stage of a program, so every stage must agree
// exactly on where the block lives -- unlike Vulkan, which merges per-stage
// ranges into one layout. Both the reflected and the embedded-signature paths
// need the same scan, so it lives here rather than being written twice.
struct RIPushConstantRange {
  bool present;
  uint32_t offset, size, registerIndex, registerSpace;
  // The stage that established the range, for the conflict message. Borrowed
  // from the stage's reflection.
  const char *stage, *entryPoint;
};

static const char *ri_push_label(const char *s) { return (!s || !*s) ? "<unknown>" : s; }

// Folds one stage's reflected push block into `range`, aborting with a message
// that names the program and both disagreeing stages. `programName` may be
// null.
static void ri_merge_push_constant_range(struct RIPushConstantRange *range,
                                         const struct RIShaderReflection *reflection,
                                         const char *programName) {
  const struct RIShaderPushConstantReflection *push = &reflection->pushConstants;
  if (!push->present)
    return;
  const char *program = programName && *programName ? programName : "<unnamed program>";
  if (!push->size || (push->offset & 3u) || (push->size & 3u) ||
      push->offset > UINT32_MAX - push->size || (push->offset + push->size) / 4 > 64)
    RI_Fatal("Graphics",
             "RIProgram '%s': %s (%s) has an invalid D3D12 push-constant range\n"
             "  offset=%u size=%u: both must be 4-byte aligned and (offset+size)/4 "
             "must not exceed 64 DWORDs",
             program, ri_push_label(reflection->stage), ri_push_label(reflection->entryPoint),
             push->offset, push->size);
  if (!range->present) {
    range->present = true;
    range->offset = push->offset;
    range->size = push->size;
    range->registerIndex = push->registerIndex;
    range->registerSpace = push->registerSpace;
    range->stage = reflection->stage;
    range->entryPoint = reflection->entryPoint;
    return;
  }
  if (range->offset == push->offset && range->size == push->size &&
      range->registerIndex == push->registerIndex && range->registerSpace == push->registerSpace)
    return;
  RI_Fatal("Graphics",
           "RIProgram '%s': conflicting reflected D3D12 push-constant ranges across "
           "shader stages\n"
           "  one root signature serves every stage, so 'gPushConstants' must land "
           "on the same register in all of them.\n"
           "  slangc numbers registers per compilation unit and each entry point is "
           "compiled separately, so a\n"
           "  vertex/fragment pair split across two files disagrees whenever they "
           "declare different globals.\n"
           "  Pin the block to an explicit register in every stage.\n"
           "  %s (%s): offset=%u size=%u register=b%u space=%u\n"
           "  %s (%s): offset=%u size=%u register=b%u space=%u",
           program, ri_push_label(range->stage), ri_push_label(range->entryPoint), range->offset,
           range->size, range->registerIndex, range->registerSpace,
           ri_push_label(reflection->stage), ri_push_label(reflection->entryPoint), push->offset,
           push->size, push->registerIndex, push->registerSpace);
}

struct RID3D12ExternalPending {
  D3D12_DESCRIPTOR_RANGE1 range;
  uint32_t set;
  uint32_t binding;
  uint8_t registerClass; // RIBindlessRegisterClass_e
  bool geometryHeap;
  uint32_t stages;
};

// Which root parameter a deduplicated register landed in, so the stage mask
// accumulated across stages can be folded back into that parameter's
// ShaderVisibility once every stage has been walked.
enum RID3D12KeyTable_e {
  RI_D3D12_KEY_TABLE_RESOURCE,
  RI_D3D12_KEY_TABLE_SAMPLER,
  RI_D3D12_KEY_TABLE_EXTERNAL
};

struct RID3D12RangeKey {
  uint8_t cls; // RIShaderRegisterClass_e
  uint32_t reg, space, count;
  const char *name; // borrowed from the stage's reflection
  uint8_t table;    // RID3D12KeyTable_e
  uint32_t externalIndex;
  uint32_t stages;
};

static D3D12_SHADER_VISIBILITY ri_d3d12_visibilityFor(bool graphicsProgram, uint32_t stages) {
  const uint32_t kVertexBit = 1u << RI_PROGRAM_STAGE_VERTEX;
  const uint32_t kFragmentBit = 1u << RI_PROGRAM_STAGE_FRAGMENT;
  if (!graphicsProgram)
    return D3D12_SHADER_VISIBILITY_ALL;
  if (stages == kVertexBit)
    return D3D12_SHADER_VISIBILITY_VERTEX;
  if (stages == kFragmentBit)
    return D3D12_SHADER_VISIBILITY_PIXEL;
  return D3D12_SHADER_VISIBILITY_ALL;
}

// D3D12 requires an unbounded range to be the final range in its table. A
// stable partition keeps the reflected order within both groups.
static void ri_d3d12_enforceUnboundedRangeOrder(D3D12_DESCRIPTOR_RANGE1 *ranges,
                                                const char *tableName) {
  const ptrdiff_t count = arrlen(ranges);
  ptrdiff_t unboundedCount = 0;
  for (ptrdiff_t i = 0; i < count; i++)
    if (ranges[i].NumDescriptors == UINT_MAX)
      unboundedCount++;
  if (unboundedCount > 1)
    RI_Fatal("Graphics", "RIProgram: D3D12 %s table has multiple unbounded descriptor ranges",
             tableName);
  if (unboundedCount == 0)
    return;
  D3D12_DESCRIPTOR_RANGE1 *ordered = NULL;
  for (int unboundedPass = 0; unboundedPass != 2; ++unboundedPass)
    for (ptrdiff_t i = 0; i < count; i++)
      if ((int)(ranges[i].NumDescriptors == UINT_MAX) == unboundedPass)
        arrput(ordered, ranges[i]);
  memcpy(ranges, ordered, (size_t)count * sizeof(ranges[0]));
  arrfree(ordered);
}

static const char *ri_d3d12_rangeName(const struct RID3D12RangeKey *keys,
                                      const D3D12_DESCRIPTOR_RANGE1 *range) {
  for (ptrdiff_t i = 0; i < arrlen(keys); i++) {
    const struct RID3D12RangeKey *key = &keys[i];
    if (key->table != RI_D3D12_KEY_TABLE_EXTERNAL && key->reg == range->BaseShaderRegister &&
        key->space == range->RegisterSpace &&
        (key->cls == RI_SHADER_REGISTER_SAMPLER) ==
            (range->RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER) &&
        (key->cls == RI_SHADER_REGISTER_UAV) ==
            (range->RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV) &&
        (key->cls == RI_SHADER_REGISTER_CBV) ==
            (range->RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV))
      return key->name;
  }
  return "?";
}

static const char *ri_d3d12_rangeTypeName(D3D12_DESCRIPTOR_RANGE_TYPE type) {
  switch (type) {
  case D3D12_DESCRIPTOR_RANGE_TYPE_CBV:
    return "CBV";
  case D3D12_DESCRIPTOR_RANGE_TYPE_SRV:
    return "SRV";
  case D3D12_DESCRIPTOR_RANGE_TYPE_UAV:
    return "UAV";
  default:
    return "Sampler";
  }
}

static void ri_d3d12_dumpRanges(const char *programName, const struct RID3D12RangeKey *keys,
                                const D3D12_DESCRIPTOR_RANGE1 *ranges, const char *table) {
  for (ptrdiff_t i = 0; i < arrlen(ranges); ++i)
    RI_Info("Graphics",
            "RIProgram '%s': %s table range %u = %s (%s reg %u space %u count %u)",
            programName ? programName : "<unnamed>", table, (unsigned)i,
            ri_d3d12_rangeName(keys, &ranges[i]), ri_d3d12_rangeTypeName(ranges[i].RangeType),
            (unsigned)ranges[i].BaseShaderRegister, (unsigned)ranges[i].RegisterSpace,
            (unsigned)ranges[i].NumDescriptors);
}

// `bins` has RI_PROGRAM_STAGES_MAX elements; `descriptorSlots`, when non-null,
// RI_PROGRAM_DESCRIPTOR_SET_MAX.
static bool ri_create_reflected_d3d12_root_signature(
    struct RIDevice *device, const char *programName, const struct RIProgramShaderBinary *bins,
    const struct RIBindlessLayout *externalLayouts, size_t externalLayoutCount,
    struct RIProgramDescriptorSetSlot *descriptorSlots, ID3D12RootSignature **out,
    uint32_t *resourceParameter, uint32_t *geometryParameter, uint32_t *samplerParameter,
    uint32_t *geometryRangeOffset, uint32_t *geometryRangeCount, uint32_t *pushConstantParameter,
    uint32_t *pushConstantOffset, uint32_t *pushConstantSize) {
  D3D12_DESCRIPTOR_RANGE1 *resources = NULL, *samplers = NULL; // stb_ds
  struct RID3D12ExternalPending *external = NULL;               // stb_ds
  struct RID3D12RangeKey *keys = NULL;                          // stb_ds
  const struct RIShaderResourceReflection **merged = NULL;      // stb_ds
  // Bit per RI_PROGRAM_STAGE_* that reflects each resource / the push block.
  uint32_t programStages = 0, pushStages = 0;
  for (size_t stageIndex = 0; stageIndex < RI_PROGRAM_STAGES_MAX; ++stageIndex) {
    const struct RIProgramShaderBinary *bin = &bins[stageIndex];
    const uint32_t stageBit = 1u << stageIndex;
    if (!bin->reflection)
      continue;
    if (bin->size != 0)
      programStages |= stageBit;
    for (ptrdiff_t ri = 0; ri < arrlen(bin->reflection->resources); ri++) {
      const struct RIShaderResourceReflection *r = &bin->reflection->resources[ri];
      if (!r->used || !r->name[0])
        continue;
      const struct RIShaderResourceReflection *prior = ri_d3d12_findMerged(merged, r->name);
      if (!prior) {
        arrput(merged, r);
      } else if (ri_d3d12_shapeConflict(prior, r)) {
        RI_Fatal("Graphics",
                 "RIProgram: conflicting reflected D3D12 resource '%s' across "
                 "shader stages\n"
                 "  %s: class=%u register=%u space=%u count=%u unbounded=%u "
                 "stride=%u size=%u type='%s' format='%s'\n"
                 "  %s: class=%u register=%u space=%u count=%u unbounded=%u "
                 "stride=%u size=%u type='%s' format='%s'",
                 r->name, prior->stage[0] ? prior->stage : "<unstaged>",
                 (unsigned)prior->registerClass, prior->registerIndex, prior->registerSpace,
                 prior->arrayCount, (unsigned)prior->unbounded, prior->stride, prior->size,
                 prior->type, prior->format, r->stage[0] ? r->stage : "<unstaged>",
                 (unsigned)r->registerClass, r->registerIndex, r->registerSpace, r->arrayCount,
                 (unsigned)r->unbounded, r->stride, r->size, r->type, r->format);
      }
      const uint8_t cls = r->registerClass;
      if (cls == RI_SHADER_REGISTER_UNKNOWN)
        RI_Fatal("Graphics", "RIProgram: reflected D3D12 resource has no register class");
      const uint32_t count = r->unbounded ? UINT_MAX : RI_MAX(1u, r->arrayCount);
      // D3D12 keeps CBV, SRV, UAV, and sampler registers in independent
      // namespaces. b0, t0, u0, and s0 may therefore coexist in the same
      // space.
      struct RID3D12RangeKey *existing = NULL;
      for (ptrdiff_t k = 0; k < arrlen(keys) && !existing; k++)
        if (keys[k].cls == cls && keys[k].reg == r->registerIndex &&
            keys[k].space == r->registerSpace)
          existing = &keys[k];
      if (existing) {
        if (strcmp(existing->name, r->name) != 0)
          RI_Fatal("Graphics",
                   "RIProgram: conflicting reflected D3D12 resources '%s' "
                   "and '%s' share register %u/space%u",
                   existing->name, r->name, r->registerIndex, r->registerSpace);
        if (existing->count != count)
          RI_Fatal("Graphics", "RIProgram: conflicting reflected D3D12 descriptor layouts");
        // A register reflected by several stages is one descriptor range, but
        // every stage that reads it must stay visible to it.
        existing->stages |= stageBit;
        continue;
      }
      struct RID3D12RangeKey key;
      memset(&key, 0, sizeof(key));
      key.cls = cls;
      key.reg = r->registerIndex;
      key.space = r->registerSpace;
      key.count = count;
      key.name = r->name;
      key.table = RI_D3D12_KEY_TABLE_RESOURCE;
      key.stages = stageBit;
      D3D12_DESCRIPTOR_RANGE1 range;
      memset(&range, 0, sizeof(range));
      range.RangeType = ri_d3d12_rangeType(cls);
      range.NumDescriptors = count;
      range.BaseShaderRegister = r->registerIndex;
      range.RegisterSpace = r->registerSpace;
      range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
      uint32_t externalSet = 0;
      const struct RIBindlessD3D12Binding *externalBinding =
          ri_d3d12_findExternal(externalLayouts, externalLayoutCount, r, true, &externalSet);
      if (externalBinding) {
        range.OffsetInDescriptorsFromTableStart = 0;
        range.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
        // DATA_* flags apply to CBV/SRV/UAV descriptor contents. Sampler
        // ranges may only describe descriptor volatility.
        if (cls != RI_SHADER_REGISTER_SAMPLER)
          range.Flags |= D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
        key.table = RI_D3D12_KEY_TABLE_EXTERNAL;
        key.externalIndex = (uint32_t)arrlen(external);
        struct RID3D12ExternalPending pending;
        memset(&pending, 0, sizeof(pending));
        pending.range = range;
        pending.set = externalSet;
        pending.binding = externalBinding->binding;
        pending.registerClass = externalBinding->registerClass;
        pending.geometryHeap = externalBinding->geometryHeap;
        arrput(external, pending);
      } else if (cls == RI_SHADER_REGISTER_SAMPLER) {
        key.table = RI_D3D12_KEY_TABLE_SAMPLER;
        arrput(samplers, range);
      } else {
        key.table = RI_D3D12_KEY_TABLE_RESOURCE;
        arrput(resources, range);
      }
      arrput(keys, key);
    }
  }
  uint32_t resourceStages = 0, samplerStages = 0;
  for (ptrdiff_t k = 0; k < arrlen(keys); k++) {
    switch (keys[k].table) {
    case RI_D3D12_KEY_TABLE_RESOURCE:
      resourceStages |= keys[k].stages;
      break;
    case RI_D3D12_KEY_TABLE_SAMPLER:
      samplerStages |= keys[k].stages;
      break;
    default:
      external[keys[k].externalIndex].stages |= keys[k].stages;
      break;
    }
  }
  // Root parameters default to SHADER_VISIBILITY_ALL, which makes every
  // binding reachable from every graphics stage. Narrowing a table to the one
  // stage that reads it shrinks the root signature and, more usefully, makes a
  // debug-layer report name the stage that actually owns the binding instead
  // of whichever stage happens to come first. Compute and ray-tracing root
  // signatures must stay ALL, so this only applies to graphics programs.
  const uint32_t kVertexBit = 1u << RI_PROGRAM_STAGE_VERTEX;
  const uint32_t kFragmentBit = 1u << RI_PROGRAM_STAGE_FRAGMENT;
  const bool graphicsProgram = (programStages & (kVertexBit | kFragmentBit)) != 0 &&
                               (programStages & ~(kVertexBit | kFragmentBit)) == 0;
  ri_d3d12_enforceUnboundedRangeOrder(resources, "resource");
  ri_d3d12_enforceUnboundedRangeOrder(samplers, "sampler");
  // Debug-layer reports name a table slot only as "Index of Descriptor Range";
  // log the layout once per program so that index maps to a binding name.
  if (g_riD3D12EnableDebugLayer) {
    ri_d3d12_dumpRanges(programName, keys, resources, "resource");
    ri_d3d12_dumpRanges(programName, keys, samplers, "sampler");
  }
  *geometryParameter = UINT32_MAX;
  *geometryRangeOffset = UINT32_MAX;
  *geometryRangeCount = 0;
  if (descriptorSlots)
    for (size_t i = 0; i < RI_PROGRAM_DESCRIPTOR_SET_MAX; i++) {
      arrsetlen(descriptorSlots[i].d3d12ExternalTables, 0);
      descriptorSlots[i].isExternal = false;
    }
  D3D12_ROOT_PARAMETER1 *params = NULL; // stb_ds
  struct RIPushConstantRange pushRange;
  memset(&pushRange, 0, sizeof(pushRange));
  for (size_t stageIndex = 0; stageIndex < RI_PROGRAM_STAGES_MAX; ++stageIndex) {
    const struct RIProgramShaderBinary *bin = &bins[stageIndex];
    if (!bin->reflection || !bin->reflection->pushConstants.present)
      continue;
    pushStages |= 1u << stageIndex;
    ri_merge_push_constant_range(&pushRange, bin->reflection, programName);
  }
  const bool reflectedPush = pushRange.present;
  const uint32_t reflectedPushOffset = pushRange.offset, reflectedPushSize = pushRange.size,
                 reflectedPushRegister = pushRange.registerIndex,
                 reflectedPushSpace = pushRange.registerSpace;
  if (arrlen(resources) != 0) {
    D3D12_ROOT_PARAMETER1 p;
    memset(&p, 0, sizeof(p));
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p.DescriptorTable.NumDescriptorRanges = (UINT)arrlen(resources);
    p.DescriptorTable.pDescriptorRanges = resources;
    p.ShaderVisibility = ri_d3d12_visibilityFor(graphicsProgram, resourceStages);
    *resourceParameter = (uint32_t)arrlen(params);
    arrput(params, p);
  } else {
    *resourceParameter = UINT32_MAX;
  }
  if (arrlen(samplers) != 0) {
    D3D12_ROOT_PARAMETER1 p;
    memset(&p, 0, sizeof(p));
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p.DescriptorTable.NumDescriptorRanges = (UINT)arrlen(samplers);
    p.DescriptorTable.pDescriptorRanges = samplers;
    p.ShaderVisibility = ri_d3d12_visibilityFor(graphicsProgram, samplerStages);
    *samplerParameter = (uint32_t)arrlen(params);
    arrput(params, p);
  } else {
    *samplerParameter = UINT32_MAX;
  }
  // `external` is not resized past this point, so pointers into it stay valid.
  for (ptrdiff_t e = 0; e < arrlen(external); e++) {
    struct RID3D12ExternalPending *pending = &external[e];
    D3D12_ROOT_PARAMETER1 p;
    memset(&p, 0, sizeof(p));
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p.DescriptorTable.NumDescriptorRanges = 1;
    p.DescriptorTable.pDescriptorRanges = &pending->range;
    p.ShaderVisibility = ri_d3d12_visibilityFor(graphicsProgram, pending->stages);
    const uint32_t parameter = (uint32_t)arrlen(params);
    arrput(params, p);
    if (descriptorSlots && pending->set < RI_PROGRAM_DESCRIPTOR_SET_MAX) {
      struct RIProgramDescriptorSetSlot *slot = &descriptorSlots[pending->set];
      slot->isExternal = true;
      struct RIProgramD3D12ExternalTable table;
      memset(&table, 0, sizeof(table));
      table.binding = pending->binding;
      table.registerClass = pending->registerClass;
      table.registerIndex = pending->range.BaseShaderRegister;
      table.registerSpace = pending->range.RegisterSpace;
      table.rootParameter = parameter;
      table.geometryHeap = pending->geometryHeap;
      arrput(slot->d3d12ExternalTables, table);
    }
    if (pending->geometryHeap) {
      *geometryParameter = parameter;
      *geometryRangeOffset = 0;
      *geometryRangeCount = pending->range.NumDescriptors;
    }
  }
  // Keep resource/sampler parameter indices stable for external bindless
  // layouts; append push constants after those descriptor tables.
  *pushConstantOffset = reflectedPush ? reflectedPushOffset : 0;
  *pushConstantSize = reflectedPush ? reflectedPushSize : 0;
  *pushConstantParameter = UINT32_MAX;
  if (reflectedPush) {
    D3D12_ROOT_PARAMETER1 p;
    memset(&p, 0, sizeof(p));
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p.Constants.Num32BitValues = (reflectedPushOffset + reflectedPushSize) / 4;
    p.Constants.ShaderRegister = reflectedPushRegister;
    p.Constants.RegisterSpace = reflectedPushSpace;
    p.ShaderVisibility = ri_d3d12_visibilityFor(graphicsProgram, pushStages);
    *pushConstantParameter = (uint32_t)arrlen(params);
    arrput(params, p);
  }
  D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc;
  memset(&desc, 0, sizeof(desc));
  desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  desc.Desc_1_1.NumParameters = (UINT)arrlen(params);
  desc.Desc_1_1.pParameters = params;
  desc.Desc_1_1.NumStaticSamplers = 0;
  desc.Desc_1_1.pStaticSamplers = NULL;
  // The input-assembler flag is meaningful only to a graphics signature. A DXR
  // global root signature carrying it is rejected by the debug layer, and on a
  // compute signature it is inert, so scope it to graphics programs.
  desc.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  if (graphicsProgram) {
    desc.Desc_1_1.Flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    // RI only ever binds vertex and pixel stages, so denying the rest is free.
    // Denying an absent VS/PS as well keeps the signature honest about which
    // stages can reach a binding.
    desc.Desc_1_1.Flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS |
                           D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS |
                           D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS |
                           D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS |
                           D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS;
    if (!(programStages & kVertexBit))
      desc.Desc_1_1.Flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS;
    if (!(programStages & kFragmentBit))
      desc.Desc_1_1.Flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;
  }
  ID3DBlob *serialized = NULL, *error = NULL;
  const bool ok =
      D3D12_WrapResult(D3D12SerializeVersionedRootSignature(&desc, &serialized, &error)) &&
      serialized &&
      D3D12_WrapResult(ID3D12Device_CreateRootSignature(
          device->d3d12.device, 0, ID3D10Blob_GetBufferPointer(serialized),
          ID3D10Blob_GetBufferSize(serialized), &IID_ID3D12RootSignature, (void **)out));
  if (!ok) {
    // The serializer explains a rejected layout only through this blob.
    RI_Error("Graphics", false,
             "RIProgram '%s': D3D12 root signature rejected (%u params, push "
             "constants %u DWORDs @ b%u space%u): %s",
             programName && *programName ? programName : "<unnamed program>",
             (unsigned)arrlen(params),
             reflectedPush ? (unsigned)((reflectedPushOffset + reflectedPushSize) / 4) : 0u,
             reflectedPushRegister, reflectedPushSpace,
             error ? (const char *)ID3D10Blob_GetBufferPointer(error)
                   : "<no serializer message>");
  }
  if (error)
    ID3D10Blob_Release(error);
  if (serialized)
    ID3D10Blob_Release(serialized);
  arrfree(params);
  arrfree(merged);
  arrfree(keys);
  arrfree(external);
  arrfree(samplers);
  arrfree(resources);
  return ok;
}

// ---------------------------------------------------------------------------
// Version-independent view of a deserialized root signature. Soma walks the
// three D3D12_ROOT_SIGNATURE_DESC versions with generic lambdas; C reads them
// through these accessors instead. 1.0 uses D3D12_ROOT_PARAMETER /
// D3D12_DESCRIPTOR_RANGE, 1.1 and 1.2 both D3D12_ROOT_PARAMETER1 /
// D3D12_DESCRIPTOR_RANGE1 (1.2 differs only in its static samplers).
// ---------------------------------------------------------------------------

struct RID3D12RootRangeView {
  D3D12_DESCRIPTOR_RANGE_TYPE RangeType;
  UINT NumDescriptors;
  UINT BaseShaderRegister;
  UINT RegisterSpace;
  UINT OffsetInDescriptorsFromTableStart;
};

static UINT ri_d3d12_rootParameterCount(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc) {
  switch (rootDesc->Version) {
  case D3D_ROOT_SIGNATURE_VERSION_1_0:
    return rootDesc->Desc_1_0.NumParameters;
  case D3D_ROOT_SIGNATURE_VERSION_1_1:
    return rootDesc->Desc_1_1.NumParameters;
  default:
    return rootDesc->Desc_1_2.NumParameters;
  }
}

// `parameter` must be below ri_d3d12_rootParameterCount.
static D3D12_ROOT_PARAMETER_TYPE
ri_d3d12_rootParameterType(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc, UINT parameter) {
  switch (rootDesc->Version) {
  case D3D_ROOT_SIGNATURE_VERSION_1_0:
    return rootDesc->Desc_1_0.pParameters[parameter].ParameterType;
  case D3D_ROOT_SIGNATURE_VERSION_1_1:
    return rootDesc->Desc_1_1.pParameters[parameter].ParameterType;
  default:
    return rootDesc->Desc_1_2.pParameters[parameter].ParameterType;
  }
}

// Number of ranges of a descriptor-table parameter.
static UINT ri_d3d12_rootTableRangeCount(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc,
                                         UINT parameter) {
  switch (rootDesc->Version) {
  case D3D_ROOT_SIGNATURE_VERSION_1_0:
    return rootDesc->Desc_1_0.pParameters[parameter].DescriptorTable.NumDescriptorRanges;
  case D3D_ROOT_SIGNATURE_VERSION_1_1:
    return rootDesc->Desc_1_1.pParameters[parameter].DescriptorTable.NumDescriptorRanges;
  default:
    return rootDesc->Desc_1_2.pParameters[parameter].DescriptorTable.NumDescriptorRanges;
  }
}

static struct RID3D12RootRangeView
ri_d3d12_rootTableRange(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc, UINT parameter,
                        UINT index) {
  struct RID3D12RootRangeView view;
  if (rootDesc->Version == D3D_ROOT_SIGNATURE_VERSION_1_0) {
    const D3D12_DESCRIPTOR_RANGE *range =
        &rootDesc->Desc_1_0.pParameters[parameter].DescriptorTable.pDescriptorRanges[index];
    view.RangeType = range->RangeType;
    view.NumDescriptors = range->NumDescriptors;
    view.BaseShaderRegister = range->BaseShaderRegister;
    view.RegisterSpace = range->RegisterSpace;
    view.OffsetInDescriptorsFromTableStart = range->OffsetInDescriptorsFromTableStart;
  } else {
    const D3D12_ROOT_PARAMETER1 *parameters = rootDesc->Version == D3D_ROOT_SIGNATURE_VERSION_1_1
                                                  ? rootDesc->Desc_1_1.pParameters
                                                  : rootDesc->Desc_1_2.pParameters;
    const D3D12_DESCRIPTOR_RANGE1 *range =
        &parameters[parameter].DescriptorTable.pDescriptorRanges[index];
    view.RangeType = range->RangeType;
    view.NumDescriptors = range->NumDescriptors;
    view.BaseShaderRegister = range->BaseShaderRegister;
    view.RegisterSpace = range->RegisterSpace;
    view.OffsetInDescriptorsFromTableStart = range->OffsetInDescriptorsFromTableStart;
  }
  return view;
}

static D3D12_ROOT_CONSTANTS
ri_d3d12_rootParameterConstants(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc,
                                UINT parameter) {
  switch (rootDesc->Version) {
  case D3D_ROOT_SIGNATURE_VERSION_1_0:
    return rootDesc->Desc_1_0.pParameters[parameter].Constants;
  case D3D_ROOT_SIGNATURE_VERSION_1_1:
    return rootDesc->Desc_1_1.pParameters[parameter].Constants;
  default:
    return rootDesc->Desc_1_2.pParameters[parameter].Constants;
  }
}

// Soma: validTableParameter.
static bool ri_d3d12_validTableParameter(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc,
                                         uint32_t parameter) {
  if (parameter == UINT32_MAX)
    return true;
  // A reflection-created signature has no deserializer-owned descriptor
  // tree here.  Its table indices were produced by the same reflection
  // pass, so external layouts may still reuse those indices.
  if (!rootDesc)
    return true;
  return parameter < ri_d3d12_rootParameterCount(rootDesc) &&
         ri_d3d12_rootParameterType(rootDesc, parameter) ==
             D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE &&
         ri_d3d12_rootTableRangeCount(rootDesc, parameter) > 0;
}

// Soma: matchesPush. Finds the 32-bit-constants parameter that carries the
// reflected push block.
static bool ri_d3d12_matchesPush(struct RIProgram *program,
                                 const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc,
                                 const struct RIPushConstantRange *push) {
  const uint32_t end = push->offset + push->size;
  const UINT parameterCount = ri_d3d12_rootParameterCount(rootDesc);
  for (UINT p = 0; p < parameterCount; ++p) {
    if (ri_d3d12_rootParameterType(rootDesc, p) != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
      continue;
    const D3D12_ROOT_CONSTANTS constants = ri_d3d12_rootParameterConstants(rootDesc, p);
    if (constants.ShaderRegister == push->registerIndex &&
        constants.RegisterSpace == push->registerSpace && constants.Num32BitValues >= end / 4) {
      program->d3d12.pushConstantRootParameter = p;
      program->d3d12.pushConstantOffset = push->offset;
      program->d3d12.pushConstantSize = push->size;
      return true;
    }
  }
  return false;
}

// Soma: tableCovers. True when descriptor table `parameter` covers every
// reflected resource of the requested kind (samplers, the geometry range, or
// the remaining resources), and there is at least one such resource.
static bool ri_d3d12_tableCovers(const struct RIProgram *program,
                                 const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc,
                                 uint32_t parameter, bool sampler, bool geometryOnly) {
  bool ok = true, saw = false;
  if (parameter >= ri_d3d12_rootParameterCount(rootDesc) ||
      ri_d3d12_rootParameterType(rootDesc, parameter) !=
          D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
    return false;
  const UINT rangeCount = ri_d3d12_rootTableRangeCount(rootDesc, parameter);
  for (size_t stage = 0; stage < RI_PROGRAM_STAGES_MAX; stage++) {
    const struct RIShaderReflection *reflection = program->shaderBin[stage].reflection;
    if (!reflection)
      continue;
    for (ptrdiff_t ri = 0; ri < arrlen(reflection->resources); ri++) {
      const struct RIShaderResourceReflection *r = &reflection->resources[ri];
      const bool isGeometry = ri_d3d12_isGeometryResource(r);
      if (!r->used || !r->name[0] || (r->registerClass == RI_SHADER_REGISTER_SAMPLER) != sampler ||
          isGeometry != geometryOnly)
        continue;
      const D3D12_DESCRIPTOR_RANGE_TYPE type = ri_d3d12_rangeType(r->registerClass);
      const UINT needed = r->unbounded ? UINT_MAX : RI_MAX(1u, r->arrayCount);
      bool found = false;
      for (UINT i = 0; i < rangeCount && !found; ++i) {
        const struct RID3D12RootRangeView range = ri_d3d12_rootTableRange(rootDesc, parameter, i);
        found = range.RangeType == type && range.RegisterSpace == r->registerSpace &&
                range.BaseShaderRegister <= r->registerIndex &&
                (range.NumDescriptors == UINT_MAX ||
                 r->registerIndex - range.BaseShaderRegister + needed <= range.NumDescriptors);
      }
      saw = true;
      ok = ok && found;
    }
  }
  return saw && ok;
}

// Soma: captureGeometryRange. Geometry handles contain absolute heap indices.
// The dedicated geometry table must therefore expose t4/space3 at table
// element zero.
static bool ri_d3d12_captureGeometryRange(struct RIProgram *program,
                                          const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc,
                                          uint32_t parameter) {
  if (parameter == UINT32_MAX || parameter >= ri_d3d12_rootParameterCount(rootDesc) ||
      ri_d3d12_rootParameterType(rootDesc, parameter) !=
          D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
    return false;
  const UINT rangeCount = ri_d3d12_rootTableRangeCount(rootDesc, parameter);
  if (rangeCount != 1)
    return false;
  uint64_t cursor = 0;
  bool found = false;
  for (UINT i = 0; i < rangeCount; ++i) {
    const struct RID3D12RootRangeView range = ri_d3d12_rootTableRange(rootDesc, parameter, i);
    const uint64_t offset =
        range.OffsetInDescriptorsFromTableStart == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
            ? cursor
            : range.OffsetInDescriptorsFromTableStart;
    if (range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV && range.BaseShaderRegister == 4 &&
        range.RegisterSpace == 3 && range.NumDescriptors == UINT_MAX) {
      if (offset != 0)
        return false;
      program->d3d12.geometryRootParameter = parameter;
      program->d3d12.geometryRangeOffset = (uint32_t)offset;
      program->d3d12.geometryRangeCount = range.NumDescriptors;
      found = true;
    }
    if (range.NumDescriptors == UINT_MAX || offset > UINT64_MAX - range.NumDescriptors)
      cursor = UINT64_MAX;
    else
      cursor = offset + range.NumDescriptors;
  }
  return found;
}

static void ri_d3d12_requireRootArgument(struct RIProgram *program, uint32_t parameter,
                                         bool used) {
  if (used && parameter != UINT32_MAX && parameter < 64)
    program->d3d12.rootArgumentMask |= 1ull << parameter;
}

// The reflected root-table builder keeps bounded ordinary ranges first and
// the single unbounded range last. Rebuild compact-arena offsets from that
// same order after all stages have been merged; assigning them while
// iterating stages makes a bounded range after an unbounded one overlap
// the table layout. Geometry remains the dedicated range at element 0.
static void ri_d3d12_assignTableOffsets(struct RIProgram *program, bool sampler) {
  uint32_t offset = 0;
  for (int unboundedPass = 0; unboundedPass != 2; ++unboundedPass) {
    for (ptrdiff_t i = 0; i < arrlen(program->bindingReflection); i++) {
      struct RIProgramBindingReflection *binding = &program->bindingReflection[i];
      if (binding->d3d12Sampler != sampler || binding->d3d12External)
        continue;
      const bool unbounded = binding->isArray && binding->dimCount == 0;
      if ((int)unbounded != unboundedPass)
        continue;
      if (offset > UINT32_MAX - binding->descriptorCount)
        RI_Fatal("Graphics", "RIProgram: reflected D3D12 descriptor table is too large");
      binding->d3d12DescriptorOffset = offset;
      offset += binding->descriptorCount;
    }
  }
}

void ri_program_initialize_d3d12(struct RIProgram *self, struct RIDevice *device,
                                 const struct RIProgramModuleStage *stages, size_t stageCount,
                                 const struct RIBindlessLayout *externalLayouts,
                                 size_t externalLayoutCount, const char *debugName) {
  // The D3D12 PSO caches key on the pipeline desc alone, which is sound only
  // because a program's shaders never change under its own cache. Every
  // reload path installs a fresh RIProgram and defers dispose() on the old
  // one, so this holds -- pin it here rather than paying for a shader-bytes
  // fold in the per-draw cache key.
  RI_Assert(hmlen(self->pipeline) == 0 && hmlen(self->rtPipeline) == 0 &&
            "ri_program_initialize on a program that still owns PSOs; dispose first");
  memset(self->d3d12VertexBindingStrides, 0, sizeof(self->d3d12VertexBindingStrides));
  self->d3d12VertexBindingCount = 0;
  self->d3d12.geometryRootParameter = UINT32_MAX;
  self->d3d12.geometryRangeOffset = UINT32_MAX;
  self->d3d12.geometryRangeCount = 0;
  self->d3d12.pushConstantRootParameter = UINT32_MAX;
  self->d3d12.pushConstantOffset = 0;
  self->d3d12.pushConstantSize = 0;
  // DXIL and its reflection are retained together. No global bytecode hash
  // or borrowed JSON pointer is involved, so duplicate modules and parallel
  // program initialization remain independent and deterministic.
  for (size_t s = 0; s < stageCount; s++) {
    const struct RIProgramModuleStage *init = &stages[s];
    if (init->stage >= RI_PROGRAM_STAGES_MAX) {
      RI_Fatal("Graphics", "RIProgram: D3D12 shader stage index is out of range");
      return;
    }
    const uint8_t format = init->format != RI_SHADER_ARTIFACT_UNKNOWN
                               ? init->format
                               : ri_detect_shader_format(init->data, init->size);
    if (format != RI_SHADER_ARTIFACT_DXIL)
      RI_Fatal("Graphics", "RIProgram: D3D12 program requires DXIL shader artifacts");
    if (!init->artifact || !init->artifact->reflection) {
      RI_Fatal("Graphics",
               "RIProgram: D3D12 shader stage has no retained reflection metadata");
      return;
    }
    // NULL or "" selects "main", as on the Vulkan path.
    const char *entryPoint = (init->entryPoint && *init->entryPoint) ? init->entryPoint : "main";
    const char *wantStage = ri_stageName(init->stage);
    struct RIProgramShaderBinary *bin = &self->shaderBin[init->stage];
    free(bin->buf);
    ri_shader_reflection_release(bin->reflection);
    bin->reflection = NULL;
    bin->buf = (char *)malloc(init->size ? init->size : 1);
    if (!bin->buf) {
      RI_Fatal("Graphics", "RIProgram: out of memory copying DXIL");
      return;
    }
    if (init->size)
      memcpy(bin->buf, init->data, init->size);
    bin->size = init->size;
    const struct RIShaderReflection *document = init->artifact->reflection;
    if (document->json)
      bin->reflection =
          ri_parseShaderReflection(document->json, document->jsonSize, entryPoint, wantStage);
    else
      bin->reflection = ri_shader_reflection_retain(init->artifact->reflection);
    if (!bin->reflection) {
      RI_Fatal("Graphics",
               "RIProgram: DXIL reflection stage is incompatible with requested shader stage");
      return;
    }
    const struct RIShaderArtifactMeta *meta = init->artifact->meta;
    if (meta && ri_shader_artifact_meta_is_library(meta)) {
      // A library's reflection may not state stages at all, so the sidecar's
      // entry map is the authority: the requested (entry, stage) pair must be
      // one the artifact actually declares.
      const char *declared = ri_shader_artifact_meta_stage_for_entry(meta, entryPoint);
      if (!declared || !wantStage || strcmp(declared, wantStage) != 0)
        RI_Fatal("Graphics", "RIProgram: DXIL artifact does not declare entry '%s' at stage '%s'",
                 entryPoint, wantStage ? wantStage : "<unknown>");
      // Declaring the entry is not enough to *run* it: only a state object
      // consumes a lib_6_x container. A graphics or compute PSO needs the
      // single-entry executable the build emits beside the library, which
      // ri_program_load_shader_artifact selects only when the caller names an
      // entry point. Without this, the library bytes reach
      // CreateGraphicsPipelineState and surface as an opaque "Shader version
      // provided: UNRECOGNIZED" from the debug layer -- and as nothing at all
      // without it.
      if (init->stage == RI_PROGRAM_STAGE_VERTEX || init->stage == RI_PROGRAM_STAGE_FRAGMENT ||
          init->stage == RI_PROGRAM_STAGE_COMPUTE)
        RI_Fatal("Graphics",
                 "RIProgram '%s': stage '%s' was given the multi-entry DXIL "
                 "library, which no graphics or compute PSO can consume. "
                 "Pass the entry point to ri_program_load_shader_artifact so it selects "
                 "'<name>.%s.dxil' instead.",
                 debugName ? debugName : "<unnamed program>", wantStage, entryPoint);
    } else if (!wantStage || strcmp(bin->reflection->stage, wantStage) != 0) {
      RI_Fatal("Graphics",
               "RIProgram: DXIL reflection stage is incompatible with requested shader stage");
    }
    snprintf(bin->entryPoint, sizeof(bin->entryPoint), "%s", entryPoint);
  }
  // DXIL carries the authoritative root signature. Deserialize it while the
  // caller-owned stage blob is still available, then retain the COM object
  // on the program; PSO creation and command binding never inspect Vulkan
  // handles or borrow reflection storage.
  // Ray-tracing programs populate none of the raster/compute slots, so the
  // root-signature source is the first populated stage in a fixed priority
  // order rather than a vertex-or-compute pick.
  static const uint8_t kRootStagePriority[] = {
      RI_PROGRAM_STAGE_VERTEX,       RI_PROGRAM_STAGE_COMPUTE, RI_PROGRAM_STAGE_RAYGEN,
      RI_PROGRAM_STAGE_MISS,         RI_PROGRAM_STAGE_CLOSEST_HIT, RI_PROGRAM_STAGE_ANY_HIT,
      RI_PROGRAM_STAGE_INTERSECTION, RI_PROGRAM_STAGE_CALLABLE};
  const struct RIProgramShaderBinary *rootStage = NULL;
  for (size_t i = 0; i < ARRAY_COUNT(kRootStagePriority) && !rootStage; i++)
    if (self->shaderBin[kRootStagePriority[i]].size != 0)
      rootStage = &self->shaderBin[kRootStagePriority[i]];
  if (!rootStage) {
    RI_Fatal("Graphics", "RIProgram: D3D12 program has no shader stages");
    return;
  }
  // A DXR global root signature is a state-object subobject, never an RTS0
  // container part, so ray-tracing programs always take the reflected path.
  const bool rayTracingProgram = self->shaderBin[RI_PROGRAM_STAGE_VERTEX].size == 0 &&
                                 self->shaderBin[RI_PROGRAM_STAGE_COMPUTE].size == 0;
  ID3DBlob *rootBlob = NULL;
  // Not wrapped in D3D12_WrapResult: a container with no RTS0 part is the
  // normal case for any shader without [RootSignature], and the reflected path
  // below handles it. Logging the E_FAIL would print an error-shaped line per
  // program and bury real ones.
  if (rayTracingProgram ||
      FAILED(D3DGetBlobPart(rootStage->buf, rootStage->size, D3D_BLOB_ROOT_SIGNATURE, 0,
                            &rootBlob)) ||
      !rootBlob) {
    if (!ri_create_reflected_d3d12_root_signature(
            device, debugName, self->shaderBin, externalLayouts, externalLayoutCount,
            self->programDescriptors, &self->d3d12.rootSignature,
            &self->d3d12.resourceRootParameter, &self->d3d12.geometryRootParameter,
            &self->d3d12.samplerRootParameter, &self->d3d12.geometryRangeOffset,
            &self->d3d12.geometryRangeCount, &self->d3d12.pushConstantRootParameter,
            &self->d3d12.pushConstantOffset, &self->d3d12.pushConstantSize)) {
      RI_Fatal("Graphics",
               "RIProgram '%s': DXIL has no embedded root signature and "
               "reflection root creation failed",
               debugName ? debugName : "<unnamed program>");
      return;
    }
  }
  ID3D12VersionedRootSignatureDeserializer *deserializer = NULL;
  if (rootBlob && !D3D12_WrapResult(D3D12CreateVersionedRootSignatureDeserializer(
                      ID3D10Blob_GetBufferPointer(rootBlob), ID3D10Blob_GetBufferSize(rootBlob),
                      &IID_ID3D12VersionedRootSignatureDeserializer, (void **)&deserializer))) {
    ID3D10Blob_Release(rootBlob);
    RI_Fatal("Graphics", "RIProgram: DXIL artifact has no usable root signature");
    return;
  }
  const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *rootDesc =
      deserializer
          ? ID3D12VersionedRootSignatureDeserializer_GetUnconvertedRootSignatureDesc(deserializer)
          : NULL;
  bool shaderHasGeometry = false;
  bool shaderHasResources = false;
  bool shaderHasSamplers = false;
  for (size_t stage = 0; stage < RI_PROGRAM_STAGES_MAX; stage++) {
    const struct RIShaderReflection *reflection = self->shaderBin[stage].reflection;
    if (!reflection)
      continue;
    for (ptrdiff_t ri = 0; ri < arrlen(reflection->resources); ri++) {
      const struct RIShaderResourceReflection *r = &reflection->resources[ri];
      if (!r->used || !r->name[0])
        continue;
      const bool geometry = ri_d3d12_isGeometryResource(r);
      shaderHasGeometry |= geometry;
      shaderHasSamplers |= r->registerClass == RI_SHADER_REGISTER_SAMPLER;
      shaderHasResources |= r->registerClass != RI_SHADER_REGISTER_SAMPLER && !geometry;
    }
  }
  ID3DBlob *serializedRoot = NULL;
  ID3DBlob *rootError = NULL;
  bool serialized = !deserializer;
  if (deserializer) {
    serialized = rootDesc && D3D12_WrapResult(D3D12SerializeVersionedRootSignature(
                                 rootDesc, &serializedRoot, &rootError));
  }
  bool rootCreated = !deserializer;
  if (deserializer && serialized && serializedRoot) {
    const HRESULT rootResult = ID3D12Device_CreateRootSignature(
        device->d3d12.device, 0, ID3D10Blob_GetBufferPointer(serializedRoot),
        ID3D10Blob_GetBufferSize(serializedRoot), &IID_ID3D12RootSignature,
        (void **)&self->d3d12.rootSignature);
    rootCreated = D3D12_WrapResult(rootResult);
  }
  if (!rootCreated) {
    ri_log_d3d12_blob("root-signature diagnostics", rootError);
    if (rootError)
      ID3D10Blob_Release(rootError);
    if (serializedRoot)
      ID3D10Blob_Release(serializedRoot);
    if (deserializer)
      ID3D12VersionedRootSignatureDeserializer_Release(deserializer);
    if (rootBlob)
      ID3D10Blob_Release(rootBlob);
    RI_Fatal("Graphics", "RIProgram: failed to create D3D12 root signature");
    return;
  }
  if (serializedRoot)
    ID3D10Blob_Release(serializedRoot);
  if (rootError)
    ID3D10Blob_Release(rootError);
  // An embedded DXIL signature is authoritative, but it must expose the
  // same root-constant contract as reflection. Root-signature changes also
  // invalidate all root parameters on a command list; bindPipeline (or an
  // equivalent root-signature bind) must therefore precede push writes.
  struct RIPushConstantRange embeddedPushRange;
  memset(&embeddedPushRange, 0, sizeof(embeddedPushRange));
  for (size_t stage = 0; stage < RI_PROGRAM_STAGES_MAX; stage++)
    if (self->shaderBin[stage].reflection)
      ri_merge_push_constant_range(&embeddedPushRange, self->shaderBin[stage].reflection,
                                   debugName);
  const bool reflectedPush = embeddedPushRange.present;
  if (deserializer && reflectedPush) {
    if (!ri_d3d12_matchesPush(self, rootDesc, &embeddedPushRange))
      RI_Fatal("Graphics", "RIProgram: embedded D3D12 root signature has no reflected "
                           "push-constant parameter");
  }
  if (!reflectedPush && deserializer) {
    self->d3d12.pushConstantRootParameter = UINT32_MAX;
    self->d3d12.pushConstantOffset = self->d3d12.pushConstantSize = 0;
  }
  if (deserializer) {
    // Embedded signatures are accepted only when one descriptor table
    // covers every reflected resource of each register class.  A class
    // absent from reflection has no table requirement. This keeps the
    // compact descriptor arena offsets compatible with the signature.
    self->d3d12.resourceRootParameter = UINT32_MAX;
    self->d3d12.geometryRootParameter = UINT32_MAX;
    self->d3d12.samplerRootParameter = UINT32_MAX;
    self->d3d12.geometryRangeOffset = UINT32_MAX;
    self->d3d12.geometryRangeCount = 0;
    const UINT parameterCount = ri_d3d12_rootParameterCount(rootDesc);
    for (UINT p = 0; p < parameterCount; ++p) {
      if (ri_d3d12_tableCovers(self, rootDesc, p, false, false))
        self->d3d12.resourceRootParameter = p;
      if (ri_d3d12_tableCovers(self, rootDesc, p, false, true))
        self->d3d12.geometryRootParameter = p;
      if (ri_d3d12_tableCovers(self, rootDesc, p, true, false))
        self->d3d12.samplerRootParameter = p;
    }
    if ((shaderHasResources &&
         !ri_d3d12_validTableParameter(rootDesc, self->d3d12.resourceRootParameter)) ||
        (shaderHasGeometry &&
         !ri_d3d12_validTableParameter(rootDesc, self->d3d12.geometryRootParameter)) ||
        (shaderHasSamplers &&
         !ri_d3d12_validTableParameter(rootDesc, self->d3d12.samplerRootParameter)))
      RI_Fatal("Graphics",
               "RIProgram: embedded D3D12 root signature conflicts with reflected bindings");

    const bool geometryCaptured =
        ri_d3d12_captureGeometryRange(self, rootDesc, self->d3d12.geometryRootParameter);
    if (shaderHasGeometry && !geometryCaptured)
      RI_Fatal("Graphics",
               "RIProgram: embedded D3D12 root signature has no t4/space3 geometry range");
    if (shaderHasGeometry &&
        (self->d3d12.geometryRootParameter == self->d3d12.resourceRootParameter ||
         self->d3d12.geometryRootParameter == self->d3d12.samplerRootParameter))
      RI_Fatal("Graphics",
               "RIProgram: embedded D3D12 geometry range is not in a dedicated root table");
  }
  for (size_t set = 0; set < externalLayoutCount && set < RI_PROGRAM_DESCRIPTOR_SET_MAX; ++set) {
    const struct RIBindlessD3D12Layout *layout = &externalLayouts[set].d3d12;
    struct RIProgramDescriptorSetSlot *slot = &self->programDescriptors[set];
    if (layout->bindingCount != 0) {
      if (layout->rootSignature && layout->rootSignature != self->d3d12.rootSignature)
        RI_Fatal("Graphics",
                 "RIProgram: external D3D12 layout was built for a different root signature");
      slot->isExternal = arrlen(slot->d3d12ExternalTables) != 0;
      slot->d3d12.rootSignature = self->d3d12.rootSignature;
      continue;
    }
    // A null root signature is the global-set wildcard: the set is created
    // before programs and therefore cannot borrow one program's signature.
    // Its table indices are likewise wildcards; the program supplies the
    // indices when binding while geometry metadata remains validated.
    if (!layout->rootSignature &&
        (layout->geometryRangeCount != UINT_MAX || layout->geometryRangeOffset != 0))
      continue;
    // The command list binds this program's root signature before setting
    // the external tables.  A caller-owned layout is therefore compatible
    // only when it was built for this exact signature and exposes the same
    // table/geometry contract; equivalent-looking parameter indices are not
    // sufficient because descriptor ranges are part of the root signature.
    if ((layout->rootSignature && layout->rootSignature != self->d3d12.rootSignature) ||
        (layout->rootSignature && shaderHasResources &&
         !ri_d3d12_validTableParameter(rootDesc, layout->resourceRootParameter)) ||
        (layout->rootSignature && shaderHasGeometry &&
         !ri_d3d12_validTableParameter(rootDesc, layout->geometryRootParameter)) ||
        (layout->rootSignature && shaderHasSamplers &&
         !ri_d3d12_validTableParameter(rootDesc, layout->samplerRootParameter)) ||
        (layout->rootSignature &&
         layout->resourceRootParameter != self->d3d12.resourceRootParameter) ||
        (layout->rootSignature &&
         layout->geometryRootParameter != self->d3d12.geometryRootParameter) ||
        (layout->rootSignature &&
         layout->samplerRootParameter != self->d3d12.samplerRootParameter) ||
        (layout->rootSignature && shaderHasGeometry &&
         (layout->geometryRootParameter == layout->resourceRootParameter ||
          layout->geometryRootParameter == layout->samplerRootParameter)) ||
        (shaderHasGeometry && (layout->geometryRangeOffset != 0 ||
                               layout->geometryRangeCount != self->d3d12.geometryRangeCount)))
      RI_Fatal("Graphics",
               "RIProgram: external D3D12 layout is incompatible with the program root signature");
    slot->isExternal = true;
    slot->d3d12.rootSignature = self->d3d12.rootSignature;
    slot->d3d12.resourceRootParameter = self->d3d12.resourceRootParameter;
    slot->d3d12.geometryRootParameter = self->d3d12.geometryRootParameter;
    slot->d3d12.samplerRootParameter = self->d3d12.samplerRootParameter;
    slot->d3d12.geometryRangeOffset = layout->geometryRangeOffset;
  }
  if (deserializer)
    ID3D12VersionedRootSignatureDeserializer_Release(deserializer);
  if (rootBlob)
    ID3D10Blob_Release(rootBlob);
  rootDesc = NULL; // owned by the deserializer
  // Root parameters this program's shaders genuinely read. A table the
  // signature declares but no shader touches is left out, so an unused one
  // never trips the draw-time check. Parameters past 63 are not tracked.
  {
    self->d3d12.rootArgumentMask = 0;
    ri_d3d12_requireRootArgument(self, self->d3d12.resourceRootParameter, shaderHasResources);
    ri_d3d12_requireRootArgument(self, self->d3d12.samplerRootParameter, shaderHasSamplers);
    ri_d3d12_requireRootArgument(self, self->d3d12.geometryRootParameter, shaderHasGeometry);
    ri_d3d12_requireRootArgument(self, self->d3d12.pushConstantRootParameter,
                                 self->d3d12.pushConstantSize != 0);
    for (size_t set = 0; set < RI_PROGRAM_DESCRIPTOR_SET_MAX; set++) {
      const struct RIProgramDescriptorSetSlot *slot = &self->programDescriptors[set];
      for (ptrdiff_t t = 0; t < arrlen(slot->d3d12ExternalTables); t++)
        ri_d3d12_requireRootArgument(self, slot->d3d12ExternalTables[t].rootParameter, true);
    }
  }
  // Carry JSON reflection into the backend-neutral lookup table as well.
  // This closes the transport gap for descriptor-name/slot matching on
  // D3D12 without asking SPIRV-Reflect to parse DXIL.
  const struct RIShaderResourceReflection **mergedResources = NULL; // stb_ds
  for (size_t stage = 0; stage < RI_PROGRAM_STAGES_MAX; stage++) {
    const struct RIShaderReflection *reflection = self->shaderBin[stage].reflection;
    if (!reflection)
      continue;
    if (reflection->pushConstants.present)
      self->hasPushConstant = true;
    for (ptrdiff_t ri = 0; ri < arrlen(reflection->resources); ri++) {
      const struct RIShaderResourceReflection *resource = &reflection->resources[ri];
      if (!resource->used || !resource->name[0])
        continue;
      const struct RIShaderResourceReflection *prior =
          ri_d3d12_findMerged(mergedResources, resource->name);
      if (!prior)
        arrput(mergedResources, resource);
      else if (ri_d3d12_shapeConflict(prior, resource))
        RI_Fatal("Graphics",
                 "RIProgram: conflicting reflected D3D12 resource '%s' across shader stages",
                 resource->name);
      const struct DescriptorBindingID id = CreateDescriptorBindingID(resource->name);
      struct RIProgramBindingReflection *it = NULL;
      for (ptrdiff_t b = 0; b < arrlen(self->bindingReflection) && !it; b++)
        if (self->bindingReflection[b].hash == id.hash)
          it = &self->bindingReflection[b];
      const bool newReflection = it == NULL;
      if (newReflection) {
        struct RIProgramBindingReflection empty;
        memset(&empty, 0, sizeof(empty));
        arrput(self->bindingReflection, empty);
        it = &self->bindingReflection[arrlen(self->bindingReflection) - 1];
      }
      uint32_t externalSet = UINT32_MAX;
      const struct RIBindlessD3D12Binding *externalBinding = ri_d3d12_findExternal(
          externalLayouts, externalLayoutCount, resource, false, &externalSet);
      const uint32_t logicalSet =
          externalBinding ? externalSet : RI_MIN(resource->registerSpace, 7u);
      const uint32_t logicalBinding =
          externalBinding ? externalBinding->binding : resource->registerIndex;
      const bool isArray = resource->unbounded || resource->arrayCount > 1;
      const uint32_t descriptorCount = RI_MAX(1u, resource->arrayCount);
      if (resource->registerClass == RI_SHADER_REGISTER_UNKNOWN)
        RI_Fatal("Graphics", "RIProgram: conflicting D3D12 reflection register class");
      const uint8_t registerClass = ri_d3d12_reflectedClass(resource->registerClass);
      // Soma overwrites the entry and then compares it against the same values,
      // which can never differ; compare against what an earlier stage recorded.
      if (!newReflection &&
          (it->registerClass != registerClass ||
           it->baseRegisterIndex != (uint16_t)RI_MIN(logicalBinding, (uint32_t)UINT16_MAX) ||
           it->set != (logicalSet & 7u) || it->descriptorCount != descriptorCount ||
           (bool)it->isArray != isArray)) {
        RI_Fatal("Graphics",
                 "RIProgram: conflicting reflected D3D12 binding '%s' across shader stages",
                 resource->name);
      }
      it->hash = id.hash;
      it->set = (uint16_t)logicalSet;
      it->baseRegisterIndex = (uint16_t)RI_MIN(logicalBinding, (uint32_t)UINT16_MAX);
      it->isArray = isArray;
      it->dimCount = (uint16_t)RI_MIN(resource->unbounded ? 0u : resource->arrayCount, 255u);
      it->registerClass = registerClass;
      it->d3d12Sampler = registerClass == RI_BINDLESS_REGISTER_SAMPLER;
      it->descriptorCount = descriptorCount;
      it->d3d12External = externalBinding != NULL;
      it->d3d12ExternalSet = externalBinding ? (uint8_t)externalSet : UINT8_MAX;
#if !defined(NDEBUG)
      snprintf(it->debugName, sizeof(it->debugName), "%s", resource->name);
#endif
    }
  }
  arrfree(mergedResources);

  ri_d3d12_assignTableOffsets(self, false);
  ri_d3d12_assignTableOffsets(self, true);
}

void ri_program_dispose_d3d12(struct RIProgram *self, struct RIDevice *device) {
  const struct RIDescriptorArenaFence retire = ri_d3d12_program_retire_fence(device);
  const ptrdiff_t cacheCount = arrlen(self->d3d12DescriptorCache);
  for (ptrdiff_t i = 0; i < cacheCount; i++) {
    struct RIProgramD3D12DescriptorCacheEntry *entry = &self->d3d12DescriptorCache[i];
    // Drop the references the entry retained for its bound resources.
    for (ptrdiff_t r = 0; r < arrlen(entry->resources); r++)
      if (entry->resources[r])
        ID3D12Resource_Release(entry->resources[r]);
    for (ptrdiff_t a = 0; a < arrlen(entry->allocations); a++)
      if (entry->allocations[a])
        ri_d3d12ma_allocation_release(entry->allocations[a]);
    arrfree(entry->resources);
    arrfree(entry->allocations);
    releaseDescriptorArena(device, &entry->allocation, &retire);
    releaseSamplerTableArena(device, entry->samplerKey, &retire);
  }
  if (cacheCount)
    InterlockedExchangeAdd(&g_riD3D12DescriptorCacheEntries, -(LONG)cacheCount);
  arrfree(self->d3d12DescriptorCache);
  self->d3d12DescriptorCache = NULL;
  hmfree(self->d3d12DescriptorIndex);
  self->d3d12DescriptorIndex = NULL;
  self->d3d12DescriptorRecycleCursor = 0;
  self->d3d12ArenaExhaustedReported = false;
  for (ptrdiff_t i = 0; i < hmlen(self->pipeline); i++) {
    struct RIProgramPipelineSlot *slot = &self->pipeline[i].value;
    if (slot->d3d12.handle) {
      ID3D12PipelineState_Release(slot->d3d12.handle);
      slot->d3d12.handle = NULL;
    }
    slot->d3d12.topology = 0;
  }
  hmfree(self->pipeline);
  self->pipeline = NULL;
  if (self->d3d12.rootSignature) {
    ID3D12RootSignature_Release(self->d3d12.rootSignature);
    self->d3d12.rootSignature = NULL;
  }
  memset(self->d3d12VertexBindingStrides, 0, sizeof(self->d3d12VertexBindingStrides));
  self->d3d12VertexBindingCount = 0;
  for (ptrdiff_t i = 0; i < hmlen(self->rtPipeline); i++) {
    struct RIProgramRTPipelineSlot *slot = &self->rtPipeline[i].value;
    if (slot->d3d12.handle) {
      ID3D12StateObject_Release(slot->d3d12.handle);
      slot->d3d12.handle = NULL;
    }
    // Through ri_buffer_dispose rather than releasing the resource here, so
    // the D3D12 buffer registration is retired with it.
    ri_buffer_dispose(&slot->sbt, device);
  }
  hmfree(self->rtPipeline);
  self->rtPipeline = NULL;

  // What C++ destructors do in Soma, and the backend-neutral tail of
  // ri_program_dispose (which returns right after this call).
  for (size_t i = 0; i < RI_PROGRAM_DESCRIPTOR_SET_MAX; i++) {
    struct RIProgramDescriptorSetSlot *slot = &self->programDescriptors[i];
    arrfree(slot->d3d12ExternalTables);
    memset(slot, 0, sizeof(*slot));
  }
  for (size_t i = 0; i < RI_PROGRAM_STAGES_MAX; i++) {
    free(self->shaderBin[i].buf);
    ri_shader_reflection_release(self->shaderBin[i].reflection);
    memset(&self->shaderBin[i], 0, sizeof(self->shaderBin[i]));
  }
  arrfree(self->bindingReflection);
  self->bindingReflection = NULL;
  memset(&self->d3d12, 0, sizeof(self->d3d12));
  self->vertex_input_mask = 0;
  self->hasPushConstant = false;
  self->device = NULL;
}

#endif // DEVICE_IMPL_D3D12
