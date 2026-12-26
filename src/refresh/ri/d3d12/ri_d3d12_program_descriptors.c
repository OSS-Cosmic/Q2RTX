// The D3D12 block of RIProgram::bindDescriptors (Soma RIProgram.cpp). The lambdas
// of the original (lookup, reflectedResource, bindingLabel, validBinding,
// writeEntry) are the static functions below; what they captured travels in
// struct RID3D12BindContext.
#include "ri_d3d12_program_internal.h"

#if (DEVICE_IMPL_D3D12)

#include "ri_config.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Soma routes these through ValidationFailed(); RI logs validation errors and
// carries on (the caller returns without binding).
#define RI_D3D12_ValidationFailed(...) ri_log(RI_LOG_ERROR, __VA_ARGS__)

struct RID3D12BindContext {
  struct RIProgram *program;
  struct RIDevice *device;
  const struct RIProgramDescriptorBinding *bindings;
  size_t bindingCount;
};

static const struct RIProgramBindingReflection *
ri_d3d12_bind_lookup(const struct RID3D12BindContext *ctx,
                     const struct RIProgramDescriptorBinding *b) {
  return b->useSlot ? ri_program_find_reflection_by_slot(ctx->program, b->slotSet, b->slotBinding)
                    : ri_program_find_reflection(ctx->program, &b->handle);
}

// Returns `storage` filled in, or NULL when the binding has no Slang reflection.
static const struct RID3D12ReflectedResource *
ri_d3d12_bind_reflected_resource(const struct RID3D12BindContext *ctx,
                                 const struct RIProgramBindingReflection *binding,
                                 struct RID3D12ReflectedResource *storage) {
  if (!binding)
    return NULL;
  if (!ri_program_d3d12_reflected_resource(ctx->program, binding, storage))
    return NULL;
  if (!storage->type)
    storage->type = "";
  return storage;
}

struct RID3D12BindingLabel {
  char text[192];
};

// Names the offending binding for the diagnostics below. Callers identify a
// binding either by reflected name (hashed into `handle`, so unrecoverable
// here) or by an explicit (set, binding) slot, hence the two shapes. The
// reflected name is only retained in debug builds.
static const char *ri_d3d12_binding_label(struct RID3D12BindingLabel *out, size_t index,
                                          const struct RIProgramDescriptorBinding *binding,
                                          const struct RIProgramBindingReflection *r) {
  size_t used = 0;
  int n = snprintf(out->text, sizeof(out->text), "binding %zu", index);
  if (n > 0)
    used = RI_MIN((size_t)n, sizeof(out->text) - 1);
  if (binding->useSlot) {
    n = snprintf(out->text + used, sizeof(out->text) - used, " (set %u, slot %u)",
                 binding->slotSet, binding->slotBinding);
    if (n > 0)
      used = RI_MIN(used + (size_t)n, sizeof(out->text) - 1);
  }
  if (r) {
    n = snprintf(out->text + used, sizeof(out->text) - used,
                 " [register class %u, base register %u]", (unsigned)r->registerClass,
                 (unsigned)r->baseRegisterIndex);
    if (n > 0)
      used = RI_MIN(used + (size_t)n, sizeof(out->text) - 1);
  }
#if !defined(NDEBUG)
  if (r && r->debugName[0]) {
    n = snprintf(out->text + used, sizeof(out->text) - used, " '%s'", r->debugName);
    if (n > 0)
      used = RI_MIN(used + (size_t)n, sizeof(out->text) - 1);
  }
#endif
  (void)used;
  return out->text;
}

static bool ri_d3d12_valid_binding(const struct RID3D12BindContext *ctx, size_t index,
                                   const struct RIProgramDescriptorBinding *binding,
                                   const struct RIProgramBindingReflection *r) {
  struct RID3D12BindingLabel label;
  if (!r || ri_descriptor_is_empty(&binding->descriptor))
    return true;
  if (r->d3d12External) {
    RI_D3D12_ValidationFailed("RIProgram: %s: external D3D12 descriptors must be written through "
                              "the bindless set\n",
                              ri_d3d12_binding_label(&label, index, binding, r));
    return false;
  }
  const struct RIDescriptor *d = &binding->descriptor;
  const uint8_t expected = r->registerClass;
  const bool classOk =
      (d->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER && expected == RI_BINDLESS_REGISTER_CBV) ||
      (d->type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
       (expected == RI_BINDLESS_REGISTER_SRV || expected == RI_BINDLESS_REGISTER_UAV)) ||
      (d->type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE && expected == RI_BINDLESS_REGISTER_SRV) ||
      (d->type == RI_DESCRIPTOR_TYPE_STORAGE_IMAGE && expected == RI_BINDLESS_REGISTER_UAV) ||
      (d->type == RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE &&
       expected == RI_BINDLESS_REGISTER_SRV) ||
      (d->type == RI_DESCRIPTOR_TYPE_SAMPLER && expected == RI_BINDLESS_REGISTER_SAMPLER);
  const uint32_t count = RI_MAX(1u, r->descriptorCount);
  const bool elementOk = r->isArray ? binding->registerOffset < count : binding->registerOffset == 0;
  if (!classOk || !elementOk) {
    RI_D3D12_ValidationFailed(
        "RIProgram: %s: D3D12 descriptor does not match the reflected %s "
        "(descriptor type %u, reflected register class %u, register offset "
        "%u, reflected count %u)\n",
        ri_d3d12_binding_label(&label, index, binding, r),
        !classOk ? "register class" : "array element", (unsigned)d->type, (unsigned)expected,
        binding->registerOffset, count);
    return false;
  }
  if (d->type == RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE) {
    if (d->payload.accel.gpuVA == 0) {
      RI_D3D12_ValidationFailed("RIProgram: %s: D3D12 acceleration-structure descriptor has a "
                                "null GPU address; the structure has not been built\n",
                                ri_d3d12_binding_label(&label, index, binding, r));
      return false;
    }
    return true;
  }
  if (d->type == RI_DESCRIPTOR_TYPE_SAMPLER) {
    if (d->payload.sampler.initialized == 0 ||
        d->payload.sampler.d3d12Desc.MaxLOD < d->payload.sampler.d3d12Desc.MinLOD) {
      RI_D3D12_ValidationFailed("RIProgram: %s: D3D12 sampler descriptor is %s\n",
                                ri_d3d12_binding_label(&label, index, binding, r),
                                d->payload.sampler.initialized == 0
                                    ? "uninitialized"
                                    : "inverted (MaxLOD < MinLOD)");
      return false;
    }
    return true;
  }
  if (d->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER || d->type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
    ID3D12Resource *resource = d->payload.buffer.nativeResource;
    if (!resource || !d->payload.buffer.size || !d->payload.buffer.range ||
        d->payload.buffer.offset > UINT64_MAX - d->payload.buffer.range) {
      RI_D3D12_ValidationFailed("RIProgram: %s: D3D12 buffer descriptor payload is invalid "
                                "(resource %p, size %llu, range %llu, offset %llu)\n",
                                ri_d3d12_binding_label(&label, index, binding, r),
                                (void *)resource, (unsigned long long)d->payload.buffer.size,
                                (unsigned long long)d->payload.buffer.range,
                                (unsigned long long)d->payload.buffer.offset);
      return false;
    }
    const bool cbvRoundable = d->payload.buffer.range <= UINT64_MAX - 255u;
    const uint64_t cbvSize =
        cbvRoundable ? ((d->payload.buffer.range + 255u) & ~(UINT64)255u) : 0;
    struct RID3D12ReflectedResource srStorage;
    const struct RID3D12ReflectedResource *sr =
        ri_d3d12_bind_reflected_resource(ctx, r, &srStorage);
    struct RID3D12BufferShape shape = {false, 0};
    const bool bufferShapeOk =
        d->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            ? (!d->payload.buffer.raw && !d->payload.buffer.structured)
            : ri_d3d12_resolveBufferShape(sr, &d->payload.buffer, &shape);
    const uint64_t elementSize =
        d->type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER ? (shape.raw ? 4 : shape.stride) : 0;
    const uint64_t firstElement = elementSize ? d->payload.buffer.offset / elementSize : 0;
    const uint64_t elementCount = elementSize ? d->payload.buffer.range / elementSize : 0;
    const bool boundOk = d->payload.buffer.offset <= d->payload.buffer.size &&
                         d->payload.buffer.range <= d->payload.buffer.size - d->payload.buffer.offset;
    const bool cbvOk =
        d->type != RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
        (d->payload.buffer.offset % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 0 &&
         cbvSize != 0 && cbvSize <= UINT_MAX && d->payload.buffer.offset <= d->payload.buffer.size &&
         cbvSize <= d->payload.buffer.size - d->payload.buffer.offset);
    const bool elementsOk = d->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                            (elementSize != 0 && firstElement <= UINT_MAX && elementCount != 0 &&
                             elementCount <= UINT_MAX);
    if (!boundOk || !cbvOk || !elementsOk || !bufferShapeOk) {
      RI_D3D12_ValidationFailed(
          "RIProgram: %s: D3D12 buffer descriptor %s (size %llu, offset "
          "%llu, range %llu, element size %llu, first element %llu, "
          "element count %llu)\n",
          ri_d3d12_binding_label(&label, index, binding, r),
          !boundOk      ? "range falls outside the buffer"
          : !cbvOk      ? "is a CBV with a misaligned or out-of-bounds range"
          : !elementsOk ? "has a zero or out-of-range element count"
                        : "shape does not match the reflected resource",
          (unsigned long long)d->payload.buffer.size, (unsigned long long)d->payload.buffer.offset,
          (unsigned long long)d->payload.buffer.range, (unsigned long long)elementSize,
          (unsigned long long)firstElement, (unsigned long long)elementCount);
      return false;
    }
    return true;
  }
  const struct RIDescriptorTexturePayload *texture = &d->payload.texture;
  ID3D12Resource *resource = texture->nativeResource;
  if (!resource || texture->nativeFormat == DXGI_FORMAT_UNKNOWN || !texture->mipNum ||
      !texture->layerNum) {
    RI_D3D12_ValidationFailed("RIProgram: %s: D3D12 image descriptor payload is invalid "
                              "(resource %p, format %u, mipNum %u, layerNum %u)\n",
                              ri_d3d12_binding_label(&label, index, binding, r), (void *)resource,
                              (unsigned)texture->nativeFormat, (unsigned)texture->mipNum,
                              (unsigned)texture->layerNum);
    return false;
  }
  D3D12_RESOURCE_DESC rd;
  ID3D12Resource_GetDesc(resource, &rd);
  const bool sampled = d->type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  D3D12_SHADER_RESOURCE_VIEW_DESC srv;
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav;
  memset(&srv, 0, sizeof(srv));
  memset(&uav, 0, sizeof(uav));
  const bool viewOk = sampled ? ri_d3d12_texture_view(&srv, texture)
                              : ri_d3d12_texture_uav(&uav, texture, resource);
  // A simultaneous-access texture holds its layout at COMMON, which is the
  // one layout admitting SRV reads and UAV writes at once -- that is the
  // whole reason for the flag (see ri_d3d12_barrier.c's texture-barrier
  // loop). Such a texture is therefore legitimately sampled from a combined
  // read+write state like GENERAL, which no ordinary texture may do. This
  // is deliberately narrow: it is not a general escape from the state rules
  // below, only a recognition of the resource class that opts into them.
  const bool simultaneous = (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) != 0;
  const bool stateOk =
      sampled ? simultaneous ||
                    ((texture->state & RI_RESOURCE_STATE_SHADER_RESOURCE) != 0 &&
                     (texture->state &
                      (RI_RESOURCE_STATE_STORAGE_READ | RI_RESOURCE_STATE_STORAGE_WRITE |
                       RI_RESOURCE_STATE_COPY_DST | RI_RESOURCE_STATE_COPY_SRC)) == 0)
              : (texture->state &
                 (RI_RESOURCE_STATE_GENERAL | RI_RESOURCE_STATE_STORAGE_READ |
                  RI_RESOURCE_STATE_STORAGE_WRITE | RI_RESOURCE_STATE_UNORDERED_ACCESS)) != 0;
  const enum RITextureViewType_e viewType = (enum RITextureViewType_e)texture->viewType;
  const bool resourceDimensionOk =
      ((rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) &&
       (viewType == RI_VIEWTYPE_SHADER_RESOURCE_1D ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_1D_ARRAY ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D_ARRAY)) ||
      ((rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D) &&
       (viewType == RI_VIEWTYPE_SHADER_RESOURCE_2D ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_CUBE ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_CUBE_ARRAY ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D_ARRAY)) ||
      ((rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) &&
       (viewType == RI_VIEWTYPE_SHADER_RESOURCE_3D ||
        viewType == RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_3D));
  const bool is3D = rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  const bool layerRangeOk = is3D ? (texture->baseLayer == 0 && texture->layerNum == 1)
                                 : (texture->baseLayer < rd.DepthOrArraySize &&
                                    texture->layerNum <= rd.DepthOrArraySize - texture->baseLayer);
  const bool mipRangeOk =
      texture->baseMip < rd.MipLevels && texture->mipNum <= rd.MipLevels - texture->baseMip;
  if (!stateOk || !mipRangeOk || !layerRangeOk || !viewOk || !resourceDimensionOk) {
    // Report which condition failed. These six used to collapse into one
    // "format/state/range is invalid", which said nothing about which of
    // them tripped and made the NRD failure far harder to place than it
    // needed to be.
    RI_D3D12_ValidationFailed(
        "RIProgram: %s: D3D12 image view is invalid -- %s (descriptor %s, "
        "resource state 0x%x, view type %u, mips %u+%u of %u, layers %u+%u "
        "of %u, resource dimension %u%s)\n",
        ri_d3d12_binding_label(&label, index, binding, r),
        !stateOk        ? "resource state does not permit this access"
        : !mipRangeOk   ? "mip range falls outside the resource"
        : !layerRangeOk ? "layer range falls outside the resource"
        : !viewOk       ? "the view description could not be built"
                        : "view type does not match the resource dimension",
        sampled ? "sampled" : "storage", (unsigned)texture->state, (unsigned)viewType,
        (unsigned)texture->baseMip, (unsigned)texture->mipNum, (unsigned)rd.MipLevels,
        (unsigned)texture->baseLayer, (unsigned)texture->layerNum, (unsigned)rd.DepthOrArraySize,
        (unsigned)rd.Dimension, simultaneous ? ", simultaneous-access" : "");
    return false;
  }
  const D3D12_RESOURCE_FLAGS required =
      sampled ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if ((sampled && (rd.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) ||
      (required && !(rd.Flags & required))) {
    RI_D3D12_ValidationFailed("RIProgram: %s: D3D12 image resource usage is incompatible with a "
                              "%s descriptor -- the texture was created %s (resource flags "
                              "0x%x)\n",
                              ri_d3d12_binding_label(&label, index, binding, r),
                              sampled ? "sampled" : "storage",
                              sampled ? "with DENY_SHADER_RESOURCE (a depth-stencil texture "
                                        "lacking RI_USAGE_SHADER_RESOURCE)"
                                      : "without ALLOW_UNORDERED_ACCESS (missing "
                                        "RI_USAGE_SHADER_RESOURCE_STORAGE)",
                              (unsigned)rd.Flags);
    return false;
  }
  return true;
}

// The typed null descriptor of one reflected, non-sampler slot.
static void ri_d3d12_write_reflected_null(const struct RID3D12BindContext *ctx,
                                          const struct RIProgramBindingReflection *r,
                                          D3D12_CPU_DESCRIPTOR_HANDLE cpu) {
  ID3D12Device *d3dDevice = ctx->device->d3d12.device;
  switch (r->registerClass) {
  case RI_BINDLESS_REGISTER_CBV: {
    D3D12_CONSTANT_BUFFER_VIEW_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.BufferLocation = 0;
    desc.SizeInBytes = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
    ID3D12Device_CreateConstantBufferView(d3dDevice, &desc, cpu);
  } break;
  case RI_BINDLESS_REGISTER_UAV: {
    D3D12_UNORDERED_ACCESS_VIEW_DESC desc;
    memset(&desc, 0, sizeof(desc));
    struct RID3D12ReflectedResource srStorage;
    const struct RID3D12ReflectedResource *sr =
        ri_d3d12_bind_reflected_resource(ctx, r, &srStorage);
    const char *type = sr ? sr->type : "";
    if (strstr(type, "1D"))
      desc.ViewDimension =
          r->isArray ? D3D12_UAV_DIMENSION_TEXTURE1DARRAY : D3D12_UAV_DIMENSION_TEXTURE1D;
    else if (strstr(type, "3D"))
      desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
    else if (strstr(type, "2D"))
      desc.ViewDimension =
          r->isArray ? D3D12_UAV_DIMENSION_TEXTURE2DARRAY : D3D12_UAV_DIMENSION_TEXTURE2D;
    else {
      desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      desc.Format = DXGI_FORMAT_R32_TYPELESS;
      desc.Buffer.NumElements = 1;
      desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    }
    if (desc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER) {
      desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      if (desc.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE1DARRAY)
        desc.Texture1DArray.ArraySize = 1;
      else if (desc.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
        desc.Texture2DArray.ArraySize = 1;
      else if (desc.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE3D)
        desc.Texture3D.WSize = 1;
    }
    ID3D12Device_CreateUnorderedAccessView(d3dDevice, NULL, NULL, &desc, cpu);
    break;
  }
  default: {
    D3D12_SHADER_RESOURCE_VIEW_DESC desc;
    memset(&desc, 0, sizeof(desc));
    struct RID3D12ReflectedResource srStorage;
    const struct RID3D12ReflectedResource *sr =
        ri_d3d12_bind_reflected_resource(ctx, r, &srStorage);
    const char *type = sr ? sr->type : "";
    if (strstr(type, "cube") || strstr(type, "Cube"))
      desc.ViewDimension =
          r->isArray ? D3D12_SRV_DIMENSION_TEXTURECUBEARRAY : D3D12_SRV_DIMENSION_TEXTURECUBE;
    else if (strstr(type, "1D"))
      desc.ViewDimension =
          r->isArray ? D3D12_SRV_DIMENSION_TEXTURE1DARRAY : D3D12_SRV_DIMENSION_TEXTURE1D;
    else if (strstr(type, "3D"))
      desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    else if (strstr(type, "2D"))
      desc.ViewDimension =
          r->isArray ? D3D12_SRV_DIMENSION_TEXTURE2DARRAY : D3D12_SRV_DIMENSION_TEXTURE2D;
    else {
      desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      desc.Format = DXGI_FORMAT_R32_TYPELESS;
      desc.Buffer.NumElements = 1;
      desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    }
    if (desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER)
      desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    switch (desc.ViewDimension) {
    case D3D12_SRV_DIMENSION_TEXTURE1D:
      desc.Texture1D.MipLevels = 1;
      break;
    case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:
      desc.Texture1DArray.MipLevels = 1;
      desc.Texture1DArray.ArraySize = 1;
      break;
    case D3D12_SRV_DIMENSION_TEXTURE2D:
      desc.Texture2D.MipLevels = 1;
      break;
    case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
      desc.Texture2DArray.MipLevels = 1;
      desc.Texture2DArray.ArraySize = 1;
      break;
    case D3D12_SRV_DIMENSION_TEXTURECUBE:
      desc.TextureCube.MipLevels = 1;
      break;
    case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
      desc.TextureCubeArray.MipLevels = 1;
      desc.TextureCubeArray.NumCubes = 1;
      break;
    case D3D12_SRV_DIMENSION_TEXTURE3D:
      desc.Texture3D.MipLevels = 1;
      break;
    default:
      break;
    }
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    ID3D12Device_CreateShaderResourceView(d3dDevice, NULL, &desc, cpu);
    break;
  }
  }
}

// Writes the supplied payloads over the null descriptors and collects the sampler
// descs. Split from ri_d3d12_write_entry so that function owns `samplerDescs`.
static bool ri_d3d12_write_entry_payloads(const struct RID3D12BindContext *ctx,
                                          struct RIProgramD3D12DescriptorCacheEntry *entry,
                                          ID3D12DescriptorHeap *rh, uint32_t rs,
                                          D3D12_SAMPLER_DESC *samplerDescs) {
  ID3D12Device *d3dDevice = ctx->device->d3d12.device;
  for (size_t i = 0; i < ctx->bindingCount; ++i) {
    const struct RIProgramDescriptorBinding *b = &ctx->bindings[i];
    const struct RIProgramBindingReflection *r = ri_d3d12_bind_lookup(ctx, b);
    const struct RIDescriptor *d = &b->descriptor;
    if (!r || ri_descriptor_is_empty(d))
      continue;
    if (b->registerOffset >= RI_MAX(1u, r->descriptorCount) ||
        r->d3d12DescriptorOffset > UINT32_MAX - b->registerOffset ||
        r->d3d12DescriptorOffset + b->registerOffset >=
            (r->d3d12Sampler ? entry->samplerCount : entry->allocation.resourceCount)) {
      RI_Error("Graphics", false,
               "RIProgram: D3D12 reflected descriptor offset exceeds "
               "allocated table");
      return false;
    }
    const uint32_t n = r->d3d12DescriptorOffset + b->registerOffset;
    if (r->d3d12Sampler) {
      if (d->type != RI_DESCRIPTOR_TYPE_SAMPLER) {
        RI_Error("Graphics", false,
                 "RIProgram: D3D12 sampler binding has incompatible "
                 "descriptor");
        return false;
      }
      samplerDescs[n] = d->payload.sampler.d3d12Desc;
    } else {
      D3D12_CPU_DESCRIPTOR_HANDLE cpu =
          ri_d3d12_cpu(rh, entry->allocation.resourceOffset + n, rs);
      ID3D12Resource *resource = d->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                                         d->type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                     ? d->payload.buffer.nativeResource
                                     : d->payload.texture.nativeResource;
      if (d->type == RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v;
        memset(&v, 0, sizeof(v));
        v.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.RaytracingAccelerationStructure.Location = d->payload.accel.gpuVA;
        ID3D12Device_CreateShaderResourceView(d3dDevice, NULL, &v, cpu);
      } else if (d->type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v;
        if (!ri_d3d12_texture_view(&v, &d->payload.texture)) {
          RI_Error("Graphics", false, "RIProgram: invalid D3D12 sampled-image view payload");
          return false;
        }
        ID3D12Device_CreateShaderResourceView(d3dDevice, resource, &v, cpu);
      } else if (d->type == RI_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC v;
        if (!ri_d3d12_texture_uav(&v, &d->payload.texture, resource)) {
          RI_Error("Graphics", false, "RIProgram: invalid D3D12 storage-image view payload");
          return false;
        }
        ID3D12Device_CreateUnorderedAccessView(d3dDevice, resource, NULL, &v, cpu);
      } else if (!resource) {
        RI_Error("Graphics", false, "RIProgram: D3D12 descriptor has no native resource payload");
        return false;
      } else if (d->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
        D3D12_CONSTANT_BUFFER_VIEW_DESC v = {
            ID3D12Resource_GetGPUVirtualAddress(resource) + d->payload.buffer.offset,
            (UINT)((d->payload.buffer.range + 255) & ~(UINT64)255)};
        ID3D12Device_CreateConstantBufferView(d3dDevice, &v, cpu);
      } else if (d->type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
        struct RID3D12BufferShape shape = {false, 0};
        struct RID3D12ReflectedResource srStorage;
        if (!ri_d3d12_resolveBufferShape(ri_d3d12_bind_reflected_resource(ctx, r, &srStorage),
                                         &d->payload.buffer, &shape))
          return false;
        const UINT first = (UINT)(d->payload.buffer.offset / (shape.raw ? 4 : shape.stride));
        const UINT elements = (UINT)(d->payload.buffer.range / (shape.raw ? 4 : shape.stride));
        if (r->registerClass == RI_BINDLESS_REGISTER_SRV) {
          D3D12_SHADER_RESOURCE_VIEW_DESC v;
          memset(&v, 0, sizeof(v));
          v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
          v.Format = shape.raw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
          v.Buffer.FirstElement = first;
          v.Buffer.NumElements = elements;
          v.Buffer.StructureByteStride = shape.raw ? 0 : shape.stride;
          v.Buffer.Flags = shape.raw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
          v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
          ID3D12Device_CreateShaderResourceView(d3dDevice, resource, &v, cpu);
        } else {
          D3D12_UNORDERED_ACCESS_VIEW_DESC v;
          memset(&v, 0, sizeof(v));
          v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
          v.Format = shape.raw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
          v.Buffer.FirstElement = first;
          v.Buffer.NumElements = elements;
          v.Buffer.StructureByteStride = shape.raw ? 0 : shape.stride;
          v.Buffer.Flags = shape.raw ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
          RI_Assert(ri_d3d12_bufferAllowsUav(resource),
                    "RIProgram: storage buffer bound as a UAV was created without UAV support "
                    "(host-mapped buffers are read-only)");
          ID3D12Device_CreateUnorderedAccessView(d3dDevice, resource, NULL, &v, cpu);
        }
      } else {
        RI_Error("Graphics", false, "RIProgram: unsupported D3D12 descriptor payload type");
        return false;
      }
    }
  }
  return true;
}

// Writes the full table (null descriptors, then the supplied payloads) into
// the entry's arena range and retains the bound resources. Used for both
// fresh and recycled entries; on failure the caller drops the entry.
static bool ri_d3d12_write_entry(const struct RID3D12BindContext *ctx,
                                 struct RIProgramD3D12DescriptorCacheEntry *entry) {
  struct RIProgram *self = ctx->program;
  struct RIDevice *device = ctx->device;
  ID3D12DescriptorHeap *rh = NULL;
  if (!getDescriptorArenaHeaps(device, &rh, NULL))
    return false;
  const uint32_t rs = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  // Samplers are assembled here and written once into a shared table
  // below. Every slot starts as a valid point-clamp sampler so an absent
  // optional binding never exposes uninitialized heap memory.
  D3D12_SAMPLER_DESC defaultSampler;
  memset(&defaultSampler, 0, sizeof(defaultSampler));
  defaultSampler.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
  defaultSampler.AddressU = defaultSampler.AddressV = defaultSampler.AddressW =
      D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  defaultSampler.MinLOD = 0.0f;
  defaultSampler.MaxLOD = D3D12_FLOAT32_MAX;
  D3D12_SAMPLER_DESC *samplerDescs = NULL;
  if (entry->samplerCount) {
    samplerDescs = (D3D12_SAMPLER_DESC *)malloc(sizeof(*samplerDescs) * entry->samplerCount);
    if (!samplerDescs)
      return false;
    for (uint32_t i = 0; i < entry->samplerCount; ++i)
      samplerDescs[i] = defaultSampler;
  }
  // Every reflected slot gets a valid null descriptor first. Optional
  // bindings can therefore remain absent without exposing uninitialized
  // shader-visible heap memory; supplied payloads overwrite these slots.
  for (size_t ri = 0; ri < (size_t)arrlen(self->bindingReflection); ++ri) {
    const struct RIProgramBindingReflection *r = &self->bindingReflection[ri];
    if (r->d3d12External || r->d3d12Sampler)
      continue;
    const uint32_t count = RI_MAX(1u, r->descriptorCount);
    for (uint32_t element = 0; element < count; ++element) {
      D3D12_CPU_DESCRIPTOR_HANDLE cpu = ri_d3d12_cpu(
          rh, entry->allocation.resourceOffset + r->d3d12DescriptorOffset + element, rs);
      ri_d3d12_write_reflected_null(ctx, r, cpu);
    }
  }
  if (!ri_d3d12_write_entry_payloads(ctx, entry, rh, rs, samplerDescs)) {
    free(samplerDescs);
    return false;
  }
  // entry.resources.assign(resourceCount, nullptr): the callers have already
  // released whatever the slots held.
  arrsetlen(entry->resources, entry->allocation.resourceCount);
  arrsetlen(entry->allocations, entry->allocation.resourceCount);
  for (uint32_t i = 0; i < entry->allocation.resourceCount; ++i) {
    entry->resources[i] = NULL;
    entry->allocations[i] = NULL;
  }
  for (size_t i = 0; i < ctx->bindingCount; ++i) {
    const struct RIProgramDescriptorBinding *b = &ctx->bindings[i];
    const struct RIProgramBindingReflection *r = ri_d3d12_bind_lookup(ctx, b);
    const struct RIDescriptor *d = &b->descriptor;
    if (!r || ri_descriptor_is_empty(d) || r->d3d12Sampler)
      continue;
    const uint32_t slot = r->d3d12DescriptorOffset + b->registerOffset;
    if (slot >= (size_t)arrlen(entry->resources)) {
      free(samplerDescs);
      return false;
    }
    ID3D12Resource *resource = NULL;
    struct RID3D12MAAllocation *allocation = NULL;
    ri_d3d12_descriptor_identity(d, &resource, &allocation);
    ri_d3d12_replace_slot(&entry->resources[slot], &entry->allocations[slot], resource,
                          allocation);
  }
  // Acquire the new sampler table before dropping the old one, so a
  // recycled entry whose samplers did not change keeps its table rather
  // than bouncing it through eviction.
  uint32_t samplerOffset = 0;
  uint64_t samplerKey = 0;
  if (entry->samplerCount != 0 &&
      !acquireSamplerTableArena(device, samplerDescs, entry->samplerCount, &samplerOffset,
                                &samplerKey)) {
    if (!self->d3d12ArenaExhaustedReported) {
      self->d3d12ArenaExhaustedReported = true;
      struct RIDescriptorArenaStats s;
      memset(&s, 0, sizeof(s));
      getDescriptorArenaStats(device, &s);
      RI_Error("Graphics", false,
               "RIProgram: D3D12 sampler heap exhausted (%u samplers "
               "requested; %u/%u sampler slots live across %u shared "
               "tables, %u referenced)",
               entry->samplerCount, s.samplerLive, s.samplerCapacity, s.samplerTables,
               s.samplerTablesReferenced);
    }
    free(samplerDescs);
    return false;
  }
  free(samplerDescs);
  const struct RIDescriptorArenaFence retire = ri_d3d12_graphics_retire_fence(device);
  releaseSamplerTableArena(device, entry->samplerKey, &retire);
  entry->samplerOffset = samplerOffset;
  entry->samplerKey = samplerKey;
  return true;
}

void ri_program_bind_d3d12_descriptors(struct RIProgram *self, struct RIDevice *device,
                                       struct RICmd *cmd, uint32_t frameIndex,
                                       const struct RIProgramDescriptorBinding *bindings,
                                       size_t bindingCount, enum RIBindPoint_e bindPoint) {
  if (!device || device != self->device || !cmd || !cmd->d3d12.cmdList ||
      !ri_d3d12BindPointSupported(bindPoint))
    return;
  const struct RID3D12BindContext ctx = {self, device, bindings, bindingCount};
  const size_t reflectionCount = (size_t)arrlen(self->bindingReflection);

  for (size_t i = 0; i < bindingCount; ++i)
    if (!ri_d3d12_valid_binding(&ctx, i, &bindings[i], ri_d3d12_bind_lookup(&ctx, &bindings[i])))
      return;
  hash_t hash = HASH_INITIAL_VALUE;
  for (size_t ri = 0; ri < reflectionCount; ++ri) {
    const struct RIProgramBindingReflection *r = &self->bindingReflection[ri];
    if (r->d3d12External)
      continue;
    hash = hash_u64(hash, r->hash);
    hash = hash_u64(hash, r->d3d12DescriptorOffset);
    hash = hash_u64(hash, r->descriptorCount);
    for (size_t i = 0; i < bindingCount; ++i) {
      const struct RIProgramBindingReflection *supplied = ri_d3d12_bind_lookup(&ctx, &bindings[i]);
      if (supplied == r) {
        hash = hash_u64(hash, bindings[i].registerOffset);
        hash = hash_u64(hash, ri_descriptor_is_empty(&bindings[i].descriptor)
                                  ? 0
                                  : bindings[i].descriptor.cookie);
      }
    }
  }

  // TEMP DIAGNOSTIC (ortho panes blank after a map load): with
  // HPL_D3D12_NO_TABLE_CACHE=1 every bind misses, so each table is freshly
  // written. The dropped entry keeps its range and is recycled by the sweep
  // below once no in-flight frame can reference it.
  static int kNoTableCache = -1; // render thread only
  if (kNoTableCache < 0) {
    const char *env = getenv("HPL_D3D12_NO_TABLE_CACHE");
    kNoTableCache = (env && atoi(env) != 0) ? 1 : 0;
  }
  if (kNoTableCache)
    (void)hmdel(self->d3d12DescriptorIndex, hash);

  uint32_t entryIndex = UINT32_MAX;
  const ptrdiff_t indexed = hmgeti(self->d3d12DescriptorIndex, hash);
  if (indexed >= 0) {
    entryIndex = self->d3d12DescriptorIndex[indexed].value;
  } else {
    uint32_t resourceCount = 0, samplerCount = 0;
    for (size_t ri = 0; ri < reflectionCount; ++ri) {
      const struct RIProgramBindingReflection *r = &self->bindingReflection[ri];
      if (r->d3d12External)
        continue;
      const uint32_t count = RI_MAX(1u, r->descriptorCount);
      if (r->d3d12Sampler) {
        if (samplerCount > UINT32_MAX - count)
          return;
        samplerCount += count;
      } else {
        if (resourceCount > UINT32_MAX - count)
          return;
        resourceCount += count;
      }
    }
    for (size_t ri = 0; ri < reflectionCount; ++ri) {
      const struct RIProgramBindingReflection *r = &self->bindingReflection[ri];
      if (r->d3d12External)
        continue;
      const uint32_t count = RI_MAX(1u, r->descriptorCount);
      const uint32_t capacity = r->d3d12Sampler ? samplerCount : resourceCount;
      if (r->d3d12DescriptorOffset > capacity || count > capacity - r->d3d12DescriptorOffset) {
        RI_Error("Graphics", false,
                 "RIProgram: reflected D3D12 descriptor layout exceeds arena "
                 "table");
        return;
      }
    }
    // Clock sweep for an entry no in-flight frame can still reference. The
    // graphics ring waits on its pool fence before reuse, so a table last
    // bound more than RI_NUMBER_FRAMES_FLIGHT frames ago has retired. Table
    // counts derive from reflection only, so any entry's range fits.
    const uint32_t cacheSize = (uint32_t)arrlen(self->d3d12DescriptorCache);
    for (uint32_t step = 0; step < cacheSize; ++step) {
      const uint32_t candidate = (self->d3d12DescriptorRecycleCursor + step) % cacheSize;
      const struct RIProgramD3D12DescriptorCacheEntry *entry =
          &self->d3d12DescriptorCache[candidate];
      // Only the resource range must fit; ri_d3d12_write_entry reacquires the
      // shared sampler table for whatever samplers the new binding set carries.
      if (frameIndex > entry->lastUsedFrame + RI_NUMBER_FRAMES_FLIGHT &&
          entry->allocation.resourceCount == resourceCount) {
        entryIndex = candidate;
        self->d3d12DescriptorRecycleCursor = (candidate + 1) % cacheSize;
        break;
      }
    }
    if (entryIndex != UINT32_MAX) {
      struct RIProgramD3D12DescriptorCacheEntry *entry = &self->d3d12DescriptorCache[entryIndex];
      (void)hmdel(self->d3d12DescriptorIndex, entry->hash);
      ri_d3d12_release_cache_refs(entry->resources, entry->allocations);
    } else {
      struct RIProgramD3D12DescriptorCacheEntry entry;
      memset(&entry, 0, sizeof(entry));
      entry.hash = HASH_INITIAL_VALUE;
      if (!allocateDescriptorArena(device, resourceCount, 0, &entry.allocation)) {
        if (!self->d3d12ArenaExhaustedReported) {
          self->d3d12ArenaExhaustedReported = true;
          RI_Error("Graphics", false,
                   "RIProgram: D3D12 resource descriptor arena exhausted (%u "
                   "descriptors requested, %zu tables cached)",
                   resourceCount, (size_t)arrlen(self->d3d12DescriptorCache));
          struct RIDescriptorArenaStats s;
          if (getDescriptorArenaStats(device, &s))
            RI_Error("Graphics", false,
                     "RIProgram: D3D12 arena usage -- resources: bumped %u/%u, "
                     "live %u, free %u, pending %u, retired %u | samplers: "
                     "bumped %u/%u, live %u, free %u, pending %u, retired %u | "
                     "%u live / %u pending allocations, %u cached tables "
                     "across all programs",
                     s.resourceBumped, s.resourceCapacity, s.resourceLive, s.resourceFree,
                     s.resourcePending, s.resourceRetired, s.samplerBumped, s.samplerCapacity,
                     s.samplerLive, s.samplerFree, s.samplerPending, s.samplerRetired,
                     s.liveAllocations, s.pendingAllocations,
                     (unsigned)g_riD3D12DescriptorCacheEntries);
        }
        return;
      }
      entryIndex = (uint32_t)arrlen(self->d3d12DescriptorCache);
      arrput(self->d3d12DescriptorCache, entry);
      InterlockedIncrement(&g_riD3D12DescriptorCacheEntries);
    }
    struct RIProgramD3D12DescriptorCacheEntry *entry = &self->d3d12DescriptorCache[entryIndex];
    entry->hash = hash;
    entry->samplerCount = samplerCount;
    if (!ri_d3d12_write_entry(&ctx, entry)) {
      ri_d3d12_release_cache_refs(entry->resources, entry->allocations);
      const struct RIDescriptorArenaFence retire = ri_d3d12_graphics_retire_fence(device);
      releaseDescriptorArena(device, &entry->allocation, &retire);
      releaseSamplerTableArena(device, entry->samplerKey, &retire);
      // The entry is leaving the cache; its (now all-null) arrays go with it.
      arrfree(entry->resources);
      arrfree(entry->allocations);
      // Swap-remove, keeping the moved entry's index current.
      const uint32_t last = (uint32_t)(arrlen(self->d3d12DescriptorCache) - 1);
      if (entryIndex != last) {
        self->d3d12DescriptorCache[entryIndex] = self->d3d12DescriptorCache[last];
        hmput(self->d3d12DescriptorIndex, self->d3d12DescriptorCache[entryIndex].hash,
              entryIndex);
      }
      (void)arrpop(self->d3d12DescriptorCache);
      InterlockedDecrement(&g_riD3D12DescriptorCacheEntries);
      self->d3d12DescriptorRecycleCursor = 0;
      return;
    }
    hmput(self->d3d12DescriptorIndex, hash, entryIndex);
  }
  struct RIProgramD3D12DescriptorCacheEntry *cached = &self->d3d12DescriptorCache[entryIndex];
  cached->lastUsedFrame = frameIndex;
  const struct RIDescriptorArenaAllocation *allocation = &cached->allocation;
  ID3D12DescriptorHeap *heaps[] = {NULL, NULL};
  const bool hasResourceTable = allocation->resourceCount != 0;
  const bool hasSamplerTable = cached->samplerCount != 0;
  if (hasResourceTable || hasSamplerTable) {
    if (!getDescriptorArenaHeaps(device, &heaps[0], &heaps[1]))
      return;
    RID3D12_SetDescriptorHeaps(cmd, heaps[0], heaps[1]);
  }
  const uint32_t rs = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const uint32_t ss = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
  // Bind this program's root signature before writing its tables. Table
  // indices are meaningless against another program's layout, so a caller
  // that binds descriptors before the pipeline would otherwise write into
  // whatever signature the previous pass left behind. The bind is elided
  // when it is already current, so the reverse order costs nothing.
  if (ri_d3d12ComputeRootPath(bindPoint)) {
    cmd->d3d12.computePipelineBound = true;
    RID3D12_SetComputeRootSignature(cmd, self->d3d12.rootSignature);
    if (self->d3d12.resourceRootParameter != UINT32_MAX && hasResourceTable)
      RID3D12_SetComputeRootDescriptorTable(cmd, self->d3d12.resourceRootParameter,
                                            ri_d3d12_gpu(heaps[0], allocation->resourceOffset, rs));
    if (self->d3d12.samplerRootParameter != UINT32_MAX && hasSamplerTable)
      RID3D12_SetComputeRootDescriptorTable(cmd, self->d3d12.samplerRootParameter,
                                            ri_d3d12_gpu(heaps[1], cached->samplerOffset, ss));
  } else {
    cmd->d3d12.computePipelineBound = false;
    RID3D12_SetGraphicsRootSignature(cmd, self->d3d12.rootSignature);
    if (self->d3d12.resourceRootParameter != UINT32_MAX && hasResourceTable)
      RID3D12_SetGraphicsRootDescriptorTable(
          cmd, self->d3d12.resourceRootParameter,
          ri_d3d12_gpu(heaps[0], allocation->resourceOffset, rs));
    if (self->d3d12.samplerRootParameter != UINT32_MAX && hasSamplerTable)
      RID3D12_SetGraphicsRootDescriptorTable(cmd, self->d3d12.samplerRootParameter,
                                             ri_d3d12_gpu(heaps[1], cached->samplerOffset, ss));
  }
}

#endif
