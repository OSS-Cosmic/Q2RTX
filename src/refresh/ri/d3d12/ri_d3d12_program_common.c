// Helpers shared by the D3D12 halves of RIProgram and RIBindlessDescriptorSet. In
// Soma these are file-static functions at the top of RIProgram.cpp.
#include "ri_d3d12_program_internal.h"

#if (DEVICE_IMPL_D3D12)

#include "ri_renderer.h"
#include "ri_shader_reflection.h"
#include "ri_stb_ds.h"

#include <ctype.h>
#include <string.h>

void ri_d3d12_replace_slot(ID3D12Resource **oldResource,
                           struct RID3D12MAAllocation **oldAllocation, ID3D12Resource *resource,
                           struct RID3D12MAAllocation *allocation) {
  if (*oldResource == resource && *oldAllocation == allocation)
    return;
  if (resource)
    ID3D12Resource_AddRef(resource);
  if (allocation)
    ri_d3d12ma_allocation_add_ref(allocation);
  if (*oldResource)
    ID3D12Resource_Release(*oldResource);
  if (*oldAllocation)
    ri_d3d12ma_allocation_release(*oldAllocation);
  *oldResource = resource;
  *oldAllocation = allocation;
}

// Drops the references a descriptor-cache entry retained for its bound
// resources, leaving every slot null.
void ri_d3d12_release_cache_refs(ID3D12Resource **resources,
                                 struct RID3D12MAAllocation **allocations) {
  for (size_t i = 0; i < (size_t)arrlen(resources); ++i) {
    if (resources[i])
      ID3D12Resource_Release(resources[i]);
    resources[i] = NULL;
  }
  for (size_t i = 0; i < (size_t)arrlen(allocations); ++i) {
    if (allocations[i])
      ri_d3d12ma_allocation_release(allocations[i]);
    allocations[i] = NULL;
  }
}

// Completion fence for a descriptor-arena range that graphics work may still
// reference: the next value the graphics queue will signal. Every signal
// pre-increments nextFenceValue, so a command list recording right now is
// submitted at or before that signal. Releasing with a null fence instead
// quarantines the range forever, which leaked every table on each renderer
// backend toggle until the 2048-entry sampler heap ran out.
struct RIDescriptorArenaFence ri_d3d12_graphics_retire_fence(struct RIDevice *device) {
  const struct RIQueue *queue = &device->queues[RI_QUEUE_GRAPHICS];
  struct RIDescriptorArenaFence fence = {queue->d3d12.fence, queue->d3d12.nextFenceValue + 1};
  return fence;
}

void ri_d3d12_descriptor_identity(const struct RIDescriptor *descriptor,
                                  ID3D12Resource **resource,
                                  struct RID3D12MAAllocation **allocation) {
  *resource = NULL;
  *allocation = NULL;
  switch ((enum RIDescriptorType_e)descriptor->type) {
  case RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
  case RI_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    *resource = descriptor->payload.buffer.nativeResource;
    *allocation = descriptor->payload.buffer.allocation;
    break;
  case RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
  case RI_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    *resource = descriptor->payload.texture.nativeResource;
    *allocation = descriptor->payload.texture.allocation;
    break;
  case RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE:
    *resource = descriptor->payload.accel.nativeResource;
    *allocation = descriptor->payload.accel.allocation;
    break;
  default:
    break;
  }
}

D3D12_CPU_DESCRIPTOR_HANDLE ri_d3d12_cpu(ID3D12DescriptorHeap *heap, uint32_t index,
                                         uint32_t stride) {
  D3D12_CPU_DESCRIPTOR_HANDLE h;
  ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(heap, &h);
  h.ptr += (SIZE_T)index * stride;
  return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE ri_d3d12_gpu(ID3D12DescriptorHeap *heap, uint32_t index,
                                         uint32_t stride) {
  D3D12_GPU_DESCRIPTOR_HANDLE h;
  ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(heap, &h);
  h.ptr += (UINT64)index * stride;
  return h;
}

// A buffer UAV needs ALLOW_UNORDERED_ACCESS, which upload/readback heaps can
// never carry. Host-written storage buffers must be declared read-only
// (StructuredBuffer / ByteAddressBuffer) in the shader.
bool ri_d3d12_bufferAllowsUav(ID3D12Resource *resource) {
  if (!resource)
    return false;
  D3D12_RESOURCE_DESC rd;
  ID3D12Resource_GetDesc(resource, &rd);
  return (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
}

// Case-insensitive strstr; `needle` is already lower case.
static bool ri_d3d12_contains_lower(const char *text, const char *needle) {
  const size_t needleLen = strlen(needle);
  for (; *text; ++text) {
    size_t i = 0;
    while (i < needleLen && text[i] && (char)tolower((unsigned char)text[i]) == needle[i])
      ++i;
    if (i == needleLen)
      return true;
  }
  return needleLen == 0;
}

bool ri_d3d12_resolveBufferShape(const struct RID3D12ReflectedResource *reflection,
                                 const struct RIDescriptorBufferPayload *payload,
                                 struct RID3D12BufferShape *shape) {
  if (!reflection) {
    RI_Error("Graphics", false, "RIProgram: storage-buffer reflection is unavailable");
    return false;
  }
  const char *type = reflection->type ? reflection->type : "";
  const bool reflectedRaw =
      ri_d3d12_contains_lower(type, "raw") || ri_d3d12_contains_lower(type, "byteaddress");
  const bool reflectedStructured =
      ri_d3d12_contains_lower(type, "structured") || reflection->stride != 0;
  if (reflectedRaw == reflectedStructured || (reflectedStructured && reflection->stride == 0)) {
    RI_Error("Graphics", false,
             "RIProgram: storage-buffer reflection has an ambiguous/unsupported "
             "shape");
    return false;
  }
  shape->raw = reflectedRaw;
  shape->stride = reflectedStructured ? reflection->stride : 0;

  // Payload shape fields are optional compatibility constraints.  A zero
  // value means "unspecified"; nonzero values must agree with reflection.
  if ((payload->raw && !shape->raw) || (payload->structured && shape->raw) ||
      (payload->stride && payload->stride != shape->stride) ||
      (payload->raw && payload->structured)) {
    RI_Error("Graphics", false, "RIProgram: storage-buffer payload shape conflicts with reflection");
    return false;
  }
  return true;
}

// Depth formats are DSV-only; sampling reads the depth plane through its
// SRV-compatible format (the resource is created typeless for this).
DXGI_FORMAT ri_d3d12_srv_format(DXGI_FORMAT format) {
  switch (format) {
  case DXGI_FORMAT_D32_FLOAT:
  case DXGI_FORMAT_R32_TYPELESS:
    return DXGI_FORMAT_R32_FLOAT;
  case DXGI_FORMAT_D24_UNORM_S8_UINT:
  case DXGI_FORMAT_R24G8_TYPELESS:
    return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
  case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
  case DXGI_FORMAT_R32G8X24_TYPELESS:
    return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
  case DXGI_FORMAT_D16_UNORM:
  case DXGI_FORMAT_R16_TYPELESS:
    return DXGI_FORMAT_R16_UNORM;
  default:
    return format;
  }
}

bool ri_d3d12_texture_view(D3D12_SHADER_RESOURCE_VIEW_DESC *desc,
                           const struct RIDescriptorTexturePayload *texture) {
  enum RITextureViewType_e type = (enum RITextureViewType_e)texture->viewType;
  memset(desc, 0, sizeof(*desc));
  desc->Format = ri_d3d12_srv_format((DXGI_FORMAT)texture->nativeFormat);
  desc->Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  // The mirror of the remap in ri_d3d12_texture_uav below: Vulkan has one image
  // view for both access kinds, so engine code also binds storage-typed views
  // as sampled (the Hi-Z pyramid reads mip N-1 through the same view it wrote).
  // The view type only picks the SRV dimension here; whether the texture may be
  // sampled at all is decided by its RI_USAGE_SHADER_RESOURCE bit at creation,
  // which CreateShaderResourceView enforces.
  switch (type) {
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D:
    type = RI_VIEWTYPE_SHADER_RESOURCE_1D;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D_ARRAY:
    type = RI_VIEWTYPE_SHADER_RESOURCE_1D_ARRAY;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D:
    type = RI_VIEWTYPE_SHADER_RESOURCE_2D;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D_ARRAY:
    type = RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_3D:
    type = RI_VIEWTYPE_SHADER_RESOURCE_3D;
    break;
  default:
    break;
  }
  switch (type) {
  case RI_VIEWTYPE_SHADER_RESOURCE_1D:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
    desc->Texture1D.MostDetailedMip = texture->baseMip;
    desc->Texture1D.MipLevels = texture->mipNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_1D_ARRAY:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
    desc->Texture1DArray.MostDetailedMip = texture->baseMip;
    desc->Texture1DArray.MipLevels = texture->mipNum;
    desc->Texture1DArray.FirstArraySlice = texture->baseLayer;
    desc->Texture1DArray.ArraySize = texture->layerNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_2D:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    desc->Texture2D.MostDetailedMip = texture->baseMip;
    desc->Texture2D.MipLevels = texture->mipNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    desc->Texture2DArray.MostDetailedMip = texture->baseMip;
    desc->Texture2DArray.MipLevels = texture->mipNum;
    desc->Texture2DArray.FirstArraySlice = texture->baseLayer;
    desc->Texture2DArray.ArraySize = texture->layerNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_CUBE:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
    desc->TextureCube.MostDetailedMip = texture->baseMip;
    desc->TextureCube.MipLevels = texture->mipNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_CUBE_ARRAY:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
    desc->TextureCubeArray.MostDetailedMip = texture->baseMip;
    desc->TextureCubeArray.MipLevels = texture->mipNum;
    desc->TextureCubeArray.First2DArrayFace = texture->baseLayer;
    desc->TextureCubeArray.NumCubes = texture->layerNum / 6;
    return texture->layerNum >= 6 && texture->layerNum % 6 == 0;
  case RI_VIEWTYPE_SHADER_RESOURCE_3D:
    desc->ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    desc->Texture3D.MostDetailedMip = texture->baseMip;
    desc->Texture3D.MipLevels = texture->mipNum;
    return true;
  default:
    return false;
  }
}

bool ri_d3d12_texture_uav(D3D12_UNORDERED_ACCESS_VIEW_DESC *desc,
                          const struct RIDescriptorTexturePayload *texture,
                          ID3D12Resource *resource) {
  memset(desc, 0, sizeof(*desc));
  desc->Format = (DXGI_FORMAT)texture->nativeFormat;
  // Vulkan has a single image-view type for both sampled and storage access, so
  // shared engine code routinely creates one SHADER_RESOURCE_* view and binds
  // it as a storage image. Accept those here rather than making every such
  // texture carry a second view: the view type only selects the UAV dimension,
  // which is unambiguous, and what actually authorizes a UAV is the texture's
  // ALLOW_UNORDERED_ACCESS flag (set from RI_USAGE_SHADER_RESOURCE_STORAGE at
  // creation). Check that flag directly, so a texture that is genuinely not
  // storage-capable is still rejected. Cube views are deliberately not
  // remapped: a cube UAV has to be declared as a 2D array, so let it fail
  // loudly.
  enum RITextureViewType_e viewType = (enum RITextureViewType_e)texture->viewType;
  const enum RITextureViewType_e requestedViewType = viewType;
  switch (viewType) {
  case RI_VIEWTYPE_SHADER_RESOURCE_1D:
    viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_1D_ARRAY:
    viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D_ARRAY;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_2D:
    viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY:
    viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D_ARRAY;
    break;
  case RI_VIEWTYPE_SHADER_RESOURCE_3D:
    viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_3D;
    break;
  default:
    break;
  }
  if (viewType != requestedViewType && !ri_d3d12_bufferAllowsUav(resource))
    return false;
  switch (viewType) {
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D:
    desc->ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
    desc->Texture1D.MipSlice = texture->baseMip;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D_ARRAY:
    desc->ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
    desc->Texture1DArray.MipSlice = texture->baseMip;
    desc->Texture1DArray.FirstArraySlice = texture->baseLayer;
    desc->Texture1DArray.ArraySize = texture->layerNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D:
    desc->ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    desc->Texture2D.MipSlice = texture->baseMip;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D_ARRAY:
    desc->ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    desc->Texture2DArray.MipSlice = texture->baseMip;
    desc->Texture2DArray.FirstArraySlice = texture->baseLayer;
    desc->Texture2DArray.ArraySize = texture->layerNum;
    return true;
  case RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_3D: {
    desc->ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
    desc->Texture3D.MipSlice = texture->baseMip;
    desc->Texture3D.FirstWSlice = 0;
    if (!resource || texture->baseLayer != 0 || texture->layerNum != 1)
      return false;
    D3D12_RESOURCE_DESC rd;
    ID3D12Resource_GetDesc(resource, &rd);
    if (texture->baseMip >= rd.MipLevels || texture->baseMip >= 32)
      return false;
    desc->Texture3D.WSize = RI_MAX((UINT)1, (UINT)(rd.DepthOrArraySize >> texture->baseMip));
    return true;
  }
  default:
    return false;
  }
}

// D3D12 has no separate ray-tracing bind point: a DXR dispatch consumes the
// COMPUTE root signature and its root arguments, so ray tracing shares the
// compute bind path and only GRAPHICS takes the graphics one.
bool ri_d3d12BindPointSupported(enum RIBindPoint_e bindPoint) {
  return bindPoint == RI_BIND_POINT_GRAPHICS ||
         bindPoint == RI_BIND_POINT_COMPUTE ||
         bindPoint == RI_BIND_POINT_RAY_TRACING;
}

bool ri_d3d12ComputeRootPath(enum RIBindPoint_e bindPoint) {
  return bindPoint != RI_BIND_POINT_GRAPHICS;
}

void ri_log_d3d12_blob(const char *prefix, ID3D10Blob *blob) {
  if (blob && ID3D10Blob_GetBufferPointer(blob) && ID3D10Blob_GetBufferSize(blob))
    RI_Info("Graphics", "RI: %s: %.*s", prefix, (int)ID3D10Blob_GetBufferSize(blob),
            (const char *)ID3D10Blob_GetBufferPointer(blob));
}

bool ri_d3d12_isValidRIDescriptorType(uint8_t type) {
  return type <= RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE;
}

// Soma: the `reflectedResource` lambda of bindDescriptors.
bool ri_program_d3d12_reflected_resource(const struct RIProgram *program,
                                         const struct RIProgramBindingReflection *binding,
                                         struct RID3D12ReflectedResource *out) {
  if (!binding)
    return false;
  for (size_t stage = 0; stage < RI_PROGRAM_STAGES_MAX; ++stage) {
    const struct RIShaderReflection *reflection = program->shaderBin[stage].reflection;
    if (!reflection)
      continue;
    for (size_t i = 0; i < (size_t)arrlen(reflection->resources); ++i) {
      const struct RIShaderResourceReflection *resource = &reflection->resources[i];
      const struct DescriptorBindingID id =
          CreateDescriptorBindingID(resource->name ? resource->name : "");
      const uint8_t registerClass =
          resource->registerClass == RI_SHADER_REGISTER_CBV   ? RI_BINDLESS_REGISTER_CBV
          : resource->registerClass == RI_SHADER_REGISTER_SRV ? RI_BINDLESS_REGISTER_SRV
          : resource->registerClass == RI_SHADER_REGISTER_UAV ? RI_BINDLESS_REGISTER_UAV
                                                              : RI_BINDLESS_REGISTER_SAMPLER;
      if (id.hash == binding->hash && registerClass == binding->registerClass) {
        out->type = resource->type ? resource->type : "";
        out->stride = resource->stride;
        return true;
      }
    }
  }
  return false;
}

/* Read-only observations for smoke/diagnostic tests (declared in ri_program.h). */
size_t ri_program_get_d3d12_pipeline_cache_size(const struct RIProgram *program) {
  return (size_t)hmlen(program->pipeline);
}

size_t ri_program_get_d3d12_descriptor_cache_size(const struct RIProgram *program) {
  return (size_t)arrlen(program->d3d12DescriptorCache);
}

#endif
