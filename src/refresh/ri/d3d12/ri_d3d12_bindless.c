// D3D12 halves of RIBindlessDescriptorSet and of RIProgram's bindless bind
// (Soma RIProgram.cpp: bindBindlessDescriptorSet's D3D12 block,
// bindD3D12BindlessDescriptorSet, convertBinding, the D3D12 initialize overload,
// destroy, writeDescriptors and layout()).
#include "ri_d3d12_program_internal.h"

#if (DEVICE_IMPL_D3D12)

#include "ri_renderer.h"
#include "ri_stb_ds.h"

#include <limits.h>
#include <string.h>

bool ri_program_bind_bindless_descriptor_set_d3d12(struct RIProgram *self, struct RICmd *cmd,
                                                   struct RIBindlessDescriptorSet *bindless,
                                                   uint32_t setIndex,
                                                   enum RIBindPoint_e bindPoint) {
  if (!ri_d3d12BindPointSupported(bindPoint))
    return false;
  if (setIndex >= RI_PROGRAM_DESCRIPTOR_SET_MAX || !self->programDescriptors[setIndex].isExternal)
    return false;
  const struct RIProgramDescriptorSetSlot *slot = &self->programDescriptors[setIndex];
  if (!bindless || !cmd || !self->d3d12.rootSignature ||
      (bindless->d3d12.rootSignature &&
       bindless->d3d12.rootSignature != self->d3d12.rootSignature) ||
      (arrlen(slot->d3d12ExternalTables) == 0 &&
       ((bindless->d3d12.resourceRootParameter != UINT32_MAX &&
         slot->d3d12.resourceRootParameter != bindless->d3d12.resourceRootParameter) ||
        (bindless->d3d12.samplerRootParameter != UINT32_MAX &&
         slot->d3d12.samplerRootParameter != bindless->d3d12.samplerRootParameter) ||
        (bindless->d3d12.geometryRootParameter != UINT32_MAX &&
         slot->d3d12.geometryRootParameter != bindless->d3d12.geometryRootParameter) ||
        slot->d3d12.geometryRangeOffset != bindless->d3d12.geometryRangeOffset)))
    return false;
  return ri_program_bind_d3d12_bindless_descriptor_set(self, cmd, bindless,
                                                       ri_d3d12ComputeRootPath(bindPoint),
                                                       setIndex);
}

bool ri_program_bind_d3d12_bindless_descriptor_set(struct RIProgram *self, struct RICmd *cmd,
                                                   struct RIBindlessDescriptorSet *bindless,
                                                   bool compute, uint32_t setIndex) {
  struct RIDevice *device = self->device;
  if (!cmd || !cmd->d3d12.cmdList || !bindless || !bindless->d3d12.ownsAllocation)
    return false;
  if (setIndex >= RI_PROGRAM_DESCRIPTOR_SET_MAX)
    return false;
  const struct RIProgramD3D12ExternalTable *externalTables =
      self->programDescriptors[setIndex].d3d12ExternalTables;
  ID3D12DescriptorHeap *resourceHeap = NULL, *samplerHeap = NULL;
  if (arrlen(externalTables) != 0) {
    if (!getDescriptorArenaHeaps(device, &resourceHeap, &samplerHeap))
      return false;
    RID3D12_SetDescriptorHeaps(cmd, resourceHeap, samplerHeap);
    if (compute) {
      cmd->d3d12.computePipelineBound = true;
      RID3D12_SetComputeRootSignature(cmd, self->d3d12.rootSignature);
    } else {
      cmd->d3d12.computePipelineBound = false;
      RID3D12_SetGraphicsRootSignature(cmd, self->d3d12.rootSignature);
    }
    const uint32_t resourceStride = ID3D12Device_GetDescriptorHandleIncrementSize(
        device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const uint32_t samplerStride = ID3D12Device_GetDescriptorHandleIncrementSize(
        device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    for (size_t t = 0; t < (size_t)arrlen(externalTables); ++t) {
      const struct RIProgramD3D12ExternalTable *table = &externalTables[t];
      const struct RIBindlessD3D12Binding *binding = NULL;
      for (size_t i = 0; i < (size_t)arrlen(bindless->d3d12.bindings); ++i) {
        const struct RIBindlessD3D12Binding *candidate = &bindless->d3d12.bindings[i];
        if (candidate->binding == table->binding &&
            candidate->registerClass == table->registerClass &&
            candidate->registerIndex == table->registerIndex &&
            candidate->registerSpace == table->registerSpace) {
          binding = candidate;
          break;
        }
      }
      if (!binding)
        return false;
      const bool sampler = table->registerClass == RI_BINDLESS_REGISTER_SAMPLER;
      const uint32_t offset =
          table->geometryHeap ? 0u
                              : (sampler ? bindless->d3d12.allocation.samplerOffset
                                         : bindless->d3d12.resourceTableBase) +
                                    binding->descriptorOffset;
      const D3D12_GPU_DESCRIPTOR_HANDLE handle =
          sampler ? ri_d3d12_gpu(samplerHeap, offset, samplerStride)
                  : ri_d3d12_gpu(resourceHeap, offset, resourceStride);
      if (compute)
        RID3D12_SetComputeRootDescriptorTable(cmd, table->rootParameter, handle);
      else
        RID3D12_SetGraphicsRootDescriptorTable(cmd, table->rootParameter, handle);
    }
    bindless->d3d12.hasBeenBound = true;
    return true;
  }
  const bool hasResourceTable = bindless->d3d12.allocation.resourceCount != 0;
  const bool hasSamplerTable = bindless->d3d12.allocation.samplerCount != 0;
  const bool hasGeometryTable =
      self->d3d12.geometryRootParameter != UINT32_MAX && bindless->d3d12.geometryRangeCount != 0;
  if (hasResourceTable || hasSamplerTable || hasGeometryTable) {
    if (!getDescriptorArenaHeaps(device, &resourceHeap, &samplerHeap))
      return false;
    RID3D12_SetDescriptorHeaps(cmd, resourceHeap, samplerHeap);
  }
  const uint32_t rs = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const uint32_t ss = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
  if (compute) {
    cmd->d3d12.computePipelineBound = true;
    RID3D12_SetComputeRootSignature(cmd, self->d3d12.rootSignature);
    if (self->d3d12.resourceRootParameter != UINT32_MAX && hasResourceTable)
      RID3D12_SetComputeRootDescriptorTable(
          cmd, self->d3d12.resourceRootParameter,
          ri_d3d12_gpu(resourceHeap, bindless->d3d12.resourceTableBase, rs));
    if (self->d3d12.geometryRootParameter != UINT32_MAX && bindless->d3d12.geometryRangeCount)
      RID3D12_SetComputeRootDescriptorTable(cmd, self->d3d12.geometryRootParameter,
                                            ri_d3d12_gpu(resourceHeap, 0, rs));
    if (self->d3d12.samplerRootParameter != UINT32_MAX && hasSamplerTable)
      RID3D12_SetComputeRootDescriptorTable(
          cmd, self->d3d12.samplerRootParameter,
          ri_d3d12_gpu(samplerHeap, bindless->d3d12.allocation.samplerOffset, ss));
  } else {
    cmd->d3d12.computePipelineBound = false;
    RID3D12_SetGraphicsRootSignature(cmd, self->d3d12.rootSignature);
    if (self->d3d12.resourceRootParameter != UINT32_MAX && hasResourceTable)
      RID3D12_SetGraphicsRootDescriptorTable(
          cmd, self->d3d12.resourceRootParameter,
          ri_d3d12_gpu(resourceHeap, bindless->d3d12.resourceTableBase, rs));
    if (self->d3d12.geometryRootParameter != UINT32_MAX && bindless->d3d12.geometryRangeCount)
      RID3D12_SetGraphicsRootDescriptorTable(cmd, self->d3d12.geometryRootParameter,
                                             ri_d3d12_gpu(resourceHeap, 0, rs));
    if (self->d3d12.samplerRootParameter != UINT32_MAX && hasSamplerTable)
      RID3D12_SetGraphicsRootDescriptorTable(
          cmd, self->d3d12.samplerRootParameter,
          ri_d3d12_gpu(samplerHeap, bindless->d3d12.allocation.samplerOffset, ss));
  }
  bindless->d3d12.hasBeenBound = true;
  return true;
}

static bool ri_d3d12_registerClass(VkDescriptorType type, uint8_t *out) {
  switch (type) {
  case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
  case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    *out = RI_BINDLESS_REGISTER_CBV;
    return true;
  case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
  case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
    *out = RI_BINDLESS_REGISTER_UAV;
    return true;
  case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    *out = RI_BINDLESS_REGISTER_SRV;
    return true;
  case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    *out = RI_BINDLESS_REGISTER_UAV;
    return true;
  case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
    *out = RI_BINDLESS_REGISTER_SRV;
    return true;
  case VK_DESCRIPTOR_TYPE_SAMPLER:
    *out = RI_BINDLESS_REGISTER_SAMPLER;
    return true;
  default:
    return false;
  }
}

bool ri_bindless_descriptor_set_convert_binding(const struct RIBindlessBinding *binding,
                                                struct RIBindlessD3D12Binding *out) {
  uint8_t registerClass;
  if (!ri_d3d12_registerClass(binding->descriptorType, &registerClass) ||
      binding->descriptorCount == 0)
    return false;
  // Soma's Binding carries these as default member initializers; a C struct that
  // was zero-initialized has d3d12HasViewInfo == false and gets the same values.
  const VkDescriptorType d3d12DescriptorType =
      binding->d3d12HasViewInfo ? binding->d3d12DescriptorType : VK_DESCRIPTOR_TYPE_MAX_ENUM;
  const D3D12_SRV_DIMENSION d3d12SrvDimension =
      binding->d3d12HasViewInfo ? binding->d3d12SrvDimension : D3D12_SRV_DIMENSION_BUFFER;
  const D3D12_UAV_DIMENSION d3d12UavDimension =
      binding->d3d12HasViewInfo ? binding->d3d12UavDimension : D3D12_UAV_DIMENSION_BUFFER;
  const DXGI_FORMAT d3d12Format =
      binding->d3d12HasViewInfo ? binding->d3d12Format : DXGI_FORMAT_UNKNOWN;

  out->binding = binding->binding;
  out->registerClass = registerClass;
  out->descriptorCount = binding->descriptorCount;
  // Vulkan bindless bindings conventionally use binding == register index;
  // register-space remapping is supplied by the reflected D3D12 layout.
  out->registerIndex = binding->binding;
  out->registerSpace = 0;
  out->descriptorType = d3d12DescriptorType == VK_DESCRIPTOR_TYPE_MAX_ENUM
                            ? binding->descriptorType
                            : d3d12DescriptorType;
  out->srvDimension = d3d12SrvDimension;
  out->uavDimension = d3d12UavDimension;
  out->format = d3d12Format;
  // Legacy Binding initializers do not carry D3D12 view metadata.  Keep that
  // source-compatible form useful with a legal typed 2D null; reflected
  // callers override these fields with the exact dimension and format.
  if (out->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
      out->srvDimension == D3D12_SRV_DIMENSION_BUFFER) {
    out->srvDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    if (out->format == DXGI_FORMAT_UNKNOWN)
      out->format = DXGI_FORMAT_R8G8B8A8_UNORM;
  }
  if (out->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
      out->uavDimension == D3D12_UAV_DIMENSION_BUFFER) {
    out->uavDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    if (out->format == DXGI_FORMAT_UNKNOWN)
      out->format = DXGI_FORMAT_R8G8B8A8_UNORM;
  }
  if (out->descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
    out->srvDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
  return true;
}

static void ri_d3d12_null_srv(D3D12_SHADER_RESOURCE_VIEW_DESC *desc,
                              const struct RIBindlessD3D12Binding *binding) {
  memset(desc, 0, sizeof(*desc));
  desc->Format = binding->format;
  desc->Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc->ViewDimension = binding->srvDimension;
  switch (binding->srvDimension) {
  case D3D12_SRV_DIMENSION_BUFFER:
    desc->Format =
        binding->format == DXGI_FORMAT_UNKNOWN ? DXGI_FORMAT_R32_TYPELESS : binding->format;
    desc->Buffer.NumElements = 1;
    desc->Buffer.Flags = desc->Format == DXGI_FORMAT_R32_TYPELESS ? D3D12_BUFFER_SRV_FLAG_RAW
                                                                 : D3D12_BUFFER_SRV_FLAG_NONE;
    break;
  case D3D12_SRV_DIMENSION_TEXTURE1D:
    desc->Texture1D.MipLevels = 1;
    break;
  case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:
    desc->Texture1DArray.MipLevels = 1;
    desc->Texture1DArray.ArraySize = 1;
    break;
  case D3D12_SRV_DIMENSION_TEXTURE2D:
    desc->Texture2D.MipLevels = 1;
    break;
  case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
    desc->Texture2DArray.MipLevels = 1;
    desc->Texture2DArray.ArraySize = 1;
    break;
  case D3D12_SRV_DIMENSION_TEXTURECUBE:
    desc->TextureCube.MipLevels = 1;
    break;
  case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
    desc->TextureCubeArray.MipLevels = 1;
    desc->TextureCubeArray.NumCubes = 1;
    break;
  case D3D12_SRV_DIMENSION_TEXTURE3D:
    desc->Texture3D.MipLevels = 1;
    break;
  case D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE:
    desc->RaytracingAccelerationStructure.Location = 0;
    break;
  default:
    break;
  }
}

static bool ri_d3d12_null_uav(D3D12_UNORDERED_ACCESS_VIEW_DESC *desc,
                              const struct RIBindlessD3D12Binding *binding) {
  memset(desc, 0, sizeof(*desc));
  desc->Format = binding->format;
  desc->ViewDimension = binding->uavDimension;
  switch (binding->uavDimension) {
  case D3D12_UAV_DIMENSION_BUFFER:
    desc->Format =
        binding->format == DXGI_FORMAT_UNKNOWN ? DXGI_FORMAT_R32_TYPELESS : binding->format;
    desc->Buffer.NumElements = 1;
    desc->Buffer.Flags = desc->Format == DXGI_FORMAT_R32_TYPELESS ? D3D12_BUFFER_UAV_FLAG_RAW
                                                                 : D3D12_BUFFER_UAV_FLAG_NONE;
    return true;
  case D3D12_UAV_DIMENSION_TEXTURE1D:
    return true;
  case D3D12_UAV_DIMENSION_TEXTURE1DARRAY:
    desc->Texture1DArray.ArraySize = 1;
    return true;
  case D3D12_UAV_DIMENSION_TEXTURE2D:
    return true;
  case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
    desc->Texture2DArray.ArraySize = 1;
    return true;
  case D3D12_UAV_DIMENSION_TEXTURE3D:
    desc->Texture3D.WSize = 1;
    return true;
  default:
    return false;
  }
}

// Write the typed null descriptor for `binding` into `cpu`. Shared by
// initialize()'s one-time table fill and by the release path in
// writeDescriptors(), so a slot handed back to the pool reads exactly like one
// that was never written -- which is what lets the next occupant claim it.
static bool ri_d3d12_write_null_slot(struct RIDevice *device,
                                     const struct RIBindlessD3D12Binding *binding,
                                     D3D12_CPU_DESCRIPTOR_HANDLE cpu) {
  ID3D12Device *d3dDevice = device->d3d12.device;
  switch (binding->registerClass) {
  case RI_BINDLESS_REGISTER_SAMPLER: {
    D3D12_SAMPLER_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    desc.AddressU = desc.AddressV = desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ID3D12Device_CreateSampler(d3dDevice, &desc, cpu);
    return true;
  }
  case RI_BINDLESS_REGISTER_CBV: {
    D3D12_CONSTANT_BUFFER_VIEW_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.BufferLocation = 0;
    desc.SizeInBytes = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
    ID3D12Device_CreateConstantBufferView(d3dDevice, &desc, cpu);
    return true;
  }
  case RI_BINDLESS_REGISTER_SRV:
  case RI_BINDLESS_REGISTER_UAV:
    if (binding->descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
      D3D12_SHADER_RESOURCE_VIEW_DESC desc;
      memset(&desc, 0, sizeof(desc));
      desc.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
      desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      desc.RaytracingAccelerationStructure.Location = 0;
      ID3D12Device_CreateShaderResourceView(d3dDevice, NULL, &desc, cpu);
      return true;
    }
    if (binding->registerClass == RI_BINDLESS_REGISTER_SRV) {
      D3D12_SHADER_RESOURCE_VIEW_DESC desc;
      ri_d3d12_null_srv(&desc, binding);
      ID3D12Device_CreateShaderResourceView(d3dDevice, NULL, &desc, cpu);
      return true;
    }
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC desc;
      if (!ri_d3d12_null_uav(&desc, binding))
        return false;
      ID3D12Device_CreateUnorderedAccessView(d3dDevice, NULL, NULL, &desc, cpu);
    }
    return true;
  default:
    return false;
  }
}

bool ri_bindless_descriptor_set_initialize_d3d12(struct RIBindlessDescriptorSet *self,
                                                 struct RIDevice *device,
                                                 const struct RIBindlessD3D12Binding *bindings,
                                                 size_t bindingCount,
                                                 const struct RIBindlessD3D12Layout *layout) {
  if (!device || self->d3d12.ownsAllocation)
    return false;
  uint32_t resources = 0, samplers = 0;
  bool hasGeometryBinding = false;
  for (size_t bi = 0; bi < bindingCount; ++bi) {
    const struct RIBindlessD3D12Binding *binding = &bindings[bi];
    const bool geometryBinding = binding->geometryHeap;
    if (!binding->descriptorCount)
      return false;
    // Binding numbers must be unique (Soma: std::unordered_set insert).
    for (size_t prev = 0; prev < bi; ++prev)
      if (bindings[prev].binding == binding->binding)
        return false;
    if (!geometryBinding && binding->registerIndex > UINT32_MAX - binding->descriptorCount)
      return false;
    if (binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER) {
      if (binding->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER)
        return false;
    } else if (binding->registerClass == RI_BINDLESS_REGISTER_CBV) {
      if (binding->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
          binding->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
        return false;
    } else if (binding->registerClass == RI_BINDLESS_REGISTER_SRV) {
      if (binding->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
          binding->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          binding->descriptorType != VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
        return false;
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
        if (binding->srvDimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE)
          return false;
      } else if (binding->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                 (binding->srvDimension == D3D12_SRV_DIMENSION_UNKNOWN ||
                  binding->srvDimension == D3D12_SRV_DIMENSION_BUFFER ||
                  binding->format == DXGI_FORMAT_UNKNOWN))
        return false;
      if (geometryBinding)
        hasGeometryBinding = true;
    } else if (binding->registerClass == RI_BINDLESS_REGISTER_UAV) {
      if (binding->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
          binding->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        return false;
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
          (binding->uavDimension == D3D12_UAV_DIMENSION_UNKNOWN ||
           binding->uavDimension == D3D12_UAV_DIMENSION_BUFFER ||
           binding->format == DXGI_FORMAT_UNKNOWN))
        return false;
    } else
      return false;
    // Geometry is backed by the dedicated device-wide arena and does not
    // consume slots in the ordinary descriptor-set allocation.
    const uint32_t descriptorSpan = geometryBinding ? 0u : binding->descriptorCount;
    switch (binding->registerClass) {
    case RI_BINDLESS_REGISTER_SAMPLER:
      if (samplers > UINT32_MAX - descriptorSpan)
        return false;
      samplers += descriptorSpan;
      break;
    case RI_BINDLESS_REGISTER_CBV:
    case RI_BINDLESS_REGISTER_SRV:
    case RI_BINDLESS_REGISTER_UAV:
      if (resources > UINT32_MAX - descriptorSpan)
        return false;
      resources += descriptorSpan;
      break;
    default:
      return false;
    }
  }
  if (hasGeometryBinding &&
      (layout->geometryRangeOffset != 0 || layout->geometryRangeCount != UINT_MAX))
    return false;
  // Geometry handles are absolute indices into the dedicated geometry arena.
  // Keep that table independent from ordinary descriptor-set allocations.
  if (!allocateDescriptorArena(device, resources, samplers, &self->d3d12.allocation)) {
    return false;
  }
  self->d3d12.rootSignature = layout->rootSignature;
  self->d3d12.resourceRootParameter = layout->resourceRootParameter;
  self->d3d12.samplerRootParameter = layout->samplerRootParameter;
  self->d3d12.geometryRootParameter = layout->geometryRootParameter;
  self->d3d12.geometryRangeOffset = layout->geometryRangeOffset;
  self->d3d12.geometryRangeCount = layout->geometryRangeCount;
  self->d3d12.resourceTableBase = self->d3d12.allocation.resourceOffset;
  // Geometry descriptors are populated in the device-wide geometry arena;
  // this set owns only its ordinary table allocation.
  self->d3d12.usesGeometryAllocation = false;
  self->d3d12.ownsAllocation = true;
  arrsetlen(self->d3d12.bindings, bindingCount);
  if (bindingCount)
    memcpy(self->d3d12.bindings, bindings, bindingCount * sizeof(*bindings));
  arrsetlen(self->d3d12.resources, resources);
  arrsetlen(self->d3d12.allocations, resources);
  for (uint32_t i = 0; i < resources; ++i) {
    self->d3d12.resources[i] = NULL;
    self->d3d12.allocations[i] = NULL;
  }
  uint32_t resourceBindingOffset = 0, samplerBindingOffset = 0;
  for (size_t bi = 0; bi < bindingCount; ++bi) {
    struct RIBindlessD3D12Binding *binding = &self->d3d12.bindings[bi];
    binding->descriptorOffset =
        binding->geometryHeap ? 0u
                              : (binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER
                                     ? samplerBindingOffset
                                     : resourceBindingOffset);
    const uint32_t descriptorSpan = binding->geometryHeap ? 0u : binding->descriptorCount;
    if (binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER) {
      if (samplerBindingOffset > UINT32_MAX - descriptorSpan) {
        ri_bindless_descriptor_set_destroy_d3d12(self, device);
        return false;
      }
      samplerBindingOffset += descriptorSpan;
    } else {
      if (resourceBindingOffset > UINT32_MAX - descriptorSpan) {
        ri_bindless_descriptor_set_destroy_d3d12(self, device);
        return false;
      }
      resourceBindingOffset += descriptorSpan;
    }
  }
  ID3D12DescriptorHeap *resourceHeap = NULL, *samplerHeap = NULL;
  if (!getDescriptorArenaHeaps(device, &resourceHeap, &samplerHeap)) {
    ri_bindless_descriptor_set_destroy_d3d12(self, device);
    return false;
  }
  const uint32_t resourceStride = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const uint32_t samplerStride = ID3D12Device_GetDescriptorHandleIncrementSize(
      device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
  uint32_t resourceOffset = self->d3d12.resourceTableBase;
  uint32_t samplerOffset = self->d3d12.allocation.samplerOffset;
  for (size_t bi = 0; bi < bindingCount; ++bi) {
    const struct RIBindlessD3D12Binding *binding = &self->d3d12.bindings[bi];
    // The geometry range is backed by the device-wide raw-SRV arena. It is
    // reflected/bound in this table, but must not be initialized as an
    // ordinary descriptor array (its reflected count is UINT_MAX).
    if (binding->geometryHeap)
      continue;
    const uint32_t descriptorSpan = binding->descriptorCount;
    if (binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER)
      samplerOffset = self->d3d12.allocation.samplerOffset + binding->descriptorOffset;
    else
      resourceOffset = self->d3d12.resourceTableBase + binding->descriptorOffset;
    for (uint32_t n = 0; n < descriptorSpan; ++n) {
      const bool isSampler = binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER;
      const D3D12_CPU_DESCRIPTOR_HANDLE cpu =
          isSampler ? ri_d3d12_cpu(samplerHeap, samplerOffset++, samplerStride)
                    : ri_d3d12_cpu(resourceHeap, resourceOffset++, resourceStride);
      if (!ri_d3d12_write_null_slot(device, binding, cpu)) {
        // An unsupported UAV shape is the only recoverable case here; the
        // original code tore the set down for it, so keep that behaviour.
        if (binding->registerClass == RI_BINDLESS_REGISTER_UAV)
          ri_bindless_descriptor_set_destroy_d3d12(self, device);
        return false;
      }
    }
  }
  return true;
}

static const struct RIBindlessD3D12Binding *
ri_find_binding(const struct RIBindlessDescriptorSet *set, uint32_t binding) {
  for (size_t i = 0; i < (size_t)arrlen(set->d3d12.bindings); ++i)
    if (set->d3d12.bindings[i].binding == binding)
      return &set->d3d12.bindings[i];
  return NULL;
}

struct RIBindlessD3D12Layout
ri_bindless_descriptor_set_layout_d3d12(const struct RIBindlessDescriptorSet *set) {
  struct RIBindlessD3D12Layout result = {
      set->d3d12.rootSignature,         set->d3d12.bindings,
      (size_t)arrlen(set->d3d12.bindings), set->d3d12.resourceRootParameter,
      set->d3d12.geometryRootParameter, set->d3d12.samplerRootParameter,
      set->d3d12.geometryRangeCount,    set->d3d12.geometryRangeOffset};
  return result;
}

void ri_bindless_descriptor_set_destroy_d3d12(struct RIBindlessDescriptorSet *self,
                                              struct RIDevice *device) {
  for (size_t i = 0; i < (size_t)arrlen(self->d3d12.resources); ++i)
    if (self->d3d12.resources[i])
      ID3D12Resource_Release(self->d3d12.resources[i]);
  arrfree(self->d3d12.resources);
  for (size_t i = 0; i < (size_t)arrlen(self->d3d12.allocations); ++i)
    if (self->d3d12.allocations[i])
      ri_d3d12ma_allocation_release(self->d3d12.allocations[i]);
  arrfree(self->d3d12.allocations);
  if (self->d3d12.ownsAllocation) {
    if (self->d3d12.usesGeometryAllocation)
      releaseGeometryDescriptorArena(device, &self->d3d12.allocation);
    else {
      const struct RIDescriptorArenaFence retire = ri_d3d12_graphics_retire_fence(device);
      releaseDescriptorArena(device, &self->d3d12.allocation, &retire);
    }
    if (self->d3d12.geometryAllocation.resourceCount)
      releaseGeometryDescriptorArena(device, &self->d3d12.geometryAllocation);
    self->d3d12.ownsAllocation = false;
  }
  arrfree(self->d3d12.bindings);
  // Soma: `d3d12 = {}`, whose member initializers put the root parameters and the
  // geometry range offset back to UINT32_MAX.
  memset(&self->d3d12, 0, sizeof(self->d3d12));
  self->d3d12.resourceRootParameter = UINT32_MAX;
  self->d3d12.geometryRootParameter = UINT32_MAX;
  self->d3d12.samplerRootParameter = UINT32_MAX;
  self->d3d12.geometryRangeOffset = UINT32_MAX;
}

// Soma: the per-write validation at the top of writeDescriptors' D3D12 block.
static bool ri_d3d12_bindless_write_valid(const struct RIBindlessD3D12Binding *binding,
                                          const struct RIBindlessWriteBinding *write) {
  bool valid = binding && write->arrayElement < (binding ? binding->descriptorCount : 0);
  if (valid && binding->descriptorOffset > UINT32_MAX - write->arrayElement)
    valid = false;
  // A geometry binding is backed by the device-wide raw-SRV arena, not by
  // this set's allocation: initialize() skips it and forces its
  // descriptorOffset to 0. Writing one here would resolve to
  // resourceTableBase + arrayElement and silently clobber an unrelated
  // ordinary descriptor -- in GlobalManagedSets, the textures_2d array.
  // Its reflected descriptorCount is UINT_MAX, so the range check above
  // catches nothing.
  if (valid && binding->geometryHeap)
    valid = false;
  if (!valid || ri_descriptor_is_empty(&write->descriptor))
    return valid;

  const enum RIDescriptorType_e type = (enum RIDescriptorType_e)write->descriptor.type;
  const bool descriptorClassOk =
      (binding->registerClass == RI_BINDLESS_REGISTER_CBV &&
       type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER) ||
      (binding->registerClass == RI_BINDLESS_REGISTER_SRV &&
       (type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER || type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
        type == RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE)) ||
      (binding->registerClass == RI_BINDLESS_REGISTER_UAV &&
       (type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER || type == RI_DESCRIPTOR_TYPE_STORAGE_IMAGE)) ||
      (binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER &&
       type == RI_DESCRIPTOR_TYPE_SAMPLER);
  valid = ri_d3d12_isValidRIDescriptorType(write->descriptor.type) && descriptorClassOk;
  if (valid && binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER) {
    valid = type == RI_DESCRIPTOR_TYPE_SAMPLER &&
            write->descriptor.payload.sampler.initialized != 0 &&
            write->descriptor.payload.sampler.d3d12Desc.MaxLOD >=
                write->descriptor.payload.sampler.d3d12Desc.MinLOD;
  } else if (valid && binding->registerClass == RI_BINDLESS_REGISTER_CBV) {
    const struct RIDescriptorBufferPayload *buffer = &write->descriptor.payload.buffer;
    const bool roundable = buffer->range <= UINT64_MAX - 255u;
    const uint64_t rounded = roundable ? ((buffer->range + 255u) & ~(UINT64)255u) : 0;
    valid = type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER && buffer->nativeResource != NULL &&
            buffer->size != 0 && buffer->range != 0 && rounded != 0 && rounded <= UINT_MAX &&
            buffer->offset % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 0 &&
            buffer->offset <= buffer->size && rounded <= buffer->size - buffer->offset;
  } else if (valid && (binding->registerClass == RI_BINDLESS_REGISTER_SRV ||
                       binding->registerClass == RI_BINDLESS_REGISTER_UAV)) {
    if (type == RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE) {
      valid = binding->registerClass == RI_BINDLESS_REGISTER_SRV &&
              write->descriptor.payload.accel.gpuVA != 0 &&
              write->descriptor.payload.accel.nativeResource != NULL;
    } else if (type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
               type == RI_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
      const bool sampled = type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      const struct RIDescriptorTexturePayload *texture = &write->descriptor.payload.texture;
      ID3D12Resource *resource = texture->nativeResource;
      if ((sampled && binding->registerClass != RI_BINDLESS_REGISTER_SRV) ||
          (!sampled && binding->registerClass != RI_BINDLESS_REGISTER_UAV) || !resource ||
          texture->nativeFormat == DXGI_FORMAT_UNKNOWN || !texture->mipNum ||
          !texture->layerNum) {
        valid = false;
      } else {
        D3D12_RESOURCE_DESC rd;
        ID3D12Resource_GetDesc(resource, &rd);
        D3D12_SHADER_RESOURCE_VIEW_DESC srv;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav;
        memset(&srv, 0, sizeof(srv));
        memset(&uav, 0, sizeof(uav));
        const bool viewOk = sampled ? ri_d3d12_texture_view(&srv, texture)
                                    : ri_d3d12_texture_uav(&uav, texture, resource);
        // Layout pinned to COMMON, so SRV and UAV access coexist and a
        // combined read+write state is legal when sampling; see the
        // matching allowance in bindDescriptors' validBinding.
        const bool simultaneous =
            (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) != 0;
        const bool stateOk =
            sampled
                ? simultaneous ||
                      ((texture->state & RI_RESOURCE_STATE_SHADER_RESOURCE) != 0 &&
                       !(texture->state &
                         (RI_RESOURCE_STATE_STORAGE_READ | RI_RESOURCE_STATE_STORAGE_WRITE |
                          RI_RESOURCE_STATE_COPY_DST | RI_RESOURCE_STATE_COPY_SRC)))
                : (texture->state &
                   (RI_RESOURCE_STATE_GENERAL | RI_RESOURCE_STATE_STORAGE_READ |
                    RI_RESOURCE_STATE_STORAGE_WRITE | RI_RESOURCE_STATE_UNORDERED_ACCESS)) != 0;
        // SRV and UAV dimensions are different enums; compare as integers.
        const uint32_t viewDimension =
            sampled ? (uint32_t)srv.ViewDimension : (uint32_t)uav.ViewDimension;
        const DXGI_FORMAT viewFormat = sampled ? srv.Format : uav.Format;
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
        const bool layerRangeOk =
            rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                ? (texture->baseLayer == 0 && texture->layerNum == 1)
                : (texture->baseLayer < rd.DepthOrArraySize &&
                   texture->layerNum <= rd.DepthOrArraySize - texture->baseLayer);
        // binding->format only types the NULL descriptor written at
        // initialize(); a sampled Texture2D slot accepts any SRV format,
        // so bindless texture writes (BC, sRGB, R8, ...) must not be held
        // to it. Typed UAVs still need the declared format.
        const bool formatOk =
            sampled ? viewFormat != DXGI_FORMAT_UNKNOWN : viewFormat == binding->format;
        valid = viewOk && stateOk && layerRangeOk && resourceDimensionOk &&
                viewDimension == (sampled ? (uint32_t)binding->srvDimension
                                          : (uint32_t)binding->uavDimension) &&
                formatOk && texture->baseMip < rd.MipLevels &&
                texture->mipNum <= rd.MipLevels - texture->baseMip &&
                (!sampled || !(rd.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) &&
                (sampled || (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
      }
    } else {
      const struct RIDescriptorBufferPayload *buffer = &write->descriptor.payload.buffer;
      // This API has no shader reflection.  Keep the legacy four-argument
      // storageBuffer form valid by treating an entirely unspecified
      // shape as raw; explicit stride/structured metadata remains
      // honored.
      const bool raw = buffer->raw || (!buffer->raw && !buffer->structured && buffer->stride == 0);
      const bool structured = !raw;
      const uint32_t stride = raw ? 0 : buffer->stride;
      const uint64_t elementSize = raw ? 4 : stride;
      const uint64_t firstElement = elementSize ? buffer->offset / elementSize : 0;
      const uint64_t elementCount = elementSize ? buffer->range / elementSize : 0;
      valid = type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER && buffer->nativeResource != NULL &&
              buffer->size != 0 && buffer->range != 0 && buffer->offset <= buffer->size &&
              buffer->range <= buffer->size - buffer->offset &&
              !(buffer->raw && buffer->structured) && elementSize != 0 &&
              firstElement <= UINT_MAX && elementCount != 0 && elementCount <= UINT_MAX &&
              ((raw && buffer->offset % 4 == 0 && buffer->range % 4 == 0) ||
               (structured && stride != 0 && buffer->offset % stride == 0 &&
                buffer->range % stride == 0));
    }
  } else {
    valid = false;
  }
  return valid;
}

bool ri_bindless_descriptor_set_write_descriptors_d3d12(
    struct RIBindlessDescriptorSet *self, struct RIDevice *device,
    const struct RIBindlessWriteBinding *writes, size_t writeCount,
    const struct RIDescriptorArenaFence *completionFence) {
  if (!device || !self->d3d12.ownsAllocation)
    return false;
  if (writeCount == 0)
    return true;

  // The fence gate below protects descriptors that submitted work may still
  // read. It is per SLOT, not per set: an array element that has never been
  // written still holds the null descriptor initialize() placed there, so no
  // command list can be reading anything through it and filling it in is safe
  // at any time. Only overwriting a slot that already resolves to a resource
  // needs the fence. Applying the gate to the whole set instead rejected
  // every texture loaded after the first frame that bound the set, leaving
  // those slots null while their index still looked valid to the shader. A
  // slot is not recycled until the deferred-free queue has drained the index
  // return past the frames in flight, so a freshly allocated element is never
  // one an in-flight frame indexes.
  const bool fenceCompleted =
      completionFence && completionFence->fence &&
      ID3D12Fence_GetCompletedValue(completionFence->fence) >= completionFence->value;

  // Validate every write before touching a descriptor or retaining a new
  // resource. Unsupported image/AS descriptors are rejected rather than
  // being presented as D3D12 support by accident.
  bool allWritesValid = true;
  for (size_t wi = 0; wi < writeCount; ++wi) {
    const struct RIBindlessWriteBinding *write = &writes[wi];
    const struct RIBindlessD3D12Binding *binding = ri_find_binding(self, write->binding);
    if (!ri_d3d12_bindless_write_valid(binding, write)) {
      RI_Warning("Graphics", false,
                 "RIBindlessDescriptorSet::writeDescriptors (D3D12): rejected "
                 "write binding=%u element=%u type=%u%s",
                 write->binding, write->arrayElement, (unsigned)write->descriptor.type,
                 binding ? "" : " (binding not in set)");
      allWritesValid = false;
      continue;
    }
    // Sampler bindings keep no per-slot resource record, so they stay gated
    // as a whole once the set has been bound. An out-of-range slot is treated
    // as live for the same reason: the write loop below would skip the
    // retain, so there is no evidence the element is untouched.
    if (self->d3d12.hasBeenBound && !fenceCompleted &&
        !ri_descriptor_is_empty(&write->descriptor)) {
      const uint64_t slot = (uint64_t)binding->descriptorOffset + write->arrayElement;
      const bool live = binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER ||
                        slot >= (uint64_t)arrlen(self->d3d12.resources) ||
                        self->d3d12.resources[(size_t)slot] != NULL;
      if (live) {
        RI_Warning("Graphics", false,
                   "RIBindlessDescriptorSet::writeDescriptors (D3D12): rejected "
                   "write binding=%u element=%u; the slot is live and no "
                   "completed fence was supplied",
                   write->binding, write->arrayElement);
        allWritesValid = false;
      }
    }
  }
  if (!allWritesValid)
    return false;
  ID3D12DescriptorHeap *resourceHeap = NULL, *samplerHeap = NULL;
  if (!getDescriptorArenaHeaps(device, &resourceHeap, &samplerHeap))
    return false;
  ID3D12Device *d3dDevice = device->d3d12.device;
  const uint32_t resourceStride = ID3D12Device_GetDescriptorHandleIncrementSize(
      d3dDevice, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const uint32_t samplerStride =
      ID3D12Device_GetDescriptorHandleIncrementSize(d3dDevice, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
  const size_t resourceSlotCount = (size_t)arrlen(self->d3d12.resources);
  for (size_t wi = 0; wi < writeCount; ++wi) {
    const struct RIBindlessWriteBinding *write = &writes[wi];
    const struct RIBindlessD3D12Binding *binding = ri_find_binding(self, write->binding);
    const uint32_t base = binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER
                              ? self->d3d12.allocation.samplerOffset
                              : self->d3d12.resourceTableBase;
    uint32_t offset = base + binding->descriptorOffset + write->arrayElement;
    // An empty descriptor RELEASES the slot: restore the typed null
    // descriptor initialize() put there and drop the retained resource, so
    // the slot stops counting as live. Without this the index can be returned
    // to its pool and handed out again while `resources[slot]` still holds
    // the old resource, and the fence gate above then rejects every write the
    // next occupant makes -- leaving it reading the previous texture. The gate
    // deliberately exempts empty descriptors, so a release needs no fence;
    // callers must still only release once the GPU is past the frames that
    // referenced the slot.
    if (ri_descriptor_is_empty(&write->descriptor)) {
      const uint32_t resourceSlot = binding->descriptorOffset + write->arrayElement;
      const bool isSampler = binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER;
      const D3D12_CPU_DESCRIPTOR_HANDLE cpu =
          isSampler ? ri_d3d12_cpu(samplerHeap, offset, samplerStride)
                    : ri_d3d12_cpu(resourceHeap, offset, resourceStride);
      if (!ri_d3d12_write_null_slot(device, binding, cpu))
        return false;
      if (!isSampler && resourceSlot < resourceSlotCount)
        ri_d3d12_replace_slot(&self->d3d12.resources[resourceSlot],
                              &self->d3d12.allocations[resourceSlot], NULL, NULL);
      continue;
    }
    if (binding->registerClass == RI_BINDLESS_REGISTER_SAMPLER) {
      if (write->descriptor.type != RI_DESCRIPTOR_TYPE_SAMPLER ||
          !write->descriptor.payload.sampler.initialized ||
          write->descriptor.payload.sampler.d3d12Desc.MaxLOD <
              write->descriptor.payload.sampler.d3d12Desc.MinLOD)
        return false;
      ID3D12Device_CreateSampler(d3dDevice, &write->descriptor.payload.sampler.d3d12Desc,
                                 ri_d3d12_cpu(samplerHeap, offset, samplerStride));
      continue;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = ri_d3d12_cpu(resourceHeap, offset, resourceStride);
    const struct RIDescriptor *descriptor = &write->descriptor;
    if (binding->registerClass == RI_BINDLESS_REGISTER_CBV &&
        descriptor->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
      D3D12_CONSTANT_BUFFER_VIEW_DESC desc;
      memset(&desc, 0, sizeof(desc));
      desc.BufferLocation =
          descriptor->payload.buffer.nativeResource
              ? ID3D12Resource_GetGPUVirtualAddress(descriptor->payload.buffer.nativeResource) +
                    descriptor->payload.buffer.offset
              : 0;
      desc.SizeInBytes = (UINT)((descriptor->payload.buffer.range + 255) & ~(UINT64)255);
      ID3D12Device_CreateConstantBufferView(d3dDevice, &desc, cpu);
    } else if (descriptor->type == RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE &&
               binding->registerClass == RI_BINDLESS_REGISTER_SRV) {
      D3D12_SHADER_RESOURCE_VIEW_DESC desc;
      memset(&desc, 0, sizeof(desc));
      desc.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
      desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      desc.RaytracingAccelerationStructure.Location = descriptor->payload.accel.gpuVA;
      ID3D12Device_CreateShaderResourceView(d3dDevice, NULL, &desc, cpu);
    } else if (descriptor->type == RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
               binding->registerClass == RI_BINDLESS_REGISTER_SRV) {
      D3D12_SHADER_RESOURCE_VIEW_DESC desc;
      if (!ri_d3d12_texture_view(&desc, &descriptor->payload.texture))
        return false;
      ID3D12Device_CreateShaderResourceView(d3dDevice, descriptor->payload.texture.nativeResource,
                                            &desc, cpu);
    } else if (descriptor->type == RI_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
               binding->registerClass == RI_BINDLESS_REGISTER_UAV) {
      D3D12_UNORDERED_ACCESS_VIEW_DESC desc;
      if (!ri_d3d12_texture_uav(&desc, &descriptor->payload.texture,
                                descriptor->payload.texture.nativeResource))
        return false;
      ID3D12Device_CreateUnorderedAccessView(
          d3dDevice, descriptor->payload.texture.nativeResource, NULL, &desc, cpu);
    } else if ((binding->registerClass == RI_BINDLESS_REGISTER_SRV ||
                binding->registerClass == RI_BINDLESS_REGISTER_UAV) &&
               (descriptor->type == RI_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                descriptor->type == RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER)) {
      const bool raw = descriptor->payload.buffer.raw ||
                       (!descriptor->payload.buffer.raw && !descriptor->payload.buffer.structured &&
                        descriptor->payload.buffer.stride == 0);
      const uint32_t stride = raw ? 0 : descriptor->payload.buffer.stride;
      const uint64_t elements = descriptor->payload.buffer.range / (raw ? 4 : stride);
      if (binding->registerClass == RI_BINDLESS_REGISTER_SRV) {
        D3D12_SHADER_RESOURCE_VIEW_DESC desc;
        memset(&desc, 0, sizeof(desc));
        desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        desc.Format = raw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
        desc.Buffer.FirstElement = descriptor->payload.buffer.offset / (raw ? 4 : stride);
        desc.Buffer.NumElements = (UINT)elements;
        desc.Buffer.StructureByteStride = raw ? 0 : stride;
        desc.Buffer.Flags = raw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        ID3D12Device_CreateShaderResourceView(d3dDevice, descriptor->payload.buffer.nativeResource,
                                              &desc, cpu);
      } else {
        D3D12_UNORDERED_ACCESS_VIEW_DESC desc;
        memset(&desc, 0, sizeof(desc));
        desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        desc.Format = raw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
        desc.Buffer.FirstElement = descriptor->payload.buffer.offset / (raw ? 4 : stride);
        desc.Buffer.NumElements = (UINT)elements;
        desc.Buffer.StructureByteStride = raw ? 0 : stride;
        desc.Buffer.Flags = raw ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
        RI_Assert(ri_d3d12_bufferAllowsUav(descriptor->payload.buffer.nativeResource),
                  "RIProgram: storage buffer bound as a UAV was created without UAV support "
                  "(host-mapped buffers are read-only)");
        ID3D12Device_CreateUnorderedAccessView(
            d3dDevice, descriptor->payload.buffer.nativeResource, NULL, &desc, cpu);
      }
    }

    const uint32_t resourceSlot = binding->descriptorOffset + write->arrayElement;
    if (resourceSlot < resourceSlotCount) {
      ID3D12Resource *resource = NULL;
      struct RID3D12MAAllocation *allocation = NULL;
      ri_d3d12_descriptor_identity(descriptor, &resource, &allocation);
      ri_d3d12_replace_slot(&self->d3d12.resources[resourceSlot],
                            &self->d3d12.allocations[resourceSlot], resource, allocation);
    }
  }
  return true;
}

#endif
