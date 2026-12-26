// The one translation unit that instantiates D3D12 Memory Allocator and the only C++
// in the D3D12 backend. RI itself is C and reaches the library through the functions
// of ri_d3d12ma_shim.h. The library source is compiled as part of this file
// (extern/D3D12MemoryAllocator/src is on this file's include path).
#include "ri_d3d12ma_shim.h"

#include "D3D12MemAlloc.h"
#include "D3D12MemAlloc.cpp"

static D3D12MA::Allocator *ri_allocator(struct RID3D12MAAllocator *allocator) {
  return reinterpret_cast<D3D12MA::Allocator *>(allocator);
}
static D3D12MA::Allocation *ri_allocation(struct RID3D12MAAllocation *allocation) {
  return reinterpret_cast<D3D12MA::Allocation *>(allocation);
}

static void ri_copy_budget(const D3D12MA::Budget &in, struct RID3D12MABudget *out) {
  if (!out)
    return;
  out->BlockBytes = in.Stats.BlockBytes;
  out->AllocationBytes = in.Stats.AllocationBytes;
  out->UsageBytes = in.UsageBytes;
  out->BudgetBytes = in.BudgetBytes;
}

extern "C" {

HRESULT ri_d3d12ma_create_allocator(ID3D12Device *device, IDXGIAdapter *adapter,
                                    struct RID3D12MAAllocator **outAllocator) {
  if (!outAllocator)
    return E_POINTER;
  *outAllocator = nullptr;
  D3D12MA::ALLOCATOR_DESC allocatorDesc = {};
  allocatorDesc.pDevice = device;
  allocatorDesc.pAdapter = adapter;
  D3D12MA::Allocator *allocator = nullptr;
  const HRESULT hr = D3D12MA::CreateAllocator(&allocatorDesc, &allocator);
  if (SUCCEEDED(hr))
    *outAllocator = reinterpret_cast<struct RID3D12MAAllocator *>(allocator);
  return hr;
}

void ri_d3d12ma_allocator_release(struct RID3D12MAAllocator *allocator) {
  if (allocator)
    ri_allocator(allocator)->Release();
}

void ri_d3d12ma_allocator_get_budget(struct RID3D12MAAllocator *allocator,
                                     struct RID3D12MABudget *outLocal,
                                     struct RID3D12MABudget *outNonLocal) {
  D3D12MA::Budget local = {};
  D3D12MA::Budget nonLocal = {};
  ri_allocator(allocator)->GetBudget(&local, &nonLocal);
  ri_copy_budget(local, outLocal);
  ri_copy_budget(nonLocal, outNonLocal);
}

HRESULT ri_d3d12ma_allocator_create_resource(struct RID3D12MAAllocator *allocator,
                                             const struct RID3D12MAAllocationDesc *allocationDesc,
                                             const D3D12_RESOURCE_DESC *resourceDesc,
                                             D3D12_RESOURCE_STATES initialResourceState,
                                             const D3D12_CLEAR_VALUE *optimizedClearValue,
                                             struct RID3D12MAAllocation **outAllocation,
                                             REFIID riid, void **outResource) {
  D3D12MA::ALLOCATION_DESC desc = {};
  desc.Flags = static_cast<D3D12MA::ALLOCATION_FLAGS>(allocationDesc->Flags);
  desc.HeapType = allocationDesc->HeapType;
  desc.ExtraHeapFlags = allocationDesc->ExtraHeapFlags;
  D3D12MA::Allocation *allocation = nullptr;
  const HRESULT hr = ri_allocator(allocator)->CreateResource(
      &desc, resourceDesc, initialResourceState, optimizedClearValue, &allocation, riid,
      outResource);
  if (outAllocation)
    *outAllocation = reinterpret_cast<struct RID3D12MAAllocation *>(allocation);
  else if (allocation)
    allocation->Release();
  return hr;
}

uint32_t ri_d3d12ma_allocation_add_ref(struct RID3D12MAAllocation *allocation) {
  return static_cast<uint32_t>(ri_allocation(allocation)->AddRef());
}

uint32_t ri_d3d12ma_allocation_release(struct RID3D12MAAllocation *allocation) {
  return static_cast<uint32_t>(ri_allocation(allocation)->Release());
}

uint64_t ri_d3d12ma_allocation_get_size(struct RID3D12MAAllocation *allocation) {
  return ri_allocation(allocation)->GetSize();
}

void ri_d3d12ma_allocation_set_name(struct RID3D12MAAllocation *allocation, LPCWSTR name) {
  ri_allocation(allocation)->SetName(name);
}

} // extern "C"
