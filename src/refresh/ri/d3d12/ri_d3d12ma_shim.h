#ifndef RI_D3D12MA_SHIM_H
#define RI_D3D12MA_SHIM_H

/* C access to D3D12 Memory Allocator, which is a C++ library. RI holds its allocator
 * and allocations as the opaque handles below (they are D3D12MA::Allocator* and
 * D3D12MA::Allocation* behind a cast); ri_d3d12ma_shim.cpp is the only translation
 * unit that sees the library. Each function is the method of the same name. */

#include <stdint.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#ifdef __cplusplus
extern "C" {
#endif

struct RID3D12MAAllocator;
struct RID3D12MAAllocation;

/* D3D12MA::ALLOCATION_FLAGS (only the values RI uses). */
#define RI_D3D12MA_ALLOCATION_FLAG_NONE 0u

/* D3D12MA::ALLOCATION_DESC. CustomPool and pPrivateData are not exposed. */
struct RID3D12MAAllocationDesc {
	uint32_t Flags; /* RI_D3D12MA_ALLOCATION_FLAG_* */
	D3D12_HEAP_TYPE HeapType;
	D3D12_HEAP_FLAGS ExtraHeapFlags;
};

/* D3D12MA::Budget, with its Statistics member flattened. */
struct RID3D12MABudget {
	uint64_t BlockBytes;      /* Stats.BlockBytes */
	uint64_t AllocationBytes; /* Stats.AllocationBytes */
	uint64_t UsageBytes;
	uint64_t BudgetBytes;
};

/* D3D12MA::CreateAllocator with a default ALLOCATOR_DESC for (device, adapter). */
HRESULT ri_d3d12ma_create_allocator(ID3D12Device *device, IDXGIAdapter *adapter,
									struct RID3D12MAAllocator **outAllocator);
void ri_d3d12ma_allocator_release(struct RID3D12MAAllocator *allocator);
/* Allocator::GetBudget. Either out pointer may be NULL. */
void ri_d3d12ma_allocator_get_budget(struct RID3D12MAAllocator *allocator,
									 struct RID3D12MABudget *outLocal,
									 struct RID3D12MABudget *outNonLocal);
/* Allocator::CreateResource. `riid`/`outResource` are the IID_PPV_ARGS pair. */
HRESULT ri_d3d12ma_allocator_create_resource(struct RID3D12MAAllocator *allocator,
											 const struct RID3D12MAAllocationDesc *allocationDesc,
											 const D3D12_RESOURCE_DESC *resourceDesc,
											 D3D12_RESOURCE_STATES initialResourceState,
											 const D3D12_CLEAR_VALUE *optimizedClearValue,
											 struct RID3D12MAAllocation **outAllocation,
											 REFIID riid, void **outResource);

uint32_t ri_d3d12ma_allocation_add_ref(struct RID3D12MAAllocation *allocation);
uint32_t ri_d3d12ma_allocation_release(struct RID3D12MAAllocation *allocation);
uint64_t ri_d3d12ma_allocation_get_size(struct RID3D12MAAllocation *allocation);
void ri_d3d12ma_allocation_set_name(struct RID3D12MAAllocation *allocation, LPCWSTR name);

#ifdef __cplusplus
}
#endif

#endif
