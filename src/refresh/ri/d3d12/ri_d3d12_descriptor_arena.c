// The device-wide D3D12 descriptor arena declared in ri_descriptor_set_allocator.h.
// In Soma this is the #if (DEVICE_IMPL_D3D12) half of RIDescriptorSetAllocator.cpp;
// the non-D3D12 stubs stay in ri_descriptor_set_allocator.c.
#include "ri_descriptor_set_allocator.h"
#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"
#if ( DEVICE_IMPL_D3D12 )
#include "d3d12/ri_d3d12.h"
#endif
#include <stdlib.h>
#include <string.h>

#if ( DEVICE_IMPL_D3D12 )

// D3D12 permits one shader-visible CBV/SRV/UAV heap of up to 1,000,000 entries
// and one sampler heap of up to 2048 entries.  All bindless and raw geometry
// SRVs therefore use this device-wide arena; command lists cannot bind a second
// shader-visible resource heap concurrently.  The limit is decimal, not 2^20:
// NVIDIA rejects a 1024*1024 heap with E_INVALIDARG, which failed device init.
#define kResourceCapacity ( (uint32_t)D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_2 )
#define kSamplerCapacity 2048u

struct ArenaRange {
	uint32_t offset;
	uint32_t count;
};
struct PendingRange {
	struct RIDescriptorArenaAllocation allocation;
	struct RIDescriptorArenaFence fence;
};
// A content-keyed sampler table shared by every program table that carries
// the same samplers. The descs are kept so a hash hit can be confirmed before
// two different tables alias. lastRelease is the fence of the most recent
// release; an unreferenced table is evicted behind it.
struct SamplerTable {
	uint32_t offset;
	uint32_t count;
	uint32_t refs;
	bool unfenced;
	struct RIDescriptorArenaFence lastRelease;
	D3D12_SAMPLER_DESC *descs; // malloc'd, `count` entries
};
struct SamplerTableEntry {
	uint64_t key;
	struct SamplerTable value;
};
struct ArenaState {
	struct RIDevice *device;
	ID3D12DescriptorHeap *resourceHeap;
	ID3D12DescriptorHeap *samplerHeap;
	uint32_t nextResource;
	uint32_t nextGeometry;
	uint32_t nextSampler;
	struct ArenaRange *freeResources; // stb_ds arrays
	struct ArenaRange *freeSamplers;
	// Geometry slots whose buffers have been retired against the D3D12
	// timeline (see recycleGeometryDescriptorArena).
	struct ArenaRange *freeGeometry;
	// Ranges released without a queue fence are quarantined until arena
	// teardown. They are never eligible for immediate reuse.
	struct ArenaRange *retiredResources;
	struct ArenaRange *retiredSamplers;
	struct PendingRange *pending;
	// Only exact live allocations may be released. This prevents malformed or
	// partially overlapping ranges from entering a free list.
	struct RIDescriptorArenaAllocation *live;
	struct RIDescriptorArenaAllocation *liveGeometry;
	struct SamplerTableEntry *samplerTables; // stb_ds hash map
};
static struct ArenaState *g_arenas; // stb_ds array

static struct ArenaState *findArena( struct RIDevice *device ) {
	for( size_t i = 0; i < (size_t)arrlen( g_arenas ); ++i )
		if( g_arenas[i].device == device ) return &g_arenas[i];
	return NULL;
}

static int compareRangeOffset( const void *lhs, const void *rhs ) {
	const struct ArenaRange *a = (const struct ArenaRange *)lhs;
	const struct ArenaRange *b = (const struct ArenaRange *)rhs;
	return a->offset < b->offset ? -1 : ( a->offset > b->offset ? 1 : 0 );
}

// Sorts by offset and coalesces touching/overlapping ranges in place.
static void mergeRange( struct ArenaRange **rangesPtr, struct ArenaRange range ) {
	if( !range.count ) return;
	arrpush( *rangesPtr, range );
	struct ArenaRange *ranges = *rangesPtr;
	const size_t num = (size_t)arrlen( ranges );
	qsort( ranges, num, sizeof( ranges[0] ), compareRangeOffset );
	size_t mergedNum = 0;
	for( size_t i = 0; i < num; ++i ) {
		const struct ArenaRange item = ranges[i];
		if( mergedNum && (uint64_t)ranges[mergedNum - 1].offset + ranges[mergedNum - 1].count >= item.offset ) {
			struct ArenaRange *back = &ranges[mergedNum - 1];
			const uint64_t backEnd = (uint64_t)back->offset + back->count;
			const uint64_t itemEnd = (uint64_t)item.offset + item.count;
			const uint64_t end = backEnd > itemEnd ? backEnd : itemEnd;
			back->count = (uint32_t)( end - back->offset );
		} else ranges[mergedNum++] = item;
	}
	arrsetlen( ranges, mergedNum );
	*rangesPtr = ranges;
}

static bool takeRange( struct ArenaRange **rangesPtr, uint32_t count, uint32_t *offset ) {
	if( !count ) { *offset = 0; return true; }
	struct ArenaRange *ranges = *rangesPtr;
	for( size_t i = 0; i < (size_t)arrlen( ranges ); ++i ) {
		if( ranges[i].count < count ) continue;
		*offset = ranges[i].offset;
		ranges[i].offset += count;
		ranges[i].count -= count;
		if( !ranges[i].count ) arrdel( ranges, i );
		return true;
	}
	return false;
}

static bool rangeContains( const struct ArenaRange *outer, uint32_t offset, uint32_t count ) {
	return count && offset >= outer->offset &&
		(uint64_t)offset + count <= (uint64_t)outer->offset + outer->count;
}

static bool sameAllocation( const struct RIDescriptorArenaAllocation *a,
	const struct RIDescriptorArenaAllocation *b ) {
	return a->resourceOffset == b->resourceOffset &&
		a->samplerOffset == b->samplerOffset &&
		a->resourceCount == b->resourceCount &&
		a->samplerCount == b->samplerCount;
}

static bool validOrdinaryAllocation( const struct RIDescriptorArenaAllocation *allocation ) {
	return ( allocation->resourceCount || allocation->resourceOffset == 0 ) &&
		( allocation->samplerCount || allocation->samplerOffset == 0 ) &&
		allocation->resourceCount <= kResourceCapacity &&
		( allocation->resourceCount == 0 ||
		  ( allocation->resourceOffset >= RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY &&
		    allocation->resourceOffset <= kResourceCapacity - allocation->resourceCount ) ) &&
		allocation->samplerCount <= kSamplerCapacity &&
		( allocation->samplerCount == 0 ||
		  allocation->samplerOffset <= kSamplerCapacity - allocation->samplerCount );
}

static bool eraseLive( struct RIDescriptorArenaAllocation **livePtr,
	const struct RIDescriptorArenaAllocation *allocation ) {
	struct RIDescriptorArenaAllocation *live = *livePtr;
	for( size_t i = 0; i < (size_t)arrlen( live ); ++i ) {
		if( !sameAllocation( &live[i], allocation ) ) continue;
		arrdel( live, i );
		return true;
	}
	return false;
}

static bool alreadyReleased( const struct ArenaState *arena,
	const struct RIDescriptorArenaAllocation *allocation ) {
	for( size_t i = 0; i < (size_t)arrlen( arena->pending ); ++i )
		if( sameAllocation( &arena->pending[i].allocation, allocation ) ) return true;
	for( size_t i = 0; i < (size_t)arrlen( arena->retiredSamplers ); ++i )
		if( rangeContains( &arena->retiredSamplers[i], allocation->samplerOffset, allocation->samplerCount ) ) return true;
	for( size_t i = 0; i < (size_t)arrlen( arena->retiredResources ); ++i )
		if( rangeContains( &arena->retiredResources[i], allocation->resourceOffset, allocation->resourceCount ) ) return true;
	if( !allocation->resourceCount ) {
		for( size_t i = 0; i < (size_t)arrlen( arena->freeSamplers ); ++i )
			if( rangeContains( &arena->freeSamplers[i], allocation->samplerOffset, allocation->samplerCount ) ) return true;
		return false;
	}
	for( size_t i = 0; i < (size_t)arrlen( arena->freeResources ); ++i )
		if( rangeContains( &arena->freeResources[i], allocation->resourceOffset, allocation->resourceCount ) ) {
			bool samplerFree = !allocation->samplerCount;
			for( size_t j = 0; j < (size_t)arrlen( arena->freeSamplers ); ++j )
				if( rangeContains( &arena->freeSamplers[j], allocation->samplerOffset, allocation->samplerCount ) )
					samplerFree = true;
			if( samplerFree ) return true;
		}
	return false;
}

#ifndef NDEBUG
static bool rangesOverlap( uint32_t aOffset, uint32_t aCount, uint32_t bOffset, uint32_t bCount ) {
	return aCount && bCount && (uint64_t)aOffset < (uint64_t)bOffset + bCount &&
		(uint64_t)bOffset < (uint64_t)aOffset + aCount;
}
#endif

static uint32_t sumRanges( const struct ArenaRange *ranges ) {
	uint32_t total = 0;
	for( size_t i = 0; i < (size_t)arrlen( ranges ); ++i ) total += ranges[i].count;
	return total;
}

bool initDescriptorArena( struct RIDevice *device )
{
	if( !device || !device->d3d12.device ) return false;
	if( findArena( device ) ) return true;
	struct ArenaState arena = { 0 };
	arena.device = device;
	D3D12_DESCRIPTOR_HEAP_DESC resourceDesc = { 0 };
	resourceDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	resourceDesc.NumDescriptors = kResourceCapacity;
	resourceDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	if( !D3D12_WrapResult( ID3D12Device_CreateDescriptorHeap( device->d3d12.device, &resourceDesc,
		&IID_ID3D12DescriptorHeap, (void **)&arena.resourceHeap ) ) ) return false;
	D3D12_DESCRIPTOR_HEAP_DESC samplerDesc = { 0 };
	samplerDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
	samplerDesc.NumDescriptors = kSamplerCapacity;
	samplerDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	if( !D3D12_WrapResult( ID3D12Device_CreateDescriptorHeap( device->d3d12.device, &samplerDesc,
		&IID_ID3D12DescriptorHeap, (void **)&arena.samplerHeap ) ) ) {
		ID3D12DescriptorHeap_Release( arena.resourceHeap );
		return false;
	}
	arrpush( g_arenas, arena );
	return true;
}

bool getDescriptorArenaHeaps( struct RIDevice *device,
	ID3D12DescriptorHeap **resourceHeap, ID3D12DescriptorHeap **samplerHeap )
{
	if( resourceHeap ) *resourceHeap = NULL;
	if( samplerHeap ) *samplerHeap = NULL;
	struct ArenaState *arena = findArena( device );
	if( !arena || !arena->resourceHeap || !arena->samplerHeap ) return false;
	if( resourceHeap ) *resourceHeap = arena->resourceHeap;
	if( samplerHeap ) *samplerHeap = arena->samplerHeap;
	return true;
}

void reclaimDescriptorArena( struct RIDevice *device )
{
	struct ArenaState *arena = findArena( device );
	if( !arena ) return;
	for( size_t i = 0; i < (size_t)arrlen( arena->pending ); ) {
		const struct PendingRange pending = arena->pending[i];
		if( pending.fence.fence && ID3D12Fence_GetCompletedValue( pending.fence.fence ) < pending.fence.value ) {
			++i;
			continue;
		}
		mergeRange( &arena->freeResources, ( struct ArenaRange ){ pending.allocation.resourceOffset, pending.allocation.resourceCount } );
		mergeRange( &arena->freeSamplers, ( struct ArenaRange ){ pending.allocation.samplerOffset, pending.allocation.samplerCount } );
		if( pending.fence.fence ) ID3D12Fence_Release( pending.fence.fence );
		arrdel( arena->pending, i );
	}
}

// Hands every unreferenced shared sampler table back to the heap behind the
// fence of its last release, then reclaims whatever has already retired.
// Returns whether anything was evicted.
static bool evictUnreferencedSamplerTables( struct RIDevice *device, struct ArenaState *arena )
{
	bool evicted = false;
	for( size_t i = 0; i < (size_t)hmlen( arena->samplerTables ); ) {
		const struct SamplerTable table = arena->samplerTables[i].value;
		if( table.refs ) { ++i; continue; }
		struct RIDescriptorArenaAllocation allocation = { 0 };
		allocation.samplerOffset = table.offset;
		allocation.samplerCount = table.count;
		if( !table.unfenced && table.lastRelease.fence ) {
			// The table's reference to the fence moves into the pending entry.
			const struct PendingRange pending = { allocation, table.lastRelease };
			arrpush( arena->pending, pending );
		} else {
			if( table.lastRelease.fence ) ID3D12Fence_Release( table.lastRelease.fence );
			mergeRange( &arena->retiredSamplers, ( struct ArenaRange ){ table.offset, table.count } );
		}
		free( table.descs );
		// hmdel moves the last entry into slot i, so i is not advanced.
		const uint64_t key = arena->samplerTables[i].key;
		(void)hmdel( arena->samplerTables, key );
		evicted = true;
	}
	if( evicted ) reclaimDescriptorArena( device );
	return evicted;
}

// Claims a sampler range, from the free list first and the bump cursor second.
// Nothing needs rolling back on failure.
static bool claimSamplers( struct ArenaState *arena, uint32_t count, uint32_t *offset )
{
	if( takeRange( &arena->freeSamplers, count, offset ) ) return true;
	if( arena->nextSampler > kSamplerCapacity || count > kSamplerCapacity - arena->nextSampler )
		return false;
	*offset = arena->nextSampler;
	arena->nextSampler += count;
	return true;
}

bool acquireSamplerTableArena( struct RIDevice *device,
	const D3D12_SAMPLER_DESC *descs, uint32_t count,
	uint32_t *outOffset, uint64_t *outKey )
{
	if( !outOffset || !outKey || !count || !descs ) return false;
	*outOffset = 0;
	*outKey = 0;
	if( !initDescriptorArena( device ) ) return false;
	struct ArenaState *arena = findArena( device );
	const size_t bytes = sizeof( D3D12_SAMPLER_DESC ) * count;
	uint64_t key = hash_data( hash_u64( HASH_INITIAL_VALUE, count ), descs, bytes );
	// Key 0 means "no table" to callers; a collision probes to the next key.
	for( ;; ++key ) {
		if( !key ) continue;
		const ptrdiff_t index = hmgeti( arena->samplerTables, key );
		if( index < 0 ) break;
		struct SamplerTable *table = &arena->samplerTables[index].value;
		if( table->count == count && memcmp( table->descs, descs, bytes ) == 0 ) {
			table->refs++;
			*outOffset = table->offset;
			*outKey = key;
			return true;
		}
	}
	reclaimDescriptorArena( device );
	uint32_t offset = 0;
	if( !claimSamplers( arena, count, &offset ) &&
		!( evictUnreferencedSamplerTables( device, arena ) &&
		   claimSamplers( arena, count, &offset ) ) )
		return false;
#ifndef NDEBUG
	for( size_t i = 0; i < (size_t)arrlen( arena->live ); ++i ) {
		const struct RIDescriptorArenaAllocation *other = &arena->live[i];
		RI_Assert( !( other->samplerCount && offset < other->samplerOffset + other->samplerCount &&
			other->samplerOffset < offset + count ), "shared sampler table overlaps a live sampler range" );
	}
	for( size_t i = 0; i < (size_t)hmlen( arena->samplerTables ); ++i ) {
		const struct SamplerTable *other = &arena->samplerTables[i].value;
		RI_Assert( !( offset < other->offset + other->count &&
			other->offset < offset + count ), "shared sampler table overlaps another shared table" );
	}
#endif
	const UINT stride = ID3D12Device_GetDescriptorHandleIncrementSize( device->d3d12.device,
		D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER );
	D3D12_CPU_DESCRIPTOR_HANDLE cpu;
	ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart( arena->samplerHeap, &cpu );
	cpu.ptr += (SIZE_T)offset * stride;
	for( uint32_t i = 0; i < count; ++i, cpu.ptr += stride )
		ID3D12Device_CreateSampler( device->d3d12.device, &descs[i], cpu );
	struct SamplerTable table = { 0 };
	table.offset = offset;
	table.count = count;
	table.refs = 1;
	table.descs = (D3D12_SAMPLER_DESC *)malloc( bytes );
	memcpy( table.descs, descs, bytes );
	hmput( arena->samplerTables, key, table );
	*outOffset = offset;
	*outKey = key;
	return true;
}

void releaseSamplerTableArena( struct RIDevice *device, uint64_t key,
	const struct RIDescriptorArenaFence *fence )
{
	struct ArenaState *arena = findArena( device );
	if( !arena || !key ) return;
	const ptrdiff_t index = hmgeti( arena->samplerTables, key );
	if( index < 0 || !arena->samplerTables[index].value.refs ) return;
	struct SamplerTable *table = &arena->samplerTables[index].value;
	// Track the latest release fence: the timeline only moves forward, so it
	// covers every earlier submission that referenced the table. A null fence
	// carries no completion proof, so once one is seen the table retires
	// permanently on eviction whatever later releases supply.
	if( !fence || !fence->fence || !fence->value ) table->unfenced = true;
	else {
		ID3D12Fence_AddRef( fence->fence );
		if( table->lastRelease.fence ) ID3D12Fence_Release( table->lastRelease.fence );
		table->lastRelease = *fence;
	}
	table->refs--;
}

bool allocateDescriptorArena( struct RIDevice *device, uint32_t resourceCount,
	uint32_t samplerCount, struct RIDescriptorArenaAllocation *out )
{
	if( !out ) return false;
	memset( out, 0, sizeof( *out ) );
	// Empty descriptor tables are valid (and useful for programs containing
	// only root constants), and need no heap state at all.
	if( !resourceCount && !samplerCount ) return true;
	if( !initDescriptorArena( device ) ) return false;
	struct ArenaState *arena = findArena( device );
	reclaimDescriptorArena( device );
	uint32_t resourceOffset = 0, samplerOffset = 0;
	const bool resourceFromFree = takeRange( &arena->freeResources, resourceCount, &resourceOffset );
	if( !resourceFromFree ) {
		// Keep the raw geometry namespace disjoint from all program-owned
		// descriptor tables.  Geometry indices are embedded in UniformObject and
		// cannot be retargeted when a normal table is recycled.
		if( arena->nextResource < RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY )
			arena->nextResource = RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY;
		if( arena->nextResource > kResourceCapacity || resourceCount > kResourceCapacity - arena->nextResource ) return false;
		resourceOffset = arena->nextResource;
		arena->nextResource += resourceCount;
	}
	if( !claimSamplers( arena, samplerCount, &samplerOffset ) &&
		!( evictUnreferencedSamplerTables( device, arena ) &&
		   claimSamplers( arena, samplerCount, &samplerOffset ) ) ) {
		// Roll back the resource claim.  It is not fence-gated yet.  A bump
		// claim must rewind the bump cursor; returning it only to the free
		// list would leave the cursor above the restored range and makes the
		// ownership invariant needlessly fragile.
		if( resourceFromFree )
			mergeRange( &arena->freeResources, ( struct ArenaRange ){ resourceOffset, resourceCount } );
		else
			arena->nextResource = resourceOffset;
		return false;
	}
	out->resourceOffset = resourceOffset;
	out->samplerOffset = samplerOffset;
	out->resourceCount = resourceCount;
	out->samplerCount = samplerCount;
#ifndef NDEBUG
	// A range handed out twice lets one table silently overwrite another's
	// descriptors; catch it where the second owner is created.
	for( size_t i = 0; i < (size_t)arrlen( arena->live ); ++i ) {
		const struct RIDescriptorArenaAllocation *other = &arena->live[i];
		RI_Assert( !rangesOverlap( resourceOffset, resourceCount, other->resourceOffset, other->resourceCount ), "descriptor arena resource range handed out twice" );
		RI_Assert( !rangesOverlap( samplerOffset, samplerCount, other->samplerOffset, other->samplerCount ), "descriptor arena sampler range handed out twice" );
	}
	for( size_t i = 0; i < (size_t)hmlen( arena->samplerTables ); ++i ) {
		const struct SamplerTable *table = &arena->samplerTables[i].value;
		RI_Assert( !rangesOverlap( samplerOffset, samplerCount, table->offset, table->count ), "descriptor arena sampler range overlaps a shared sampler table" );
	}
#endif
	arrpush( arena->live, *out );
	return true;
}

bool allocateGeometryDescriptorArena( struct RIDevice *device,
	uint32_t resourceCount, struct RIDescriptorArenaAllocation *out )
{
	if( !out || !resourceCount || resourceCount > RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY )
		return false;
	memset( out, 0, sizeof( *out ) );
	if( !initDescriptorArena( device ) ) return false;
	struct ArenaState *arena = findArena( device );
	reclaimDescriptorArena( device );
	// Geometry indices are embedded in UniformObject payloads and buffers can
	// be destroyed while previously submitted frames still execute.  Slots are
	// only returned to freeGeometry once the owning buffer's retire value has
	// completed on the timeline, so no in-flight frame can see an alias.
	uint32_t offset = 0;
	if( !takeRange( &arena->freeGeometry, resourceCount, &offset ) ) {
		if( arena->nextGeometry > RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY ||
		    resourceCount > RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY - arena->nextGeometry )
			return false;
		offset = arena->nextGeometry;
		arena->nextGeometry += resourceCount;
	}
	// Geometry allocations are represented in the common allocation type, but
	// are released through the geometry entry point so a range can never be
	// returned to the ordinary-table free list by mistake.
	out->resourceOffset = offset;
	out->resourceCount = resourceCount;
	arrpush( arena->liveGeometry, *out );
	return true;
}

void releaseGeometryDescriptorArena( struct RIDevice *device,
	const struct RIDescriptorArenaAllocation *allocation )
{
	struct ArenaState *arena = findArena( device );
	if( !arena || !allocation || !allocation->resourceCount ) return;
	if( allocation->resourceOffset >= RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY ||
	    allocation->resourceCount > RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY - allocation->resourceOffset )
		return;
	if( allocation->samplerCount || !eraseLive( &arena->liveGeometry, allocation ) )
		return;
	// Not reusable yet: a release has no queue fence and must not make a stale
	// packed handle alias a newly-created raw SRV.  The slot becomes reusable
	// through recycleGeometryDescriptorArena once the timeline retires it.
}

void recycleGeometryDescriptorArena( struct RIDevice *device,
	const struct RIDescriptorArenaAllocation *allocation )
{
	struct ArenaState *arena = findArena( device );
	if( !arena || !allocation || !allocation->resourceCount || allocation->samplerCount ) return;
	if( allocation->resourceOffset >= RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY ||
	    allocation->resourceCount > RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY - allocation->resourceOffset )
		return;
	// A slot still owned by a live buffer must never re-enter the free list.
	for( size_t i = 0; i < (size_t)arrlen( arena->liveGeometry ); ++i )
		if( sameAllocation( &arena->liveGeometry[i], allocation ) ) return;
	mergeRange( &arena->freeGeometry, ( struct ArenaRange ){ allocation->resourceOffset, allocation->resourceCount } );
}

void releaseDescriptorArena( struct RIDevice *device,
	const struct RIDescriptorArenaAllocation *allocation,
	const struct RIDescriptorArenaFence *fence )
{
	struct ArenaState *arena = findArena( device );
	if( !arena || !allocation || ( !allocation->resourceCount && !allocation->samplerCount ) ) return;
	if( !validOrdinaryAllocation( allocation ) ||
		!eraseLive( &arena->live, allocation ) )
		return;
	// Destruction paths can converge (explicit teardown plus owner cleanup).
	// Treat a second release of the same logical allocation as a no-op so a
	// range cannot be returned twice and handed to two live descriptor sets.
	if( alreadyReleased( arena, allocation ) ) return;
	// A caller with a queue fence can reclaim the range after completion.  A
	// null fence has no completion proof, so it is quarantined permanently.
	if( !fence || !fence->fence || !fence->value ) {
		// Null is used by destruction paths that cannot supply the submission
		// fence. Retire permanently instead of making the range reusable while
		// an older command list may still reference it.
		mergeRange( &arena->retiredResources,
			( struct ArenaRange ){ allocation->resourceOffset, allocation->resourceCount } );
		mergeRange( &arena->retiredSamplers,
			( struct ArenaRange ){ allocation->samplerOffset, allocation->samplerCount } );
		return;
	}
	ID3D12Fence_AddRef( fence->fence );
	const struct PendingRange pending = { *allocation, *fence };
	arrpush( arena->pending, pending );
}

bool getDescriptorArenaStats( struct RIDevice *device, struct RIDescriptorArenaStats *out )
{
	if( !out ) return false;
	memset( out, 0, sizeof( *out ) );
	struct ArenaState *arena = findArena( device );
	if( !arena ) return false;
	out->resourceCapacity = kResourceCapacity - RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY;
	out->resourceBumped = arena->nextResource > RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY
		? arena->nextResource - RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY : 0;
	out->resourceFree = sumRanges( arena->freeResources );
	out->resourceRetired = sumRanges( arena->retiredResources );
	out->samplerCapacity = kSamplerCapacity;
	out->samplerBumped = arena->nextSampler;
	out->samplerFree = sumRanges( arena->freeSamplers );
	out->samplerRetired = sumRanges( arena->retiredSamplers );
	for( size_t i = 0; i < (size_t)arrlen( arena->live ); ++i ) {
		out->resourceLive += arena->live[i].resourceCount;
		out->samplerLive += arena->live[i].samplerCount;
	}
	for( size_t i = 0; i < (size_t)hmlen( arena->samplerTables ); ++i ) {
		const struct SamplerTable *table = &arena->samplerTables[i].value;
		out->samplerLive += table->count;
		out->samplerTables++;
		if( table->refs ) out->samplerTablesReferenced++;
	}
	for( size_t i = 0; i < (size_t)arrlen( arena->pending ); ++i ) {
		out->resourcePending += arena->pending[i].allocation.resourceCount;
		out->samplerPending += arena->pending[i].allocation.samplerCount;
	}
	out->liveAllocations = (uint32_t)arrlen( arena->live );
	out->pendingAllocations = (uint32_t)arrlen( arena->pending );
	return true;
}

void freeDescriptorArena( struct RIDevice *device )
{
	// The heaps remain GPU-visible until all fence-retired ranges are gone.
	// Callers that own device teardown must first establish queue idleness and
	// call reclaimDescriptorArena; otherwise retaining the arena is safer than
	// releasing descriptors still referenced by submitted work.
	reclaimDescriptorArena( device );
	for( size_t i = 0; i < (size_t)arrlen( g_arenas ); ++i ) {
		struct ArenaState *arena = &g_arenas[i];
		if( arena->device != device ) continue;
		if( arrlen( arena->pending ) != 0 ) return;
		for( size_t t = 0; t < (size_t)hmlen( arena->samplerTables ); ++t ) {
			struct SamplerTable *table = &arena->samplerTables[t].value;
			if( table->lastRelease.fence ) ID3D12Fence_Release( table->lastRelease.fence );
			free( table->descs );
		}
		hmfree( arena->samplerTables );
		if( arena->resourceHeap ) ID3D12DescriptorHeap_Release( arena->resourceHeap );
		if( arena->samplerHeap ) ID3D12DescriptorHeap_Release( arena->samplerHeap );
		// The C++ original's vectors free themselves when the arena is erased.
		arrfree( arena->freeResources );
		arrfree( arena->freeSamplers );
		arrfree( arena->freeGeometry );
		arrfree( arena->retiredResources );
		arrfree( arena->retiredSamplers );
		arrfree( arena->pending );
		arrfree( arena->live );
		arrfree( arena->liveGeometry );
		arrdel( g_arenas, i );
		if( arrlen( g_arenas ) == 0 ) arrfree( g_arenas );
		return;
	}
}

#endif // DEVICE_IMPL_D3D12
