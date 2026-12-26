#include "RcWork.h"
#include "RcVoxel.h"

// Voxel radiance cache upkeep (RcVoxel.h): clear every entry when the probe
// cache resets (world, settings or history change), else free entries no ray
// has used for kRcVoxelLifetime frames. Freed entries are zeroed whole, which
// ends probe runs through them early; a lookup that misses re-inserts.
[shader("compute")]
[numthreads(128,1,1)]
void rcVoxelAge(uint3 id : SV_DispatchThreadID)
{
    uint entry = id.x;
    if (entry >= kRcVoxelEntries) return;
    uint at = entry * kRcVoxelWords;
    // A reset clears unconditionally: a new buffer holds garbage.
    if (gRc.geometry.w != 0u && (gRcVoxels[at] == 0u || gRc.tick - gRcVoxels[at + 6] < kRcVoxelLifetime))
        return;
    for (uint i = 0; i < kRcVoxelWords; ++i) gRcVoxels[at + i] = 0u;
}

[shader("compute")]
[numthreads(128,1,1)]
void rcAge(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= gRc.slots) return;
    if (slot == 0)
    {
        gRcDispatch[0] = 0;
        gRcDispatch[1] = gRcDispatch[2] = 1;
        gRcPixelArgs[0] = gRcPixelArgs[3] = 0;
        gRcPixelArgs[1] = gRcPixelArgs[2] = 1;
        for (uint i=0; i<4; ++i) gRcCache[rcStats()+i] = 0;
    }
    uint p = slot*8;
    bool reset = gRc.geometry.w == 0;
    if (reset)
    {
        gRcCache[p] = 0u;
        gRcCache[p+3] = 0u;
        uint c = 0;
        while (slot >= rcSlotStart(c+1u,gRc.baseSlots)) ++c;
        uint first = rcDirOffset(slot,c);
        for (uint j=0; j<rcSide(c)*rcSide(c); ++j)
            rcDirStore(2*(first+j),uint4(0));
    }
    else if (gRc.tick-gRcCache[p+3] >= rcLifetime(gRc.pixelStride) && gRcCache[p] != 0u)
        gRcCache[p] = 2u; // deleted, continue searching through this slot
    gRcCache[p+7] = gRcCache[p];
    gRcCache[p+4] = rcMissing;
    gRcCache[p+5] = 0;
    if (slot < gRc.baseSlots) gRcCache[rcSecondary(slot,gRc.tick&1u)+3] = 0;
}

// Only the claimant writes the full key. Registration reads the immutable
// previous table to avoid duplicates behind expired entries. Full keys are
// checked again after the registration barrier before tracing or depositing.
void rcRegister(int3 cell,uint lod,uint c,uint request)
{
    if (any(cell < -262144) || any(cell > 262143)) return;
    uint2 key = rcKey(cell,lod);
    uint tag = rcTag(key);
    uint p = rcMissing;
    for (uint i=0; i<rcAttempts; ++i)
    {
        uint slot = rcAddress(tag,c,i);
        uint old = gRcCache[slot*8+7];
        if (old == 0u) break;
        if (old == tag && rcMatches(slot,key)) { p = slot*8; break; }
    }
    if (p == rcMissing)
    {
        for (uint i=0; i<rcAttempts; ++i)
        {
            uint at = rcAddress(tag,c,i)*8;
            uint empty = gRcCache[at+7];
            if (empty != 0u && empty != 2u) continue;
            uint old;
            InterlockedCompareExchange(gRcCache[at],empty,tag,old);
            if (old == empty)
            {
                gRcCache[at+1] = key.x;
                gRcCache[at+2] = key.y;
                gRcCache[at+6] = 0u;
            }
            if (old == empty || old == tag) { p = at; break; }
        }
    }
    if (p == rcMissing) { InterlockedAdd(gRcCache[rcStats()+1],1u); return; }
    InterlockedMin(gRcCache[p+4],request);
    InterlockedAdd(gRcCache[p+5],1u);
}

[shader("compute")]
[numthreads(128,1,1)]
void rcRegisterProbes(uint3 id : SV_DispatchThreadID)
{
    id.x += id.y * kRcRequestGroupsX * 128u;
    uint count = rcRequestGrid();
    bool primary = id.x < count;
    if (!primary && (gRc.secondary == 0 || gRc.geometry.w == 0 || id.x-count >= gRc.baseSlots)) return;
    // Smallest word wins the representative: a fresh hash every frame, with
    // the top bit set for secondary records so a visible pixel always wins.
    uint pick = rcHash(id.x ^ (gRc.tick*0x9e3779b9u));
    pick = primary ? (pick & 0x7fffffffu) : (pick | 0x80000000u);
    uint request = rcPackRequest(id.x, pick);
    RcSurface s = rcSource(request);
    if (!s.valid) return;
    float level = rcLod(s.position);
    // Secondary hits use a coarser grid and draw their own smaller ray budget.
    if (!primary)
    {
        uint lod = min(7u,uint(level)+2u);
        int3 cell = int3(floor(s.position/rcSpacing(lod)));
        for (uint c=0; c<gRc.cascadeCount; ++c) rcRegister(cell >> c,lod,c,request);
        return;
    }
    // A pixel feeds its own LOD, and inside the transition band the next one
    // as well, so the probes the sampler blends towards exist.
    float2 band = rcLodBlend(level);
    uint levels = band.y > 0.0f ? 2u : 1u;
    for (uint k=0; k<levels; ++k)
    {
        uint lod = uint(band.x)+k;
        int3 cell = int3(floor(s.position/rcSpacing(lod)));
        for (uint c=0; c<gRc.cascadeCount; ++c) rcRegister(cell >> c,lod,c,request);
    }
}

[shader("compute")]
[numthreads(128,1,1)]
void rcCompact(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= gRc.slots || gRcCache[slot*8+5] == 0) return;
    gRcCache[slot*8+3] = gRc.tick;
    if (slot >= gRc.baseSlots) return;
    gRcRayCount[slot] = 0u;
    uint index;
    InterlockedAdd(gRcCache[rcStats()],1u,index);
    gRcCache[rcActive(index)] = slot;
    InterlockedAdd(gRcDispatch[0],1u);
}
