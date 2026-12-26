#pragma once
#include "RcTrace.h"
#include "RcWork.h"
#include "RcVoxel.h"

// World position and normal (facing the ray) of a hit, from its triangle.
RcSurface rcHitSurface(Triangle t, RcHit hit, float3 dir)
{
    RcSurface s;
    s.valid = true;
    s.position = q2_interpolate(t.positions, q2_bary3(hit.bary));
    // Degenerate triangles have no normal; NaN here would poison the
    // fixed-point deposits and spread through merge and secondary bounce.
    s.normal = rcSafeNormalize(cross(t.positions[1]-t.positions[0],t.positions[2]-t.positions[0]),-dir);
    if (dot(s.normal,dir) > 0) s.normal = -s.normal;
    return s;
}

// Polygon lights are sampled at the surfaces (rcLocalLight), so a ray that
// reaches one must not count its light again; the path tracer makes the same
// exception for its bounce rays (indirect_lighting.rgen).
bool rcAnalyticLight(uint material)
{
    return gRc.polygonLights != 0u && (material & MATERIAL_FLAG_LIGHT) != 0u;
}

// Radiance a hit sends back along the ray, in the cache's units
// (RcConstants::radianceScale): what it emits, and what it reflects of the
// polygon light, dynamic light and sun sampled at it and of the light the
// probes around it held last frame (the further bounces).
float3 rcShadeHit(Triangle t, RcHit hit, RcSurface s, float3 dir, uint seed)
{
    // The sky: its light, with the sun taken out (surfaces sample the sun).
    if (is_sky(t.material_id))
    {
        if (rcAnalyticLight(t.material_id)) return float3(0);
        float3 sky = env_map(dir, true) * (global_ubo.pt_env_scale * gRc.skyScale * gRc.radianceScale);
        return select(isfinite(sky), clamp(sky, 0.0f, 16.0f), float3(0));
    }
    float2 uv = q2_interpolate(t.tex_coords, q2_bary3(hit.bary));
    perturb_tex_coord(t.material_id, global_ubo.time, uv);
    MaterialInfo m = get_material_info(t.material_id);
    float3 albedo = float3(m.base_factor);
    if (m.base_texture != 0u) albedo *= global_textureLod(m.base_texture, uv, 2.0f).rgb;
    albedo = saturate(albedo);
    float3 emission = float3(0);
    if (gRc.emissionEnabled != 0u && t.emissive_factor > 0.0f && !rcAnalyticLight(t.material_id))
    {
        // The falloff of rcPolygonAt (RcLights.h): emitters are brightest head on.
        emission = sample_emissive_texture(m, uv, 3.0f) * t.emissive_factor
                 * sqrt(max(0.0f, -dot(dir, s.normal)));
    }
    uint rng = seed;
    uint cluster = uint(t.cluster);
    // 0.02: the path tracer's bound for sphere lights at bounce hits.
    float3 light = rcLocalLight(s.position, s.normal, cluster, 0.02f, rng);
    light += rcSunLight(s.position, s.normal, cluster, rng) * global_ubo.sun_bounce_scale;
    light *= gRc.radianceScale;
    if (gRc.secondary != 0u && gRc.geometry.w != 0u)
    {
        uint lod = min(7u,uint(rcLod(s.position))+2u);
        float4 prev = rcInterpolate(s.position,s.normal,lod);
        light += min(prev.rgb/max(prev.a,0.05f),float3(4));
    }
    float3 radiance = emission * gRc.radianceScale + albedo * light;
    return select(isfinite(radiance), clamp(radiance, 0.0f, 16.0f), float3(0));
}

// Rays a base probe traces this frame: more where more pixels see it.
// Settled probes (rcProbeClass, slot word 6 as rcGather left it) trace half.
uint rcRayBudget(uint demand, uint probeClass)
{
    uint budget = min(gRc.rays, 4u + 2u*demand);
    return gRc.adaptive != 0u ? rcAdaptiveBudget(budget, probeClass) : budget;
}

// Direction k of a probe's scrambled R2 sequence this frame, on the hemisphere
// of `normal`.
float3 rcProbeRayDir(uint slot, uint k, float3 normal)
{
    uint claim = gRcCache[slot*8];
    float2 shift = float2(claim&65535u,claim>>16)/65536.0f;
    float2 u = frac(shift + float((gRc.tick&4095u)*gRc.rays+k)*float2(0.754877666f,0.569840296f));
    float z = 2*u.x-1;
    float phi = u.y*(2*kRcPi);
    float3 dir = float3(float2(cos(phi),sin(phi))*sqrt(saturate(1-z*z)),z);
    return dot(dir,normal) < 0 ? -dir : dir;
}

// Probe of each cascade above the base one that a cell deposits into, found
// on first use and kept across the rays one thread traces from that cell.
static const uint rcUnresolved = 0xfffffffeu;
struct RcDepositProbes { uint probe[kRcMaxCascades]; };
RcDepositProbes rcDepositProbes(uint slot)
{
    RcDepositProbes p;
    [unroll]
    for (uint c = 0; c < kRcMaxCascades; ++c) p.probe[c] = c == 0u ? slot : rcUnresolved;
    return p;
}

// Trace one ray from surface s for base probe `slot` (LOD lod, cell) and
// deposit it into every cascade it crosses. `record` stores the hit as next
// frame's secondary bounce source.
void rcTraceAndDeposit(uint slot, uint lod, int3 cell, RcSurface s, float3 dir, uint k, bool record,
                       inout RcDepositProbes probes)
{
    float r0 = rcSpacing(lod)*0.5f;
    // The last cascade's interval has no far end: the sky and the far side of
    // a hall are beyond every interval, and a ray that stopped short of them
    // would count as unoccluded darkness.
    float distance = max(rcIntervalEnd(gRc.cascadeCount-1u,r0),float(PRIMARY_RAY_T_MAX));
    RcHit hit;
    float3 energy = float3(0);
    bool found = rcTraceGeometry(s.position+s.normal*rcRayBias(s.position),dir,distance,false,RC_BOUNCE_MASK,hit);
    if (found)
    {
        // One triangle fetch serves both the voxel lookup and the shading.
        Triangle t = rcHitTriangle(hit);
        RcSurface bounce = rcHitSurface(t, hit, dir);
        bool sky = is_sky(t.material_id);
        // The sky is no surface: nothing bounces off it.
        bool recordHit = record && gRc.secondary != 0u && !sky;
        // The world's surfaces reuse their voxel's cached radiance
        // (RcVoxel.h); models move. The ray that records next frame's
        // secondary source needs the full hit surface, so it always shades.
        uint voxel = rcVoxelNone;
        bool cached = false;
        if (gRc.voxelCache != 0u && !recordHit && !sky && hit.model < 0 && hit.buffer == q2_world_buffer)
        {
            voxel = rcVoxelFind(bounce.position,bounce.normal);
            if (voxel != rcVoxelNone) cached = rcVoxelRead(voxel,energy);
        }
        if (!cached)
        {
            energy = rcShadeHit(t,hit,bounce,dir,rcHash(slot*kRcMaxRays+k ^ gRc.tick*0x9e3779b9u));
            if (voxel != rcVoxelNone) rcVoxelWrite(voxel,energy);
        }
        if (recordHit)
        {
            uint at = rcSecondary(slot,gRc.tick&1u);
            uint2 n = uint2(round(rcOct(bounce.normal)*65535.0f));
            gRcCache[at] = asuint(bounce.position.x);
            gRcCache[at+1] = asuint(bounce.position.y);
            gRcCache[at+2] = asuint(bounce.position.z);
            gRcCache[at+3] = max(1u,n.x | (n.y<<16));
        }
    }
    uint stop = rcHitLevel(distance,r0,gRc.cascadeCount);
    for (uint c=0; c<=stop; ++c)
    {
        if (probes.probe[c] == rcUnresolved) probes.probe[c] = rcFind(rcKey(cell>>c,lod),c);
        uint probe = probes.probe[c];
        if (probe == rcMissing) continue;
        uint side = rcSide(c);
        uint2 d = min(uint2(rcOct(dir)*float(side)),side-1u);
        rcDeposit(2u*(rcDirOffset(probe,c)+d.y*side+d.x),!found || c<stop,energy);
    }
}

// Secondary probes (seeded by last frame's hits, no pixel sees them): rays
// from their representative record. Visible probes take rays from
// rcPixelRayClaimBody / rcPixelRayTraceBody instead.
void rcSplitBody(uint3 group, uint lane)
{
    if (group.x >= gRcCache[rcStats()]) return;
    uint slot = gRcCache[rcActive(group.x)];
    uint p = slot*8;
    uint request = gRcCache[p+4];
    if (rcPrimary(request)) return;
    if (lane >= 2u) return;
    uint lod = gRcCache[p+2] >> 25;
    RcSurface s = rcSource(request);
    int3 cell = int3(floor(s.position/rcSpacing(lod)));
    if (!rcMatches(slot,rcKey(cell,lod))) return;
    if (lane == 0) InterlockedAdd(gRcCache[rcStats()+3],2u);
    RcDepositProbes probes = rcDepositProbes(slot);
    rcTraceAndDeposit(slot,lod,cell,s,rcProbeRayDir(slot,lane,s.normal),lane,false,probes);
}

// chandra trace.rs compute_rays: every request-grid pixel traces from its own
// surface for the probes it registered with (one LOD, two in the band). Each
// probe hands out consecutive indices of its R2 sequence, so the rays of one
// probe are stratified even though they leave different pixels. A probe seen
// by few pixels gives each of them several rays to meet its budget.
//
// Two passes: rcPixelRayClaimBody hands out the rays per pixel and appends one
// item per ray; rcPixelRayTraceBody traces one item per thread. Most pixels
// get no ray (a probe's budget is spread over the first pixels to ask), so
// tracing per pixel left most lanes of a wave idle beside the few that traced.
static const uint kRcClaimGroup = 128u;
static const uint kRcTraceGroup = 128u;
groupshared uint gsRcClaimCount;
groupshared uint gsRcClaimBase;

uint rcRayItemCapacity() { return gRc.baseSlots * kRcMaxRays; }

void rcPixelRayClaimBody(uint index, uint lane)
{
    if (lane == 0u) gsRcClaimCount = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint slots[2] = { rcMissing, rcMissing };
    uint firsts[2] = { 0u, 0u };
    uint lasts[2] = { 0u, 0u };
    uint lods[2] = { 0u, 0u };
    uint total = 0u;
    if (index < rcRequestGrid())
    {
        RcSurface s = rcLoadSurface(rcRequestPixel(index));
        if (s.valid)
        {
            float2 band = rcLodBlend(rcLod(s.position));
            uint levels = band.y > 0.0f ? 2u : 1u;
            for (uint level=0; level<levels; ++level)
            {
                uint lod = uint(band.x)+level;
                int3 cell = int3(floor(s.position/rcSpacing(lod)));
                uint slot = rcFind(rcKey(cell,lod),0u);
                if (slot == rcMissing || slot >= gRc.baseSlots) continue;
                uint demand = max(gRcCache[slot*8+5],1u);
                uint budget = rcRayBudget(demand,gRcCache[slot*8+6]);
                uint share = (budget + demand - 1u) / demand;
                uint first;
                InterlockedAdd(gRcRayCount[slot],share,first);
                if (first >= budget) continue;
                slots[level] = slot;
                firsts[level] = first;
                lasts[level] = min(first+share,budget);
                lods[level] = lod;
                total += lasts[level]-first;
            }
        }
    }
    uint offset = 0u;
    if (total != 0u) InterlockedAdd(gsRcClaimCount,total,offset);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        uint count = gsRcClaimCount;
        uint base = 0u;
        if (count != 0u)
        {
            InterlockedAdd(gRcPixelArgs[3],count,base);
            uint end = min(base+count,rcRayItemCapacity());
            InterlockedMax(gRcPixelArgs[0],(end+kRcTraceGroup-1u)/kRcTraceGroup);
            InterlockedAdd(gRcCache[rcStats()+3],count);
        }
        gsRcClaimBase = base;
    }
    GroupMemoryBarrierWithGroupSync();
    if (total == 0u) return;
    uint at = gsRcClaimBase + offset;
    uint capacity = rcRayItemCapacity();
    [unroll]
    for (uint level=0; level<2u; ++level)
    {
        if (slots[level] == rcMissing) continue;
        for (uint k=firsts[level]; k<lasts[level]; ++k, ++at)
            if (at < capacity)
                gRcRayItems[at] = uint2(index, slots[level] | (k << 16u) | (lods[level] << 20u));
    }
}

void rcPixelRayTraceBody(uint item)
{
    if (item >= min(gRcPixelArgs[3],rcRayItemCapacity())) return;
    uint2 packed = gRcRayItems[item];
    uint slot = packed.y & 0xffffu;
    uint k = (packed.y >> 16u) & 15u;
    uint lod = (packed.y >> 20u) & 7u;
    RcSurface s = rcLoadSurface(rcRequestPixel(packed.x));
    int3 cell = int3(floor(s.position/rcSpacing(lod)));
    RcDepositProbes probes = rcDepositProbes(slot);
    rcTraceAndDeposit(slot,lod,cell,s,rcProbeRayDir(slot,k,s.normal),k,k == 0u,probes);
}
