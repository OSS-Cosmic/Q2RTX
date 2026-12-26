// Per-pixel direct light, as Soma does it: the light is exact, only its
// shadows are traced and filtered.
//
//   rcDirectTrace     ranks the lights of the pixel's cluster (RcLights.h) and
//                     traces one shadow ray each to the two strongest, the sun
//                     and one of the rest, drawn in proportion to its light
//   rcDirectTemporal  averages the answers over frames, per light
//   rcDirectSpatial   a-trous with depth and normal stops (steps 1 and 2),
//                     mixing only answers for the same light
// RcCompose.cs.slang multiplies the lights by the answers.
//
// Images:
//   gRcDirectIds   layer 0: the two lights and this frame's answers
//                  (rcDirectPack); layer 1: the answer for the rest as a float
//                  (over 1 where far lights add to it, kRcDirectFarLights)
//   gRcDirectRest  what all other lights send unshadowed: layer 0 rgb diffuse
//                  irradiance over pi, layer 1 rgb specular radiance; a of
//                  layer k: how much of strong light k is its own (rcDirectShare)
//   gRcDirect*     layer 0: visibility of light 0, light 1, the sun, the rest
//                  layer 1: view distance (0: no surface), then the history
//                  length of light 0, light 1, and of the sun and the rest
import RC.RcCommon;
#include "RcBindings.h"
#include "RcScreen.h"
#include "RcLights.h"
#include "RcTrace.h"

struct RcSpatialPush { uint step; };
[[vk::push_constant]] RcSpatialPush gPushConstants;

[[vk::binding(60, RC_SET)]] Texture2DArray<float4> gRcDirectPrev;
[[vk::binding(61, RC_SET)]] Texture2DArray<float4> gRcDirectIn;
[[vk::binding(62, RC_SET)]] [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> gRcDirectOut;
[[vk::binding(63, RC_SET)]] [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> gRcDirectRestOut;
[[vk::binding(64, RC_SET)]] [[vk::image_format("r32ui")]] RWTexture2DArray<uint> gRcDirectIdsOut;
[[vk::binding(65, RC_SET)]] Texture2DArray<uint> gRcDirectIds;
[[vk::binding(66, RC_SET)]] Texture2DArray<uint> gRcDirectIdsPrev;

// Point of the emitter for this pixel, frame and light: an R2 sequence over
// the frames, started per pixel by interleaved gradient noise.
float2 rcDirectSample(uint2 pixel, uint light)
{
    float2 start = float2(rcIgn(float(pixel.x), float(pixel.y)),
                          rcIgn(float(pixel.y) + 47.0f, float(pixel.x) + 113.0f));
    float n = float(gRc.tick & 1023u);
    return frac(start + n * float2(0.7548776662f, 0.5698402910f) + float(light & 63u) * float2(0.6180339887f, 0.4142135624f));
}
// The reservoir's random number for this pixel and frame.
float rcDirectPick(uint2 pixel)
{
    return frac(rcIgn(float(pixel.x) + 71.0f, float(pixel.y) + 29.0f) + float(gRc.tick & 1023u) * 0.6180339887f);
}

// 1 lit, 0 shadowed: one ray to a point of light `id`.
bool rcDirectRay(RcDirectSurface s, uint id, uint2 pixel, uint mask)
{
    float3 at;
    if (!rcLightPoint(id, s.position, rcDirectSample(pixel, id), at)) return true;
    float3 dir = at - s.position;
    // The part of a light below the surface's own horizon does not count as
    // shadow: its exact light is nearly without that part already.
    if (dot(s.geoNormal, dir) <= 0.0f) return true;
    return rcShadow(s.position, s.geoNormal, at, mask) > 0.0f;
}

[shader("compute")]
[numthreads(kRcGroupSize,kRcGroupSize,1)]
void rcDirectTrace(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= rcFrameSize())) return;
    RcDirectSurface s = rcLoadDirectSurface(id.xy);
    if (!s.valid)
    {
        gRcDirectIdsOut[uint3(id.xy, 0)] = rcDirectPack(kRcDirectNone, kRcDirectNone, 0u);
        gRcDirectIdsOut[uint3(id.xy, 1)] = 0u;
        gRcDirectRestOut[uint3(id.xy, 0)] = float4(0);
        gRcDirectRestOut[uint3(id.xy, 1)] = float4(0);
        return;
    }
    // Rank: the two strongest lights by what the eye gets of them, the sum of
    // the others, and one of the others for the shared ray.
    uint topId[kRcDirectLights] = { kRcDirectNone, kRcDirectNone };
    float topWeight[kRcDirectLights] = { 0.0f, 0.0f };
    RcLit topLit[kRcDirectLights] = { (RcLit)0, (RcLit)0 };
    RcLit rest = {};
    uint restId = kRcDirectNone;
    float restSum = 0.0f, next = 0.0f, u = rcDirectPick(id.xy);
    RcLightList list = rcLightList(s.cluster);
    // The dynamic lights, then the polygon lights until enough have added to
    // the sum; `near` counts those passed.
    uint dynamics = list.count - list.polygons, near = 0u, found = 0u;
    for (uint i = 0; i < dynamics + min(list.polygons, kRcDirectNearSearch) && found < kRcDirectNearLights; ++i)
    {
        uint light = rcListedLight(list, i < dynamics ? list.polygons + i : i - dynamics);
        if (i >= dynamics) ++near;
        RcLit lit;
        if (!rcDirectLight(s, light, lit)) continue;
        float weight = luminance(lit.diffuse * s.albedo + lit.specular);
        if (!(weight > 0.0f)) continue;
        if (i >= dynamics) ++found;
        [unroll]
        for (uint k = 0; k < kRcDirectLights; ++k)
        {
            if (weight > topWeight[k])
            {
                uint heldId = topId[k];
                float heldWeight = topWeight[k];
                RcLit heldLit = topLit[k];
                topId[k] = light; topWeight[k] = weight; topLit[k] = lit;
                light = heldId; weight = heldWeight; lit = heldLit;
            }
        }
        if (!(weight > 0.0f)) continue;
        next = max(next, weight);
        rest.diffuse += lit.diffuse;
        rest.specular += lit.specular;
        restSum += weight;
        if (rcReservoirTake(restSum, u, weight)) restId = light;
        u = rcReservoirNext(restSum, u, weight);
    }
    // Of the lights in `rest`. The parts of strong lights that join them below
    // are scaled with them, which the bound on the answer keeps small.
    float nearSum = restSum;
    // The part of a strong light that is not its own joins the shared ray.
    float share[kRcDirectLights];
    for (uint k = 0; k < kRcDirectLights; ++k)
    {
        share[k] = rcDirectShare(topWeight[k], next);
        float weight = (1.0f - share[k]) * topWeight[k];
        if (!(weight > 0.0f)) continue;
        restSum += weight;
        if (rcReservoirTake(restSum, u, weight)) restId = topId[k];
        u = rcReservoirNext(restSum, u, weight);
    }

    float farSum = 0.0f;
    uint others = list.polygons - near;
    if (others > 0u)
    {
        uint stride = (others + kRcDirectFarLights - 1u) / kRcDirectFarLights;
        uint first = (uint(rcIgn(float(id.x) + 13.0f, float(id.y) + 57.0f) * float(stride)) + gRc.tick) % stride;
        for (uint i = first; i < others; i += stride)
        {
            uint light = rcListedLight(list, near + i);
            RcLit lit;
            if (!rcDirectLight(s, light, lit)) continue;
            float weight = luminance(lit.diffuse * s.albedo + lit.specular) * float(stride);
            if (!(weight > 0.0f)) continue;
            farSum += weight;
            if (rcReservoirTake(restSum + farSum, u, weight)) restId = light;
            u = rcReservoirNext(restSum + farSum, u, weight);
            if (nearSum > 0.0f) continue;
            // Nothing to scale: the far lights are the rest themselves.
            rest.diffuse += lit.diffuse * float(stride);
            rest.specular += lit.specular * float(stride);
        }
    }
    float restScale = nearSum > 0.0f ? min(1.0f + farSum / nearSum, kRcDirectRestMax) : 1.0f;

    // The player's own model shadows the world, not the weapon in their hand.
    bool weapon = (s.material & MATERIAL_FLAG_WEAPON) != 0u;
    uint mask = AS_FLAG_OPAQUE |
        ((global_ubo.first_person_model != 0 && !weapon) ? AS_FLAG_VIEWER_MODELS : AS_FLAG_VIEWER_WEAPON);
    // Lights that give next to nothing here get no ray (lit).
    float least = kRcDirectMinShare * (topWeight[0] + topWeight[1] + restSum + farSum);
    uint bits = 0u;
    for (uint k = 0; k < kRcDirectLights; ++k)
        if (!(topWeight[k] > least) || rcDirectRay(s, topId[k], id.xy, mask)) bits |= 1u << k;
    RcLit sun;
    if (rcDirectSun(s, sun))
    {
        bits |= kRcDirectSunValid;
        float3 dir = q2_sun_direction(rcDirectSample(id.xy, 61u));
        if (dot(s.geoNormal, dir) > 0.0f &&
            rcShadow(s.position, s.geoNormal, s.position + dir * float(PRIMARY_RAY_T_MAX), mask) > 0.0f)
            bits |= 1u << 2u;
    }
    if (restId != kRcDirectNone)
    {
        bits |= kRcDirectRestValid;
        if (!(restSum + farSum > least) || rcDirectRay(s, restId, id.xy, mask)) bits |= 1u << 3u;
    }
    gRcDirectIdsOut[uint3(id.xy, 0)] = rcDirectPack(topId[0], topId[1], bits);
    gRcDirectIdsOut[uint3(id.xy, 1)] = asuint((bits & (1u << 3u)) != 0u ? restScale : 0.0f);
    gRcDirectRestOut[uint3(id.xy, 0)] = float4(min(rest.diffuse, 65504.0f), share[0]);
    gRcDirectRestOut[uint3(id.xy, 1)] = float4(min(rest.specular, 65504.0f), share[1]);
}

// This frame's answer for the rest.
float rcDirectRest(uint2 pixel) { return asfloat(gRcDirectIds.Load(int4(pixel, 1, 0))); }

// Which of the sun and the rest a pixel has an answer for.
float2 rcDirectHas(uint word)
{
    uint bits = rcDirectBits(word);
    return float2((bits & kRcDirectSunValid) != 0u ? 1.0f : 0.0f, (bits & kRcDirectRestValid) != 0u ? 1.0f : 0.0f);
}

[shader("compute")]
[numthreads(kRcGroupSize,kRcGroupSize,1)]
void rcDirectTemporal(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= rcFrameSize())) return;
    if (!rcLoadSurface(id.xy).valid)
    {
        gRcDirectOut[uint3(id.xy, 0)] = float4(1);
        gRcDirectOut[uint3(id.xy, 1)] = float4(0);
        return;
    }
    uint word = gRcDirectIds.Load(int4(id.xy, 0, 0));
    float4 raw = float4(rcDirectBit(word, 0u), rcDirectBit(word, 1u), rcDirectBit(word, 2u), rcDirectRest(id.xy));
    float2 has = rcDirectHas(word);
    int width = int(gRc.fieldWidth);
    int field = int(rcFieldOf(id.xy)) * width;

    // Mean of this frame's rays around the pixel, per light: what the history
    // is held to (kRcDirectFollow).
    float4 mean = float4(0), meanWeight = float4(0);
    for (int y = -2; y <= 2; ++y)
    for (int x = -2; x <= 2; ++x)
    {
        int2 q = int2(id.xy) + int2(x, y);
        if (q.x < field || q.x >= field + width || q.y < 0 || q.y >= int(gRc.screenHeight)) continue;
        uint tap = gRcDirectIds.Load(int4(q, 0, 0));
        for (uint k = 0; k < kRcDirectLights; ++k)
        {
            uint j = rcDirectSlot(tap, rcDirectId(word, k));
            if (j < kRcDirectLights) { mean[k] += rcDirectBit(tap, j); meanWeight[k] += 1.0f; }
        }
        float2 tapHas = rcDirectHas(tap);
        mean.zw += tapHas * float2(rcDirectBit(tap, 2u), rcDirectRest(uint2(q)));
        meanWeight.zw += tapHas;
    }
    // Without an answer of its own a pixel takes its neighbours', so that its
    // history is harmless to the pixels that reproject onto it.
    mean = select(meanWeight > 0.0f, mean / max(meanWeight, 1.0f), float4(raw.xy, lerp(float2(1), raw.zw, has)));
    raw.zw = lerp(mean.zw, raw.zw, has);

    float3 normal = decode_normal(TEX_PT_GEO_NORMAL_A.Load(int3(id.xy, 0)).x);
    float4 history = float4(0), weight = float4(0);
    float3 length = float3(0);
    float2 previous;
    float expected;
    if (gRc.historyWeight > 0 && gRc.geometry.x != 0u && rcReproject(id.xy, previous, expected))
    {
        float2 at = previous - 0.5f;
        int2 base = int2(floor(at));
        float2 f = at - float2(base);
        for (uint i = 0; i < 4; ++i)
        {
            int2 c = int2(i & 1u, i >> 1u);
            int2 q = base + c;
            if (q.x < 0 || q.x >= width || q.y < 0 || q.y >= int(gRc.screenHeight)) continue;
            q.x += field;
            float4 meta = gRcDirectPrev.Load(int4(q, 1, 0));
            if (meta.x <= 0) continue;
            float2 b = lerp(1 - f, f, float2(c));
            float w = b.x * b.y * rcHistoryMatch(meta.x, expected, decode_normal(TEX_PT_GEO_NORMAL_B.Load(int3(q, 0)).x), normal);
            if (!(w > 0)) continue;
            float4 old = gRcDirectPrev.Load(int4(q, 0, 0));
            uint oldWord = gRcDirectIdsPrev.Load(int4(q, 0, 0));
            // A light keeps its history whichever slot it held last frame.
            for (uint k = 0; k < kRcDirectLights; ++k)
            {
                uint j = rcDirectSlot(oldWord, rcDirectId(word, k));
                if (j >= kRcDirectLights) continue;
                history[k] += w * old[j];
                length[k] += w * meta[1u + j];
                weight[k] += w;
            }
            history.zw += w * old.zw;
            length.z += w * meta.w;
            weight.zw += w;
        }
    }
    float4 result = raw;
    float3 len = float3(1);
    for (uint k = 0; k < 4u; ++k)
    {
        if (!(weight[k] > 0.05f)) continue;
        uint l = min(k, 2u);
        // The shared ray answers for a different light each frame: it needs a longer history.
        len[l] = min(length[l] / weight[k] + 1.0f, l == 2u ? kRcDirectRestHistoryMax : kRcDirectHistoryMax);
        float held = clamp(history[k] / weight[k], mean[k] - kRcDirectFollow, mean[k] + kRcDirectFollow);
        result[k] = lerp(held, raw[k], 1.0f / (k == 3u ? len[l] : min(len[l], kRcDirectHistoryMax)));
    }
    gRcDirectOut[uint3(id.xy, 0)] = clamp(result, 0.0f, float4(1, 1, 1, kRcDirectRestMax));
    gRcDirectOut[uint3(id.xy, 1)] = float4(clamp(rcViewDistance(id.xy), 1e-3f, 65504.0f), len);
}

[shader("compute")]
[numthreads(kRcGroupSize,kRcGroupSize,1)]
void rcDirectSpatial(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= rcFrameSize())) return;
    float4 center = gRcDirectIn.Load(int4(id.xy, 0, 0));
    float4 meta = gRcDirectIn.Load(int4(id.xy, 1, 0));
    gRcDirectOut[uint3(id.xy, 1)] = meta;
    if (meta.x <= 0)
    {
        gRcDirectOut[uint3(id.xy, 0)] = center;
        return;
    }
    uint word = gRcDirectIds.Load(int4(id.xy, 0, 0));
    float3 p = TEX_PT_SHADING_POSITION.Load(int3(id.xy, 0)).xyz;
    float3 n = decode_normal(TEX_PT_GEO_NORMAL_A.Load(int3(id.xy, 0)).x);
    int step = int(max(gPushConstants.step, 1u));
    int width = int(gRc.fieldWidth);
    int field = int(rcFieldOf(id.xy)) * width;
    float tolerance = rcMetres(0.01f) + meta.x * 0.004f * float(step);
    float4 sum = float4(0), total = float4(0);
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x)
    {
        int2 q = int2(id.xy) + int2(x, y) * step;
        if (q.x < field || q.x >= field + width || q.y < 0 || q.y >= int(gRc.screenHeight)) continue;
        if (gRcDirectIn.Load(int4(q, 1, 0)).x <= 0) continue;
        float w = rcAtrousTap3(x) * rcAtrousTap3(y);
        if (x != 0 || y != 0)
        {
            float3 at = TEX_PT_SHADING_POSITION.Load(int3(q, 0)).xyz;
            float3 o = decode_normal(TEX_PT_GEO_NORMAL_A.Load(int3(q, 0)).x);
            w *= rcEdgeWeight(dot(at - p, n), tolerance) * rcEdgeWeight(1 - dot(o, n), 0.25f);
        }
        if (!(w > 0)) continue;
        float4 v = gRcDirectIn.Load(int4(q, 0, 0));
        uint tap = gRcDirectIds.Load(int4(q, 0, 0));
        // Only a neighbour's answer for the same light may be mixed in.
        for (uint k = 0; k < kRcDirectLights; ++k)
        {
            uint j = rcDirectSlot(tap, rcDirectId(word, k));
            if (j < kRcDirectLights) { sum[k] += w * v[j]; total[k] += w; }
        }
        float2 has = rcDirectHas(tap);
        sum.zw += w * has * v.zw;
        total.zw += w * has;
    }
    gRcDirectOut[uint3(id.xy, 0)] = select(total > 0.0f, sum / max(total, 1e-6f), center);
}
