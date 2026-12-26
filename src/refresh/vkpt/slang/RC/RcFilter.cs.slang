// Indirect denoise. The probe cache is interpolated in world space;
// probe-to-probe noise shows as blotches the size of a probe. Evaluate it at
// half resolution (one G-buffer sample per 2x2 block of a checkerboard
// field), accumulate it temporally, then smooth it with depth- and
// normal-aware a-trous passes (no luminance stop: the blotches ARE luminance
// differences, and indirect light has no sharp edges of its own). RcCompose
// upsamples it bilaterally.
//
// Three-layer half-resolution images, in the scene's radiance units:
//   layer 0 rgb diffuse irradiance over pi, a = view distance (0: no surface)
//   layer 1 world normal (geometric), a = history length in frames
//   layer 2 rgb specular radiance along the reflection vector, a = which
//           pixel of the block (rcBlockPixel) stands for it
import RC.RcCommon;
import RC.RcSample; // rcIndirectAndSpecular
#include "RcBindings.h"
#include "RcScreen.h"

struct RcSpatialPush { uint step; };
[[vk::push_constant]] RcSpatialPush gPushConstants;

[[vk::binding(69, RC_SET)]] Texture2DArray<float4> gRcIndirectPrev;
[[vk::binding(70, RC_SET)]] [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> gRcIndirectHistory;
[[vk::binding(71, RC_SET)]] Texture2DArray<float4> gRcIndirectIn;
[[vk::binding(72, RC_SET)]] [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> gRcIndirectOut;

[shader("compute")]
[numthreads(kRcGroupSize,kRcGroupSize,1)]
void rcIndirectTemporal(uint3 id : SV_DispatchThreadID)
{
    uint2 size = rcHalfSize();
    if (any(id.xy >= size)) return;
    // The block's first pixel with a surface represents it.
    uint k = 0u;
    uint2 pixel = rcBlockPixel(id.xy, 0u);
    RcSurface s = rcLoadSurface(pixel);
    for (uint i = 1u; i < 4u && !s.valid; ++i)
    {
        k = i;
        pixel = rcBlockPixel(id.xy, i);
        s = rcLoadSurface(pixel);
    }
    if (!s.valid)
    {
        gRcIndirectHistory[uint3(id.xy, 0)] = float4(0);
        gRcIndirectHistory[uint3(id.xy, 1)] = float4(0, 0, 1, 0);
        gRcIndirectHistory[uint3(id.xy, 2)] = float4(0);
        return;
    }
    float3 N = rcSafeNormalize(decode_normal(TEX_PT_NORMAL_A.Load(int3(pixel, 0)).x), s.normal);
    // The G-buffer's view direction points at the surface.
    float3 V = rcSafeNormalize(TEX_PT_VIEW_DIRECTION.Load(int3(pixel, 0)).xyz, -N);
    float roughness = TEX_PT_METALLIC_A.Load(int3(pixel, 0)).y;
    float alpha = clamp(roughness * roughness, 0.002f, 1.0f);
    float3 raw, rawSpec;
    rcIndirectAndSpecular(s.position, s.normal, reflect(V, N), alpha, raw, rawSpec);
    raw = select(isfinite(raw), max(raw, 0.0f), float3(0)) / gRc.radianceScale;
    rawSpec = select(isfinite(rawSpec), max(rawSpec, 0.0f), float3(0)) / gRc.radianceScale;
    float distance = max(rcViewDistance(pixel), 1e-3f);

    float3 history = float3(0), historySpec = float3(0);
    float length = 0, weight = 0;
    float2 previous;
    float expected;
    if (gRc.historyWeight > 0 && rcReproject(pixel, previous, expected))
    {
        int half = int(rcHalfFieldWidth(gRc.fieldWidth));
        int field = int(id.x) >= half ? half : 0;
        float2 at = previous * 0.5f - 0.5f;
        int2 base = int2(floor(at));
        float2 f = at - float2(base);
        for (uint i = 0; i < 4; ++i)
        {
            int2 c = int2(i & 1u, i >> 1u);
            int2 q = base + c;
            if (q.x < 0 || q.x >= half || q.y < 0 || q.y >= int(size.y)) continue;
            q.x += field;
            float2 b = lerp(1 - f, f, float2(c));
            float4 old = gRcIndirectPrev.Load(int4(q, 0, 0));
            if (old.a <= 0) continue;
            float4 meta = gRcIndirectPrev.Load(int4(q, 1, 0));
            float w = b.x * b.y * rcHistoryMatch(old.a, expected, meta.xyz, s.normal);
            if (!(w > 0)) continue;
            history += w * old.rgb;
            historySpec += w * gRcIndirectPrev.Load(int4(q, 2, 0)).rgb;
            length += w * meta.a;
            weight += w;
        }
    }
    float3 result = raw, resultSpec = rawSpec;
    float len = 1;
    if (weight > 0.05f)
    {
        len = min(length / weight + 1.0f, kRcIndirectHistoryMax);
        result = lerp(rcFollow(history / weight, raw, kRcIndirectFollow), raw, 1.0f / len);
        resultSpec = lerp(rcFollow(historySpec / weight, rawSpec, kRcIndirectFollow), rawSpec, 1.0f / len);
    }
    gRcIndirectHistory[uint3(id.xy, 0)] = float4(min(result, 65504.0f), min(distance, 65504.0f));
    gRcIndirectHistory[uint3(id.xy, 1)] = float4(s.normal, len);
    gRcIndirectHistory[uint3(id.xy, 2)] = float4(min(resultSpec, 65504.0f), float(k));
}

[shader("compute")]
[numthreads(kRcGroupSize,kRcGroupSize,1)]
void rcIndirectSpatial(uint3 id : SV_DispatchThreadID)
{
    uint2 size = rcHalfSize();
    if (any(id.xy >= size)) return;
    float4 center = gRcIndirectIn.Load(int4(id.xy, 0, 0));
    float4 meta = gRcIndirectIn.Load(int4(id.xy, 1, 0));
    float4 centerSpec = gRcIndirectIn.Load(int4(id.xy, 2, 0));
    gRcIndirectOut[uint3(id.xy, 1)] = meta;
    if (center.a <= 0)
    {
        gRcIndirectOut[uint3(id.xy, 0)] = center;
        gRcIndirectOut[uint3(id.xy, 2)] = centerSpec;
        return;
    }
    float3 p = TEX_PT_SHADING_POSITION.Load(int3(rcBlockPixel(id.xy, uint(centerSpec.a)), 0)).xyz;
    int step = int(max(gPushConstants.step, 1u));
    // Taps stay inside the block's own field.
    int half = int(rcHalfFieldWidth(gRc.fieldWidth));
    int field = int(id.x) >= half ? half : 0;
    // Half-resolution taps sit twice as far apart.
    float tolerance = rcMetres(0.01f) + center.a * 0.004f;
    float3 sum = float3(0), sumSpec = float3(0);
    float total = 0;
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x)
    {
        int2 q = int2(id.xy) + int2(x, y) * step;
        if (q.x < field || q.x >= field + half || q.y < 0 || q.y >= int(size.y)) continue;
        float4 v = gRcIndirectIn.Load(int4(q, 0, 0));
        if (v.a <= 0) continue;
        float4 spec = gRcIndirectIn.Load(int4(q, 2, 0));
        float w = rcAtrousTap3(x) * rcAtrousTap3(y);
        if (x != 0 || y != 0)
        {
            float3 o = gRcIndirectIn.Load(int4(q, 1, 0)).xyz;
            float3 at = TEX_PT_SHADING_POSITION.Load(int3(rcBlockPixel(uint2(q), uint(spec.a)), 0)).xyz;
            w *= rcEdgeWeight(dot(at - p, meta.xyz), tolerance) * rcEdgeWeight(1 - dot(o, meta.xyz), 0.25f);
        }
        if (!(w > 0)) continue;
        sum += w * v.rgb;
        sumSpec += w * spec.rgb;
        total += w;
    }
    gRcIndirectOut[uint3(id.xy, 0)] = float4(total > 0 ? sum / total : center.rgb, center.a);
    gRcIndirectOut[uint3(id.xy, 2)] = float4(total > 0 ? sumSpec / total : centerSpec.rgb, centerSpec.a);
}
