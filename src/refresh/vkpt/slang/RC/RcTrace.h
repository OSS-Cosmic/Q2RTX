#pragma once
// Rays against the renderer's geometry, with inline ray queries: the same
// acceleration structure, instance masks and alpha test as the path tracer's
// ray query mode (trace_geometry_ray and trace_shadow_ray in
// shader/path_tracer_rgen.h).
import RC.RcCommon;
#include "RcBindings.h"
#include "../../shader/constants.h"
#include "RcLights.h"

[[vk::binding(53, RC_SET)]] RaytracingAccelerationStructure gRtAccel;

// Bounce rays see the sky's geometry: its light is what they are after.
// The probes are shared by every pixel, so unlike the path tracer they cannot
// choose between the player's body and the weapon per pixel: they see the
// body (the world's view of the player), never the first-person weapon.
#define RC_VIEWER_MASK (global_ubo.first_person_model != 0 ? AS_FLAG_VIEWER_MODELS : 0)
#define RC_BOUNCE_MASK (AS_FLAG_OPAQUE | AS_FLAG_SKY | AS_FLAG_CUSTOM_SKY | RC_VIEWER_MASK)
#define RC_SHADOW_MASK (AS_FLAG_OPAQUE | RC_VIEWER_MASK)

// A hit, resolved to the primitive buffers. model < 0: not a model instance.
struct RcHit
{
    int model;
    uint buffer;
    uint primitive;
    float2 bary;
};

Triangle rcHitTriangle(RcHit hit)
{
    return load_and_transform_triangle(hit.model, hit.buffer, hit.primitive);
}

// Nearest surface along the ray within `end`, which becomes its distance.
// Shadow rays stop at any occluder and leave `hit` empty.
bool rcTraceGeometry(float3 origin, float3 dir, inout float end, bool shadow, uint mask, out RcHit hit)
{
    hit = {};
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = end;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    // Bounce rays cull back faces, as the path tracer's do.
    q.TraceRayInline(gRtAccel,
                     shadow ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_CULL_BACK_FACING_TRIANGLES,
                     mask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        // Masked surfaces are the only ones in the geometry structure that are
        // not forced opaque (path_tracer.c), so every candidate takes the alpha test.
        if (q2_masked_hit(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(), q.CandidateInstanceID(),
                          q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;
    end = q.CommittedRayT();
    if (shadow) return true;
    uint offset;
    get_model_index_and_prim_offset(q.CommittedInstanceIndex(), q.CommittedGeometryIndex(), hit.model, offset);
    hit.buffer = q.CommittedInstanceID();
    hit.primitive = q.CommittedPrimitiveIndex() + offset;
    hit.bary = q.CommittedTriangleBarycentrics();
    return true;
}

// Distance a ray starts off its surface: world coordinates lose precision
// away from the origin.
float rcRayBias(float3 p)
{
    return max(rcMetres(0.001f), max(abs(p.x), max(abs(p.y), abs(p.z))) * 2.0e-5f);
}

// 1 when nothing stands between the surface (p, normal) and `target`, else 0.
// `mask`: the instances that cast a shadow.
float rcShadow(float3 p, float3 normal, float3 target, uint mask = RC_SHADOW_MASK)
{
    float bias = rcRayBias(p);
    float3 origin = p + normal * bias;
    float3 l = target - origin;
    float distance = length(l);
    float end = distance - 2.0f * bias;
    if (!(end > 0.0f)) return 1.0f;
    RcHit hit;
    return rcTraceGeometry(origin, l / distance, end, true, mask, hit) ? 0.0f : 1.0f;
}

// ---- The scene's lights at a bounce hit --------------------------------------
// Diffuse light from the polygon and dynamic lights at (p, n), as irradiance
// over pi: times the albedo it is the radiance the surface sends on.
// Two shadow rays: the strongest light always has one, and the others share
// one, which goes to one of them in proportion to its light and stands for all
// of them. A light that loses the strongest place joins the others then, so
// each is seen by exactly one of the two. `maxSolidAngle` bounds a dynamic
// light's apparent size (fireflies). The pt_indirect_* switches apply.
float3 rcLocalLight(float3 p, float3 n, uint cluster, float maxSolidAngle, inout uint rng)
{
    uint strongestId = kRcDirectNone, restId = kRcDirectNone;
    float strongest = 0.0f, restWeight = 0.0f, restSum = 0.0f, u = rcRandom(rng);
    float3 strongestLight = float3(0), restLight = float3(0);
    RcLightList list = rcLightList(cluster);
    // The dynamic lights, the strong polygon lights of the cluster, then every
    // n-th of the others, which stands for n of them.
    uint dynamics = list.count - list.polygons;
    uint near = dynamics + min(list.polygons, kRcBounceNearLights);
    uint stride = max((list.count - near + kRcBounceFarLights - 1u) / kRcBounceFarLights, 1u);
    uint first = near + min(uint(rcRandom(rng) * float(stride)), stride - 1u);
    for (uint i = 0; i < list.count; i = i + 1u < near ? i + 1u : (i < near ? first : i + stride))
    {
        uint id = rcListedLight(list, i < dynamics ? list.polygons + i : i - dynamics);
        float3 light;
        if (!rcBounceLight(id, p, n, maxSolidAngle, light)) continue;
        if (i >= near) light *= float(stride);
        float weight = luminance(light);
        if (!(weight > 0.0f)) continue;
        if (weight > strongest)
        {
            uint heldId = strongestId;
            float heldWeight = strongest;
            float3 heldLight = strongestLight;
            strongestId = id; strongest = weight; strongestLight = light;
            id = heldId; weight = heldWeight; light = heldLight;
            if (!(weight > 0.0f)) continue;
        }
        restSum += weight;
        if (rcReservoirTake(restSum, u, weight)) { restId = id; restWeight = weight; restLight = light; }
        u = rcReservoirNext(restSum, u, weight);
    }
    float3 sum = float3(0), at;
    if (strongestId != kRcDirectNone &&
        rcLightPoint(strongestId, p, float2(rcRandom(rng), rcRandom(rng)), at) && rcShadow(p, n, at) > 0.0f)
        sum += strongestLight;
    if (restId != kRcDirectNone &&
        rcLightPoint(restId, p, float2(rcRandom(rng), rcRandom(rng)), at) && rcShadow(p, n, at) > 0.0f)
        sum += restLight * (restSum / restWeight);
    return select(isfinite(sum), sum, float3(0));
}

// Direction to a point of the sun's disk and its radiance times solid angle,
// when the sun is up and can reach the cluster; false otherwise.
bool rcSunSample(uint cluster, inout uint rng, out float3 dir, out float3 radiance)
{
    dir = float3(0, 0, 1);
    radiance = float3(0);
    if (gRc.sunLight == 0u || global_ubo.sun_visible == 0 || !q2_sky_visible(cluster)) return false;
    dir = q2_sun_direction(float2(rcRandom(rng), rcRandom(rng)));
    radiance = sun_color_ubo.sun_color;
    return true;
}

// Diffuse light from the sun at (p, n), as irradiance over pi.
float3 rcSunLight(float3 p, float3 n, uint cluster, inout uint rng)
{
    float3 dir, radiance;
    if (!rcSunSample(cluster, rng, dir, radiance)) return float3(0);
    float cosine = dot(n, dir);
    if (!(cosine > 0.0f) || rcShadow(p, n, p + dir * float(PRIMARY_RAY_T_MAX)) == 0.0f) return float3(0);
    return radiance * (cosine / M_PI);
}
