#pragma once
// The scene's lights without their shadows, exactly: every polygon light of a
// cluster (light_lists.h: emissive surfaces and sky portals), the frame's
// dynamic lights and the sun. Nothing here is random, so what the shadow rays
// add is the only noise there is (RcDirect.cs.slang).
//
// Light ids: polygon lights by their index, then the dynamic lights.
import RC.RcCommon;
#include "../../shader/constants.h"

static const uint kRcDynamicLightId = kQ2MaxLightPolys;

// The surface a pixel is lit as.
struct RcDirectSurface
{
    float3 position;
    float3 normal;     // shading normal
    float3 geoNormal;
    float3 glossNormal; // mean shading normal around the pixel, for highlights
    float3 view;       // towards the surface
    float3 albedo;
    float3 f0;
    float specularFactor;
    float roughness;
    uint cluster;
    uint material;
    bool valid;
};

RcDirectSurface rcLoadDirectSurface(uint2 pixel)
{
    RcSurface g = rcLoadSurface(pixel);
    RcDirectSurface s = {};
    s.valid = g.valid;
    if (!g.valid) return s;
    int3 at = int3(pixel, 0);
    float4 base = TEX_PT_BASE_COLOR_A.Load(at);
    float2 metalRough = TEX_PT_METALLIC_A.Load(at).xy;
    s.material = asuint(TEX_PT_SHADING_POSITION.Load(at).w);
    s.position = g.position;
    s.geoNormal = g.normal;
    s.normal = rcSafeNormalize(decode_normal(TEX_PT_NORMAL_A.Load(at).x), g.normal);
    s.view = rcSafeNormalize(TEX_PT_VIEW_DIRECTION.Load(at).xyz, -g.normal);
    get_reflectivity(base.rgb, metalRough.x, s.albedo, s.f0);
    s.specularFactor = base.a;
    // Below this a highlight is smaller than a pixel.
    s.roughness = max(metalRough.y, 0.08f);
    // Where a normal map has detail finer than the pixels, single pixels that
    // happen to face a light would sparkle. Highlights use the mean normal of
    // the pixels around instead, on a surface as much rougher as those normals
    // differ (Toksvig's measure: the mean of unit vectors is the shorter).
    int fieldWidth = q2_field_width();
    int field = q2_field_of(int2(pixel)) * fieldWidth;
    float3 mean = s.normal;
    float count = 1.0f;
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x)
    {
        int2 q = int2(pixel) + int2(x, y);
        if ((x == 0 && y == 0) || q.x < field || q.x >= field + fieldWidth || q.y < 0 || q.y >= global_ubo.height) continue;
        // Only the same flat piece of surface: its edges are no roughness.
        if (dot(decode_normal(TEX_PT_GEO_NORMAL_A.Load(int3(q, 0)).x), g.normal) < 0.95f) continue;
        if (asuint(TEX_PT_SHADING_POSITION.Load(int3(q, 0)).w) != s.material) continue;
        mean += decode_normal(TEX_PT_NORMAL_A.Load(int3(q, 0)).x);
        count += 1.0f;
    }
    mean /= count;
    float len = clamp(length(mean), 0.1f, 1.0f);
    s.glossNormal = rcSafeNormalize(mean, s.normal);
    // alpha^2 grows by twice the variance of the slopes.
    float alpha2 = square(square(s.roughness)) + min(2.0f * (1.0f - len) / len, 0.5f);
    s.roughness = sqrt(sqrt(min(alpha2, 1.0f)));
    s.cluster = TEX_PT_CLUSTER_A.Load(at).x;
    if (s.cluster == 0xffffu) s.cluster = ~0u; // the image is 16 bits
    return s;
}

// What one light sends to a surface.
struct RcLit
{
    float3 diffuse;  // irradiance over pi: times the albedo it is radiance
    float3 specular; // radiance
};

// Polygon light `index`, abc relative to p, at (p, n), ignoring what lies below n's horizon.
// `radiance`: what it sends towards p. False when none of it reaches the
// side n faces; `radiance` is 0 where none reaches the surface at all.
bool rcPolygonAt(uint index, float3 p, float3 n, float3 geoNormal, out RcPolygonShape shape, out float3 radiance,
                 out float3 a, out float3 b, out float3 c)
{
    shape = {};
    radiance = a = b = c = float3(0);
    if (index >= kQ2MaxLightPolys) return false; // the host marks overflow so
    LightPolygon light = get_light_polygon(index);
    a = light.positions[0] - p; b = light.positions[1] - p; c = light.positions[2] - p;
    float3 facing = cross(b - a, c - a);
    if (dot(facing, a) >= 0.0f) return false; // lights shine from their front
    // A lamp set flush into a floor does not light that floor: ask for more
    // height than rounding makes up, or it would from pixel to pixel.
    if (max(dot(geoNormal, a), max(dot(geoNormal, b), dot(geoNormal, c))) <= rcMetres(0.005f)) return false;
    shape = rcPolygonShape(a, b, c, n);
    bool lights = shape.cosine > 0.0f;
    if (!lights) shape.direction = rcSafeNormalize(a + b + c, geoNormal);
    if (light.color.r >= 0.0f)
        // Emitters are brightest head on.
        radiance = light.color * (light.light_style_scale * sqrt(max(0.0f, -dot(rcSafeNormalize(facing, -n), shape.direction))));
    else // a sky portal
        radiance = env_map(shape.direction, true) * global_ubo.pt_env_scale;
    return lights && any(radiance > 0.0f);
}

// Highlight of an emitter of `solidAngle` around direction `L`: the lobe is
// widened by the emitter and scaled back, so a large light close by fills it
// without exceeding its own radiance.
float3 rcAreaSpecular(RcDirectSurface s, float3 L, float solidAngle, float3 radiance, float noHOffset, out float3 F)
{
    F = float3(0);
    if (s.specularFactor <= 0.0f) return float3(0);
    float3 lobe = GGX_times_NdotL(s.view, L, s.glossNormal, s.roughness, s.f0, noHOffset, s.specularFactor, F);
    float alpha = s.roughness * s.roughness;
    float wide = min(alpha + 0.5f * sqrt(solidAngle / M_PI), 1.0f);
    return radiance * lobe * (solidAngle * square(alpha / wide));
}

// One edge of rcNearestToRay: its nearest point to q, and whether q lies on
// the inner side.
bool rcNearestOnEdge(float3 from, float3 to, float3 n, float3 q, inout float3 best, inout float bestDistance)
{
    float3 e = to - from;
    float3 x = from + e * saturate(dot(q - from, e) / max(dot(e, e), 1e-12f));
    float d = dot(x - q, x - q);
    if (d < bestDistance) { bestDistance = d; best = x; }
    return dot(cross(e, q - from), n) >= 0.0f;
}

// Point of triangle abc (relative to the surface) nearest to the ray `r`.
float3 rcNearestToRay(float3 a, float3 b, float3 c, float3 r)
{
    float3 n = cross(b - a, c - a);
    float along = dot(n, r);
    float3 q = (a + b + c) / 3.0f;
    // Where the ray crosses the light's plane, or beside it, the point closest to the ray.
    if (dot(n, a) * along > 0.0f && abs(along) > 1e-6f * length(n)) q = r * (dot(n, a) / along);
    else return rcSafeNormalize(q, r);
    float3 best = float3(0);
    float bestDistance = 1e30f;
    bool inside = rcNearestOnEdge(a, b, n, q, best, bestDistance);
    inside = rcNearestOnEdge(b, c, n, q, best, bestDistance) && inside;
    inside = rcNearestOnEdge(c, a, n, q, best, bestDistance) && inside;
    return rcSafeNormalize(inside ? q : best, r);
}

// Everything light `id` would send to `s` with nothing in between.
bool rcDirectLight(RcDirectSurface s, uint id, out RcLit lit)
{
    lit = {};
    float3 F;
    if (id < kRcDynamicLightId)
    {
        if (gRc.polygonLights == 0u || global_ubo.pt_direct_polygon_lights == 0.0f) return false;
        RcPolygonShape shape;
        float3 radiance, a, b, c;
        bool lights = rcPolygonAt(id, s.position, s.normal, s.geoNormal, shape, radiance, a, b, c);
        if (!any(radiance > 0.0f)) return false;
        // The highlight does not depend on the pixel's own normal, only on the
        // mean around it, so it is not clipped by the horizon of the former.
        float3 middle = (a + b + c) / 3.0f;
        float3 L = rcSafeNormalize(middle, s.geoNormal);
        float size = min(0.5f * abs(dot(cross(b - a, c - a), L)) / max(dot(middle, middle), 1e-6f), 2.0f * M_PI);
        // A light smaller than the highlight is seen as a point.
        if (size > 0.5f * square(square(s.roughness)))
        {
            float3 nearest = rcNearestToRay(a, b, c, reflect(s.view, s.glossNormal));
            if (dot(nearest, s.geoNormal) > 0.0f) L = nearest;
        }
        lit.specular = dot(L, s.geoNormal) > 0.0f ? rcAreaSpecular(s, L, size, radiance, 0.0f, F) : float3(0);
        if (lights) lit.diffuse = radiance * (shape.cosine / M_PI) * (float3(1.0f) - F);
    }
    else
    {
        uint index = id - kRcDynamicLightId;
        if (gRc.dynamicLights == 0u || global_ubo.pt_direct_dyn_lights == 0.0f ||
            index >= uint(clamp(global_ubo.num_dyn_lights, 0, MAX_LIGHT_SOURCES))) return false;
        DynLightData light = global_ubo.dyn_light_data[index];
        float3 at;
        float size = q2_dynamic_light(light, s.position, at, float3(0));
        float3 L = rcSafeNormalize(at - s.position, s.normal);
        float cosine = dot(s.normal, L);
        if (!isfinite(size) || !(size > 0.0f) || !(dot(s.geoNormal, L) > 0.0f)) return false;
        cosine = max(cosine, 0.0f);
        size = min(size, 2.0f * M_PI);
        lit.specular = rcAreaSpecular(s, L, size, light.color, 0.0f, F);
        lit.diffuse = light.color * (size * cosine / M_PI) * (float3(1.0f) - F);
    }
    lit.diffuse = select(isfinite(lit.diffuse), max(lit.diffuse, 0.0f), float3(0));
    lit.specular = select(isfinite(lit.specular), max(lit.specular, 0.0f), float3(0));
    return any(lit.diffuse + lit.specular > 0.0f);
}

// The diffuse part alone, for a bounce hit (RcTrace.h rcLocalLight).
bool rcBounceLight(uint id, float3 p, float3 n, float maxSolidAngle, out float3 light)
{
    light = float3(0);
    if (id < kRcDynamicLightId)
    {
        if (gRc.polygonLights == 0u || global_ubo.pt_indirect_polygon_lights == 0.0f) return false;
        RcPolygonShape shape;
        float3 radiance, a, b, c;
        if (!rcPolygonAt(id, p, n, n, shape, radiance, a, b, c)) return false;
        light = radiance * (shape.cosine / M_PI);
    }
    else
    {
        if (gRc.dynamicLights == 0u || global_ubo.pt_indirect_dyn_lights == 0.0f) return false;
        DynLightData dynamic = global_ubo.dyn_light_data[id - kRcDynamicLightId];
        float3 at;
        float size = q2_dynamic_light(dynamic, p, at, float3(0));
        float cosine = dot(n, rcSafeNormalize(at - p, n));
        if (!isfinite(size) || !(size > 0.0f) || !(cosine > 0.0f)) return false;
        light = dynamic.color * (min(size, maxSolidAngle) * cosine / M_PI);
    }
    return all(isfinite(light));
}

// The sun at `s`, unshadowed. False: it cannot reach the surface.
bool rcDirectSun(RcDirectSurface s, out RcLit lit)
{
    lit = {};
    if (gRc.sunLight == 0u || global_ubo.pt_direct_sun_light == 0.0f || global_ubo.sun_visible == 0 ||
        !q2_sky_visible(s.cluster)) return false;
    float3 L = global_ubo.sun_direction;
    float cosine = dot(s.normal, L);
    if (!(dot(s.geoNormal, L) > 0.0f)) return false;
    cosine = max(cosine, 0.0f);
    float3 radiance = sun_color_ubo.sun_color, F = float3(0);
    lit.specular = radiance * GGX_times_NdotL(s.view, L, s.glossNormal, s.roughness, s.f0,
                                              0.5f * square(global_ubo.sun_tan_half_angle), s.specularFactor, F)
                 * global_ubo.pt_sun_specular;
    lit.diffuse = radiance * (cosine / M_PI) * (float3(1.0f) - F);
    return true;
}

// The lights that may reach a cluster: `count` ids through rcListedLight.
struct RcLightList { uint first; uint polygons; uint count; };
RcLightList rcLightList(uint cluster)
{
    RcLightList l = {};
    if (cluster < kQ2MaxLightLists - 1)
    {
        l.first = q2_light_buffer[0].light_list_offsets[cluster];
        uint end = q2_light_buffer[0].light_list_offsets[cluster + 1];
        l.polygons = end > l.first ? end - l.first : 0u;
    }
    l.count = l.polygons + uint(clamp(global_ubo.num_dyn_lights, 0, MAX_LIGHT_SOURCES));
    return l;
}
uint rcListedLight(RcLightList l, uint i)
{
    return i < l.polygons ? q2_light_buffer[0].light_list_lights[l.first + i] : kRcDynamicLightId + (i - l.polygons);
}

// A point of light `id` for a shadow ray from p. False when it has none.
bool rcLightPoint(uint id, float3 p, float2 u, out float3 at)
{
    at = p;
    if (id < kRcDynamicLightId)
    {
        LightPolygon light = get_light_polygon(id);
        float3 normal;
        float pdf;
        at = sample_projected_triangle(p, light.positions, u, normal, pdf);
        // Too small to sample as a spherical triangle.
        if (!all(isfinite(at)) || !isfinite(pdf))
            at = (light.positions[0] + light.positions[1] + light.positions[2]) / 3.0f;
        return true;
    }
    uint index = id - kRcDynamicLightId;
    if (index >= uint(clamp(global_ubo.num_dyn_lights, 0, MAX_LIGHT_SOURCES))) return false;
    q2_dynamic_light(global_ubo.dyn_light_data[index], p, at, float3(0, u));
    return all(isfinite(at));
}
