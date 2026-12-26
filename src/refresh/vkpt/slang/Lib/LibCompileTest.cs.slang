// Compile test of slang/Lib: one compute entry that calls every function of
// the Lib headers on values read from a buffer and writes what they return to
// another, so that none of them is folded away or stripped and both back ends
// have to emit all of them. It is not a pass of the renderer and is not built
// by CMake. To run it, from src/refresh/vkpt/slang:
//
//   slangc Lib/LibCompileTest.cs.slang <SLANG_ARGS of cmake/compileSlang.cmake>
//          -entry libCompileTest -stage compute -o libCompileTest.spv
//   slangc Lib/LibCompileTest.cs.slang <SLANG_METAL_ARGS>
//          -entry libCompileTest -stage compute -o libCompileTest.metal
import Q2Scene;

#include "Utils.h"
#include "Brdf.h"
#include "Projection.h"
#include "Water.h"
#include "ToneMappingUtils.h"
#include "Transparency.h"
#include "Asvgf.h"
#include "Sky.h"
#include "PrecomputedSky.h"
#include "HitShaders.h"

[[vk::binding(0, 3)]] StructuredBuffer<float4> gLibTestIn;
[[vk::binding(1, 3)]] RWStructuredBuffer<float4> gLibTestOut;
[[vk::binding(2, 3)]] StructuredBuffer<uint4> gLibTestInU;

// Stands in for the binding layer's look-up textures.
struct LibTestLuts : IAtmosphereLuts
{
    float4 SampleTransmittance(float2 uv) { return gLibTestIn[40] + float4(uv, uv); }
    float4 SampleScattering(float3 uvw) { return gLibTestIn[41] + float4(uvw, uvw.x); }
    float4 SampleIrradiance(float2 uv) { return gLibTestIn[42] + float4(uv, uv); }
};

static uint gLibTestAt = 0u;
float4 f4() { return gLibTestIn[gLibTestAt++]; }
float3 f3() { return f4().xyz; }
float2 f2() { return f4().xy; }
float f1() { return f4().x; }
uint4 u4() { return gLibTestInU[gLibTestAt++]; }

static uint gLibTestOutAt = 0u;
void put(float4 v) { gLibTestOut[gLibTestOutAt++] = v; }
void put(float3 v) { put(float4(v, 0.0f)); }
void put(float2 v) { put(float4(v, 0.0f, 0.0f)); }
void put(float v) { put(float4(v, 0.0f, 0.0f, 0.0f)); }
void put(bool v) { put(v ? 1.0f : 0.0f); }
void put(uint v) { put(float(v)); }
void put(int v) { put(float(v)); }

void testUtils()
{
    put(linear_to_srgb(f1()));
    put(linear_to_srgb(f3()));
    put(srgb_to_linear(f1()));
    put(srgb_to_linear(f3()));
    put(clamped_luminance(f3()));
    put(clamp_color(f3(), f1()));
    put(viridis_quintic(f1()));
    put(alpha_blend(f4(), f4()));
    put(alpha_blend_premultiplied(f4(), f4()));
    put(apply_saturation_scale(f3(), f1()));
    put(get_explosion_color(f3(), f3()));
    put(reconstruct_view_depth(f1(), f1(), f1()));

    float2 loc[3], weight[3];
    BicubicCatmullRom(f2(), f2(), loc, weight);
    for (uint i = 0; i < 3; ++i)
        put(float4(loc[i], weight[i]));

    float3 v[3] = { f3(), f3(), f3() };
    put(compute_barycentric(v, f3(), f3()));

    float3x3 basis = q2_onb_frisvad(f3());
    put(basis[0]);
    put(basis[1]);
    put(basis[2]);
    put(q2_onb_to_world(basis, f3()));
    put(get_primary_direction(f3()));

    put(sample_triangle(f2()));
    put(sample_sphere(f2()));
    put(sample_cos_hemisphere(f2()));
    put(sample_cos_hemisphere_multi(f1(), f1(), f2(), HEMISPHERE_COSINE));
    put(sample_cos_hemisphere_multi(f1(), f1(), f2(), HEMISPHERE_UNIFORMISH));

    SH a = irradiance_to_SH(f3(), f3());
    SH b = init_SH();
    accumulate_SH(b, a, f1());
    SH c = mix_SH(a, b, f1());
    put(project_SH_irradiance(c, f3()));
    put(SH_to_irradiance(c));

    uint2 packed = packHalf4x16(f4());
    put(unpackHalf4x16(packed));
    put(unpackHalf2x16(packHalf2x16(f2())));
}

void testBrdf()
{
    put(SpecPowerToRoughnessSquare(f1()));
    put(G1_Smith(f1(), f1()));
    float3 n = f3();
    float3 h = ImportanceSampleGGX_VNDF(f2(), f1(), f3(), q2_onb_frisvad(n), f1());
    put(h);
    put(ImportanceSampleGGX_VNDF_PDF(f1(), n, f3(), f3()));
    put(demodulate_specular(f3(), f3(), f1()));
    put(modulate_specular(f3(), f3(), f1()));

    CompositeParams params;
    float4 p0 = f4();
    float4 p1 = f4();
    params.flt_enable = p0.x;
    params.flt_fixed_albedo = p0.y;
    params.flt_scale_lf = p0.z;
    params.flt_scale_hf = p0.w;
    params.flt_scale_spec = p1.x;
    params.flt_scale_overlay = p1.y;
    put(composite_color(params, f3(), f1(), f3(), f3(), f3(), f3(), f4()));
}

void testProjection()
{
    ProjectionParams params;
    params.P = float4x4(f4(), f4(), f4(), f4());
    params.invP = float4x4(f4(), f4(), f4(), f4());
    params.projection_fov_scale = f2();
    params.cylindrical_hfov = f1();
    params.pt_projection = int(u4().x);

    float lon, lat;
    view_to_lonlat(f3(), lon, lat);
    put(float2(lon, lat));
    float3 view;
    lonlat_to_view(lon, lat, view);
    put(view);

    float2 screen;
    float dist;
    put(rectilinear_forward(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(rectlinear_reverse(params, screen, dist));
    put(cylindrical_forward(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(cylindrical_reverse(params, screen, dist));
    put(equirectangular_forward(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(equirectangular_reverse(params, screen, dist));
    put(mercator_forward(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(mercator_reverse(params, screen, dist));
    put(stereographic_forward(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(stereographic_reverse(params, screen, dist));
    put(panini_forward(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(panini_reverse(params, screen, dist));
    put(projection_view_to_screen(params, f3(), screen, dist));
    put(float3(screen, dist));
    put(projection_screen_to_view(params, screen, dist));
}

void testWater()
{
    float2 uv[3];
    WaterNormalFrame frame = get_water_normal_uvs(u4().x, f3(), f3(), f3(), f1(), uv);
    put(uv[0]);
    put(uv[1]);
    put(uv[2]);
    put(get_water_normal_from_samples(frame, f3(), f3(), f3(), u4().x != 0u));
    int medium = int(u4().x);
    put(get_extinction_factors(medium, f1()));
    put(extinction(medium, f1(), f1()));
}

void testConstants()
{
    put(float4(min_log_luminance, max_log_luminance, log_luminance_scale, log_luminance_bias));
    put(float2(float(FIXED_POINT_FRAC_BITS), float(FIXED_POINT_FRAC_MULTIPLIER)));
    uint i = u4().x & 1u;
    uint j = u4().x & 1u;
    put(float4(gaussian_kernel[i][j], wavelet_kernel[i][j], wavelet_factor, float(STRATUM_OFFSET_MASK)));
    put(float(STRATUM_OFFSET_SHIFT));
    put(SKY_SPECTRAL_RADIANCE_TO_LUMINANCE);
    put(SUN_SPECTRAL_RADIANCE_TO_LUMINANCE);
}

void testTransparency()
{
    RayPayloadEffects rp;
    rp.transparency = u4().xy;
    rp.distances = u4().x;
    rp.fog1 = u4();
    rp.fog2 = u4();
    put(evaluate_fog(rp.fog1, f1(), f1()));
    float4 accumulated = f4();
    blend_fogs(rp, f1(), f1(), accumulated);
    put(accumulated);
    update_payload_transparency(rp, f4(), f1());
    put(float3(float(rp.transparency.x), float(rp.transparency.y), float(rp.distances)));
    put(get_payload_transparency(rp));
    put(get_payload_transparency_with_fog(rp, f1()));
}

void testSky()
{
    int flags = int(u4().x);
    put(float3(useSkybox(flags) ? 1.0f : 0.0f, drawMountains(flags) ? 1.0f : 0.0f, drawClouds(flags) ? 1.0f : 0.0f));
    put(float2(float(PHYSICAL_SKY_FLAG_NONE), float(PHYSICAL_SKY_MASK_OFFSET)));
    int2 offset = GetRotatedGridOffset(int2(u4().xy));
    put(float2(offset));

    AtmosphereParameters atmosphere;
    float4 a0 = f4(), a1 = f4(), a2 = f4(), a3 = f4();
    atmosphere.StarIrradiance = a0.xyz;
    atmosphere.StarAngularRadius = a0.w;
    atmosphere.RayleightScatteringRGB = a1.xyz;
    atmosphere.PlanetSurfaceRadius = a1.w;
    atmosphere.MieScatteringRGB = a2.xyz;
    atmosphere.PlanetAtmosphereRadius = a2.w;
    atmosphere.MieHenyeyGreensteinG = a3.x;
    atmosphere.SqDistanceToHorizontalBoundary = a3.y;
    atmosphere.AtmosphereHeight = a3.z;
    atmosphere.reserved = a3.w;

    LibTestLuts luts;

    put(ClampRadius(atmosphere, f1()));
    put(RayIntersectsGround(atmosphere, f1(), f1()));
    put(DistanceToTopAtmosphereBoundary(atmosphere, f1(), f1()));
    put(GetTransmittanceUV(atmosphere, f1(), f1()));
    put(GetTransmittanceToTopAtmosphereBoundary(atmosphere, luts, f1(), f1()));
    put(GetTransmittance(atmosphere, luts, f1(), f1(), f1(), u4().x != 0u));
    put(GetScatteringUVWZ(atmosphere, f1(), f1(), f1(), f1(), u4().x != 0u));
    put(GetMieFromVec4(atmosphere, f4()));
    float3 mie;
    put(Sample4D(atmosphere, luts, f1(), f1(), f1(), f1(), u4().x != 0u, mie));
    put(mie);
    put(RayleighPhaseFunction(f1()));
    put(MiePhaseFunction(f1(), f1()));
    float height, cosine;
    bool inAtmosphere;
    GetParameters(atmosphere, f3(), f3(), height, cosine, inAtmosphere);
    put(float3(height, cosine, inAtmosphere ? 1.0f : 0.0f));
    float3 transmittance;
    put(GetSkyRadiance(atmosphere, luts, f3(), f3(), f3(), transmittance));
    put(transmittance);
    put(CorrectViewRay(f3(), f3()));
    put(GetSkyRadianceToPoint(atmosphere, luts, f3(), f3(), f3(), transmittance));
    put(transmittance);
    put(GetIrradianceUV(atmosphere, f1(), f1()));
    put(GetIrradiance(atmosphere, luts, f1(), f1()));
    put(GetSkyIrradiance(atmosphere, luts, f3(), f3(), f3()));
    put(float(RANGED_SCATTERING_VIEW_SUN(f1())) + float(SCATTERING_TEXTURE_MU_SIZE));
}

void testHitShaders()
{
    int primitiveID = int(u4().x);
    put(pt_pack_buffer_and_instance_idx(u4().x, int(u4().x)));
    put(pt_particle_index(primitiveID));
    put(pt_logic_particle(f2(), f4(), f1(), f1(), f1()));
    int3 texel = pt_beam_noise_texel(int2(u4().xy), int(u4().x));
    put(float3(texel));
    put(pt_sprite_index(primitiveID));
    put(pt_sprite_uv(primitiveID, f2()));
    put(pt_logic_sprite(f4(), f1(), f1()));
    put(pt_logic_explosion(f4(), u4().x, f3(), f1(), f3(), f1(), f1()));

    float2 t;
    put(solve_quadratic(f1(), f1(), f1(), t));
    put(t);
    put(hit_cylinder(f3(), f3(), f1(), t));
    put(t);
    put(hit_sphere(f3(), f3(), f1(), t));
    put(t);

    BeamInfo beam = unpack_beam_info(u4(), u4(), u4());
    put(beam_transform_point(beam, f3()));
    put(beam_transform_vector(beam, f3()));
    float2 fade_and_thickness;
    float tHit;
    put(pt_logic_beam_intersection(beam, f3(), f3(), f1(), f1(), fade_and_thickness, tHit));
    put(float3(fade_and_thickness, tHit));
    put(pt_logic_beam(f4(), fade_and_thickness, tHit, f1(), f1(), f1(), f1()));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void libCompileTest(uint3 id : SV_DispatchThreadID)
{
    gLibTestAt = id.x;
    gLibTestOutAt = id.x;
    testUtils();
    testBrdf();
    testProjection();
    testWater();
    testConstants();
    testTransparency();
    testSky();
    testHitShaders();
}
