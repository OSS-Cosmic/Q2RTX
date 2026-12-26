/*
Copyright (C) 2019, NVIDIA CORPORATION. All rights reserved.
Copyright (C) 2026

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/
#pragma once
// shader/precomputed_sky.glsl and shader/precomputed_sky_params.h, binding-free.
// Based on E. Bruneton F. Neyet paper "Precomputed Atmospheric Scattering".
//
// The GLSL functions take the three look-up textures as sampler arguments.
// Here they take any type that implements IAtmosphereLuts, which the binding
// layer writes over its textures (a struct of three methods, each one a
// SampleLevel(uv, 0): the GLSL `texture()` calls run in stages without
// derivatives, i.e. at level 0). Nothing in this file names a resource, and
// the SKY_UBO block (`SkyParams`) is the binding layer's: every function
// takes its AtmosphereParameters as an argument, as in GLSL.
//
// Matrices: none.

// The uniform block's structure. Declared here because precomputed_sky.glsl
// has no Slang branch. Same fields in the same order; each float3 is followed
// by a float, so std140 and scalar layout agree on every offset (64 bytes).
struct AtmosphereParameters
{
    float3 StarIrradiance;                // Irradiance of the star light spectrum translated to RGB
    float StarAngularRadius;              // Angular radius of the star

    float3 RayleightScatteringRGB;        // Rayleigh scattering term
    float PlanetSurfaceRadius;            // Radius of the planet

    float3 MieScatteringRGB;              // Mie scattering term
    float PlanetAtmosphereRadius;         // Radius of the outer boundary of the planet atmosphere

    float MieHenyeyGreensteinG;           // G term of the Henyey-Greensteing Mie phase function approximation
    float SqDistanceToHorizontalBoundary; // Square distance from the view point to the top atmosphere boundary in horizontal direction
    float AtmosphereHeight;               // Height of the atmhosphere layer
    float reserved;
};

// The look-up textures, sampled with normalized coordinates at level 0.
interface IAtmosphereLuts
{
    float4 SampleTransmittance(float2 uv); // GLSL transmittance_texture
    float4 SampleScattering(float3 uvw);   // GLSL scattering_texture (3D)
    float4 SampleIrradiance(float2 uv);    // GLSL irradiance_texture
};

#define SM_PI 3.1415926535897932384626433832795f

// ---- precomputed_sky_params.h ----------------------------------------------
// That header's macros are plain C and could be included, but its two vector
// constants are GLSL (`const vec3` at global scope, which Slang would read as
// shader parameters). So both are restated here, under the header's own guard,
// which also makes a later #include of it a no-op.
#ifndef _PRECOMPUTED_SKY_PARAMS_
#define _PRECOMPUTED_SKY_PARAMS_

#define SKY_LUM_SCALE 0.001f
#define SUN_LUM_SCALE 0.00001f

#define SKY_SPECTRAL_R_TO_L (683.000000f * SKY_LUM_SCALE)
#define SUN_SPECTRAL_R_TO_L_R (98242.786222f * SUN_LUM_SCALE)
#define SUN_SPECTRAL_R_TO_L_G (69954.398112f * SUN_LUM_SCALE)
#define SUN_SPECTRAL_R_TO_L_B (66475.012354f * SUN_LUM_SCALE)

static const float3 SKY_SPECTRAL_RADIANCE_TO_LUMINANCE = float3(SKY_SPECTRAL_R_TO_L, SKY_SPECTRAL_R_TO_L, SKY_SPECTRAL_R_TO_L);
static const float3 SUN_SPECTRAL_RADIANCE_TO_LUMINANCE = float3(SUN_SPECTRAL_R_TO_L_R, SUN_SPECTRAL_R_TO_L_G, SUN_SPECTRAL_R_TO_L_B);

#endif // _PRECOMPUTED_SKY_PARAMS_

// ----------------------------------------------------------------------------

#define TRANSMITTANCE_TEXTURE_WIDTH 256.0
#define TRANSMITTANCE_TEXTURE_HEIGHT 64.0
#define SCATTERING_TEXTURE_R_SIZE 32.0
#define SCATTERING_TEXTURE_MU_SIZE 128.0
#define SCATTERING_TEXTURE_MU_S_SIZE 32.0
#define SCATTERING_TEXTURE_NU_SIZE 8.0
#define IRRADIANCE_TEXTURE_WIDTH 64.0
#define IRRADIANCE_TEXTURE_HEIGHT 16.0
#define SCATTERING_TEXTURE_MU_SIZE_HALF 64.0

#define RANGED_TRANSMITTANCE_U(val) ((val)*(TRANSMITTANCE_TEXTURE_WIDTH-1)/(TRANSMITTANCE_TEXTURE_WIDTH)+(0.5/TRANSMITTANCE_TEXTURE_WIDTH))
#define RANGED_TRANSMITTANCE_V(val) ((val)*(TRANSMITTANCE_TEXTURE_HEIGHT-1)/(TRANSMITTANCE_TEXTURE_HEIGHT)+(0.5/TRANSMITTANCE_TEXTURE_HEIGHT))

#define RANGED_SCATTERING_HEIGHT(val) ((val)*(SCATTERING_TEXTURE_R_SIZE-1)/(SCATTERING_TEXTURE_R_SIZE)+(0.5/SCATTERING_TEXTURE_R_SIZE))
#define RANGED_SCATTERING_VIEW(val) ((val)*(SCATTERING_TEXTURE_MU_SIZE_HALF-1)/(SCATTERING_TEXTURE_MU_SIZE_HALF)+(0.5/SCATTERING_TEXTURE_MU_SIZE_HALF))
#define RANGED_SCATTERING_SUN(val) ((val)*(SCATTERING_TEXTURE_MU_S_SIZE-1)/(SCATTERING_TEXTURE_MU_S_SIZE)+(0.5/SCATTERING_TEXTURE_MU_S_SIZE))
#define RANGED_SCATTERING_VIEW_SUN(val) ((val)*(SCATTERING_TEXTURE_NU_SIZE-1)/(SCATTERING_TEXTURE_NU_SIZE)+(0.5/SCATTERING_TEXTURE_NU_SIZE))

#define RANGED_IRRADIANCE_U(val) ((val)*(IRRADIANCE_TEXTURE_WIDTH-1)/(IRRADIANCE_TEXTURE_WIDTH)+(0.5/IRRADIANCE_TEXTURE_WIDTH))
#define RANGED_IRRADIANCE_V(val) ((val)*(IRRADIANCE_TEXTURE_HEIGHT-1)/(IRRADIANCE_TEXTURE_HEIGHT)+(0.5/IRRADIANCE_TEXTURE_HEIGHT))

#define SKY_IRRADIANCE_TO_RADIANCE (0.5 / SM_PI)

// ----------------------------------------------------------------------------

float ClampRadius(AtmosphereParameters atmosphere, float PointHeight)
{
    return clamp(PointHeight, atmosphere.PlanetSurfaceRadius, atmosphere.PlanetAtmosphereRadius);
}

// ----------------------------------------------------------------------------

bool RayIntersectsGround(AtmosphereParameters atmosphere, float PointHeight, float ViewAngleCos)
{
    return ViewAngleCos < 0.0f && PointHeight * PointHeight * (ViewAngleCos * ViewAngleCos - 1.0f) + atmosphere.PlanetSurfaceRadius * atmosphere.PlanetSurfaceRadius >= 0.0f;
}

// ----------------------------------------------------------------------------

float DistanceToTopAtmosphereBoundary(AtmosphereParameters atmosphere, float PlanetRadius, float ViewAngleCos)
{
    float D = PlanetRadius * PlanetRadius * (ViewAngleCos * ViewAngleCos - 1.0f) + atmosphere.PlanetAtmosphereRadius * atmosphere.PlanetAtmosphereRadius;

    return max(0.0f, -PlanetRadius * ViewAngleCos + sqrt(max(0.0f, D)));
}

// ----------------------------------------------------------------------------
/*
According figure 3 in Eric Bruneton paper "Precomputed Atmospheric Scattering"
*/
float2 GetTransmittanceUV(AtmosphereParameters atmosphere, float PointHeight, float ViewAngleCos)
{
    float X0 = sqrt(atmosphere.SqDistanceToHorizontalBoundary); // top atmoshpere bounding in horizontal direction
    float dh = sqrt(max(0.0f, (PointHeight * PointHeight - atmosphere.PlanetSurfaceRadius * atmosphere.PlanetSurfaceRadius))); // distance to the horizon from the view point
    float dH = DistanceToTopAtmosphereBoundary(atmosphere, PointHeight, ViewAngleCos); // distance to the top of the atmosphere from the current position and view angle
    float Xtop = atmosphere.PlanetAtmosphereRadius - PointHeight; // distance to the top of the atmosphere right above the view point
    float XH = dh + X0;
    float U = (dH - Xtop) / (XH - Xtop);
    float V = dh / X0;
    return float2(RANGED_TRANSMITTANCE_U(U), RANGED_TRANSMITTANCE_V(V));
}

// ----------------------------------------------------------------------------

float3 GetTransmittanceToTopAtmosphereBoundary<L : IAtmosphereLuts>(AtmosphereParameters atmosphere, L luts, float PointHeight, float ViewAngleCos)
{
    float2 uv = GetTransmittanceUV(atmosphere, PointHeight, ViewAngleCos);
    return luts.SampleTransmittance(uv).xyz;
}

// ----------------------------------------------------------------------------

float3 GetTransmittance<L : IAtmosphereLuts>(
    AtmosphereParameters atmosphere,
    L luts,
    float PointHeight, float ViewAngleCos, float Destination, bool IntersectsGround)
{
    float DestinationHeight = ClampRadius(atmosphere, sqrt(Destination * Destination + 2.0f * PointHeight * ViewAngleCos * Destination + PointHeight * PointHeight));
    float DestinationViewAngleCos = clamp((PointHeight * ViewAngleCos + Destination) / DestinationHeight, -1.0f, 1.0f);

    /*
        Since transmittance stays the same along the view ray intersecting a point and reversed view ray from that point, intersecting the previous view position,
        we can reverse the transmittance sampling in case if the ray intersects planet surface
    */
    if (IntersectsGround)
    {
        return min(
            GetTransmittanceToTopAtmosphereBoundary(atmosphere, luts, DestinationHeight, -DestinationViewAngleCos) / GetTransmittanceToTopAtmosphereBoundary(atmosphere, luts, PointHeight, -ViewAngleCos),
            float3(1.0f, 1.0f, 1.0f));
    }
    else
    {
        return min(
            GetTransmittanceToTopAtmosphereBoundary(atmosphere, luts, PointHeight, ViewAngleCos) / GetTransmittanceToTopAtmosphereBoundary(atmosphere, luts, DestinationHeight, DestinationViewAngleCos),
            float3(1.0f, 1.0f, 1.0f));
    }
}

// ----------------------------------------------------------------------------
/*
Acctording to Egor Yusov "Outdoor Light Scattering Sample Update"
Figure 4, eq. 3 and 4
*/
float4 GetScatteringUVWZ(AtmosphereParameters atmosphere, float PointHeight, float ViewAngleCos, float SunZenithAngleCos, float SunViewAngleCos, bool IntersectsGround)
{
    float SquareHeight = PointHeight * PointHeight;
    float SquareViewAngleSin = 1.0f - ViewAngleCos * ViewAngleCos;
    // Distance to top atmosphere boundary for a horizontal ray at ground level.
    float H = sqrt(atmosphere.SqDistanceToHorizontalBoundary);
    // Distance to the horizon.
    float HorizonDistance = sqrt(max(0.0f, (SquareHeight - atmosphere.PlanetSurfaceRadius * atmosphere.PlanetSurfaceRadius)));
    float u_Height = RANGED_SCATTERING_HEIGHT((HorizonDistance / H));

    float discriminant = -SquareHeight * SquareViewAngleSin + atmosphere.PlanetSurfaceRadius * atmosphere.PlanetSurfaceRadius;
    float u_ViewToZeinthCos;
    if (IntersectsGround)
    {
        // Distance to the ground for the ray (r,mu), and its minimum and maximum
        // values over all mu - obtained for (r,-1) and (r,mu_horizon).
        float d = -PointHeight * ViewAngleCos - sqrt(max(0.0f, discriminant));
        float d_min = PointHeight - atmosphere.PlanetSurfaceRadius;
        float d_max = HorizonDistance;
        float du = d_max == d_min ? 0.0f : (d - d_min) / (d_max - d_min);
        du = RANGED_SCATTERING_VIEW(du);
        u_ViewToZeinthCos = 0.5f - 0.5f * du;
    }
    else
    {
        // Distance to the top atmosphere boundary for the ray (r,mu), and its
        // minimum and maximum values over all mu - obtained for (r,1) and
        // (r,mu_horizon).
        float d = -PointHeight * ViewAngleCos + sqrt(max(0.0f, discriminant + H * H));
        float d_min = atmosphere.PlanetAtmosphereRadius - PointHeight;
        float d_max = HorizonDistance + H;
        float du = (d - d_min) / (d_max - d_min);
        du = RANGED_SCATTERING_VIEW(du);
        u_ViewToZeinthCos = 0.5f + 0.5f * du;
    }

    float d = DistanceToTopAtmosphereBoundary(atmosphere, atmosphere.PlanetSurfaceRadius, SunZenithAngleCos);
    float d_min = atmosphere.AtmosphereHeight;
    float d_max = H;
    float a = (d - d_min) / (d_max - d_min);
    float A = 0.41582f * atmosphere.PlanetSurfaceRadius / (d_max - d_min);
    float dy = max(1.0f - a / A, 0.0f) / (1.0f + a);
    float u_SunZenithAngleCos = RANGED_SCATTERING_SUN(dy);

    float u_SunViewAngleCos = (SunViewAngleCos + 1.0f) / 2.0f;
    return float4(u_SunViewAngleCos, u_SunZenithAngleCos, u_ViewToZeinthCos, u_Height);
}

// ----------------------------------------------------------------------------
/*
    According to the paper "Precomputed Atmospheric Scattering" part 4 paragraph 2:
    Extracting encoded Mie component from the Rayleigh part  and Mie magnitude:
    Cm ~ C * (CMie / CRayleigh.r) * (BetaRayleigh.r / BetaMie.r) * (BetaMie / BetaRayleigh)
*/
float3 GetMieFromVec4(AtmosphereParameters atmosphere, float4 C)
{
    if (C.r == 0.0f)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    else
        return C.rgb * C.a / C.r * (atmosphere.RayleightScatteringRGB.r / atmosphere.MieScatteringRGB.r) * (atmosphere.MieScatteringRGB / atmosphere.RayleightScatteringRGB);
}

// ----------------------------------------------------------------------------
/*
    4D sampling of the scatterinng 3DTexture LUT
*/
float3 Sample4D<L : IAtmosphereLuts>(
    AtmosphereParameters atmosphere,
    L luts,
    float PointHeight, float ViewAngleCos, float SunZenithAngleCos, float SunViewAngleCos, bool IntersectsGround,
    out float3 OutMieScattering)
{
    float4 uvwz = GetScatteringUVWZ(atmosphere, PointHeight, ViewAngleCos, SunZenithAngleCos, SunViewAngleCos, IntersectsGround);
    float ux = uvwz.x * float(SCATTERING_TEXTURE_NU_SIZE - 1);
    float offset = floor(ux);
    float weight = frac(ux); // `lerp` in GLSL
    float3 uvw0 = float3((offset + uvwz.y) / float(SCATTERING_TEXTURE_NU_SIZE), uvwz.z, uvwz.w);
    float3 uvw1 = float3((offset + 1.0f + uvwz.y) / float(SCATTERING_TEXTURE_NU_SIZE), uvwz.z, uvwz.w);

    float4 InterpolatedScattering = luts.SampleScattering(uvw0) * (1.0f - weight) + luts.SampleScattering(uvw1) * weight;
    OutMieScattering = GetMieFromVec4(atmosphere, InterpolatedScattering);

    return InterpolatedScattering.xyz;
}

// ----------------------------------------------------------------------------

float RayleighPhaseFunction(float nu)
{
    float k = 3.0f / (16.0f * SM_PI);
    return k * (1.0f + nu * nu);
}

// ----------------------------------------------------------------------------

float MiePhaseFunction(float g, float nu)
{
    float k = 3.0f / (8.0f * SM_PI) * (1.0f - g * g) / (2.0f + g * g);
    return k * (1.0f + nu * nu) / pow(1.0f + g * g - 2.0f * g * nu, 1.5f);
}

// ----------------------------------------------------------------------------

// As in GLSL, `camera` is taken by value: moving it to the atmosphere
// boundary does not reach the caller.
void GetParameters(AtmosphereParameters atmosphere, float3 view_ray, float3 camera, out float PointHeight, out float DotViewAngleCos, out bool bIntersectsAtmoshpere)
{
    PointHeight = length(camera);
    DotViewAngleCos = dot(camera, view_ray);
    float IntersectsAtmoshpere = -DotViewAngleCos - sqrt(DotViewAngleCos * DotViewAngleCos - PointHeight * PointHeight + atmosphere.PlanetAtmosphereRadius * atmosphere.PlanetAtmosphereRadius);
    if (IntersectsAtmoshpere > 0.0f)
    {
        // move the camera to the atmoshpere boundary, if we are in space
        camera = camera + view_ray * IntersectsAtmoshpere;
        PointHeight = atmosphere.PlanetAtmosphereRadius;
        DotViewAngleCos += IntersectsAtmoshpere;
        bIntersectsAtmoshpere = true;
    }
    else
        bIntersectsAtmoshpere = false;
}

// ----------------------------------------------------------------------------

float3 GetSkyRadiance<L : IAtmosphereLuts>(
    AtmosphereParameters atmosphere,
    L luts,
    float3 camera, float3 view_ray, float3 sun_direction, out float3 transmittance)
{
    transmittance = float3(1.0f, 1.0f, 1.0f);
    // Compute the distance to the top atmosphere boundary along the view ray,
    // assuming the viewer is in space (or NaN if the view ray does not intersect
    // the atmosphere).
    float PointHeight;
    float DotViewAngleCos;
    bool IntersectsAtmoshpere;
    GetParameters(atmosphere, view_ray, camera, PointHeight, DotViewAngleCos, IntersectsAtmoshpere);

    if (!IntersectsAtmoshpere && PointHeight > atmosphere.PlanetAtmosphereRadius)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }

    float ViewAngleCos = DotViewAngleCos / PointHeight;
    float SunZenithAngleCos = dot(camera, sun_direction) / PointHeight;
    float SunViewAngleCos = dot(view_ray, sun_direction);
    bool IntersectsGround = RayIntersectsGround(atmosphere, PointHeight, ViewAngleCos);

    // GLSL evaluates only the selected operand of ?:, so the texture is read
    // only when the ray misses the ground.
    if (IntersectsGround)
        transmittance = float3(0.0f, 0.0f, 0.0f);
    else
        transmittance = GetTransmittanceToTopAtmosphereBoundary(atmosphere, luts, PointHeight, ViewAngleCos);

    float3 single_mie_scattering;
    float3 scattering;

    scattering = Sample4D(
        atmosphere, luts,
        PointHeight, ViewAngleCos, SunZenithAngleCos, SunViewAngleCos, IntersectsGround,
        single_mie_scattering);

    float3 result = scattering * RayleighPhaseFunction(SunViewAngleCos) + single_mie_scattering * MiePhaseFunction(atmosphere.MieHenyeyGreensteinG, SunViewAngleCos);
    result /= atmosphere.StarIrradiance * (SUN_SPECTRAL_RADIANCE_TO_LUMINANCE / SKY_SPECTRAL_RADIANCE_TO_LUMINANCE);
    result *= SKY_IRRADIANCE_TO_RADIANCE;
    return result;
}

// ----------------------------------------------------------------------------
/*
If the sun is obstructed by obstacles, the single-scattered rays do not get to the line [Viewer]->[View point], so but the LUT is allready
takes into account those rays like there are no obstacles, so the straightforward approach gives artifacts and a strange color after the sunset
We use a hack that samples LUT for a different view-sun angle when it's obstructed by obstacles
*/
float3 CorrectViewRay(float3 view_ray, float3 sun_direction)
{
    if (sun_direction.z == 1.0f)
        return view_ray;

    float3 dir_axis = normalize(float3(sun_direction.xy, 0.0f));
    float3 ortho_axis = float3(dir_axis.y, -dir_axis.x, 0.0f);

    float2 view = float2(dot(view_ray, dir_axis), dot(view_ray, ortho_axis));
    view.x = view.x * 0.75f - 0.25f;

    return view.x * dir_axis + view.y * ortho_axis + float3(0.0f, 0.0f, view_ray.z);
}

// ----------------------------------------------------------------------------

float3 GetSkyRadianceToPoint<L : IAtmosphereLuts>(
    AtmosphereParameters atmosphere,
    L luts,
    float3 camera, float3 spoint,
    float3 sun_direction, out float3 transmittance)
{
    // Compute the distance to the top atmosphere boundary along the view ray,
    // assuming the viewer is in space (or NaN if the view ray does not intersect
    // the atmosphere).
    float3 view_ray = normalize(spoint - camera);
    view_ray = CorrectViewRay(view_ray, sun_direction);

    float PointHeight;
    float DotViewAngleCos;
    bool IntersectsAtmoshpere;
    GetParameters(atmosphere, view_ray, camera, PointHeight, DotViewAngleCos, IntersectsAtmoshpere);

    float ViewAngleCos = DotViewAngleCos / PointHeight;
    float SunZenithCos = dot(camera, sun_direction) / PointHeight;
    float ViewSunCos = dot(view_ray, sun_direction);
    float DistanceToPoint = length(spoint - camera);
    bool IntersectsGround = RayIntersectsGround(atmosphere, PointHeight, ViewAngleCos);
    float ViewAngleCos1 = 0.02f;
    float ViewAngleCos2 = -0.06f;
    float3 single_mie_scattering;
    float3 single_mie_scattering_p;
    float3 scattering;
    float3 scattering_p;
    /*
        We have a small region near the horizon where the view angle transits from atmoshphere boundary to the planet surface,
        precomputed maximum distance difference creates variety of precomputed results scattering and tranmittance and that leads to known artifacts near the horizon
        We interpolate between static angles ov view direction to eliminate this artifacts
    */
    if (ViewAngleCos > ViewAngleCos1 || ViewAngleCos < ViewAngleCos2)
    {
        transmittance = GetTransmittance(atmosphere, luts, PointHeight, ViewAngleCos, DistanceToPoint, IntersectsGround);
        scattering = Sample4D(atmosphere, luts, PointHeight, ViewAngleCos, SunZenithCos, ViewSunCos, IntersectsGround, single_mie_scattering);

        float PointHeight_p = ClampRadius(atmosphere, sqrt(DistanceToPoint * DistanceToPoint + 2.0f * PointHeight * ViewAngleCos * DistanceToPoint + PointHeight * PointHeight));
        float ViewAngle_p = (PointHeight * ViewAngleCos + DistanceToPoint) / PointHeight_p;
        float SunZenithCos_p = (PointHeight * SunZenithCos + DistanceToPoint * ViewSunCos) / PointHeight_p;

        scattering_p = Sample4D(atmosphere, luts, PointHeight_p, ViewAngle_p, SunZenithCos_p, ViewSunCos, IntersectsGround, single_mie_scattering_p);
    }
    else
    {
        // iteration higher artifact
        bool IntersectsGround1 = RayIntersectsGround(atmosphere, PointHeight, ViewAngleCos1);
        float3 single_mie_scattering1;
        float3 transmittance1 = GetTransmittance(atmosphere, luts, PointHeight, ViewAngleCos1, DistanceToPoint, IntersectsGround1);
        float3 scattering1 = Sample4D(atmosphere, luts, PointHeight, ViewAngleCos1, SunZenithCos, ViewSunCos, IntersectsGround1, single_mie_scattering1);

        float PointHeight_p1 = ClampRadius(atmosphere, sqrt(DistanceToPoint * DistanceToPoint + 2.0f * PointHeight * ViewAngleCos1 * DistanceToPoint + PointHeight * PointHeight));
        float ViewAngle_p1 = (PointHeight * ViewAngleCos1 + DistanceToPoint) / PointHeight_p1;
        float SunZenithCos_p1 = (PointHeight * SunZenithCos + DistanceToPoint * ViewSunCos) / PointHeight_p1;
        float3 single_mie_scattering_p1;
        float3 scattering_p1 = Sample4D(atmosphere, luts, PointHeight_p1, ViewAngle_p1, SunZenithCos_p1, ViewSunCos, IntersectsGround1, single_mie_scattering_p1);

        // iteration lower artifact
        bool IntersectsGround2 = RayIntersectsGround(atmosphere, PointHeight, ViewAngleCos2);
        float3 single_mie_scattering2;
        float3 transmittance2 = GetTransmittance(atmosphere, luts, PointHeight, ViewAngleCos2, DistanceToPoint, IntersectsGround2);
        float3 scattering2 = Sample4D(atmosphere, luts, PointHeight, ViewAngleCos2, SunZenithCos, ViewSunCos, IntersectsGround2, single_mie_scattering2);

        float PointHeight_p2 = ClampRadius(atmosphere, sqrt(DistanceToPoint * DistanceToPoint + 2.0f * PointHeight * ViewAngleCos2 * DistanceToPoint + PointHeight * PointHeight));
        float ViewAngle_p2 = (PointHeight * ViewAngleCos2 + DistanceToPoint) / PointHeight_p2;
        float SunZenithCos_p2 = (PointHeight * SunZenithCos + DistanceToPoint * ViewSunCos) / PointHeight_p2;
        float3 single_mie_scattering_p2;
        float3 scattering_p2 = Sample4D(atmosphere, luts, PointHeight_p2, ViewAngle_p2, SunZenithCos_p2, ViewSunCos, IntersectsGround2, single_mie_scattering_p2);

        // combine
        float weight = (ViewAngleCos1 - ViewAngleCos) / (ViewAngleCos1 - ViewAngleCos2); // `lerp` in GLSL
        transmittance = lerp(transmittance1, transmittance2, weight);
        scattering = lerp(scattering1, scattering2, weight);
        single_mie_scattering = lerp(single_mie_scattering1, single_mie_scattering2, weight);
        single_mie_scattering_p = lerp(single_mie_scattering_p1, single_mie_scattering_p2, weight);
        scattering_p = lerp(scattering_p1, scattering_p2, weight);
    }

    scattering = scattering - transmittance * scattering_p;
    single_mie_scattering = single_mie_scattering - transmittance * single_mie_scattering_p;

    // From Eric Bruneton's paper: Hack to avoid rendering artifacts when the sun is below the horizon.
    single_mie_scattering = single_mie_scattering *
                            smoothstep(0.0f, 0.01f, SunZenithCos);

    float3 result = scattering * RayleighPhaseFunction(ViewSunCos) + single_mie_scattering * MiePhaseFunction(atmosphere.MieHenyeyGreensteinG, ViewSunCos);
    result /= atmosphere.StarIrradiance * (SUN_SPECTRAL_RADIANCE_TO_LUMINANCE / SKY_SPECTRAL_RADIANCE_TO_LUMINANCE);
    result *= SKY_IRRADIANCE_TO_RADIANCE;
    return result;
}

// ----------------------------------------------------------------------------

float2 GetIrradianceUV(AtmosphereParameters atmosphere, float PointHeight, float SunZenithCos)
{
    float uHeight = (PointHeight - atmosphere.PlanetSurfaceRadius) / atmosphere.AtmosphereHeight;
    float vViewAngle = SunZenithCos * 0.5f + 0.5f;
    return float2(RANGED_IRRADIANCE_U(vViewAngle), RANGED_IRRADIANCE_V(uHeight));
}

// ----------------------------------------------------------------------------

float3 GetIrradiance<L : IAtmosphereLuts>(
    AtmosphereParameters atmosphere,
    L luts,
    float PointHeight, float SunZenithCos)
{
    float2 uv = GetIrradianceUV(atmosphere, PointHeight, SunZenithCos);
    return luts.SampleIrradiance(uv).xyz;
}

// ----------------------------------------------------------------------------

// `normal` is unused, as in GLSL (which also takes a transmittance texture it
// does not read).
float3 GetSkyIrradiance<L : IAtmosphereLuts>(
    AtmosphereParameters atmosphere,
    L luts,
    float3 spoint, float3 normal, float3 sun_direction)
{
    float PointHeight = length(spoint);
    float SunZenithCos = dot(spoint, sun_direction) / PointHeight;

    float3 sky_irradiance = GetIrradiance(atmosphere, luts, PointHeight, SunZenithCos);
    sky_irradiance /= atmosphere.StarIrradiance * (SUN_SPECTRAL_RADIANCE_TO_LUMINANCE / SKY_SPECTRAL_RADIANCE_TO_LUMINANCE);
    sky_irradiance *= SKY_IRRADIANCE_TO_RADIANCE;
    return sky_irradiance;
}
