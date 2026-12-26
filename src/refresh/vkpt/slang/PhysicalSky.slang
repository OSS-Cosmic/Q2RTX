/*
Copyright (C) 2019, NVIDIA CORPORATION. All rights reserved.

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

// Renders the sky, the clouds and the mountains into the environment cube map.

import Q2Scene;
#include "../shader/constants.h"
#include "Q2SceneNames.h"
#include "Lib/Utils.h"
#include "Lib/Sky.h"
#include "Lib/PrecomputedSky.h"
#include "PhysicalSkyBindings.h"

[[vk::binding(2, Q2_SET_PASS)]] StructuredBuffer<AtmosphereParameters> gSkyParams;

struct PhysicalSkyPushConstants
{
    float4 columns[4]; // of the terrain shadow map's view-projection matrix
};
[[vk::push_constant]] ConstantBuffer<PhysicalSkyPushConstants> gPushConstants;

struct SkyLuts : IAtmosphereLuts
{
    float4 SampleTransmittance(float2 uv) { return gBindless.sky_transmittance.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], uv, 0); }
    float4 SampleScattering(float3 uvw) { return gBindless.sky_scattering.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], uvw, 0); }
    float4 SampleIrradiance(float2 uv) { return gBindless.sky_irradiance.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], uv, 0); }
};

float4 sample_clouds(float3 uvw) { return gBindless.sky_clouds.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], uvw, 0); }

struct SunInfo {
    float3 direction;
    float3 color;
    float intensity;
};

//
// Clouds
//

static const float PI = 3.141592;

static const float CLOUD_START = 2.0;	// A height over the Earth surface, where the cloud layer starts, in km
static const float CLOUD_HEIGHT = 1.4;	// The cloud layer thickness, in km

static const float3 TERRAIN_CAMERA_POS = float3(2.5f,-2.9f,1.95f);

/*
returns distance to sphere intersection, where:
	origin - intersecting ray origin point
	dir - intersecting ray direction, normalized
    spherePos - center of the sphere
    sphereRad - sphere radius
*/
float intersectSphere(float3 origin, float3 dir, float3 spherePos, float sphereRad) 
{
    float3 oc = origin - spherePos;
    float b = 2.0 * dot(dir, oc);
    float c = dot(oc, oc) - sphereRad*sphereRad;
    float disc = b * b - 4.0 * c;
    if (disc < 0.0)
        return -1.0;    
    float q = (-b + ((b < 0.0) ? -sqrt(disc) : sqrt(disc))) / 2.0;
    float t0 = q;
    float t1 = c / q;
    if (t0 > t1) 
	{
        float temp = t0;
        t0 = t1;
        t1 = temp;
    }
    if (t1 < 0.0)
        return -1.0;
    return (t0 < 0.0) ? t1 : t0;
}


/*
Mie phase function
*/
float HenyeyGreenstein(float mu, float inG) {
    return (1.-inG * inG)/(pow(1.+inG*inG - 2.0 * inG*mu, 1.5)*4.0* PI);
}



#define CLOUDS_FINE_COUNT 128
#define CLOUDS_SKY_SUN_COUNT 8
#define CLOUD_DENSITY_THRESHOLD 0.67

#define EXTINCTION_FACTOR 10.55
#define SCATTERING_FACTOR 100.0
#define FINE_RAY_LENGTH (CLOUD_HEIGHT / CLOUDS_FINE_COUNT)
#define SUN_RAY_LENGTH (CLOUD_HEIGHT / (CLOUDS_SKY_SUN_COUNT * 4))

/* 
    Combine 3D cloud texture layers to get the cloud density at the given point
*/
float GetDensity(float3 step,float raylen, float current_ray)
{
    float w = current_ray / raylen;
    float3 uvw1 = float3(step.xy * 0.02, w);
    float3 uvw2 = float3(step.xy * 0.2, w);

    float4 cloud1 = sample_clouds(uvw1);
    float4 cloud2 = sample_clouds(uvw2);

    return cloud1.r + (cloud2.g - 0.5) * 0.1;
    //return cloud1.r;
}
/*
    Calculates transmittance to the given direction from the given point
*/
float ComputeSunTransmittanceAtPos(float3 camera, float3 view_dir, float raylen, float current_ray, float raypart, int stepCount)
{
    float3 step = camera;
    float3 delta = view_dir * raypart;
    float cray = current_ray;
    float Transmittance = 1.0f;
    for (int i=0; i<stepCount; i++)
    {
        float Density = GetDensity(step, raylen, cray);
        Density = max(0, Density - CLOUD_DENSITY_THRESHOLD) / (1.0f - CLOUD_DENSITY_THRESHOLD);
        if (Density > 0.01)
        {
            Transmittance *= exp(-global_ubo.sky_transmittance * raypart * Density);
        }
        cray += raypart;
        step += delta;
        if (cray > raylen)
            break;
    }
    return clamp(Transmittance, 0, 1);
}

/*
    Raymarches from the camera point in the view_dir direction to the raylen distance
*/
float4 FineRaymarching(float3 camera, float3 view_dir, float raylen, float current_ray, float raypart, int stepCount, out float3 spoint)
{
    float3 step = camera;
    float cray = current_ray;
    float3 delta = view_dir * raypart;
    
    // Just getting the transmittance from the sun to the point
    float3 sun_transmittance;
    float3 radiance = GetSkyRadiance(gSkyParams[0], SkyLuts(), camera,  global_ubo.sun_direction_envmap, global_ubo.sun_direction_envmap, sun_transmittance);
    float3 sun_direct_radiance = sun_transmittance;
    
    float3 sky_irradiance = GetSkyIrradiance(gSkyParams[0], SkyLuts(), camera, float3(0,0,0), global_ubo.sun_direction_envmap);
    
    float PhaseFunc = HenyeyGreenstein(dot(global_ubo.sun_direction_envmap, view_dir), global_ubo.sky_phase_g);
    float AmbientPhaseFunc = HenyeyGreenstein(dot(global_ubo.sun_direction_envmap, view_dir), global_ubo.sky_amb_phase_g);
    float Transmittance = 1.0f;
    float3 Scattering = float3(0);

    spoint = float3(0,0,0);

    for (int i=0; i<stepCount; i++)
    {
        float Density = GetDensity(step, raylen, cray);
        
        Density = max(0, Density - CLOUD_DENSITY_THRESHOLD) / (1.0f - CLOUD_DENSITY_THRESHOLD);

        if (Density > 0.01)
        {
            if (spoint.x == 0 && spoint.y == 0 && spoint.z == 0)
            {
                spoint = step;
            }
            Transmittance *= exp(-global_ubo.sky_transmittance * raypart * Density);
            
            float SunTransmittance = ComputeSunTransmittanceAtPos(step, global_ubo.sun_direction_envmap, raylen, cray, SUN_RAY_LENGTH, CLOUDS_SKY_SUN_COUNT);

            float3 S = global_ubo.sky_scattering * raypart * (PhaseFunc * sun_direct_radiance * SunTransmittance + AmbientPhaseFunc * sky_irradiance);
            Scattering += S * Transmittance;
        }
        
        cray += raypart;
        step += delta;
        if (cray > raylen)
            break;
    }

    return float4(Scattering, Transmittance);
}

float4 RaymarchClouds(float3 camera, float3 view_dir, float distToAtmStart, float distToAtmEnd, out float3 spoint)
{
    float current_ray = 0;
    float raylen = distToAtmEnd - distToAtmStart;

    return FineRaymarching(camera + distToAtmStart * view_dir, view_dir, raylen, current_ray, raylen / CLOUDS_FINE_COUNT, CLOUDS_FINE_COUNT, spoint);
}

static const int ArraySize5x5 = 25;
static const float2 Kernel5x5[ArraySize5x5] =
{
    { -2, 2 },
    { -1, 2 },
    { 0, 2 },
    { 1, 2 },
    { 2, 2 },
    { -2, 1 },
    { -1, 1 },
    { 0, 1 },
    { 1, 1 },
    { 2, 1 },
    { -2, 0 },
    { -1, 0 },
    { 0, 0 },
    { 1, 0 },
    { 2, 0 },
    { -2, -1 },
    { -1, -1 },
    { 0, -1 },
    { 1, -1 },
    { 2, -1 },
    { -2, -2 },
    { -1, -2 },
    { 0, -2 },
    { 1, -2 },
    { 2, -2 },
};

float SamplePCF(float2 uv, float z)
{
    float2 iPos = uv * 2048 - 0.5;
    float2 fracPos = frac(iPos);

    // add an offset to make sure gather4 fetches the correct texels
    const float2 snapOffset = 1.0f / (float2(2048, 2048) * 512.0f);

    float4 values = gBindless.terrain_shadowmap.GatherRed(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], uv - snapOffset);

    float4 references = float4(z);

    float4 tested = step(references, values);

    return clamp(lerp(
        lerp(tested.w, tested.z, fracPos.x),
        lerp(tested.x, tested.y, fracPos.x),
        fracPos.y
    ), 0.0f, 1.0f);
}

float IsPointInShadow(float3 WorldPos)
{
    float4 ClipPos =  gPushConstants.columns[0] * WorldPos.x + gPushConstants.columns[1] * WorldPos.y
        + gPushConstants.columns[2] * WorldPos.z + gPushConstants.columns[3];
    ClipPos.xyz /= ClipPos.w;

    float2 uv =  ClipPos.xy * float2(0.5, -0.5) + float2(0.5, 0.5);

    float Shadow = 0;
    for (int i = 0; i < ArraySize5x5; i++)
    {
        Shadow += SamplePCF(Kernel5x5[i] / 2048.0f + uv, ClipPos.z);
    }
    Shadow /= float(ArraySize5x5);

    return Shadow;
}


[shader("compute")]
[numthreads(16, 16, 1)]
void physicalSky(uint3 dispatchID : SV_DispatchThreadID)
{
 
    const int res = 1024;
    const int hres = res / 2;

    float4 out_color = float4(0,0,0,1);

    int3 ipos = int3(dispatchID);

    if(any(ipos >= int3(res, res, 6)))
        return;
    
    float3 fpos = float3(ipos.x-hres+0.5, ipos.y-hres+0.5, ipos.z);

    float3 eyeVec;
         if (ipos.z==0) { eyeVec = float3(  hres,  fpos.y, -fpos.x); out_color = float4(1.0, 0.0, 0.0, 1); }
    else if (ipos.z==1) { eyeVec = float3( -hres,  fpos.y,  fpos.x); out_color = float4(0.2, 0.0, 0.0, 1); }
    else if (ipos.z==2) { eyeVec = float3( fpos.x,  -hres,  fpos.y); out_color = float4(0.0, 1.0, 0.0, 1); }
    else if (ipos.z==3) { eyeVec = float3( fpos.x,   hres, -fpos.y); out_color = float4(0.0, 0.2, 0.0, 1); }
    else if (ipos.z==4) { eyeVec = float3( fpos.x, fpos.y,    hres); out_color = float4(0.0, 0.0, 1.0, 1); }
    else if (ipos.z==5) { eyeVec = float3(-fpos.x, fpos.y,   -hres); out_color = float4(0.0, 0.0, 0.2, 1); }

    eyeVec = normalize(eyeVec);
    eyeVec = float3(eyeVec.x, eyeVec.z, -eyeVec.y);

    SunInfo sun;
    sun.direction = normalize(global_ubo.sun_direction_envmap);
    sun.color     = global_ubo.sun_color;
    sun.intensity = 1.0f;
    
    // Data needed from terrain raymarcher
    float4 TerrainAlbedo = float4(0,0,0,0);
    float3 TerrainWorldPos = float3(0,0,0);
    float3 TerrainNormal = float3(0,0,0);
    float AO = 1.0f;
    float TerrainInShadow = 1.0f;
    float SkyGodrayShadowLength = 0;

    if (drawMountains(global_ubo.physical_sky_flags)) 
	{
		 float3 view = float3(eyeVec.x, eyeVec.z, eyeVec.y);
		 TerrainAlbedo.xyz = gBindless.terrain_albedo.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], view, 0).zyx;
         TerrainAlbedo.xyz = TerrainAlbedo.xyz * TerrainAlbedo.xyz;
		 float TerrainDepth = gBindless.terrain_depth.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], view, 0).x;
         float4 norm_data = gBindless.terrain_normals.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], view, 0).zyxw;
		 TerrainNormal = normalize(norm_data.xyz  * float3(2,-2,2) + float3(-1,1,-1));
         AO = norm_data.w * norm_data.w * norm_data.w;
		 TerrainWorldPos = eyeVec * TerrainDepth;
            
         TerrainInShadow = IsPointInShadow(TerrainWorldPos + TERRAIN_CAMERA_POS);
    } else {
        TerrainNormal = float3(0,1,0);
         TerrainAlbedo = float4(global_ubo.physical_sky_ground_radiance, 1-smoothstep(-0.001, 0.001, eyeVec.z));
    }
    
    // sky

    bool is_direct_sunlight = false;
    
    const float TerrainSizeMultiplier = 0.0;
    if (TerrainWorldPos.x == 0 && TerrainWorldPos.y == 0 && TerrainWorldPos.z == 0)
    {
        float3 camera = float3(0,0,6360.1);
        float3 sun_transmittance = float3(0,0,0);

        float3 radiance = GetSkyRadiance(gSkyParams[0], SkyLuts(), camera, eyeVec.xyz, sun.direction, sun_transmittance);
        float3 sun_direct_radiance = sun_transmittance;

        sun_direct_radiance /= global_ubo.sun_solid_angle;
        sun_direct_radiance *= pow(clamp((dot(eyeVec, sun.direction) - global_ubo.sun_cos_half_angle) * 1000 + 0.875, 0, 1), 10);
        
        radiance += sun_direct_radiance;

        float CloudsVisible = dot(normalize(camera), eyeVec);
        if (CloudsVisible > -0.02 && drawClouds(global_ubo.physical_sky_flags)) 
        {
            const float ATM_START = 6360.1+CLOUD_START;
            const float ATM_END = ATM_START+CLOUD_HEIGHT;

            float distToAtmStart = intersectSphere(camera, eyeVec, float3(0.0, 0.0, 0.0), ATM_START);
            float distToAtmEnd = intersectSphere(camera, eyeVec, float3(0.0, 0.0, 0.0), ATM_END);

            float3 spoint = float3(0);
            float4 color = RaymarchClouds(camera, eyeVec, distToAtmStart, distToAtmEnd, spoint);
            
            float3 ground_transmittance = float3(0,0,0);
            float3 radiance_to_point = GetSkyRadianceToPoint(gSkyParams[0], SkyLuts(), camera, spoint, sun.direction, ground_transmittance);
            color.xyz = color.xyz * ground_transmittance + radiance_to_point;

            radiance = lerp(color.xyz,radiance, color.w);
        }

        radiance *= global_ubo.sun_color;

        if(luminance(sun_direct_radiance) > 0)
        {
            float pixel_solid_angle = 1.0 / float(hres * hres);
            float2 frac_pos = fpos.xy / hres;
            pixel_solid_angle /= sqrt((1 + frac_pos.x * frac_pos.x) * (1 + frac_pos.y * frac_pos.y));

            InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SUN + 0], int(radiance.r * pixel_solid_angle * SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
            InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SUN + 1], int(radiance.g * pixel_solid_angle * SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
            InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SUN + 2], int(radiance.b * pixel_solid_angle * SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));

            is_direct_sunlight = true;
        }

        out_color = float4(radiance, 1);
    }
    else
    {
        float3 earth_offset = float3(0, 0, 6360.0f) + TERRAIN_CAMERA_POS;
        float3 camera = earth_offset;
        float3 spoint = camera + TerrainWorldPos;
        float3 sun_transmittance = float3(0,0,0);

        // compute sun_transmittance
        GetSkyRadiance(gSkyParams[0], SkyLuts(), spoint, sun.direction, sun.direction, sun_transmittance);

        float3 normal = float3(0,0,0);
        float3 sky_irradiance = GetSkyIrradiance(gSkyParams[0], SkyLuts(), spoint, normal, sun.direction);
        
        float3 sun_direct_irradiance = sun_transmittance;

        float3 ground_radiance = TerrainAlbedo.xyz * (max(0, dot(sun.direction, TerrainNormal)) * sun_direct_irradiance * TerrainInShadow + sky_irradiance * AO) / PI;
        
        float3 ground_transmittance = float3(0,0,0);
        float3 radiance_to_point = GetSkyRadianceToPoint(gSkyParams[0], SkyLuts(), camera, spoint, sun.direction, ground_transmittance);
        ground_radiance = ground_radiance * ground_transmittance + radiance_to_point * 0.5;

        ground_radiance *= global_ubo.sun_color;

        out_color = float4(ground_radiance,1);
    }

    if(!is_direct_sunlight && (ipos.x & 31) == 15 && (ipos.y & 31) == 15)
    {
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 0], int(out_color.r * SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 1], int(out_color.g * SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 2], int(out_color.b * SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE));
        InterlockedAdd(gSunColor[SUN_COLOR_ACCUM_SKY + 3], 1);
    }

    gPhysicalSkyOut.Store(ipos, out_color);
}
