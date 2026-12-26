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

// ========================================================================== //
// This shader computes volumetric lighting ("god rays") effects for a given 
// frame by marching rays through a shadow map. Volumetric lighting is computed
// in half resolution for performance, and then filtered to remove some noise
// that is used in the tracing pass to remove banding.
// ========================================================================== //


import Q2Scene;
#include "../shader/constants.h"
#include "Q2SceneNames.h"
#include "Lib/Utils.h"
#include "Lib/Sky.h"
#include "Lib/Water.h"

// The sun's shadow map (shadow_map.c): layer 0 has the opaque surfaces, layer 1
// the transparent ones.
[[vk::binding(0, Q2_SET_PASS)]] Texture2DArray<float> gShadowMap;

// The intermediate, half-resolution result is kept in IMG_ASVGF_COLOR.
struct GodRaysPushConstants
{
	uint pass_index;
};
[[vk::push_constant]] ConstantBuffer<GodRaysPushConstants> gPushConstants;

// The smallest of the four texels around `uv`; outside of the map nothing casts
// a shadow. Not a sampler with a minimum reduction, which Metal does not have.
float shadow_map_depth(float2 uv, int layer)
{
	int2 base = int2(floor(uv * float(SHADOWMAP_SIZE) - 0.5));
	float depth = 1;
	for (int i = 0; i < 4; i++)
	{
		int2 texel = base + int2(i & 1, i >> 1);
		if (all(texel >= 0) && all(texel < SHADOWMAP_SIZE))
			depth = min(depth, gShadowMap.Load(int4(texel, layer, 0)));
	}
	return depth;
}

float GetShadow(float3 worldPos, out float distanceToWater)
{
	float4 uvzShadow = mul(global_ubo.shadow_map_VP, float4(worldPos, 1));
	uvzShadow.x = uvzShadow.x * 0.5 + 0.5;
	uvzShadow.y = 0.5 - 0.5 * uvzShadow.y;

	float depthOpaque = shadow_map_depth(uvzShadow.xy, 0);
	float depthWater = shadow_map_depth(uvzShadow.xy, 1);

	distanceToWater = max(0, uvzShadow.z - depthWater) * global_ubo.shadow_map_depth_scale;

	return depthOpaque > uvzShadow.z ? 1 : 0;
}

float rand(int2 pos)
{
    int texnum = global_ubo.current_frame_idx & (NUM_BLUE_NOISE_TEX - 1);
    int2 texpos = pos & int2(BLUE_NOISE_RES - 1);
    float noise = TEX_BLUE_NOISE.Load(int4(texpos, texnum, 0)).r;
    return noise;
}

static const float PI = 3.1415926535;

#define NORMALIZE_PHASE_FUNCTIONS 1

float ScatterPhase_HenyeyGreenstein(float cosa, float g)
{
#if NORMALIZE_PHASE_FUNCTIONS
	// "normalized" Henyey-Greenstein
	float g_sqr = g * g;
	float num = (1 - abs(g));
	float denom = sqrt(max(1 - 2 * g*cosa + g_sqr, 0));
	float frac = num / denom;
	float scale = g_sqr + (1 - g_sqr) / (4 * PI);
	return scale * (frac*frac*frac);
#else
	// Classic Henyey-Greenstein
	float k1 = (1.f - g * g);
	float k2 = (1.f + g * g - 2.f*g*cosa);
	return (1.f / (4.f*PI)) * k1 / pow(abs(k2), 1.5f);
#endif
}

float vmin(float3 v) { return min(v.x, min(v.y, v.z)); }
float vmax(float3 v) { return max(v.x, max(v.y, v.z)); }

bool IntersectRayBox(float3 origin, float3 direction, float3 mins, float3 maxs, out float tIn, out float tOut)
{
	float3 t1 = (mins - origin) / direction;
	float3 t2 = (maxs - origin) / direction;
	tIn = vmax(min(t1, t2));
	tOut = vmin(max(t1, t2));

	return tIn < tOut && tOut > 0;
}

float getDensity(float3 p)
{
	// function that is 1.0 within the world box, and trails off to 0 by 25% of world size outside the box
	float3 bounds = clamp(3.0 - 2.0 * abs((p - global_ubo.world_center.xyz) * global_ubo.world_half_size_inv.xyz), float3(0), float3(1));

	return bounds.x * bounds.y * bounds.z;
}

float getStep(float t, float density)
{
	return max(1, lerp(20, 5, density));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void godRays(uint3 dispatchID : SV_DispatchThreadID)
{
	float3 sun_color = sun_color_ubo.sun_color;
	if(luminance(sun_color) == 0)
	{
		IMG_ASVGF_COLOR.Store(int2(dispatchID.xy), float4(0));
		return;
	}
		
	int2 pixelPos = int2(dispatchID.xy);
	int2 sourcePixelPos = pixelPos.xy * 2 + GetRotatedGridOffset(pixelPos.xy);

	if (sourcePixelPos.x >= global_ubo.width || sourcePixelPos.y >= global_ubo.height)
		return;

	if(gPushConstants.pass_index != 0)
	{
		float view_depth = TEX_PT_VIEW_DEPTH_A.Load(int3(sourcePixelPos.xy, 0)).x;
		if(view_depth >= 0)
		{
			return;
		}
	}

	float4 position_material = TEX_PT_SHADING_POSITION.Load(int3(sourcePixelPos.xy, 0));
	float3 surface_pos = position_material.xyz;
	uint material_id = asuint(position_material.w);
	int medium = int((material_id & MATERIAL_LIGHT_STYLE_MASK) >> MATERIAL_LIGHT_STYLE_SHIFT);

	float3 direction = TEX_PT_VIEW_DIRECTION.Load(int3(sourcePixelPos.xy, 0)).xyz;

	float4 throughput_distance = TEX_PT_GODRAYS_THROUGHPUT_DIST.Load(int3(sourcePixelPos.xy, 0));
	float distance = throughput_distance.w;

	float3 original_pos = surface_pos - direction * distance;
	
	float cosa = dot(direction, global_ubo.sun_direction);
	float eccentricity = global_ubo.god_rays_eccentricity;
	if(medium != MEDIUM_NONE)
		eccentricity = 0.5;
	float phase = ScatterPhase_HenyeyGreenstein(cosa, eccentricity);

	float offset = 0;

	float tIn, tOut;
	if (IntersectRayBox(
		original_pos,
		direction,
		global_ubo.world_center.xyz - global_ubo.world_size.xyz * 0.75, // matches the 'bounds' function in getDensity(...)
		global_ubo.world_center.xyz + global_ubo.world_size.xyz * 0.75,
		tIn, tOut))
	{	
		if (tIn > distance)
		{
			IMG_ASVGF_COLOR.Store(int2(dispatchID.xy), float4(0));
			return;
		}

		offset = max(tIn, offset);
		distance = min(tOut, distance);
	}
	else
	{
		IMG_ASVGF_COLOR.Store(int2(dispatchID.xy), float4(0));
		return;
	}

	float3 currentPos = original_pos + direction * offset;
	float density = getDensity(currentPos);

	float3 extinction_factors = (medium == MEDIUM_NONE) ? float3(0.0001) : get_extinction_factors(medium, global_ubo.pt_water_density);

	float3 throughput = throughput_distance.xyz;
	float3 inscatter = float3(0);

	offset += getStep(offset, density) * (rand(pixelPos.xy) - 1);

	while(true)
	{
		float density = getDensity(currentPos);
		float stepLength = getStep(offset, density);

		offset += stepLength;

		if (offset >= distance)
			break;

		currentPos = original_pos + direction * offset;

		const float3 shadowBias = -global_ubo.sun_direction * 20;
		float distanceToWater;
		float shadow = GetShadow(currentPos + shadowBias, distanceToWater);

		float3 differentialInscatter = (shadow * phase * stepLength * density) * throughput;
		if(medium != MEDIUM_NONE)
		{
			differentialInscatter *= exp(-extinction_factors * distanceToWater);
		}

		inscatter += differentialInscatter;
		throughput *= exp(-(stepLength * density) * extinction_factors);
	}

	float3 inscatterColor = inscatter * sun_color_ubo.sun_color * global_ubo.god_rays_intensity * 0.0001;

	if(medium != MEDIUM_NONE)
		inscatterColor *= global_ubo.pt_water_density * 30;
	
	float4 prevColor;

	if(gPushConstants.pass_index != 0)
		prevColor = TEX_ASVGF_COLOR.Load(int3(dispatchID.xy, 0));
	else
		prevColor = float4(0);

	float4 outputColor = float4(inscatterColor + prevColor.rgb, 1);

	IMG_ASVGF_COLOR.Store(int2(dispatchID.xy), outputColor);
}
