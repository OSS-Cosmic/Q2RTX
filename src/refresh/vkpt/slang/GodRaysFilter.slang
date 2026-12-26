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
// This shader applies a bilateral spatial filter to the volumetric lighting 
// effects computed previously by the `godRays` shader and interpolates
// those half-resolution effects to full screen resolution. 
// In the end, it also blends the effects on top of the color buffer.
// ========================================================================== //


import Q2Scene;
#include "../shader/constants.h"
#include "Q2SceneNames.h"
#include "Lib/Utils.h"
#include "Lib/Sky.h"

[shader("compute")]
[numthreads(16, 16, 1)]
void godRaysFilter(uint3 dispatchID : SV_DispatchThreadID)
{
	if (any(int2(dispatchID.xy) >= int2(global_ubo.current_gpu_slice_width, global_ubo.height)))
		return;

	int2 i_position = int2(dispatchID.xy);
	float4 result = float4(0.0);
	float4 fallbackResult = float4(0.0);
	float weightSum = 0;
	float referenceViewDepth = TEX_PT_VIEW_DEPTH_A.Load(int3(i_position.xy, 0)).r;
	int2 lowResOrigin = int2(i_position.xy) >> 1;

	int field_left = 0;
	int field_right = global_ubo.width / 2;
	if(i_position.x >= field_right)
	{
		field_left = field_right;
		field_right = global_ubo.width;
	}

	for (int dy = -2; dy <= 2; dy++)
	{
		for (int dx = -2; dx <= 2; dx++)
		{
			int2 lowResPos = lowResOrigin + int2(dx, dy);
			int2 highResPos = lowResPos * 2 + GetRotatedGridOffset(lowResPos);

			if (highResPos.x < field_left || highResPos.x >= field_right || highResPos.y >= global_ubo.height)
				continue;

			float4 color = TEX_ASVGF_COLOR.Load(int3(lowResPos, 0));
			float viewDepth = TEX_PT_VIEW_DEPTH_A.Load(int3(highResPos, 0)).r;

			float weight = clamp(1 - 10 * abs(viewDepth - referenceViewDepth) / abs(referenceViewDepth), 0, 1);
			weight *= clamp(5 - length(float2(highResPos - i_position)), 0, 1);

			result.rgba += color.rgba * weight;
			fallbackResult.rgba += color.rgba;
			weightSum += weight;
		}
	}

	if (weightSum > 0)
	{
		// We found some relevant low-res pixels
		result.rgba = result.rgba / weightSum;
	}
	else
	{
		// No relevant low-res pixels found - use non-bilateral spatial blur
		result.rgba = fallbackResult.rgba / 16.0;
	}

	float4 originalColor = TEX_PT_TRANSPARENT.Load(int3(dispatchID.xy, 0));

	// Additive blending - the correct way would be to use alpha blending,
	// but we don't really want to darken the entire map where there is no sun.
	// Darkening would happen because our volumetric lighting effect does not
	// consider any light sources but the sun, nor it considers indirect 
	// illumination, but the extinction (out-scatter) of light along the view ray 
	// is still calculated.
	float3 composition = originalColor.rgb + result.rgb;
	
	IMG_PT_TRANSPARENT.Store(int2(dispatchID.xy), float4(composition.rgb, originalColor.a));
}
