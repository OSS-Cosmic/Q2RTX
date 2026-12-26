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
// The environment shaders (physicalSky and physicalSkySpace)
// compute average visible sun color and average environment color using fixed
// point integer atomics in a buffer.
// This shader takes the accumulation results and converts them into
// easy-to-read float values in the same buffer, which is later bound to
// other shaders (sun_color_ubo).
// ========================================================================== //


import Q2Scene;
#include "../shader/constants.h"
#include "Q2SceneNames.h"
#include "Lib/Utils.h"

[[vk::binding(0, Q2_SET_PASS)]] RWStructuredBuffer<SunColorBuffer> gSunColor;

[shader("compute")]
[numthreads(1, 1, 1)]
void skyBufferResolve()
{
    float3 sun_color = float3(gSunColor[0].accum_sun_color) / SUN_COLOR_ACCUMULATOR_FIXED_POINT_SCALE;
    sun_color *= global_ubo.pt_env_scale;

    gSunColor[0].sun_color = sun_color;
    gSunColor[0].sun_luminance = luminance(sun_color);

    int4 accum_sky_color = gSunColor[0].accum_sky_color;
    float3 sky_color = float3(0);
    if (accum_sky_color.a > 0)
    {
        sky_color = float3(accum_sky_color.rgb) / SKY_COLOR_ACCUMULATOR_FIXED_POINT_SCALE / float(accum_sky_color.a);
        sky_color *= global_ubo.pt_env_scale;
    }

    gSunColor[0].sky_color = sky_color;
    gSunColor[0].sky_luminance = luminance(sky_color);
}
