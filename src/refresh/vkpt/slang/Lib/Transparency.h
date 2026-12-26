/*
Copyright (C) 2018 Christoph Schied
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
// shader/path_tracer_transparency.glsl. All of it is arithmetic on the effects
// payload, so all of it is here.
//
// Include after `import Q2Scene;`.
#include "Utils.h"

// The effects payload of shader/path_tracer.h, in its ray-query form (without
// the rayTmax that the ray-pipeline form carries after fog2). Declared here
// because path_tracer.h has no Slang branch.
struct RayPayloadEffects
{
    uint2 transparency; // half4x16
    uint distances;     // half2x16 - min and max
    uint4 fog1;         // half8x16: .xy = color.rgba; .z = t_min, t_max; .w = density: a and b for (a*t + b)
    uint4 fog2;         // same as fog1 but for a fog volume further away
};

float4 evaluate_fog(uint4 fog, float t1, float t2)
{
    float2 fog_bounds = unpackHalf2x16(fog.z);
    float2 fog_density = unpackHalf2x16(fog.w) / 65536.0f; // same scale as in find_fog_volume(...)
    float3 fog_color = unpackHalf4x16(fog.xy).rgb;

    t1 = max(t1, fog_bounds.x);
    t2 = min(t2, fog_bounds.y);

    if (t1 >= t2)
        return float4(0.0f);

    // solution to the diff equation: dL = -(at+b) dt,
    // where L is luminance and alpha is (1 - L_out / L_in),
    // a and b are the density function parameters
    float alpha = 1.0f - exp((t1 * t1 - t2 * t2) * fog_density.x + (t1 - t2) * fog_density.y);

    return float4(fog_color * alpha, alpha);
}

void blend_fogs(RayPayloadEffects rp, float t1, float t2, inout float4 accumulated_color)
{
    // Blend the further fog volume first...
    if (rp.fog2.w != 0u) // test the density for being nonzero
    {
        float4 fog_color = evaluate_fog(rp.fog2, t1, t2);
        accumulated_color = alpha_blend_premultiplied(fog_color, accumulated_color);
    }

    // ...Then blend the closer volume.
    if (rp.fog1.w != 0u)
    {
        float4 fog_color = evaluate_fog(rp.fog1, t1, t2);
        accumulated_color = alpha_blend_premultiplied(fog_color, accumulated_color);
    }
}

void update_payload_transparency(inout RayPayloadEffects rp, float4 color, float hitT)
{
    float4 accumulated_color = unpackHalf4x16(rp.transparency);
    float2 distances = unpackHalf2x16(rp.distances);

    if (hitT < distances.x || distances.x == 0.0f)
    {
        if (distances.x > 0.0f)
        {
            blend_fogs(rp, hitT, distances.x, accumulated_color);
        }
        accumulated_color = alpha_blend_premultiplied(color, accumulated_color);
        distances.x = hitT;
    }
    else
    {
        if (hitT > distances.y && distances.y > 0.0f)
        {
            blend_fogs(rp, distances.y, hitT, accumulated_color);
        }
        accumulated_color = alpha_blend_premultiplied(accumulated_color, color);
    }

    distances.y = max(distances.y, hitT);

    rp.transparency = packHalf4x16(accumulated_color);
    rp.distances = packHalf2x16(distances);
}

float4 get_payload_transparency(RayPayloadEffects rp)
{
    return unpackHalf4x16(rp.transparency);
}

float4 get_payload_transparency_with_fog(RayPayloadEffects rp, float t_max)
{
    float2 distances = unpackHalf2x16(rp.distances);

    float4 accumulator = float4(0.0f);
    float current_dist = t_max;

    if (distances.y > 0.0f)
    {
        blend_fogs(rp, distances.y, t_max, accumulator);

        float4 ray_transparency = unpackHalf4x16(rp.transparency);
        accumulator = alpha_blend_premultiplied(ray_transparency, accumulator);

        current_dist = distances.x;
    }

    blend_fogs(rp, 0.0f, current_dist, accumulator);

    return accumulator;
}
