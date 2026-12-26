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
// shader/water.glsl, binding-free.
//
// get_water_normal samples global_ubo.water_normal_texture three times. It is
// split around the samples; the binding layer does, with `time` =
// global_ubo.time:
//
//   float2 uv[3];
//   WaterNormalFrame frame = get_water_normal_uvs(material_id, geo_normal, tangent, position, time, uv);
//   float3 a = global_textureLod(global_ubo.water_normal_texture, uv[0], 0).xyz;   // b, c likewise
//   float3 n = get_water_normal_from_samples(frame, a, b, c, local_space);
//
// Include after `import Q2Scene;` (construct_ONB_frisvad comes from there).
// Matrices: the basis is kept as two vectors (tangent, bitangent) and the
// normal; GLSL `basis * n` is written out as a sum, so no convention applies.
#include "../../shader/constants.h"

// The surface's frame, carried from the texture coordinates to the result.
struct WaterNormalFrame
{
    float3 geo_normal;          // as given, signed
    float3 unsigned_geo_normal; // GLSL basis[1]
    float3 tangent;             // GLSL basis[0]
    float3 bitangent;           // GLSL basis[2]
};

WaterNormalFrame get_water_normal_uvs(uint material_id, float3 geo_normal, float3 tangent, float3 position,
                                      float time, out float2 uv[3])
{
    // Add flow
    if ((material_id & MATERIAL_FLAG_FLOWING) != 0u)
    {
        position -= tangent * time * 32.0f;
    }

    // Remove the sign from the normal to make water simulation uniform,
    // regardless of which side we're looking at the surface from.
    // This is necessary to have caustics motion match the waves.
    WaterNormalFrame frame;
    frame.geo_normal = geo_normal;
    frame.unsigned_geo_normal = abs(geo_normal);

    // Construct a basis around the normal, get object-local 2D position.
    construct_ONB_frisvad(frame.unsigned_geo_normal, frame.tangent, frame.bitangent);
    float2 p = float2(dot(position, frame.tangent), dot(position, frame.bitangent));

    const float speed = 2.5f;

    uv[0] = p.xy * 0.006f + time * float2(0.01f, 0.02f) * speed;
    uv[1] = p.xy * 0.003f + time * float2(0.013f, 0.014f) * speed;
    uv[2] = p.xy * 0.0061f + time * float2(-0.01f, -0.02f) * speed;
    return frame;
}

// a, b, c: the .xyz of the water normal texture at uv[0], uv[1], uv[2].
float3 get_water_normal_from_samples(WaterNormalFrame frame, float3 a, float3 b, float3 c, bool local_space)
{
    a.xy = a.xy * 2.0f - float2(1.0f);
    a.xy *= 0.3f;

    b.xy = b.xy * 2.0f - float2(1.0f);
    b.xy *= 0.5f;

    c.xy = c.xy * 2.0f - float2(1.0f);
    c.xy *= 0.3f;

    float3 n = normalize(a + b + c).xzy;

    if (local_space)
        return n;

    // Back into world space (GLSL: basis * n)
    n = frame.tangent * n.x + frame.unsigned_geo_normal * n.y + frame.bitangent * n.z;

    // Restore the sign
    if (frame.geo_normal.x < 0.0f) n.x = -n.x;
    if (frame.geo_normal.y < 0.0f) n.y = -n.y;
    if (frame.geo_normal.z < 0.0f) n.z = -n.z;

    return n;
}

// `pt_water_density`: global_ubo.pt_water_density.
float3 get_extinction_factors(int medium, float pt_water_density)
{
    float3 factors = float3(0.0f);
    if (medium == MEDIUM_WATER)
        factors = float3(0.035f, 0.013f, 0.012f);
    else if (medium == MEDIUM_SLIME)
        factors = float3(0.200f, 0.010f, 0.050f);
    else if (medium == MEDIUM_LAVA)
        factors = float3(0.001f, 0.100f, 0.300f);

    return factors * pt_water_density;
}

float3 extinction(int medium, float dist, float pt_water_density)
{
    float3 factors = get_extinction_factors(medium, pt_water_density);

    return exp(-factors * dist);
}
