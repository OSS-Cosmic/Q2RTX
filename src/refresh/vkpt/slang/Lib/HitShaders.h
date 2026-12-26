/*
Copyright (C) 2020-2021, NVIDIA CORPORATION. All rights reserved.
Copyright (C) 2021 Frank Richter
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
// The arithmetic of shader/path_tracer_hit_shaders.h: particles, beams,
// sprites and explosions, binding-free. Each function takes what the GLSL
// fetches (a texel of particle_color_buffer, beam_color_buffer,
// sprite_texure_buffer or beam_info_buffer, a texture sample, a global_ubo
// field) as an argument, so that the binding layer fetches and calls:
//
//   particle   color = particle_color_buffer[pt_particle_index(primitiveID)]
//              pt_logic_particle(bary, color, pt_particle_softness, prev_adapted_luminance, pt_particle_brightness)
//   beam       BeamInfo beam = unpack_beam_info(beam_info_buffer[i*3], [i*3+1], [i*3+2])
//              pt_logic_beam_intersection(beam, origin, direction, tmin, tmax, fade_and_thickness, t)
//              noise = TEX_BLUE_NOISE.Load(int4(pt_beam_noise_texel(launch_id, current_frame_idx), 0)).r
//              pt_logic_beam(beam_color_buffer[primitiveID], fade_and_thickness, hitT, maxT, pt_beam_softness, prev_adapted_luminance, noise)
//   sprite     info = sprite_texure_buffer[pt_sprite_index(primitiveID)]
//              color = global_textureLod(info.x, pt_sprite_uv(primitiveID, bary), 0)
//              pt_logic_sprite(color, asfloat(info.y), prev_adapted_luminance)
//   explosion  triangle = load_triangle(VERTEX_BUFFER_INSTANCED, primitiveID + instanceCustomIndex)
//              emission = global_textureLod(minfo.base_texture, tex_coord, 0), normal = interpolated normal
//              pt_logic_explosion(emission, triangle.material_id, normal, triangle.alpha, direction, pt_explosion_brightness, prev_adapted_luminance)
//
// Left to the binding layer whole: get_model_index_and_prim_offset (already in
// Q2Scene.slang), pt_logic_rchit (payload writes; its one computation is
// pt_pack_buffer_and_instance_idx below) and pt_logic_masked (fetches a
// triangle, a material and a texture; the test is `mask_value.x >= 0.5`).
//
// Include after `import Q2Scene;`.
// Matrices: the beam's world-to-beam transform is kept as its four GLSL
// columns and applied as a sum of columns, so no mul() and no convention.
#include "Utils.h"

// ---- pt_logic_rchit --------------------------------------------------------
// RayPayloadGeometry.buffer_and_instance_idx. GLSL shifts the signed
// model_index (which is -1 for the world); here the shift is done unsigned,
// which gives the same bits without shifting a negative int.
int pt_pack_buffer_and_instance_idx(uint instanceCustomIndex, int model_index)
{
    return (int(instanceCustomIndex) & 0xffff) | int(uint(model_index) << 16u);
}

// ---- Particles -------------------------------------------------------------
int pt_particle_index(int primitiveID) { return primitiveID / 2; }

// `color`: particle_color_buffer[pt_particle_index(primitiveID)].
float4 pt_logic_particle(float2 bary, float4 color, float pt_particle_softness, float prev_adapted_luminance,
                         float pt_particle_brightness)
{
    const float3 barycentric = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    const float2 uv = float2(0.0f, 0.0f) * barycentric.x + float2(1.0f, 0.0f) * barycentric.y + float2(1.0f, 1.0f) * barycentric.z;

    const float factor = pow(clamp(1.0f - length(float2(0.5f) - uv) * 2.0f, 0.0f, 1.0f), pt_particle_softness);

    if (factor > 0.0f)
    {
        color.a *= factor;
        color.rgb *= color.a;

        color.rgb *= prev_adapted_luminance * pt_particle_brightness;

        return color;
    }

    return float4(0.0f);
}

// ---- Beams -----------------------------------------------------------------
// The texel of TEX_BLUE_NOISE (x, y, layer) that pt_logic_beam reads.
// `launch_id`: rt_LaunchID.xy; `current_frame_idx`: global_ubo.current_frame_idx.
int3 pt_beam_noise_texel(int2 launch_id, int current_frame_idx)
{
    int texnum = current_frame_idx & (NUM_BLUE_NOISE_TEX - 1);
    int2 texpos = launch_id & int2(BLUE_NOISE_RES - 1);
    return int3(texpos, texnum);
}

// `color`: beam_color_buffer[primitiveID]; `noise`: the .r of the blue noise
// texel above.
float4 pt_logic_beam(float4 color, float2 beam_fade_and_thickness, float hitT, float maxT, float pt_beam_softness,
                     float prev_adapted_luminance, float noise)
{
    const float x = beam_fade_and_thickness.x;
    const float factor = pow(clamp(x, 0.0f, 1.0f), pt_beam_softness);

    if (factor > 0.0f)
    {
        color.a *= factor;
        color.rgb *= color.a;

        color.rgb *= prev_adapted_luminance * 20.0f;

        color.rgb *= noise * noise + 0.1f;

        float thickness = beam_fade_and_thickness.y;
        if (thickness > 0.0f)
        {
            float ratio = clamp((maxT - hitT) / thickness, 0.0f, 1.0f);
            color.rgba *= ratio;
        }

        return color;
    }

    return float4(0.0f);
}

// ---- Sprites ---------------------------------------------------------------
int pt_sprite_index(int primitiveID) { return primitiveID / 2; }

float2 pt_sprite_uv(int primitiveID, float2 bary)
{
    const float3 barycentric = float3(1.0f - bary.x - bary.y, bary.x, bary.y);

    float2 uv;
    if ((primitiveID & 1) == 0)
        uv = float2(0.0f, 1.0f) * barycentric.x + float2(0.0f, 0.0f) * barycentric.y + float2(1.0f, 0.0f) * barycentric.z;
    else
        uv = float2(1.0f, 0.0f) * barycentric.x + float2(1.0f, 1.0f) * barycentric.y + float2(0.0f, 1.0f) * barycentric.z;
    return uv;
}

// `color`: the sprite's texture at pt_sprite_uv; `alpha`: asfloat(info.y) of
// the sprite's texel in sprite_texure_buffer (info.x is the texture index).
float4 pt_logic_sprite(float4 color, float alpha, float prev_adapted_luminance)
{
    color.a *= alpha;
    float lum = luminance(color.rgb);
    if (lum > 0.0f)
    {
        float lum2 = pow(lum, 2.2f);
        color.rgb = color.rgb * (lum2 / lum) * color.a * alpha;

        color.rgb *= prev_adapted_luminance * 2000.0f;
    }

    return color;
}

// ---- Explosions ------------------------------------------------------------
// `emission`: the base texture at the hit; `normal`: the interpolated vertex
// normal (not normalized, as in GLSL); `alpha`: the triangle's alpha.
float4 pt_logic_explosion(float4 emission, uint material_id, float3 normal, float alpha, float3 worldRayDirection,
                          float pt_explosion_brightness, float prev_adapted_luminance)
{
    if ((material_id & MATERIAL_KIND_MASK) == MATERIAL_KIND_EXPLOSION)
    {
        emission.rgb = lerp(emission.rgb, get_explosion_color(normal, worldRayDirection.xyz), alpha);
        emission.rgb *= pt_explosion_brightness;
    }

    emission.a *= alpha;
    emission.rgb *= emission.a;

    emission.rgb *= prev_adapted_luminance * 500.0f;

    return emission;
}

// ---- Beam intersection -----------------------------------------------------
// Adapted from: http://www.pbr-book.org/3ed-2018/Utilities/Mathematical_Routines.html#SolvingQuadraticEquations
// `t` is zero when there is no solution (GLSL leaves it undefined).
bool solve_quadratic(float a, float b, float c, out float2 t)
{
    t = float2(0.0f);
    float discrim = b * b - 4.0f * a * c;
    if (discrim < 0.0f) return false;
    float q;
    if (b < 0.0f)
        q = -0.5f * (b - sqrt(discrim));
    else
        q = -0.5f * (b + sqrt(discrim));
    float t0 = q / a;
    float t1 = c / q;
    t = float2(min(t0, t1), max(t0, t1));
    return true;
}

bool hit_cylinder(float3 o, float3 d, float radius, out float2 t)
{
    // Adapted from: http://www.pbr-book.org/3ed-2018/Shapes/Cylinders.html#IntersectionTests
    float a = dot(d.xy, d.xy);
    float b = 2.0f * dot(d.xy, o.xy);
    float c = dot(o.xy, o.xy) - radius * radius;

    return solve_quadratic(a, b, c, t);
}

bool hit_sphere(float3 o, float3 d, float radius, out float2 t)
{
    // Adapted from: http://www.pbr-book.org/3ed-2018/Shapes/Spheres.html#IntersectionTests
    float a = dot(d, d);
    float b = 2.0f * dot(d, o);
    float c = dot(o, o) - radius * radius;

    return solve_quadratic(a, b, c, t);
}

// One beam of beam_info_buffer. The transform takes world space to "beam
// space" (really, object space), where the beam starts at the origin and
// points towards +Z.
struct BeamInfo
{
    float4 world_to_beam[4]; // the four COLUMNS of the GLSL mat4
    float beam_radius;
    float beam_length;
};

// info0, info1, info2: texels beam_index * 3, + 1, + 2 of beam_info_buffer.
BeamInfo unpack_beam_info(uint4 info0, uint4 info1, uint4 info2)
{
    BeamInfo beam;
    beam.world_to_beam[0] = unpackHalf4x16(info1.xy);
    beam.world_to_beam[1] = unpackHalf4x16(info1.zw);
    beam.world_to_beam[2] = unpackHalf4x16(info2.xy);
    beam.world_to_beam[3] = asfloat(info0);
    beam.beam_radius = asfloat(info2.z);
    beam.beam_length = asfloat(info2.w);
    return beam;
}

// GLSL `(world_to_beam * vec4(p, 1)).xyz`.
float3 beam_transform_point(BeamInfo beam, float3 p)
{
    return beam.world_to_beam[0].xyz * p.x + beam.world_to_beam[1].xyz * p.y + beam.world_to_beam[2].xyz * p.z +
           beam.world_to_beam[3].xyz;
}

// GLSL `(world_to_beam * vec4(v, 0)).xyz`.
float3 beam_transform_vector(BeamInfo beam, float3 v)
{
    return beam.world_to_beam[0].xyz * v.x + beam.world_to_beam[1].xyz * v.y + beam.world_to_beam[2].xyz * v.z;
}

bool pt_logic_beam_intersection(BeamInfo beam, float3 worldRayOrigin, float3 worldRayDirection, float rayTmin,
                                float rayTmax, out float2 beam_fade_and_thickness, out float tShapeHit)
{
    beam_fade_and_thickness = float2(0.0f);
    tShapeHit = 0.0f;

    const float beam_radius = beam.beam_radius;
    const float beam_length = beam.beam_length;

    // Ray origin, direction in "beam space"
    const float3 o = beam_transform_point(beam, worldRayOrigin);
    const float3 d = beam_transform_vector(beam, worldRayDirection);

    float2 t;
    if (!hit_cylinder(o, d, beam_radius, t))
        return false;

    // The intersection Z values (ie "height on beam")
    float2 hit_z = float2(o.z) + float2(d.z) * t;
    /* Check if we hit outside the cylinder bounds -
       if so, see if we hit the "end spheres",
       and update the hit location */
    bool2 hit_below_0 = hit_z < float2(0.0f);
    if (any(hit_below_0))
    {
        float2 t_sphere;
        if (!hit_sphere(o, d, beam_radius, t_sphere))
            return false;

        if (hit_below_0.x) t.x = max(t.x, t_sphere.x);
        if (hit_below_0.y) t.y = min(t.y, t_sphere.y);
    }

    bool2 hit_above_end = hit_z > float2(beam_length);
    if (any(hit_above_end))
    {
        float2 t_sphere;
        if (!hit_sphere(o - float3(0.0f, 0.0f, beam_length), d, beam_radius, t_sphere))
            return false;

        if (hit_above_end.x) t.x = max(t.x, t_sphere.x);
        if (hit_above_end.y) t.y = min(t.y, t_sphere.y);
    }

    if ((t.x >= rayTmax) || (t.y < rayTmin))
        return false;

    tShapeHit = t.x;
    if (tShapeHit < rayTmin)
    {
        tShapeHit = t.y;
        if (tShapeHit >= rayTmax)
            return false;
    }

    // Compute points on ray and beam center where they're closest to each other
    const float3 perp_norm = normalize(float3(d.y, -d.x, 0.0f));
    const float3 n2 = float3(-perp_norm.y, perp_norm.x, 0.0f);
    const float t1 = dot(-o, n2) / dot(d, n2);
    const float3 n1 = cross(d, perp_norm);
    const float t2 = dot(o, n1) / n1.z;

    const float3 c_ray = o + t1 * d;               // Point on ray closest to beam center
    const float3 c_beam = float3(0.0f, 0.0f, t2);  // Point on beam closest to ray

    /* Compute "distance" to beam center used for beam intensity.
       Using the closest distance between the ray and the beam line segment
       looks best when the beam is seen from the side;
       Using the closest distance between the ray and the beam infinitely
       extended looks looks best when looking at the beam "head on"
       (ray parallel to beam) -
       so mix between those two, based on the ray/beam angle.
     */
    const float dist_side = distance(c_ray, float3(0.0f, 0.0f, clamp(t2, 0.0f, beam_length)));
    const float dist_head = distance(c_ray, c_beam);
    const float dist = lerp(dist_side, dist_head, abs(d.z));

    float fade = 1.0f - dist / beam_radius;
    float thickness = t.y - t.x;
    fade *= clamp(thickness / (2.0f * beam_radius), 0.0f, 1.0f);

    beam_fade_and_thickness = float2(fade, thickness);
    return true;
}
