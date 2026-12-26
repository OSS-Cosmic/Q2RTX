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
// The binding-free part of shader/utils.glsl: values in, values out. No
// texture, buffer or global_ubo is named here.
//
// Include after `import Q2Scene;`. These helpers of utils.glsl stay in
// Q2Scene.slang and are used from there, not repeated here:
//   square, luminance, decode_normal, encode_normal, packRGBE, unpackRGBE,
//   sample_disk, construct_ONB_frisvad (tangent/bitangent form),
//   lava_uv_warp, perturb_tex_coord, unpackHalf2x16, q2_float_to_half.
//
// Left to the binding layer (they take a sampler or an image):
//   sample_texture_catmull_rom (its arithmetic is BicubicCatmullRom below),
//   load_SH, store_SH / STORE_SH.
//
// Matrices: no helper here multiplies by a matrix. Where GLSL passes a mat3 as
// three column vectors, the Slang float3x3 holds those vectors as its ROWS, so
// that `m[i]` reads the same vector in both languages (see q2_onb_frisvad).
#include "../../shader/constants.h"

// ---- Colour ----------------------------------------------------------------
float linear_to_srgb(float l)
{
    return (l <= 0.0031308f) ? l * 12.92f : pow(l, (1.0f / 2.4f)) * (1.055f) - 0.055f;
}

float3 linear_to_srgb(float3 l)
{
    return float3(linear_to_srgb(l.x), linear_to_srgb(l.y), linear_to_srgb(l.z));
}

float srgb_to_linear(float srgb)
{
    if (srgb <= 0.04045f)
        return srgb * (1.0f / 12.92f);
    else
        return pow((srgb + 0.055f) * (1.0f / 1.055f), 2.4f);
}

float3 srgb_to_linear(float3 srgb)
{
    return float3(srgb_to_linear(srgb.x), srgb_to_linear(srgb.y), srgb_to_linear(srgb.z));
}

float clamped_luminance(float3 c)
{
    float l = luminance(c);
    return min(l, 150.0f);
}

float3 clamp_color(float3 color, float max_val)
{
    float m = max(color.r, max(color.g, color.b));
    if (m < max_val)
        return color;

    return color * (max_val / m);
}

float3 viridis_quintic(float x)
{
    x = clamp(x, 0.0f, 1.0f);
    float4 x1 = float4(1.0f, x, x * x, x * x * x); // 1 x x2 x3
    float4 x2 = x1 * x1.w * x;                     // x4 x5 x6 x7
    return srgb_to_linear(float3(
        dot(x1.xyzw, float4(+0.280268003f, -0.143510503f, +2.225793877f, -14.815088879f)) + dot(x2.xy, float2(+25.212752309f, -11.772589584f)),
        dot(x1.xyzw, float4(-0.002117546f, +1.617109353f, -1.909305070f, +2.701152864f)) + dot(x2.xy, float2(-1.685288385f, +0.178738871f)),
        dot(x1.xyzw, float4(+0.300805501f, +2.614650302f, -12.019139090f, +28.933559110f)) + dot(x2.xy, float2(-33.491294770f, +13.762053843f))));
}

float4 alpha_blend(float4 top, float4 bottom)
{
    // assume top is alpha-premultiplied, bottom is not; result is premultiplied
    return float4(top.rgb + bottom.rgb * (1.0f - top.a) * bottom.a, 1.0f - (1.0f - top.a) * (1.0f - bottom.a));
}

float4 alpha_blend_premultiplied(float4 top, float4 bottom)
{
    // assume everything is alpha-premultiplied
    return float4(top.rgb + bottom.rgb * (1.0f - top.a), 1.0f - (1.0f - top.a) * (1.0f - bottom.a));
}

/* Adjust saturation by changing amplifying or muting difference to gray value.
 * Preserves luminance. */
float3 apply_saturation_scale(float3 color, float saturation_scale)
{
    float lum = luminance(color);
    float3 base_gray = float3(lum);
    float3 d = color - base_gray;
    return max(base_gray + d * saturation_scale, float3(0.0f));
}

float3 get_explosion_color(float3 normal, float3 direction)
{
    float d = abs(dot(direction, normal)) * 2.0f;
    const float3 c0 = float3(0.5f, 0.05f, 0.0f);
    const float3 c1 = float3(1.0f, 0.8f, 0.1f);
    const float3 c2 = float3(1.0f, 0.9f, 0.6f) * 2.0f;
    if (d > 1.0f)
        return lerp(c1, c2, d - 1.0f);
    else
        return lerp(c0, c1, d);
}

// ---- Depth -----------------------------------------------------------------
float reconstruct_view_depth(float depth, float near, float far)
{
    float z_ndc = 2.0f * depth - 1.0f;
    return 2.0f * near * far / (near + far - z_ndc * (far - near));
}

// ---- Filtering -------------------------------------------------------------
// Catmull-Rom filtering code from http://vec3.ca/bicubic-filtering-in-fewer-taps/
// UV is in pixels; the three sample positions come back normalized. The
// 3x3 taps are (sample_loc[j].x, sample_loc[i].y) with weight
// sample_weight[j].x * sample_weight[i].y (sample_texture_catmull_rom).
void BicubicCatmullRom(float2 UV, float2 texSize, out float2 sample_loc[3], out float2 sample_weight[3])
{
    const float2 invTexSize = 1.0f / texSize;

    float2 tc = floor(UV - 0.5f) + 0.5f;
    float2 f = UV - tc;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;

    sample_weight[0] = w0;
    sample_weight[1] = w1 + w2;
    sample_weight[2] = w3;

    sample_loc[0] = tc - 1.0f;
    sample_loc[1] = tc + w2 / sample_weight[1];
    sample_loc[2] = tc + 2.0f;

    sample_loc[0] *= invTexSize;
    sample_loc[1] *= invTexSize;
    sample_loc[2] *= invTexSize;
}

// ---- Geometry --------------------------------------------------------------
// Barycentric coordinates of where the ray meets the plane of the triangle
// v[0], v[1], v[2]. GLSL takes the vertices as the columns of a mat3; here
// they are an array, which reads the same (`v[i]`).
float3 compute_barycentric(float3 v[3], float3 ray_origin, float3 ray_direction)
{
    float3 edge1 = v[1] - v[0];
    float3 edge2 = v[2] - v[0];

    float3 pvec = cross(ray_direction, edge2);

    float det = dot(edge1, pvec);
    float inv_det = 1.0f / det;

    float3 tvec = ray_origin - v[0];

    float alpha = dot(tvec, pvec) * inv_det;

    float3 qvec = cross(tvec, edge1);

    float beta = dot(ray_direction, qvec) * inv_det;

    return float3(1.0f - alpha - beta, alpha, beta);
}

// The mat3 that GLSL's construct_ONB_frisvad returns. GLSL column i is ROW i
// here: basis[0] the tangent, basis[1] the normal, basis[2] the bitangent.
// GLSL `basis * v` is therefore `mul(v, basis)`, or written out,
// basis[0] * v.x + basis[1] * v.y + basis[2] * v.z (q2_onb_to_world).
float3x3 q2_onb_frisvad(float3 normal)
{
    float3 tangent, bitangent;
    construct_ONB_frisvad(normal, tangent, bitangent);
    return float3x3(tangent, normal, bitangent);
}

// GLSL `basis * v` for a basis from q2_onb_frisvad.
float3 q2_onb_to_world(float3x3 basis, float3 v)
{
    return basis[0] * v.x + basis[1] * v.y + basis[2] * v.z;
}

uint get_primary_direction(float3 dir)
{
    float3 adir = abs(dir);
    if (adir.x > adir.y && adir.x > adir.z)
        return (dir.x < 0.0f) ? 1u : 0u;
    if (adir.y > adir.z)
        return (dir.y < 0.0f) ? 3u : 2u;
    return (dir.z < 0.0f) ? 5u : 4u;
}

// ---- Sampling --------------------------------------------------------------
float3 sample_triangle(float2 xi)
{
    float sqrt_xi = sqrt(xi.x);
    return float3(1.0f - sqrt_xi, sqrt_xi * (1.0f - xi.y), sqrt_xi * xi.y);
}

float3 sample_sphere(float2 uv)
{
    float y = 2.0f * uv.x - 1.0f;
    float theta = 2.0f * M_PI * uv.y;
    float r = sqrt(1.0f - y * y);
    return float3(cos(theta) * r, y, sin(theta) * r);
}

float3 sample_cos_hemisphere(float2 uv)
{
    float2 disk = sample_disk(uv);

    return float3(disk.x, sqrt(max(0.0f, 1.0f - dot(disk, disk))), disk.y);
}

#define HEMISPHERE_COSINE 0.5
#define HEMISPHERE_UNIFORMISH 0.4

float3 sample_cos_hemisphere_multi(float sample_index, float sample_count, float2 uv, float y_power)
{
    float strata_angle = 2.0f * M_PI / sample_count;
    float azimuth = strata_angle * (sample_index + uv.x);

    float2 azimuthal_direction = float2(cos(azimuth), sin(azimuth)) * pow(uv.y, y_power);
    float normal_direction = sqrt(max(0.0f, 1.0f - dot(azimuthal_direction, azimuthal_direction)));

    return float3(azimuthal_direction.x, normal_direction, azimuthal_direction.y);
}

// ---- Spherical harmonics ---------------------------------------------------
struct SH
{
    float4 shY;
    float2 CoCg;
};

// Switch to enable or disable the *look* of spherical harmonics lighting.
// Does not affect the performance, just for A/B image comparison.
#define ENABLE_SH 1

float3 project_SH_irradiance(SH sh, float3 N)
{
#if ENABLE_SH
    float d = dot(sh.shY.xyz, N);
    float Y = 2.0f * (1.023326f * d + 0.886226f * sh.shY.w);
    Y = max(Y, 0.0f);

    sh.CoCg *= Y * 0.282095f / (sh.shY.w + 1e-6f);

    float T = Y - sh.CoCg.y * 0.5f;
    float G = sh.CoCg.y + T;
    float B = T - sh.CoCg.x * 0.5f;
    float R = B + sh.CoCg.x;

    return max(float3(R, G, B), float3(0.0f));
#else
    return sh.shY.xyz;
#endif
}

SH irradiance_to_SH(float3 color, float3 dir)
{
    SH result;

#if ENABLE_SH
    float Co = color.r - color.b;
    float t = color.b + Co * 0.5f;
    float Cg = color.g - t;
    float Y = max(t + Cg * 0.5f, 0.0f);

    result.CoCg = float2(Co, Cg);

    float L00 = 0.282095f;
    float L1_1 = 0.488603f * dir.y;
    float L10 = 0.488603f * dir.z;
    float L11 = 0.488603f * dir.x;

    result.shY = float4(L11, L1_1, L10, L00) * Y;
#else
    result.shY = float4(color, 0.0f);
    result.CoCg = float2(0.0f);
#endif

    return result;
}

float3 SH_to_irradiance(SH sh)
{
    float Y = sh.shY.w / 0.282095f;

    float T = Y - sh.CoCg.y * 0.5f;
    float G = sh.CoCg.y + T;
    float B = T - sh.CoCg.x * 0.5f;
    float R = B + sh.CoCg.x;

    return max(float3(R, G, B), float3(0.0f));
}

SH init_SH()
{
    SH result;
    result.shY = float4(0.0f);
    result.CoCg = float2(0.0f);
    return result;
}

void accumulate_SH(inout SH accum, SH b, float scale)
{
    accum.shY += b.shY * scale;
    accum.CoCg += b.CoCg * scale;
}

SH mix_SH(SH a, SH b, float s)
{
    SH result;
    result.shY = lerp(a.shY, b.shY, float4(s));
    result.CoCg = lerp(a.CoCg, b.CoCg, float2(s));
    return result;
}

// ---- Half floats -----------------------------------------------------------
// GLSL packHalf2x16: x in the low 16 bits, y in the high. Rounds to nearest
// even (Q2Scene's q2_float_to_half); GLSL leaves the rounding to the driver.
uint packHalf2x16(float2 v)
{
    return q2_float_to_half(v.x) | (q2_float_to_half(v.y) << 16u);
}

uint2 packHalf4x16(float4 v)
{
    return uint2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}

float4 unpackHalf4x16(uint2 v)
{
    return float4(unpackHalf2x16(v.x), unpackHalf2x16(v.y));
}
