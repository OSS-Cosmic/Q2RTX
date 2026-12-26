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
// The rest of shader/brdf.glsl, binding-free: what the GLSL reads from
// global_ubo is a parameter here.
//
// Include after `import Q2Scene;`. Already in Q2Scene.slang, not repeated:
//   square, RoughnessSquareToSpecPower, G_Smith_over_4_NdotV, schlick_fresnel,
//   GGX_times_NdotL, phong, get_reflectivity.
#include "Utils.h"

// Converts a Blinn-Phong specular power to a square of roughness
float SpecPowerToRoughnessSquare(float s)
{
    return clamp(sqrt(max(0.0f, 2.0f / (s + 2.0f))), 0.0f, 1.0f);
}

float G1_Smith(float roughness, float NdotL)
{
    float alpha = square(roughness);
    return 2.0f * NdotL / (NdotL + sqrt(square(alpha) + (1.0f - square(alpha)) * square(NdotL)));
}

// `basis`: q2_onb_frisvad(normal) of Utils.h, i.e. rows tangent, normal,
// bitangent (the columns of the GLSL mat3). `pt_ndf_trim`: global_ubo.pt_ndf_trim.
float3 ImportanceSampleGGX_VNDF(float2 u, float roughness, float3 V, float3x3 basis, float pt_ndf_trim)
{
    float alpha = square(roughness);

    float3 Ve = -float3(dot(V, basis[0]), dot(V, basis[2]), dot(V, basis[1]));

    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));

    float lensq = square(Vh.x) + square(Vh.y);
    float3 T1 = lensq > 0.0f ? float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq) : float3(1.0f, 0.0f, 0.0f);
    float3 T2 = cross(Vh, T1);

    float r = sqrt(u.x * pt_ndf_trim);
    float phi = 2.0f * M_PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5f * (1.0f + Vh.z);
    t2 = (1.0f - s) * sqrt(1.0f - square(t1)) + s * t2;

    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - square(t1) - square(t2))) * Vh;

    // Tangent space H
    float3 Ne = float3(alpha * Nh.x, max(0.0f, Nh.z), alpha * Nh.y);

    // World space H (GLSL: basis * Ne)
    return normalize(q2_onb_to_world(basis, Ne));
}

float ImportanceSampleGGX_VNDF_PDF(float roughness, float3 N, float3 V, float3 L)
{
    float3 H = normalize(L + V);
    float NoH = clamp(dot(N, H), 0.0f, 1.0f);
    float VoH = clamp(dot(V, H), 0.0f, 1.0f);

    float alpha = square(roughness);
    float D = square(alpha) / (M_PI * square(square(NoH) * square(alpha) + (1.0f - square(NoH))));
    return (VoH > 0.0f) ? D / (4.0f * VoH) : 0.0f;
}

// `flt_enable`: global_ubo.flt_enable (a float cvar).
float3 demodulate_specular(float3 base_reflectivity, float3 specular, float flt_enable)
{
    if (flt_enable == 0.0f)
        return specular;

    return specular / max(float3(0.01f), base_reflectivity);
}

float3 modulate_specular(float3 base_reflectivity, float3 filtered_specular, float flt_enable)
{
    if (flt_enable == 0.0f)
        return filtered_specular;

    return filtered_specular * max(float3(0.01f), base_reflectivity);
}

// What composite_color reads from global_ubo, under the same names.
struct CompositeParams
{
    float flt_enable;
    float flt_fixed_albedo;
    float flt_scale_lf;
    float flt_scale_hf;
    float flt_scale_spec;
    float flt_scale_overlay;
};

// Compositing function that combines the lighting channels and material
// parameters into the final pixel color (before post-processing effects)
float3 composite_color(CompositeParams params, float3 surf_base_color, float surf_metallic, float3 throughput,
                       float3 projected_lf, float3 high_freq, float3 specular, float4 transparent)
{
    projected_lf *= params.flt_scale_lf;
    high_freq *= params.flt_scale_hf;
    specular *= params.flt_scale_spec;

    float3 albedo, base_reflectivity;
    get_reflectivity(surf_base_color, surf_metallic, albedo, base_reflectivity);

    specular = modulate_specular(base_reflectivity, specular, params.flt_enable);

    if (params.flt_fixed_albedo != 0.0f)
        albedo = float3(params.flt_fixed_albedo);

    float3 final_color = (projected_lf.rgb + high_freq.rgb) * albedo + specular.rgb;

    final_color *= throughput;

    transparent *= params.flt_scale_overlay;
    final_color.rgb = final_color.rgb * (1.0f - transparent.a) + transparent.rgb;

    return final_color;
}
