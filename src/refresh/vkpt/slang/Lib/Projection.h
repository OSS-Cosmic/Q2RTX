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
// shader/projection.glsl, binding-free. The GLSL reads the projection from
// global_ubo and picks this frame's or the previous frame's with a `previous`
// flag; here the caller passes one frame's parameters:
//
//   field                 this frame                        previous frame
//   P                     global_ubo.P                      global_ubo.P_prev
//   invP                  global_ubo.invP                   global_ubo.invP_prev
//   projection_fov_scale  global_ubo.projection_fov_scale   global_ubo.projection_fov_scale_prev
//   cylindrical_hfov      global_ubo.cylindrical_hfov       global_ubo.cylindrical_hfov_prev
//   pt_projection         global_ubo.pt_projection          global_ubo.pt_projection
//
// Matrices: P and invP are the uniform buffer's matrices as Slang reads them
// under -matrix-layout-column-major, where the buffer's column c is the
// matrix's column c. GLSL `M * v` is `mul(M, v)` (column vector on the right),
// as in Q2Scene.slang. `P[1][1]` is a diagonal element, the same either way.
#include "../../shader/constants.h"

struct ProjectionParams
{
    float4x4 P;
    float4x4 invP;
    float2 projection_fov_scale;
    float cylindrical_hfov;
    int pt_projection;
};

void view_to_lonlat(float3 view, out float lon, out float lat)
{
    lon = atan2(view.x, view.z);
    lat = atan2(-view.y, sqrt(view.x * view.x + view.z * view.z));
}

void lonlat_to_view(float lon, float lat, out float3 view)
{
    view.x = sin(lon) * cos(lat);
    view.y = -sin(lat);
    view.z = cos(lon) * cos(lat);
}

bool rectilinear_forward(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    float4 clip_pos = mul(params.P, float4(view_pos, 1.0f));

    float3 normalized = clip_pos.xyz / clip_pos.w;
    screen_pos = normalized.xy * 0.5f + float2(0.5f);
    dist = length(view_pos);

    return screen_pos.y > 0.0f && screen_pos.y < 1.0f && screen_pos.x > 0.0f && screen_pos.x < 1.0f && view_pos.z > 0.0f;
}

// (sic: the GLSL name)
float3 rectlinear_reverse(ProjectionParams params, float2 screen_pos, float dist)
{
    float4 clip_pos = float4(screen_pos.xy * 2.0f - float2(1.0f), 1.0f, 1.0f);
    float3 view_dir = normalize(mul(params.invP, clip_pos).xyz);

    return view_dir * dist;
}

bool cylindrical_forward(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    float y = view_pos.y / length(view_pos.xz);
    y *= params.P[1][1];
    screen_pos.y = y * 0.5f + 0.5f;

    float angle = atan2(view_pos.x, view_pos.z);
    screen_pos.x = (angle / params.cylindrical_hfov) + 0.5f;

    dist = length(view_pos);

    return screen_pos.y > 0.0f && screen_pos.y < 1.0f && screen_pos.x > 0.0f && screen_pos.x < 1.0f;
}

float3 cylindrical_reverse(ProjectionParams params, float2 screen_pos, float dist)
{
    float4 clip_pos = float4(0.0f, screen_pos.y * 2.0f - 1.0f, 1.0f, 1.0f);
    float3 view_dir = mul(params.invP, clip_pos).xyz;

    float xangle = (screen_pos.x - 0.5f) * params.cylindrical_hfov;
    view_dir.x = sin(xangle);
    view_dir.z = cos(xangle);

    view_dir = normalize(view_dir);

    return view_dir * dist;
}

bool equirectangular_forward(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    float lat, lon;
    dist = length(view_pos);
    view_pos = normalize(view_pos);
    view_to_lonlat(view_pos, lon, lat);
    screen_pos.x = lon;
    screen_pos.y = lat;
    screen_pos = screen_pos / params.projection_fov_scale * 0.5f + 0.5f;
    return true;
}

float3 equirectangular_reverse(ProjectionParams params, float2 screen_pos, float dist)
{
    float3 view_dir;
    screen_pos = (screen_pos * 2.0f - 1.0f) * params.projection_fov_scale;
    float x = screen_pos.x;
    float y = screen_pos.y;
    lonlat_to_view(x, y, view_dir);
    return view_dir * dist;
}

bool mercator_forward(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    float lat, lon;
    dist = length(view_pos);
    view_pos = normalize(view_pos);
    view_to_lonlat(view_pos, lon, lat);
    screen_pos.x = lon;
    screen_pos.y = log(tan(M_PI * 0.25f + lat * 0.5f));
    screen_pos = screen_pos / params.projection_fov_scale * 0.5f + 0.5f;
    return true;
}

float3 mercator_reverse(ProjectionParams params, float2 screen_pos, float dist)
{
    float3 view_dir;
    screen_pos = (screen_pos * 2.0f - 1.0f) * params.projection_fov_scale;
    float x = screen_pos.x;
    float y = screen_pos.y;
    float lon = x;
    // GLSL atan(x) with one argument.
    float lat = atan(sinh(y));
    lonlat_to_view(lon, lat, view_dir);
    return view_dir * dist;
}

bool stereographic_forward(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    dist = length(view_pos);
    view_pos = normalize(view_pos);
    float x = view_pos.x;
    float y = -view_pos.y;
    float z = view_pos.z;
    float theta = acos(z);
    if (theta == 0.0f)
    {
        screen_pos = float2(0.5f, 0.5f);
    }
    else
    {
        float r = tan(theta * STEREOGRAPHIC_ANGLE);
        float c = r / sqrt(x * x + y * y);
        screen_pos.x = x * c;
        screen_pos.y = y * c;
    }
    screen_pos = screen_pos / params.projection_fov_scale * 0.5f + 0.5f;
    return true;
}

float3 stereographic_reverse(ProjectionParams params, float2 screen_pos, float dist)
{
    float3 view_dir;
    screen_pos = (screen_pos * 2.0f - 1.0f) * params.projection_fov_scale;
    float x = screen_pos.x;
    float y = screen_pos.y;
    float r = sqrt(x * x + y * y);
    float theta = atan(r) / STEREOGRAPHIC_ANGLE;
    float s = sin(theta);
    view_dir.x = x / r * s;
    view_dir.y = -y / r * s;
    view_dir.z = cos(theta);
    return view_dir * dist;
}

bool panini_forward(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    float lat, lon;
    dist = length(view_pos);
    view_pos = normalize(view_pos);
    view_to_lonlat(view_pos, lon, lat);
    float S = (PANINI_D + 1.0f) / (PANINI_D + cos(lon));
    screen_pos.x = S * sin(lon);
    screen_pos.y = S * tan(lat);
    screen_pos = screen_pos / params.projection_fov_scale * 0.5f + 0.5f;
    return true;
}

float3 panini_reverse(ProjectionParams params, float2 screen_pos, float dist)
{
    const float c_D = PANINI_D; // Stereo
    float3 view_dir;
    screen_pos = (screen_pos * 2.0f - 1.0f) * params.projection_fov_scale;
    float k = screen_pos.x * screen_pos.x / ((c_D + 1.0f) * (c_D + 1.0f));
    float dscr = k * k * c_D * c_D - (k + 1.0f) * (k * c_D * c_D - 1.0f);
    float clon = (-k * c_D + sqrt(dscr)) / (k + 1.0f);
    float S = (c_D + 1.0f) / (c_D + clon);
    float lon = atan2(screen_pos.x, S * clon);
    float lat = atan2(screen_pos.y, S);
    lonlat_to_view(lon, lat, view_dir);
    return view_dir * dist;
}

// Always true, as in GLSL: the per-projection "on screen" results are dropped.
bool projection_view_to_screen(ProjectionParams params, float3 view_pos, out float2 screen_pos, out float dist)
{
    switch (params.pt_projection)
    {
    default:
    case PROJECTION_RECTILINEAR:
        rectilinear_forward(params, view_pos, screen_pos, dist);
        break;
    case PROJECTION_PANINI:
        panini_forward(params, view_pos, screen_pos, dist);
        break;
    case PROJECTION_STEREOGRAPHIC:
        stereographic_forward(params, view_pos, screen_pos, dist);
        break;
    case PROJECTION_CYLINDRICAL:
        cylindrical_forward(params, view_pos, screen_pos, dist);
        break;
    case PROJECTION_EQUIRECTANGULAR:
        equirectangular_forward(params, view_pos, screen_pos, dist);
        break;
    case PROJECTION_MERCATOR:
        mercator_forward(params, view_pos, screen_pos, dist);
        break;
    }
    return true;
}

float3 projection_screen_to_view(ProjectionParams params, float2 screen_pos, float dist)
{
    switch (params.pt_projection)
    {
    default:
    case PROJECTION_RECTILINEAR:
        return rectlinear_reverse(params, screen_pos, dist);
    case PROJECTION_PANINI:
        return panini_reverse(params, screen_pos, dist);
    case PROJECTION_STEREOGRAPHIC:
        return stereographic_reverse(params, screen_pos, dist);
    case PROJECTION_CYLINDRICAL:
        return cylindrical_reverse(params, screen_pos, dist);
    case PROJECTION_EQUIRECTANGULAR:
        return equirectangular_reverse(params, screen_pos, dist);
    case PROJECTION_MERCATOR:
        return mercator_reverse(params, screen_pos, dist);
    }
}
