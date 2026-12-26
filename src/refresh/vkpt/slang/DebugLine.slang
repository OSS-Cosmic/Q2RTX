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

// Debug lines. Each instance is one line, drawn as a screen-space quad: wide
// lines are not available everywhere.

import Q2Scene;
#include "Q2SceneNames.h"
#include "Lib/Utils.h"
#include "Lib/Projection.h"

// debug_line_t in debug.c. The end points are in view space, in front of the
// near plane. A negative z: the line is not hidden by the scene.
struct DebugLine
{
    float3 start;
    uint color;
    float3 end;
    uint padding;
};

struct DebugLinePushConstants
{
    float line_width; // in pixels
};

[[vk::binding(0, Q2_SET_PASS)]] StructuredBuffer<DebugLine> gDebugLines;
[[vk::push_constant]] ConstantBuffer<DebugLinePushConstants> gPushConstants;

struct DebugLineVarying
{
    float4 position : SV_Position;
    float4 color : COLOR0;
    float3 view_pos : TEXCOORD0;
    noperspective float across : TEXCOORD1; // pixels from the center of the line
};

float2 view_to_pixel(float3 view_pos, float2 size)
{
    ProjectionParams params;
    params.P = global_ubo.P;
    params.invP = global_ubo.invP;
    params.projection_fov_scale = global_ubo.projection_fov_scale;
    params.cylindrical_hfov = global_ubo.cylindrical_hfov;
    params.pt_projection = global_ubo.pt_projection;

    float2 screen_pos;
    float dist;
    projection_view_to_screen(params, float3(view_pos.xy, abs(view_pos.z)), screen_pos, dist);
    return screen_pos * size;
}

[shader("vertex")]
DebugLineVarying debugLineVs(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    DebugLine debug_line = gDebugLines[instance];
    float2 size = float2(global_ubo.unscaled_width, global_ubo.unscaled_height);

    float2 start = view_to_pixel(debug_line.start, size);
    float2 end = view_to_pixel(debug_line.end, size);
    float2 along = end - start;
    float len = length(along);
    along = len > 1e-4 ? along / len : float2(1, 0);

    bool at_end = (vertex & 1) != 0;
    // Half a pixel more on every side, for the smooth edge.
    float half_width = 0.5 * gPushConstants.line_width + 0.5;
    float side = (vertex & 2) != 0 ? half_width : -half_width;

    float2 pixel = (at_end ? end : start) + float2(-along.y, along.x) * side;
    float2 uv = pixel / size;
    float3 view_pos = at_end ? debug_line.end : debug_line.start;
    bool depth_test = view_pos.z >= 0;

    DebugLineVarying o;
    // Perspective-correct interpolation of the position the depth test uses.
    float w = depth_test ? view_pos.z : 1;
    o.position = float4((uv.x * 2 - 1) * w, (1 - uv.y * 2) * w, 0.5 * w, w);
    o.view_pos = depth_test ? view_pos : float3(0);
    uint c = debug_line.color;
    o.color = float4(uint4(c, c >> 8, c >> 16, c >> 24) & 0xff) / 255.0;
    o.across = side;
    return o;
}

[shader("fragment")]
float4 debugLineFs(DebugLineVarying i) : SV_Target
{
    // PT_VIEW_DEPTH_A is checkerboarded...
    int2 pixel_coord = int2(i.position.xy * float2(global_ubo.width / float(global_ubo.unscaled_width),
                                                     global_ubo.height / float(global_ubo.unscaled_height)));
    pixel_coord.x = pixel_coord.x / 2; // good enough?

    float view_depth = TEX_PT_VIEW_DEPTH_A.Load(int3(pixel_coord, 0)).x;
    /* Debug line depth check.
     * Preferably show debug lines on top of geometry, if they follow it closely,
     * so add a bias to the "view depth" value. Scale bias with distance to account
     * for limited view depth precision. */
    float dist = length(i.view_pos);
    float dist_log = log(dist) * 0.4342944819032518 /* 1/log(10) */;
    if (dist > 0 && dist > view_depth + pow(10.0, int(dist_log) - 2))
        discard;
    float4 color = i.color;
    color.a *= saturate(0.5 * gPushConstants.line_width + 0.5 - abs(i.across));
    return color;
}
