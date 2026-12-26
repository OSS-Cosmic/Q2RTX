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

// The user interface. The engine queues every UI element as a StretchPic
// (draw.c); each instance is one of them, drawn as a four-vertex strip.

import Q2Scene;
#include "Q2SceneNames.h"
#include "Lib/Utils.h"

// StretchPic_t in draw.c.
struct StretchPic
{
    float x, y, w, h; // in units of the screen, -1..1, y down
    float s, t, w_s, h_t;
    uint color, tex_handle;
};

// StretchPicPushConstants_t in draw.c.
struct StretchPicPushConstants
{
    uint is_hdr;
    float hdr_color_scale;
    float tm_hdr_saturation_scale;
};

[[vk::binding(0, Q2_SET_PASS)]] StructuredBuffer<StretchPic> gStretchPics;
[[vk::push_constant]] ConstantBuffer<StretchPicPushConstants> gPushConstants;

struct StretchPicVarying
{
    float4 position : SV_Position;
    float4 color : COLOR0;
    nointerpolation uint tex_id : TEXCOORD0;
    float2 tex_coord : TEXCOORD1;
};

[shader("vertex")]
StretchPicVarying stretchPicVs(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    StretchPic sp = gStretchPics[instance];
    float2 corner = float2(vertex >> 1, 1 - (vertex & 1)); // (0,1) (0,0) (1,1) (1,0)

    uint4 bytes = uint4(sp.color, sp.color >> 8, sp.color >> 16, sp.color >> 24) & 0xff;

    StretchPicVarying o;
    float2 pos = corner * float2(sp.w, sp.h) + float2(sp.x, sp.y);
    o.position = float4(pos.x, -pos.y, 0, 1);
    o.color = pow(float4(bytes) / 255.0, 2.4);
    o.tex_id = sp.tex_handle;
    o.tex_coord = float2(sp.s, sp.t) + corner * float2(sp.w_s, sp.h_t);
    return o;
}

[shader("fragment")]
float4 stretchPicFs(StretchPicVarying i) : SV_Target
{
    float4 c = i.color;

    if (i.tex_id != ~0u)
        c *= q2_sample_texture(i.tex_id, i.tex_coord, 0);

    if (gPushConstants.is_hdr != 0)
    {
        c.rgb *= gPushConstants.hdr_color_scale;
        c.rgb = apply_saturation_scale(c.rgb, gPushConstants.tm_hdr_saturation_scale * 0.01);
    }

    return c;
}
