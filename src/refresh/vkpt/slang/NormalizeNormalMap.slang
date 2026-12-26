/*
Copyright (C) 2021, NVIDIA CORPORATION. All rights reserved.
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

// Normalizes the base level of a normal map, once, when it is uploaded
// (vkpt_textures_end_registration in textures.c).

#include "Q2SceneBindings.h"

[[vk::binding(0, Q2_SET_PASS)]] [[vk::image_format("rgba8")]]
RWTexture2D<float4> gNormalMap;

[shader("compute")]
[numthreads(16, 16, 1)]
void normalizeNormalMap(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    gNormalMap.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;

    float4 value = gNormalMap[id.xy];
    value.xy = value.xy * 2.0 - 1.0;

    float len = length(value.xyz);
    value.xyz = len == 0 ? float3(0, 0, 1) : value.xyz / len;

    value.xy = value.xy * 0.5 + 0.5;
    gNormalMap[id.xy] = value;
}
