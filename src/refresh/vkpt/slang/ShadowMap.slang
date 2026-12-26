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
// Vertex shader for shadow map rendering. There is no pixel shader.
// Multiplies world position by a matrix that is passed through push constants.
// ========================================================================== //

struct ShadowMapPushConstants
{
    float4 columns[4]; // of the view-projection matrix
};
[[vk::push_constant]] ConstantBuffer<ShadowMapPushConstants> gPushConstants;

[shader("vertex")]
float4 shadowMapVs(float3 world_pos : POSITION) : SV_Position
{
    return gPushConstants.columns[0] * world_pos.x + gPushConstants.columns[1] * world_pos.y
        + gPushConstants.columns[2] * world_pos.z + gPushConstants.columns[3];
}
