/*
Copyright (C) 2018 Christoph Schied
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

import Q2Scene;
#include "Q2SceneNames.h"
#include "PassBuffers.h"
#include "Lib/Utils.h"

// ========================================================================== //
// This shader takes the entity models for the current frame and applies
// transforms to their original frames, producing triangles for these models
// in their final world positions. Also applies texture animations.
// ========================================================================== //

[[vk::binding(Q2_PASS_BINDING_FIRST + 0, Q2_SET_PASS)]] RWStructuredBuffer<VboPrimitive> gPrimitivesOut;
// The positions alone, for the acceleration structures.
[[vk::binding(Q2_PASS_BINDING_FIRST + 1, Q2_SET_PASS)]] RWStructuredBuffer<float> gPositionsOut;
// Three rows of a 3x4 matrix each.
[[vk::binding(Q2_PASS_BINDING_FIRST + 2, Q2_SET_PASS)]] StructuredBuffer<float4> gIqmMatrices;

void store_triangle(Triangle t, uint prim_id)
{
    VboPrimitive prim = {};

    prim.pos0 = t.positions[0];
    prim.pos1 = t.positions[1];
    prim.pos2 = t.positions[2];

    prim.custom0 = packHalf4x16(float4(t.positions_prev[0] - t.positions[0], 0));
    prim.custom1 = packHalf4x16(float4(t.positions_prev[1] - t.positions[1], 0));
    prim.custom2 = packHalf4x16(float4(t.positions_prev[2] - t.positions[2], 0));

    prim.normals = uint3(encode_normal(t.normals[0]), encode_normal(t.normals[1]), encode_normal(t.normals[2]));
    prim.tangents = uint3(encode_normal(t.tangents[0]), encode_normal(t.tangents[1]), encode_normal(t.tangents[2]));

    prim.uv0 = t.tex_coords[0];
    prim.uv1 = t.tex_coords[1];
    prim.uv2 = t.tex_coords[2];

    prim.material_id = t.material_id;
    prim.shell = t.shell;
    prim.cluster = t.cluster;
    prim.instance = t.instance_index;
    prim.emissive_and_alpha = packHalf2x16(float2(t.emissive_factor, t.alpha));

    gPrimitivesOut[prim_id] = prim;

    for (int vert = 0; vert < 3; vert++)
    {
        for (int axis = 0; axis < 3; axis++)
            gPositionsOut[prim_id * 9 + vert * 3 + axis] = t.positions[vert][axis];
    }
}

float3 transform_rows(float4 rows[3], float4 v)
{
    return float3(dot(rows[0], v), dot(rows[1], v), dot(rows[2], v));
}

Triangle get_iqm_triangle(uint model_id, uint prim_id, int matrix_offset)
{
    const VboPrimitive prim = primitive_buffers[NonUniformResourceIndex(model_id)][prim_id];
    Triangle t = load_triangle(model_id, prim_id);
    // The custom fields hold bones and weights here, not the previous positions.
    t.positions_prev = t.positions;

    for (int i_vtx = 0; i_vtx < 3; i_vtx++)
    {
        uint bone_indices;
        uint bone_weights;
        if (i_vtx == 0)
        {
            bone_indices = prim.custom0.x;
            bone_weights = prim.custom0.y;
        }
        else if (i_vtx == 1)
        {
            bone_indices = prim.custom1.x;
            bone_weights = prim.custom1.y;
        }
        else
        {
            bone_indices = prim.custom2.x;
            bone_weights = prim.custom2.y;
        }

        float4 transform[3] = { float4(0), float4(0), float4(0) }; // rows
        float weight_sum = 0;

        for (int i_bone = 0; i_bone < 4; i_bone++)
        {
            uint bone_index = (bone_indices >> (i_bone * 8)) & 0xff;
            float bone_weight = float((bone_weights >> (i_bone * 8)) & 0xff); // skip normalization for precision

            if (bone_weight > 0)
            {
                uint row = (matrix_offset + bone_index) * 3;
                for (int i = 0; i < 3; i++)
                    transform[i] += gIqmMatrices[row + i] * bone_weight;
                weight_sum += bone_weight;
            }
        }

        if (weight_sum > 0) // should always sum up to 1 by IQM definition, but maybe the data is missing altogether?
        {
            float weight_sum_rcp = 1.0 / weight_sum;
            t.positions[i_vtx] = transform_rows(transform, float4(t.positions[i_vtx], 1.0) * weight_sum_rcp);
            t.normals[i_vtx] = normalize(transform_rows(transform, float4(t.normals[i_vtx], 0.0)));
            t.tangents[i_vtx] = normalize(transform_rows(transform, float4(t.tangents[i_vtx], 0.0)));
        }
    }

    return t;
}

#define LOCAL_SIZE_X 512

[shader("compute")]
[numthreads(LOCAL_SIZE_X, 1, 1)]
void instanceGeometry(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID)
{
    uint instance_index = q2_instance_buffer[0].animated_model_indices[groupID.x];

    ModelInstance mi = q2_instance_buffer[0].model_instances[instance_index];

    for(uint idx = groupThreadID.x; idx < mi.prim_count; idx += LOCAL_SIZE_X)
    {
        Triangle t = {};

        // See if the instance is skinned.
        if (mi.iqm_matrix_offset_curr_frame >= 0)
        {
            // Perform bone-based skinning for two frames:
            // Current frame...
            t = get_iqm_triangle(mi.source_buffer_idx,
                idx + mi.prim_offset_curr_pose_curr_frame, mi.iqm_matrix_offset_curr_frame);

            // ... previous frame
            Triangle t_prev = get_iqm_triangle(mi.source_buffer_idx,
                idx + mi.prim_offset_curr_pose_prev_frame, mi.iqm_matrix_offset_prev_frame);

            // Use only the tri positions from the previous frame
            t.positions_prev = t_prev.positions;

            // Apply the model-to-world transform
            for (int vtx = 0; vtx < 3; vtx++)
            {
                // Current position
                t.positions[vtx] = mul(mi.transform, float4(t.positions[vtx], 1.0)).xyz;

                // Previous position
                t.positions_prev[vtx] = mul(mi.transform_prev, float4(t.positions_prev[vtx], 1.0)).xyz;

                // Current normal
                t.normals[vtx] = normalize(mul(mi.transform, float4(t.normals[vtx], 0.0)).xyz);

                // Current tangent
                t.tangents[vtx] = normalize(mul(mi.transform, float4(t.tangents[vtx], 0.0)).xyz);
            }
        }
        else // Not skinned, so vertex animation.
        {
            // Interpolate vertex animations for two frames, from two poses in each frame
            Triangle t_a_curr = load_triangle(mi.source_buffer_idx, idx + mi.prim_offset_curr_pose_curr_frame);
            Triangle t_b_curr = load_triangle(mi.source_buffer_idx, idx + mi.prim_offset_prev_pose_curr_frame);
            Triangle t_a_prev = load_triangle(mi.source_buffer_idx, idx + mi.prim_offset_curr_pose_prev_frame);
            Triangle t_b_prev = load_triangle(mi.source_buffer_idx, idx + mi.prim_offset_prev_pose_prev_frame);

            // Blend between the two animation frames and apply the model-to-world transform
            for (int vtx = 0; vtx < 3; vtx++)
            {
                // Current position
                t.positions[vtx] = lerp(t_a_curr.positions[vtx], t_b_curr.positions[vtx], mi.pose_lerp_curr_frame);
                t.positions[vtx] = mul(mi.transform, float4(t.positions[vtx], 1.0)).xyz;

                // Previous position
                t.positions_prev[vtx] = lerp(t_a_prev.positions[vtx], t_b_prev.positions[vtx], mi.pose_lerp_prev_frame);
                t.positions_prev[vtx] = mul(mi.transform_prev, float4(t.positions_prev[vtx], 1.0)).xyz;

                // Current normal
                t.normals[vtx] = lerp(t_a_curr.normals[vtx], t_b_curr.normals[vtx], mi.pose_lerp_curr_frame);
                t.normals[vtx] = normalize(mul(mi.transform, float4(t.normals[vtx], 0.0)).xyz);

                // Current tangent
                t.tangents[vtx] = lerp(t_a_curr.tangents[vtx], t_b_curr.tangents[vtx], mi.pose_lerp_curr_frame);
                t.tangents[vtx] = normalize(mul(mi.transform, float4(t.tangents[vtx], 0.0)).xyz);

                // Current texture coordinates - assume no texcoord animation
                t.tex_coords[vtx] = t_a_curr.tex_coords[vtx];
            }

            t.material_id = t_a_curr.material_id;
            t.shell = t_a_curr.shell;
            t.emissive_factor = t_a_curr.emissive_factor;
            t.alpha = t_a_curr.alpha;
        }

        t.cluster = mi.cluster;
        t.alpha *= unpackHalf2x16(mi.alpha_and_frame).x;
        t.instance_index = instance_index;
        if (mi.material != 0)
        {
            t.material_id = mi.material;
            t.shell = mi.shell;
        }

        // Apply frame-based material animation
        t.material_id = animate_material(t.material_id, int(mi.alpha_and_frame >> 16));

        store_triangle(t, idx + mi.render_prim_offset);
    }
}
