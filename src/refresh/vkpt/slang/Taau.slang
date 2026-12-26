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
#include "Lib/Asvgf.h"

// ========================================================================== //
// A simple temporal anti-aliasing filter that operates in the PQ (Perceptual
// Quantizer) color space, which improves high-contrast edges - for example,
// between some geometry and the sun.
// ========================================================================== //

#define GROUP_SIZE 16
#define FILTER_RADIUS 1
#define SHARED_SIZE (GROUP_SIZE + FILTER_RADIUS * 3)

groupshared uint2 s_color_pq[SHARED_SIZE][SHARED_SIZE];
groupshared uint s_motion[SHARED_SIZE][SHARED_SIZE];

static const float pq_m1 = 0.1593017578125;
static const float pq_m2 = 78.84375;
static const float pq_c1 = 0.8359375;
static const float pq_c2 = 18.8515625;
static const float pq_c3 = 18.6875;
static const float pq_C = 10000.0;

float3 PQDecode(float3 image)
{
    float3 Np = pow(max(image, 0.0), float3(1.0 / pq_m2));
    float3 L = Np - pq_c1;
    L = L / (pq_c2 - pq_c3 * Np);
    L = pow(max(L, 0.0), float3(1.0 / pq_m1));

    return L * pq_C; // returns cd/m^2
}

float3 PQEncode(float3 image)
{
    float3 L = image / pq_C;
    float3 Lm = pow(max(L, 0.0), float3(pq_m1));
    float3 N = (pq_c1 + pq_c2 * Lm) / (1.0 + pq_c3 * Lm);
    image = pow(N, float3(pq_m2));

    return clamp(image, float3(0), float3(1));
}

// The previous output, resampled with a Catmull-Rom filter.
float4 sample_previous_output(float2 pos)
{
    uint width, height;
    TEX_ASVGF_TAA_B.GetDimensions(width, height);

    float2 sample_loc[3];
    float2 sample_weight[3];
    BicubicCatmullRom(pos, float2(width, height), sample_loc, sample_weight);

    float4 result = float4(0);
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            result += TEX_ASVGF_TAA_B.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT],
                float2(sample_loc[j].x, sample_loc[i].y), 0) * sample_weight[j].x * sample_weight[i].y;
        }
    }
    return result;
}

// Preload the color data into groupshared memory, convert to PQ space
// Also preload the 2D motion vectors
void preload(uint groupIndex, int2 group_base, int2 group_size)
{
    int2 preload_size = min(group_size + int2(FILTER_RADIUS * 3), SHARED_SIZE);

    for(uint linear_idx = groupIndex; linear_idx < uint(preload_size.x * preload_size.y); linear_idx += GROUP_SIZE * GROUP_SIZE)
    {
        // Convert the linear index to 2D index in a (preload_size x preload_size) virtual group
        float t = (float(linear_idx) + 0.5) / float(preload_size.x);
        int xx = int(floor(frac(t) * float(preload_size.x)));
        int yy = int(floor(t));

        // Load
        int2 ipos = group_base + int2(xx, yy) - int2(FILTER_RADIUS);
        ipos = clamp(ipos, int2(0), int2(global_ubo.width - 1, global_ubo.height - 1));
        float4 color = TEX_FLAT_COLOR.Load(int3(ipos, 0));
        float3 color_pq = PQEncode(color.rgb);
        float2 motion = TEX_FLAT_MOTION.Load(int3(ipos, 0)).xy;

        // Store
        s_color_pq[yy][xx] = packHalf4x16(float4(color_pq, color.a));
        s_motion[yy][xx] = packHalf2x16(motion);
    }
}

void get_shared_color(int2 pos, int2 group_base, out float3 color_pq, out int checkerboard_flags)
{
    int2 addr = pos - group_base + int2(FILTER_RADIUS);

    float4 data = unpackHalf4x16(s_color_pq[addr.y][addr.x]);

    color_pq = data.rgb;
    checkerboard_flags = int(data.a);
}

float2 get_shared_motion(int2 pos, int2 group_base)
{
    int2 addr = pos - group_base + int2(FILTER_RADIUS);

    return unpackHalf2x16(s_motion[addr.y][addr.x]);
}

void get_moments(int2 pos, int2 group_base, int r, out float3 mom1, out float3 mom2)
{
    mom1 = float3(0.0);
    mom2 = float3(0.0);

    for(int yy = -r; yy <= r; yy++)
    {
        for(int xx = -r; xx <= r; xx++)
        {
            if(xx == 0 && yy == 0)
                continue;

            int2 p = pos + int2(xx, yy);
            float3 c;
            int checkerboard_flags;
            get_shared_color(p, group_base, c, checkerboard_flags);

            mom1 += c.rgb;
            mom2 += c.rgb * c.rgb;
        }
    }
}

float get_sample_weight(float2 delta, float scale)
{
    return clamp(1 - scale * dot(delta, delta), 0, 1);
}

float2 hires_to_lores(int2 ipos)
{
    float2 input_size = float2(global_ubo.width, global_ubo.height);
    float2 output_size = float2(global_ubo.taa_output_width, global_ubo.taa_output_height);

    return (float2(ipos) + float2(0.5)) * (input_size / output_size) - float2(0.5) - global_ubo.sub_pixel_jitter;
}

[shader("compute")]
[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void taau(uint3 dispatchID : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    int2 ipos = int2(dispatchID.xy);

    int2 group_base_hires = int2(groupID.xy) * GROUP_SIZE;
    int2 group_base_lores = int2(hires_to_lores(group_base_hires));
    int2 group_bottomright_hires = int2(groupID.xy) * GROUP_SIZE + int2(GROUP_SIZE - 1);
    int2 group_bottomright_lores = int2(hires_to_lores(group_bottomright_hires));

    preload(groupIndex, group_base_lores, group_bottomright_lores - group_base_lores + int2(1));
    GroupMemoryBarrierWithGroupSync();

    if (ipos.x >= global_ubo.taa_output_width || ipos.y >= global_ubo.taa_output_height)
    {
        IMG_TAA_OUTPUT.Store(ipos, float4(0));
        return;
    }

    // Calculate position in the render buffer (at the lower render resolution)
    float2 nearest_render_pos = hires_to_lores(ipos);
    int2 int_render_pos = int2(round(nearest_render_pos.x), round(nearest_render_pos.y));
    int_render_pos = clamp(int_render_pos, int2(0), int2(global_ubo.width - 1, global_ubo.height - 1));

    float3 color_center;
    int checkerboard_flags;
    get_shared_color(int_render_pos, group_base_lores, color_center, checkerboard_flags);

    float3 color_output = color_center;
    float3 linear_color_output;

    if(global_ubo.flt_taa != AA_MODE_OFF)
    {
        // Regular TAA/TAAU mode

        float3 mom1;
        float3 mom2;

        int num_pix;

        // Obtain the color moments for the surrounding pixels.
        get_moments(int_render_pos, group_base_lores, FILTER_RADIUS, mom1, mom2);
        num_pix = 9;

        // Remove or reduce sparkles by clamping the color of the center pixel to its surroundings
        if(global_ubo.flt_taa_anti_sparkle > 0)
        {
            // Custom curve to make perceived blurriness depend on the cvar in a roughly linear way
            float scale = pow(min(1.0, global_ubo.flt_taa_anti_sparkle), -0.25);

            color_center = min(color_center, scale * mom1 / (num_pix - 1));
        }

        mom1 += color_center;
        mom2 += color_center * color_center;

        mom1 /= float(num_pix);
        mom2 /= float(num_pix);

        // Find the longest motion vector in a 3x3 window
        float2 motion;
        {
            float len = -1;
            const int r = 1;
            for(int yy = -r; yy <= r; yy++) {
                for(int xx = -r; xx <= r; xx++) {
                    int2 p = int_render_pos + int2(xx, yy);
                    float2 m = get_shared_motion(p, group_base_lores);
                    float l = dot(m, m);
                    if(l > len) {
                        len = l;
                        motion = m;
                    }

                }
            }
        }

        // Calculate the previous position, taking into account that the previous frame output can have different size from the current frame
        float2 pos_prev = ((float2(ipos) + float2(0.5)) / float2(global_ubo.taa_output_width, global_ubo.taa_output_height) + motion.xy)
            * float2(global_ubo.prev_taa_output_width, global_ubo.prev_taa_output_height);

        // Scale the motion for the weight calculation below
        motion *= float2(global_ubo.taa_output_width, global_ubo.taa_output_height);

        if(all((int2(pos_prev) >= int2(1)))
        && all((int2(pos_prev) < int2(global_ubo.taa_output_width, global_ubo.taa_output_height) - 1)))
        {
            // Motion vector was valid - sample the previous frame
            float3 color_prev = sample_previous_output(pos_prev).rgb;

            if(!any(isnan(color_prev)))
            {
                // If enabled, apply neighbourhood color clamping (NCC)
                if(global_ubo.flt_taa_variance > 0)
                {
                    float variance_scale = global_ubo.flt_taa_variance;

                    if(checkerboard_flags == (CHECKERBOARD_FLAG_REFLECTION | CHECKERBOARD_FLAG_REFRACTION))
                        variance_scale *= 2;

                    float3 sigma = sqrt(max(float3(0), mom2 - mom1 * mom1));
                    float3 mi = mom1 - sigma * variance_scale;
                    float3 ma = mom1 + sigma * variance_scale;

                    color_prev = clamp(color_prev, mi, ma);
                }

                // Mix the new color with the clamped previous color
                float motion_weight = smoothstep(0, 1.0f, sqrt(dot(motion, motion)));
                float sample_weight = get_sample_weight(nearest_render_pos - int_render_pos, global_ubo.taa_output_width * global_ubo.inv_width);
                float pixel_weight = max(motion_weight, sample_weight) * 0.1f;
                pixel_weight = clamp(pixel_weight, 0, 1);
                color_output = lerp(color_prev, color_center, pixel_weight);
            }
        }

        linear_color_output = PQDecode(color_output);
    }
    else
    {
        linear_color_output = PQDecode(color_output);
    }

    bool is_readback_pixel = all((ipos == int2(global_ubo.unscaled_width / 2, global_ubo.unscaled_height / 2)));
    if(is_readback_pixel)
    {
        q2_readback[0].hdr_color = linear_color_output;
    }

    IMG_ASVGF_TAA_A.Store(ipos, float4(color_output, 0));
    IMG_TAA_OUTPUT.Store(ipos, float4(linear_color_output, 1));
}
