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

import Q2Scene;
#include "Q2SceneNames.h"

struct BloomBlurPushConstants
{
    float pixstep_x;
    float pixstep_y;
    float argument_scale;
    float normalization_scale;
    int num_samples;
    int direction; // 0: horizontal, 1: vertical
};
[[vk::push_constant]] ConstantBuffer<BloomBlurPushConstants> gPushConstants;

float2 img_to_uv(float2 ipos)
{
    float2 uv = ipos / float2(global_ubo.taa_image_width / 4, global_ubo.taa_image_height / 4);

    return uv;
}

float4 load_input(int2 ipos)
{
    if (gPushConstants.direction == 0)
        return TEX_BLOOM_VBLUR.Load(int3(ipos, 0));
    else
        return TEX_BLOOM_HBLUR.Load(int3(ipos, 0));
}

float4 fetch_input(float2 uv)
{
    if (gPushConstants.direction == 0)
        return TEX_BLOOM_VBLUR.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_CLAMP], uv, 0);
    else
        return TEX_BLOOM_HBLUR.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_CLAMP], uv, 0);
}

void write_output(int2 ipos, float4 o)
{
    if (gPushConstants.direction == 0)
        IMG_BLOOM_HBLUR.Store(ipos, o);
    else
        IMG_BLOOM_VBLUR.Store(ipos, o);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void bloomBlur(uint3 dispatchID : SV_DispatchThreadID)
{
    int2 ipos = int2(dispatchID.xy);
    int2 bloom_extent = int2(global_ubo.taa_output_width / 4, global_ubo.taa_output_height / 4);

    if(any((ipos >= bloom_extent)))
    {
        write_output(ipos, float4(0));
        return;
    }

    float2 bloom_sample_extent = float2(bloom_extent) - float2(0.5);

    const float2 pixstep = float2(gPushConstants.pixstep_x, gPushConstants.pixstep_y);

    float4 bloom_input = load_input(ipos);

    if (any(isnan(bloom_input)) || any(isinf(bloom_input))) {
        write_output(ipos, float4(0, 0, 0, 1));
        return;
    }

    float3 result = bloom_input.rgb;

    float x;
    for(x = 1; x < gPushConstants.num_samples; x += 2) {
        float w1 = exp(pow(x, 2) * gPushConstants.argument_scale);
        float w2 = exp(pow(x + 1.0, 2) * gPushConstants.argument_scale);

        float w12 = w1 + w2;
        float p = w2 / w12;
        float2 offset = pixstep * (x + p);

        float2 pos1 = clamp(float2(ipos) + float2(0.5) + offset, float2(0.0), bloom_sample_extent);
        float2 pos2 = clamp(float2(ipos) + float2(0.5) - offset, float2(0.0), bloom_sample_extent);

        float2 uv1 = img_to_uv(pos1);
        float2 uv2 = img_to_uv(pos2);

        float3 pix;

        pix = fetch_input(uv1).rgb;
        if (any(isnan(pix))) {
            pix = float3(0);
        }
        result += pix * w12;

        pix = fetch_input(uv2).rgb;
        if (any(isnan(pix))) {
            pix = float3(0);
        }
        result += pix * w12;
    }

    result *= gPushConstants.normalization_scale;

    write_output(ipos, float4(result.r, result.g, result.b, bloom_input.a));
}
