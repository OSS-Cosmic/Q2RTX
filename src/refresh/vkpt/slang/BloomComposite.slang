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

float2 img_to_uv(int2 ipos)
{
    float2 uv = (float2(ipos) + float2(0.5, 0.5)) / float2(global_ubo.taa_image_width, global_ubo.taa_image_height);
    uv = clamp(uv, 0, 1);
    return uv;
}

// blend BLOOM_VBLUR (src, quarter res) + BLOOM_INPUT (dst, full res) -> TAA_OUTPUT
[shader("compute")]
[numthreads(16, 16, 1)]
void bloomComposite(uint3 dispatchID : SV_DispatchThreadID)
{
    int2 ipos = int2(dispatchID.xy);
    if(any((ipos >= int2(global_ubo.taa_output_width, global_ubo.taa_output_height))))
        return;

    float2 uv = img_to_uv(ipos);

    float4 src = TEX_BLOOM_VBLUR.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_CLAMP], uv, 0);
    float4 dst = TEX_TAA_OUTPUT.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], uv, 0);

    if (any(isnan(dst)) || any(isinf(dst))) {
        return;
    }

    src.a = 0.f;
    dst.a = 1.f;

    const float4 blend_factor = float4(global_ubo.bloom_intensity);

    float4 result = src * blend_factor + dst * (float4(1.0) - blend_factor);
    IMG_TAA_OUTPUT.Store(ipos, result);
}
