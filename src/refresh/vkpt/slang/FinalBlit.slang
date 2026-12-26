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

// The final blit: a full-screen quad that puts the finished frame on the
// swapchain, with a Lanczos filter when it has to be rescaled, the underwater
// warp, and the debug lines on top.

#include "Q2SceneBindings.h"

static const float Q2_PI = 3.14159265358979;

// FinalBlitPushConstants_t in draw.c.
struct FinalBlitPushConstants
{
    float2 input_dimensions; // the part of the image that holds the frame
    float2 image_dimensions; // the whole image
    uint filtered;
    uint warped;
    float time;
    float ui_color_scale;
};

[[vk::binding(0, Q2_SET_PASS)]] Texture2D<float4> gBlitInput;
[[vk::binding(1, Q2_SET_PASS)]] Texture2D<float4> gBlitDebugLines;
[[vk::binding(2, Q2_SET_PASS)]] SamplerState gBlitSampler; // linear
[[vk::binding(3, Q2_SET_PASS)]] SamplerState gBlitLinesSampler; // nearest
[[vk::push_constant]] ConstantBuffer<FinalBlitPushConstants> gPushConstants;

struct FinalBlitVarying
{
    float4 position : SV_Position;
    float2 tex_coord : TEXCOORD0;
};

[shader("vertex")]
FinalBlitVarying finalBlitVs(uint vertex : SV_VertexID)
{
    float2 corner = float2(vertex >> 1, 1 - (vertex & 1)); // (0,1) (0,0) (1,1) (1,0)

    FinalBlitVarying o;
    o.position = float4(corner.x * 2 - 1, 1 - corner.y * 2, 0, 1);
    o.tex_coord = corner;
    return o;
}

// semi-vector form of the ternary operator: (f == val) ? eq : neq
float2 v_sel(float2 f, float val, float eq, float2 neq)
{
    float2 result;
    result.x = (f.x == val) ? eq : neq.x;
    result.y = (f.y == val) ? eq : neq.y;
    return result;
}

float3 filter_lanczos(Texture2D<float4> img, float2 uv)
{
    uint width, height;
    img.GetDimensions(width, height);
    float2 size = float2(width, height);
    
    // Lanczos 3
    float2 UV = uv.xy * size;
    float2 tc = floor(UV - 0.5) + 0.5;
    float2 f = UV - tc + 2;

    // compute at f, f-1, f-2, f-3, f-4, and f-5 using trig angle addition
    float2 fpi = f * Q2_PI, fpi3 = f * (Q2_PI / 3.0);
    float2 sinfpi = sin(fpi), sinfpi3 = sin(fpi3), cosfpi3 = cos(fpi3);
    float r3 = sqrt(3.0);
    float2 w0 = v_sel(f, 0.0, Q2_PI * Q2_PI * 1.0 / 3.0, (sinfpi *       sinfpi3) / (f       * f));
    float2 w1 = v_sel(f, 1.0, Q2_PI * Q2_PI * 2.0 / 3.0, (-sinfpi * (sinfpi3 - r3 * cosfpi3)) / ((f - 1.0)*(f - 1.0)));
    float2 w2 = v_sel(f, 2.0, Q2_PI * Q2_PI * 2.0 / 3.0, (sinfpi * (-sinfpi3 - r3 * cosfpi3)) / ((f - 2.0)*(f - 2.0)));
    float2 w3 = v_sel(f, 3.0, Q2_PI * Q2_PI * 2.0 / 3.0, (-sinfpi * (-2.0*sinfpi3)) / ((f - 3.0)*(f - 3.0)));
    float2 w4 = v_sel(f, 4.0, Q2_PI * Q2_PI * 2.0 / 3.0, (sinfpi * (-sinfpi3 + r3 * cosfpi3)) / ((f - 4.0)*(f - 4.0)));
    float2 w5 = v_sel(f, 5.0, Q2_PI * Q2_PI * 2.0 / 3.0, (-sinfpi * (sinfpi3 + r3 * cosfpi3)) / ((f - 5.0)*(f - 5.0)));

    // use bilinear texture weights to merge center two samples in each dimension
    float2 Weight[5];
    Weight[0] = w0;
    Weight[1] = w1;
    Weight[2] = w2 + w3;
    Weight[3] = w4;
    Weight[4] = w5;

    float2 invTextureSize = 1.0 / size;

    float2 Sample[5];
    Sample[0] = invTextureSize * (tc - 2);
    Sample[1] = invTextureSize * (tc - 1);
    Sample[2] = invTextureSize * (tc + w3 / Weight[2]);
    Sample[3] = invTextureSize * (tc + 2);
    Sample[4] = invTextureSize * (tc + 3);

    float4 o_rgba = float4(0);

    // 5x5 footprint with corners dropped to give 13 texture taps
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[0].x, Sample[2].y), 0).rgb, 1.0) * Weight[0].x * Weight[2].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[1].x, Sample[1].y), 0).rgb, 1.0) * Weight[1].x * Weight[1].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[1].x, Sample[2].y), 0).rgb, 1.0) * Weight[1].x * Weight[2].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[1].x, Sample[3].y), 0).rgb, 1.0) * Weight[1].x * Weight[3].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[2].x, Sample[0].y), 0).rgb, 1.0) * Weight[2].x * Weight[0].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[2].x, Sample[1].y), 0).rgb, 1.0) * Weight[2].x * Weight[1].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[2].x, Sample[2].y), 0).rgb, 1.0) * Weight[2].x * Weight[2].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[2].x, Sample[3].y), 0).rgb, 1.0) * Weight[2].x * Weight[3].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[2].x, Sample[4].y), 0).rgb, 1.0) * Weight[2].x * Weight[4].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[3].x, Sample[1].y), 0).rgb, 1.0) * Weight[3].x * Weight[1].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[3].x, Sample[2].y), 0).rgb, 1.0) * Weight[3].x * Weight[2].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[3].x, Sample[3].y), 0).rgb, 1.0) * Weight[3].x * Weight[3].y;
    o_rgba += float4(img.SampleLevel(gBlitSampler, float2(Sample[4].x, Sample[2].y), 0).rgb, 1.0) * Weight[4].x * Weight[2].y;

    return o_rgba.rgb / o_rgba.w;
}

[shader("fragment")]
float4 finalBlitFs(FinalBlitVarying i) : SV_Target
{
    float2 uv = i.tex_coord;

    if (gPushConstants.warped != 0)
    {
        uv += 0.00666 * sin(uv.yx * (Q2_PI * 10) + gPushConstants.time);
        // Warping pushes 'uv' outside the rendered area near the borders, so clamp it
        float2 input_dim_inv = 1.0 / gPushConstants.input_dimensions;
        uv = clamp(uv, 0.5 * input_dim_inv, 1.0 - 1.5 * input_dim_inv);
    }

    uv *= gPushConstants.input_dimensions / gPushConstants.image_dimensions;

    float3 color;
    if (gPushConstants.filtered != 0)
        color = filter_lanczos(gBlitInput, uv);
    else
        color = gBlitInput.SampleLevel(gBlitSampler, uv, 0).rgb;

    float4 lines = gBlitDebugLines.SampleLevel(gBlitLinesSampler, i.tex_coord, 0);
    color = color * (1 - lines.a) + lines.rgb * gPushConstants.ui_color_scale;

    return float4(color, 1);
}
