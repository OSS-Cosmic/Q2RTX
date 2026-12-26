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
#include "Lib/Utils.h"
#include "Lib/Brdf.h"

// ========================================================================== //
// This shader performs compositing of lighting calculations into the final
// color, when the denoiser is disabled (flt_enable = 0).
// ========================================================================== //

[shader("compute")]
[numthreads(16, 16, 1)]
void compositing(uint3 dispatchID : SV_DispatchThreadID)
{
    int2 ipos = int2(dispatchID.xy);
    if(any((ipos >= int2(global_ubo.current_gpu_slice_width, global_ubo.height))))
        return;

    // Load the surface parameters
    int checkerboard_flags = int(TEX_PT_VIEW_DIRECTION.Load(int3(ipos, 0)).w);

    // Load the lighting info
    float3 low_freq = TEX_PT_COLOR_LF_SH.Load(int3(ipos, 0)).rgb;
    float3 high_freq = unpackRGBE(TEX_PT_COLOR_HF.Load(int3(ipos, 0)).x);
    float3 specular = unpackRGBE(TEX_PT_COLOR_SPEC.Load(int3(ipos, 0)).x);
    float3 throughput = TEX_PT_THROUGHPUT.Load(int3(ipos, 0)).rgb;

    low_freq /= STORAGE_SCALE_LF;
    high_freq /= STORAGE_SCALE_HF;
    specular /= STORAGE_SCALE_SPEC;

    // Load the other image channels
    float3 base_color = TEX_PT_BASE_COLOR_A.Load(int3(ipos, 0)).rgb;
    float2 metal_rough = TEX_PT_METALLIC_A.Load(int3(ipos, 0)).rg;
    float4 transparent = TEX_PT_TRANSPARENT.Load(int3(ipos, 0));

    // Composite
    CompositeParams params;
    params.flt_enable = global_ubo.flt_enable;
    params.flt_fixed_albedo = global_ubo.flt_fixed_albedo;
    params.flt_scale_lf = global_ubo.flt_scale_lf;
    params.flt_scale_hf = global_ubo.flt_scale_hf;
    params.flt_scale_spec = global_ubo.flt_scale_spec;
    params.flt_scale_overlay = global_ubo.flt_scale_overlay;
    float3 final_color = composite_color(params, base_color.rgb, metal_rough.r, throughput, low_freq, high_freq, specular, transparent);

    final_color *= STORAGE_SCALE_HDR;

    IMG_ASVGF_COLOR.Store(ipos, float4(final_color, checkerboard_flags));
}
