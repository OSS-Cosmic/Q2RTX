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
#include "Lib/Projection.h"

/*
// ========================================================================== //

Q2RTX uses a novel rendering algorithm for reflections and refractions,
and for splitting the workload between two GPUs in an SLI configuration.

The frame is separated into two checkerboard fields, one with even pixels
and another with odd pixels, like this:
    eoeoeoeo
    oeoeoeoe
    eoeoeoeo
    oeoeoeoe

The pixels from the whole frame are then moved to either left and right parts
of the frame (single-GPU case) or processed by separate GPUs (dual-GPU case).
Each half is a dense image containing only one checkerboard field, like so:
    eeee   oooo
    eeee   oooo
    eeee   oooo
    eeee   oooo

The benefits of separating the frame like this are:

  1. In the dual-GPU case, each GPU has information about the entire image,
     albeit a bit low-res. That makes it possible to run spatial filters,
     in particular the denoisers, on each GPU separately, and then combine
     the final colors after compositing. This helps us distribute a very
     large part of the frame workload between the GPUs, and minimize
     cross-GPU data transfers - compared to a case when we would transfer
     all the lighting channels before denoising and run denoising in full
     resolution on a single GPU.

  2. We can split the reflection and refraction light paths between the fields.
     For example, the even field traces only the reflection rays, and replaces
     the parameters of the primary surface (normal, albedo) with the parameters
     of the reflected surface. The odd field traces only the refraction rays
     and does the same with surface parameters. As a result, the denoisers
     on each field only see one "primary" surface - either reflected or
     refracted, and that surface is continuous, so it can be efficiently
     filtered across. Later, the checkerboard fields are interleaved and
     slightly blurred to remove the visible checkerboard pattern (this shader).
     To get a more complete sampling of the reflection and refraction light
     paths, the assignment of fields to left and right half-frames (or GPUs)
     is flipped on every frame. This also makes the reference mode converge
     on a complete, non-checkerboarded image without spatial filtering.

This shader takes the input images (color and motion vectors) that contain
de-interleaved checkerboard fields in the left and right parts and interleaves
them into "flat" images. In dual-GPU case, there is a cross-GPU copy happening
right before this shader is invoked, see function `vkpt_interleave`.

  - Color is either passed through or blurred with a cross-shaped 3x3 filter,
    depending on whether the material in that pixel is checkerboarded (water
    or glass)

  - Motion vectors are passed through and are necessary for temporal AA

// ========================================================================== //
*/

int2 get_input_position(uint2 dispatchID, out int other_side_offset)
{
    int2 pos;

    pos.x = int(dispatchID.x / 2);
    pos.y = int(dispatchID.y);

    int px = int(dispatchID.x & 1);
    int py = int(dispatchID.y & 1);

    other_side_offset = global_ubo.width / 2;

    bool is_even_checkerboard = px == py;
    if(global_ubo.pt_swap_checkerboard != 0)
        is_even_checkerboard = !is_even_checkerboard;

    if (!is_even_checkerboard)
    {
        pos.x += global_ubo.width / 2;
        other_side_offset = -other_side_offset;
    }

    return pos;
}

float4 safe_load(int2 pos)
{
    if(pos.x < 0 || pos.y < 0 || pos.x >= global_ubo.width || pos.y >= global_ubo.height)
        return float4(0);

    return TEX_ASVGF_COLOR.Load(int3(pos, 0));
}

// Q2RTX stores radial distance along the primary ray. The upscaler expects finite,
// non-inverted device depth in [0, 1]. Reconstruct the view position through
// the same projection the path tracer used to get a real view-space Z
// (projection_fov_scale is zero for the rectilinear projection, so it cannot
// undo the radial term), then apply the perspective depth mapping explicitly.
// global_ubo.P is not usable here: its z row is not a [0, 1] raster mapping.
// The planes match vkpt_refdef.z_near/z_far.
float radial_distance_to_device_depth(float dist, int2 pixel)
{
    const float z_near = 1.0;
    const float z_far = 4096.0;
    float2 screen_pos = (float2(pixel) + 0.5) / float2(global_ubo.width, global_ubo.height);
    ProjectionParams params;
    params.P = global_ubo.P;
    params.invP = global_ubo.invP;
    params.projection_fov_scale = global_ubo.projection_fov_scale;
    params.cylindrical_hfov = global_ubo.cylindrical_hfov;
    params.pt_projection = global_ubo.pt_projection;
    float view_z = max(projection_screen_to_view(params, screen_pos, dist).z, z_near);
    return clamp((z_far * (view_z - z_near)) / ((z_far - z_near) * view_z), 0.0, 1.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void interleave(uint3 dispatchID : SV_DispatchThreadID)
{
    int other_side_offset;
    int2 ipos = get_input_position(dispatchID.xy, other_side_offset);
    int2 opos = int2(dispatchID.xy);

    if (opos.x >= global_ubo.width || opos.y >= global_ubo.height)
    {
        // Outside the active render rectangle: leave neutral values in every
        // image that a display-sized consumer (the upscaler, TAA) may read.
        IMG_FLAT_COLOR.Store(opos, float4(0));
        IMG_FLAT_MOTION.Store(opos, float4(0));
        IMG_UPSCALE_DEPTH.Store(opos, 1.0);
        IMG_UPSCALE_REACTIVE_MASK.Store(opos, 0);
        IMG_UPSCALE_COMPOSITION_MASK.Store(opos, 0);
        return;
    }

    float4 center = TEX_ASVGF_COLOR.Load(int3(ipos, 0));
    float4 color;
    bool use_center_mv = true;
    int checkerboard_flags = int(center.a);
    bool is_checkerboarded_surface = (global_ubo.flt_enable != 0) && (countbits(checkerboard_flags & CHECKERBOARD_FLAG_FIELD_MASK) > 1);

    // The alpha channel encodes whether the material uses checkerboard reflections and refractions.
    // Don't do the filter if there is no checkerboarding - which improves sharpness and reduces sparkles.
    if(is_checkerboarded_surface)
    {
        float4 a = safe_load(ipos + int2(other_side_offset, 1));
        float4 b = safe_load(ipos + int2(other_side_offset, -1));
        float4 c = safe_load(ipos + int2(other_side_offset, 0));
        float4 d = safe_load(ipos + int2(other_side_offset + (((opos.x & 1) != 0) ? 1 : -1), 0));

        if(dispatchID.x == 0 || dispatchID.x == global_ubo.width - 1)
        {
            c = float4(0);
            d = float4(0);
        }

        float4 neighbors = (a + b + c + d) * 0.25;

        // Make sure that transparent surfaces contain motion vectors for the brightest component
        // (reflection or refraction), not a lerp of both. Helps with TAA quality.
        int2 other_pos = ipos + int2(other_side_offset, 0);
        if(other_pos.x >= 0 && other_pos.x < global_ubo.width &&
            luminance(neighbors.rgb) > luminance(center.rgb))
            use_center_mv = false;

        // That choice is a per-pixel comparison of noisy radiance, so it flips from
        // frame to frame. TAA tolerates it, the upscaler does not: it would see the motion
        // vector and depth of a pixel swap between the reflected and the refracted
        // surface every frame. Stay on this pixel's own field instead.
        if(global_ubo.upscaler_enabled != 0)
            use_center_mv = true;

        // Blend the color, not the checkerboard flags.
        color.rgb = lerp(center.rgb, neighbors.rgb, 0.5);
        color.a = center.a;
    }
    else
    {
        color = center;
    }

    IMG_FLAT_COLOR.Store(opos, color);

    int2 selected_ipos = use_center_mv ? ipos : ipos + int2(other_side_offset, 0);
    int selected_flags = use_center_mv
        ? checkerboard_flags
        : int(TEX_ASVGF_COLOR.Load(int3(selected_ipos, 0)).a);
    float view_distance = TEX_PT_VIEW_DEPTH_A.Load(int3(selected_ipos, 0)).x;
    bool real_hit = abs(view_distance) > 0.0 && abs(view_distance) < float(PRIMARY_RAY_T_MAX);
    float device_depth = real_hit
        ? radial_distance_to_device_depth(abs(view_distance), opos)
        : 1.0;

    float4 transparent = TEX_PT_TRANSPARENT.Load(int3(selected_ipos, 0));
    float transparency_mask = real_hit ? clamp(transparent.a, 0.0, 1.0) : 0.0;
    bool split_surface = (selected_flags & (CHECKERBOARD_FLAG_REFLECTION | CHECKERBOARD_FLAG_REFRACTION)) != 0;

    // The reactive mask drives the upscaler's accumulation to zero and disables its
    // anti-flicker pass, so it carries alpha-blended coverage only, and never a
    // value near one. Reflective and refractive surfaces - whose shading does not
    // follow their motion vectors - belong on the transparency & composition mask,
    // which only relaxes the locks and the color clamp.
    float reactive_mask = min(transparency_mask, 0.9);
    float composition_mask = max(transparency_mask,
        split_surface ? clamp(global_ubo.flt_upscale_reflection_tc, 0.0, 1.0) : 0.0);

    IMG_UPSCALE_DEPTH.Store(opos, device_depth);
    IMG_UPSCALE_REACTIVE_MASK.Store(opos, reactive_mask);
    IMG_UPSCALE_COMPOSITION_MASK.Store(opos, composition_mask);

    IMG_FLAT_MOTION.Store(opos, TEX_PT_MOTION.Load(int3(selected_ipos, 0)));
}
