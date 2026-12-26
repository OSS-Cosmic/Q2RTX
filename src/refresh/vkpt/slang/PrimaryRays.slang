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
#include "Lib/PathTracer.h"
#include "Lib/Projection.h"

// ========================================================================== //
// This rgen shader shoots primary rays from the camera and stores various
// parameters of the primary surface into the visibility buffer and G-buffer
// textures.
//
// See `path_tracer.h` for an overview of the path tracer.
// ========================================================================== //

Ray
get_primary_ray(float2 screen_pos)
{
    float3 view_dir = projection_screen_to_view(get_projection(false), screen_pos, 1);
    view_dir = normalize((mul(global_ubo.invV, float4(view_dir, 0))).xyz);

    Ray ray;
    ray.origin = float3(0);
    ray.direction = view_dir;
    ray.t_min = 0;
    ray.t_max = PRIMARY_RAY_T_MAX;

    if(global_ubo.pt_aperture > 0)
    {
        // Camera basis

        float3 right = matrix_column(global_ubo.invV, 0);
        float3 up = matrix_column(global_ubo.invV, 1);
        float3 forward = matrix_column(global_ubo.invV, 2);

        // Find the intersection of the focal plane with the ray.

        float distance = global_ubo.pt_focus / dot(view_dir, forward);
        float3 focal_point = view_dir * distance;

        // Offset the ray origin in the focal plane to simulate aperture.

        float2 uv = float2(get_rng(RNG_PRIMARY_APERTURE_X), get_rng(RNG_PRIMARY_APERTURE_Y));
        float2 planar_offset;

        if(global_ubo.pt_aperture_type < 3)
        {
            planar_offset = sample_disk(uv);
        }
        else
        {
            float tri = uv.x * global_ubo.pt_aperture_type;
            uv.x = frac(tri);
            tri = floor(tri);

            float3 bary = sample_triangle(uv);
            float section_angle = 2 * M_PI / global_ubo.pt_aperture_type;
            float a1 = section_angle * (tri + global_ubo.pt_aperture_angle    );
            float a2 = section_angle * (tri + global_ubo.pt_aperture_angle + 1);

            float2 v1 = float2(cos(a1), sin(a1));
            float2 v2 = float2(cos(a2), sin(a2));
            planar_offset = bary.x * v1 + bary.y * v2; // + bary.z * v0, where v0 is (0, 0)
        }

        planar_offset *= global_ubo.pt_aperture;
        float3 offset = planar_offset.x * right + planar_offset.y * up;

        ray.origin = offset;
        ray.direction = normalize(focal_point - ray.origin);
    }

    ray.origin += global_ubo.cam_pos.xyz;

    return ray;
}

void generate_rng_seed(int2 ipos, bool is_odd_checkerboard)
{
    int frame_num = global_ubo.current_frame_idx;

    uint frame_offset = frame_num / NUM_BLUE_NOISE_TEX;

    rng_seed = 0;
    rng_seed |= (uint(ipos.x + frame_offset) % BLUE_NOISE_RES) << RNG_SEED_SHIFT_X;
    rng_seed |= (uint(ipos.y + (frame_offset << 4)) % BLUE_NOISE_RES) << RNG_SEED_SHIFT_Y;
    rng_seed |= uint(is_odd_checkerboard) << RNG_SEED_SHIFT_ISODD;
    rng_seed |= uint(frame_num) << RNG_SEED_SHIFT_FRAME;

    IMG_ASVGF_RNG_SEED_A.Store(ipos, rng_seed);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void primaryRays(uint3 dispatchID : SV_DispatchThreadID)
{
    int2 ipos = int2(dispatchID.xy);
    // The last groups reach past the field where its width is not a multiple of
    // the group size: the first field would write into the second.
    if(any(ipos >= int2(global_ubo.width / 2, global_ubo.height)))
        return;
    if(dispatchID.z != 0)
        ipos.x += global_ubo.width / 2;

    bool is_odd_checkerboard = dispatchID.z != 0;

    generate_rng_seed(ipos, is_odd_checkerboard);

    float3 position;
    float3 direction;

    float2 pixel_offset;
    if(global_ubo.flt_taa == AA_MODE_TAA)
    {
        // Photo mode or legacy TAA - use higher quality sampling
        pixel_offset = float2(get_rng(RNG_PRIMARY_OFF_X), get_rng(RNG_PRIMARY_OFF_Y));
        pixel_offset -= float2(0.5);
    }
    else
    {
        // Real-time mode - use predictable sampling for TAAU
        pixel_offset = global_ubo.sub_pixel_jitter;
    }

    const int2 image_position = get_image_position(dispatchID);
    const float2 pixel_center = float2(image_position) + float2(0.5);
    const float2 inUV = (pixel_center + pixel_offset) / float2(q2_frame_size());

    Ray ray = get_primary_ray(inUV);

    bool is_readback_pixel = all((ipos == int2(global_ubo.width / 4, global_ubo.height / 2)));
    if(is_readback_pixel)
    {
        // this needs to happen somewhere...
        q2_readback[0].sun_luminance = sun_color_ubo.sun_luminance;
        q2_readback[0].sky_luminance = sun_color_ubo.sky_luminance;
    }

    GeometryHit hit;
    {
        int cull_mask = PRIMARY_RAY_CULL_MASK;

        if(global_ubo.pt_show_sky != 0)
            cull_mask |= AS_FLAG_CUSTOM_SKY;

        hit = trace_geometry_ray(ray, true, cull_mask);
    }

    Triangle tri = {};

    if (hit.found)
    {
        ray.t_max = hit.hit_distance;
         tri = get_hit_triangle(hit);
    }

    float4 effects = trace_effects_ray(ray, int2(dispatchID.xy));

    direction = ray.direction;

    // If the primary ray didn't hit anything, or it hit a sky polygon and pt_show_sky is disabled,
    // store the sky color and motion vectors. Doesn't apply to gradient samples because their rays intentionally miss.
    if(!hit.found || is_sky(tri.material_id) && (global_ubo.pt_show_sky == 0))
    {
        float3 env = env_map(ray.direction, false);
        env *= global_ubo.pt_env_scale;

        float4 transparent = alpha_blend(effects, float4(env, 1));

        if(is_readback_pixel)
        {
            q2_readback[0].material = ~0u;
            q2_readback[0].cluster = ~0u;
        }

        // Compute a motion vector for the sky, because we don't want TAA to blur it
        float3 prev_view_dir = (mul(global_ubo.V_prev, float4(direction, 0))).xyz;
        float2 prev_screen_pos;
        float prev_distance;
        projection_view_to_screen(get_projection(true), prev_view_dir, prev_screen_pos, prev_distance);
        float2 motion = prev_screen_pos - inUV;

        // Store an empty surface into the G-buffer
        IMG_PT_NORMAL_A.Store(ipos, 0);
        IMG_PT_GEO_NORMAL_A.Store(ipos, 0);
        IMG_PT_VIEW_DEPTH_A.Store(ipos, PRIMARY_RAY_T_MAX);
        IMG_PT_GODRAYS_THROUGHPUT_DIST.Store(ipos, float4(1, 1, 1, PRIMARY_RAY_T_MAX));
        IMG_PT_VIEW_DIRECTION.Store(ipos, float4(direction, 0));
        IMG_PT_SHADING_POSITION.Store(ipos, float4(global_ubo.cam_pos.xyz + direction * PRIMARY_RAY_T_MAX, 0));
        IMG_PT_MOTION.Store(ipos, float4(motion, 0, 0));
        IMG_PT_VISBUF_PRIM_A.Store(ipos, uint2(0));
        IMG_PT_VISBUF_BARY_A.Store(ipos, float2(0));
        IMG_PT_BASE_COLOR_A.Store(ipos, float4(0));
        IMG_PT_TRANSPARENT.Store(ipos, transparent);
        return;
    }

    float3 bary = q2_bary3(hit.barycentric);

    {
        uint2 vis_buf;
        vis_buf.x = tri.instance_index;
        vis_buf.y = tri.instance_prim;
        IMG_PT_VISBUF_PRIM_A.Store(ipos, vis_buf);
        IMG_PT_VISBUF_BARY_A.Store(ipos, bary.yz);
    }

    if(is_readback_pixel)
    {
        q2_readback[0].material = tri.material_id;
        q2_readback[0].cluster = tri.cluster;
    }

    position       = q2_interpolate(tri.positions, bary);
    float2 tex_coord = q2_interpolate(tri.tex_coords, bary);
    float3 geo_normal = normalize(q2_interpolate(tri.normals, bary));

    float3 flat_normal = normalize(cross(
        tri.positions[1] - tri.positions[0],
        tri.positions[2] - tri.positions[1]));

    float flat_normal_sign = (global_ubo.weapon_left_handed != 0 && (tri.material_id & MATERIAL_FLAG_WEAPON) != 0) ? -1.0 : 1.0;

    if (dot(flat_normal, direction) * flat_normal_sign > 0)
        geo_normal = -geo_normal;

    /* compute view-space derivatives of depth and motion vectors */
    Ray ray_0 = get_primary_ray(inUV);
    Ray ray_x = get_primary_ray(inUV + float2(1.0 / float(global_ubo.width), 0));
    Ray ray_y = get_primary_ray(inUV + float2(0, 1.0 / float(global_ubo.height)));

    float half_cone_angle = sqrt(1.0 - square(min(dot(ray_0.direction, ray_x.direction), dot(ray_0.direction, ray_y.direction))));

    float2 tex_coord_x, tex_coord_y;
    float fwidth_depth;
    compute_anisotropic_texture_gradients(position, flat_normal, ray.direction,
        hit.hit_distance * half_cone_angle, tri.positions,
        tri.tex_coords, tex_coord, tex_coord_x, tex_coord_y, fwidth_depth);

    if(global_ubo.pt_texture_lod_bias != 0)
    {
        tex_coord_x *= pow(2.0, global_ubo.pt_texture_lod_bias);
        tex_coord_y *= pow(2.0, global_ubo.pt_texture_lod_bias);
    }

    float3 pos_ws_curr = position;
    float3 pos_ws_prev = q2_interpolate(tri.positions_prev, bary);

    float2 screen_pos_curr, screen_pos_prev;
    float distance_curr, distance_prev;
    projection_view_to_screen(get_projection(false), (mul(global_ubo.V, float4(pos_ws_curr, 1))).xyz, screen_pos_curr, distance_curr);
    projection_view_to_screen(get_projection(true), (mul(global_ubo.V_prev, float4(pos_ws_prev, 1))).xyz, screen_pos_prev, distance_prev);

    float3 motion;
    motion.xy = screen_pos_prev - screen_pos_curr;
    motion.z = distance_prev - distance_curr;

    IMG_PT_VIEW_DEPTH_A.Store(ipos, distance_curr);
    IMG_PT_MOTION.Store(ipos, float4(motion, fwidth_depth));

    float3 primary_base_color = float3(1);
    float primary_metallic = 0;
    float primary_roughness = 1;
    float3 primary_emissive = float3(0);
    float primary_specular_factor = 1;
    float3 throughput = float3(1);
    float3 normal;

    // Get the primary surface material parameters
    get_material(
        tri,
        bary,
        tex_coord,
        tex_coord_x,
        tex_coord_y,
        -1,
        geo_normal,
        primary_base_color,
        normal,
        primary_metallic,
        primary_roughness,
        primary_emissive,
        primary_specular_factor);

    // Extinction in the primary ray
    if(global_ubo.medium != MEDIUM_NONE)
    {
        throughput *= extinction(global_ubo.medium, length(position - global_ubo.cam_pos.xyz));
    }

    uint material_id = tri.material_id;
    // will be used in case of transparency, to retain difference between TRANSPARENT and TRANSP_MODEL
    // default to TRANSP_MODEL so transparency on other material kind works (needed for eg gunalpha)
    uint transparency_kind = (material_id & MATERIAL_KIND_MASK) == MATERIAL_KIND_TRANSPARENT ? MATERIAL_KIND_TRANSPARENT : MATERIAL_KIND_TRANSP_MODEL;

    if((is_chrome(material_id) || is_screen(material_id) || is_camera(material_id)) && primary_roughness >= MAX_MIRROR_ROUGHNESS || is_transparent(material_id))
    {
        material_id = (material_id & ~MATERIAL_KIND_MASK) | MATERIAL_KIND_REGULAR;
    }

    if(is_camera(material_id) && ((global_ubo.pt_cameras == 0) || (global_ubo.pt_reflect_refract == 0)))
    {
        material_id = (material_id & ~MATERIAL_KIND_MASK) | MATERIAL_KIND_SCREEN;
    }

    int checkerboard_flags = CHECKERBOARD_FLAG_PRIMARY;

    float2 cameraUV = float2(0);
    if(is_camera(material_id))
    {
        if(get_camera_uv(tex_coord, cameraUV))
        {
            throughput *= 2;
            checkerboard_flags = CHECKERBOARD_FLAG_REFRACTION | CHECKERBOARD_FLAG_REFLECTION;
            primary_emissive = float3(0);

            if(is_odd_checkerboard)
            {
                material_id = (material_id & ~MATERIAL_KIND_MASK) | MATERIAL_KIND_SCREEN;
            }
            else
            {
                uint packed_uv = uint(cameraUV.x * 65535) & 0xffff | ((uint(cameraUV.y * 65535) & 0xffff) << 16);
                IMG_PT_NORMAL_A.Store(ipos, packed_uv);
            }
        }
        else
        {
            material_id = (material_id & ~MATERIAL_KIND_MASK) | MATERIAL_KIND_REGULAR;
        }
    }

    bool primary_is_screen = is_screen(material_id);

    if(is_screen(material_id) && luminance(primary_emissive) > 0)
    {
        // Split the emissive parts of the screens into two checkerboard fields.
        // Odd checkerboard: reflective part, even checkerboard: surface emissive part
        // This has to be done here because the reflection shader doesn't know the primary surface emissive component.

        throughput *= 2;
        checkerboard_flags = CHECKERBOARD_FLAG_PRIMARY | CHECKERBOARD_FLAG_REFLECTION;

        if(!is_odd_checkerboard)
        {
            // Black out the surface material for the emissive parts of reflective screens, keep only MVs and emissive channel
            primary_roughness = 1;
            primary_metallic = 1;
            primary_base_color = float3(0);
            material_id = (material_id & ~MATERIAL_KIND_MASK) | MATERIAL_KIND_REGULAR;
        }
        else
        {
            primary_emissive = float3(0);
        }
    }

    if (tri.alpha < 1.0)
    {
        // Translucent objects: split the path.
        throughput *= 2;
        checkerboard_flags = CHECKERBOARD_FLAG_PRIMARY | CHECKERBOARD_FLAG_REFRACTION;

        if (!is_odd_checkerboard)
        {
            // This field stays on the surface.
            throughput *= tri.alpha;
        }
        else
        {
            // This field goes through the surface.
            material_id = (material_id & ~MATERIAL_KIND_MASK) | transparency_kind;
            throughput *= 1.0 - tri.alpha;
        }
    }

    if(is_water(material_id) || is_slime(material_id))
    {
        normal = get_water_normal(material_id, geo_normal, tri.tangents[0], position, false);

        if(abs(geo_normal.z) < 0.1)  // hack to detect actual water vs. vertical force fields
            material_id = (material_id & ~MATERIAL_KIND_MASK) | MATERIAL_KIND_GLASS;
    }

    // Store the surface parameters into the G-buffer for the lighting shaders
    if(is_camera(material_id))
    {
        uint camera_id = (material_id & MATERIAL_LIGHT_STYLE_MASK) >> (MATERIAL_LIGHT_STYLE_SHIFT + 2);
        uint packed_uv = uint(cameraUV.x * 0x3fff) & 0x3fff | ((uint(cameraUV.y * 0x3fff) & 0x3fff) << 14) | (camera_id << 28);
        IMG_PT_NORMAL_A.Store(ipos, packed_uv);
    }
    else
    {
        IMG_PT_NORMAL_A.Store(ipos, encode_normal(normal));
    }

    // Replace the material light style with medium
    material_id = (material_id & ~MATERIAL_LIGHT_STYLE_MASK) | (global_ubo.medium << MATERIAL_LIGHT_STYLE_SHIFT) & MATERIAL_LIGHT_STYLE_MASK;

    if ((material_id & MATERIAL_FLAG_WEAPON) != 0)
        checkerboard_flags |= CHECKERBOARD_FLAG_WEAPON;

    IMG_PT_GEO_NORMAL_A.Store(ipos, encode_normal(geo_normal));
    IMG_PT_SHADING_POSITION.Store(ipos, float4(position.xyz, asfloat(material_id)));
    IMG_PT_VIEW_DIRECTION.Store(ipos, float4(direction, float(checkerboard_flags)));
    IMG_PT_THROUGHPUT.Store(ipos, float4(throughput, distance_curr));
    IMG_PT_BOUNCE_THROUGHPUT.Store(ipos, float4(1, 1, 1, half_cone_angle));
    IMG_PT_CLUSTER_A.Store(ipos, uint(tri.cluster) & 0xffff);
    IMG_PT_BASE_COLOR_A.Store(ipos, float4(primary_base_color, primary_specular_factor));
    IMG_PT_METALLIC_A.Store(ipos, float2(primary_metallic, primary_roughness));
    IMG_PT_GODRAYS_THROUGHPUT_DIST.Store(ipos, float4(1, 1, 1, distance_curr));

    // Debug visualization of the PVS (Potentially Visible Set)
    if(tri.cluster >= 0 && global_ubo.cluster_debug_index >= 0)
    {
        uint mask = q2_light_buffer[0].cluster_debug_mask[tri.cluster >> 5];
        bool is_pvs = (mask & (1 << (tri.cluster & 31))) != 0;
        bool is_current = tri.cluster == global_ubo.cluster_debug_index;

        if(is_pvs || is_current)
        {
            int checkerboard = (int(position.x) >> 3) + (int(position.y) >> 3) + (int(position.z) >> 3);
            if((checkerboard & 1) != 0)
            {
                float3 color = is_current ? float3(1, 0, 0) : float3(1, 0.5, 0);
                IMG_PT_TRANSPARENT.Store(ipos, float4(color, 0.05));
                return;
            }
        }
    }

    // Start the transparency accumulation from the primary surface emissive component, with zero alpha
    float4 transparent = float4(primary_emissive * throughput, 0);

    if(global_ubo.pt_show_sky != 0 && is_sky(tri.material_id))
    {
        // show additional information about sky boxes: tri edges...
        if(any((bary < float3(0.02))))
        {
            transparent = alpha_blend(float4(1,0,0,0.1), transparent);
        }

        // ... and light flags
        if((tri.material_id & MATERIAL_FLAG_LIGHT) != 0)
        {
            transparent = alpha_blend(float4(0,0,1,0.1), transparent);
        }
    }

    // Add the world effects
    transparent = alpha_blend_premultiplied(effects, transparent);

    IMG_PT_TRANSPARENT.Store(ipos, transparent);
}
