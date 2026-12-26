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

#include "shared/shared.h"
#include "vkpt.h"
#include "ri_host.h"
#include "ri_pass.h"

static const uint32_t THREAD_GROUP_SIZE = 16;
static const uint32_t FILTER_THREAD_GROUP_SIZE = 16;

static struct
{
	vkpt_pass_t trace;
	vkpt_pass_t filter;

	cvar_t* intensity;
	cvar_t* eccentricity;
	cvar_t* enable;
} god_rays;

extern cvar_t *physical_sky_space;

enum RIResult_e vkpt_initialize_god_rays(void)
{
	memset(&god_rays, 0, sizeof(god_rays));

	god_rays.intensity = Cvar_Get("gr_intensity", "2.0", 0);
	god_rays.eccentricity = Cvar_Get("gr_eccentricity", "0.75", 0);
	god_rays.enable = Cvar_Get("gr_enable", "1", 0);


	return RI_SUCCESS;
}

enum RIResult_e vkpt_destroy_god_rays(void)
{
	return RI_SUCCESS;
}

enum RIResult_e vkpt_god_rays_create_pipelines(void)
{
	vkpt_pass_load(&god_rays.trace, "godRays");
	vkpt_pass_load(&god_rays.filter, "godRaysFilter");
	return RI_SUCCESS;
}

enum RIResult_e vkpt_god_rays_destroy_pipelines(void)
{
	vkpt_pass_unload(&god_rays.trace);
	vkpt_pass_unload(&god_rays.filter);
	return RI_SUCCESS;
}

void vkpt_record_god_rays_trace_command_buffer(struct RICmd *command_buffer, int pass)
{
	const struct RIProgramDescriptorBinding shadow_map = ri_program_binding("gShadowMap",
		ri_descriptor_sampled_image(vkpt_ri_device(), vkpt_shadow_map_get_view(), RI_RESOURCE_STATE_SHADER_RESOURCE));

	const uint32_t group_size = THREAD_GROUP_SIZE * 2; // traces at half resolution
	const uint32_t group_num_x = (qvk.extent_render.width + (group_size - 1)) / group_size;
	const uint32_t group_num_y = (qvk.extent_render.height + (group_size - 1)) / group_size;

	vkpt_compute_barrier(command_buffer);
	vkpt_pass_bind(&god_rays.trace, command_buffer, &shadow_map, 1);
	vkpt_pass_push_constants(&god_rays.trace, command_buffer, &pass, sizeof(pass));
	vkpt_pass_dispatch(command_buffer, group_num_x, group_num_y, 1);
}

void vkpt_record_god_rays_filter_command_buffer(struct RICmd *command_buffer)
{
	const uint32_t group_size = FILTER_THREAD_GROUP_SIZE;
	const uint32_t group_num_x = (qvk.extent_render.width + (group_size - 1)) / group_size;
	const uint32_t group_num_y = (qvk.extent_render.height + (group_size - 1)) / group_size;

	vkpt_compute_barrier(command_buffer);
	vkpt_pass_bind(&god_rays.filter, command_buffer, NULL, 0);
	vkpt_pass_dispatch(command_buffer, group_num_x, group_num_y, 1);
}

void vkpt_god_rays_prepare_ubo(
	QVKUniformBuffer_t * ubo,
	const aabb_t* world_aabb,
	const float* proj,
	const float* view, 
	const float* shadowmap_viewproj,
	float shadowmap_depth_scale)
{
	VectorAdd(world_aabb->mins, world_aabb->maxs, ubo->world_center);
	VectorScale(ubo->world_center, 0.5f, ubo->world_center);
	VectorSubtract(world_aabb->maxs, world_aabb->mins, ubo->world_size);
	VectorScale(ubo->world_size, 0.5f, ubo->world_half_size_inv);
	ubo->world_half_size_inv[0] = 1.f / ubo->world_half_size_inv[0];
	ubo->world_half_size_inv[1] = 1.f / ubo->world_half_size_inv[1];
	ubo->world_half_size_inv[2] = 1.f / ubo->world_half_size_inv[2];
	ubo->shadow_map_depth_scale = shadowmap_depth_scale;

	ubo->god_rays_intensity = max(0.f, god_rays.intensity->value);
	ubo->god_rays_eccentricity = god_rays.eccentricity->value;

	// Shadow parameters
	memcpy(ubo->shadow_map_VP, shadowmap_viewproj, 16 * sizeof(float));
}

bool vkpt_god_rays_enabled(const sun_light_t* sun_light)
{
	return god_rays.enable->integer
		&& god_rays.intensity->value > 0.f
		&& sun_light->visible
		&& !physical_sky_space->integer;  // god rays look weird in space because they also appear outside of the station
}
