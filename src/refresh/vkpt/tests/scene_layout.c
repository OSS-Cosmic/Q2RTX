/*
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


/* Prints where the C compiler puts the members of the structures the renderer
 * shares with its shaders. check_scene_layout.py compares the list with the
 * offsets in the SPIR-V that slangc produced from slang/Q2Scene.slang, which
 * declares the same buffers a second time for the Slang shaders.
 *
 * One line per member: "<struct> <member> <offset>". For a member of
 * GlobalUniformBuffer that is an array the offset is that of its end, marked
 * with a trailing "end" (the member list is a macro that carries the array
 * bound inside the name). "<struct> @size <bytes>" gives a structure's size. */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../shader/global_ubo.h"
#include "../shader/vertex_buffer.h"

#define F(S, m) printf(#S " " #m " %zu\n", offsetof(S, m))
#define SIZE(S) printf(#S " @size %zu\n", sizeof(S))

static void ubo_member(const char *name, size_t offset)
{
	const char *bracket = strchr(name, '[');
	if (bracket)
		printf("GlobalUniformBuffer %.*s %zu end\n", (int)(bracket - name), name, offset);
	else
		printf("GlobalUniformBuffer %s %zu\n", name, offset);
}

int main(void)
{
#define GLOBAL_UBO_VAR_LIST_DO(type, name) ubo_member(#name, offsetof(QVKUniformBuffer_t, name));
#define UBO_CVAR_DO(name, default_value) GLOBAL_UBO_VAR_LIST_DO(float, name)
	GLOBAL_UBO_VAR_LIST
#undef UBO_CVAR_DO
#undef GLOBAL_UBO_VAR_LIST_DO

	F(DynLightData, center); F(DynLightData, radius); F(DynLightData, color); F(DynLightData, type);
	F(DynLightData, spot_direction); F(DynLightData, spot_data);
	SIZE(DynLightData);

	F(ModelInstance, transform); F(ModelInstance, transform_prev); F(ModelInstance, material);
	F(ModelInstance, shell); F(ModelInstance, cluster); F(ModelInstance, source_buffer_idx);
	F(ModelInstance, prim_count); F(ModelInstance, prim_offset_curr_pose_curr_frame);
	F(ModelInstance, prim_offset_prev_pose_curr_frame); F(ModelInstance, prim_offset_curr_pose_prev_frame);
	F(ModelInstance, prim_offset_prev_pose_prev_frame); F(ModelInstance, pose_lerp_curr_frame);
	F(ModelInstance, pose_lerp_prev_frame); F(ModelInstance, iqm_matrix_offset_curr_frame);
	F(ModelInstance, iqm_matrix_offset_prev_frame); F(ModelInstance, alpha_and_frame);
	F(ModelInstance, render_buffer_idx); F(ModelInstance, render_prim_offset);
	SIZE(ModelInstance);

	F(ShaderFogVolume, mins); F(ShaderFogVolume, is_active); F(ShaderFogVolume, maxs);
	F(ShaderFogVolume, color); F(ShaderFogVolume, density);
	SIZE(ShaderFogVolume);

	F(InstanceBuffer, animated_model_indices); F(InstanceBuffer, model_current_to_prev);
	F(InstanceBuffer, model_prev_to_current); F(InstanceBuffer, model_instances);
	F(InstanceBuffer, tlas_instance_prim_offsets); F(InstanceBuffer, tlas_instance_model_indices);

	F(VboPrimitive, pos0); F(VboPrimitive, material_id); F(VboPrimitive, pos1); F(VboPrimitive, cluster);
	F(VboPrimitive, pos2); F(VboPrimitive, shell); F(VboPrimitive, normals); F(VboPrimitive, instance);
	F(VboPrimitive, tangents); F(VboPrimitive, emissive_and_alpha); F(VboPrimitive, uv0);
	F(VboPrimitive, uv1); F(VboPrimitive, uv2); F(VboPrimitive, custom0); F(VboPrimitive, custom1);
	F(VboPrimitive, custom2);
	SIZE(VboPrimitive);

	F(LightBuffer, material_table); F(LightBuffer, light_polys); F(LightBuffer, light_list_offsets);
	F(LightBuffer, light_list_lights); F(LightBuffer, light_styles); F(LightBuffer, cluster_debug_mask);
	F(LightBuffer, sky_visibility);

	F(SunColorBuffer, accum_sun_color); F(SunColorBuffer, accum_sky_color); F(SunColorBuffer, sun_color);
	F(SunColorBuffer, sun_luminance); F(SunColorBuffer, sky_color); F(SunColorBuffer, sky_luminance);
	return 0;
}
