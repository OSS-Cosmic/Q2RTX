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

#include "vkpt.h"
#include "ri_host.h"
#include "ri_pass.h"
#include "ri_program_helpers.h"

#include <float.h>

static struct RIProgram       program_smap;
static struct RITexture       tex_smap;
static struct RITextureView   view_smap_layers[2]; // opaque, transparent
static struct RITextureView   view_smap_array;

typedef struct
{
	mat4_t model_matrix;
	const BufferResource_t* buffer;
	size_t vertex_offset;
	uint32_t prim_count;
} shadowmap_instance_t;

static uint32_t num_shadowmap_instances;
static shadowmap_instance_t shadowmap_instances[MAX_MODEL_INSTANCES];

void vkpt_shadow_map_reset_instances()
{
	num_shadowmap_instances = 0;
}

void vkpt_shadow_map_add_instance(const float* model_matrix, const BufferResource_t* buffer, size_t vertex_offset, uint32_t prim_count)
{
	if (num_shadowmap_instances < MAX_MODEL_INSTANCES)
	{
		shadowmap_instance_t* instance = shadowmap_instances + num_shadowmap_instances;

		memcpy(instance->model_matrix, model_matrix, sizeof(mat4_t));
		instance->buffer = buffer;
		instance->vertex_offset = vertex_offset;
		instance->prim_count = prim_count;

		++num_shadowmap_instances;
	}
}

void vkpt_shadow_map_barrier(struct RICmd *cmd_buf, struct RITexture *texture, uint32_t before, uint32_t after)
{
	struct RITextureBarrier barrier = ri_texture_barrier(texture, before, after, 0, 0);
	barrier.aspect = RI_BARRIER_ASPECT_DEPTH;
	ri_cmd_texture_barrier(cmd_buf, barrier);
}

enum RIResult_e
vkpt_shadow_map_initialize()
{
	struct RIDevice *dev = vkpt_ri_device();
	const struct RITextureDesc desc = {
		.type = RI_TEXTURE_2D, .format = RI_FORMAT_D32_SFLOAT,
		.width = SHADOWMAP_SIZE, .height = SHADOWMAP_SIZE, .depth = 1, .mipNum = 1, .layerNum = 2,
		.usage = RI_USAGE_DEPTH_STENCIL_ATTACHMENT | RI_USAGE_SHADER_RESOURCE,
	};
	tex_smap = ri_texture_create(dev, &desc, 0);
	if (ri_texture_is_empty(&tex_smap))
		return RI_FAIL;
	ri_texture_set_debug_object_name(&tex_smap, dev, "shadow map");

	struct RITextureViewDesc view = {
		.viewType = RI_VIEWTYPE_DEPTH_STENCIL_ATTACHMENT, .format = desc.format, .mipNum = 1, .layerNum = 1,
	};
	for (int i = 0; i < LENGTH(view_smap_layers); i++)
	{
		view.baseLayer = i;
		view_smap_layers[i] = ri_texture_view_create(dev, &tex_smap, &view, 0);
	}

	view.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY;
	view.baseLayer = 0;
	view.layerNum = 2;
	view_smap_array = ri_texture_view_create(dev, &tex_smap, &view, 0);

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	vkpt_shadow_map_barrier(cmd_buf, &tex_smap, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_SHADER_RESOURCE);
	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_shadow_map_destroy()
{
	struct RIDevice *dev = vkpt_ri_device();

	for (int i = 0; i < LENGTH(view_smap_layers); i++)
		ri_texture_view_dispose(&view_smap_layers[i], dev);
	ri_texture_view_dispose(&view_smap_array, dev);
	ri_texture_dispose(&tex_smap, dev);
	memset(view_smap_layers, 0, sizeof(view_smap_layers));
	memset(&view_smap_array, 0, sizeof(view_smap_array));
	memset(&tex_smap, 0, sizeof(tex_smap));

	return RI_SUCCESS;
}

struct RITextureView *vkpt_shadow_map_get_view()
{
	return &view_smap_array;
}

enum RIResult_e
vkpt_shadow_map_create_pipelines()
{
	LOG_FUNC();

	struct RIShaderArtifact shader = ri_program_load_shader_artifact("shadowMapVs", "shadowMapVs");
	const struct RIProgramModuleStage stage =
		ri_program_module_stage_from_artifact(RI_PROGRAM_STAGE_VERTEX, &shader, "shadowMapVs");
	ri_program_initialize(&program_smap, vkpt_ri_device(), &stage, 1, NULL, 0, "shadowMapVs");
	ri_shader_artifact_free(&shader);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_shadow_map_destroy_pipelines()
{
	LOG_FUNC();
	ri_program_dispose(&program_smap, vkpt_ri_device());
	memset(&program_smap, 0, sizeof(program_smap));
	return RI_SUCCESS;
}

void vkpt_shadow_map_begin(struct RICmd *cmd_buf, struct RITextureView *target, uint32_t size)
{
	struct RIDevice *dev = vkpt_ri_device();

	const struct RIRenderingAttachment depth = {
		.view = *target,
		.loadOp = RI_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = RI_ATTACHMENT_STORE_OP_STORE,
		.clearValue.depth = 1.f,
	};
	const struct RIRect area = { .width = size, .height = size };
	const struct RIBeginRenderingDesc rendering = { .renderArea = area, .depthStencil = &depth };
	// The negative height puts NDC y = +1 at the top.
	const struct RIViewport viewport = {
		.y = (float)size, .width = (float)size, .height = -(float)size, .depthMax = 1.f,
	};

	struct RIGraphicsPipelineDesc pipeline = ri_graphics_pipeline_desc_default();
	pipeline.vertexInput.bindingCount = 1;
	pipeline.vertexInput.bindings[0] = (struct RIVertexBindingDesc){ .binding = 0, .stride = sizeof(vec3_t) };
	pipeline.vertexInput.attributeCount = 1;
	pipeline.vertexInput.attributes[0] = (struct RIVertexAttributeDesc){ .format = RI_FORMAT_RGB32_SFLOAT };
	pipeline.topology = RI_TOPOLOGY_TRIANGLE_LIST;
	pipeline.raster.cullMode = RI_CULL_MODE_FRONT;
	pipeline.raster.frontFace = RI_FRONT_FACE_CLOCKWISE;
	pipeline.depthStencil.depthTest = true;
	pipeline.depthStencil.depthWrite = true;
	pipeline.depthStencil.depthCompare = RI_COMPARE_LESS;
	pipeline.blendCount = 0;
	pipeline.renderTarget.colorCount = 0;
	pipeline.renderTarget.depthFormat = RI_FORMAT_D32_SFLOAT;

	ri_cmd_begin_rendering(cmd_buf, dev, &rendering);
	ri_cmd_set_viewport(cmd_buf, dev, &viewport);
	ri_cmd_set_scissor(cmd_buf, dev, &area);
	ri_program_bind_pipeline(&program_smap, dev, cmd_buf, 0, "shadow map", &pipeline);
}

void vkpt_shadow_map_draw(struct RICmd *cmd_buf, const float *mvp, const BufferResource_t *vertices, size_t vertex_offset,
	const BufferResource_t *indices, uint32_t first, uint32_t count)
{
	struct RIDevice *dev = vkpt_ri_device();
	struct RIBuffer *const buffers[] = { (struct RIBuffer *)&vertices->ri };
	const RIDeviceSize offsets[] = { vertex_offset };

	if (count == 0 || ri_buffer_is_empty(&vertices->ri))
		return;

	ri_cmd_set_push_constants(cmd_buf, dev, &program_smap, 0, sizeof(mat4_t), mvp);
	ri_cmd_bind_vertex_buffers(cmd_buf, 0, 1, buffers, offsets);
	if (indices)
	{
		ri_cmd_bind_index_buffer(cmd_buf, dev, (struct RIBuffer *)&indices->ri, 0, RI_INDEX_TYPE_32);
		ri_cmd_draw_indexed(cmd_buf, dev, count, 1, first, 0, 0);
	}
	else
		ri_cmd_draw(cmd_buf, dev, count, 1, first, 0);
}

void vkpt_shadow_map_end(struct RICmd *cmd_buf)
{
	ri_cmd_end_rendering(cmd_buf, vkpt_ri_device());
}

enum RIResult_e
vkpt_shadow_map_render(struct RICmd *cmd_buf, float* view_projection_matrix,
	uint32_t static_offset, uint32_t num_static_verts,
	uint32_t dynamic_offset, uint32_t num_dynamic_verts,
	uint32_t transparent_offset, uint32_t num_transparent_verts)
{
	const size_t world_offset = vkpt_refdef.bsp_mesh_world.vertex_data_offset;

	vkpt_shadow_map_barrier(cmd_buf, &tex_smap, RI_RESOURCE_STATE_SHADER_RESOURCE, RI_RESOURCE_STATE_DEPTH_WRITE);

	vkpt_shadow_map_begin(cmd_buf, &view_smap_layers[0], SHADOWMAP_SIZE);
	vkpt_shadow_map_draw(cmd_buf, view_projection_matrix, &qvk.buf_world, world_offset, NULL,
		static_offset, num_static_verts);
	vkpt_shadow_map_draw(cmd_buf, view_projection_matrix, &qvk.buf_positions_instanced, 0, NULL,
		dynamic_offset, num_dynamic_verts);
	for (uint32_t instance_idx = 0; instance_idx < num_shadowmap_instances; instance_idx++)
	{
		const shadowmap_instance_t* mi = shadowmap_instances + instance_idx;
		mat4_t mvp_matrix;

		mult_matrix_matrix(mvp_matrix, view_projection_matrix, mi->model_matrix);
		vkpt_shadow_map_draw(cmd_buf, mvp_matrix, mi->buffer, mi->vertex_offset, NULL, 0, mi->prim_count * 3);
	}
	vkpt_shadow_map_end(cmd_buf);

	vkpt_shadow_map_begin(cmd_buf, &view_smap_layers[1], SHADOWMAP_SIZE);
	vkpt_shadow_map_draw(cmd_buf, view_projection_matrix, &qvk.buf_world, world_offset, NULL,
		transparent_offset, num_transparent_verts);
	vkpt_shadow_map_end(cmd_buf);

	vkpt_shadow_map_barrier(cmd_buf, &tex_smap, RI_RESOURCE_STATE_DEPTH_WRITE, RI_RESOURCE_STATE_SHADER_RESOURCE);

	return RI_SUCCESS;
}

static void sample_disk(float* u, float* v)
{
	float a = frand();
	float b = frand();

	float theta = 2.0 * M_PI * a;
	float r = sqrtf(b);

	*u = r * cos(theta);
	*v = r * sin(theta);
}

void vkpt_shadow_map_setup(const sun_light_t* light, const float* bbox_min, const float* bbox_max, float* VP, float* depth_scale, bool random_sampling)
{
	vec3_t up_dir = { 0.0f, 0.0f, 1.0f };
	if (light->direction[2] >= 0.99f)
		VectorSet(up_dir, 1.f, 0.f, 0.f);

	vec3_t look_dir;
	VectorScale(light->direction, -1.f, look_dir);
	VectorNormalize(look_dir);
	vec3_t left_dir;
	CrossProduct(up_dir, look_dir, left_dir);
	VectorNormalize(left_dir);
	CrossProduct(look_dir, left_dir, up_dir);
	VectorNormalize(up_dir);

	if (random_sampling)
	{
		float u, v;
		sample_disk(&u, &v);
		
		VectorMA(look_dir, u * light->angular_size_rad * 0.5f, left_dir, look_dir);
		VectorMA(look_dir, v * light->angular_size_rad * 0.5f, up_dir, look_dir);

		VectorNormalize(look_dir);

		CrossProduct(up_dir, look_dir, left_dir);
		VectorNormalize(left_dir);
		CrossProduct(look_dir, left_dir, up_dir);
		VectorNormalize(up_dir);
	}

	float view_matrix[16] = {
		left_dir[0], up_dir[0], look_dir[0], 0.f,
		left_dir[1], up_dir[1], look_dir[1], 0.f,
		left_dir[2], up_dir[2], look_dir[2], 0.f,
		0.f, 0.f, 0.f, 1.f
	};

	vec3_t view_aabb_min = { FLT_MAX, FLT_MAX, FLT_MAX };
	vec3_t view_aabb_max = { -FLT_MAX, -FLT_MAX, -FLT_MAX };

	for (int i = 0; i < 8; i++)
	{
		float corner[4];
		corner[0] = (i & 1) ? bbox_max[0] : bbox_min[0];
		corner[1] = (i & 2) ? bbox_max[1] : bbox_min[1];
		corner[2] = (i & 4) ? bbox_max[2] : bbox_min[2];
		corner[3] = 1.f;

		float view_corner[4];
		mult_matrix_vector(view_corner, view_matrix, corner);

		view_aabb_min[0] = min(view_aabb_min[0], view_corner[0]);
		view_aabb_min[1] = min(view_aabb_min[1], view_corner[1]);
		view_aabb_min[2] = min(view_aabb_min[2], view_corner[2]);
		view_aabb_max[0] = max(view_aabb_max[0], view_corner[0]);
		view_aabb_max[1] = max(view_aabb_max[1], view_corner[1]);
		view_aabb_max[2] = max(view_aabb_max[2], view_corner[2]);
	}

	vec3_t diagonal;
	VectorSubtract(view_aabb_max, view_aabb_min, diagonal);

	float maxXY = max(diagonal[0], diagonal[1]);
	vec3_t diff;
	diff[0] = (maxXY - diagonal[0]) * 0.5f;
	diff[1] = (maxXY - diagonal[1]) * 0.5f;
	diff[2] = 0.f;
	VectorSubtract(view_aabb_min, diff, view_aabb_min);
	VectorAdd(view_aabb_max, diff, view_aabb_max);

	float projection_matrix[16];
	create_orthographic_matrix(projection_matrix, view_aabb_min[0], view_aabb_max[0], view_aabb_min[1], view_aabb_max[1], view_aabb_min[2], view_aabb_max[2]);
	mult_matrix_matrix(VP, projection_matrix, view_matrix);

	*depth_scale = view_aabb_max[2] - view_aabb_min[2];
}
