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

#include "vkpt.h"

#include "shader/vertex_buffer.h"
#include "material.h"

#include <assert.h>
#include "conversion.h"
#include "accel.h"
#include "ri_host.h"
#include "ri_pass.h"
#include "slang/Q2SceneBindings.h"


static vkpt_pass_t pass_instance_geometry;
static vkpt_pass_t pass_animate_materials;

model_vbo_t model_vertex_data[MAX_MODELS];
static BufferResource_t null_buffer;

// Cvar that controls the initial animated primitive buffer size at startup.
// The buffer can grow later if necessary, but that causes stutter.
static cvar_t* cvar_pt_primbuf = NULL;
static uint32_t current_primbuf_size = 0;

// Clamps and default setting for the animated primitive buffer size
#define PRIMBUF_SIZE_MIN (1 << 16)
#define PRIMBUF_SIZE_MAX (1 << 26)
#define PRIMBUF_SIZE_DEFAULT (1 << 20)

void vkpt_init_model_geometry(model_geometry_t* info, uint32_t max_geometries)
{
	assert(info->geometry_storage == NULL); // avoid double allocation

	if (max_geometries == 0)
		return;

	size_t size_geometries = max_geometries * sizeof(struct RIAccelGeometryDesc);
	size_t size_prims = max_geometries * sizeof(uint32_t);

	info->geometry_storage = Z_Mallocz(size_geometries + size_prims * 2);

	info->geometries = (struct RIAccelGeometryDesc*)info->geometry_storage;
	info->prim_counts = (uint32_t*)(info->geometry_storage + size_geometries);
	info->prim_offsets = (uint32_t*)(info->geometry_storage + size_geometries + size_prims);

	info->max_geometries = max_geometries;
}

void vkpt_destroy_model_geometry(model_geometry_t* info)
{
	if (!info->geometry_storage)
		return;

	Z_Freep((void**)&info->geometry_storage);
	info->geometries = NULL;
	info->prim_counts = NULL;
	info->prim_offsets = NULL;

	vkpt_accel_destroy(&info->blas);
}

void vkpt_append_model_geometry(model_geometry_t* info, uint32_t num_prims, uint32_t prim_offset, const char* model_name)
{
	if (num_prims == 0)
		return;

	if (info->num_geometries >= info->max_geometries)
	{
		Com_WPrintf("Model '%s' exceeds the maximum supported number of meshes (%d)\n", model_name, info->max_geometries);
		return;
	}

	uint32_t geom_index = info->num_geometries;

	info->prim_counts[geom_index] = num_prims;
	info->prim_offsets[geom_index] = prim_offset;

	++info->num_geometries;
}

// Creates the BLAS of a model whose positions start at `first_vertex_offset` of `buffer`.
static void create_model_blas(model_geometry_t* info, BufferResource_t* buffer, size_t first_vertex_offset, const char* name)
{
	if (info->num_geometries == 0)
		return;

	for (uint32_t index = 0; index < info->num_geometries; index++)
	{
		info->geometries[index] = vkpt_accel_triangles(&buffer->ri,
			first_vertex_offset + info->prim_offsets[index] * sizeof(prim_positions_t), info->prim_counts[index]);
	}

	if (!vkpt_accel_create(&info->blas, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_TRACE,
			info->geometries, info->num_geometries, name))
		info->num_geometries = 0;
}

static void build_model_blas(struct RICmd *cmd_buf, model_geometry_t* info)
{
	if (vkpt_accel_is_empty(&info->blas))
		return;

	vkpt_accel_build_blas(cmd_buf, &info->blas, info->geometries, info->num_geometries);
}

static void upload_barrier(struct RICmd *cmd_buf, BufferResource_t* buffer, uint32_t after, uint32_t after_stages)
{
	ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&buffer->ri, RI_RESOURCE_STATE_COPY_DST, after, RI_STAGE_COPY, after_stages));
}

// Points element `index` of the scene's primitive buffers at `buffer`. The GPU must be idle.
static void write_primitive_buffer(uint32_t index, BufferResource_t* buffer, size_t size)
{
	vkpt_textures_write_bindless(Q2_BLOCK_PRIMITIVES, index,
		ri_descriptor_storage_buffer(vkpt_ri_device(), &buffer->ri, 0, size, sizeof(VboPrimitive), false, true));
}

enum RIResult_e
vkpt_vertex_buffer_upload_bsp_mesh(bsp_mesh_t* bsp_mesh)
{
	assert(bsp_mesh);

	vkpt_ri_wait_idle();

	// Destroy the world buffer from the previous map.
	buffer_destroy(&qvk.buf_world);
	size_t vbo_size = bsp_mesh->num_primitives * sizeof(VboPrimitive);
	bsp_mesh->vertex_data_offset = vbo_size;
	vbo_size += bsp_mesh->num_primitives * sizeof(prim_positions_t);

	enum RIResult_e res = buffer_create(&qvk.buf_world, vbo_size,
		RI_BUFFER_USAGE_TRANSFER_DST |
		VKPT_BUFFER_USAGE_STORAGE |
		RI_BUFFER_USAGE_VERTEX_BUFFER |
		RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT |
		RI_BUFFER_USAGE_DEVICE_ADDRESS,
		RI_MEMORY_DEVICE);
	
	if (res != RI_SUCCESS) return res;

	buffer_attach_name(&qvk.buf_world, "qvk.buf_world");

	BufferResource_t staging_buffer;

	res = buffer_create(&staging_buffer, vbo_size,
		RI_BUFFER_USAGE_TRANSFER_SRC,
		RI_MEMORY_HOST_UPLOAD);

	if (res != RI_SUCCESS) return res;

	char name[MAX_QPATH];

	create_model_blas(&bsp_mesh->geom_opaque, &qvk.buf_world, bsp_mesh->vertex_data_offset, "bsp:opaque");
	create_model_blas(&bsp_mesh->geom_transparent, &qvk.buf_world, bsp_mesh->vertex_data_offset, "bsp:transparent");
	create_model_blas(&bsp_mesh->geom_masked, &qvk.buf_world, bsp_mesh->vertex_data_offset, "bsp:masked");
	create_model_blas(&bsp_mesh->geom_sky, &qvk.buf_world, bsp_mesh->vertex_data_offset, "bsp:sky");
	create_model_blas(&bsp_mesh->geom_custom_sky, &qvk.buf_world, bsp_mesh->vertex_data_offset, "bsp:custom_sky");

	for (int i = 0; i < bsp_mesh->num_models; i++)
	{
		bsp_model_t* model = bsp_mesh->models + i;

		Q_snprintf(name, sizeof(name), "bsp:models[%d]", i);

		create_model_blas(&model->geometry, &qvk.buf_world, bsp_mesh->vertex_data_offset, name);
	}

	uint8_t* staging_data = buffer_map(&staging_buffer);
	memcpy(staging_data, bsp_mesh->primitives, bsp_mesh->num_primitives * sizeof(VboPrimitive));

	prim_positions_t* positions = (prim_positions_t*)(staging_data + bsp_mesh->vertex_data_offset);  // NOLINT(clang-diagnostic-cast-align)
	for (uint32_t prim = 0; prim < bsp_mesh->num_primitives; ++prim)
	{
		VectorCopy(bsp_mesh->primitives[prim].pos0, positions[prim][0]);
		VectorCopy(bsp_mesh->primitives[prim].pos1, positions[prim][1]);
		VectorCopy(bsp_mesh->primitives[prim].pos2, positions[prim][2]);
	}

	buffer_unmap(&staging_buffer);
	
	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

	ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &staging_buffer.ri, 0, &qvk.buf_world.ri, 0, staging_buffer.size);
	upload_barrier(cmd_buf, &qvk.buf_world, RI_RESOURCE_STATE_ACCEL_BUILD_INPUT | RI_RESOURCE_STATE_STORAGE_READ,
		RI_STAGE_ACCEL_BUILD | RI_STAGE_COMPUTE);

	build_model_blas(cmd_buf, &bsp_mesh->geom_opaque);
	build_model_blas(cmd_buf, &bsp_mesh->geom_transparent);
	build_model_blas(cmd_buf, &bsp_mesh->geom_masked);
	build_model_blas(cmd_buf, &bsp_mesh->geom_sky);
	build_model_blas(cmd_buf, &bsp_mesh->geom_custom_sky);

	bsp_mesh->geom_opaque.instance_mask = AS_FLAG_OPAQUE;
	bsp_mesh->geom_opaque.instance_flags = RI_ACCEL_INSTANCE_FORCE_OPAQUE;
	bsp_mesh->geom_opaque.sbt_offset = SBTO_OPAQUE;

	bsp_mesh->geom_transparent.instance_mask = AS_FLAG_TRANSPARENT;
	bsp_mesh->geom_transparent.instance_flags = RI_ACCEL_INSTANCE_FORCE_OPAQUE;
	bsp_mesh->geom_transparent.sbt_offset = SBTO_OPAQUE;

	bsp_mesh->geom_masked.instance_mask = AS_FLAG_OPAQUE;
	bsp_mesh->geom_masked.instance_flags = RI_ACCEL_INSTANCE_FORCE_NON_OPAQUE | RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE;
	bsp_mesh->geom_masked.sbt_offset = SBTO_MASKED;

	bsp_mesh->geom_sky.instance_mask = AS_FLAG_SKY;
	bsp_mesh->geom_sky.instance_flags = RI_ACCEL_INSTANCE_FORCE_OPAQUE;
	bsp_mesh->geom_sky.sbt_offset = SBTO_OPAQUE;

	bsp_mesh->geom_custom_sky.instance_mask = AS_FLAG_CUSTOM_SKY;
	bsp_mesh->geom_custom_sky.instance_flags = RI_ACCEL_INSTANCE_FORCE_OPAQUE;
	bsp_mesh->geom_custom_sky.sbt_offset = SBTO_OPAQUE;

	for (int i = 0; i < bsp_mesh->num_models; i++)
	{
		bsp_model_t* model = bsp_mesh->models + i;
		build_model_blas(cmd_buf, &model->geometry);

		model->geometry.instance_mask = model->transparent ? bsp_mesh->geom_transparent.instance_mask : bsp_mesh->geom_opaque.instance_mask;
		model->geometry.instance_flags = model->masked ? bsp_mesh->geom_masked.instance_flags : model->transparent ? bsp_mesh->geom_transparent.instance_flags : bsp_mesh->geom_opaque.instance_flags;
		model->geometry.sbt_offset = model->masked ? bsp_mesh->geom_masked.sbt_offset : bsp_mesh->geom_opaque.sbt_offset;
	}

	vkpt_accel_flush_builds(cmd_buf);

	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);

	vkpt_ri_wait_idle();

	buffer_destroy(&staging_buffer);

	write_primitive_buffer(VERTEX_BUFFER_WORLD, &qvk.buf_world, bsp_mesh->num_primitives * sizeof(VboPrimitive));

	return RI_SUCCESS;
}

void vkpt_vertex_buffer_cleanup_bsp_mesh(bsp_mesh_t* bsp_mesh)
{
	vkpt_destroy_model_geometry(&bsp_mesh->geom_opaque);
	vkpt_destroy_model_geometry(&bsp_mesh->geom_transparent);
	vkpt_destroy_model_geometry(&bsp_mesh->geom_masked);
	vkpt_destroy_model_geometry(&bsp_mesh->geom_sky);
	vkpt_destroy_model_geometry(&bsp_mesh->geom_custom_sky);
	
	for (int i = 0; i < bsp_mesh->num_models; i++)
	{
		bsp_model_t* model = bsp_mesh->models + i;

		vkpt_destroy_model_geometry(&model->geometry);
	}
}

enum RIResult_e
vkpt_light_buffer_upload_staging(struct RICmd *cmd_buf)
{
	BufferResource_t* staging = qvk.buf_light_staging + qvk.current_frame_index;

	assert(!staging->is_mapped);

	ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &staging->ri, 0, &qvk.buf_light.ri, 0, sizeof(LightBuffer));
	upload_barrier(cmd_buf, &qvk.buf_light, RI_RESOURCE_STATE_STORAGE_READ, RI_STAGE_COMPUTE);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_iqm_matrix_buffer_upload_staging(struct RICmd *cmd_buf)
{
	BufferResource_t* staging = qvk.buf_iqm_matrices_staging + qvk.current_frame_index;

	assert(!staging->is_mapped);

	ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &staging->ri, 0, &qvk.buf_iqm_matrices.ri, 0, sizeof(IqmMatrixBuffer));
	upload_barrier(cmd_buf, &qvk.buf_iqm_matrices, RI_RESOURCE_STATE_STORAGE_READ, RI_STAGE_COMPUTE);

	return RI_SUCCESS;
}

static int local_light_counts[MAX_MAP_CLUSTERS];
static int cluster_light_counts[MAX_MAP_CLUSTERS];
static int light_list_tails[MAX_MAP_CLUSTERS];
static int max_model_lights;

void vkpt_light_buffer_reset_counts()
{
	max_model_lights = 0;
}

static void copy_bsp_lights(bsp_mesh_t* bsp_mesh, LightBuffer *lbo)
{
	// Copy the BSP light lists verbatim
	memcpy(lbo->light_list_lights, bsp_mesh->cluster_lights, sizeof(uint32_t) * bsp_mesh->cluster_light_offsets[bsp_mesh->num_clusters]);
	memcpy(lbo->light_list_offsets, bsp_mesh->cluster_light_offsets, sizeof(uint32_t) * (bsp_mesh->num_clusters + 1));
}

static void
inject_model_lights(bsp_mesh_t* bsp_mesh, bsp_t* bsp, int num_model_lights, light_poly_t* transformed_model_lights, int model_light_offset, LightBuffer *lbo)
{
	uint32_t *dst_list_offsets = lbo->light_list_offsets;
	uint32_t *dst_lists = lbo->light_list_lights;

	memset(local_light_counts, 0, bsp_mesh->num_clusters * sizeof(int));
	memset(cluster_light_counts, 0, bsp_mesh->num_clusters * sizeof(int));

	// Count the number of model lights per cluster

	for (int nlight = 0; nlight < num_model_lights; nlight++)
	{
		local_light_counts[transformed_model_lights[nlight].cluster]++;
	}

	// Count the number of model lights visible from each cluster, using the PVS

	for (int c = 0; c < bsp_mesh->num_clusters; c++)
	{
		if (local_light_counts[c])
		{
			const byte* mask = BSP_GetPvs(bsp, c);

			for (int j = 0; j < bsp->visrowsize; j++) {
				if (mask[j]) {
					for (int k = 0; k < 8; ++k) {
						if (mask[j] & (1 << k))
							cluster_light_counts[j * 8 + k] += local_light_counts[c];
					}
				}
			}
		}
	}

	// Count the total required list size

	int required_size = bsp_mesh->cluster_light_offsets[bsp_mesh->num_clusters];
	for (int c = 0; c < bsp_mesh->num_clusters; c++)
	{
		required_size += cluster_light_counts[c];
	}

	// See if we have enough room in the interaction buffer
	
	if (required_size > MAX_LIGHT_LIST_NODES)
	{
		Com_WPrintf("Insufficient light interaction buffer size (%d needed). Increase MAX_LIGHT_LIST_NODES.\n", required_size);

		// Copy the BSP light lists verbatim
		copy_bsp_lights(bsp_mesh, lbo);

		return;
	}
	
	// Copy the static light lists, and make room in these lists to inject the model lights

	int tail = 0;
	for (int c = 0; c < bsp_mesh->num_clusters; c++)
	{
		int original_size = bsp_mesh->cluster_light_offsets[c + 1] - bsp_mesh->cluster_light_offsets[c];

		dst_list_offsets[c] = tail;

		assert(tail + original_size + cluster_light_counts[c] < MAX_LIGHT_LIST_NODES);

		// The model lights go first: the lists are sorted by strength, which
		// is not known for these, and their light must not flicker.
		light_list_tails[c] = tail;
		tail += cluster_light_counts[c];

		memcpy(dst_lists + tail, bsp_mesh->cluster_lights + bsp_mesh->cluster_light_offsets[c], sizeof(uint32_t) * original_size);
		tail += original_size;
	}
	dst_list_offsets[bsp_mesh->num_clusters] = tail;

	// Write the model light indices into the light lists

	for (int nlight = 0; nlight < num_model_lights; nlight++)
	{
		const byte* mask = BSP_GetPvs(bsp, transformed_model_lights[nlight].cluster);

		for (int j = 0; j < bsp->visrowsize; j++) {
			if (mask[j]) {
				for (int k = 0; k < 8; ++k) {
					if (mask[j] & (1 << k))
					{
						int other_cluster = j * 8 + k;
						int list_index = light_list_tails[other_cluster]++;
						// assert we're not writing into the space reserved for following cluster
						assert(list_index < dst_list_offsets[other_cluster + 1]);
						dst_lists[list_index] = model_light_offset + nlight;
					}
				}
			}
		}
	}

#if defined(USE_DEBUG)
	// Verify tight packing
	for (int c = 0; c < bsp_mesh->num_clusters; c++)
	{
		int list_start = dst_list_offsets[c];
		int list_end = dst_list_offsets[c + 1];
		int original_size = bsp_mesh->cluster_light_offsets[c + 1] - bsp_mesh->cluster_light_offsets[c];
		assert(list_end - list_start == original_size + cluster_light_counts[c]);
	}
#endif
}

static inline void
copy_light(const light_poly_t* light, float* vblight, const float* sky_radiance)
{
	float style_scale = 1.f;
	float prev_style = 1.f;
	if (light->style != 0 && vkpt_refdef.fd->lightstyles)
	{
		style_scale = vkpt_refdef.fd->lightstyles[light->style].white;
		style_scale = max(0.f, min(2.f, style_scale));

		prev_style = vkpt_refdef.prev_lightstyles[light->style].white;
		prev_style = max(0.f, min(2.f, prev_style));
	}

	float mat_scale = light->material ? light->material->emissive_factor : 1.f;

	VectorCopy(light->positions + 0, vblight + 0);
	VectorCopy(light->positions + 3, vblight + 4);
	VectorCopy(light->positions + 6, vblight + 8);

	if (light->color[0] < 0.f)
	{
		vblight[3] = -sky_radiance[0] * 0.5f;
		vblight[7] = -sky_radiance[1] * 0.5f;
		vblight[11] = -sky_radiance[2] * 0.5f;
	}
	else
	{
		vblight[3] = light->color[0] * mat_scale;
		vblight[7] = light->color[1] * mat_scale;
		vblight[11] = light->color[2] * mat_scale;
	}

	vblight[12] = style_scale;
	vblight[13] = prev_style;
	vblight[14] = 0.f;
	vblight[15] = 0.f;
}

extern char cluster_debug_mask[VIS_MAX_BYTES];

enum RIResult_e
vkpt_light_buffer_upload_to_staging(bool render_world, bsp_mesh_t *bsp_mesh, bsp_t* bsp, int num_model_lights, light_poly_t* transformed_model_lights, const float* sky_radiance)
{
	assert(bsp_mesh);

	BufferResource_t* staging = qvk.buf_light_staging + qvk.current_frame_index;

	LightBuffer *lbo = (LightBuffer *)buffer_map(staging);
	assert(lbo);

	if (render_world)
	{
		assert(bsp_mesh->num_clusters + 1 < MAX_LIGHT_LISTS);
		assert(bsp_mesh->num_cluster_lights < MAX_LIGHT_LIST_NODES);

		int total_lights = bsp_mesh->num_light_polys + num_model_lights;
		static bool warning_printed = false;
		if (total_lights >= MAX_LIGHT_POLYS)
		{
			if (!warning_printed)
			{
				Com_WPrintf("The map has %d light polygons, which is more than the maximum count of %d.\n"
							"Some lights were removed. Increase MAX_LIGHT_POLYS in the source code.\n",
							total_lights, MAX_LIGHT_POLYS);
				warning_printed = true;
			}
		}
		else
		{
			warning_printed = false;
		}

		int model_light_offset = bsp_mesh->num_light_polys;
		max_model_lights = max(max_model_lights, num_model_lights);

		if(max_model_lights > 0)
		{
			// If any of the BSP models contain lights, inject these lights right into the visibility lists.
			// The shader doesn't know that these lights are dynamic.

			inject_model_lights(bsp_mesh, bsp, num_model_lights, transformed_model_lights, model_light_offset, lbo);
		}
		else
		{
			copy_bsp_lights(bsp_mesh, lbo);
		}

		for (int nlight = 0; nlight < bsp_mesh->num_light_polys && nlight < MAX_LIGHT_POLYS; nlight++)
		{
			light_poly_t* light = bsp_mesh->light_polys + nlight;
			float* vblight = *(lbo->light_polys + nlight * LIGHT_POLY_VEC4S);
			copy_light(light, vblight, sky_radiance);
		}

		for (int nlight = 0; nlight < num_model_lights && nlight + model_light_offset < MAX_LIGHT_POLYS; nlight++)
		{
			light_poly_t* light = transformed_model_lights + nlight;
			float* vblight = *(lbo->light_polys + (nlight + model_light_offset) * LIGHT_POLY_VEC4S);
			copy_light(light, vblight, sky_radiance);
		}
	}
	else
	{
		lbo->light_list_offsets[0] = 0;
		lbo->light_list_offsets[1] = 0;
	}

	/* effects.c declares this - hence the assert below:
		typedef struct clightstyle_s {
			...
			float   map[MAX_QPATH];
		} clightstyle_t;
	*/

	assert(MAX_LIGHT_STYLES == MAX_QPATH);
	for (int nstyle = 0; nstyle < MAX_LIGHT_STYLES; nstyle++)
	{
		float style_scale = 1.f;
		if (vkpt_refdef.fd->lightstyles)
		{
			style_scale = vkpt_refdef.fd->lightstyles[nstyle].white;
			style_scale = max(0, min(2.f, style_scale));
		}
		lbo->light_styles[nstyle] = style_scale;
	}

	// materials
	
	for (int nmat = 0; nmat < MAX_PBR_MATERIALS; nmat++)
	{
		pbr_material_t const * material = r_materials + nmat;
		
		uint32_t* mat_data = lbo->material_table + nmat * MATERIAL_UINTS;
		memset(mat_data, 0, sizeof(uint32_t) * MATERIAL_UINTS);

		if (material->registration_sequence == 0)
			continue;

		if (material->image_base) mat_data[0] |= (material->image_base - r_images);
		if (material->image_normals) mat_data[0] |= (material->image_normals - r_images) << 16;
		if (material->image_emissive) mat_data[1] |= (material->image_emissive - r_images);
		if (material->image_mask) mat_data[1] |= (material->image_mask - r_images) << 16;
		
		mat_data[2] = floatToHalf(material->bump_scale);
		mat_data[2] |= floatToHalf(material->roughness_override) << 16;
		mat_data[3] = floatToHalf(material->metalness_factor);
		mat_data[3] |= floatToHalf(material->emissive_factor) << 16;
		mat_data[4] |= (material->num_frames & 0xffff);
		mat_data[4] |= (material->next_frame & 0xffff) << 16;
		mat_data[5] = floatToHalf(material->specular_factor);
		mat_data[5] |= floatToHalf(material->base_factor) << 16;
	}

	memcpy(lbo->cluster_debug_mask, cluster_debug_mask, MAX_LIGHT_LISTS / 8);
	memcpy(lbo->sky_visibility, bsp_mesh->sky_visibility, MAX_LIGHT_LISTS / 8);

	buffer_unmap(staging);
	lbo = NULL;

	return RI_SUCCESS;
}

static void destroy_model_vbo(model_vbo_t* vbo)
{
	vkpt_destroy_model_geometry(&vbo->geom_opaque);
	vkpt_destroy_model_geometry(&vbo->geom_transparent);
	vkpt_destroy_model_geometry(&vbo->geom_masked);

	buffer_destroy(&vbo->buffer);
	
	memset(vbo, 0, sizeof(model_vbo_t));
}

static void
stage_mesh_primitives(uint8_t* staging_data, int* p_write_ptr, float** p_vertex_write_ptr, const model_t* model, const maliasmesh_t* m)
{
	int write_ptr = *p_write_ptr;
	float* vertex_write_ptr = *p_vertex_write_ptr;

	for (int frame = 0; frame < model->numframes; frame++)
	{
		for (int tri = 0; tri < m->numtris; tri++)
		{
			VboPrimitive* dst = (VboPrimitive*)staging_data + write_ptr;

			int i0 = m->indices[tri * 3 + 0];
			int i1 = m->indices[tri * 3 + 1];
			int i2 = m->indices[tri * 3 + 2];

			i0 += frame * m->numverts;
			i1 += frame * m->numverts;
			i2 += frame * m->numverts;

			VectorCopy(m->positions[i0], dst->pos0);
			VectorCopy(m->positions[i1], dst->pos1);
			VectorCopy(m->positions[i2], dst->pos2);

			if (vertex_write_ptr)
			{
				VectorCopy(m->positions[i0], vertex_write_ptr); vertex_write_ptr += 3;
				VectorCopy(m->positions[i1], vertex_write_ptr); vertex_write_ptr += 3;
				VectorCopy(m->positions[i2], vertex_write_ptr); vertex_write_ptr += 3;
			}

			dst->normals[0] = encode_normal(m->normals[i0]);
			dst->normals[1] = encode_normal(m->normals[i1]);
			dst->normals[2] = encode_normal(m->normals[i2]);
			
			dst->tangents[0] = encode_normal(m->tangents[i0]);
			dst->tangents[1] = encode_normal(m->tangents[i1]);
			dst->tangents[2] = encode_normal(m->tangents[i2]);

			dst->uv0[0] = m->tex_coords[i0][0];
			dst->uv0[1] = m->tex_coords[i0][1];
			dst->uv1[0] = m->tex_coords[i1][0];
			dst->uv1[1] = m->tex_coords[i1][1];
			dst->uv2[0] = m->tex_coords[i2][0];
			dst->uv2[1] = m->tex_coords[i2][1];

			if (m->blend_indices && m->blend_weights)
			{
				dst->custom0[0] = m->blend_indices[i0];
				dst->custom0[1] = m->blend_weights[i0];
				dst->custom1[0] = m->blend_indices[i1];
				dst->custom1[1] = m->blend_weights[i1];
				dst->custom2[0] = m->blend_indices[i2];
				dst->custom2[1] = m->blend_weights[i2];
			}

			dst->emissive_and_alpha = 0x3c003c00; // (1.0f, 1.0f)
			dst->cluster = -1;

			++write_ptr;
		}
	}
	
	*p_write_ptr = write_ptr;
	*p_vertex_write_ptr = vertex_write_ptr;

#if 0
	for (int j = 0; j < num_verts; j++)
		Com_Printf("%f %f %f\n",
			m->positions[j][0],
			m->positions[j][1],
			m->positions[j][2]);

	for (int j = 0; j < m->numtris; j++)
		Com_Printf("%d %d %d\n",
			m->indices[j * 3 + 0],
			m->indices[j * 3 + 1],
			m->indices[j * 3 + 2]);
#endif

#if 0
	char buf[1024];
	snprintf(buf, sizeof buf, "model_%04d.obj", i);
	FILE* f = fopen(buf, "wb+");
	assert(f);
	for (int j = 0; j < m->numverts; j++) {
		fprintf(f, "v %f %f %f\n",
			m->positions[j][0],
			m->positions[j][1],
			m->positions[j][2]);
	}
	for (int j = 0; j < m->numindices / 3; j++) {
		fprintf(f, "f %d %d %d\n",
			m->indices[j * 3 + 0] + 1,
			m->indices[j * 3 + 1] + 1,
			m->indices[j * 3 + 2] + 1);
	}
	fclose(f);
#endif
}

void vkpt_vertex_buffer_invalidate_static_model_vbos(int material_index)
{
	vkpt_ri_wait_idle();

	pbr_material_t* mat = MAT_ForIndex(material_index);

	for (int i = 0; i < MAX_MODELS; i++)
	{
		const model_t* model = &r_models[i];
		model_vbo_t* vbo = model_vertex_data + i;

		// Only look at valid static meshes.
		// Animated meshes don't need to be updated when their mateirals change because
		// they don't have prebuilt and pre-categorized BLAS.
		if (model->meshes && vbo->is_static)
		{
			// Look for the material being used in any of the meshes of this model
			bool found = false;
			for (int i_mesh = 0; i_mesh < model->nummeshes; i_mesh++)
			{
				maliasmesh_t* mesh = model->meshes + i_mesh;

				if (mesh->materials[0] == mat)
				{
					found = true;
					break;
				}
			}

			// Invalidate and later re-upload the VBO if the material is used
			if (found)
			{
				write_primitive_buffer(VERTEX_BUFFER_FIRST_MODEL + i, &null_buffer, null_buffer.size);
				destroy_model_vbo(vbo);
			}
		}
	}
}

enum RIResult_e
vkpt_vertex_buffer_upload_models()
{
	bool any_models_to_upload = false;

	for(int i = 0; i < MAX_MODELS; i++)
	{
		const model_t* model = &r_models[i];
		model_vbo_t* vbo = model_vertex_data + i;

		if (!model->meshes && !ri_buffer_is_empty(&vbo->buffer.ri)) {
			// model unloaded, destroy the VBO
			write_primitive_buffer(VERTEX_BUFFER_FIRST_MODEL + i, &null_buffer, null_buffer.size);
			destroy_model_vbo(vbo);
			//Com_Printf("Unloaded model[%d]\n", i);
			continue;
		}

		if(!model->meshes) {
			// model does not exist
			continue;
		}

		if (model->registration_sequence <= vbo->registration_sequence && !ri_buffer_is_empty(&vbo->buffer.ri)) {
			// VBO is valid, nothing to do
			continue;
		}

		// Destroy the old buffers if they exist.
		// This may happen when a model is unloaded and then another model
		// is loaded in the same slot when changing a map.
		destroy_model_vbo(vbo);

		memset(vbo, 0, sizeof(model_vbo_t));

        assert(model->numframes > 0);

		bool model_is_static = model->numframes == 1 && (!model->iqmData || !model->iqmData->blend_indices);
		vbo->is_static = model_is_static;
		vbo->total_tris = 0;

		if (model_is_static)
		{
			// Count the geometries of all supported kinds

			uint32_t geom_count_opaque = 0;
			uint32_t geom_count_transparent = 0;
			uint32_t geom_count_masked = 0;

			for (int nmesh = 0; nmesh < model->nummeshes; nmesh++)
			{
				maliasmesh_t* m = model->meshes + nmesh;

				if (MAT_IsTransparent(m->materials[0]->flags))
				{
					++geom_count_transparent;
				}
				else if (MAT_IsMasked(m->materials[0]->flags))
				{
					++geom_count_masked;
				}
				else
				{
					++geom_count_opaque;
				}
			}

			vkpt_init_model_geometry(&vbo->geom_opaque, geom_count_opaque);
			vkpt_init_model_geometry(&vbo->geom_transparent, geom_count_transparent);
			vkpt_init_model_geometry(&vbo->geom_masked, geom_count_masked);
		}

		// Count the triangles and create the geometry descriptors for static geometries.
		// *Note*: the descriptor creation depends on the running value of vbo->total_tris.
		for (int nmesh = 0; nmesh < model->nummeshes; nmesh++)
		{
			maliasmesh_t *m = model->meshes + nmesh;

			if (model_is_static)
			{
				if (MAT_IsTransparent(m->materials[0]->flags))
				{
					vkpt_append_model_geometry(&vbo->geom_transparent, m->numtris, vbo->total_tris, model->name);
				}
				else if (MAT_IsMasked(m->materials[0]->flags))
				{
					vkpt_append_model_geometry(&vbo->geom_masked, m->numtris, vbo->total_tris, model->name);
				}
				else
				{
					vkpt_append_model_geometry(&vbo->geom_opaque, m->numtris, vbo->total_tris, model->name);
				}
			}

			vbo->total_tris += m->numtris * model->numframes;
		}

		vbo->vertex_data_offset = 0;

		size_t vbo_size = vbo->total_tris * sizeof(VboPrimitive);
		
		if (model_is_static)
		{
			vbo->vertex_data_offset = vbo_size;
			vbo_size += vbo->total_tris * sizeof(vec3) * 3;
		}

		const uint32_t accel_usage = 
			RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT |
			RI_BUFFER_USAGE_DEVICE_ADDRESS;

		buffer_create(&vbo->buffer, vbo_size, 
			RI_BUFFER_USAGE_TRANSFER_DST |
			VKPT_BUFFER_USAGE_STORAGE |
			RI_BUFFER_USAGE_VERTEX_BUFFER |
			(model_is_static ? accel_usage : 0),
			RI_MEMORY_DEVICE);
		
		buffer_create(&vbo->staging_buffer, vbo_size,
			RI_BUFFER_USAGE_TRANSFER_SRC,
			RI_MEMORY_HOST_UPLOAD);

		buffer_attach_name(&vbo->buffer, model->name);

		if (model_is_static)
		{
			char name[MAX_QPATH + 16];

			Q_snprintf(name, sizeof(name), "%s:opaque", model->name);
			create_model_blas(&vbo->geom_opaque, &vbo->buffer, vbo->vertex_data_offset, name);

			Q_snprintf(name, sizeof(name), "%s:masked", model->name);
			create_model_blas(&vbo->geom_masked, &vbo->buffer, vbo->vertex_data_offset, name);

			Q_snprintf(name, sizeof(name), "%s:transparent", model->name);
			create_model_blas(&vbo->geom_transparent, &vbo->buffer, vbo->vertex_data_offset, name);
		}

		uint8_t* staging_data = buffer_map(&vbo->staging_buffer);
		memset(staging_data, 0, vbo->staging_buffer.size);
		int write_ptr = 0;
		float* vertex_write_ptr = model_is_static ? (float*)(staging_data + vbo->vertex_data_offset) : NULL;
		
		for (int nmesh = 0; nmesh < model->nummeshes; nmesh++)
		{
			maliasmesh_t* m = model->meshes + nmesh;
			
			m->tri_offset = write_ptr;

			stage_mesh_primitives(staging_data, &write_ptr, &vertex_write_ptr, model, m);
		}

		buffer_unmap(&vbo->staging_buffer);

		vbo->registration_sequence = model->registration_sequence;
		any_models_to_upload = true;
	}

	if (any_models_to_upload)
	{
		struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		for (int i = 0; i < MAX_MODELS; i++)
		{
			model_vbo_t* vbo = model_vertex_data + i;

			if (!ri_buffer_is_empty(&vbo->staging_buffer.ri))
			{
				ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &vbo->staging_buffer.ri, 0, &vbo->buffer.ri, 0, vbo->staging_buffer.size);
				upload_barrier(cmd_buf, &vbo->buffer, RI_RESOURCE_STATE_ACCEL_BUILD_INPUT | RI_RESOURCE_STATE_STORAGE_READ,
					RI_STAGE_ACCEL_BUILD | RI_STAGE_COMPUTE);

				build_model_blas(cmd_buf, &vbo->geom_opaque);
				build_model_blas(cmd_buf, &vbo->geom_transparent);
				build_model_blas(cmd_buf, &vbo->geom_masked);

				vbo->geom_opaque.instance_mask = AS_FLAG_OPAQUE;
				vbo->geom_opaque.instance_flags = RI_ACCEL_INSTANCE_FORCE_OPAQUE;
				vbo->geom_opaque.sbt_offset = SBTO_OPAQUE;

				vbo->geom_transparent.instance_mask = AS_FLAG_TRANSPARENT;
				vbo->geom_transparent.instance_flags = RI_ACCEL_INSTANCE_FORCE_OPAQUE;
				vbo->geom_transparent.sbt_offset = SBTO_OPAQUE;

				vbo->geom_masked.instance_mask = AS_FLAG_OPAQUE;
				vbo->geom_masked.instance_flags = RI_ACCEL_INSTANCE_FORCE_NON_OPAQUE | RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE;
				vbo->geom_masked.sbt_offset = SBTO_MASKED;

			}
		}

		vkpt_accel_flush_builds(cmd_buf);

		vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);
		ri_queue_wait_idle(qvk.queue_graphics, vkpt_ri_device());

		for (int i = 0; i < MAX_MODELS; i++)
		{
			model_vbo_t* vbo = model_vertex_data + i;

			if (!ri_buffer_is_empty(&vbo->staging_buffer.ri))
			{
				buffer_destroy(&vbo->staging_buffer);

				// Just uploaded - create the descriptor, but only once the GPU is idle:
				// otherwise, the descriptor set might be still in use by in-flight shaders.
				write_primitive_buffer(VERTEX_BUFFER_FIRST_MODEL + i, &vbo->buffer, vbo->total_tris * sizeof(VboPrimitive));
			}
		}
	}

	return RI_SUCCESS;
}

void create_primbuf(void)
{
	int primbuf_size = Cvar_ClampInteger(cvar_pt_primbuf, PRIMBUF_SIZE_MIN, PRIMBUF_SIZE_MAX);

	buffer_create(&qvk.buf_primitive_instanced, sizeof(VboPrimitive) * primbuf_size,
		RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE | RI_BUFFER_USAGE_VERTEX_BUFFER | RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT | RI_BUFFER_USAGE_DEVICE_ADDRESS,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_primitive_instanced, "instanced primitive");

	buffer_create(&qvk.buf_positions_instanced, sizeof(prim_positions_t) * primbuf_size,
		RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE | RI_BUFFER_USAGE_VERTEX_BUFFER | RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT | RI_BUFFER_USAGE_DEVICE_ADDRESS,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_positions_instanced, "instanced position");

	write_primitive_buffer(VERTEX_BUFFER_INSTANCED, &qvk.buf_primitive_instanced, qvk.buf_primitive_instanced.size);

	current_primbuf_size = primbuf_size;
}

void destroy_primbuf(void)
{
	buffer_destroy(&qvk.buf_primitive_instanced);
	buffer_destroy(&qvk.buf_positions_instanced);
}

void vkpt_vertex_buffer_ensure_primbuf_size(uint32_t prim_count)
{
	if (prim_count <= current_primbuf_size)
		return;
	
	vkpt_ri_wait_idle();

	destroy_primbuf();

	prim_count = (uint32_t)align(prim_count, PRIMBUF_SIZE_MIN);
	Cvar_SetInteger(cvar_pt_primbuf, (int)prim_count, FROM_CODE);

	Com_DPrintf("Resizing the animation buffers to fit all meshes. Set pt_primbuf to at least %d to avoid this.\n", prim_count);

	create_primbuf();
}

enum RIResult_e
vkpt_vertex_buffer_create()
{
	char primbuf_initial_value[16];
	Q_snprintf(primbuf_initial_value, sizeof(primbuf_initial_value), "%d", PRIMBUF_SIZE_DEFAULT);
	cvar_pt_primbuf = Cvar_Get("pt_primbuf", primbuf_initial_value, CVAR_ARCHIVE);

	buffer_create(&qvk.buf_light, sizeof(LightBuffer),
		RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_light, "light");

	for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
	{
		buffer_create(qvk.buf_light_staging + frame, sizeof(LightBuffer),
			RI_BUFFER_USAGE_TRANSFER_SRC,
			RI_MEMORY_HOST_UPLOAD);
		buffer_attach_name(qvk.buf_light_staging + frame, va("light staging %d", frame));
	}

	buffer_create(&qvk.buf_readback, sizeof(ReadbackBuffer),
		RI_BUFFER_USAGE_TRANSFER_SRC | VKPT_BUFFER_USAGE_STORAGE,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_readback, "readback");

	buffer_create(&qvk.buf_iqm_matrices, sizeof(IqmMatrixBuffer),
		RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_iqm_matrices, "iqm matrices");

	for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
	{
		buffer_create(qvk.buf_iqm_matrices_staging + frame, sizeof(IqmMatrixBuffer),
			RI_BUFFER_USAGE_TRANSFER_SRC,
			RI_MEMORY_HOST_UPLOAD);
		buffer_attach_name(qvk.buf_iqm_matrices_staging + frame, va("iqm matrices staging %d", frame));
	}

	qvk.iqm_matrices_shadow = Z_Mallocz(sizeof(IqmMatrixBuffer));
	qvk.iqm_matrices_prev = Z_Mallocz(sizeof(IqmMatrixBuffer));

	buffer_create(&qvk.buf_tonemap, sizeof(ToneMappingBuffer),
		RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_tonemap, "tonemap");

	buffer_create(&qvk.buf_sun_color, sizeof(SunColorBuffer),
		RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE | RI_BUFFER_USAGE_CONSTANT_BUFFER,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&qvk.buf_sun_color, "sun color");

	for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
	{
		buffer_create(qvk.buf_readback_staging + frame, sizeof(ReadbackBuffer),
			RI_BUFFER_USAGE_TRANSFER_DST,
			RI_MEMORY_HOST_READBACK);
		buffer_attach_name(qvk.buf_readback_staging + frame, va("readback staging %d", frame));
	}

	buffer_create(&null_buffer, sizeof(VboPrimitive), VKPT_BUFFER_USAGE_STORAGE, RI_MEMORY_DEVICE);
	buffer_attach_name(&null_buffer, "null");

	write_primitive_buffer(VERTEX_BUFFER_WORLD, &null_buffer, null_buffer.size);

	create_primbuf();
	
	memset(model_vertex_data, 0, sizeof(model_vertex_data));

	for (int i = 0; i < MAX_MODELS; i++)
	{
		write_primitive_buffer(VERTEX_BUFFER_FIRST_MODEL + i, &null_buffer, null_buffer.size);
	}

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_readback(ReadbackBuffer* dst)
{
	BufferResource_t* buffer = &qvk.buf_readback_staging[qvk.current_frame_index];
	void* mapped = buffer_map(buffer);

	if (mapped == NULL)
		return RI_FAIL;

	memcpy(dst, mapped, sizeof(ReadbackBuffer));

	buffer_unmap(buffer);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_vertex_buffer_destroy()
{
	destroy_primbuf();

	for (int model = 0; model < MAX_MODELS; model++)
	{
		destroy_model_vbo(&model_vertex_data[model]);
	}

	buffer_destroy(&null_buffer);

	buffer_destroy(&qvk.buf_world);
	buffer_destroy(&qvk.buf_light);
	buffer_destroy(&qvk.buf_iqm_matrices);
	buffer_destroy(&qvk.buf_readback);
	for (int frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++)
	{
		buffer_destroy(qvk.buf_light_staging + frame);
		buffer_destroy(qvk.buf_iqm_matrices_staging + frame);
		buffer_destroy(qvk.buf_readback_staging + frame);
	}

	buffer_destroy(&qvk.buf_tonemap);
	buffer_destroy(&qvk.buf_sun_color);

	Z_Freep((void**)&qvk.iqm_matrices_shadow);
	Z_Freep((void**)&qvk.iqm_matrices_prev);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_vertex_buffer_create_pipelines()
{
	vkpt_pass_load(&pass_instance_geometry, "instanceGeometry");
	vkpt_pass_load(&pass_animate_materials, "animateMaterials");
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_vertex_buffer_destroy_pipelines()
{
	vkpt_pass_unload(&pass_instance_geometry);
	vkpt_pass_unload(&pass_animate_materials);
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_instance_geometry(struct RICmd *cmd_buf, uint32_t num_instances, bool update_world_animations)
{
	if (num_instances != 0)
	{
		const struct RIProgramDescriptorBinding own[] = {
			ri_program_binding("gPrimitivesOut", vkpt_structured_buffer(&qvk.buf_primitive_instanced, sizeof(VboPrimitive))),
			ri_program_binding("gPositionsOut", vkpt_structured_buffer(&qvk.buf_positions_instanced, sizeof(float))),
			ri_program_binding("gIqmMatrices", vkpt_structured_buffer(&qvk.buf_iqm_matrices, 4 * sizeof(float))),
		};

		vkpt_pass_bind(&pass_instance_geometry, cmd_buf, own, LENGTH(own));
		vkpt_pass_dispatch(cmd_buf, num_instances, 1, 1);
	}

	if (update_world_animations)
	{
		const bsp_mesh_t* wm = &vkpt_refdef.bsp_mesh_world;
		uint32_t num_static_primitives = 0;
		if (wm->geom_opaque.prim_counts)      num_static_primitives += wm->geom_opaque.prim_counts[0];
		if (wm->geom_transparent.prim_counts) num_static_primitives += wm->geom_transparent.prim_counts[0];
		if (wm->geom_masked.prim_counts)      num_static_primitives += wm->geom_masked.prim_counts[0];

		if (num_static_primitives != 0)
		{
			const struct RIProgramDescriptorBinding own[] = {
				ri_program_binding("gWorldPrimitives", ri_descriptor_storage_buffer(vkpt_ri_device(), &qvk.buf_world.ri, 0,
					wm->num_primitives * sizeof(VboPrimitive), sizeof(VboPrimitive), false, true)),
			};

			vkpt_pass_bind(&pass_animate_materials, cmd_buf, own, LENGTH(own));
			vkpt_pass_dispatch(cmd_buf, (num_static_primitives + 255) / 256, 1, 1);
		}
	}

	// The positions become acceleration structures next.
	ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&qvk.buf_positions_instanced.ri, RI_RESOURCE_STATE_UNORDERED_ACCESS,
		RI_RESOURCE_STATE_ACCEL_BUILD_INPUT | RI_RESOURCE_STATE_VERTEX_BUFFER, RI_STAGE_COMPUTE, RI_STAGE_ACCEL_BUILD | RI_STAGE_VERTEX));

	return RI_SUCCESS;
}

bool vkpt_model_is_static(const model_t* model)
{
	if (!model)
		return false;

	size_t model_index = model - r_models;
	const model_vbo_t* vbo = &model_vertex_data[model_index];

	return vbo->is_static;
}

const model_vbo_t* vkpt_get_model_vbo(const model_t* model)
{
	if (!model)
		return NULL;

	size_t model_index = model - r_models;
	
	return &model_vertex_data[model_index];
}

// vim: shiftwidth=4 noexpandtab tabstop=4 cindent
