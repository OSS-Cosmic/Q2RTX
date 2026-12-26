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

#include "shared/shared.h"
#include "vkpt.h"
#include "vk_util.h"
#include "accel.h"
#include "ri_host.h"
#include "ri_pass.h"
#include "shader/vertex_buffer.h"
#include "../../client/client.h"

#include <assert.h>

// How much to bloat the dynamic geometry allocations
// to try to avoid later allocations.
#define DYNAMIC_GEOMETRY_BLOAT_FACTOR 2

typedef enum {
	DYNAMIC_OPAQUE,
	DYNAMIC_TRANSPARENT,
	DYNAMIC_MASKED,
	DYNAMIC_VIEWER_MODELS,
	DYNAMIC_VIEWER_WEAPON,
	DYNAMIC_EXPLOSIONS,
	DYNAMIC_PARTICLES,
	DYNAMIC_BEAMS,
	DYNAMIC_SPRITES,
	NUM_DYNAMIC
} dynamic_blas_t;

static const char* const dynamic_blas_names[NUM_DYNAMIC] = {
	[DYNAMIC_OPAQUE]        = "blas: opaque",
	[DYNAMIC_TRANSPARENT]   = "blas: transparent",
	[DYNAMIC_MASKED]        = "blas: masked",
	[DYNAMIC_VIEWER_MODELS] = "blas: viewer model",
	[DYNAMIC_VIEWER_WEAPON] = "blas: viewer weapon",
	[DYNAMIC_EXPLOSIONS]    = "blas: explosions",
	[DYNAMIC_PARTICLES]     = "blas: particles",
	[DYNAMIC_BEAMS]         = "blas: beams",
	[DYNAMIC_SPRITES]       = "blas: sprites",
};

// An acceleration structure that is built anew every frame.
typedef struct {
	vkpt_accel_t accel;
	uint32_t capacity; // primitives or instances it has room for
	bool present;      // built this frame
} dynamic_accel_t;

static dynamic_accel_t blas_dynamic[MAX_FRAMES_IN_FLIGHT][NUM_DYNAMIC];
static dynamic_accel_t tlas[MAX_FRAMES_IN_FLIGHT][TLAS_COUNT];
static struct RIBuffer buf_instances[MAX_FRAMES_IN_FLIGHT];

static vkpt_pass_t pass_primary_rays;
static vkpt_pass_t pass_reflect_refract_first;
static vkpt_pass_t pass_reflect_refract_next;

cvar_t*                      cvar_pt_enable_particles = NULL;
cvar_t*                      cvar_pt_enable_beams = NULL;
cvar_t*                      cvar_pt_enable_sprites = NULL;

static uint32_t g_num_instances;
static struct RIAccelInstance g_instances[MAX_TLAS_INSTANCES];

struct RIAccelStructure*
vkpt_pt_get_tlas(int tlas_index, int frame_index)
{
	dynamic_accel_t* as = &tlas[frame_index % MAX_FRAMES_IN_FLIGHT][tlas_index];
	return vkpt_accel_is_empty(&as->accel) ? NULL : &as->accel.as;
}

enum RIResult_e
vkpt_pt_init()
{
	struct RIDevice* dev = vkpt_ri_device();

	if (!vkpt_accel_scratch_create())
		return RI_FAIL;

	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
	{
		const struct RIBufferDesc desc = {
			.size = MAX_TLAS_INSTANCES * (uint64_t)RIAccelInstanceRecordSize(dev),
			.usage = RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT | RI_BUFFER_USAGE_DEVICE_ADDRESS,
			.location = RI_MEMORY_HOST_UPLOAD,
			.alignment = 16,
		};
		buf_instances[i] = ri_buffer_create(dev, &desc, 0);
		if (ri_buffer_is_empty(&buf_instances[i]))
			return RI_FAIL;
		ri_buffer_set_debug_object_name(&buf_instances[i], dev, va("instances %d", i));
	}

	cvar_pt_enable_particles = Cvar_Get("pt_enable_particles", "1", 0);
	cvar_pt_enable_beams = Cvar_Get("pt_enable_beams", "1", 0);
	cvar_pt_enable_sprites= Cvar_Get("pt_enable_sprites", "1", 0);

	return RI_SUCCESS;
}

static void destroy_dynamic_accel(dynamic_accel_t* as)
{
	vkpt_accel_destroy(&as->accel);
	as->capacity = 0;
	as->present = false;
}

static uint32_t* geometry_count(struct RIAccelGeometryDesc* geometry, uint32_t* scale)
{
	if (geometry->type == RI_ACCEL_GEOMETRY_TYPE_AABBS)
	{
		*scale = 1;
		return &geometry->aabbs.num;
	}
	*scale = 3;
	return geometry->triangles.indexBuffer ? &geometry->triangles.indexNum : &geometry->triangles.vertexNum;
}

// `geometry` must stay valid until the builds are flushed.
static void
build_dynamic_blas(struct RICmd* cmd_buf, dynamic_accel_t* blas, const struct RIAccelGeometryDesc* geometry, const char* name)
{
	struct RIAccelGeometryDesc sized = *geometry;
	uint32_t vertices_per_prim;
	uint32_t* count = geometry_count(&sized, &vertices_per_prim);
	const uint32_t num_prims = *count / vertices_per_prim;

	blas->present = false;
	if (num_prims == 0)
		return;

	if (vkpt_accel_is_empty(&blas->accel) || blas->capacity < num_prims)
	{
		destroy_dynamic_accel(blas);

		const uint32_t capacity = num_prims * DYNAMIC_GEOMETRY_BLOAT_FACTOR;
		*count = capacity * vertices_per_prim;
		if (sized.type == RI_ACCEL_GEOMETRY_TYPE_TRIANGLES)
			sized.triangles.vertexNum = max(sized.triangles.vertexNum, geometry->triangles.vertexNum * DYNAMIC_GEOMETRY_BLOAT_FACTOR);

		if (!vkpt_accel_create(&blas->accel, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_BUILD, &sized, 1, name))
			return;
		blas->capacity = capacity;
	}

	vkpt_accel_build_blas(cmd_buf, &blas->accel, geometry, 1);
	blas->present = true;
}

static struct RIAccelGeometryDesc
transparency_quads(int type)
{
	BufferResource_t* vertices = NULL;
	BufferResource_t* indices = NULL;
	uint64_t vertex_offset = 0, index_offset = 0;
	uint32_t num_vertices = 0, num_indices = 0;
	vkpt_get_transparency_buffers(type, &vertices, &vertex_offset, &indices, &index_offset, &num_vertices, &num_indices);

	struct RIAccelGeometryDesc geometry = vkpt_accel_triangles(&vertices->ri, vertex_offset, 0);
	geometry.triangles.vertexNum = num_vertices;
	geometry.triangles.indexBuffer = &indices->ri;
	geometry.triangles.indexOffset = index_offset;
	geometry.triangles.indexNum = num_indices;
	geometry.triangles.indexType = RI_INDEX_TYPE_16;
	return geometry;
}

enum RIResult_e
vkpt_pt_create_all_dynamic(
	struct RICmd *cmd_buf,
	int idx, 
	const EntityUploadInfo* upload_info)
{
	const struct {
		dynamic_blas_t blas;
		uint32_t prim_offset;
		uint32_t prim_count;
	} instanced[] = {
		{ DYNAMIC_OPAQUE,        0,                                      upload_info->opaque_prim_count },
		{ DYNAMIC_TRANSPARENT,   upload_info->transparent_prim_offset,   upload_info->transparent_prim_count },
		{ DYNAMIC_MASKED,        upload_info->masked_prim_offset,        upload_info->masked_prim_count },
		{ DYNAMIC_VIEWER_MODELS, upload_info->viewer_model_prim_offset,  upload_info->viewer_model_prim_count },
		{ DYNAMIC_VIEWER_WEAPON, upload_info->viewer_weapon_prim_offset, upload_info->viewer_weapon_prim_count },
		{ DYNAMIC_EXPLOSIONS,    upload_info->explosions_prim_offset,    upload_info->explosions_prim_count },
	};

	struct RIAccelGeometryDesc geometries[NUM_DYNAMIC];

	for (int i = 0; i < LENGTH(instanced); i++)
	{
		geometries[instanced[i].blas] = vkpt_accel_triangles(&qvk.buf_positions_instanced.ri,
			instanced[i].prim_offset * sizeof(prim_positions_t), instanced[i].prim_count);
	}

	geometries[DYNAMIC_PARTICLES] = transparency_quads(VKPT_TRANSPARENCY_PARTICLES);
	geometries[DYNAMIC_SPRITES] = transparency_quads(VKPT_TRANSPARENCY_SPRITES);

	BufferResource_t *buffer_aabb = NULL;
	uint64_t offset_aabb = 0;
	uint32_t num_aabbs = 0;
	vkpt_get_beam_aabb_buffer(&buffer_aabb, &offset_aabb, &num_aabbs);
	geometries[DYNAMIC_BEAMS] = (struct RIAccelGeometryDesc) {
		.type = RI_ACCEL_GEOMETRY_TYPE_AABBS,
		.aabbs = {
			.buffer = &buffer_aabb->ri,
			.offset = offset_aabb,
			.num = num_aabbs,
			.stride = sizeof(struct RIAccelAabb),
		},
	};

	for (int i = 0; i < NUM_DYNAMIC; i++)
		build_dynamic_blas(cmd_buf, &blas_dynamic[idx][i], &geometries[i], dynamic_blas_names[i]);

	vkpt_accel_flush_builds(cmd_buf);

	return RI_SUCCESS;
}

static void
append_blas(const dynamic_accel_t* blas, uint32_t custom_index, uint32_t prim_offset, uint32_t mask, uint32_t flags)
{
	if (!blas->present)
		return;

	assert(g_num_instances < MAX_TLAS_INSTANCES);
	g_instances[g_num_instances] = (struct RIAccelInstance) {
		.transform = {
			{ 1.0f, 0.0f, 0.0f, 0.0f },
			{ 0.0f, 1.0f, 0.0f, 0.0f },
			{ 0.0f, 0.0f, 1.0f, 0.0f },
		},
		.customIndex = custom_index,
		.mask = mask,
		.flags = flags,
		.blasAddress = vkpt_accel_address(&blas->accel),
	};
	vkpt_refdef.uniform_instance_buffer.tlas_instance_prim_offsets[g_num_instances] = prim_offset;
	vkpt_refdef.uniform_instance_buffer.tlas_instance_model_indices[g_num_instances] = -1;
	++g_num_instances;
}

// The shaders find what an effect is and where its primitives start in the
// custom index (trace_effects_ray in slang/Lib/PathTracer.h).
static void
append_effects(const dynamic_accel_t* blas, int kind, uint32_t prim_offset, uint32_t flags)
{
	assert(prim_offset < (1u << (24 - EFFECT_KIND_BITS)));
	append_blas(blas, (prim_offset << EFFECT_KIND_BITS) | kind, 0, AS_FLAG_EFFECTS, flags);
}

void vkpt_pt_reset_instances()
{
	g_num_instances = 0;
}

void vkpt_pt_instance_model_blas(const model_geometry_t* geom, const mat4 transform, uint32_t buffer_idx, int model_instance_index, uint32_t override_instance_mask)
{
	if (vkpt_accel_is_empty(&geom->blas))
		return;

	assert(g_num_instances < MAX_TLAS_INSTANCES);
	g_instances[g_num_instances] = (struct RIAccelInstance) {
		.transform = { // transpose the matrix
			{ transform[0][0], transform[1][0], transform[2][0], transform[3][0] },
			{ transform[0][1], transform[1][1], transform[2][1], transform[3][1] },
			{ transform[0][2], transform[1][2], transform[2][2], transform[3][2] },
		},
		.customIndex = buffer_idx,
		.mask = override_instance_mask ? override_instance_mask : geom->instance_mask,
		.flags = geom->instance_flags,
		.blasAddress = vkpt_accel_address(&geom->blas),
	};
	vkpt_refdef.uniform_instance_buffer.tlas_instance_prim_offsets[g_num_instances] = geom->prim_offsets[0];
	vkpt_refdef.uniform_instance_buffer.tlas_instance_model_indices[g_num_instances] = model_instance_index;
	++g_num_instances;
}

static void
build_tlas(struct RICmd* cmd_buf, dynamic_accel_t* as, struct RIBuffer* instances, uint64_t offset, uint32_t num_instances, const char* name)
{
	if (vkpt_accel_is_empty(&as->accel) || as->capacity < num_instances)
	{
		destroy_dynamic_accel(as);

		const uint32_t capacity = max(num_instances, 1) * DYNAMIC_GEOMETRY_BLOAT_FACTOR;
		if (!vkpt_accel_create(&as->accel, RI_ACCEL_STRUCTURE_TYPE_TOP_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_BUILD, NULL, capacity, name))
			Com_Error(ERR_FATAL, "Could not create the scene's acceleration structure.");
		as->capacity = capacity;
	}

	vkpt_accel_build_tlas(cmd_buf, &as->accel, instances, offset, num_instances);
	as->present = true;
}

enum RIResult_e
vkpt_pt_create_toplevel(struct RICmd *cmd_buf, int idx, const EntityUploadInfo* upload_info, bool weapon_left_handed)
{
	const dynamic_accel_t* blas = blas_dynamic[idx];

	append_blas(&blas[DYNAMIC_OPAQUE], VERTEX_BUFFER_INSTANCED, 0,
		AS_FLAG_OPAQUE, RI_ACCEL_INSTANCE_FORCE_OPAQUE);

	append_blas(&blas[DYNAMIC_TRANSPARENT], VERTEX_BUFFER_INSTANCED, upload_info->transparent_prim_offset,
		AS_FLAG_TRANSPARENT, RI_ACCEL_INSTANCE_FORCE_OPAQUE);

	// The rays run the alpha test on everything here that is not opaque.
	append_blas(&blas[DYNAMIC_MASKED], VERTEX_BUFFER_INSTANCED, upload_info->masked_prim_offset,
		AS_FLAG_OPAQUE, RI_ACCEL_INSTANCE_FORCE_NON_OPAQUE | RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE);

	append_blas(&blas[DYNAMIC_VIEWER_WEAPON], VERTEX_BUFFER_INSTANCED, upload_info->viewer_weapon_prim_offset,
		AS_FLAG_VIEWER_WEAPON, RI_ACCEL_INSTANCE_FORCE_OPAQUE | (weapon_left_handed ? RI_ACCEL_INSTANCE_TRIANGLE_FLIP_FACING : 0));

	if (cl_player_model->integer == CL_PLAYER_MODEL_FIRST_PERSON)
	{
		append_blas(&blas[DYNAMIC_VIEWER_MODELS], VERTEX_BUFFER_INSTANCED, upload_info->viewer_model_prim_offset,
			AS_FLAG_VIEWER_MODELS, RI_ACCEL_INSTANCE_FORCE_OPAQUE | RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE);
	}
	
	const uint32_t num_instances_geometry = g_num_instances;

	append_effects(&blas[DYNAMIC_EXPLOSIONS], SBTO_EXPLOSION, upload_info->explosions_prim_offset, 0);

	if (cvar_pt_enable_particles->integer != 0)
		append_effects(&blas[DYNAMIC_PARTICLES], SBTO_PARTICLE, 0, RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE);

	if (cvar_pt_enable_beams->integer != 0)
		append_effects(&blas[DYNAMIC_BEAMS], SBTO_BEAM, 0, RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE);

	if (cvar_pt_enable_sprites->integer != 0)
		append_effects(&blas[DYNAMIC_SPRITES], SBTO_SPRITE, 0, RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE);

	const uint32_t num_instances_effects = g_num_instances - num_instances_geometry;

	struct RIDevice* dev = vkpt_ri_device();
	struct RIBuffer* instances = &buf_instances[idx];
	RIWriteAccelInstances(dev, instances->mappedAddress, g_instances, g_num_instances);
	ri_buffer_flush_mapped_range(instances, dev, 0, 0);

	build_tlas(cmd_buf, &tlas[idx][TLAS_INDEX_GEOMETRY], instances, 0, num_instances_geometry, "tlas: geometry");
	build_tlas(cmd_buf, &tlas[idx][TLAS_INDEX_EFFECTS], instances,
		num_instances_geometry * (uint64_t)RIAccelInstanceRecordSize(dev), num_instances_effects, "tlas: effects");
	vkpt_accel_flush_builds(cmd_buf);

	return RI_SUCCESS;
}

static void
dispatch_rays(struct RICmd *cmd_buf, vkpt_pass_t* pass, const int* bounce)
{
	struct RIDevice* dev = vkpt_ri_device();
	const int idx = qvk.current_frame_index;

	const struct RIProgramDescriptorBinding own[] = {
		ri_program_binding("gGeometryAccel", ri_descriptor_acceleration_structure(dev, vkpt_pt_get_tlas(TLAS_INDEX_GEOMETRY, idx))),
		ri_program_binding("gEffectsAccel", ri_descriptor_acceleration_structure(dev, vkpt_pt_get_tlas(TLAS_INDEX_EFFECTS, idx))),
		ri_program_binding("gParticleColors", vkpt_structured_buffer(vkpt_get_particle_color_buffer(), 4 * sizeof(float))),
		ri_program_binding("gBeamColors", vkpt_structured_buffer(vkpt_get_beam_color_buffer(), 4 * sizeof(float))),
		ri_program_binding("gSpriteInfos", vkpt_structured_buffer(vkpt_get_sprite_info_buffer(), 2 * sizeof(uint32_t))),
		ri_program_binding("gBeamInfos", vkpt_structured_buffer(vkpt_get_beam_intersect_buffer(), 4 * sizeof(uint32_t))),
	};

	vkpt_pass_bind(pass, cmd_buf, own, LENGTH(own));
	if (bounce)
		vkpt_pass_push_constants(pass, cmd_buf, bounce, sizeof(*bounce));
	// Both checkerboard fields are traced, one per layer of the dispatch.
	vkpt_pass_dispatch(cmd_buf, (qvk.extent_render.width / 2 + 7) / 8, (qvk.extent_render.height + 7) / 8, 2);
}

enum RIResult_e
vkpt_pt_trace_primary_rays(struct RICmd *cmd_buf)
{
	// The previous frame copied from it.
	ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&qvk.buf_readback.ri, RI_RESOURCE_STATE_COPY_SRC,
		RI_RESOURCE_STATE_UNORDERED_ACCESS, RI_STAGE_COPY, RI_STAGE_COMPUTE));

	BEGIN_PERF_MARKER(cmd_buf, PROFILER_PRIMARY_RAYS);

	dispatch_rays(cmd_buf, &pass_primary_rays, NULL);

	END_PERF_MARKER(cmd_buf, PROFILER_PRIMARY_RAYS);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_pt_trace_reflections(struct RICmd *cmd_buf, int bounce)
{
	if (bounce == 0)
		dispatch_rays(cmd_buf, &pass_reflect_refract_first, NULL);
	else
		dispatch_rays(cmd_buf, &pass_reflect_refract_next, &bounce);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_pt_destroy()
{
	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
	{
		for (int j = 0; j < TLAS_COUNT; j++)
			destroy_dynamic_accel(&tlas[i][j]);
		for (int j = 0; j < NUM_DYNAMIC; j++)
			destroy_dynamic_accel(&blas_dynamic[i][j]);
		ri_buffer_dispose(&buf_instances[i], vkpt_ri_device());
		memset(&buf_instances[i], 0, sizeof(buf_instances[i]));
	}

	vkpt_accel_scratch_destroy();

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_pt_create_pipelines()
{
	vkpt_pass_load(&pass_primary_rays, "primaryRays");
	vkpt_pass_load(&pass_reflect_refract_first, "reflectRefractFirst");
	vkpt_pass_load(&pass_reflect_refract_next, "reflectRefractNext");
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_pt_destroy_pipelines()
{
	vkpt_pass_unload(&pass_primary_rays);
	vkpt_pass_unload(&pass_reflect_refract_first);
	vkpt_pass_unload(&pass_reflect_refract_next);
	return RI_SUCCESS;
}
