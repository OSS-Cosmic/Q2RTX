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

#include <assert.h>
#include "shared/shared.h"
#include "vkpt.h"
#include "vk_util.h"
#include "color.h"
#include "conversion.h"
#include "ri_host.h"
#include "ri_barrier.h"
#include "ri_command.h"

#define TR_PARTICLE_MAX_NUM    MAX_PARTICLES
#define TR_BEAM_MAX_NUM        MAX_ENTITIES
#define TR_SPRITE_MAX_NUM      MAX_ENTITIES
#define TR_VERTEX_MAX_NUM      ((TR_PARTICLE_MAX_NUM + TR_SPRITE_MAX_NUM) * 4)
#define TR_INDEX_MAX_NUM       ((TR_PARTICLE_MAX_NUM + TR_SPRITE_MAX_NUM) * 6)
#define TR_BEAM_AABB_SIZE      sizeof(struct RIAccelAabb)
#define TR_POSITION_SIZE       (3 * sizeof(float))
#define TR_COLOR_SIZE          (4 * sizeof(float))
#define TR_BEAM_INTERSECT_SIZE (12 * sizeof(float))
#define TR_SPRITE_INFO_SIZE    (2 * sizeof(float))

struct
{
	size_t vertex_position_host_offset;
	size_t beam_aabb_host_offset;
	size_t particle_color_host_offset;
	size_t beam_color_host_offset;
	size_t sprite_info_host_offset;
	size_t current_upload_size;

	size_t beam_intersect_host_offset;

	size_t sprite_vertex_device_offset;

	size_t host_buffer_size;
	size_t host_frame_size;
	unsigned int particle_num;
	unsigned int beam_num;
	unsigned int sprite_num;
	unsigned int host_frame_index;
	unsigned int host_buffered_frame_num;
	char* host_buffer_shadow;
	BufferResource_t vertex_buffer;
	BufferResource_t index_buffer;
	BufferResource_t beam_aabb_buffer;
	BufferResource_t particle_color_buffer;
	BufferResource_t beam_color_buffer;
	BufferResource_t sprite_info_buffer;
	BufferResource_t beam_intersect_buffer;
	BufferResource_t host_buffer;
} transparency;

// initialization
static void create_buffers(void);
static void fill_index_buffer(void);

// update
static void write_particle_geometry(const float* view_matrix, const particle_t* particles, int particle_num);
static void write_beam_geometry(const entity_t* entities, int entity_num);
static void write_sprite_geometry(const float* view_matrix, const entity_t* entities, int entity_num);
static void upload_geometry(struct RICmd *command_buffer);

cvar_t* cvar_pt_particle_size = NULL;
cvar_t* cvar_pt_beam_width = NULL;
cvar_t* cvar_pt_beam_lights = NULL;
extern cvar_t* cvar_pt_enable_particles;
extern cvar_t* cvar_pt_particle_emissive;
extern cvar_t* cvar_pt_projection;

void cast_u32_to_f32_color(int color_index, const color_t* pcolor, float* color_f32, float hdr_factor)
{
	color_t color;
	if (color_index < 0)
		color.u32 = pcolor->u32;
	else
		color.u32 = d_8to24table[color_index & 0xff];

	for (int i = 0; i < 3; i++)
		color_f32[i] = hdr_factor * decode_srgb(color.u8[i]);
}

bool initialize_transparency()
{
	cvar_pt_particle_size = Cvar_Get("pt_particle_size", "0.5", 0);
	cvar_pt_beam_width = Cvar_Get("pt_beam_width", "1.0", 0);
	cvar_pt_beam_lights = Cvar_Get("pt_beam_lights", "1.0", 0);

	memset(&transparency, 0, sizeof(transparency));

	const size_t particle_vertex_position_max_size = TR_VERTEX_MAX_NUM * TR_POSITION_SIZE;
	const size_t particle_color_size = TR_PARTICLE_MAX_NUM * TR_COLOR_SIZE;
	const size_t particle_data_size = particle_vertex_position_max_size + particle_color_size;

	const size_t beam_aabb_max_size = TR_BEAM_MAX_NUM * TR_BEAM_AABB_SIZE;
	const size_t beam_color_size = TR_BEAM_MAX_NUM * TR_COLOR_SIZE;
	const size_t beam_intersect_size = TR_BEAM_MAX_NUM * TR_BEAM_INTERSECT_SIZE;
	const size_t beam_data_size = beam_aabb_max_size + beam_color_size + beam_intersect_size;

	const size_t sprite_vertex_position_max_size = TR_SPRITE_MAX_NUM * TR_POSITION_SIZE;
	const size_t sprite_info_size = TR_SPRITE_MAX_NUM * TR_SPRITE_INFO_SIZE;
	const size_t sprite_data_size = sprite_vertex_position_max_size + sprite_info_size;
	
	transparency.host_buffered_frame_num = MAX_FRAMES_IN_FLIGHT;
	transparency.host_frame_size = particle_data_size + beam_data_size + sprite_data_size;
	transparency.host_buffer_size = transparency.host_buffered_frame_num * transparency.host_frame_size;

	create_buffers();

	transparency.host_buffer_shadow = Z_Mallocz(transparency.host_frame_size);

	fill_index_buffer();

	return true;
}

void destroy_transparency()
{
	buffer_destroy(&transparency.vertex_buffer);
	buffer_destroy(&transparency.index_buffer);
	buffer_destroy(&transparency.beam_aabb_buffer);
	buffer_destroy(&transparency.particle_color_buffer);
	buffer_destroy(&transparency.beam_color_buffer);
	buffer_destroy(&transparency.sprite_info_buffer);
	buffer_destroy(&transparency.beam_intersect_buffer);

	buffer_destroy(&transparency.host_buffer);

	if (transparency.host_buffer_shadow)
	{
		Z_Freep((void**)&transparency.host_buffer_shadow);
	}
}

void update_transparency(struct RICmd *command_buffer, const float* view_matrix,
	const particle_t* particles, int particle_num, const entity_t* entities, int entity_num)
{
	transparency.host_frame_index = (transparency.host_frame_index + 1) % transparency.host_buffered_frame_num;
	particle_num = min(particle_num, TR_PARTICLE_MAX_NUM);

	uint32_t beam_num = 0;
	uint32_t sprite_num = 0;
	for (int i = 0; i < entity_num; i++)
	{
		if (entities[i].flags & RF_BEAM)
		{
			// write_beam_geometry skips zero-width beams as well
			if(entities[i].frame > 0)
				++beam_num;
		}
		else if ((entities[i].model & 0x80000000) == 0)
		{
			const model_t* model = MOD_ForHandle(entities[i].model);
			if (model && model->type == MOD_SPRITE)
				++sprite_num;
		}
	}
	beam_num = min(beam_num, TR_BEAM_MAX_NUM);
	sprite_num = min(sprite_num, TR_SPRITE_MAX_NUM);

	transparency.beam_num = beam_num;
	transparency.particle_num = particle_num;
	transparency.sprite_num = sprite_num;

	const size_t particle_vertices_size = particle_num * (4 * TR_POSITION_SIZE);
	const size_t sprite_vertices_size = sprite_num * (4 * TR_POSITION_SIZE);

	transparency.vertex_position_host_offset = 0;
	transparency.particle_color_host_offset = transparency.vertex_position_host_offset + particle_vertices_size + sprite_vertices_size;
	transparency.sprite_info_host_offset = transparency.particle_color_host_offset + particle_num * TR_COLOR_SIZE;
	transparency.beam_aabb_host_offset = transparency.sprite_info_host_offset + sprite_num * TR_SPRITE_INFO_SIZE;
	transparency.beam_color_host_offset = transparency.beam_aabb_host_offset + beam_num * TR_BEAM_AABB_SIZE;
	transparency.beam_intersect_host_offset = transparency.beam_color_host_offset + beam_num * TR_COLOR_SIZE;
	transparency.current_upload_size = transparency.beam_intersect_host_offset + beam_num * TR_BEAM_INTERSECT_SIZE;

	if (particle_num > 0 || beam_num > 0 || sprite_num > 0)
	{
		write_particle_geometry(view_matrix, particles, particle_num);
		write_beam_geometry(entities, entity_num);
		write_sprite_geometry(view_matrix, entities, entity_num);
		upload_geometry(command_buffer);
	}
}

void vkpt_get_transparency_buffers(
	vkpt_transparency_t ttype,
	BufferResource_t** vertex_buffer,
	uint64_t* vertex_offset,
	BufferResource_t** index_buffer,
	uint64_t* index_offset,
	uint32_t* num_vertices,
	uint32_t* num_indices)
{
	*vertex_buffer = &transparency.vertex_buffer;
	*index_buffer = &transparency.index_buffer;
	*index_offset = 0;

	switch (ttype)
	{
	case VKPT_TRANSPARENCY_PARTICLES:
		*vertex_offset = 0;
		*num_vertices = transparency.particle_num * 4;
		*num_indices = transparency.particle_num * 6;
		return;

	case VKPT_TRANSPARENCY_SPRITES:
		*vertex_offset = transparency.sprite_vertex_device_offset;
		*num_vertices = transparency.sprite_num * 4;
		*num_indices = transparency.sprite_num * 6;
		return;

	default:
		*vertex_offset = transparency.sprite_vertex_device_offset;
		*num_vertices = 0;
		*num_indices = 0;
		return;
	}
}

void vkpt_get_beam_aabb_buffer(
	BufferResource_t** aabb_buffer,
	uint64_t* aabb_offset,
	uint32_t* num_aabbs)
{
	*aabb_buffer = &transparency.beam_aabb_buffer;
	*aabb_offset = 0;
	*num_aabbs = transparency.beam_num;
}

BufferResource_t* vkpt_get_particle_color_buffer(void) { return &transparency.particle_color_buffer; }
BufferResource_t* vkpt_get_beam_color_buffer(void) { return &transparency.beam_color_buffer; }
BufferResource_t* vkpt_get_beam_intersect_buffer(void) { return &transparency.beam_intersect_buffer; }
BufferResource_t* vkpt_get_sprite_info_buffer(void) { return &transparency.sprite_info_buffer; }

void get_transparency_counts(int* particle_num, int* beam_num, int* sprite_num)
{
	*particle_num = transparency.particle_num;
	*beam_num = transparency.beam_num;
	*sprite_num = transparency.sprite_num;
}

static void write_particle_geometry(const float* view_matrix, const particle_t* particles, int particle_num)
{
	const float particle_size = cvar_pt_particle_size->value;

	const vec3_t view_y = { view_matrix[1], view_matrix[5], view_matrix[9] };

	// TODO: remove vkpt_refdef.fd, it's better to calculate it from the view matrix
	const vec3_t view_origin = { vkpt_refdef.fd->vieworg[0], vkpt_refdef.fd->vieworg[1], vkpt_refdef.fd->vieworg[2] };

	// TODO: use better alignment?
	vec3_t* vertex_positions = (vec3_t*)(transparency.host_buffer_shadow + transparency.vertex_position_host_offset);
	float* particle_colors = (float*)(transparency.host_buffer_shadow + transparency.particle_color_host_offset);

	for (int i = 0; i < particle_num; i++)
	{
		const particle_t* particle = particles + i;

		cast_u32_to_f32_color(particle->color, &particle->rgba, particle_colors, particle->brightness);
		particle_colors[3] = particle->alpha;
		particle_colors = particle_colors + 4;

		vec3_t origin;
		VectorCopy(particle->origin, origin);

		vec3_t z_axis;
		VectorSubtract(view_origin, origin, z_axis);
		VectorNormalize(z_axis);

		vec3_t x_axis;
		vec3_t y_axis;
		CrossProduct(z_axis, view_y, x_axis);
		CrossProduct(x_axis, z_axis, y_axis);

		const float size_factor = pow(particle->alpha, 0.05f);
		if (particle->radius == 0.f)
		{
			VectorScale(y_axis, particle_size * size_factor, y_axis);
			VectorScale(x_axis, particle_size * size_factor, x_axis);
		}
		else
		{
			VectorScale(y_axis, particle->radius, y_axis);
			VectorScale(x_axis, particle->radius, x_axis);
		}

		vec3_t temp;
		VectorSubtract(origin, x_axis, temp);
		VectorAdd(temp, y_axis, vertex_positions[0]);

		VectorAdd(origin, x_axis, temp);
		VectorAdd(temp, y_axis, vertex_positions[1]);

		VectorAdd(origin, x_axis, temp);
		VectorSubtract(temp, y_axis, vertex_positions[2]);

		VectorSubtract(origin, x_axis, temp);
		VectorSubtract(temp, y_axis, vertex_positions[3]);

		vertex_positions += 4;
	}
}

static void write_beam_geometry(const entity_t* entities, int entity_num)
{
	const float hdr_factor = cvar_pt_particle_emissive->value;

	if (transparency.beam_num == 0)
		return;

	const size_t beam_aabb_offset = transparency.beam_aabb_host_offset;

	// TODO: use better alignment?
	struct RIAccelAabb* aabb_positions = (struct RIAccelAabb*)(transparency.host_buffer_shadow + beam_aabb_offset);
	uint32_t* beam_infos = (uint32_t*)(transparency.host_buffer_shadow + transparency.beam_intersect_host_offset);
	float* beam_colors = (float*)(transparency.host_buffer_shadow + transparency.beam_color_host_offset);

	for (int i = 0; i < entity_num; i++)
	{
		if ((entities[i].flags & RF_BEAM) == 0)
			continue;

		const entity_t* beam = entities + i;

		// Adjust beam width. Default "narrow" beams have a width of 4, "fat" beams have 16.
		if (beam->frame == 0)
			continue;
		const float beam_radius = cvar_pt_beam_width->value * beam->frame * 0.5;

		cast_u32_to_f32_color(beam->skinnum, &beam->rgba, beam_colors, hdr_factor);
		beam_colors[3] = beam->alpha;
		beam_colors += 4;

		vec3_t begin;
		vec3_t end;
		VectorCopy(beam->oldorigin, begin);
		VectorCopy(beam->origin, end);

		// Compute AABB for beam beam
		vec3_t beam_aabb_min;
		vec3_t beam_aabb_max;
		for (int i = 0; i < 3; i++) {
			if(begin[i] < end[i]) {
				beam_aabb_min[i] = begin[i];
				beam_aabb_max[i] = end[i];
			} else {
				beam_aabb_min[i] = end[i];
				beam_aabb_max[i] = begin[i];
			}
			beam_aabb_min[i] -= beam_radius; // bit of an overestimation for 'tilted' beams
			beam_aabb_max[i] += beam_radius;
		}
		aabb_positions->minX = beam_aabb_min[0];
		aabb_positions->minY = beam_aabb_min[1];
		aabb_positions->minZ = beam_aabb_min[2];
		aabb_positions->maxX = beam_aabb_max[0];
		aabb_positions->maxY = beam_aabb_max[1];
		aabb_positions->maxZ = beam_aabb_max[2];
		++aabb_positions;

		vec3_t to_end;
		VectorSubtract(end, begin, to_end);

		vec3_t norm_dir;
		VectorCopy(to_end, norm_dir);
		VectorNormalize(norm_dir);

		// Compute a transform from a beam at origin, pointing towards +Z, to actual beam origin/direction
		vec3_t beam_coordsys_x, beam_coordsys_y;
		MakeNormalVectors(norm_dir, beam_coordsys_x, beam_coordsys_y);
		mat4_t world_to_beam;

		world_to_beam[0] = beam_coordsys_x[0];
		world_to_beam[1] = beam_coordsys_y[0];
		world_to_beam[2] = norm_dir[0];
		world_to_beam[3] = 0;

		world_to_beam[4] = beam_coordsys_x[1];
		world_to_beam[5] = beam_coordsys_y[1];
		world_to_beam[6] = norm_dir[1];
		world_to_beam[7] = 0;

		world_to_beam[8] = beam_coordsys_x[2];
		world_to_beam[9] = beam_coordsys_y[2];
		world_to_beam[10] = norm_dir[2];
		world_to_beam[11] = 0;

		world_to_beam[12] = -DotProduct(begin, beam_coordsys_x);
		world_to_beam[13] = -DotProduct(begin, beam_coordsys_y);
		world_to_beam[14] = -DotProduct(begin, norm_dir);
		world_to_beam[15] = 1;

		Vector4Copy((world_to_beam + 12), (float *)(beam_infos));
		// First three columns are normals, so it's fine to pack them to half floats
		packHalf4x16(beam_infos + 4, world_to_beam);
		packHalf4x16(beam_infos + 6, world_to_beam + 4);
		packHalf4x16(beam_infos + 8, world_to_beam + 8);
		*(float *)(beam_infos + 10) = beam_radius;
		*(float *)(beam_infos + 11) = VectorLength(to_end);
		beam_infos += TR_BEAM_INTERSECT_SIZE / sizeof(uint32_t);
	}
}

#define MAX_BEAMS 64

static int compare_beams(const void* _a, const void* _b)
{
	const entity_t* a = *(void**)_a;
	const entity_t* b = *(void**)_b;

	if (a->origin[0] < b->origin[0]) return -1;
	if (a->origin[0] > b->origin[0]) return 1;
	if (a->origin[1] < b->origin[1]) return -1;
	if (a->origin[1] > b->origin[1]) return 1;
	if (a->origin[2] < b->origin[2]) return -1;
	if (a->origin[2] > b->origin[2]) return 1;
	if (a->oldorigin[0] < b->oldorigin[0]) return -1;
	if (a->oldorigin[0] > b->oldorigin[0]) return 1;
	if (a->oldorigin[1] < b->oldorigin[1]) return -1;
	if (a->oldorigin[1] > b->oldorigin[1]) return 1;
	if (a->oldorigin[2] < b->oldorigin[2]) return -1;
	if (a->oldorigin[2] > b->oldorigin[2]) return 1;
	return 0;
}

bool vkpt_build_cylinder_light(light_poly_t* light_list, int* num_lights, int max_lights, bsp_t *bsp, vec3_t begin, vec3_t end, vec3_t color, float radius)
{
	vec3_t dir, norm_dir;
	VectorSubtract(end, begin, dir);
	VectorCopy(dir, norm_dir);
	VectorNormalize(norm_dir);

	vec3_t up = { 0.f, 0.f, 1.f };
	vec3_t left = { 1.f, 0.f, 0.f };
	if (fabsf(norm_dir[2]) < 0.9f)
	{
		CrossProduct(up, norm_dir, left);
		VectorNormalize(left);
		CrossProduct(norm_dir, left, up);
		VectorNormalize(up);
	}
	else
	{
		CrossProduct(norm_dir, left, up);
		VectorNormalize(up);
		CrossProduct(up, norm_dir, left);
		VectorNormalize(left);
	}


	vec3_t vertices[6] = {
		{ 0.f, 1.f, 0.f },
		{ 0.866f, -0.5f, 0.f },
		{ -0.866f, -0.5f, 0.f },
		{ 0.f, -1.f, 1.f },
		{ -0.866f, 0.5f, 1.f },
		{ 0.866f, 0.5f, 1.f },
	};

	const int indices[18] = {
		0, 4, 2,
		2, 4, 3,
		2, 3, 1,
		1, 3, 5,
		1, 5, 0,
		0, 5, 4
	};

	for (int vert = 0; vert < 6; vert++)
	{
		vec3_t transformed;
		VectorCopy(begin, transformed);
		VectorMA(transformed, vertices[vert][0] * radius, up, transformed);
		VectorMA(transformed, vertices[vert][1] * radius, left, transformed);
		VectorMA(transformed, vertices[vert][2], dir, transformed);
		VectorCopy(transformed, vertices[vert]);
	}

	for (int tri = 0; tri < 6; tri++)
	{
		if (*num_lights >= max_lights)
			return false;

		int i0 = indices[tri * 3 + 0];
		int i1 = indices[tri * 3 + 1];
		int i2 = indices[tri * 3 + 2];

		light_poly_t* light = light_list + *num_lights;

		VectorCopy(vertices[i0], light->positions + 0);
		VectorCopy(vertices[i1], light->positions + 3);
		VectorCopy(vertices[i2], light->positions + 6);
		get_triangle_off_center(light->positions, light->off_center, NULL, 1.f);

		light->cluster = BSP_PointLeaf(bsp->nodes, light->off_center)->cluster;
		light->material = NULL;
		light->style = 0;

		VectorCopy(color, light->color);

		if (light->cluster >= 0)
		{
			(*num_lights)++;
		}
	}

	return true;
}

void vkpt_build_beam_lights(light_poly_t* light_list, int* num_lights, int max_lights, bsp_t *bsp, entity_t* entities, int num_entites, float adapted_luminance)
{
	const float hdr_factor = cvar_pt_beam_lights->value * adapted_luminance * 20.f;

	if (hdr_factor <= 0.f)
		return;

	int num_beams = 0;

	static entity_t* beams[MAX_BEAMS];

	for (int i = 0; i < num_entites; i++)
	{
		if(num_beams == MAX_BEAMS)
			break;

		if ((entities[i].flags & RF_BEAM) != 0)
			beams[num_beams++] = entities + i;
	}

	if (num_beams == 0)
		return;

	qsort(beams, num_beams, sizeof(entity_t*), compare_beams);

	for (int i = 0; i < num_beams; i++)
	{
		if (*num_lights >= max_lights)
			return;
		
		const entity_t* beam = beams[i];

		// Adjust beam width. Default "narrow" beams have a width of 4, "fat" beams have 16.
		if (beam->frame == 0)
			continue;
		const float beam_radius = cvar_pt_beam_width->value * beam->frame * 0.5;

		vec3_t begin;
		vec3_t end;
		VectorCopy(beam->oldorigin, begin);
		VectorCopy(beam->origin, end);

		vec3_t to_end;
		VectorSubtract(end, begin, to_end);

		vec3_t norm_dir;
		VectorCopy(to_end, norm_dir);
		VectorNormalize(norm_dir);
		VectorMA(begin, -5.f, norm_dir, begin);
		VectorMA(end, 5.f, norm_dir, end);

		vec3_t color;
		cast_u32_to_f32_color(beam->skinnum, &beam->rgba, color, hdr_factor);

		vkpt_build_cylinder_light(light_list, num_lights, max_lights, bsp, begin, end, color, beam_radius);
	}
}

static void write_sprite_geometry(const float* view_matrix, const entity_t* entities, int entity_num)
{
	if (transparency.sprite_num == 0)
		return;

	const vec3_t view_x = { view_matrix[0], view_matrix[4], view_matrix[8] };
	const vec3_t view_y = { view_matrix[1], view_matrix[5], view_matrix[9] };
	const vec3_t world_y = { 0.f, 0.f, 1.f };

	// TODO: remove vkpt_refdef.fd, it's better to calculate it from the view matrix
	const vec3_t view_origin = { vkpt_refdef.fd->vieworg[0], vkpt_refdef.fd->vieworg[1], vkpt_refdef.fd->vieworg[2] };

	const size_t particle_vertex_data_size = transparency.particle_num * 4 * TR_POSITION_SIZE;
	const size_t sprite_vertex_offset = transparency.vertex_position_host_offset + particle_vertex_data_size;

	// TODO: use better alignment?
	vec3_t* vertex_positions = (vec3_t*)(transparency.host_buffer_shadow + sprite_vertex_offset);
	uint32_t* sprite_info = (uint32_t*)(transparency.host_buffer_shadow + transparency.sprite_info_host_offset);

	int sprite_count = 0;
	for (int i = 0; i < entity_num; i++)
	{
		const entity_t *e = entities + i;

		if (e->model & 0x80000000)
			continue;

		const model_t* model = MOD_ForHandle(e->model);
		if (!model || model->type != MOD_SPRITE)
			continue;

		mspriteframe_t *frame = &model->spriteframes[e->frame % model->numframes];
		image_t *image = frame->image;

		sprite_info[0] = image - r_images;
		memcpy(&sprite_info[1], &e->alpha, sizeof(uint32_t));

		// set up the quad - reference code is in function GL_DrawSpriteModel

		vec3_t up, down, left, right;

		if (cvar_pt_projection->integer == 1)
		{
			// make the sprite always face the camera and always vertical in cylindrical projection mode

			vec3_t to_camera;
			VectorSubtract(view_origin, e->origin, to_camera);
			
			vec3_t cyl_x;
			CrossProduct(world_y, to_camera, cyl_x);
			VectorNormalize(cyl_x);

			VectorScale(cyl_x, frame->origin_x, left);
			VectorScale(cyl_x, frame->origin_x - frame->width, right);

			VectorScale(world_y, -frame->origin_y, down);
			VectorScale(world_y, frame->height - frame->origin_y, up);
		}
		else
		{
			VectorScale(view_x, frame->origin_x, left);
			VectorScale(view_x, frame->origin_x - frame->width, right);

			if (model->sprite_vertical)
			{
				VectorScale(world_y, -frame->origin_y, down);
				VectorScale(world_y, frame->height - frame->origin_y, up);
			}
			else
			{
				VectorScale(view_y, -frame->origin_y, down);
				VectorScale(view_y, frame->height - frame->origin_y, up);
			}
		}

		VectorAdd3(e->origin, down, left, vertex_positions[0]);
		VectorAdd3(e->origin, up, left, vertex_positions[1]);
		VectorAdd3(e->origin, up, right, vertex_positions[2]);
		VectorAdd3(e->origin, down, right, vertex_positions[3]);

		vertex_positions += 4;
		sprite_info += TR_SPRITE_INFO_SIZE / sizeof(int);

		if (++sprite_count >= TR_SPRITE_MAX_NUM)
			return;
	}
}

static void upload_geometry(struct RICmd *command_buffer)
{
	transparency.sprite_vertex_device_offset = transparency.particle_num * 4 * TR_POSITION_SIZE;

    const size_t host_buffer_offset = transparency.host_frame_index * transparency.host_frame_size;

	assert(transparency.current_upload_size > 0);
	memcpy((char*)buffer_map(&transparency.host_buffer) + host_buffer_offset, transparency.host_buffer_shadow, transparency.current_upload_size);
	buffer_unmap(&transparency.host_buffer);
	transparency.current_upload_size = 0;

	const struct {
		BufferResource_t* buffer;
		size_t host_offset;
		size_t size;
	} uploads[] = {
		{ &transparency.vertex_buffer, transparency.vertex_position_host_offset,
			(transparency.particle_num + transparency.sprite_num) * 4 * TR_POSITION_SIZE },
		{ &transparency.beam_aabb_buffer, transparency.beam_aabb_host_offset, transparency.beam_num * TR_BEAM_AABB_SIZE },
		{ &transparency.particle_color_buffer, transparency.particle_color_host_offset, transparency.particle_num * TR_COLOR_SIZE },
		{ &transparency.beam_color_buffer, transparency.beam_color_host_offset, transparency.beam_num * TR_COLOR_SIZE },
		{ &transparency.sprite_info_buffer, transparency.sprite_info_host_offset, transparency.sprite_num * TR_SPRITE_INFO_SIZE },
		{ &transparency.beam_intersect_buffer, transparency.beam_intersect_host_offset, transparency.beam_num * TR_BEAM_INTERSECT_SIZE },
	};

	for (int i = 0; i < LENGTH(uploads); i++)
	{
		if (uploads[i].size)
			ri_cmd_copy_buffer(command_buffer, vkpt_ri_device(), &transparency.host_buffer.ri,
				host_buffer_offset + uploads[i].host_offset, &uploads[i].buffer->ri, 0, uploads[i].size);
	}

	ri_cmd_memory_barrier(command_buffer, ri_memory_barrier(RI_RESOURCE_STATE_COPY_DST,
		RI_RESOURCE_STATE_ACCEL_BUILD_INPUT | RI_RESOURCE_STATE_STORAGE_READ,
		RI_STAGE_COPY, RI_STAGE_ACCEL_BUILD | RI_STAGE_COMPUTE));
}

static void create_buffers(void)
{
	const uint32_t build_input = RI_BUFFER_USAGE_TRANSFER_DST |
		RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT | RI_BUFFER_USAGE_DEVICE_ADDRESS;
	const uint32_t shader_input = RI_BUFFER_USAGE_TRANSFER_DST | VKPT_BUFFER_USAGE_STORAGE;

	const struct {
		BufferResource_t* buffer;
		size_t size;
		uint32_t usage;
		const char* name;
	} infos[] = {
		{ &transparency.vertex_buffer, TR_VERTEX_MAX_NUM * TR_POSITION_SIZE, build_input, "transparency vertex buffer" },
		{ &transparency.beam_aabb_buffer, TR_BEAM_MAX_NUM * TR_BEAM_AABB_SIZE, build_input, "transparency beam aabb buffer" },
		{ &transparency.index_buffer, TR_INDEX_MAX_NUM * sizeof(uint16_t), build_input, "transparency index buffer" },
		{ &transparency.particle_color_buffer, TR_PARTICLE_MAX_NUM * TR_COLOR_SIZE, shader_input, "transparency particle color buffer" },
		{ &transparency.beam_color_buffer, TR_BEAM_MAX_NUM * TR_COLOR_SIZE, shader_input, "transparency beam color buffer" },
		{ &transparency.sprite_info_buffer, TR_SPRITE_MAX_NUM * TR_SPRITE_INFO_SIZE, shader_input, "transparency sprite info buffer" },
		{ &transparency.beam_intersect_buffer, TR_BEAM_MAX_NUM * TR_BEAM_INTERSECT_SIZE, shader_input, "transparency beam intersect buffer" },
	};

	for (int i = 0; i < LENGTH(infos); i++)
	{
		RI_CHECK(buffer_create(infos[i].buffer, infos[i].size, infos[i].usage, RI_MEMORY_DEVICE));
		buffer_attach_name(infos[i].buffer, infos[i].name);
	}

	RI_CHECK(buffer_create(&transparency.host_buffer, transparency.host_buffer_size, RI_BUFFER_USAGE_TRANSFER_SRC,
		RI_MEMORY_HOST_UPLOAD));
	buffer_attach_name(&transparency.host_buffer, "transparency staging buffer");
}

static void fill_index_buffer(void)
{
	uint16_t* indices = (uint16_t*)transparency.host_buffer_shadow;

	for (size_t i = 0; i < TR_INDEX_MAX_NUM / 6; i++)
	{
		uint16_t* quad = indices + i * 6;

		const uint16_t base_vertex = i * 4;
		quad[0] = base_vertex + 0;
		quad[1] = base_vertex + 1;
		quad[2] = base_vertex + 2;
		quad[3] = base_vertex + 2;
		quad[4] = base_vertex + 3;
		quad[5] = base_vertex + 0;
	}

	const size_t size = sizeof(uint16_t) * TR_INDEX_MAX_NUM;
	memcpy(buffer_map(&transparency.host_buffer), transparency.host_buffer_shadow, size);
	buffer_unmap(&transparency.host_buffer);

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

	ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &transparency.host_buffer.ri, 0, &transparency.index_buffer.ri, 0, size);
	ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&transparency.index_buffer.ri, RI_RESOURCE_STATE_COPY_DST,
		RI_RESOURCE_STATE_ACCEL_BUILD_INPUT, RI_STAGE_COPY, RI_STAGE_ACCEL_BUILD));

	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);
	vkpt_wait_idle(qvk.queue_graphics, &qvk.cmd_buffers_graphics);
}
