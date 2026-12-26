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
#include "common/bsp.h"
#include "common/cmd.h"
#include "common/common.h"
#include "common/cvar.h"
#include "common/files.h"
#include "common/math.h"
#include "client/video.h"
#include "client/client.h"
#include "refresh/debug.h"
#include "refresh/refresh.h"
#include "refresh/images.h"
#include "refresh/models.h"
#include "system/hunk.h"
#include "vkpt.h"
#include "ri_host.h"
#include "rc.h"
#include "material.h"
#include "fog.h"
#include "cameras.h"
#include "ri_query.h"
#include "physical_sky.h"
#include "conversion.h"
#include "../../client/client.h"
#include "../../client/ui/ui.h"

#include "shader/vertex_buffer.h"

#include <SDL2/SDL.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

cvar_t *cvar_profiler = NULL;
cvar_t *cvar_profiler_samples = NULL;
cvar_t *cvar_profiler_scale = NULL;
cvar_t *cvar_hdr = NULL;
cvar_t *cvar_vsync = NULL;
cvar_t *cvar_pt_enable_nodraw = NULL;
cvar_t *cvar_pt_enable_surface_lights = NULL;
cvar_t *cvar_pt_enable_surface_lights_warp = NULL;
cvar_t* cvar_pt_surface_lights_fake_emissive_algo = NULL;
cvar_t* cvar_pt_surface_lights_threshold = NULL;
cvar_t* cvar_pt_bsp_radiance_scale = NULL;
cvar_t *cvar_pt_bsp_sky_lights = NULL;
cvar_t *cvar_pt_projection = NULL;
cvar_t *cvar_pt_dof = NULL;
cvar_t* cvar_pt_freecam = NULL;
cvar_t *cvar_pt_nearest = NULL;
cvar_t *cvar_pt_bilerp_chars = NULL;
cvar_t *cvar_pt_bilerp_pics = NULL;
cvar_t *cvar_pt_waterwarp = NULL;
cvar_t *cvar_drs_enable = NULL;
cvar_t *cvar_drs_target = NULL;
cvar_t *cvar_drs_minscale = NULL;
cvar_t *cvar_drs_maxscale = NULL;
cvar_t *cvar_drs_adjust_up = NULL;
cvar_t *cvar_drs_adjust_down = NULL;
cvar_t *cvar_drs_gain = NULL;
cvar_t *cvar_drs_last_scale = NULL;
cvar_t *cvar_tm_blend_enable = NULL;
cvar_t *cvar_ui_hdr_nits = NULL; /* HDR mode UI (stretch pic) brightness in nits */
extern cvar_t *scr_viewsize;
extern cvar_t *cvar_bloom_enable;
extern cvar_t* cvar_flt_taa;
static int drs_current_scale = 0;
static int drs_effective_scale = 0;
static bool drs_last_frame_world = false;

#ifdef _WIN32
cvar_t* cvar_min_driver_version_nvidia = NULL;
cvar_t* cvar_min_driver_version_amd = NULL;
#endif
#if (!VKPT_USE_METAL)
cvar_t *cvar_vk_validation = NULL;
#endif

#if USE_DEBUG
cvar_t *cvar_pt_test_shell = NULL;
#endif

extern uiStatic_t uis;



extern SDL_Window *get_sdl_window(void);
extern void get_sdl_drawable_size(int *width, int *height);

byte cluster_debug_mask[VIS_MAX_BYTES];
int cluster_debug_index;

#define UBO_CVAR_DO(name, default_value) cvar_t *cvar_##name;
UBO_CVAR_LIST
#undef UBO_CVAR_DO

static bsp_t *bsp_world_model;

static bool temporal_frame_valid = false;

static int world_anim_frame = 0;

static vec3_t avg_envmap_color = { 0.f };

static image_t *water_normal_texture = NULL;


static bool frame_ready = false;

static float sky_rotation = 0.f;
static int sky_autorotate = 0;
static vec3_t sky_axis = { 0.f };

#define NUM_TAA_SAMPLES 128
static vec2_t taa_samples[NUM_TAA_SAMPLES];

typedef enum {
	VKPT_INIT_DEFAULT            = (0),
	VKPT_INIT_SWAPCHAIN_RECREATE = (1 << 1),
	VKPT_INIT_RELOAD_SHADER      = (1 << 2),
} VkptInitFlags_t;


typedef struct VkptInit_s {
	const char *name;
	enum RIResult_e (*initialize)(void);
	enum RIResult_e (*destroy)(void);
	VkptInitFlags_t flags;
	int is_initialized;
} VkptInit_t;
VkptInit_t vkpt_initialization[] = {
	{ "profiler", vkpt_profiler_initialize,            vkpt_profiler_destroy,                VKPT_INIT_DEFAULT,            0 },
	// the scene's bindless sets, which the modules below write to
	{ "textures", vkpt_textures_initialize,            vkpt_textures_destroy,                VKPT_INIT_DEFAULT,            0 },
	{ "vbo",      vkpt_vertex_buffer_create,           vkpt_vertex_buffer_destroy,           VKPT_INIT_DEFAULT,            0 },
	{ "ubo",      vkpt_uniform_buffer_create,          vkpt_uniform_buffer_destroy,          VKPT_INIT_DEFAULT,            0 },
	{ "shadowmap", 	vkpt_shadow_map_initialize,        vkpt_shadow_map_destroy,              VKPT_INIT_DEFAULT,            0 },
	{ "shadowmap|", vkpt_shadow_map_create_pipelines,  vkpt_shadow_map_destroy_pipelines,    VKPT_INIT_RELOAD_SHADER ,     0 },
	{ "images",   vkpt_create_images,                  vkpt_destroy_images,                  VKPT_INIT_SWAPCHAIN_RECREATE, 0 },
	{ "upscale",  vkpt_upscaler_initialize,            vkpt_upscaler_destroy,                   VKPT_INIT_SWAPCHAIN_RECREATE, 0 },
	{ "draw",     vkpt_draw_initialize,                vkpt_draw_destroy,                    VKPT_INIT_DEFAULT,            0 },
	{ "pt",       vkpt_pt_init,                        vkpt_pt_destroy,                      VKPT_INIT_DEFAULT,            0 },
	{ "pt|",      vkpt_pt_create_pipelines,            vkpt_pt_destroy_pipelines,            VKPT_INIT_RELOAD_SHADER,      0 },
	{ "rc",       vkpt_rc_initialize,                  vkpt_rc_destroy,                      VKPT_INIT_DEFAULT,            0 },
	{ "rc|",      vkpt_rc_create_pipelines,            vkpt_rc_destroy_pipelines,            VKPT_INIT_RELOAD_SHADER,      0 },
	{ "rcI",      vkpt_rc_create_images,               vkpt_rc_destroy_images,               VKPT_INIT_SWAPCHAIN_RECREATE, 0 },
	{ "draw|",    vkpt_draw_create_pipelines,          vkpt_draw_destroy_pipelines,          VKPT_INIT_SWAPCHAIN_RECREATE
																						   | VKPT_INIT_RELOAD_SHADER,      0 },
	{ "debug",    vkpt_debugdraw_create,               vkpt_debugdraw_destroy,               VKPT_INIT_DEFAULT,            0 },
	{ "debug|",   vkpt_debugdraw_create_pipelines,     vkpt_debugdraw_destroy_pipelines,     VKPT_INIT_SWAPCHAIN_RECREATE
																						   | VKPT_INIT_RELOAD_SHADER,      0 },
	{ "vbo|",     vkpt_vertex_buffer_create_pipelines, vkpt_vertex_buffer_destroy_pipelines, VKPT_INIT_RELOAD_SHADER,      0 },
	{ "postprocess|", vkpt_asvgf_create_pipelines,      vkpt_asvgf_destroy_pipelines,         VKPT_INIT_RELOAD_SHADER,      0 },
	{ "bloom",    vkpt_bloom_initialize,               NULL,                                 VKPT_INIT_DEFAULT,            0 },
	{ "bloom|",   vkpt_bloom_create_pipelines,         vkpt_bloom_destroy_pipelines,         VKPT_INIT_RELOAD_SHADER,      0 },
	{ "tonemap|", vkpt_tone_mapping_create_pipelines,  vkpt_tone_mapping_destroy_pipelines,  VKPT_INIT_RELOAD_SHADER,      0 },

	{ "physicalSky", vkpt_physical_sky_initialize,         vkpt_physical_sky_destroy,            VKPT_INIT_DEFAULT,        0 },
	{ "physicalSky|", vkpt_physical_sky_create_pipelines,  vkpt_physical_sky_destroy_pipelines,  VKPT_INIT_RELOAD_SHADER,  0 },
	{ "godrays",    vkpt_initialize_god_rays,           vkpt_destroy_god_rays,              VKPT_INIT_DEFAULT,             0 },
	{ "godrays|",   vkpt_god_rays_create_pipelines,     vkpt_god_rays_destroy_pipelines,    VKPT_INIT_RELOAD_SHADER,       0 },
};

void debug_output(const char* format, ...);
static void recreate_swapchain(void);

static void viewsize_changed(cvar_t *self)
{
	Cvar_ClampInteger(scr_viewsize, 25, 200);
	Com_Printf("Resolution scale: %d%%\n", scr_viewsize->integer);
}

static void pt_nearest_changed(cvar_t* self)
{
	vkpt_invalidate_texture_descriptors();
}

static void drs_target_changed(cvar_t *self)
{
	Cvar_ClampInteger(self, 30, 240);
}

static void drs_minscale_changed(cvar_t *self)
{
	Cvar_ClampInteger(self, 25, 100);
}

static void drs_maxscale_changed(cvar_t *self)
{
	Cvar_ClampInteger(self, 50, 200);
}

static inline bool extents_equal(vkpt_extent_t a, vkpt_extent_t b)
{
	return a.width == b.width && a.height == b.height;
}

static vkpt_extent_t get_render_extent(void)
{
	/* A prepared upscaler owns the render extent; the view size and the
	 * dynamic resolution scale are ignored while it does. */
	vkpt_extent_t negotiated;
	if (vkpt_upscaler_negotiate(qvk.extent_unscaled, &negotiated))
		return negotiated;

	int scale;
	if(drs_effective_scale)
	{
		scale = drs_effective_scale;
	}
	else
	{
		scale = scr_viewsize->integer;
		if(cvar_drs_enable->integer)
		{
			// Ensure render extent stays below get_screen_image_extent() result
			scale = min(cvar_drs_maxscale->integer, scale);
		}
	}

	vkpt_extent_t result;
	result.width = (uint32_t)(qvk.extent_unscaled.width * (float)scale / 100.f);
	result.height = (uint32_t)(qvk.extent_unscaled.height * (float)scale / 100.f);

	result.width = (result.width + 1) & ~1;

	return result;
}

static vkpt_extent_t get_screen_image_extent(void)
{
	vkpt_extent_t result;
	if (cvar_drs_enable->integer)
	{
		int image_scale = max(cvar_drs_minscale->integer, cvar_drs_maxscale->integer);

		// An upscaler always produces the unscaled extent, so the images need at least that
		if(vkpt_upscaler_is_requested())
			image_scale = max(image_scale, 100);

		result.width = (uint32_t)(qvk.extent_unscaled.width * (float)image_scale / 100.f);
		result.height = (uint32_t)(qvk.extent_unscaled.height * (float)image_scale / 100.f);
	}
	else
	{
		result.width = max(qvk.extent_render.width, qvk.extent_unscaled.width);
		result.height = max(qvk.extent_render.height, qvk.extent_unscaled.height);
	}

	result.width = (result.width + 1) & ~1;

	return result;
}

void vkpt_reset_history()
{
	temporal_frame_valid = false;
	vkpt_upscaler_reset();
}

enum RIResult_e
vkpt_initialize_all(VkptInitFlags_t init_flags)
{
	vkpt_ri_wait_idle();

	qvk.extent_render = get_render_extent();
	qvk.extent_screen_images = get_screen_image_extent();

	qvk.extent_taa_images.width = max(qvk.extent_screen_images.width, qvk.extent_unscaled.width);
	qvk.extent_taa_images.height = max(qvk.extent_screen_images.height, qvk.extent_unscaled.height);

	qvk.gpu_slice_width = qvk.extent_render.width;

	for(int i = 0; i < LENGTH(vkpt_initialization); i++) {
		VkptInit_t *init = vkpt_initialization + i;
		if((init->flags & init_flags) != init_flags)
			continue;
		
		// some entries will respond to multiple events --- do not initialize twice
		if (init->is_initialized)
			continue;

		init->is_initialized = init->initialize
			? (init->initialize() == RI_SUCCESS)
			: 1;
		assert(init->is_initialized);

		if (!init->is_initialized)
		  Com_Error(ERR_FATAL, "Couldn't initialize %s.\n", init->name);
	}

	if ((VKPT_INIT_DEFAULT & init_flags) == init_flags)
	{
		if (!initialize_transparency())
			return RI_FAIL;
	}

	vkpt_textures_prefetch();

	water_normal_texture = IMG_Find("textures/water_n.tga", IT_SKIN, IF_PERMANENT);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_destroy_all(VkptInitFlags_t destroy_flags)
{
	vkpt_ri_wait_idle();

	for(int i = LENGTH(vkpt_initialization) - 1; i >= 0; i--) {
		VkptInit_t *init = vkpt_initialization + i;
		if((init->flags & destroy_flags) != destroy_flags)
			continue;
		
		// some entries will respond to multiple events --- do not destroy twice
		if (!init->is_initialized)
			continue;

		init->is_initialized = init->destroy
			? !(init->destroy() == RI_SUCCESS)
			: 0;
		assert(!init->is_initialized);
	}

	if ((VKPT_INIT_DEFAULT & destroy_flags) == destroy_flags)
	{
		destroy_transparency();
	}

	return RI_SUCCESS;
}

void
vkpt_reload_shader(void)
{
	char buf[1024];
#ifdef _WIN32
	FILE *f = _popen("compile_shaders.bat", "r");
#else
	FILE *f = popen("make -j compile_shaders", "r");
#endif
	if(f) {
		while(fgets(buf, sizeof buf, f)) {
			Com_Printf("%s", buf);
		}
#ifdef _WIN32
		_pclose(f);
#else
		pclose(f);
#endif
	}

	vkpt_destroy_all(VKPT_INIT_RELOAD_SHADER);
	vkpt_initialize_all(VKPT_INIT_RELOAD_SHADER);
}

static void vkpt_reload_textures(void)
{
	IMG_ReloadAll();
}

//
//
//

vkpt_refdef_t vkpt_refdef = {
	.z_near = 1.0f,
	.z_far  = 4096.0f,
};

QVK_t qvk = {
	.draw_width         = 1920,
	.draw_height        = 1080,
	.frame_counter      = 0,
};

enum RIResult_e
create_swapchain(void)
{
	if (qvk.draw_width == 0 || qvk.draw_height == 0)
		return RI_SUCCESS;

	qvk.surf_is_hdr = cvar_hdr->integer != 0;
	if (qvk.surf_is_hdr && !vkpt_ri_supports_hdr()) {
		Com_WPrintf("HDR was requested but no supported surface format was found.\n");
		Cvar_SetByVar(cvar_hdr, "0", FROM_CODE);
		qvk.surf_is_hdr = false;
	}
	qvk.surf_vsync = cvar_vsync->integer != 0;

	/* The swapchain, its image views and the semaphores used to acquire and
	 * present belong to RI, and so does the choice of the surface format. */
	const vkpt_ri_swapchain_desc_t desc = {
		.hdr    = qvk.surf_is_hdr,
		.vsync  = qvk.surf_vsync,
		.width  = qvk.draw_width,
		.height = qvk.draw_height,
	};
	struct RISwapchain *swapchain = vkpt_ri_create_swapchain(&desc);
	if (!swapchain) {
		Com_EPrintf("error creating swapchain\n");
		return RI_FAIL;
	}

	qvk.swapchain = swapchain;
	qvk.extent_unscaled.width = swapchain->width;
	qvk.extent_unscaled.height = swapchain->height;

	return RI_SUCCESS;
}

enum RIResult_e
create_command_rings_and_timelines(void)
{
	/* The command pools and their command buffers belong to RI:
	 * one ring per queue, with one pool per frame in flight. */
	qvk.cmd_buffers_graphics.ring = vkpt_ri_ring_create(false, MAX_FRAMES_IN_FLIGHT);
	qvk.cmd_buffers_transfer.ring = vkpt_ri_ring_create(true, MAX_FRAMES_IN_FLIGHT);
	if (!qvk.cmd_buffers_graphics.ring || !qvk.cmd_buffers_transfer.ring)
		return RI_FAIL;

	ri_timeline_init(&qvk.timeline_transfer, vkpt_ri_device());
	ri_timeline_init(&qvk.timeline_trace, vkpt_ri_device());
	ri_timeline_init(&qvk.timeline_frame, vkpt_ri_device());
	memset(qvk.frame_end, 0, sizeof(qvk.frame_end));

	return RI_SUCCESS;
}

#ifdef _WIN32
static void
check_driver_version(const struct RIPhysicalAdapter *adapter)
{
	const uint32_t *driver = adapter->driverVersion;

	if (adapter->vendor == RI_NVIDIA)
	{
		Com_Printf("NVIDIA GPU detected. Driver version: %u.%02u\n", driver[0], driver[1]);

		uint32_t required_major = 0;
		uint32_t required_minor = 0;
		int nfields = sscanf(cvar_min_driver_version_nvidia->string, "%u.%u", &required_major, &required_minor);
		if (nfields == 2 && (driver[0] < required_major || (driver[0] == required_major && driver[1] < required_minor)))
		{
			Com_Error(ERR_FATAL, "This game requires NVIDIA Graphics Driver version to be at least %u.%02u, "
				"while the installed version is %u.%02u.\nPlease update the NVIDIA Graphics Driver.",
				required_major, required_minor, driver[0], driver[1]);
		}
	}
	else if (adapter->isAMDProprietaryDriver)
	{
		Com_Printf("AMD GPU detected. Driver version: %s\n", adapter->driverInfo);

		uint32_t present[3] = { 0 }, required[3] = { 0 };
		int nfields_present = sscanf(adapter->driverInfo, "%u.%u.%u", &present[0], &present[1], &present[2]);
		int nfields_required = sscanf(cvar_min_driver_version_amd->string, "%u.%u.%u", &required[0], &required[1], &required[2]);

		if (nfields_present == 3 && nfields_required == 3)
		{
			int i = 0;
			while (i < 2 && present[i] == required[i])
				i++;
			if (present[i] < required[i])
			{
				Com_Error(ERR_FATAL, "This game requires AMD Radeon Software version to be at least %s, while the installed version is %s.\nPlease update the AMD Radeon Software.",
					cvar_min_driver_version_amd->string, adapter->driverInfo);
			}
		}
	}
}
#endif

static bool
init_device(void)
{
	char error[256];

	bool validation = false;
#if (!VKPT_USE_METAL)
	validation = cvar_vk_validation->integer != 0;
#endif
	if (!vkpt_ri_create_device(validation, error, sizeof(error))) {
		Com_Error(ERR_FATAL, "%s", error);
		return false;
	}
#ifdef _WIN32
	check_driver_version(&vkpt_ri_device()->physicalAdapter);
#endif

	qvk.queue_graphics = vkpt_ri_graphics_queue();
	qvk.queue_transfer = vkpt_ri_transfer_queue();
	qvk.timestampPeriod = ri_query_pool_timestamp_period_ns(vkpt_ri_device());
	return true;
}

enum RIResult_e
destroy_swapchain(void)
{
	vkpt_ri_destroy_swapchain();
	qvk.swapchain = NULL;
	qvk.frame_active = false;

	return RI_SUCCESS;
}

int
destroy_device(void)
{
	vkpt_ri_wait_idle();

	destroy_swapchain();

	ri_timeline_dispose(&qvk.timeline_transfer, vkpt_ri_device());
	ri_timeline_dispose(&qvk.timeline_trace, vkpt_ri_device());
	ri_timeline_dispose(&qvk.timeline_frame, vkpt_ri_device());

	vkpt_free_command_buffers(&qvk.cmd_buffers_graphics);
	vkpt_free_command_buffers(&qvk.cmd_buffers_transfer);

	/* the surface, the device and the renderer */
	vkpt_ri_destroy();

	return 0;
}

typedef struct entity_hash_s {
	unsigned int mesh : 8;
	unsigned int model : 9;
	unsigned int entity : 14;
	unsigned int bsp : 1;
} entity_hash_t;

static int entity_frame_num = 0;
static uint32_t model_entity_ids[2][MAX_MODEL_INSTANCES];
static int model_entity_id_count[2];
static int iqm_matrix_count[2];
static ModelInstance model_instances_prev[MAX_MODEL_INSTANCES];

#define MAX_MODEL_LIGHTS 16384
static int num_model_lights = 0;
static light_poly_t model_lights[MAX_MODEL_LIGHTS];

static pbr_material_t const * get_mesh_material(const entity_t* entity, const maliasmesh_t* mesh)
{
	if (entity->skin)
	{
		return MAT_ForSkin(IMG_ForHandle(entity->skin));
	}

	int skinnum = 0;
	if (mesh->materials[entity->skinnum])
		skinnum = entity->skinnum;

	return mesh->materials[skinnum];
}

typedef struct {
	uint32_t material_id;
	uint32_t shell;
} material_and_shell_t;

static material_and_shell_t compute_mesh_material_flags(const entity_t* entity, const model_t* model,
	const maliasmesh_t* mesh, bool is_viewer_weapon, bool is_double_sided, float alpha)
{
	pbr_material_t const* material = get_mesh_material(entity, mesh);
	material_and_shell_t mat_shell = {.material_id = 0, .shell = 0};

	if (!material)
	{
		Com_EPrintf("Cannot find material for model '%s'\n", model->name);
		return mat_shell;
	}

	uint32_t material_id = material->flags;

	if (MAT_IsKind(material_id, MATERIAL_KIND_INVISIBLE))
		return mat_shell; // skip the mesh

	if (MAT_IsKind(material_id, MATERIAL_KIND_CHROME))
		material_id = MAT_SetKind(material_id, MATERIAL_KIND_CHROME_MODEL);

	if (MAT_IsKind(material_id, MATERIAL_KIND_TRANSPARENT) || (MAT_IsKind(material_id, MATERIAL_KIND_REGULAR) && (alpha < 1.0f)))
		material_id = MAT_SetKind(material_id, MATERIAL_KIND_TRANSP_MODEL);

	if (model->model_class == MCLASS_EXPLOSION)
	{
		material_id = MAT_SetKind(material_id, MATERIAL_KIND_EXPLOSION);
		material_id |= MATERIAL_FLAG_LIGHT;
	}

	if (is_viewer_weapon)
		material_id |= MATERIAL_FLAG_WEAPON;

	if (is_double_sided)
		material_id |= MATERIAL_FLAG_DOUBLE_SIDED;

	if (!MAT_IsKind(material_id, MATERIAL_KIND_GLASS))
	{
	#if USE_DEBUG
		if (cvar_pt_test_shell->integer != 0)
			mat_shell.shell = cvar_pt_test_shell->integer;
	#endif

		if ((entity->flags & RF_IR_VISIBLE) && (vkpt_refdef.fd->rdflags & RDF_IRGOGGLES)) {
			// IR googgles: force red shell
			mat_shell.shell |= SHELL_RED;
		} else {
			if (entity->flags & RF_SHELL_HALF_DAM)
				mat_shell.shell |= SHELL_HALF_DAM;
			if (entity->flags & RF_SHELL_DOUBLE)
				mat_shell.shell |= SHELL_DOUBLE;
			if (entity->flags & RF_SHELL_RED)
				mat_shell.shell |= SHELL_RED;
			if (entity->flags & RF_SHELL_GREEN)
				mat_shell.shell |= SHELL_GREEN;
			if (entity->flags & RF_SHELL_BLUE)
				mat_shell.shell |= SHELL_BLUE;
		}
	}

	if (mesh->handedness)
		material_id |= MATERIAL_FLAG_HANDEDNESS;

	mat_shell.material_id = material_id;

	return mat_shell;
}

static void fill_model_instance(ModelInstance* instance, const entity_t* entity, const model_t* model, const maliasmesh_t* mesh,
	const float* transform, material_and_shell_t mat_shell, int instance_index, int iqm_matrix_index)
{
	int cluster = -1;
	if (bsp_world_model)
		cluster = BSP_PointLeaf(bsp_world_model->nodes, entity->origin)->cluster;
	
	int frame = entity->frame;
	int oldframe = entity->oldframe;
	if (frame >= model->numframes) frame = 0;
	if (oldframe >= model->numframes) oldframe = 0;

	memcpy(instance->transform, transform, sizeof(float) * 16);
	memcpy(instance->transform_prev, transform, sizeof(float) * 16);
	instance->material = mat_shell.material_id;
	instance->shell = mat_shell.shell;
	instance->cluster = cluster;
	instance->source_buffer_idx = (int)(model - r_models) + VERTEX_BUFFER_FIRST_MODEL;
	instance->prim_count = mesh->numtris;
	instance->prim_offset_curr_pose_curr_frame = mesh->tri_offset + frame * mesh->numtris;
	instance->prim_offset_prev_pose_curr_frame = mesh->tri_offset + oldframe * mesh->numtris;
	instance->prim_offset_curr_pose_prev_frame = instance->prim_offset_curr_pose_curr_frame;
	instance->prim_offset_prev_pose_prev_frame = instance->prim_offset_prev_pose_curr_frame;
	instance->pose_lerp_curr_frame = entity->backlerp;
	instance->pose_lerp_prev_frame = instance->pose_lerp_curr_frame;
	instance->iqm_matrix_offset_curr_frame = iqm_matrix_index;
	instance->iqm_matrix_offset_prev_frame = instance->iqm_matrix_offset_curr_frame;
	instance->alpha_and_frame = floatToHalf((entity->flags & RF_TRANSLUCENT) ? entity->alpha : 1.0f);
	instance->render_buffer_idx = 0; // to be filled later
	instance->render_prim_offset = 0;

	// If this is a static wall light model, the renderer creates a custom set of light polys
	// for this model. Mark the material with the light flag to avoid double contribution and noise
	// from the GI rays. This (together with the custom lights) is a hack that should be replaced
	// by a better model that has a separate mesh for the light rod.
	if (model->model_class == MCLASS_STATIC_LIGHT)
		instance->material |= MATERIAL_FLAG_LIGHT;
}

static void add_dlight_spot(const dlight_t* light, DynLightData* dynlight_data)
{
	// Copy spot data
	VectorCopy(light->spot.direction, dynlight_data->spot_direction);
	switch(light->spot.emission_profile)
	{
	case DLIGHT_SPOT_EMISSION_PROFILE_FALLOFF:
		dynlight_data->type |= DYNLIGHT_SPOT_EMISSION_PROFILE_FALLOFF << 16;
		dynlight_data->spot_data = floatToHalf(light->spot.cos_total_width) | (floatToHalf(light->spot.cos_falloff_start) << 16);
		break;
	case DLIGHT_SPOT_EMISSION_PROFILE_AXIS_ANGLE_TEXTURE:
		dynlight_data->type |= DYNLIGHT_SPOT_EMISSION_PROFILE_AXIS_ANGLE_TEXTURE << 16;
		dynlight_data->spot_data = floatToHalf(light->spot.total_width) | (light->spot.texture << 16);
		break;
	}
}

static void
add_dlights(const dlight_t* lights, int num_lights, QVKUniformBuffer_t* ubo)
{
	ubo->num_dyn_lights = 0;

	for (int i = 0; i < num_lights; i++)
	{
		const dlight_t* light = lights + i;

		DynLightData* dynlight_data = ubo->dyn_light_data + ubo->num_dyn_lights;
		VectorCopy(light->origin, dynlight_data->center);
		VectorScale(light->color, light->intensity / 25.f, dynlight_data->color);
		dynlight_data->radius = light->radius;
		switch(light->light_type) {
		case DLIGHT_SPHERE:
			dynlight_data->type = DYNLIGHT_SPHERE;
			break;
		case DLIGHT_SPOT:
			dynlight_data->type = DYNLIGHT_SPOT;
			add_dlight_spot(light, dynlight_data);
			break;
		}

		ubo->num_dyn_lights++;
	}
}

static inline void transform_point(const float* p, const float* matrix, float* result)
{
	vec4_t point = { p[0], p[1], p[2], 1.f };
	vec4_t transformed;
	mult_matrix_vector(transformed, matrix, point);
	VectorCopy(transformed, result); // vec4 -> vec3
}

static void instance_model_lights(int num_light_polys, const light_poly_t* light_polys, const float* transform)
{
	for (int nlight = 0; nlight < num_light_polys; nlight++)
	{
		if (num_model_lights >= MAX_MODEL_LIGHTS)
		{
			assert(!"Model light count overflow");
			break;
		}

		const light_poly_t* src_light = light_polys + nlight;
		light_poly_t* dst_light = model_lights + num_model_lights;

		// Transform the light's positions and center
		transform_point(src_light->positions + 0, transform, dst_light->positions + 0);
		transform_point(src_light->positions + 3, transform, dst_light->positions + 3);
		transform_point(src_light->positions + 6, transform, dst_light->positions + 6);
		transform_point(src_light->off_center, transform, dst_light->off_center);

		// Find the cluster based on the center. Maybe it's OK to use the model's cluster, need to test.
		dst_light->cluster = BSP_PointLeaf(bsp_world_model->nodes, dst_light->off_center)->cluster;

		// We really need to map these lights to a cluster
		if (dst_light->cluster < 0)
			continue;

		// Copy the other light properties
		VectorCopy(src_light->color, dst_light->color);
		dst_light->material = src_light->material;
		dst_light->style = src_light->style;

		num_model_lights++;
	}
}
static const mat4 g_identity_transform = {
	{ 1.f, 0.f, 0.f, 0.f },
	{ 0.f, 1.f, 0.f, 0.f },
	{ 0.f, 0.f, 1.f, 0.f },
	{ 0.f, 0.f, 0.f, 1.f }
};

static void process_bsp_entity(const entity_t* entity, int* instance_count)
{
	InstanceBuffer* uniform_instance_buffer = &vkpt_refdef.uniform_instance_buffer;

	const int current_instance_idx = *instance_count;
	if (current_instance_idx >= MAX_MODEL_INSTANCES)
	{
		assert(!"Entity count overflow");
		return;
	}
	
	float transform[16];
	create_entity_matrix(transform, (entity_t*)entity);

	bsp_model_t* model = vkpt_refdef.bsp_mesh_world.models + (~entity->model);

	vec3_t origin;
	transform_point(model->center, transform, origin);
	int cluster = BSP_PointLeaf(bsp_world_model->nodes, origin)->cluster;

	if (cluster < 0)
	{
		// In some cases, a model slides into a wall, like a push button, so that its center 
		// is no longer in any BSP node. We still need to assign a cluster to the model,
		// so try the corners of the model instead, see if any of them has a valid cluster.

		for (int corner = 0; corner < 8; corner++)
		{
			vec3_t corner_pt = {
				(corner & 1) ? model->aabb_max[0] : model->aabb_min[0],
				(corner & 2) ? model->aabb_max[1] : model->aabb_min[1],
				(corner & 4) ? model->aabb_max[2] : model->aabb_min[2]
			};

			vec3_t corner_pt_world;
			transform_point(corner_pt, transform, corner_pt_world);

			cluster = BSP_PointLeaf(bsp_world_model->nodes, corner_pt_world)->cluster;

			if (cluster >= 0)
				break;
		}
	}

	entity_hash_t hash;
	hash.entity = entity->id;
	hash.model = ~entity->model;
	hash.mesh = 0;
	hash.bsp = 1;

	memcpy(&model_entity_ids[entity_frame_num][current_instance_idx], &hash, sizeof(uint32_t));

	float model_alpha = (entity->flags & RF_TRANSLUCENT) ? entity->alpha : 1.f;
	ModelInstance* mi = uniform_instance_buffer->model_instances + current_instance_idx;
	memcpy(&mi->transform, transform, sizeof(transform));
	memcpy(&mi->transform_prev, transform, sizeof(transform));
	mi->material = 0;
	mi->cluster = cluster;
	mi->source_buffer_idx = VERTEX_BUFFER_WORLD;
	mi->prim_count = model->geometry.prim_counts[0];
	mi->prim_offset_curr_pose_curr_frame = 0; // bsp models are not processed by the instancing shader
	mi->prim_offset_prev_pose_curr_frame = 0;
	mi->prim_offset_curr_pose_prev_frame = 0;
	mi->prim_offset_prev_pose_prev_frame = 0;
	mi->pose_lerp_curr_frame = 0.f;
	mi->pose_lerp_prev_frame = 0.f;
	mi->iqm_matrix_offset_curr_frame = -1;
	mi->iqm_matrix_offset_prev_frame = -1;
	mi->alpha_and_frame = (entity->frame << 16) | floatToHalf(model_alpha);
	mi->render_buffer_idx = VERTEX_BUFFER_WORLD;
	mi->render_prim_offset = model->geometry.prim_offsets[0];
	
	instance_model_lights(model->num_light_polys, model->light_polys, transform);

	vkpt_pt_instance_model_blas(&model->geometry, mi->transform, VERTEX_BUFFER_WORLD, current_instance_idx, (model_alpha < 1.f) ? AS_FLAG_TRANSPARENT : 0);

	if (!model->transparent)
	{
		vkpt_shadow_map_add_instance(transform, &qvk.buf_world, vkpt_refdef.bsp_mesh_world.vertex_data_offset
			+ mi->render_prim_offset * sizeof(prim_positions_t), mi->prim_count);
	}

	(*instance_count)++;
}

#define MESH_FILTER_TRANSPARENT 1
#define MESH_FILTER_OPAQUE 2
#define MESH_FILTER_MASKED 4
#define MESH_FILTER_ALL 7

static void process_regular_entity(
	const entity_t* entity, 
	const model_t* model, 
	bool is_viewer_weapon, 
	bool is_double_sided, 
	int* instance_count, 
	int* animated_count, 
	int* num_instanced_prim, 
	int mesh_filter, 
	bool* contains_transparent,
	bool* contains_masked,
	int* iqm_matrix_offset,
	float* iqm_matrix_data)
{
	InstanceBuffer* uniform_instance_buffer = &vkpt_refdef.uniform_instance_buffer;

	float transform[16];
	if (is_viewer_weapon)
		create_viewweapon_matrix(transform, (entity_t *)entity);
	else
		create_entity_matrix(transform, (entity_t*)entity);
	
	int current_instance_index = *instance_count;
	int current_animated_index = *animated_count;
	int current_num_instanced_prim = *num_instanced_prim;

	if (contains_transparent)
		*contains_transparent = false;

	int iqm_matrix_index = -1;
	if (model->iqmData && model->iqmData->num_poses)
	{
		iqm_matrix_index = *iqm_matrix_offset;
		
		if (iqm_matrix_index + model->iqmData->num_poses > MAX_IQM_MATRICES)
		{
			assert(!"IQM matrix buffer overflow");
			return;
		}
		
		R_ComputeIQMTransforms(model->iqmData, entity, iqm_matrix_data + (iqm_matrix_index * 12));
		
		*iqm_matrix_offset += (int)model->iqmData->num_poses;
	}

	float alpha = (entity->flags & RF_TRANSLUCENT) ? entity->alpha : 1.f;

	bool use_static_blas = vkpt_model_is_static(model) && (mesh_filter != MESH_FILTER_ALL);

	const model_vbo_t* vbo = vkpt_get_model_vbo(model);

	if (use_static_blas)
	{
		const model_geometry_t* geom = NULL;

		if (mesh_filter & MESH_FILTER_MASKED)
			geom = &vbo->geom_masked;
		else if (mesh_filter & MESH_FILTER_TRANSPARENT)
			geom = &vbo->geom_transparent;
		else
			geom = &vbo->geom_opaque;
		
		if (!vkpt_accel_is_empty(&geom->blas))
		{
			// ugly typecast
			mat4 transform_;
			memcpy(transform_, transform, sizeof(mat4));

			uint32_t model_index = (uint32_t)(model - r_models);

			vkpt_pt_instance_model_blas(geom, transform_, VERTEX_BUFFER_FIRST_MODEL + model_index, current_instance_index, (alpha < 1.f) ? AS_FLAG_TRANSPARENT : 0);
		}
	}

	for (int i = 0; i < model->nummeshes; i++)
	{
		const maliasmesh_t* mesh = model->meshes + i;

		if (current_instance_index >= MAX_MODEL_INSTANCES)
		{
			assert(!"Model instance count overflow");
			break;
		}

		if (!use_static_blas && current_animated_index >= MAX_MODEL_INSTANCES)
		{
			assert(!"Animated model count overflow");
			break;
		}

		if (mesh->tri_offset < 0)
		{
			// failed to upload the vertex data - don't instance this mesh
			continue;
		}

		material_and_shell_t mat_shell = compute_mesh_material_flags(entity, model, mesh, is_viewer_weapon, is_double_sided, alpha);

		if (!mat_shell.material_id)
			continue;

		if (MAT_IsMasked(mat_shell.material_id))
		{
			if (contains_masked)
				*contains_masked = true;

			if (!(mesh_filter & MESH_FILTER_MASKED))
				continue;
		}
		else if (MAT_IsTransparent(mat_shell.material_id) || (alpha < 1.0f))
		{
			if(contains_transparent)
				*contains_transparent = true;

			if(!(mesh_filter & MESH_FILTER_TRANSPARENT))
				continue;
		}
		else
		{
			if (!(mesh_filter & MESH_FILTER_OPAQUE))
				continue;
		}

		entity_hash_t hash;
		hash.entity = entity->id;
		hash.model = entity->model;
		hash.mesh = i;
		hash.bsp = 0;

		memcpy(&model_entity_ids[entity_frame_num][current_instance_index], &hash, sizeof(uint32_t));
		
		ModelInstance* mi = uniform_instance_buffer->model_instances + current_instance_index;

		fill_model_instance(mi, entity, model, mesh, transform, mat_shell,
			current_instance_index, iqm_matrix_index);

		if (use_static_blas)
		{
			mi->render_buffer_idx = mi->source_buffer_idx;
			mi->render_prim_offset = mi->prim_offset_curr_pose_curr_frame;

			if (!MAT_IsTransparent(mat_shell.material_id))
			{
				vkpt_shadow_map_add_instance(transform, &vbo->buffer, vbo->vertex_data_offset
					+ mi->render_prim_offset * sizeof(prim_positions_t), mi->prim_count);
			}
		}
		else
		{
			uniform_instance_buffer->animated_model_indices[current_animated_index] = current_instance_index;

			mi->render_buffer_idx = VERTEX_BUFFER_INSTANCED;
			mi->render_prim_offset = current_num_instanced_prim;

			current_animated_index++;
			current_num_instanced_prim += mesh->numtris;
		}

		current_instance_index++;
	}

	// add cylinder lights for wall lamps
	if (model->model_class == MCLASS_STATIC_LIGHT)
	{
		vec4_t begin, end, color;
		vec4_t offset1 = { 0.f, 0.5f, -10.f, 1.f };
		vec4_t offset2 = { 0.f, 0.5f,  10.f, 1.f };

		mult_matrix_vector(begin, transform, offset1);
		mult_matrix_vector(end, transform, offset2);
		VectorSet(color, 0.25f, 0.5f, 0.07f);

		vkpt_build_cylinder_light(model_lights, &num_model_lights, MAX_MODEL_LIGHTS, bsp_world_model, begin, end, color, 1.5f);
	}

	*instance_count = current_instance_index;
	*animated_count = current_animated_index;
	*num_instanced_prim = current_num_instanced_prim;
}

static void
prepare_entities(EntityUploadInfo* upload_info)
{
	entity_frame_num = !entity_frame_num;

	InstanceBuffer* instance_buffer = &vkpt_refdef.uniform_instance_buffer;
	
	static int transparent_model_indices[MAX_ENTITIES];
	static int masked_model_indices[MAX_ENTITIES];
	static int viewer_model_indices[MAX_ENTITIES];
	static int viewer_weapon_indices[MAX_ENTITIES];
	static int explosion_indices[MAX_ENTITIES];
	int transparent_model_num = 0;
	int masked_model_num = 0;
	int viewer_model_num = 0;
	int viewer_weapon_num = 0;
	int explosion_num = 0;

	int model_instance_idx = 0;
	int num_instanced_prim = 0; /* need to track this here to find lights */
	int instance_idx = 0;
	int iqm_matrix_offset = 0;

	const bool first_person_model = (cl_player_model->integer == CL_PLAYER_MODEL_FIRST_PERSON) && cl.baseclientinfo.model;

	for (int i = 0; i < vkpt_refdef.fd->num_entities; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + i;

		if (entity->model & 0x80000000)
		{
			process_bsp_entity(entity, &model_instance_idx); /* embedded in bsp */
		}
		else
		{
			const model_t* model = MOD_ForHandle(entity->model);
			if (model == NULL || model->meshes == NULL)
				continue;

			if (entity->flags & RF_VIEWERMODEL)
				viewer_model_indices[viewer_model_num++] = i;
			else if (entity->flags & RF_WEAPONMODEL)
				viewer_weapon_indices[viewer_weapon_num++] = i;
			else if (model->model_class == MCLASS_EXPLOSION || model->model_class == MCLASS_FLASH)
				explosion_indices[explosion_num++] = i;
			else
			{
				bool contains_transparent = false;
				bool contains_masked = false;
				process_regular_entity(entity, model, false, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
					MESH_FILTER_OPAQUE, &contains_transparent, &contains_masked, &iqm_matrix_offset, qvk.iqm_matrices_shadow);

				if (contains_transparent)
					transparent_model_indices[transparent_model_num++] = i;
				if (contains_masked)
					masked_model_indices[masked_model_num++] = i;
			}

			if (model->num_light_polys > 0)
			{
				float transform[16];
				const bool is_viewer_weapon = (entity->flags & RF_WEAPONMODEL) != 0;
				if (is_viewer_weapon)
					create_viewweapon_matrix(transform, (entity_t*)entity);
				else
					create_entity_matrix(transform, (entity_t*)entity);

				instance_model_lights(model->num_light_polys, model->light_polys, transform);
			}
		}
	}

	upload_info->opaque_prim_count = num_instanced_prim;
	upload_info->transparent_prim_offset = num_instanced_prim;
	
	for (int i = 0; i < transparent_model_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + transparent_model_indices[i];

		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, false, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_TRANSPARENT, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
	}

	upload_info->transparent_prim_count = num_instanced_prim - upload_info->transparent_prim_offset;
	upload_info->masked_prim_offset = num_instanced_prim;

	for (int i = 0; i < masked_model_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + masked_model_indices[i];
		
		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, false, true, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_MASKED, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
	}

	upload_info->masked_prim_count = num_instanced_prim - upload_info->masked_prim_offset;
	upload_info->viewer_model_prim_offset = num_instanced_prim;
	
	if (first_person_model)
	{
		for (int i = 0; i < viewer_model_num; i++)
		{
			const entity_t* entity = vkpt_refdef.fd->entities + viewer_model_indices[i];
			const model_t* model = MOD_ForHandle(entity->model);
			process_regular_entity(entity, model, false, true, &model_instance_idx, &instance_idx, &num_instanced_prim,
				MESH_FILTER_ALL, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
		}
	}

	upload_info->viewer_model_prim_count = num_instanced_prim - upload_info->viewer_model_prim_offset;
	upload_info->viewer_weapon_prim_offset = num_instanced_prim;

	upload_info->weapon_left_handed = false;
	
	for (int i = 0; i < viewer_weapon_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + viewer_weapon_indices[i];
		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, true, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_ALL, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);

		if (info_hand->integer == 1)
			upload_info->weapon_left_handed = true;
	}

	upload_info->viewer_weapon_prim_count = num_instanced_prim - upload_info->viewer_weapon_prim_offset;
	upload_info->explosions_prim_offset = num_instanced_prim;
	
	for (int i = 0; i < explosion_num; i++)
	{
		const entity_t* entity = vkpt_refdef.fd->entities + explosion_indices[i];
		const model_t* model = MOD_ForHandle(entity->model);
		process_regular_entity(entity, model, false, false, &model_instance_idx, &instance_idx, &num_instanced_prim,
			MESH_FILTER_ALL, NULL, NULL, &iqm_matrix_offset, qvk.iqm_matrices_shadow);
	}

	upload_info->explosions_prim_count = num_instanced_prim - upload_info->explosions_prim_offset;

	upload_info->num_instances = instance_idx;
	upload_info->num_prims  = num_instanced_prim;
	
	memset(instance_buffer->model_current_to_prev, -1, sizeof(instance_buffer->model_current_to_prev));
	memset(instance_buffer->model_prev_to_current, -1, sizeof(instance_buffer->model_prev_to_current));
	
	model_entity_id_count[entity_frame_num] = model_instance_idx;
	for(int i = 0; i < model_entity_id_count[entity_frame_num]; i++) {
		for(int j = 0; j < model_entity_id_count[!entity_frame_num]; j++) {
			entity_hash_t hash;
			memcpy(&hash, &model_entity_ids[entity_frame_num][i], sizeof(entity_hash_t));

			if(model_entity_ids[entity_frame_num][i] == model_entity_ids[!entity_frame_num][j] && hash.entity != 0u) {
				instance_buffer->model_current_to_prev[i] = j;
				instance_buffer->model_prev_to_current[j] = i;

				// Copy the "prev" instance paramters from the previous frame's instance buffer
				ModelInstance* mi_curr = instance_buffer->model_instances + i;
				ModelInstance* mi_prev = model_instances_prev + j;

				memcpy(mi_curr->transform_prev, mi_prev->transform, sizeof(mi_curr->transform_prev));
				mi_curr->prim_offset_curr_pose_prev_frame = mi_prev->prim_offset_curr_pose_curr_frame;
				mi_curr->prim_offset_prev_pose_prev_frame = mi_prev->prim_offset_prev_pose_curr_frame;
				mi_curr->pose_lerp_prev_frame = mi_prev->pose_lerp_curr_frame;
				mi_curr->iqm_matrix_offset_prev_frame = mi_prev->iqm_matrix_offset_curr_frame;
			}
		}
	}

	// Store the number of IQM matrices for the next frame
	iqm_matrix_count[entity_frame_num] = iqm_matrix_offset;

	if (iqm_matrix_count[entity_frame_num] > 0)
	{
		// If we had some matrices previously...
		if (iqm_matrix_count[!entity_frame_num] > 0)
		{
			// Copy over the previous frame IQM matrices into an offset location in the current frame buffer
			memcpy(qvk.iqm_matrices_shadow + (iqm_matrix_count[entity_frame_num] * 12),
				qvk.iqm_matrices_prev, iqm_matrix_count[!entity_frame_num] * 12 * sizeof(float));

			// Patch the previous matrix offsets to point at the new locations
			for (int i = 0; i < model_entity_id_count[entity_frame_num]; i++)
			{
				ModelInstance* instance = &instance_buffer->model_instances[i];
				if (instance->iqm_matrix_offset_prev_frame >= 0) {
					// Offset = current matrix count
					instance->iqm_matrix_offset_prev_frame += iqm_matrix_count[entity_frame_num];
				}
			}
		}

		// Store the current matrices for the next frame
		memcpy(qvk.iqm_matrices_prev, qvk.iqm_matrices_shadow, iqm_matrix_count[entity_frame_num] * 12 * sizeof(float));

		// Upload the current matrices to the staging buffer
		IqmMatrixBuffer* iqm_matrix_staging = buffer_map(&qvk.buf_iqm_matrices_staging[qvk.current_frame_index]);

		int total_matrix_count = (iqm_matrix_count[entity_frame_num] + iqm_matrix_count[!entity_frame_num]);
		memcpy(iqm_matrix_staging, qvk.iqm_matrices_shadow, total_matrix_count * 12 * sizeof(float));

		buffer_unmap(&qvk.buf_iqm_matrices_staging[qvk.current_frame_index]);
	}

	// Save the current model instances for the next frame
	memcpy(model_instances_prev, instance_buffer->model_instances, sizeof(ModelInstance) * model_entity_id_count[entity_frame_num]);
}


static void
process_render_feedback(ref_feedback_t *feedback, mleaf_t* viewleaf, bool* sun_visible, float* adapted_luminance)
{
	if (viewleaf)
		feedback->viewcluster = viewleaf->cluster;
	else
		feedback->viewcluster = -1;

	{
		static char const * unknown = "<unknown>";
		char const * view_material = unknown;
		char const * view_material_override = unknown;
		ReadbackBuffer readback;
		vkpt_readback(&readback);
		if (readback.material != ~0u)
		{
			int material_id = readback.material & MATERIAL_INDEX_MASK;
			feedback->view_material_index = material_id;
			pbr_material_t const* material = MAT_ForIndex(material_id);
			if (material)
			{
				image_t const* image = material->image_base;
				if (image)
				{
					view_material = image->name;
					view_material_override = image->filepath;
				}
			}
		}
		else
			feedback->view_material_index = -1;
		strcpy(feedback->view_material, view_material);
		strcpy(feedback->view_material_override, view_material_override);

		feedback->lookatcluster = readback.cluster;
		feedback->num_light_polys = 0;

		if (vkpt_refdef.bsp_mesh_world_loaded && feedback->lookatcluster >= 0 && feedback->lookatcluster < vkpt_refdef.bsp_mesh_world.num_clusters)
		{
			int* light_offsets = vkpt_refdef.bsp_mesh_world.cluster_light_offsets + feedback->lookatcluster;
			feedback->num_light_polys = light_offsets[1] - light_offsets[0];
		}

		VectorCopy(readback.hdr_color, feedback->hdr_color);
		feedback->adapted_luminance = readback.adapted_luminance;

		*sun_visible = readback.sun_luminance > 0.f;
		*adapted_luminance = readback.adapted_luminance;
	}
}

typedef struct reference_mode_s 
{
	/* flt_enable: demodulated lighting, TAA and MetalFX. The lighting itself
	 * comes filtered from the radiance cascades either way. */
	bool enable_denoiser;
	int reflect_refract;
} reference_mode_t;

/* A temporal upscaler (flt_upscaler) resolves this frame. It needs
 * the demodulated pipeline and a pinhole camera; its context is prepared
 * for exactly this frame's render and display extents. */
static bool
upscaler_frame_active(const reference_mode_t* ref_mode)
{
	return ref_mode->enable_denoiser &&
		vkpt_upscaler_is_enabled() && !qvk.frame_menu_mode &&
		cvar_pt_projection->integer == PROJECTION_RECTILINEAR;
}

static void
evaluate_reference_mode(reference_mode_t* ref_mode)
{
	ref_mode->enable_denoiser = !!cvar_flt_enable->integer;
	ref_mode->reflect_refract = min(10, max(0, cvar_pt_reflect_refract->integer));
}

static void
evaluate_taa_settings(const reference_mode_t* ref_mode)
{
	qvk.effective_aa_mode = AA_MODE_OFF;
	qvk.extent_taa_output = qvk.extent_render;

	if (!ref_mode->enable_denoiser)
		return;

	bool upscaler_active = upscaler_frame_active(ref_mode);
	int flt_taa = cvar_flt_taa->integer;

	/* The upscaler owns anti-aliasing and the upscale, and must not be
	 * combined with TAA or TAAU. */
	if (upscaler_active)
	{
		/* It consumes the interleaved render-resolution color. TAA_OUTPUT is
		 * its presentation-resolution destination. */
		qvk.effective_aa_mode = AA_MODE_OFF;
		qvk.extent_taa_output = qvk.extent_unscaled;
		return;
	}
	if (flt_taa == AA_MODE_TAA)
	{
		qvk.effective_aa_mode = AA_MODE_TAA;
	}
	else if (flt_taa == AA_MODE_UPSCALE) // TAAU
	{
		if (qvk.extent_render.width > qvk.extent_unscaled.width || qvk.extent_render.height > qvk.extent_unscaled.height)
		{
			qvk.effective_aa_mode = AA_MODE_TAA;
		}
		else
		{
			/* TAAU produces the display-resolution image itself; upscaler frames
			 * returned above, so nothing else upscales after this pass. */
			qvk.effective_aa_mode = AA_MODE_UPSCALE;
			qvk.extent_taa_output = qvk.extent_unscaled;
		}
	}
}

static void
prepare_sky_matrix(float time, vec3_t sky_matrix[3])
{
	if (sky_rotation != 0.f)
	{
		SetupRotationMatrix(sky_matrix, sky_axis, (sky_autorotate ? time : 1.f) * sky_rotation);
	}
	else
	{
		VectorSet(sky_matrix[0], 1.f, 0.f, 0.f);
		VectorSet(sky_matrix[1], 0.f, 1.f, 0.f);
		VectorSet(sky_matrix[2], 0.f, 0.f, 1.f);
	}
}

static void
prepare_camera(const vec3_t position, const vec3_t direction, mat4_t data)
{
	vec3_t forward, right, up;
	VectorCopy(direction, forward);
	VectorNormalize(forward);

	if (fabsf(forward[2]) < 0.99f)
		VectorSet(up, 0.f, 0.f, 1.f);
	else
		VectorSet(up, 0.f, 1.f, 0.f);

	CrossProduct(forward, up, right);
	CrossProduct(right, forward, up);
	VectorNormalize(up);
	VectorNormalize(right);

	float aspect = 1.75f;
	float tan_half_fov_x = 1.f;
	float tan_half_fov_y = tan_half_fov_x / aspect;

	VectorCopy(position, data + 0);
	VectorCopy(forward, data + 4);
	VectorMA(data + 4, -tan_half_fov_x, right, data + 4);
	VectorMA(data + 4, tan_half_fov_y, up, data + 4);
	VectorScale(right, 2.f * tan_half_fov_x, data + 8);
	VectorScale(up, -2.f * tan_half_fov_y, data + 12);
}

static void
prepare_viewmatrix(refdef_t *fd)
{
	create_view_matrix(vkpt_refdef.view_matrix, fd);
	inverse(vkpt_refdef.view_matrix, vkpt_refdef.view_matrix_inv);
}

static void
prepare_ubo(refdef_t *fd, mleaf_t* viewleaf, const reference_mode_t* ref_mode, const vec3_t sky_matrix[3], bool render_world)
{
	const bsp_mesh_t* wm = &vkpt_refdef.bsp_mesh_world;

	float P[16];

	QVKUniformBuffer_t *ubo = &vkpt_refdef.uniform_buffer;
	memcpy(ubo->V_prev, ubo->V, sizeof(float) * 16);
	memcpy(ubo->P_prev, ubo->P, sizeof(float) * 16);
	memcpy(ubo->invP_prev, ubo->invP, sizeof(float) * 16);
	ubo->cylindrical_hfov_prev = ubo->cylindrical_hfov;
	ubo->prev_taa_output_width = ubo->taa_output_width;
	ubo->prev_taa_output_height = ubo->taa_output_height;

	{
		float raw_proj[16];
		create_projection_matrix(raw_proj, vkpt_refdef.z_near, vkpt_refdef.z_far, fd->fov_x, fd->fov_y);

		// In some cases (ex.: player setup), 'fd' will describe a viewport that is not full screen.
		// Simulate that with a projection matrix adjustment to avoid modifying the rendering code.

		float viewport_proj[16] = {
			[0] = (float)fd->width / (float)qvk.extent_unscaled.width,
			[12] = (float)(fd->x * 2 + fd->width - (int)qvk.extent_unscaled.width) / (float)qvk.extent_unscaled.width,
			[5] = (float)fd->height / (float)qvk.extent_unscaled.height,
			[13] = -(float)(fd->y * 2 + fd->height - (int)qvk.extent_unscaled.height) / (float)qvk.extent_unscaled.height,
			[10] = 1.f,
			[15] = 1.f
		};

		mult_matrix_matrix(P, viewport_proj, raw_proj);
	}
	memcpy(ubo->V, vkpt_refdef.view_matrix, sizeof(float) * 16);
	memcpy(ubo->P, P, sizeof(float) * 16);
	memcpy(ubo->invV, vkpt_refdef.view_matrix_inv, sizeof(float) * 16);
	inverse(P, *ubo->invP);

	float vfov = fd->fov_y * (float)M_PI / 180.f;
	float unscaled_aspect = (float)qvk.extent_unscaled.width / (float)qvk.extent_unscaled.height;
	float rad_per_pixel;
	float fov_scale[2] = { 0.f, 0.f };

	switch (cvar_pt_projection->integer)
	{
	case PROJECTION_PANINI:
		fov_scale[1] = tanf(vfov / 2.f);
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	case PROJECTION_STEREOGRAPHIC:
		fov_scale[1] = tanf(vfov / 2.f * STEREOGRAPHIC_ANGLE);
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	case PROJECTION_CYLINDRICAL:
		rad_per_pixel = atanf(tanf(fd->fov_y * (float)M_PI / 360.f) / ((float)qvk.extent_unscaled.height * 0.5f));
		ubo->cylindrical_hfov = rad_per_pixel * (float)qvk.extent_unscaled.width;
		break;
	case PROJECTION_EQUIRECTANGULAR:
		fov_scale[1] = vfov / 2.f;
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	case PROJECTION_MERCATOR:
		fov_scale[1] = logf(tanf((float)M_PI * 0.25f + (vfov / 2.f) * 0.5f));
		fov_scale[0] = fov_scale[1] * unscaled_aspect;
		break;
	}

	ubo->projection_fov_scale_prev[0] = ubo->projection_fov_scale[0];
	ubo->projection_fov_scale_prev[1] = ubo->projection_fov_scale[1];
	ubo->projection_fov_scale[0] = fov_scale[0];
	ubo->projection_fov_scale[1] = fov_scale[1];
	ubo->pt_projection = render_world ? cvar_pt_projection->integer : 0; // always use rectilinear projection when rendering the player setup view
	ubo->current_frame_idx = qvk.frame_counter;
	ubo->width = qvk.extent_render.width;
	ubo->height = qvk.extent_render.height;
	ubo->prev_width = qvk.extent_render_prev.width;
	ubo->prev_height = qvk.extent_render_prev.height;
	ubo->inv_width = 1.0f / (float)qvk.extent_render.width;
	ubo->inv_height = 1.0f / (float)qvk.extent_render.height;
	ubo->unscaled_width = qvk.extent_unscaled.width;
	ubo->unscaled_height = qvk.extent_unscaled.height;
	ubo->taa_image_width = qvk.extent_taa_images.width;
	ubo->taa_image_height = qvk.extent_taa_images.height;
	ubo->taa_output_width = qvk.extent_taa_output.width;
	ubo->taa_output_height = qvk.extent_taa_output.height;
	ubo->current_gpu_slice_width = qvk.gpu_slice_width;
	ubo->prev_gpu_slice_width = qvk.gpu_slice_width_prev;
	ubo->screen_image_width = qvk.extent_screen_images.width;
	ubo->screen_image_height = qvk.extent_screen_images.height;
	ubo->water_normal_texture = water_normal_texture - r_images;
	ubo->pt_swap_checkerboard = 0;
	ubo->ui_color_scale =
		qvk.surf_is_hdr ? (cvar_ui_hdr_nits->value * 0.0125) // an scRGB luminance of 1.0 is defined as 80 nits
						: 1.f /* no change */;

	qvk.extent_render_prev = qvk.extent_render;
	qvk.gpu_slice_width_prev = qvk.gpu_slice_width;

	int camera_cluster_contents = viewleaf ? viewleaf->contents : 0;

	if (camera_cluster_contents & CONTENTS_WATER)
		ubo->medium = MEDIUM_WATER;
	else if (camera_cluster_contents & CONTENTS_SLIME)
		ubo->medium = MEDIUM_SLIME;
	else if (camera_cluster_contents & CONTENTS_LAVA)
		ubo->medium = MEDIUM_LAVA;
	else
		ubo->medium = MEDIUM_NONE;

	ubo->time = fd->time;
	ubo->num_static_primitives = 0;
	if (wm->geom_opaque.prim_counts)      ubo->num_static_primitives += wm->geom_opaque.prim_counts[0];
	if (wm->geom_transparent.prim_counts) ubo->num_static_primitives += wm->geom_transparent.prim_counts[0];
	if (wm->geom_masked.prim_counts)      ubo->num_static_primitives += wm->geom_masked.prim_counts[0];
	ubo->num_static_lights = vkpt_refdef.bsp_mesh_world.num_light_polys;

	vkpt_fog_upload(ubo->fog_volumes);

#define UBO_CVAR_DO(name, default_value) ubo->name = cvar_##name->value;
	UBO_CVAR_LIST
#undef UBO_CVAR_DO

	bool upscaler_active = upscaler_frame_active(ref_mode);

	if (!ref_mode->enable_denoiser)
	{
		// the cascades' screen histories follow a checkerboard field from frame to frame
		ubo->pt_swap_checkerboard = 0;
	}
	else if(upscaler_active)
	{
		// vendor guidance: log2(render / display) - 1
		ubo->pt_texture_lod_bias = cvar_pt_texture_lod_bias->value + vkpt_upscaler_mip_bias();
	}
	else if(qvk.effective_aa_mode == AA_MODE_UPSCALE)
	{
		// adjust texture LOD bias to the resolution scale, i.e. use negative bias if scale is < 100
		float resolution_scale = (drs_effective_scale != 0) ? (float)drs_effective_scale : (float)scr_viewsize->integer;
		resolution_scale *= 0.01f;
		resolution_scale = Q_clipf(resolution_scale, 0.1f, 1.f);
		ubo->pt_texture_lod_bias = cvar_pt_texture_lod_bias->value + log2f(resolution_scale);
	}

	{
		// figure out if DoF should be enabled in the current rendering mode

		bool enable_dof = true;

		switch (cvar_pt_dof->integer)
		{
		case 0: enable_dof = false; break;
		case 1: enable_dof = cl_paused->integer == 2 && sv_paused->integer; break; /* photo mode (paused) only */
		case 2: enable_dof = !ref_mode->enable_denoiser; break;
		default: enable_dof = true; break;
		}

		if (cvar_pt_projection->integer != 0)
		{
			// DoF does not make physical sense with the cylindrical projection
			enable_dof = false;
		}

		if (!enable_dof)
		{
			// if DoF should not be enabled, make the aperture size zero
			ubo->pt_aperture = 0.f;
		}
	}

	// number of polygon vertices must be an integer
	ubo->pt_aperture_type = roundf(ubo->pt_aperture_type);

	ubo->flt_enable = ref_mode->enable_denoiser;
	ubo->flt_taa = qvk.effective_aa_mode;
	ubo->pt_reflect_refract = ref_mode->reflect_refract;

	memcpy(ubo->cam_pos, fd->vieworg, sizeof(float) * 3);
	ubo->cluster_debug_index = cluster_debug_index;

	if (!temporal_frame_valid)
	{
		ubo->flt_taa = 0;
	}

	if (qvk.effective_aa_mode == AA_MODE_UPSCALE)
	{
		int taa_index = (int)(qvk.frame_counter % NUM_TAA_SAMPLES);
		ubo->sub_pixel_jitter[0] = taa_samples[taa_index][0];
		ubo->sub_pixel_jitter[1] = taa_samples[taa_index][1];
	}
	else
	{
		ubo->sub_pixel_jitter[0] = 0.f;
		ubo->sub_pixel_jitter[1] = 0.f;
	}

	ubo->upscaler_enabled = upscaler_active ? 1 : 0;

	if (upscaler_active)
	{
		/* The jitter is the sample's offset from the pixel centre, which is
		 * what the primary rays add: (pixel + 0.5 + sub_pixel_jitter). */
		float jitter_x = 0.f, jitter_y = 0.f;
		if (vkpt_upscaler_get_jitter(&jitter_x, &jitter_y))
		{
			ubo->sub_pixel_jitter[0] = jitter_x;
			ubo->sub_pixel_jitter[1] = jitter_y;
		}
	}

	ubo->first_person_model = cl_player_model->integer == CL_PLAYER_MODEL_FIRST_PERSON;

	memset(ubo->environment_rotation_matrix, 0, sizeof(ubo->environment_rotation_matrix));
	VectorCopy(sky_matrix[0], ubo->environment_rotation_matrix[0]);
	VectorCopy(sky_matrix[1], ubo->environment_rotation_matrix[1]);
	VectorCopy(sky_matrix[2], ubo->environment_rotation_matrix[2]);
	
	add_dlights(vkpt_refdef.fd->dlights, vkpt_refdef.fd->num_dlights, ubo);

	if (wm->num_cameras > 0)
	{
		for (int n = 0; n < wm->num_cameras; n++)
		{
			prepare_camera(wm->cameras[n].pos, wm->cameras[n].dir, *ubo->security_camera_data[n]);
		}
	}
	else
	{
		ubo->pt_cameras = 0;
	}

	ubo->num_cameras = wm->num_cameras;
}


/* renders the map ingame */
void
R_RenderFrame_RTX(refdef_t *fd)
{
	if (!qvk.frame_active)
		return;

	vkpt_refdef.fd = fd;

	bool render_world = (fd->rdflags & RDF_NOWORLDMODEL) == 0;

	static float previous_time = -1.f;
	float frame_time = min(1.f, max(0.f, fd->time - previous_time));
	previous_time = fd->time;

	vkpt_freecam_update(cls.frametime);

	static unsigned previous_wallclock_time = 0;
	unsigned current_wallclock_time = Sys_Milliseconds();
	float frame_wallclock_time = (previous_wallclock_time != 0) ? (float)(current_wallclock_time - previous_wallclock_time) * 1e-3f : 0.f;
	previous_wallclock_time = current_wallclock_time;

	if (!temporal_frame_valid)
	{
		if (vkpt_refdef.fd && vkpt_refdef.fd->lightstyles)
			memcpy(vkpt_refdef.prev_lightstyles, vkpt_refdef.fd->lightstyles, sizeof(vkpt_refdef.prev_lightstyles));
		else
			memset(vkpt_refdef.prev_lightstyles, 0, sizeof(vkpt_refdef.prev_lightstyles));
	}

	mleaf_t* viewleaf = bsp_world_model ? BSP_PointLeaf(bsp_world_model->nodes, fd->vieworg) : NULL;
	
	bool sun_visible_prev = false;
	static float prev_adapted_luminance = 0.f;
	float adapted_luminance = 0.f;
	process_render_feedback(&fd->feedback, viewleaf, &sun_visible_prev, &adapted_luminance);

	// Sometimes, the readback returns 1.0 luminance instead of the real value.
	// Ignore these mysterious spikes.
	if (adapted_luminance != 1.0f) 
		prev_adapted_luminance = adapted_luminance;
	
	if (prev_adapted_luminance <= 0.f)
		prev_adapted_luminance = 0.005f;

	LOG_FUNC();
	if (!vkpt_refdef.bsp_mesh_world_loaded && render_world)
	{
		drs_last_frame_world = false;
		return;
	}

	vec3_t sky_matrix[3];
	prepare_sky_matrix(fd->time, sky_matrix);

	sun_light_t sun_light = { 0 };
	if (render_world)
	{
		vkpt_evaluate_sun_light(&sun_light, sky_matrix, fd->time);

		if (!vkpt_physical_sky_needs_update())
			sun_light.visible = sun_light.visible && sun_visible_prev;
	}

	qvk.frame_menu_mode = cl_paused->integer == 1 && uis.menuDepth > 0 && render_world;

	/* upscaler_frame_active() reads qvk.frame_menu_mode, so it must be up to date
	 * before the AA mode is evaluated. */
	reference_mode_t ref_mode;
	evaluate_reference_mode(&ref_mode);
	evaluate_taa_settings(&ref_mode);

	int new_world_anim_frame = (int)(fd->time * 2);
	bool update_world_animations = (new_world_anim_frame != world_anim_frame);
	world_anim_frame = new_world_anim_frame;

	num_model_lights = 0;
	EntityUploadInfo upload_info = { 0 };
	vkpt_pt_reset_instances();
	vkpt_shadow_map_reset_instances();
	prepare_viewmatrix(fd);
	prepare_entities(&upload_info);
	if (bsp_world_model && render_world)
	{
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_opaque,      g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_transparent, g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_masked,      g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_sky,         g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);
		vkpt_pt_instance_model_blas(&vkpt_refdef.bsp_mesh_world.geom_custom_sky,  g_identity_transform, VERTEX_BUFFER_WORLD, -1, 0);

		vkpt_build_beam_lights(model_lights, &num_model_lights, MAX_MODEL_LIGHTS, bsp_world_model, fd->entities, fd->num_entities, prev_adapted_luminance);
	}

	vkpt_vertex_buffer_ensure_primbuf_size(upload_info.num_prims);

	QVKUniformBuffer_t *ubo = &vkpt_refdef.uniform_buffer;
	prepare_ubo(fd, viewleaf, &ref_mode, sky_matrix, render_world);
	ubo->prev_adapted_luminance = prev_adapted_luminance;

	if (cvar_tm_blend_enable->integer)
		Vector4Copy(fd->blend, ubo->fs_blend_color);
	else
		Vector4Set(ubo->fs_blend_color, 0.f, 0.f, 0.f, 0.f);

	ubo->weapon_left_handed = upload_info.weapon_left_handed;

	if (vkpt_refdef.fd->rdflags & RDF_IRGOGGLES)
		Vector4Set(ubo->fs_colorize, 1.f, 0.f, 0.f, 0.8f);
	else
		Vector4Set(ubo->fs_colorize, 0.f, 0.f, 0.f, 0.f);

	vkpt_physical_sky_update_ubo(ubo, &sun_light, render_world);
	vkpt_bloom_update(ubo, frame_time, ubo->medium != MEDIUM_NONE, qvk.frame_menu_mode);

	if(update_world_animations)
		bsp_mesh_animate_light_polys(&vkpt_refdef.bsp_mesh_world);
	vec3_t sky_radiance;
	VectorScale(avg_envmap_color, ubo->pt_env_scale, sky_radiance);
	vkpt_light_buffer_upload_to_staging(render_world, &vkpt_refdef.bsp_mesh_world, bsp_world_model, num_model_lights, model_lights, sky_radiance);
	
	float shadowmap_view_proj[16];
	float shadowmap_depth_scale;
	vkpt_shadow_map_setup(
		&sun_light,
		vkpt_refdef.bsp_mesh_world.world_aabb.mins,
		vkpt_refdef.bsp_mesh_world.world_aabb.maxs,
		shadowmap_view_proj,
		&shadowmap_depth_scale,
		false);

	vkpt_god_rays_prepare_ubo(
		ubo,
		&vkpt_refdef.bsp_mesh_world.world_aabb,
		*ubo->P,
		*ubo->V,
		shadowmap_view_proj,
		shadowmap_depth_scale);

	if (vkpt_debugdraw_have())
		vkpt_debugdraw_prepare();

	bool god_rays_enabled = vkpt_god_rays_enabled(&sun_light) && render_world;

	{
		// Transfer the light buffer from staging into device memory.
		// Previous frame's tracing still uses device memory, so only do the copy after that is finished.

		struct RICmd *transfer_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_transfer);

		vkpt_light_buffer_upload_staging(transfer_cmd_buf);
		vkpt_iqm_matrix_buffer_upload_staging(transfer_cmd_buf);

		const struct RITimelineOp wait = { &qvk.timeline_trace, ri_timeline_pending(&qvk.timeline_trace) };
		const struct RITimelineOp signal = { &qvk.timeline_transfer, ri_timeline_next(&qvk.timeline_transfer) };
		vkpt_submit_command_buffer(transfer_cmd_buf, qvk.queue_transfer, 1, &wait, 1, &signal);
	}

	{
		struct RICmd *trace_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		update_transparency(trace_cmd_buf, *ubo->V, fd->particles, fd->num_particles, fd->entities, fd->num_entities);

		// Copy the UBO contents from the staging buffer.
		// Actual contents are uploaded to the staging UBO below, right before executing the command buffer.
		vkpt_uniform_buffer_copy_from_staging(trace_cmd_buf);

		// put a profiler query without a marker for the frame begin/end - because markers do not 
		// work well across different command lists
		RI_CHECK(vkpt_profiler_query(trace_cmd_buf, PROFILER_FRAME_TIME, PROFILER_START));

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_UPDATE_ENVIRONMENT);
		if (render_world)
		{
			vkpt_physical_sky_record_cmd_buffer(trace_cmd_buf);
		}
		END_PERF_MARKER(trace_cmd_buf, PROFILER_UPDATE_ENVIRONMENT);

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_INSTANCE_GEOMETRY);
		vkpt_instance_geometry(trace_cmd_buf, upload_info.num_instances, update_world_animations);
		END_PERF_MARKER(trace_cmd_buf, PROFILER_INSTANCE_GEOMETRY);

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_BVH_UPDATE);
		vkpt_pt_create_all_dynamic(trace_cmd_buf, qvk.current_frame_index, &upload_info);
		vkpt_pt_create_toplevel(trace_cmd_buf, qvk.current_frame_index, &upload_info, upload_info.weapon_left_handed);
		END_PERF_MARKER(trace_cmd_buf, PROFILER_BVH_UPDATE);

		BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_SHADOW_MAP);
		if (god_rays_enabled)
		{
			vkpt_shadow_map_render(trace_cmd_buf, shadowmap_view_proj,
				vkpt_refdef.bsp_mesh_world.geom_opaque.prim_offsets[0] * 3,
				vkpt_refdef.bsp_mesh_world.geom_opaque.prim_counts[0] * 3,
				0,
				upload_info.opaque_prim_count * 3,
				vkpt_refdef.bsp_mesh_world.geom_transparent.prim_offsets[0] * 3,
				vkpt_refdef.bsp_mesh_world.geom_transparent.prim_counts[0] * 3);
		}
		END_PERF_MARKER(trace_cmd_buf, PROFILER_SHADOW_MAP);

		vkpt_pt_trace_primary_rays(trace_cmd_buf);

		// The host-side image of the uniform buffer is only ready after the `vkpt_pt_create_toplevel` call above
		RI_CHECK(vkpt_uniform_buffer_upload_to_staging());

		const struct RITimelineOp wait = { &qvk.timeline_transfer, ri_timeline_pending(&qvk.timeline_transfer) };
		vkpt_submit_command_buffer(trace_cmd_buf, qvk.queue_graphics, 1, &wait, 0, NULL);
	}

	if (vkpt_debugdraw_have())
	{
		struct RICmd *lines_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		vkpt_debugdraw_draw(lines_cmd_buf);
		vkpt_submit_command_buffer_simple(lines_cmd_buf, qvk.queue_graphics);
	}

	{
		struct RICmd *trace_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		if (god_rays_enabled)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS);
			vkpt_record_god_rays_trace_command_buffer(trace_cmd_buf, 0);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS);
		}

		if (ref_mode.reflect_refract > 0)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_1);
			vkpt_pt_trace_reflections(trace_cmd_buf, 0);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_1);
		}

		if (god_rays_enabled)
		{
			if (ref_mode.reflect_refract > 0)
			{
				BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_REFLECT_REFRACT);
				vkpt_record_god_rays_trace_command_buffer(trace_cmd_buf, 1);
				END_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_REFLECT_REFRACT);
			}

			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_FILTER);
			vkpt_record_god_rays_filter_command_buffer(trace_cmd_buf);
			END_PERF_MARKER(trace_cmd_buf, PROFILER_GOD_RAYS_FILTER);
		}

		if (ref_mode.reflect_refract > 1)
		{
			BEGIN_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_2);
			for (int pass = 0; pass < ref_mode.reflect_refract - 1; pass++)
			{
				vkpt_pt_trace_reflections(trace_cmd_buf, pass + 1);
			}
			END_PERF_MARKER(trace_cmd_buf, PROFILER_REFLECT_REFRACT_2);
		}

		vkpt_rc_record(trace_cmd_buf);

		const struct RITimelineOp signal = { &qvk.timeline_trace, ri_timeline_next(&qvk.timeline_trace) };
		vkpt_submit_command_buffer(trace_cmd_buf, qvk.queue_graphics, 0, NULL, 1, &signal);
	}

	bool upscaler_failed_this_frame = false;
	bool upscaler_active = upscaler_frame_active(&ref_mode);

	{
		struct RICmd *post_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_COMPOSITING);
		vkpt_compositing(post_cmd_buf);
		END_PERF_MARKER(post_cmd_buf, PROFILER_COMPOSITING);

		vkpt_interleave(post_cmd_buf);

		if (!upscaler_active)
		{
			/* The UBO for this frame is already committed to qvk.extent_taa_output,
			 * so the fallback pass must keep using it.  With flt_taa == AA_MODE_OFF
			 * the TAA pass degrades to a point resample up to that extent. */
			vkpt_taa(post_cmd_buf);
		}

		if (upscaler_active)
		{
			BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_UPSCALE);
			enum RIResult_e upscale_result = vkpt_upscaler_dispatch(post_cmd_buf, frame_time <= 0.f ? frame_wallclock_time : frame_time,
				!temporal_frame_valid);
			END_PERF_MARKER(post_cmd_buf, PROFILER_UPSCALE);
			if (upscale_result != RI_SUCCESS)
			{
				/* The module has reported the failure and latched the provider
				 * off; from the next frame on the renderer owns the extent and
				 * TAA resolves. Its history is invalid. */
				upscaler_failed_this_frame = true;
				temporal_frame_valid = false;
				/* The failed resolve must not leave the previous TAA_OUTPUT in use.
				 * Keep qvk.extent_taa_output at the extent the UBO was uploaded with;
				 * the TAA pass resamples the render-resolution color up to it. */
				vkpt_taa(post_cmd_buf);
			}
		}

		BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_BLOOM);
		if (cvar_bloom_enable->integer != 0 || qvk.frame_menu_mode)
		{
			vkpt_bloom_record_cmd_buffer(post_cmd_buf);
		}
		END_PERF_MARKER(post_cmd_buf, PROFILER_BLOOM);


		BEGIN_PERF_MARKER(post_cmd_buf, PROFILER_TONE_MAPPING);
		if (cvar_tm_enable->integer != 0)
		{
			vkpt_tone_mapping_record_cmd_buffer(post_cmd_buf, frame_time <= 0.f ? frame_wallclock_time : frame_time);
		}
		END_PERF_MARKER(post_cmd_buf, PROFILER_TONE_MAPPING);

		{
			ri_cmd_buffer_barrier(post_cmd_buf, ri_buffer_barrier(&qvk.buf_readback.ri, RI_RESOURCE_STATE_UNORDERED_ACCESS,
				RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE, RI_STAGE_COPY));
			ri_cmd_copy_buffer(post_cmd_buf, vkpt_ri_device(), &qvk.buf_readback.ri, 0,
				&qvk.buf_readback_staging[qvk.current_frame_index].ri, 0, sizeof(ReadbackBuffer));
		}

		RI_CHECK(vkpt_profiler_query(post_cmd_buf, PROFILER_FRAME_TIME, PROFILER_STOP));
		vkpt_profiler_end_frame(post_cmd_buf);

		vkpt_submit_command_buffer_simple(post_cmd_buf, qvk.queue_graphics);
	}

	temporal_frame_valid = ref_mode.enable_denoiser && !upscaler_failed_this_frame;
	
	frame_ready = true;
	drs_last_frame_world = true;

	if (vkpt_refdef.fd && vkpt_refdef.fd->lightstyles) {
		memcpy(vkpt_refdef.prev_lightstyles, vkpt_refdef.fd->lightstyles, sizeof(vkpt_refdef.prev_lightstyles));
	}

	R_ExpireDebugLines();
}

static void temporal_cvar_changed(cvar_t *self)
{
	temporal_frame_valid = false;
	vkpt_upscaler_clear_failure();
}

static void
recreate_swapchain(void)
{
	vkpt_ri_wait_idle();
	vkpt_destroy_all(VKPT_INIT_SWAPCHAIN_RECREATE);
	destroy_swapchain();
	get_sdl_drawable_size(&qvk.draw_width, &qvk.draw_height);
	r_config.width = qvk.draw_width;
	r_config.height = qvk.draw_height;
	create_swapchain();
	vkpt_initialize_all(VKPT_INIT_SWAPCHAIN_RECREATE);

	qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
}

static int compare_doubles(const void* pa, const void* pb)
{
	double a = *(double*)pa;
	double b = *(double*)pb;

	if (a < b) return -1; 
	if (a > b) return 1;
	return 0;
}

// DRS (Dynamic Resolution Scaling) functions

static void drs_init(void)
{
	cvar_drs_enable = Cvar_Get("drs_enable", "0", CVAR_ARCHIVE);
	// Target FPS value
	cvar_drs_target = Cvar_Get("drs_target", "60", CVAR_ARCHIVE);
	cvar_drs_target->changed = drs_target_changed;
	// Minimum resolution scale in percents
	cvar_drs_minscale = Cvar_Get("drs_minscale", "50", 0);
	cvar_drs_minscale->changed = drs_minscale_changed;
	// Maximum resolution scale in percents
	cvar_drs_maxscale = Cvar_Get("drs_maxscale", "100", 0);
	cvar_drs_maxscale->changed = drs_maxscale_changed;
	// Resolution regulator parameters, see the `dynamic_resolution_scaling()` function
	cvar_drs_gain = Cvar_Get("drs_gain", "20", 0);
	cvar_drs_adjust_up = Cvar_Get("drs_adjust_up", "0.92", 0);
	cvar_drs_adjust_down = Cvar_Get("drs_adjust_down", "0.98", 0);

	// Value of drs_current_scale from last run. To start with a close-to-desired scale
	cvar_drs_last_scale = Cvar_Get("drs_last_scale", "0", CVAR_ARCHIVE);
}

static void drs_process(void)
{
#define SCALING_FRAMES 5
	static int num_valid_frames = 0;
	static double valid_frame_times[SCALING_FRAMES];

	if (cvar_drs_enable->integer == 0)
	{
		num_valid_frames = 0;

		drs_effective_scale = 0;

		return;
	}

	int last_scale = drs_current_scale;
	if(!last_scale)
		last_scale = cvar_drs_last_scale->integer;
	if(!last_scale)
		last_scale = scr_viewsize->integer;

	if (!drs_last_frame_world)
	{
		/* Last frame world was not rendered:
		* Frame times wouldn't be representative, so don't adjust DRS.
		* If DRS wasn't adjusted previously return a constrained default value */
		drs_effective_scale = max(cvar_drs_minscale->integer, min(cvar_drs_maxscale->integer, last_scale));
		return;
	}

	drs_effective_scale = last_scale;

	double ms = vkpt_get_profiler_result(PROFILER_FRAME_TIME);

	// 0ms frame may happen if we just played a cinematic
	if (ms <= 0 || ms > 1000)
		return;

	valid_frame_times[num_valid_frames] = ms;
	num_valid_frames++;

	if (num_valid_frames < SCALING_FRAMES)
		return;

	num_valid_frames = 0;

	qsort(valid_frame_times, SCALING_FRAMES, sizeof(double), compare_doubles);

	double representative_time = 0;
	for(int i = 1; i < SCALING_FRAMES - 1; i++)
		representative_time += valid_frame_times[i];
	representative_time /= (SCALING_FRAMES - 2);

	double target_time = 1000.0 / cvar_drs_target->value;
	double f = cvar_drs_gain->value * (1.0 - representative_time / target_time) - 1.0;

	int scale = drs_effective_scale;
	if (representative_time < target_time * cvar_drs_adjust_up->value)
	{
		f += 0.5;
		f = Q_clipf(f, 1, 10);
		scale += (int)f;
	}
	else if (representative_time > target_time * cvar_drs_adjust_down->value)
	{
		f -= 0.5;
		f = Q_clipf(f, -1, -10);
		scale += f;
	}

	drs_current_scale = max(cvar_drs_minscale->integer, min(cvar_drs_maxscale->integer, scale));
	drs_effective_scale = drs_current_scale;
}

static bool window_has_area(void)
{
	int width = 0, height = 0;
	get_sdl_drawable_size(&width, &height);
	return width > 0 && height > 0 && vkpt_ri_window_has_area();
}

void
R_BeginFrame_RTX(void)
{
	LOG_FUNC();

	qvk.current_frame_index = qvk.frame_counter % MAX_FRAMES_IN_FLIGHT;

	/* The frame that last used this slot's buffers must be over. */
	ri_timeline_wait(&qvk.timeline_frame, vkpt_ri_device(), qvk.frame_end[qvk.current_frame_index]);

	qvk.frame_active = false;

	bool mode_changed = (qvk.draw_width != r_config.width) || (qvk.draw_height != r_config.height);
	if (!qvk.swapchain || mode_changed)
	{
		// see if we're un-minimized again
		if (window_has_area())
			recreate_swapchain();
	}

	drs_process();
	if (vkpt_refdef.fd)
	{
		vkpt_refdef.fd->feedback.resolution_scale = (drs_effective_scale != 0) ? drs_effective_scale : scr_viewsize->integer;
	}

	qvk.extent_render = get_render_extent();
	qvk.gpu_slice_width = qvk.extent_render.width;
	
	vkpt_extent_t extent_screen_images = get_screen_image_extent();

	if(!extents_equal(extent_screen_images, qvk.extent_screen_images) || (!!cvar_hdr->integer != qvk.surf_is_hdr) || (!!cvar_vsync->integer != qvk.surf_vsync))
	{
		qvk.extent_screen_images = extent_screen_images;
		recreate_swapchain();
	}

	/* Rebuild an outdated swapchain once; if the window is still changing, the next
	 * frame tries again. */
	for (int attempt = 0; ; attempt++)
	{
		if (!qvk.swapchain) // we're minimized, don't render
			return;

		enum RISwapchainStatus_e status = vkpt_ri_acquire_image(&qvk.current_swap_chain_image_index);
		if (status == RI_SWAPCHAIN_STATUS_OK)
			break;
		if (status == RI_SWAPCHAIN_STATUS_NOT_READY || attempt > 0)
			return;
		recreate_swapchain();
	}

	qvk.frame_active = true;

	if (qvk.wait_for_idle_frames) {
		vkpt_ri_wait_idle();
		qvk.wait_for_idle_frames--;
	}

	vkpt_reset_command_buffers(&qvk.cmd_buffers_graphics);
	vkpt_reset_command_buffers(&qvk.cmd_buffers_transfer);

	// Process the profiler queries - always enabled to support DRS
	{
		struct RICmd *reset_cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

		RI_CHECK(vkpt_profiler_next_frame(reset_cmd_buf));

		vkpt_submit_command_buffer_simple(reset_cmd_buf, qvk.queue_graphics);
	}

	vkpt_textures_destroy_unused();
	vkpt_textures_end_registration();
	vkpt_textures_update_descriptor_set();

	vkpt_vertex_buffer_upload_models();
	vkpt_draw_clear_stretch_pics();

	SCR_SetHudAlpha(1.f);
}

void
R_EndFrame_RTX(void)
{
	LOG_FUNC();

	if (!qvk.frame_active)
	{
		vkpt_draw_clear_stretch_pics();
		return;
	}
	qvk.frame_active = false;

	if(cvar_profiler->integer)
		draw_profiler(cvar_flt_enable->integer != 0);
	if(cvar_tm_debug->integer)
		vkpt_tone_mapping_draw_debug();

	struct RIDevice *dev = vkpt_ri_device();
	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	struct RITexture *backbuffer = &qvk.swapchain->textures[qvk.current_swap_chain_image_index];

	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(backbuffer, RI_RESOURCE_STATE_UNDEFINED,
		RI_RESOURCE_STATE_RENDER_TARGET_READ, RI_STAGE_ALL_COMMANDS, 0));

	struct RIRenderingAttachment color = {
		.view    = qvk.swapchain->views[qvk.current_swap_chain_image_index],
		.loadOp  = RI_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = RI_ATTACHMENT_STORE_OP_STORE,
		.clearValue.color = { 0.f, 0.f, 0.f, 1.f },
	};
	struct RIBeginRenderingDesc rendering = {
		.renderArea = { .width = qvk.extent_unscaled.width, .height = qvk.extent_unscaled.height },
		.colorCount = 1,
		.colors     = &color,
	};
	ri_cmd_begin_rendering(cmd_buf, dev, &rendering);

	/* RI's viewports have y pointing up in clip space on every backend. */
	const struct RIViewport viewport = { 0.f, (float)qvk.extent_unscaled.height,
		(float)qvk.extent_unscaled.width, -(float)qvk.extent_unscaled.height, 0.f, 1.f, false };
	const struct RIRect scissor = { 0, 0, qvk.extent_unscaled.width, qvk.extent_unscaled.height };
	ri_cmd_set_viewport(cmd_buf, dev, &viewport);
	ri_cmd_set_scissor(cmd_buf, dev, &scissor);

	if (frame_ready)
	{
		bool waterwarp = (vkpt_refdef.fd->rdflags & RDF_UNDERWATER) && cvar_pt_waterwarp->integer;
		/* Filter only when the blit itself rescales (TAAU and the upscalers already
		 * produce display-resolution output), and keep upstream's exception
		 * for the exact 2x case without dynamic resolution. */
		vkpt_extent_t extent_unscaled_half = { qvk.extent_unscaled.width / 2, qvk.extent_unscaled.height / 2 };
		bool blit_rescales = !extents_equal(qvk.extent_taa_output, qvk.extent_unscaled);
		bool exact_half = extents_equal(qvk.extent_taa_output, extent_unscaled_half) && drs_effective_scale == 0;
		vkpt_final_blit(cmd_buf, VKPT_IMG_TAA_OUTPUT, qvk.extent_taa_output,
			blit_rescales && !exact_half, waterwarp);

		frame_ready = false;
	}

	vkpt_draw_submit_stretch_pics(cmd_buf);

	ri_cmd_end_rendering(cmd_buf, dev);

	/* The image is gone once it is presented, so keep a copy for screenshots. */
	if (!ri_texture_is_empty(&qvk.screenshot_image))
	{
		const struct RITextureBarrier to_copy[] = {
			ri_texture_barrier(backbuffer, RI_RESOURCE_STATE_RENDER_TARGET,
				RI_RESOURCE_STATE_COPY_SRC, 0, RI_STAGE_COPY),
			ri_texture_barrier(&qvk.screenshot_image, RI_RESOURCE_STATE_UNDEFINED,
				RI_RESOURCE_STATE_COPY_DST, RI_STAGE_COPY, RI_STAGE_COPY),
		};
		ri_cmd_texture_barriers(cmd_buf, LENGTH(to_copy), to_copy);
		const struct RIImageCopyDesc copy = {
			.width = qvk.extent_unscaled.width, .height = qvk.extent_unscaled.height, .depth = 1,
		};
		ri_cmd_copy_image(cmd_buf, dev, backbuffer, &qvk.screenshot_image, &copy);
		const struct RITextureBarrier after_copy[] = {
			ri_texture_barrier(backbuffer, RI_RESOURCE_STATE_COPY_SRC,
				RI_RESOURCE_STATE_PRESENT, RI_STAGE_COPY, RI_STAGE_ALL_COMMANDS),
			ri_texture_barrier(&qvk.screenshot_image, RI_RESOURCE_STATE_COPY_DST,
				RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COPY, RI_STAGE_COPY),
		};
		ri_cmd_texture_barriers(cmd_buf, LENGTH(after_copy), after_copy);
	}
	else
	{
		ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(backbuffer, RI_RESOURCE_STATE_RENDER_TARGET,
			RI_RESOURCE_STATE_PRESENT, 0, RI_STAGE_ALL_COMMANDS));
	}

	struct RISwapchainSubmitSync sync;
	ri_swapchain_submit_sync(qvk.swapchain, &sync);

	const uint64_t frame_end = ri_timeline_next(&qvk.timeline_frame);
	qvk.frame_end[qvk.current_frame_index] = frame_end;
	const struct RITimelineOp signals[2] = { { &qvk.timeline_frame, frame_end }, sync.signal };
	vkpt_submit_command_buffer(cmd_buf, qvk.queue_graphics, sync.count, &sync.wait, 1 + sync.count, signals);

	enum RISwapchainStatus_e status = vkpt_ri_present();
	if (status == RI_SWAPCHAIN_STATUS_OUT_OF_DATE || status == RI_SWAPCHAIN_STATUS_SUBOPTIMAL) {
		recreate_swapchain();
	}
	qvk.frame_counter++;
}

void
R_ModeChanged_RTX(int width, int height, int flags)
{
	Com_DPrintf("mode changed %d %d\n", width, height);

	r_config.width  = width;
	r_config.height = height;
	r_config.flags  = flags;

	qvk.wait_for_idle_frames = MAX_FRAMES_IN_FLIGHT * 2;
}

static void
vkpt_show_pvs(void)
{
	if (!vkpt_refdef.fd)
		return;

	if (vkpt_refdef.fd->feedback.lookatcluster < 0)
	{
		memset(cluster_debug_mask, 0, sizeof(cluster_debug_mask));
		cluster_debug_index = -1;
		return;
	}

	BSP_ClusterVis(bsp_world_model, cluster_debug_mask, vkpt_refdef.fd->feedback.lookatcluster, DVIS_PVS);
	cluster_debug_index = vkpt_refdef.fd->feedback.lookatcluster;
}

static float halton(int base, int index) {
	float f = 1.f;
	float r = 0.f;
	int i = index;

	while (i > 0)
	{
		f = f / base;
		r = r + f * (i % base);
		i = i / base;
	}
	return r;
};

/* called when the library is loaded */
ref_type_t
R_Init_RTX(bool total)
{
	registration_sequence = 1;

	if (!vid.init(VKPT_USE_METAL ? GAPI_METAL : GAPI_VULKAN)) {
		Com_Error(ERR_FATAL, "VID_Init failed\n");
		return REF_TYPE_NONE;
	}

    qvk.window = get_sdl_window();

	cvar_profiler = Cvar_Get("profiler", "0", 0);
	cvar_profiler_samples = Cvar_Get("profiler_samples", "60", CVAR_ARCHIVE);
	cvar_profiler_scale = Cvar_Get("profiler_scale", "1", CVAR_ARCHIVE);
	cvar_vsync = Cvar_Get("vid_vsync", "0", CVAR_ARCHIVE);
	cvar_vsync->changed = NULL; // in case the GL renderer has set it
	cvar_hdr = Cvar_Get("vid_hdr", "0", CVAR_ARCHIVE);
	cvar_pt_enable_nodraw = Cvar_Get("pt_enable_nodraw", "0", 0);
	/* Synthesize materials for surfaces with LIGHT flag.
	 * 0: disabled
	 * 1: enabled for "custom" materials (not in materials.csv)
	 * 2: enabled for all materials w/o an emissive texture */
	cvar_pt_enable_surface_lights = Cvar_Get("pt_enable_surface_lights", "1", CVAR_FILES);
	/* LIGHT flag synthesis for "warp" surfaces (water, slime),
	 * separately controlled for aesthetic reasons
	 * 0: disabled
	 * 1: hack up a material that emits light but doesn't render with an emissive texture
	 * 2: "full" synthesis (incl emissive texture) */
	cvar_pt_enable_surface_lights_warp = Cvar_Get("pt_enable_surface_lights_warp", "0", CVAR_FILES);
	/* How to choose emissive texture for LIGHT flag synthesis:
	 * 0: Just use diffuse texture
	 * 1: Use (diffuse) pixels above a certain relative brightness for emissive texture */
	cvar_pt_surface_lights_fake_emissive_algo = Cvar_Get("pt_surface_lights_fake_emissive_algo", "1", CVAR_FILES);

	// Threshold for pixel values used when constructing a fake emissive image.
	cvar_pt_surface_lights_threshold = Cvar_Get("pt_surface_lights_threshold", "215", CVAR_FILES);

	// Multiplier for texinfo radiance field to convert radiance to emissive factors
	cvar_pt_bsp_radiance_scale = Cvar_Get("pt_bsp_radiance_scale", "0.001", CVAR_FILES);

	// Controls which sky surfaces become poly-lights.
	// 0 -> only the SKY surfaces in clusters listed in sky_clusters.txt
	// 1 -> also surfaces with both SKY and LIGHT flags set
	// 2 -> also surfaces with SKY, LIGHT, and NODRAW flags set become invisible portal lights
	// Nonzero settings should only be used for custom maps where sky surfaces are marked properly for Q2RTX.
	cvar_pt_bsp_sky_lights = Cvar_Get("pt_bsp_sky_lights", "0", 0);

	// 0 -> perspective, 1 -> cylindrical
	cvar_pt_projection = Cvar_Get("pt_projection", "0", CVAR_ARCHIVE);

	// depth of field control:
	// 0 -> disabled
	// 1 -> enabled only in the reference mode
	// 2 -> enabled in the reference and no-denoiser modes
	// 3 -> always enabled (where are my glasses?)
	cvar_pt_dof = Cvar_Get("pt_dof", "1", CVAR_ARCHIVE);

	// freecam mode toggle
	cvar_pt_freecam = Cvar_Get("pt_freecam", "1", CVAR_ARCHIVE);

	// texture filtering mode for non-UI elements:
	// 0 -> linear magnification, anisotropic minification
	// 1 -> nearest magnification, anisotropic minification
	// 2 -> nearest magnification and minification, no mipmaps (noisy)
	cvar_pt_nearest = Cvar_Get("pt_nearest", "0", CVAR_ARCHIVE);
	cvar_pt_nearest->changed = pt_nearest_changed;

	// texture filtering mode for UI elements, follows
	// the gl_bilerp_ cvars, except for `cvar_pt_bilerp_pics` which
	// is only on/off, since vk has no scrap
	cvar_pt_bilerp_chars = Cvar_Get("pt_bilerp_chars", "0", CVAR_ARCHIVE);
	cvar_pt_bilerp_pics = Cvar_Get("pt_bilerp_pics", "0", CVAR_ARCHIVE);
	cvar_pt_bilerp_chars->changed = cvar_pt_bilerp_pics->changed = pt_nearest_changed;

	// waterwarp effect
	cvar_pt_waterwarp = Cvar_Get("pt_waterwarp", "0", CVAR_ARCHIVE);



	scr_viewsize = Cvar_Get("viewsize", "100", CVAR_ARCHIVE);
	scr_viewsize->changed = viewsize_changed;

	// enables or disables full screen blending effects
	cvar_tm_blend_enable = Cvar_Get("tm_blend_enable", "1", CVAR_ARCHIVE);

	drs_init();
	vkpt_upscaler_init_cvars();

#ifdef _WIN32
	// Minimum NVIDIA driver version - this is a cvar in case something changes in the future,
	// and the current test no longer works.
	cvar_min_driver_version_nvidia = Cvar_Get("min_driver_version_nvidia", "460.82", 0);

	// Minimum AMD driver version
	cvar_min_driver_version_amd = Cvar_Get("min_driver_version_amd", "21.1.1", 0);
#endif

#if (!VKPT_USE_METAL)
	// When nonzero, the Vulkan validation layer is requested
	cvar_vk_validation = Cvar_Get("vk_validation", "0", CVAR_REFRESH | CVAR_ARCHIVE);
#endif

#if USE_DEBUG
	// Testing: force a colored shell on all entities
	cvar_pt_test_shell = Cvar_Get("pt_test_shell", "0", CVAR_CHEAT);
#endif

	InitialiseSkyCVars();

	MAT_Init();

#define UBO_CVAR_DO(name, default_value) cvar_##name = Cvar_Get(#name, #default_value, 0);
	UBO_CVAR_LIST
#undef UBO_CVAR_LIST

	cvar_flt_enable->changed = temporal_cvar_changed;
	cvar_ui_hdr_nits = Cvar_Get("ui_hdr_nits", "300", 0);

	qvk.draw_width  = r_config.width;
	qvk.draw_height = r_config.height;

	IMG_Init();
	IMG_GetPalette();
	MOD_Init();
	
	if(!init_device()) {
		Com_Error(ERR_FATAL, "Couldn't initialize %s.\n", VKPT_USE_METAL ? "Metal" : "Vulkan");
		return REF_TYPE_NONE;
	}

	RI_CHECK(create_command_rings_and_timelines());
	RI_CHECK(create_swapchain());

	RI_CHECK(vkpt_initialize_all(VKPT_INIT_DEFAULT));
	RI_CHECK(vkpt_initialize_all(VKPT_INIT_RELOAD_SHADER));
	RI_CHECK(vkpt_initialize_all(VKPT_INIT_SWAPCHAIN_RECREATE));

	Cmd_AddCommand("reload_shader", (xcommand_t)&vkpt_reload_shader);
	Cmd_AddCommand("reload_textures", (xcommand_t)&vkpt_reload_textures);
	Cmd_AddCommand("show_pvs", (xcommand_t)&vkpt_show_pvs);
	Cmd_AddCommand("next_sun", (xcommand_t)&vkpt_next_sun_preset);

	vkpt_fog_init();
	vkpt_cameras_init();

	for (int i = 0; i < 256; i++) {
		qvk.sintab[i] = sinf(i * (2 * M_PI / 255));
	}

	for (int i = 0; i < NUM_TAA_SAMPLES; i++)
	{
		taa_samples[i][0] = halton(2, i + 1) - 0.5f;
		taa_samples[i][1] = halton(3, i + 1) - 0.5f;
	}

	return REF_TYPE_VKPT;
}

/* called before the library is unloaded */
void
R_Shutdown_RTX(bool total)
{
	vkpt_upscaler_shutdown_cvars();
	vkpt_freecam_reset();

	vkpt_ri_wait_idle();

	// Persist current DRS scale
	if (drs_current_scale != 0)
		Cvar_SetInteger(cvar_drs_last_scale, drs_current_scale, FROM_CODE);

	Cmd_RemoveCommand("reload_shader");
	Cmd_RemoveCommand("reload_textures");
	Cmd_RemoveCommand("show_pvs");
	Cmd_RemoveCommand("next_sun");

	if (vkpt_refdef.bsp_mesh_world_loaded)
	{
		vkpt_vertex_buffer_cleanup_bsp_mesh(&vkpt_refdef.bsp_mesh_world);
		bsp_mesh_destroy(&vkpt_refdef.bsp_mesh_world);
	}

	vkpt_fog_shutdown();
	vkpt_cameras_shutdown();
	MAT_Shutdown();
	IMG_FreeAll();
	vkpt_textures_destroy_unused();

	RI_CHECK(vkpt_destroy_all(VKPT_INIT_DEFAULT));

	if(destroy_device()) {
		Com_EPrintf("destroy_device failed\n");
	}

	IMG_Shutdown();
	MOD_Shutdown(); // todo: currently leaks memory, need to clear submeshes
	vid.shutdown();
}

// for screenshots: copies the last frame into a new buffer, tightly packed
static bool
read_back_frame(BufferResource_t *readback, uint32_t bytes_per_pixel)
{
	const uint32_t width = qvk.extent_unscaled.width, height = qvk.extent_unscaled.height;

	if (ri_texture_is_empty(&qvk.screenshot_image) || qvk.frame_counter == 0)
		return false;
	if (buffer_create(readback, (size_t)width * height * bytes_per_pixel, RI_BUFFER_USAGE_TRANSFER_DST,
			RI_MEMORY_HOST_READBACK) != RI_SUCCESS)
		return false;

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	const struct RIBufferTextureCopyDesc copy = {
		.bufferRowLength = width, .bufferImageHeight = height,
		.bytesPerRow = width * bytes_per_pixel, .bytesPerImage = width * height * bytes_per_pixel,
		.width = width, .height = height, .depth = 1,
	};
	/* R_EndFrame left the image ready to be copied from. */
	ri_cmd_copy_texture_to_buffer(cmd_buf, vkpt_ri_device(), &qvk.screenshot_image, &readback->ri, &copy);
	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);
	vkpt_wait_idle(qvk.queue_graphics, &qvk.cmd_buffers_graphics);
	return true;
}

void
IMG_ReadPixels_RTX(screenshot_t *s)
{
	const uint32_t format = qvk.swapchain ? qvk.swapchain->format : RI_FORMAT_UNKNOWN;
	if (format != RI_FORMAT_BGRA8_SRGB && format != RI_FORMAT_RGBA8_SRGB)
	{
		Com_EPrintf("IMG_ReadPixels: unsupported swap chain format (%u)!\n", format);
		return;
	}

	BufferResource_t readback;
	if (!read_back_frame(&readback, 4))
	{
		Com_EPrintf("IMG_ReadPixels: there is no frame to read\n");
		return;
	}
	const byte *device_data = buffer_map(&readback);

	const int width = qvk.extent_unscaled.width, height = qvk.extent_unscaled.height;
	const int red = (format == RI_FORMAT_BGRA8_SRGB) ? 2 : 0;
	int pitch = width * 3;
	s->pixels = FS_AllocTempMem(pitch * height);

	for (int row = 0; row < height; row++)
	{
		const byte* src_row = device_data + (size_t)width * 4 * row;
		byte* dst_row = s->pixels + pitch * (height - row - 1);

		for (int col = 0; col < width; col++)
		{
			dst_row[0] = src_row[red];
			dst_row[1] = src_row[1];
			dst_row[2] = src_row[2 - red];

			src_row += 4;
			dst_row += 3;
		}
	}

	buffer_unmap(&readback);
	buffer_destroy(&readback);

	s->width = width;
	s->height = height;
	s->rowbytes = pitch;
}

void
IMG_ReadPixelsHDR_RTX(screenshot_t *s)
{
	const uint32_t format = qvk.swapchain ? qvk.swapchain->format : RI_FORMAT_UNKNOWN;
	if (format != RI_FORMAT_RGBA16_SFLOAT)
	{
		Com_EPrintf("IMG_ReadPixelsHDR: unsupported swap chain format (%u)!\n", format);
		return;
	}

	BufferResource_t readback;
	if (!read_back_frame(&readback, 8))
	{
		Com_EPrintf("IMG_ReadPixelsHDR: there is no frame to read\n");
		return;
	}
	const uint16_t *device_data = buffer_map(&readback);

	const int width = qvk.extent_unscaled.width, height = qvk.extent_unscaled.height;
	int pitch = width * 3;
	s->pixels = FS_AllocTempMem(pitch * height * sizeof(float));

	for (int row = 0; row < height; row++)
	{
		const uint16_t* src_row = device_data + (size_t)width * 4 * row;
		float* dst_row = (float*)s->pixels + pitch * (height - row - 1);

		for (int col = 0; col < width; col++)
		{
			dst_row[0] = halfToFloat(src_row[0]);
			dst_row[1] = halfToFloat(src_row[1]);
			dst_row[2] = halfToFloat(src_row[2]);

			src_row += 4;
			dst_row += 3;
		}
	}

	buffer_unmap(&readback);
	buffer_destroy(&readback);

	s->width = width;
	s->height = height;
	s->rowbytes = pitch * sizeof(float);
}

void
R_SetSky_RTX(const char *name, float rotate, int autorotate, const vec3_t axis)
{
	int     i;
	char    pathname[MAX_QPATH];
	// 3dstudio environment map names
	const char *suf[6] = { "ft", "bk", "up", "dn", "rt", "lf" };

	byte *data = NULL;

	sky_rotation = rotate;
	sky_autorotate = autorotate;
	VectorNormalize2(axis, sky_axis);

	int avg_color[3] = { 0 };
	int w_prev, h_prev;
	for (i = 0; i < 6; i++) {
		Q_concat(pathname, sizeof(pathname), "env/", name, suf[i], ".tga");
		FS_NormalizePath(pathname);
		image_t *img = IMG_Find(pathname, IT_SKY, IF_NONE);

		if(img == R_NOTEXTURE) {
			if(data) {
				Z_Free(data);
			}
			data = Z_Malloc(6 * sizeof(uint32_t));
			for(int j = 0; j < 6; j++)
				((uint32_t *)data)[j] = 0xff00ffffu;
			w_prev = h_prev = 1;
			break;
		}

		size_t s = img->upload_width * img->upload_height * 4;
		if(!data) {
			data = Z_Malloc(s * 6);
			w_prev = img->upload_width;
			h_prev = img->upload_height;
		}

		memcpy(data + s * i, img->pix_data, s);

		for (int p = 0; p < img->upload_width * img->upload_height; p++)
		{
			uint32_t pix = *((uint32_t*)img->pix_data + p);
			avg_color[0] += pix & 0xff;
			avg_color[1] += (pix >> 8) & 0xff;
			avg_color[2] += (pix >> 16) & 0xff;
		}

		assert(w_prev == img->upload_width);
		assert(h_prev == img->upload_height);

		List_Remove(&img->entry);

		IMG_Unload(img);

		memset(img, 0, sizeof(*img));
	}

	float inv_num_pixels = 1.0f / (w_prev * h_prev * 6);

	VectorSet(avg_envmap_color,
		(float)avg_color[0] * inv_num_pixels / 255.f,
		(float)avg_color[1] * inv_num_pixels / 255.f,
		(float)avg_color[2] * inv_num_pixels / 255.f
	);

	vkpt_textures_upload_envmap(w_prev, h_prev, data);
	Z_Free(data);
}

void R_AddDecal_RTX(decal_t *d)
{ }

void
R_BeginRegistration_RTX(const char *name)
{
	registration_sequence++;
	LOG_FUNC();
	Com_Printf("loading %s\n", name);
	vkpt_ri_wait_idle();
	vkpt_rc_reset();

	vkpt_fog_reset();

	Com_AddConfigFile("maps/default.cfg", 0);
	Com_AddConfigFile(va("maps/%s.cfg", name), 0);

	if(vkpt_refdef.bsp_mesh_world_loaded) {
		vkpt_vertex_buffer_cleanup_bsp_mesh(&vkpt_refdef.bsp_mesh_world);
		bsp_mesh_destroy(&vkpt_refdef.bsp_mesh_world);
		vkpt_refdef.bsp_mesh_world_loaded = 0;
	}

	if(bsp_world_model) {
		BSP_Free(bsp_world_model);
		bsp_world_model = NULL;
	}

	char bsp_path[MAX_QPATH];
	Q_concat(bsp_path, sizeof(bsp_path), "maps/", name, ".bsp");
	bsp_t *bsp;
	int ret = BSP_Load(bsp_path, &bsp);
	if(!bsp) {
		Com_Error(ERR_DROP, "%s: couldn't load %s: %s", __func__, bsp_path, Q_ErrorString(ret));
	}
	if (!bsp->vis) {
		Hunk_Free(&bsp->hunk);
		Z_Free(bsp);
		Com_Error(ERR_DROP, "BSP not vis'd; this is required for Q2RTX.");
	}
	bsp_world_model = bsp;
	bsp_mesh_register_textures(bsp);
	bsp_mesh_create_from_bsp(&vkpt_refdef.bsp_mesh_world, bsp, name);
	RI_CHECK(vkpt_vertex_buffer_upload_bsp_mesh(&vkpt_refdef.bsp_mesh_world));
	vkpt_refdef.bsp_mesh_world_loaded = 1;
	bsp = NULL;
	world_anim_frame = 0;

	Cvar_Set("sv_novis", vkpt_refdef.bsp_mesh_world.num_cameras > 0 ? "1" : "0");

	// register physical sky attributes based on map name lookup
		vkpt_physical_sky_beginRegistration();
	UpdatePhysicalSkyCVars();

	vkpt_physical_sky_latch_local_time();
	vkpt_bloom_reset();
	vkpt_tone_mapping_request_reset();
	vkpt_light_buffer_reset_counts();

	memset(cluster_debug_mask, 0, sizeof(cluster_debug_mask));
	cluster_debug_index = -1;

	drs_last_frame_world = false;
}

void
R_EndRegistration_RTX(void)
{
	LOG_FUNC();
	
		vkpt_physical_sky_endRegistration();

	IMG_FreeUnused();
	MOD_FreeUnused();
	MAT_FreeUnused();
}

struct RICmd *vkpt_begin_command_buffer(cmd_buf_group_t* group)
{
	/* The buffer comes from the ring's pool for the current frame, reset and
	 * already recording. */
	struct RICmd *cmd_buf = vkpt_ri_ring_begin(group->ring);

	if (!cmd_buf)
		Com_Error(ERR_FATAL, "Out of command buffers for frame slot %u.", qvk.current_frame_index);

	return cmd_buf;
}

void vkpt_free_command_buffers(cmd_buf_group_t* group)
{
	vkpt_ri_ring_destroy(group->ring);
	group->ring = NULL;
}

void vkpt_reset_command_buffers(cmd_buf_group_t* group)
{
	vkpt_ri_ring_rewind(group->ring, qvk.current_frame_index);
}

void vkpt_wait_idle(struct RIQueue *queue, cmd_buf_group_t* group)
{
	ri_queue_wait_idle(queue, vkpt_ri_device());
	vkpt_reset_command_buffers(group);
}

void vkpt_submit_command_buffer(
	struct RICmd *cmd_buf,
	struct RIQueue *queue,
	uint32_t wait_count,
	const struct RITimelineOp *waits,
	uint32_t signal_count,
	const struct RITimelineOp *signals)
{
	ri_cmd_end(cmd_buf, vkpt_ri_device());

	const struct RISubmitDesc submit = {
		.cmds = &cmd_buf, .cmdCount = 1,
		.waits = waits, .waitCount = wait_count,
		.signals = signals, .signalCount = signal_count,
	};

	if (ri_queue_submit(queue, vkpt_ri_device(), &submit) != RI_SUCCESS)
		Com_Error(ERR_FATAL, "The GPU rejected a command buffer (device lost?)");
}

void vkpt_submit_command_buffer_simple(
	struct RICmd *cmd_buf,
	struct RIQueue *queue)
{
	vkpt_submit_command_buffer(cmd_buf, queue, 0, NULL, 0, NULL);
}

#if _WIN32
	#include <windows.h>
#else
	#include <stdio.h>
#endif

void debug_output(const char* format, ...)
{
	char buffer[2048];

	va_list args;
	va_start(args, format);
	vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);

#if _WIN32
	OutputDebugStringA(buffer);
#else
	fprintf(stderr, "%s", buffer);
#endif
}

static bool R_IsHDR_RTX(void)
{
	return qvk.surf_is_hdr;
}

void R_RegisterFunctionsRTX()
{
	R_Init = R_Init_RTX;
	R_Shutdown = R_Shutdown_RTX;
	R_BeginRegistration = R_BeginRegistration_RTX;
	R_EndRegistration = R_EndRegistration_RTX;
	R_SetSky = R_SetSky_RTX;
	R_RenderFrame = R_RenderFrame_RTX;
	R_LightPoint = R_LightPoint_RTX;
	R_ClearColor = R_ClearColor_RTX;
	R_SetAlpha = R_SetAlpha_RTX;
	R_SetAlphaScale = R_SetAlphaScale_RTX;
	R_SetColor = R_SetColor_RTX;
	R_SetClipRect = R_SetClipRect_RTX;
	R_SetScale = R_SetScale_RTX;
	R_DrawChar = R_DrawChar_RTX;
	R_DrawString = R_DrawString_RTX;
	R_DrawPic = R_DrawPic_RTX;
	R_DrawStretchPic = R_DrawStretchPic_RTX;
	R_DrawStretchRaw = R_DrawStretchRaw_RTX;
	R_UpdateRawPic = R_UpdateRawPic_RTX;
	R_DiscardRawPic = R_DiscardRawPic_RTX;
	R_SupportsDebugLines = vkpt_debugdraw_supported;
	R_AddDebugText_ = vkpt_debugdraw_addtext;
	R_DrawKeepAspectPic = R_DrawKeepAspectPic_RTX;
	R_TileClear = R_TileClear_RTX;
	R_DrawFill8 = R_DrawFill8_RTX;
	R_DrawFill32 = R_DrawFill32_RTX;
	R_BeginFrame = R_BeginFrame_RTX;
	R_EndFrame = R_EndFrame_RTX;
	R_ModeChanged = R_ModeChanged_RTX;
	R_AddDecal = R_AddDecal_RTX;
	R_InterceptKey = R_InterceptKey_RTX;
	R_IsHDR = R_IsHDR_RTX;
	IMG_Load = IMG_Load_RTX;
	IMG_Unload = IMG_Unload_RTX;
	IMG_ReadPixels = IMG_ReadPixels_RTX;
	IMG_ReadPixelsHDR = IMG_ReadPixelsHDR_RTX;
	MOD_LoadMD2 = MOD_LoadMD2_RTX;
	MOD_LoadMD3 = MOD_LoadMD3_RTX;
	MOD_LoadIQM = MOD_LoadIQM_RTX;
	MOD_Reference = MOD_Reference_RTX;
}

// vim: shiftwidth=4 noexpandtab tabstop=4 cindent
