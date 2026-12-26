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

/* Host side of the radiance cascades (see rc.h): owns the probe cache and the
 * screen-space histories, and records the passes of slang/RC. A C port of
 * Soma's StandardRadianceCascades.cpp; what it leaves out are the parts that
 * existed for analytic lights (light grid, visibility lobe, per-light ids). */

#include "vkpt.h"
#include "system/system.h"
#include "rc.h"
#include "ri_host.h"

#include "ri_types.h"
#include "ri_barrier.h"
#include "ri_buffer.h"
#include "ri_texture.h"
#include "ri_texture_view.h"
#include "ri_descriptor.h"
#include "ri_command.h"
#include "ri_program.h"
#include "ri_pass.h"

#include "slang/RC/RcTypes.h"

#include <assert.h>

_Static_assert(sizeof(RcConstants) == 112, "RcConstants layout changed");
/* World units per metre: the cascades' distances were tuned in metres. */
#define RC_UNITS_PER_METRE (1.0f / 0.0254f)

enum {
	RC_PROGRAM_AGE,
	RC_PROGRAM_VOXEL_AGE,
	RC_PROGRAM_REGISTER,
	RC_PROGRAM_COMPACT,
	RC_PROGRAM_PIXEL_CLAIM,
	RC_PROGRAM_PIXEL_TRACE,
	RC_PROGRAM_DEPOSIT,
	RC_PROGRAM_MERGE,
	RC_PROGRAM_GATHER,
	RC_PROGRAM_DIRECT_TRACE,
	RC_PROGRAM_DIRECT_TEMPORAL,
	RC_PROGRAM_DIRECT_SPATIAL,
	RC_PROGRAM_INDIRECT_TEMPORAL,
	RC_PROGRAM_INDIRECT_SPATIAL,
	RC_PROGRAM_COMPOSE,
	RC_NUM_PROGRAMS
};

/* Entry points; cmake/compileSlang.cmake writes each to shader_vkpt/<entry>.spv. */
static const char *const rc_program_names[RC_NUM_PROGRAMS] = {
	[RC_PROGRAM_AGE]               = "rcAge",
	[RC_PROGRAM_VOXEL_AGE]         = "rcVoxelAge",
	[RC_PROGRAM_REGISTER]          = "rcRegisterProbes",
	[RC_PROGRAM_COMPACT]           = "rcCompact",
	[RC_PROGRAM_PIXEL_CLAIM]       = "rcPixelRayClaim",
	[RC_PROGRAM_PIXEL_TRACE]       = "rcPixelRayTrace",
	[RC_PROGRAM_DEPOSIT]           = "rcDepositRays",
	[RC_PROGRAM_MERGE]             = "rcMergeProbes",
	[RC_PROGRAM_GATHER]            = "rcGather",
	[RC_PROGRAM_DIRECT_TRACE]      = "rcDirectTrace",
	[RC_PROGRAM_DIRECT_TEMPORAL]   = "rcDirectTemporal",
	[RC_PROGRAM_DIRECT_SPATIAL]    = "rcDirectSpatial",
	[RC_PROGRAM_INDIRECT_TEMPORAL] = "rcIndirectTemporal",
	[RC_PROGRAM_INDIRECT_SPATIAL]  = "rcIndirectSpatial",
	[RC_PROGRAM_COMPOSE]           = "rcCompose",
};

typedef struct {
	struct RITexture texture;
	struct RITextureView storage;
	struct RITextureView sampled;
} rc_image_t;

typedef struct {
	uint32_t cascade_count;
	uint32_t pixel_stride;
	uint32_t rays;
	uint32_t base_slots;
	float base_interval; /* world units */
} rc_settings_t;

enum {
	RC_IMAGE_DIRECT_HISTORY0,
	RC_IMAGE_DIRECT_HISTORY1,
	RC_IMAGE_DIRECT_SPATIAL0,
	RC_IMAGE_DIRECT_SPATIAL1,
	RC_IMAGE_DIRECT_IDS0,
	RC_IMAGE_DIRECT_IDS1,
	RC_IMAGE_DIRECT_REST,
	RC_IMAGE_INDIRECT_HISTORY0,
	RC_IMAGE_INDIRECT_HISTORY1,
	RC_IMAGE_INDIRECT_SPATIAL0,
	RC_IMAGE_INDIRECT_SPATIAL1,
	RC_NUM_IMAGES
};

static struct {
	vkpt_pass_t programs[RC_NUM_PROGRAMS];
	bool programs_loaded;

	rc_image_t images[RC_NUM_IMAGES];
	bool images_created;
	bool images_initialized; /* moved out of UNDEFINED */

	/* The probe cache and its work lists (slang/RC/RcCache.h, RcWork.h). */
	struct RIBuffer cache, directions, ray_count, ray_items, pixel_args, dispatch_args, voxels;
	uint32_t allocated_cascades, allocated_base_slots;
	bool cache_valid;

	struct RIBuffer constants[MAX_FRAMES_IN_FLIGHT];
	struct RIBuffer stats[MAX_FRAMES_IN_FLIGHT];
	bool stats_pending[MAX_FRAMES_IN_FLIGHT];
	uint32_t last_stats[4];
	bool warned_failed;

	uint32_t current; /* which history image this frame writes */
	bool history_valid;
	bool direct_valid; /* the last frame wrote the direct light history */
	bool reset;
	rc_settings_t previous_settings;
	uint32_t previous_width, previous_height;
	uint64_t recorded_frame;
} rc;

static cvar_t *cvar_rc_quality;
static cvar_t *cvar_rc_base_interval;
static cvar_t *cvar_rc_secondary;
static cvar_t *cvar_rc_voxel_cache;
static cvar_t *cvar_rc_adaptive;
static cvar_t *cvar_rc_direct;
static cvar_t *cvar_rc_indirect;
static cvar_t *cvar_rc_emission;
static cvar_t *cvar_rc_radiance_scale;
static cvar_t *cvar_rc_sky_scale;
static cvar_t *cvar_rc_debug;
static cvar_t *cvar_rc_stats;

static uint32_t clamp_u32(int v, uint32_t lo, uint32_t hi)
{
	if (v < (int)lo) return lo;
	if (v > (int)hi) return hi;
	return (uint32_t)v;
}

/* Soma's presets: rc_quality 1 low, 2 medium, 3 high. */
static rc_settings_t rc_settings(void)
{
	rc_settings_t s = { .cascade_count = 5, .pixel_stride = 4, .rays = 8, .base_slots = kRcMaxBaseSlots };
	int quality = cvar_rc_quality->integer;
	if (quality <= 1) {
		s.cascade_count = 4;
		s.pixel_stride = 8;
		s.rays = 4;
		s.base_slots = kRcMinBaseSlots;
	} else if (quality >= 3) {
		s.cascade_count = 6;
		s.pixel_stride = 2;
		s.rays = kRcMaxRays;
	}
	if (s.cascade_count > kRcMaxCascades)
		s.cascade_count = kRcMaxCascades;
	s.base_interval = max(cvar_rc_base_interval->value, 1.0e-3f * RC_UNITS_PER_METRE);
	return s;
}

static bool settings_equal(const rc_settings_t *a, const rc_settings_t *b)
{
	return a->cascade_count == b->cascade_count && a->base_slots == b->base_slots &&
	       a->base_interval == b->base_interval;
}

/* ---- programs ------------------------------------------------------------ */

enum RIResult_e vkpt_rc_create_pipelines(void)
{
	for (int i = 0; i < RC_NUM_PROGRAMS; i++)
		vkpt_pass_load(&rc.programs[i], rc_program_names[i]);
	rc.programs_loaded = true;
	return RI_SUCCESS;
}

enum RIResult_e vkpt_rc_destroy_pipelines(void)
{
	for (int i = 0; i < RC_NUM_PROGRAMS; i++)
		vkpt_pass_unload(&rc.programs[i]);
	rc.programs_loaded = false;
	return RI_SUCCESS;
}

/* ---- images -------------------------------------------------------------- */

static bool create_image(rc_image_t *image, uint32_t format, uint32_t width, uint32_t height, uint32_t layers, const char *name)
{
	struct RIDevice *dev = vkpt_ri_device();
	struct RITextureDesc td = { 0 };
	td.type = RI_TEXTURE_2D;
	td.format = format;
	td.width = width;
	td.height = height;
	td.depth = 1;
	td.layerNum = layers;
	td.mipNum = 1;
	td.sampleCount = 1;
	td.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_SHADER_RESOURCE_STORAGE;
	image->texture = ri_texture_create(dev, &td, 0);
	if (ri_texture_is_empty(&image->texture))
		return false;
	ri_texture_set_debug_object_name(&image->texture, dev, name);

	struct RITextureViewDesc vd = { 0 };
	vd.format = format;
	vd.mipNum = 1;
	vd.layerNum = layers;
	vd.viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D_ARRAY;
	image->storage = ri_texture_view_create(dev, &image->texture, &vd, 0);
	vd.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY;
	image->sampled = ri_texture_view_create(dev, &image->texture, &vd, 0);
	return !ri_texture_view_is_empty(&image->storage) && !ri_texture_view_is_empty(&image->sampled);
}

enum RIResult_e vkpt_rc_destroy_images(void)
{
	struct RIDevice *dev = vkpt_ri_device();
	for (int i = 0; i < RC_NUM_IMAGES; i++) {
		ri_texture_view_dispose(&rc.images[i].storage, dev);
		ri_texture_view_dispose(&rc.images[i].sampled, dev);
		ri_texture_dispose(&rc.images[i].texture, dev);
	}
	rc.images_created = false;
	rc.images_initialized = false;
	rc.history_valid = false;
	rc.direct_valid = false;
	return RI_SUCCESS;
}

/* Sized for the largest frame the renderer draws (as its own images are), so
 * dynamic resolution scaling does not reallocate. */
enum RIResult_e vkpt_rc_create_images(void)
{
	static const char *const names[RC_NUM_IMAGES] = {
		"rc.directHistory0", "rc.directHistory1", "rc.directSpatial0", "rc.directSpatial1",
		"rc.directIds0", "rc.directIds1", "rc.directRest",
		"rc.indirectHistory0", "rc.indirectHistory1", "rc.indirectSpatial0", "rc.indirectSpatial1",
	};
	uint32_t width = max(qvk.extent_screen_images.width, 2u), height = max(qvk.extent_screen_images.height, 1u);
	uint32_t half_width = rcHalfWidth((width + 1u) / 2u), half_height = rcHalfHeight(height);
	for (int i = 0; i < RC_NUM_IMAGES; i++) {
		bool direct = i < RC_IMAGE_INDIRECT_HISTORY0;
		bool ids = i == RC_IMAGE_DIRECT_IDS0 || i == RC_IMAGE_DIRECT_IDS1;
		if (!create_image(&rc.images[i], ids ? RI_FORMAT_R32_UINT : RI_FORMAT_RGBA16_SFLOAT, direct ? width : half_width, direct ? height : half_height,
		                  direct ? 2 : 3, names[i])) {
			Com_EPrintf("Radiance cascades: could not create %s\n", names[i]);
			vkpt_rc_destroy_images();
			return RI_SUCCESS; /* the mode stays off; nothing else depends on it */
		}
	}
	rc.images_created = true;
	rc.images_initialized = false;
	rc.history_valid = false;
	return RI_SUCCESS;
}

/* ---- buffers ------------------------------------------------------------- */

static void destroy_cache_buffers(void)
{
	struct RIDevice *dev = vkpt_ri_device();
	ri_buffer_dispose(&rc.cache, dev);
	ri_buffer_dispose(&rc.directions, dev);
	ri_buffer_dispose(&rc.ray_count, dev);
	ri_buffer_dispose(&rc.ray_items, dev);
	rc.cache_valid = false;
}

static bool ensure_buffer(struct RIBuffer *buffer, uint64_t bytes, uint32_t usage,
                          enum RIMemoryLocation_e location, const char *name)
{
	if (!ri_buffer_is_empty(buffer))
		return true;
	struct RIDevice *dev = vkpt_ri_device();
	if (dev->physicalAdapter.storageBufferMaxRange && bytes > dev->physicalAdapter.storageBufferMaxRange)
		return false;
	struct RIBufferDesc desc = { .size = bytes, .usage = usage, .location = location };
	*buffer = ri_buffer_create(dev, &desc, 0);
	if (ri_buffer_is_empty(buffer))
		return false;
	ri_buffer_set_debug_object_name(buffer, dev, name);
	return true;
}

static bool ensure_buffers(const rc_settings_t *s, uint32_t slots)
{
	if (rc.allocated_cascades != s->cascade_count || rc.allocated_base_slots != s->base_slots) {
		/* A quality change: rare enough to wait for the frames in flight. */
		if (!ri_buffer_is_empty(&rc.cache))
			vkpt_ri_wait_idle();
		destroy_cache_buffers();
		rc.allocated_cascades = s->cascade_count;
		rc.allocated_base_slots = s->base_slots;
	}
	const uint32_t storage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE;
	bool new_voxels = ri_buffer_is_empty(&rc.voxels) || ri_buffer_is_empty(&rc.cache);
	bool ok =
		ensure_buffer(&rc.cache, 4ull * rcCacheWords(slots, s->base_slots),
		              storage | RI_BUFFER_USAGE_TRANSFER_SRC, RI_MEMORY_DEVICE, "rc.cache") &&
		ensure_buffer(&rc.directions, 32ull * rcDirectionStart(s->cascade_count, s->base_slots), storage,
		              RI_MEMORY_DEVICE, "rc.directions") &&
		ensure_buffer(&rc.ray_count, 4ull * s->base_slots, storage, RI_MEMORY_DEVICE, "rc.rayCount") &&
		ensure_buffer(&rc.ray_items, 8ull * s->base_slots * kRcMaxRays, storage, RI_MEMORY_DEVICE, "rc.rayItems") &&
		ensure_buffer(&rc.pixel_args, 16, storage | RI_BUFFER_USAGE_INDIRECT, RI_MEMORY_DEVICE, "rc.pixelArgs") &&
		ensure_buffer(&rc.dispatch_args, 16, storage | RI_BUFFER_USAGE_INDIRECT, RI_MEMORY_DEVICE, "rc.dispatchArgs") &&
		ensure_buffer(&rc.voxels, 4ull * kRcVoxelEntries * kRcVoxelWords, storage, RI_MEMORY_DEVICE, "rc.voxels");
	for (int i = 0; ok && i < MAX_FRAMES_IN_FLIGHT; i++) {
		ok = ensure_buffer(&rc.constants[i], sizeof(RcConstants), RI_BUFFER_USAGE_CONSTANT_BUFFER,
		                   RI_MEMORY_HOST_UPLOAD, "rc.constants") &&
		     ensure_buffer(&rc.stats[i], sizeof(rc.last_stats), RI_BUFFER_USAGE_TRANSFER_DST,
		                   RI_MEMORY_HOST_READBACK, "rc.stats");
		ok = ok && rc.constants[i].mappedAddress;
	}
	/* Fresh buffers hold garbage: the shaders' reset path (geometry.w = 0) runs once. */
	if (new_voxels || !ok)
		rc.cache_valid = false;
	return ok;
}

/* ---- life cycle ---------------------------------------------------------- */

enum RIResult_e vkpt_rc_initialize(void)
{
	memset(&rc, 0, sizeof(rc));

	/* 1 low, 2 medium, 3 high: cascades, probe spacing and rays per probe */
	cvar_rc_quality = Cvar_Get("rc_quality", "2", CVAR_ARCHIVE);
	/* length of the first cascade's ray interval, in world units (0.08 m) */
	cvar_rc_base_interval = Cvar_Get("rc_base_interval", "3.15", 0);
	/* probes at the bounce hits, for more than one bounce */
	cvar_rc_secondary = Cvar_Get("rc_secondary", "1", 0);
	/* cache of shaded bounce hits on the static world */
	cvar_rc_voxel_cache = Cvar_Get("rc_voxel_cache", "1", 0);
	/* settled probes trace fewer rays */
	cvar_rc_adaptive = Cvar_Get("rc_adaptive", "1", 0);
	cvar_rc_direct = Cvar_Get("rc_direct", "1", 0);
	cvar_rc_indirect = Cvar_Get("rc_indirect", "1", 0);
	/* probe hits see emissive surfaces that are not in the light lists */
	cvar_rc_emission = Cvar_Get("rc_emission", "1", 0);
	/* the probes store radiance times this, in 0..16 */
	cvar_rc_radiance_scale = Cvar_Get("rc_radiance_scale", "0.5", 0);
	cvar_rc_sky_scale = Cvar_Get("rc_sky_scale", "1", 0);
	/* 1 direct diffuse, 2 direct specular, 3 indirect diffuse, 4 indirect specular,
	 * 5 probe confidence, 6 direct diffuse before the spatial filter,
	 * 7 indirect straight from the probes */
	cvar_rc_debug = Cvar_Get("rc_debug", "0", 0);
	/* print probe statistics every 120 frames */
	cvar_rc_stats = Cvar_Get("rc_stats", "0", 0);
	return RI_SUCCESS;
}

enum RIResult_e vkpt_rc_destroy(void)
{
	struct RIDevice *dev = vkpt_ri_device();
	destroy_cache_buffers();
	ri_buffer_dispose(&rc.pixel_args, dev);
	ri_buffer_dispose(&rc.dispatch_args, dev);
	ri_buffer_dispose(&rc.voxels, dev);
	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		ri_buffer_dispose(&rc.constants[i], dev);
		ri_buffer_dispose(&rc.stats[i], dev);
	}
	rc.allocated_cascades = rc.allocated_base_slots = 0;
	return RI_SUCCESS;
}

void vkpt_rc_reset(void)
{
	rc.reset = true;
}

/* ---- recording ----------------------------------------------------------- */

#define RC_MAX_BINDINGS 32 /* fits vkpt_pass_bind */

typedef struct {
	struct RIDevice *dev;
	struct RICmd *cmd;
	struct RIProgramDescriptorBinding bindings[RC_MAX_BINDINGS];
	size_t num_bindings;
} rc_frame_t;

static void bind(rc_frame_t *f, const char *name, struct RIDescriptor descriptor)
{
	/* A later binding of the same name replaces the earlier one. */
	struct RIProgramDescriptorBinding b = ri_program_binding(name, descriptor);
	for (size_t i = 0; i < f->num_bindings; i++) {
		if (f->bindings[i].handle.hash == b.handle.hash) {
			f->bindings[i] = b;
			return;
		}
	}
	assert(f->num_bindings < RC_MAX_BINDINGS);
	f->bindings[f->num_bindings++] = b;
}

static void bind_storage(rc_frame_t *f, const char *name, struct RIBuffer *buffer, uint64_t bytes, uint32_t stride)
{
	bind(f, name, ri_descriptor_storage_buffer(f->dev, buffer, 0, bytes, stride, false, true));
}

static void bind_read(rc_frame_t *f, const char *name, int image)
{
	bind(f, name, ri_descriptor_sampled_image(f->dev, &rc.images[image].sampled, RI_RESOURCE_STATE_UNORDERED_ACCESS));
}

static void bind_write(rc_frame_t *f, const char *name, int image)
{
	bind(f, name, ri_descriptor_storage_image(f->dev, &rc.images[image].storage));
}

static void dispatch(rc_frame_t *f, int program_index, const void *push, uint32_t push_size,
                     uint32_t x, uint32_t y, struct RIBuffer *indirect)
{
	if (x == 0 || y == 0)
		return;
	vkpt_pass_t *program = &rc.programs[program_index];
	vkpt_pass_bind(program, f->cmd, f->bindings, (uint32_t)f->num_bindings);
	if (push && push_size)
		vkpt_pass_push_constants(program, f->cmd, push, push_size);
	if (indirect)
		ri_cmd_dispatch_indirect(f->cmd, f->dev, indirect, 0);
	else
		ri_cmd_dispatch(f->cmd, f->dev, x, y, 1);
}

/* Makes the writes of the compute passes so far visible to the next ones. */
static void uav_barrier(rc_frame_t *f)
{
	ri_cmd_memory_barrier(f->cmd, ri_memory_barrier(RI_RESOURCE_STATE_UNORDERED_ACCESS,
	                                                 RI_RESOURCE_STATE_UNORDERED_ACCESS, RI_STAGE_COMPUTE,
	                                                 RI_STAGE_COMPUTE));
}

static void harvest_stats(uint32_t slot, const rc_settings_t *s)
{
	/* The frame that used this slot has finished: its fence was waited on
	 * before the slot was handed out again. */
	if (!rc.stats_pending[slot] || !rc.stats[slot].mappedAddress)
		return;
	rc.stats_pending[slot] = false;
	ri_buffer_invalidate_mapped_range(&rc.stats[slot], vkpt_ri_device(), 0, 0);
	memcpy(rc.last_stats, rc.stats[slot].mappedAddress, sizeof(rc.last_stats));
	const uint32_t *v = rc.last_stats;
	if (cvar_rc_stats->integer && qvk.frame_counter % 120 == 0) {
		static unsigned last;
		unsigned now = Sys_Milliseconds();
		Com_Printf("Radiance cascades: active=%u failedInserts=%u rays=%u slots=%u, %.2f ms per frame\n",
		           v[0], v[1], v[3], s->base_slots, (now - last) / 120.f);
		last = now;
	}
	/* Failed inserts leave holes in the indirect light. */
	if (v[1] && !rc.warned_failed) {
		Com_WPrintf("Radiance cascades: %u probe inserts failed (base slots %u); indirect light has holes\n",
		            v[1], s->base_slots);
		rc.warned_failed = true;
	}
}

static void record_stats(rc_frame_t *f, uint32_t slot, uint32_t slots, uint32_t base_slots)
{
	/* The four statistics words end the cache (RcCache.h rcStats()). */
	const uint64_t at = 4ull * (rcCacheWords(slots, base_slots) - 4u);
	ri_cmd_buffer_barrier(f->cmd, ri_buffer_barrier(&rc.cache, RI_RESOURCE_STATE_UNORDERED_ACCESS,
	                                                 RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE, RI_STAGE_COPY));
	ri_cmd_copy_buffer(f->cmd, f->dev, &rc.cache, at, &rc.stats[slot], 0, sizeof(rc.last_stats));
	ri_cmd_buffer_barrier(f->cmd, ri_buffer_barrier(&rc.cache, RI_RESOURCE_STATE_COPY_SRC,
	                                                 RI_RESOURCE_STATE_UNORDERED_ACCESS, RI_STAGE_COPY,
	                                                 RI_STAGE_COMPUTE));
	rc.stats_pending[slot] = true;
}

bool vkpt_rc_record(struct RICmd *cmd_buf)
{
	if (!rc.programs_loaded || !rc.images_created)
		Com_Error(ERR_FATAL, "Radiance cascades: recording before initialization\n");

	const uint32_t slot = qvk.current_frame_index;
	const rc_settings_t settings = rc_settings();
	harvest_stats(slot, &settings);

	/* Both checkerboard fields, side by side. */
	const uint32_t field_width = qvk.extent_render.width / 2;
	const uint32_t width = field_width * 2, height = qvk.extent_render.height;
	if (field_width == 0 || height == 0)
		return false;

	struct RIAccelStructure *tlas = vkpt_pt_get_tlas(TLAS_INDEX_GEOMETRY, slot);
	if (!tlas)
		return false;

	RcConstants constants;
	memset(&constants, 0, sizeof(constants));
	constants.cascadeCount = settings.cascade_count;
	constants.baseSlots = settings.base_slots;
	constants.slots = rcSlotStart(settings.cascade_count, settings.base_slots);
	constants.rays = settings.rays;
	/* Registration indices share a 20-bit field with the representative hash. */
	constants.pixelStride = rcFitStride(width, height, settings.pixel_stride, settings.base_slots);
	constants.baseInterval = settings.base_interval;
	constants.screenWidth = width;
	constants.screenHeight = height;
	constants.fieldWidth = field_width;
	constants.tick = (uint32_t)qvk.frame_counter;

	if (!ensure_buffers(&settings, constants.slots)) {
		Com_Error(ERR_FATAL, "Radiance cascades: could not allocate the probe cache\n");
		return false;
	}

	const bool consecutive = rc.recorded_frame + 1 == qvk.frame_counter;
	const bool same_world = !rc.reset && consecutive && settings_equal(&settings, &rc.previous_settings);
	const bool same_screen = rc.previous_width == width && rc.previous_height == height;
	rc.reset = false;

	constants.secondary = cvar_rc_secondary->integer ? 1u : 0u;
	constants.voxelCache = cvar_rc_voxel_cache->integer ? 1u : 0u;
	constants.adaptive = cvar_rc_adaptive->integer ? 1u : 0u;
	constants.emissionEnabled = cvar_rc_emission->integer ? 1u : 0u;
	constants.directEnabled = cvar_rc_direct->integer ? 1u : 0u;
	constants.indirectEnabled = cvar_rc_indirect->integer ? 1u : 0u;
	constants.polygonLights = 1u;
	constants.dynamicLights = 1u;
	constants.sunLight = 1u;
	constants.skyScale = max(cvar_rc_sky_scale->value, 0.f);
	constants.radianceScale = max(cvar_rc_radiance_scale->value, 1.0e-4f);
	constants.unitScale = RC_UNITS_PER_METRE;
	constants.debugView = clamp_u32(cvar_rc_debug->integer, 0, kRcDebugMax);
	/* The probes live in world space: a new frame size leaves them alone. */
	constants.geometry.w = same_world && rc.cache_valid ? 1u : 0u;
	/* Validity only: the temporal passes blend by per-pixel history length. */
	constants.historyWeight = same_world && same_screen && rc.history_valid ? 1.0f : 0.0f;
	constants.geometry.x = constants.historyWeight > 0.f && rc.direct_valid ? 1u : 0u;
	rc.cache_valid = true;

	memcpy(rc.constants[slot].mappedAddress, &constants, sizeof(constants));
	ri_buffer_flush_mapped_range(&rc.constants[slot], vkpt_ri_device(), 0, 0);

	rc_frame_t frame;
	rc_frame_t *f = &frame;
	memset(f, 0, sizeof(*f));
	f->dev = vkpt_ri_device();
	f->cmd = cmd_buf;

	BEGIN_PERF_MARKER(cmd_buf, PROFILER_RC_PROBES);

	if (!rc.images_initialized) {
		for (int i = 0; i < RC_NUM_IMAGES; i++)
			ri_cmd_texture_barrier(f->cmd, ri_texture_barrier(&rc.images[i].texture, RI_RESOURCE_STATE_UNDEFINED,
			                                                   RI_RESOURCE_STATE_UNORDERED_ACCESS, RI_STAGE_NONE,
			                                                   RI_STAGE_COMPUTE));
		rc.images_initialized = true;
	}

	const uint32_t cache_bytes = 4u * rcCacheWords(constants.slots, constants.baseSlots);
	bind(f, "gRc", ri_descriptor_uniform_buffer(f->dev, &rc.constants[slot], 0, sizeof(constants), 0, false, false));
	bind_storage(f, "gRcCache", &rc.cache, cache_bytes, 4);
	bind_storage(f, "gRcDirections", &rc.directions,
	             32ull * rcDirectionStart(constants.cascadeCount, constants.baseSlots), 16);
	bind_storage(f, "gRcDispatch", &rc.dispatch_args, 16, 4);
	bind_storage(f, "gRcRayCount", &rc.ray_count, 4ull * constants.baseSlots, 4);
	bind_storage(f, "gRcRayItems", &rc.ray_items, 8ull * constants.baseSlots * kRcMaxRays, 8);
	bind_storage(f, "gRcPixelArgs", &rc.pixel_args, 16, 4);
	bind_storage(f, "gRcVoxels", &rc.voxels, 4ull * kRcVoxelEntries * kRcVoxelWords, 4);
	bind(f, "gRtAccel", ri_descriptor_acceleration_structure(f->dev, tlas));

	/* The probes: which ones the frame needs, their rays, then the merge from
	 * the widest cascade down and the irradiance of the base probes. */
	{
		const uint32_t groups = rcProbeCount(constants.slots, 128);
		dispatch(f, RC_PROGRAM_AGE, NULL, 0, groups, 1, NULL);
		/* Also on a reset, whatever the setting: a new buffer holds garbage. */
		if (constants.voxelCache || !constants.geometry.w)
			dispatch(f, RC_PROGRAM_VOXEL_AGE, NULL, 0, kRcVoxelEntries / 128u, 1, NULL);
		uav_barrier(f);

		const uint32_t grid = rcProbeCount(width, constants.pixelStride) * rcProbeCount(height, constants.pixelStride);
		uint32_t requests = grid;
		if (constants.secondary)
			requests += constants.baseSlots;
		const uint32_t registration_groups = rcProbeCount(requests, 128);
		dispatch(f, RC_PROGRAM_REGISTER, NULL, 0, min(registration_groups, kRcRequestGroupsX),
		         rcProbeCount(registration_groups, kRcRequestGroupsX), NULL);
		uav_barrier(f);
		dispatch(f, RC_PROGRAM_COMPACT, NULL, 0, groups, 1, NULL);
		uav_barrier(f);
		ri_cmd_buffer_barrier(f->cmd, ri_buffer_barrier(&rc.dispatch_args, RI_RESOURCE_STATE_STORAGE_WRITE,
		                                                 RI_RESOURCE_STATE_INDIRECT_ARGUMENT, RI_STAGE_COMPUTE,
		                                                 RI_STAGE_DRAW_INDIRECT));

		/* Visible probes: rays from the pixels that see them. Claim hands the
		 * rays out into a dense list; trace runs one thread per ray. */
		const uint32_t pixel_groups = rcProbeCount(grid, 128);
		dispatch(f, RC_PROGRAM_PIXEL_CLAIM, NULL, 0, min(pixel_groups, kRcRequestGroupsX),
		         rcProbeCount(pixel_groups, kRcRequestGroupsX), NULL);
		uav_barrier(f);
		ri_cmd_buffer_barrier(f->cmd, ri_buffer_barrier(&rc.pixel_args, RI_RESOURCE_STATE_STORAGE_WRITE,
		                                                 RI_RESOURCE_STATE_INDIRECT_ARGUMENT, RI_STAGE_COMPUTE,
		                                                 RI_STAGE_DRAW_INDIRECT));
		dispatch(f, RC_PROGRAM_PIXEL_TRACE, NULL, 0, 1, 1, &rc.pixel_args);

		/* Secondary probes: rays from last frame's hit records. */
		dispatch(f, RC_PROGRAM_DEPOSIT, NULL, 0, 1, 1, &rc.dispatch_args);
		uav_barrier(f);

		for (uint32_t c = constants.cascadeCount; c-- > 0;) {
			dispatch(f, RC_PROGRAM_MERGE, &c, sizeof(c), rcSlots(c, constants.baseSlots), 1, NULL);
			uav_barrier(f);
		}

		dispatch(f, RC_PROGRAM_GATHER, NULL, 0, 1, 1, &rc.dispatch_args);
		uav_barrier(f);
		ri_cmd_buffer_barrier(f->cmd, ri_buffer_barrier(&rc.dispatch_args, RI_RESOURCE_STATE_INDIRECT_ARGUMENT,
		                                                 RI_RESOURCE_STATE_UNORDERED_ACCESS, RI_STAGE_DRAW_INDIRECT,
		                                                 RI_STAGE_COMPUTE));
		ri_cmd_buffer_barrier(f->cmd, ri_buffer_barrier(&rc.pixel_args, RI_RESOURCE_STATE_INDIRECT_ARGUMENT,
		                                                 RI_RESOURCE_STATE_UNORDERED_ACCESS, RI_STAGE_DRAW_INDIRECT,
		                                                 RI_STAGE_COMPUTE));
		record_stats(f, slot, constants.slots, constants.baseSlots);
	}

	END_PERF_MARKER(cmd_buf, PROFILER_RC_PROBES);
	BEGIN_PERF_MARKER(cmd_buf, PROFILER_RC_SCREEN);

	rc.current ^= 1u;
	const uint32_t cur = rc.current, prev = cur ^ 1u;
	const uint32_t groups_x = rcProbeCount(width, kRcGroupSize), groups_y = rcProbeCount(height, kRcGroupSize);

	/* Direct light per pixel: the shadows of its strongest lights, averaged over
	 * frames and smoothed by two a-trous passes that leave them in
	 * directSpatial[1]. The compose pass multiplies the lights by them. */
	bind_read(f, "gRcDirectIds", RC_IMAGE_DIRECT_IDS0 + cur);
	bind_read(f, "gRcDirectRest", RC_IMAGE_DIRECT_REST);
	if (constants.directEnabled) {
		bind_write(f, "gRcDirectIdsOut", RC_IMAGE_DIRECT_IDS0 + cur);
		bind_write(f, "gRcDirectRestOut", RC_IMAGE_DIRECT_REST);
		dispatch(f, RC_PROGRAM_DIRECT_TRACE, NULL, 0, groups_x, groups_y, NULL);
		uav_barrier(f);

		bind_read(f, "gRcDirectIdsPrev", RC_IMAGE_DIRECT_IDS0 + prev);
		bind_read(f, "gRcDirectPrev", RC_IMAGE_DIRECT_HISTORY0 + prev);
		bind_write(f, "gRcDirectOut", RC_IMAGE_DIRECT_HISTORY0 + cur);
		dispatch(f, RC_PROGRAM_DIRECT_TEMPORAL, NULL, 0, groups_x, groups_y, NULL);
		uav_barrier(f);

		int source = RC_IMAGE_DIRECT_HISTORY0 + cur;
		for (uint32_t pass = 0; pass < kRcDirectPasses; pass++) {
			int dest = RC_IMAGE_DIRECT_SPATIAL0 + (pass & 1u);
			bind_read(f, "gRcDirectIn", source);
			bind_write(f, "gRcDirectOut", dest);
			const uint32_t step = 1u << pass;
			dispatch(f, RC_PROGRAM_DIRECT_SPATIAL, &step, sizeof(step), groups_x, groups_y, NULL);
			uav_barrier(f);
			source = dest;
		}
	}

	/* Indirect diffuse and specular: the probes are read once per 2x2 block,
	 * accumulated over frames, then smoothed by depth and normal aware
	 * a-trous passes: history[cur] -> spatial[0] -> spatial[1] -> ... */
	{
		const uint32_t half_x = rcProbeCount(rcHalfWidth(field_width), kRcGroupSize);
		const uint32_t half_y = rcProbeCount(rcHalfHeight(height), kRcGroupSize);
		bind_read(f, "gRcIndirectPrev", RC_IMAGE_INDIRECT_HISTORY0 + prev);
		bind_write(f, "gRcIndirectHistory", RC_IMAGE_INDIRECT_HISTORY0 + cur);
		dispatch(f, RC_PROGRAM_INDIRECT_TEMPORAL, NULL, 0, half_x, half_y, NULL);
		uav_barrier(f);

		int source = RC_IMAGE_INDIRECT_HISTORY0 + cur;
		for (uint32_t pass = 0; pass < kRcIndirectPasses; pass++) {
			int dest = RC_IMAGE_INDIRECT_SPATIAL0 + (pass & 1u);
			bind_read(f, "gRcIndirectIn", source);
			bind_write(f, "gRcIndirectOut", dest);
			const uint32_t step = 1u << pass;
			dispatch(f, RC_PROGRAM_INDIRECT_SPATIAL, &step, sizeof(step), half_x, half_y, NULL);
			uav_barrier(f);
			source = dest;
		}
	}

	/* Hand the result to compositing. */
	bind_read(f, "gRcDirectIn", RC_IMAGE_DIRECT_SPATIAL1);
	bind_read(f, "gRcDirectPrev", RC_IMAGE_DIRECT_HISTORY0 + cur);
	bind_read(f, "gRcIndirectIn", RC_IMAGE_INDIRECT_SPATIAL1);
	dispatch(f, RC_PROGRAM_COMPOSE, NULL, 0, groups_x, groups_y, NULL);

	vkpt_compute_barrier(cmd_buf);

	END_PERF_MARKER(cmd_buf, PROFILER_RC_SCREEN);

	rc.history_valid = true;
	rc.direct_valid = constants.directEnabled != 0;
	rc.previous_settings = settings;
	rc.previous_width = width;
	rc.previous_height = height;
	rc.recorded_frame = qvk.frame_counter;
	return true;
}
