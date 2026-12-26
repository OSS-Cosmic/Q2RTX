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

/* Temporal upscaling for the renderer: the host side of ri/upscale (the C
 * port of Soma's TemporalUpscaler layer). This file owns the provider adapter
 * and its prepared context, negotiates the render extent with it, picks the
 * frame's jitter, and hands the interleaved frame to the provider.
 *
 * A prepared provider owns the render extent (ri_upscaler_policy.h): the
 * viewsize / dynamic-resolution scale is ignored while it does. A provider
 * that fails is latched off for its (provider, quality, display extent) and
 * the renderer returns to its native extent and TAA. */

#include "vkpt.h"
#include "ri_host.h"
#include "ri_pass.h"

#include "ri_command.h"
#include "ri_texture.h"
#include "ri_texture_view.h"

#include "ri_upscaler.h"
#include "ri_upscaler_policy.h"
#include "ri_temporal_camera.h"

#include <string.h>

static struct {
	struct RIUpscaler *adapter; /* CPU-side only until prepared */
	bool prepared;
	struct RIUpscalerSettings prepared_settings;
	struct RIUpscalerExtent prepared_render, prepared_output;

	struct RIProviderFailureState failure;
	struct RIRenderExtentState extent_state;
	bool history_invalid;
	bool unavailable_reported;

	/* this frame's and the previous frame's sample offsets, in render pixels */
	float jitter[2], prev_jitter[2];
	uint64_t jitter_frame;
	bool jitter_valid;
} up;

static cvar_t *cvar_flt_upscaler;
static cvar_t *cvar_flt_upscaler_quality;

static struct RIUpscalerHost host(void)
{
	/* No frame-delayed queue: the device is idled before a context is
	 * replaced or destroyed (settings changes and swapchain recreation). */
	struct RIUpscalerHost h = { vkpt_ri_device(), NULL };
	return h;
}

static struct RIUpscalerSettings desired_settings(void)
{
	struct RIUpscalerSettings s = { RI_UPSCALER_PROVIDER_OFF, RI_UPSCALER_QUALITY_QUALITY };
	if (cvar_flt_upscaler && cvar_flt_upscaler->integer != 0)
		s.provider = RI_UPSCALER_PROVIDER_METALFX;
	if (cvar_flt_upscaler_quality) {
		int quality = cvar_flt_upscaler_quality->integer;
		if (quality < 0) quality = 0;
		if (quality >= RI_UPSCALER_QUALITY_COUNT) quality = RI_UPSCALER_QUALITY_COUNT - 1;
		s.quality = (enum RIUpscalerQuality_e)quality;
	}
	return s;
}

static struct RIProviderFailureKey failure_key(const struct RIUpscalerSettings *s, vkpt_extent_t display)
{
	struct RIProviderFailureKey key = { s->provider, s->quality, { display.width, display.height } };
	return key;
}

static void release_adapter(void)
{
	if (up.adapter) {
		if (up.prepared && vkpt_ri_device())
			vkpt_ri_wait_idle();
		ri_upscaler_destroy(up.adapter);
	}
	up.adapter = NULL;
	up.prepared = false;
	up.jitter_valid = false;
}

static void fail(const struct RIUpscalerSettings *s, vkpt_extent_t display, const char *what)
{
	struct RIProviderFailureKey key = failure_key(s, display);
	if (!ri_upscaler_failure_suppressed(&up.failure, &key))
		Com_WPrintf("%s: %s; falling back to TAA\n", ri_upscaler_provider_name(s->provider), what);
	ri_upscaler_latch_failure(&up.failure, &key);
	up.extent_state = ri_upscaler_consume_provider_failure(&up.extent_state).state;
	up.prepared = false;
	up.jitter_valid = false;
	up.history_invalid = true;
}

static void settings_changed(cvar_t *self)
{
	(void)self;
	/* A new request deserves a new attempt. */
	ri_upscaler_clear_failure(&up.failure);
	up.unavailable_reported = false;
	up.history_invalid = true;
	vkpt_reset_history();
}

/* Read only: the running renderer has an upscaler. The menu asks. */
static void set_available(bool available)
{
	Cvar_SetByVar(Cvar_Get("flt_upscaler_available", "0", CVAR_ROM), available ? "1" : "0", FROM_CODE);
}

void vkpt_upscaler_shutdown_cvars(void)
{
	set_available(false); /* the OpenGL renderer has none */
}

void vkpt_upscaler_init_cvars(void)
{
	/* 0 off (TAA / TAAU), 1 MetalFX */
	cvar_flt_upscaler = Cvar_Get("flt_upscaler", "0", CVAR_ARCHIVE);
	/* 0 native AA, 1 quality, 2 balanced, 3 performance, 4 ultra performance */
	cvar_flt_upscaler_quality = Cvar_Get("flt_upscaler_quality", "1", CVAR_ARCHIVE);
#ifdef RI_UPSCALE_METALFX
	set_available(true);
#else
	set_available(false);
#endif
	cvar_flt_upscaler->changed = settings_changed;
	cvar_flt_upscaler_quality->changed = settings_changed;
}

void vkpt_upscaler_clear_failure(void)
{
	ri_upscaler_clear_failure(&up.failure);
}

bool vkpt_upscaler_is_requested(void)
{
	struct RIUpscalerSettings s = desired_settings();
	if (s.provider == RI_UPSCALER_PROVIDER_OFF)
		return false;
	struct RIProviderFailureKey key = failure_key(&s, qvk.extent_unscaled);
	return !ri_upscaler_failure_suppressed(&up.failure, &key);
}

/* The render extent the provider wants for `display`, with its context
 * prepared for it. False: the renderer owns the extent this frame. */
bool vkpt_upscaler_negotiate(vkpt_extent_t display, vkpt_extent_t *render)
{
	const struct RIUpscalerSettings s = desired_settings();
	const struct RIUpscalerExtent output = { display.width, display.height };

	if (s.provider == RI_UPSCALER_PROVIDER_OFF || output.width == 0 || output.height == 0) {
		if (up.adapter)
			release_adapter();
		up.extent_state = ri_upscaler_release_provider_render_extent(&up.extent_state).state;
		return false;
	}

	struct RIProviderFailureKey key = failure_key(&s, display);
	if (ri_upscaler_failure_suppressed(&up.failure, &key))
		return false;

	const struct RIUpscalerHost h = host();
	if (up.adapter && up.adapter->provider != s.provider)
		release_adapter();
	if (!up.adapter) {
		const struct RIUpscalerStatus status = ri_upscaler_query(&h, &s);
		if (!status.available) {
			fail(&s, display, status.unavailableReason ? status.unavailableReason : "unavailable");
			return false;
		}
		up.adapter = ri_upscaler_create(&h, s.provider);
		if (!up.adapter) {
			fail(&s, display, "could not create the provider");
			return false;
		}
	}
	if (!ri_upscaler_supports(up.adapter, s.provider, s.quality)) {
		fail(&s, display, "quality level not supported by provider");
		return false;
	}

	struct RIUpscalerExtent negotiated = ri_upscaler_recommended_render_extent(up.adapter, output, s.quality);
	/* The checkerboarded G-buffer needs an even width. */
	negotiated.width = (negotiated.width + 1u) & ~1u;
	if (negotiated.width > output.width)
		negotiated.width = output.width & ~1u;
	if (!ri_upscaler_negotiated_extent_valid(negotiated, output, s.quality) &&
	    !(s.quality == RI_UPSCALER_QUALITY_NATIVE_AA && negotiated.height == output.height &&
	      negotiated.width + 1u >= output.width && negotiated.width != 0)) {
		fail(&s, display, "provider returned an unusable render extent");
		return false;
	}

	const bool same = up.prepared && up.prepared_settings.provider == s.provider &&
		up.prepared_settings.quality == s.quality &&
		ri_upscaler_extent_equal(up.prepared_render, negotiated) &&
		ri_upscaler_extent_equal(up.prepared_output, output);
	if (!same) {
		/* The old context may be in use by frames in flight. */
		vkpt_ri_wait_idle();
		if (!ri_upscaler_prepare_context(up.adapter, &s, negotiated, output)) {
			fail(&s, display, "could not prepare the upscaler context");
			return false;
		}
		up.prepared = true;
		up.prepared_settings = s;
		up.prepared_render = negotiated;
		up.prepared_output = output;
		up.history_invalid = true;
		up.jitter_valid = false;
		Com_Printf("%s: %ux%u -> %ux%u\n", ri_upscaler_provider_name(s.provider),
			negotiated.width, negotiated.height, output.width, output.height);
	}

	const struct RIRenderExtentDecision decision =
		ri_upscaler_claim_provider_render_extent(&up.extent_state, negotiated);
	up.extent_state = decision.state;
	if (decision.historyReset)
		up.history_invalid = true;

	render->width = negotiated.width;
	render->height = negotiated.height;
	return true;
}

enum RIResult_e vkpt_upscaler_initialize(void)
{
	/* The context is prepared by vkpt_upscaler_negotiate, which runs whenever
	 * the extents are evaluated; nothing is created ahead of that. */
	return RI_SUCCESS;
}

enum RIResult_e vkpt_upscaler_destroy(void)
{
	/* The device is idle here (swapchain recreation or shutdown). */
	release_adapter();
	memset(&up.extent_state, 0, sizeof(up.extent_state));
	return RI_SUCCESS;
}

/* A context is prepared for exactly the extents this frame renders with. */
bool vkpt_upscaler_is_enabled(void)
{
	return up.adapter && up.prepared &&
		up.prepared_render.width == qvk.extent_render.width &&
		up.prepared_render.height == qvk.extent_render.height &&
		up.prepared_output.width == qvk.extent_unscaled.width &&
		up.prepared_output.height == qvk.extent_unscaled.height;
}

void vkpt_upscaler_reset(void)
{
	up.history_invalid = true;
}

/* Material texture LOD bias for the frame (vendor guidance for upscaled frames). */
float vkpt_upscaler_mip_bias(void)
{
	if (!vkpt_upscaler_is_enabled())
		return 0.f;
	return ri_upscaler_material_mip_bias(up.prepared_render, up.prepared_output, true);
}

/* This frame's sample offset from the pixel centre, in render pixels, each
 * component in [-0.5, 0.5]: the primary ray of a pixel goes through
 * (pixel + 0.5 + jitter). */
bool vkpt_upscaler_get_jitter(float *x, float *y)
{
	if (!vkpt_upscaler_is_enabled())
		return false;
	if (!up.jitter_valid || up.jitter_frame != qvk.frame_counter) {
		const uint32_t phases = ri_upscaler_jitter_phase_count(up.adapter, up.prepared_render, up.prepared_output);
		const struct RITemporalJitter jitter = ri_temporal_halton_jitter((uint32_t)qvk.frame_counter, phases);
		if (up.jitter_valid) {
			up.prev_jitter[0] = up.jitter[0];
			up.prev_jitter[1] = up.jitter[1];
		} else {
			up.prev_jitter[0] = jitter.x;
			up.prev_jitter[1] = jitter.y;
		}
		up.jitter[0] = jitter.x;
		up.jitter[1] = jitter.y;
		up.jitter_frame = qvk.frame_counter;
		up.jitter_valid = true;
	}
	*x = up.jitter[0];
	*y = up.jitter[1];
	return true;
}

/* The allocation of a render image; the frame is its top-left rectangle. */
static struct RIUpscalerExtent image_extent(int image)
{
	switch (image) {
#define IMG_DO(name, binding, format, glslformat, width, height) \
	case VKPT_IMG_##name: { struct RIUpscalerExtent e = { (uint32_t)(width), (uint32_t)(height) }; return e; }
		LIST_IMAGES
		LIST_IMAGES_A_B
#undef IMG_DO
	default: { struct RIUpscalerExtent e = { 0, 0 }; return e; }
	}
}

/* Every render image stays in the GENERAL layout. */
static struct RIUpscalerTextureBinding bind_image(int image, enum RI_Format_e format, bool write)
{
	struct RIUpscalerTextureBinding b;
	memset(&b, 0, sizeof(b));
	b.texture = &qvk.frame_images[image];
	b.view = write ? &qvk.frame_storage_views[image] : &qvk.frame_views[image];
	b.format = format;
	b.extent = image_extent(image);
	b.mipCount = 1;
	b.layerCount = 1;
	b.entryState = b.exitState = write ? RI_RESOURCE_STATE_UNORDERED_ACCESS : RI_RESOURCE_STATE_STORAGE_READ;
	b.entryStage = b.exitStage = RI_STAGE_COMPUTE;
	return b;
}

enum RIResult_e vkpt_upscaler_dispatch(struct RICmd *cmd_buf, float frame_time, bool reset)
{
	if (reset)
		up.history_invalid = true;
	if (!vkpt_upscaler_is_enabled())
		return RI_SUCCESS;

	const struct RIUpscalerSettings s = up.prepared_settings;
	float jitter_x, jitter_y;
	if (!vkpt_upscaler_get_jitter(&jitter_x, &jitter_y)) {
		fail(&s, qvk.extent_unscaled, "no jitter sequence");
		return RI_FAIL;
	}

	/* checkerboard_interleave wrote the inputs immediately before this. */
	vkpt_compute_barrier(cmd_buf);

	struct RIUpscalerFrameInput in;
	memset(&in, 0, sizeof(in));
	in.color = bind_image(VKPT_IMG_FLAT_COLOR, RI_FORMAT_RGBA16_SFLOAT, false);
	in.depth = bind_image(VKPT_IMG_UPSCALE_DEPTH, RI_FORMAT_R32_SFLOAT, false);
	in.motionVectors = bind_image(VKPT_IMG_FLAT_MOTION, RI_FORMAT_RGBA16_SFLOAT, false);
	in.reactiveMaskJittered = bind_image(VKPT_IMG_UPSCALE_REACTIVE_MASK, RI_FORMAT_R8_UNORM, false);
	in.compositionMaskJittered = bind_image(VKPT_IMG_UPSCALE_COMPOSITION_MASK, RI_FORMAT_R8_UNORM, false);
	in.output = bind_image(VKPT_IMG_TAA_OUTPUT, RI_FORMAT_RGBA16_SFLOAT, true);
	in.cmd = cmd_buf;
	in.frameIndex = (uint32_t)qvk.frame_counter;
	in.deltaTimeMs = frame_time > 0.f ? frame_time * 1000.f : 16.6667f;
	in.jitterPixels[0] = jitter_x;
	in.jitterPixels[1] = jitter_y;
	in.prevJitterPixels[0] = up.prev_jitter[0];
	in.prevJitterPixels[1] = up.prev_jitter[1];

	const QVKUniformBuffer_t *ubo = &vkpt_refdef.uniform_buffer;
	memcpy(in.viewMat, ubo->V, sizeof(in.viewMat));
	memcpy(in.unjitteredProjMat, ubo->P, sizeof(in.unjitteredProjMat));
	memcpy(in.prevViewMat, ubo->V_prev, sizeof(in.prevViewMat));
	memcpy(in.prevUnjitteredProjMat, ubo->P_prev, sizeof(in.prevUnjitteredProjMat));
	in.zNear = vkpt_refdef.z_near;
	in.zFar = vkpt_refdef.z_far;
	in.verticalFovRadians = vkpt_refdef.fd->fov_y * (float)M_PI / 180.f;
	in.resetHistory = up.history_invalid;
	/* PT_MOTION holds previous minus current UV. */
	in.motionScale[0] = -1.f;
	in.motionScale[1] = -1.f;
	/* checkerboard_interleave derives a conventional device depth (0 near,
	 * 1 far) from the hit distance. */
	in.depthInverted = false;
	in.viewSpaceToMetersFactor = (float)METERS_PER_WORLD_UNIT;
	in.preExposure = 1.f;

	const struct RIUpscalerOutput out =
		ri_upscaler_record_resolve(up.adapter, up.prepared_render, up.prepared_output, &in);

	if (!out.success) {
		fail(&s, qvk.extent_unscaled, "resolve failed");
		return RI_FAIL;
	}
	up.history_invalid = false;
	return RI_SUCCESS;
}
