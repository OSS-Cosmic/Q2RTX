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
#include "system/system.h"

enum {
	BLUR,
	COMPOSITE,
	DOWNSCALE,

	BLOOM_NUM_PASSES
};

static const char *const pass_entries[BLOOM_NUM_PASSES] = {
	[BLUR] = "bloomBlur",
	[COMPOSITE] = "bloomComposite",
	[DOWNSCALE] = "bloomDownscale",
};
static vkpt_pass_t passes[BLOOM_NUM_PASSES];

struct bloom_blur_push_constants {
	float pixstep_x;
	float pixstep_y;
	float argument_scale;
	float normalization_scale;
	int num_samples;
	int direction; // 0: horizontal, 1: vertical
};

static struct bloom_blur_push_constants push_constants_hblur;
static struct bloom_blur_push_constants push_constants_vblur;

cvar_t *cvar_bloom_enable = NULL;
cvar_t *cvar_bloom_debug = NULL;
cvar_t *cvar_bloom_sigma = NULL;
cvar_t *cvar_bloom_intensity = NULL;
cvar_t *cvar_bloom_sigma_water = NULL;
cvar_t *cvar_bloom_intensity_water = NULL;

static float bloom_intensity;
static float bloom_sigma;
static float under_water_animation;

static void compute_push_constants(void)
{
	float sigma_pixels = bloom_sigma * (float)(qvk.extent_taa_output.height);

	float effective_sigma = sigma_pixels * 0.25f;
	effective_sigma = min(effective_sigma, 100.f);
	effective_sigma = max(effective_sigma, 1.f);

	push_constants_hblur.pixstep_x = 1.f;
	push_constants_hblur.pixstep_y = 0.f;
	push_constants_hblur.argument_scale = -1.f / (2.0 * effective_sigma * effective_sigma);
	push_constants_hblur.normalization_scale = 1.f / (sqrtf(2 * M_PI) * effective_sigma);
	push_constants_hblur.num_samples = roundf(effective_sigma * 4.f);
	push_constants_hblur.direction = 0;

	push_constants_vblur = push_constants_hblur;
	push_constants_vblur.pixstep_x = 0.f;
	push_constants_vblur.pixstep_y = 1.f;
	push_constants_vblur.direction = 1;
}
void vkpt_bloom_reset()
{
	bloom_intensity = cvar_bloom_intensity->value;
	bloom_sigma = cvar_bloom_sigma->value;
	under_water_animation = 0.f;
}

static float mix(float a, float b, float s)
{
	return a * (1.f - s) + b * s;
}

void vkpt_bloom_update(QVKUniformBuffer_t * ubo, float frame_time, bool under_water, bool menu_mode)
{
	if (under_water)
	{
		under_water_animation = min(1.f, under_water_animation + frame_time * 3.f);
		bloom_intensity = cvar_bloom_intensity_water->value;
		bloom_sigma = cvar_bloom_sigma->value;
	}
	else
	{
		under_water_animation = max(0.f, under_water_animation - frame_time * 3.f);
		bloom_intensity = mix(cvar_bloom_intensity->value, cvar_bloom_intensity_water->value, under_water_animation);
		bloom_sigma = mix(cvar_bloom_sigma->value, cvar_bloom_sigma_water->value, under_water_animation);
	}

	static uint32_t menu_start_ms = 0;

	if (menu_mode)
	{
		if (menu_start_ms == 0)
			menu_start_ms = Sys_Milliseconds();
		uint32_t current_ms = Sys_Milliseconds();

		float phase = max(0.f, min(1.f, (float)(current_ms - menu_start_ms) / 150.f));
		ubo->tonemap_hdr_clamp_strength = phase; // Clamp color in HDR mode, to ensure menu is legible
		phase = powf(phase, 0.25f);

		bloom_sigma = phase * 0.03f;

		ubo->bloom_intensity = 1.f;
	}
	else
	{
		menu_start_ms = 0;

		ubo->bloom_intensity = bloom_intensity;
		ubo->tonemap_hdr_clamp_strength = 0.f;
	}
}

enum RIResult_e
vkpt_bloom_initialize()
{
	cvar_bloom_enable = Cvar_Get("bloom_enable", "1", 0);
	cvar_bloom_debug = Cvar_Get("bloom_debug", "0", 0);
	cvar_bloom_sigma = Cvar_Get("bloom_sigma", "0.037", 0); // relative to screen height
	cvar_bloom_intensity = Cvar_Get("bloom_intensity", "0.002", 0);
	cvar_bloom_sigma_water = Cvar_Get("bloom_sigma_water", "0.037", 0);
	cvar_bloom_intensity_water = Cvar_Get("bloom_intensity_water", "0.2", 0);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_bloom_create_pipelines()
{
	for (int i = 0; i < BLOOM_NUM_PASSES; i++)
		vkpt_pass_load(&passes[i], pass_entries[i]);
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_bloom_destroy_pipelines()
{
	for (int i = 0; i < BLOOM_NUM_PASSES; i++)
		vkpt_pass_unload(&passes[i]);
	return RI_SUCCESS;
}

static void bloom_debug_show_image(struct RICmd *cmd_buf, int vis_img)
{
	struct RITexture *src = &qvk.frame_images[vis_img];
	struct RITexture *dst = &qvk.frame_images[VKPT_IMG_TAA_OUTPUT];
	const struct RIImageBlitDesc blit = {
		.srcWidth = IMG_WIDTH_TAA / 4, .srcHeight = IMG_HEIGHT_TAA / 4,
		.dstWidth = IMG_WIDTH_TAA, .dstHeight = IMG_HEIGHT_TAA,
		.filter = RI_BLIT_FILTER_LINEAR,
	};

	const struct RITextureBarrier before[] = {
		ri_texture_barrier(src, RI_RESOURCE_STATE_GENERAL, RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE, RI_STAGE_BLIT),
		ri_texture_barrier(dst, RI_RESOURCE_STATE_GENERAL, RI_RESOURCE_STATE_COPY_DST, RI_STAGE_COMPUTE, RI_STAGE_BLIT),
	};
	const struct RITextureBarrier after[] = {
		ri_texture_barrier(src, RI_RESOURCE_STATE_COPY_SRC, RI_RESOURCE_STATE_GENERAL, RI_STAGE_BLIT, RI_STAGE_COMPUTE),
		ri_texture_barrier(dst, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_GENERAL, RI_STAGE_BLIT, RI_STAGE_COMPUTE),
	};

	ri_cmd_texture_barriers(cmd_buf, LENGTH(before), before);
	ri_cmd_blit_image(cmd_buf, vkpt_ri_device(), src, dst, &blit);
	ri_cmd_texture_barriers(cmd_buf, LENGTH(after), after);
}

enum RIResult_e
vkpt_bloom_record_cmd_buffer(struct RICmd *cmd_buf)
{
	const vkpt_extent_t extent = qvk.extent_taa_output;
	const uint32_t quarter_x = (extent.width / 4 + 15) / 16;
	const uint32_t quarter_y = (extent.height / 4 + 15) / 16;

	compute_push_constants();

	vkpt_compute_barrier(cmd_buf);

	// TAA_OUTPUT -> BLOOM_VBLUR
	vkpt_pass_bind(&passes[DOWNSCALE], cmd_buf, NULL, 0);
	vkpt_pass_dispatch(cmd_buf, quarter_x, quarter_y, 1);

	if(cvar_bloom_debug->integer == 1)
	{
		bloom_debug_show_image(cmd_buf, VKPT_IMG_BLOOM_VBLUR);
		return RI_SUCCESS;
	}

	// apply horizontal blur from BLOOM_VBLUR -> BLOOM_HBLUR
	vkpt_pass_bind(&passes[BLUR], cmd_buf, NULL, 0);
	vkpt_pass_push_constants(&passes[BLUR], cmd_buf, &push_constants_hblur, sizeof(push_constants_hblur));
	vkpt_pass_dispatch(cmd_buf, quarter_x, quarter_y, 1);

	if(cvar_bloom_debug->integer == 2)
	{
		bloom_debug_show_image(cmd_buf, VKPT_IMG_BLOOM_HBLUR);
		return RI_SUCCESS;
	}

	// vertical blur from BLOOM_HBLUR -> BLOOM_VBLUR
	vkpt_pass_push_constants(&passes[BLUR], cmd_buf, &push_constants_vblur, sizeof(push_constants_vblur));
	vkpt_pass_dispatch(cmd_buf, quarter_x, quarter_y, 1);

	if(cvar_bloom_debug->integer == 3)
	{
		bloom_debug_show_image(cmd_buf, VKPT_IMG_BLOOM_VBLUR);
		return RI_SUCCESS;
	}

	// composite bloom into TAA_OUTPUT
	vkpt_pass_bind(&passes[COMPOSITE], cmd_buf, NULL, 0);
	vkpt_pass_dispatch(cmd_buf, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);

	return RI_SUCCESS;
}
