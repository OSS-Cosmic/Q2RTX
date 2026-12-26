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
#include "refresh/refresh.h"
#include "client/client.h"
#include "refresh/images.h"

#include <assert.h>

#include "vkpt.h"
#include "ri_program_helpers.h"
#include "shader/global_textures.h"
#include "slang/Q2SceneBindings.h"

#define TEXNUM_WHITE (~0)
#define MAX_STRETCH_PICS (1<<14)

static drawStatic_t draw = {
	.scale = 1.0f,
	.alpha_scale = 1.0f
};

static int num_stretch_pics = 0;
typedef struct {
	float x, y, w,   h;
	float s, t, w_s, h_t;
	uint32_t color, tex_handle;
} StretchPic_t;

// The push constants of slang/StretchPic.slang and slang/FinalBlit.slang.
// Not using the global UBO because it's only filled when a world is drawn, but here we need it all the time
typedef struct {
	uint32_t is_hdr;
	float hdr_color_scale;
	float tm_hdr_saturation_scale;
} StretchPicPushConstants_t;

typedef struct {
	vec2_t input_dimensions;
	vec2_t image_dimensions;
	uint32_t filtered;
	uint32_t warped;
	float time;
	float ui_color_scale;
} FinalBlitPushConstants_t;

static clipRect_t clip_rect;
static bool clip_enable = false;

static StretchPic_t stretch_pic_queue[MAX_STRETCH_PICS];

static struct RIProgram        program_stretch_pic;
static struct RIProgram        program_final_blit;
static BufferResource_t        buf_stretch_pic_queue[MAX_FRAMES_IN_FLIGHT];

extern cvar_t* cvar_ui_hdr_nits;
extern cvar_t* cvar_tm_hdr_saturation_scale;

vkpt_extent_t
vkpt_draw_get_extent(void)
{
	return qvk.extent_unscaled;
}

static inline void enqueue_stretch_pic(
		float x, float y, float w, float h,
		float s1, float t1, float s2, float t2,
		uint32_t color, int tex_handle)
{
	if (draw.alpha_scale == 0.f)
		return;

	if(num_stretch_pics == MAX_STRETCH_PICS) {
		Com_EPrintf("Error: stretch pic queue full!\n");
		assert(0);
		return;
	}
	assert(tex_handle);
	StretchPic_t *sp = stretch_pic_queue + num_stretch_pics++;

	if (clip_enable)
	{
		if (x >= clip_rect.right || x + w <= clip_rect.left || y >= clip_rect.bottom || y + h <= clip_rect.top)
			return;

		if (x < clip_rect.left)
		{
			float dw = clip_rect.left - x;
			s1 += dw / w * (s2 - s1);
			w -= dw;
			x = clip_rect.left;

			if (w <= 0) return;
		}

		if (x + w > clip_rect.right)
		{
			float dw = (x + w) - clip_rect.right;
			s2 -= dw / w * (s2 - s1);
			w -= dw;

			if (w <= 0) return;
		}

		if (y < clip_rect.top)
		{
			float dh = clip_rect.top - y;
			t1 += dh / h * (t2 - t1);
			h -= dh;
			y = clip_rect.top;

			if (h <= 0) return;
		}

		if (y + h > clip_rect.bottom)
		{
			float dh = (y + h) - clip_rect.bottom;
			t2 -= dh / h * (t2 - t1);
			h -= dh;

			if (h <= 0) return;
		}
	}

	float width = r_config.width * draw.scale;
	float height = r_config.height * draw.scale;

	x = 2.0f * x / width - 1.0f;
	y = 2.0f * y / height - 1.0f;

	w = 2.0f * w / width;
	h = 2.0f * h / height;

	sp->x = x;
	sp->y = y;
	sp->w = w;
	sp->h = h;

	sp->s   = s1;
	sp->t   = t1;
	sp->w_s = s2 - s1;
	sp->h_t = t2 - t1;

	if (draw.alpha_scale < 1.f)
	{
		float alpha = (color >> 24) & 0xff;
		alpha *= draw.alpha_scale;
		alpha = max(0.f, min(255.f, alpha));
		color = (color & 0xffffff) | ((int)(alpha) << 24);
	}

	sp->color = color;
	sp->tex_handle = tex_handle;
	if(tex_handle >= 0 && tex_handle < MAX_RIMAGES
	&& !r_images[tex_handle].registration_sequence) {
		sp->tex_handle = TEXNUM_WHITE;
	}
}

enum RIResult_e
vkpt_draw_initialize()
{
	num_stretch_pics = 0;
	LOG_FUNC();
	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		RI_CHECK(buffer_create(buf_stretch_pic_queue + i, sizeof(StretchPic_t) * MAX_STRETCH_PICS, 
			VKPT_BUFFER_USAGE_STORAGE, RI_MEMORY_HOST_UPLOAD));
		buffer_attach_name(buf_stretch_pic_queue + i, va("stretch pic queue %d", i));
	}
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_draw_destroy()
{
	LOG_FUNC();
	for(int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		buffer_destroy(buf_stretch_pic_queue + i);
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_draw_destroy_pipelines()
{
	LOG_FUNC();
	ri_program_dispose(&program_stretch_pic, vkpt_ri_device());
	ri_program_dispose(&program_final_blit, vkpt_ri_device());
	memset(&program_stretch_pic, 0, sizeof(program_stretch_pic));
	memset(&program_final_blit, 0, sizeof(program_final_blit));
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_draw_create_pipelines()
{
	LOG_FUNC();
	const struct RIBindlessLayout scene = vkpt_textures_bindless_layout();
	ri_load_slang_graphics(vkpt_ri_device(), &program_stretch_pic, "stretchPicVs", "stretchPicFs",
		"stretchPicVs", "stretchPicFs", &scene, 1);
	ri_load_slang_graphics(vkpt_ri_device(), &program_final_blit, "finalBlitVs", "finalBlitFs",
		"finalBlitVs", "finalBlitFs", NULL, 0);
	return RI_SUCCESS;
}

/* A strip drawn over the swapchain image, without vertex buffers or depth. */
static struct RIGraphicsPipelineDesc
get_pipeline_desc(bool blend)
{
	struct RIGraphicsPipelineDesc desc = ri_graphics_pipeline_desc_default();
	desc.topology = RI_TOPOLOGY_TRIANGLE_STRIP;
	desc.raster.cullMode = RI_CULL_MODE_NONE;
	desc.depthStencil.depthTest = false;
	desc.depthStencil.depthWrite = false;
	desc.blendCount = 1;
	desc.blend[0] = ri_blend_attachment_desc_default();
	if (blend) {
		desc.blend[0].blendEnable = true;
		desc.blend[0].srcColor = desc.blend[0].srcAlpha = RI_BLEND_SRC_ALPHA;
		desc.blend[0].dstColor = desc.blend[0].dstAlpha = RI_BLEND_ONE_MINUS_SRC_ALPHA;
		desc.blend[0].colorOp = desc.blend[0].alphaOp = RI_BLEND_OP_ADD;
	}
	desc.renderTarget.colorCount = 1;
	desc.renderTarget.colorFormats[0] = qvk.swapchain->format;
	return desc;
}

enum RIResult_e
vkpt_draw_clear_stretch_pics()
{
	num_stretch_pics = 0;
	return RI_SUCCESS;
}

// This and vkpt_final_blit record into the rendering scope that R_EndFrame opens
// on the swapchain image.
void
vkpt_draw_submit_stretch_pics(struct RICmd *cmd_buf)
{
	if (num_stretch_pics == 0)
		return;

	struct RIDevice *dev = vkpt_ri_device();

	BufferResource_t *buf_spq = buf_stretch_pic_queue + qvk.current_frame_index;
	memcpy(buffer_map(buf_spq), stretch_pic_queue, sizeof(StretchPic_t) * num_stretch_pics);
	buffer_unmap(buf_spq);

	const StretchPicPushConstants_t push_constants = {
		.is_hdr = qvk.surf_is_hdr,
		.hdr_color_scale = cvar_ui_hdr_nits->value * 0.0125,
		.tm_hdr_saturation_scale = cvar_tm_hdr_saturation_scale->value,
	};
	const struct RIProgramDescriptorBinding binding = ri_program_binding("gStretchPics",
		ri_descriptor_storage_buffer(dev, &buf_spq->ri, 0, buf_spq->size, sizeof(StretchPic_t), false, true));
	const struct RIGraphicsPipelineDesc pipeline = get_pipeline_desc(true);

	ri_program_bind_pipeline(&program_stretch_pic, dev, cmd_buf, 0, "stretch pic", &pipeline);
	ri_program_bind_bindless_descriptor_set(&program_stretch_pic, cmd_buf, vkpt_textures_bindless_set(), 0,
		RI_BIND_POINT_GRAPHICS);
	ri_program_bind_descriptors(&program_stretch_pic, dev, cmd_buf, (uint32_t)qvk.frame_counter, &binding, 1,
		RI_BIND_POINT_GRAPHICS);
	ri_cmd_set_push_constants(cmd_buf, dev, &program_stretch_pic, 0, sizeof(push_constants), &push_constants);
	ri_cmd_draw(cmd_buf, dev, 4, num_stretch_pics, 0, 0);

	num_stretch_pics = 0;
}

void
vkpt_final_blit(struct RICmd *cmd_buf, unsigned int image_index, vkpt_extent_t extent, bool filtered, bool warped)
{
	struct RIDevice *dev = vkpt_ri_device();

	struct RITextureView *debug_lines_view = vpkt_debugdraw_imageview();
	if (!debug_lines_view)
		debug_lines_view = &qvk.frame_views[VKPT_IMG_CLEAR];

	const FinalBlitPushConstants_t push_constants = {
		.input_dimensions = { extent.width, extent.height },
		.image_dimensions = { IMG_WIDTH_TAA, IMG_HEIGHT_TAA },
		.filtered = filtered,
		.warped = warped,
		.time = vkpt_refdef.uniform_buffer.time,
		.ui_color_scale = vkpt_refdef.uniform_buffer.ui_color_scale,
	};
	const struct RIProgramDescriptorBinding bindings[] = {
		ri_program_binding("gBlitInput", ri_descriptor_sampled_image(dev, &qvk.frame_views[image_index], RI_RESOURCE_STATE_GENERAL)),
		ri_program_binding("gBlitDebugLines", ri_descriptor_sampled_image(dev, debug_lines_view, RI_RESOURCE_STATE_GENERAL)),
		ri_program_binding("gBlitSampler", ri_descriptor_sampler(dev, vkpt_textures_sampler(Q2_SAMPLER_LINEAR_REPEAT))),
		ri_program_binding("gBlitLinesSampler", ri_descriptor_sampler(dev, vkpt_textures_sampler(Q2_SAMPLER_NEAREST))),
	};
	const struct RIGraphicsPipelineDesc pipeline = get_pipeline_desc(false);

	ri_program_bind_pipeline(&program_final_blit, dev, cmd_buf, 0, "final blit", &pipeline);
	ri_program_bind_descriptors(&program_final_blit, dev, cmd_buf, (uint32_t)qvk.frame_counter, bindings,
		LENGTH(bindings), RI_BIND_POINT_GRAPHICS);
	ri_cmd_set_push_constants(cmd_buf, dev, &program_final_blit, 0, sizeof(push_constants), &push_constants);
	ri_cmd_draw(cmd_buf, dev, 4, 1, 0, 0);
}

void R_SetClipRect_RTX(const clipRect_t *clip) 
{ 
	if (clip)
	{
		clip_enable = true;
		clip_rect = *clip;
	}
	else
	{
		clip_enable = false;
	}
}

void
R_ClearColor_RTX(void)
{
	draw.colors[0].u32 = U32_WHITE;
	draw.colors[1].u32 = U32_WHITE;
}

void
R_SetAlpha_RTX(float alpha)
{
    alpha = powf(fabsf(alpha), 0.4545f); // un-sRGB the alpha
	draw.colors[0].u8[3] = draw.colors[1].u8[3] = alpha * 255;
}

void
R_SetAlphaScale_RTX(float alpha)
{
	draw.alpha_scale = alpha;
}

void
R_SetColor_RTX(uint32_t color)
{
	draw.colors[0].u32   = color;
	draw.colors[1].u8[3] = draw.colors[0].u8[3];
}

void
R_LightPoint_RTX(const vec3_t origin, vec3_t light)
{
	VectorSet(light, 1, 1, 1);
}

void
R_SetScale_RTX(float scale)
{
	draw.scale = scale;
}

void
R_DrawStretchPic_RTX(int x, int y, int w, int h, qhandle_t pic)
{
	enqueue_stretch_pic(
		x,    y,    w,    h,
		0.0f, 0.0f, 1.0f, 1.0f,
		draw.colors[0].u32, pic);
}

void
R_DrawPic_RTX(int x, int y, qhandle_t pic)
{
	image_t *image = IMG_ForHandle(pic);
	R_DrawStretchPic(x, y, image->width, image->height, pic);
}

void
R_DrawStretchRaw_RTX(int x, int y, int w, int h)
{
	if(!qvk.raw_image)
		return;
	R_DrawStretchPic(x, y, w, h, qvk.raw_image - r_images);
}

void
R_UpdateRawPic_RTX(int pic_w, int pic_h, const uint32_t *pic)
{
	if(qvk.raw_image)
		R_UnregisterImage(qvk.raw_image - r_images);

	size_t raw_size = pic_w * pic_h * 4;
	byte *raw_data = Z_Malloc(raw_size);
	memcpy(raw_data, pic, raw_size);
	static int raw_id;
	qvk.raw_image = r_images + R_RegisterRawImage(va("**raw[%d]**", raw_id++), pic_w, pic_h, raw_data, IT_SPRITE, IF_SRGB);
}

void
R_DiscardRawPic_RTX(void)
{
	if(qvk.raw_image) {
		R_UnregisterImage(qvk.raw_image - r_images);
		qvk.raw_image = NULL;
	}
}

void R_DrawKeepAspectPic_RTX(int x, int y, int w, int h, qhandle_t pic)
{
    image_t *image = IMG_ForHandle(pic);

    if (image->flags & IF_SCRAP) {
        R_DrawStretchPic_RTX(x, y, w, h, pic);
        return;
    }

    float scale_w = w;
    float scale_h = h * image->aspect;
    float scale = max(scale_w, scale_h);

    float s = (1.0f - scale_w / scale) * 0.5f;
    float t = (1.0f - scale_h / scale) * 0.5f;

    enqueue_stretch_pic(x, y, w, h, s, t, 1.0f - s, 1.0f - t, draw.colors[0].u32, pic);
}

#define DIV64 (1.0f / 64.0f)

void
R_TileClear_RTX(int x, int y, int w, int h, qhandle_t pic)
{
	enqueue_stretch_pic(x, y, w, h,
		x * DIV64, y * DIV64, (x + w) * DIV64, (y + h) * DIV64,
		U32_WHITE, pic);
}

void
R_DrawFill8_RTX(int x, int y, int w, int h, int c)
{
	if(!w || !h)
		return;
	enqueue_stretch_pic(x, y, w, h, 0.0f, 0.0f, 1.0f, 1.0f,
		d_8to24table[c & 0xff], TEXNUM_WHITE);
}

void
R_DrawFill32_RTX(int x, int y, int w, int h, uint32_t color)
{
	if(!w || !h)
		return;
	enqueue_stretch_pic(x, y, w, h, 0.0f, 0.0f, 1.0f, 1.0f,
		color, TEXNUM_WHITE);
}

static inline void
draw_char(int x, int y, int flags, int c, qhandle_t font)
{
	if ((c & 127) == 32) {
		return;
	}

	if (flags & UI_ALTCOLOR) {
		c |= 0x80;
	}
	if (flags & UI_XORCOLOR) {
		c ^= 0x80;
	}

	float s = (c & 15) * 0.0625f;
	float t = (c >> 4) * 0.0625f;

	float eps = 1e-5f; /* fixes some ugly artifacts */

	enqueue_stretch_pic(x, y, CHAR_WIDTH, CHAR_HEIGHT,
		s + eps, t + eps, s + 0.0625f - eps, t + 0.0625f - eps,
		draw.colors[c >> 7].u32, font);
}

void
R_DrawChar_RTX(int x, int y, int flags, int c, qhandle_t font)
{
	draw_char(x, y, flags, c & 255, font);
}

int
R_DrawString_RTX(int x, int y, int flags, size_t maxlen, const char *s, qhandle_t font)
{
	while(maxlen-- && *s) {
		byte c = *s++;
		draw_char(x, y, flags, c, font);
		x += CHAR_WIDTH;
	}

	return x;
}

// vim: shiftwidth=4 noexpandtab tabstop=4 cindent
