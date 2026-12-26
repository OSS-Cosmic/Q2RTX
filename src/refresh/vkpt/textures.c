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
#include "vk_util.h"
#include "refresh/images.h"
#include "ri_device.h"
#include "ri_program_helpers.h"
#include "ri_vk.h"
#include "slang/Q2SceneBindings.h"

#include <assert.h>

#include "color.h"
#include "material.h"
#include "../stb/stb_image.h"
#include "../stb/stb_image_resize2.h"
#include "../stb/stb_image_write.h"

#define MAX_RBUFFERS 16

// A material texture. The views are empty when the texture is.
typedef struct {
	struct RITexture     texture;
	struct RITextureView view;
	struct RITextureView view_mip0; // storage view, only of normal maps
} gpu_texture_t;

typedef struct UnusedResources
{
	gpu_texture_t    textures[MAX_RIMAGES];
	uint32_t         texture_num;
	BufferResource_t buffers[MAX_RBUFFERS];
	uint32_t         buffer_num;
} UnusedResources;

#define DESTROY_LATENCY (MAX_FRAMES_IN_FLIGHT * 4)

typedef struct TextureSystem
{
	UnusedResources unused_resources[DESTROY_LATENCY];
} TextureSystem;

static TextureSystem texture_system = { 0 };

static gpu_texture_t tex_images[MAX_RIMAGES];
static gpu_texture_t tex_blue_noise;
static gpu_texture_t tex_envmap;
static gpu_texture_t tex_invalid; // stands in for every texture that is not there

static struct RISampler samplers[Q2_NUM_SAMPLERS]; // by Q2_SAMPLER_*

// The scene's descriptors, gBindless in slang/Q2Scene.slang. There is one set per
// frame in flight: a set is only written while its frame is not on the GPU. As
// there are two of them, each also always sees the same half of the _A/_B images.
typedef char compile_time_check_two_sets[(MAX_FRAMES_IN_FLIGHT == 2) * 2 - 1];
static struct RIBindlessDescriptorSet bindless_sets[MAX_FRAMES_IN_FLIGHT];
static bool bindless_sets_created;
static BufferResource_t buf_texture_samplers[MAX_FRAMES_IN_FLIGHT]; // Q2_SAMPLER_* of each texture


// Normalizes normal maps when they are uploaded
static struct RIProgram normalize_program;

static int image_loading_dirty_flag = 0;
static uint8_t descriptor_set_dirty_flags[MAX_FRAMES_IN_FLIGHT] = { 0 }; // initialized in vkpt_textures_initialize

static const float megabyte = 1048576.0f;

extern cvar_t* cvar_pt_nearest;
extern cvar_t* cvar_pt_bilerp_chars;
extern cvar_t* cvar_pt_bilerp_pics;

void vkpt_textures_prefetch()
{
    char * buffer = NULL;
    char const * filename = "prefetch.txt";
    FS_LoadFile(filename, (void**)&buffer);
    if (buffer == NULL)
    {
        Com_EPrintf("Can't load '%s'\n", filename);
        return;
    }

    char const * ptr = buffer;
	char linebuf[MAX_QPATH];
	while (sgets(linebuf, sizeof(linebuf), &ptr))
	{
		char* line = strtok(linebuf, " \t\r\n");
		if (!line)
			continue;

		MAT_Find(line, IT_SKIN, IF_PERMANENT);
	}
    // Com_Printf("Loaded '%s'\n", filename);
    FS_FreeFile(buffer);
}

void vkpt_invalidate_texture_descriptors()
{
	for (int index = 0; index < MAX_FRAMES_IN_FLIGHT; index++)
		descriptor_set_dirty_flags[index] = 1;
}

struct RIBindlessDescriptorSet *vkpt_textures_bindless_set(void)
{
	return &bindless_sets[qvk.frame_counter % MAX_FRAMES_IN_FLIGHT];
}

struct RIBindlessLayout vkpt_textures_bindless_layout(void)
{
	return ri_bindless_descriptor_set_layout(&bindless_sets[0]);
}

void vkpt_textures_write_bindless(uint32_t binding, uint32_t element, struct RIDescriptor descriptor)
{
	assert(bindless_sets_created);
	const struct RIBindlessWriteBinding write = { binding, element, descriptor };
	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		ri_bindless_descriptor_set_write_descriptors(&bindless_sets[i], vkpt_ri_device(), &write, 1, NULL);
}

static void destroy_gpu_texture(gpu_texture_t *texture)
{
	struct RIDevice *dev = vkpt_ri_device();
	ri_texture_view_dispose(&texture->view, dev);
	ri_texture_view_dispose(&texture->view_mip0, dev);
	ri_texture_dispose(&texture->texture, dev);
	memset(texture, 0, sizeof(*texture));
}

static void textures_destroy_unused_set(uint32_t set_index)
{
	UnusedResources* unused_resources = texture_system.unused_resources + set_index;

	for (uint32_t i = 0; i < unused_resources->texture_num; i++)
		destroy_gpu_texture(&unused_resources->textures[i]);
	unused_resources->texture_num = 0;

	for (uint32_t i = 0; i < unused_resources->buffer_num; i++)
		buffer_destroy(&unused_resources->buffers[i]);
	unused_resources->buffer_num = 0;
}

void vkpt_textures_destroy_unused()
{
	textures_destroy_unused_set((qvk.frame_counter) % DESTROY_LATENCY);
}

// Schedules a material texture for destruction once no frame uses it any more.
static void retire_texture(uint32_t index)
{
	if (ri_texture_is_empty(&tex_images[index].texture))
		return;

	const uint32_t frame_index = (qvk.frame_counter + MAX_FRAMES_IN_FLIGHT + 1) % DESTROY_LATENCY;
	UnusedResources* unused_resources = texture_system.unused_resources + frame_index;

	if (unused_resources->texture_num == MAX_RIMAGES)
	{
		vkpt_ri_wait_idle();
		textures_destroy_unused_set(frame_index);
	}

	unused_resources->textures[unused_resources->texture_num++] = tex_images[index];
	memset(&tex_images[index], 0, sizeof(tex_images[index]));

	vkpt_invalidate_texture_descriptors();
}

/* Creates a texture that is uploaded once and then sampled, with a view of all of it. */
static bool
create_sampled_texture(struct RITexture *texture, struct RITextureView *texture_view,
	const struct RITextureDesc *desc, enum RITextureViewType_e view_type, const char *name)
{
	struct RIDevice *dev = vkpt_ri_device();

	*texture = ri_texture_create(dev, desc, 0);
	if (ri_texture_is_empty(texture))
		return false;
	ri_texture_set_debug_object_name(texture, dev, name);

	const struct RITextureViewDesc view = {
		.viewType = view_type,
		.format   = desc->format,
		.mipNum   = max(desc->mipNum, 1),
		.layerNum = max(desc->layerNum, 1),
	};
	*texture_view = ri_texture_view_create(dev, texture, &view, 0);
	return !ri_texture_view_is_empty(texture_view);
}

/* Fills every layer of `texture` from a tightly packed host copy, and waits for it. */
static void
upload_layers(struct RITexture *texture, uint32_t width, uint32_t height, uint32_t depth, uint32_t layers,
	uint32_t bytes_per_pixel, BufferResource_t *staging)
{
	struct RIDevice *dev = vkpt_ri_device();
	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(texture,
		RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST, 0, 0));
	for (uint32_t layer = 0; layer < layers; layer++)
	{
		const struct RIBufferTextureCopyDesc copy = {
			.bufferOffset = (RIDeviceSize)width * height * depth * bytes_per_pixel * layer,
			.bufferRowLength = width, .bufferImageHeight = height,
			.bytesPerRow = width * bytes_per_pixel, .bytesPerImage = width * height * bytes_per_pixel,
			.arrayLayer = layer,
			.width = width, .height = height, .depth = depth,
		};
		ri_cmd_copy_buffer_to_texture(cmd_buf, dev, &staging->ri, texture, &copy);
	}
	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(texture,
		RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_SHADER_RESOURCE, 0, 0));

	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);
	ri_queue_wait_idle(qvk.queue_graphics, dev);
}

enum RIResult_e vkpt_create_sampled_image(vkpt_lazy_image_t *image, const struct RITextureDesc *desc,
	enum RITextureViewType_e view_type, uint32_t bytes_per_pixel, const void *data, const char *name)
{
	const uint32_t depth = max(desc->depth, 1), layers = max(desc->layerNum, 1);
	const size_t size = (size_t)desc->width * desc->height * depth * layers * bytes_per_pixel;

	if (!create_sampled_texture(&image->texture, &image->view, desc, view_type, name))
		return RI_FAIL;

	BufferResource_t staging;
	RI_CHECK(buffer_create(&staging, size, RI_BUFFER_USAGE_TRANSFER_SRC, RI_MEMORY_HOST_UPLOAD));
	memcpy(buffer_map(&staging), data, size);
	buffer_unmap(&staging);
	upload_layers(&image->texture, desc->width, desc->height, depth, layers, bytes_per_pixel, &staging);
	buffer_destroy(&staging);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_textures_upload_envmap(int w, int h, byte *data)
{
	struct RIDevice *dev = vkpt_ri_device();
	const int num_images = 6;
	const size_t size = (size_t)w * h * 4 * num_images;

	vkpt_ri_wait_idle();
	destroy_gpu_texture(&tex_envmap);

	const struct RITextureDesc desc = {
		.type = RI_TEXTURE_2D, .format = RI_FORMAT_RGBA8_UNORM,
		.width = w, .height = h, .depth = 1, .mipNum = 1, .layerNum = num_images,
		.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_DST,
		.flags = RI_TEXTURE_FLAG_CUBE_COMPATIBLE,
	};
	if (!create_sampled_texture(&tex_envmap.texture, &tex_envmap.view, &desc, RI_VIEWTYPE_SHADER_RESOURCE_CUBE, "envmap"))
		return RI_FAIL;

	BufferResource_t staging;
	RI_CHECK(buffer_create(&staging, size, RI_BUFFER_USAGE_TRANSFER_SRC, RI_MEMORY_HOST_UPLOAD));
	memcpy(buffer_map(&staging), data, size);
	buffer_unmap(&staging);
	upload_layers(&tex_envmap.texture, w, h, 1, num_images, 4, &staging);
	buffer_destroy(&staging);

	vkpt_textures_write_bindless(Q2_BLOCK_ENVMAP, 0,
		ri_descriptor_sampled_image(dev, &tex_envmap.view, RI_RESOURCE_STATE_SHADER_RESOURCE));

	return RI_SUCCESS;
}

/* The blue noise textures as an array of single-channel layers. False when a file is missing. */
static bool
read_blue_noise(uint16_t *layers)
{
	const size_t img_size = BLUE_NOISE_RES * BLUE_NOISE_RES;

	for (int i = 0; i < NUM_BLUE_NOISE_TEX / 4; i++) {
		int w = 0, h = 0, n;
		char name[MAX_QPATH];
		byte* filedata = NULL;
		uint16_t *data = NULL;

		Q_snprintf(name, sizeof(name), "blue_noise/%d_%d/HDR_RGBA_%04d.png", BLUE_NOISE_RES, BLUE_NOISE_RES, i);
		int filelen = FS_LoadFile(name, (void**)&filedata);
		if (filedata) {
			data = stbi_load_16_from_memory(filedata, filelen, &w, &h, &n, 4);
			Z_Free(filedata);
		}
		if (!data || w != BLUE_NOISE_RES || h != BLUE_NOISE_RES) {
			Com_WPrintf("Could not load the blue noise texture %s\n", name);
			stbi_image_free(data);
			return false;
		}

		/* loaded images are RGBA, want to upload as texture array though */
		for (int k = 0; k < 4; k++)
			for (size_t j = 0; j < img_size; j++)
				layers[(i * 4 + k) * img_size + j] = data[j * 4 + k];

		stbi_image_free(data);
	}
	return true;
}

static enum RIResult_e
load_blue_noise(void)
{
	const size_t num_texels = (size_t)BLUE_NOISE_RES * BLUE_NOISE_RES * NUM_BLUE_NOISE_TEX;

	BufferResource_t staging;
	RI_CHECK(buffer_create(&staging, num_texels * sizeof(uint16_t), RI_BUFFER_USAGE_TRANSFER_SRC,
		RI_MEMORY_HOST_UPLOAD));

	uint16_t *layers = buffer_map(&staging);
	if (!read_blue_noise(layers)) {
		/* The renderer works with any noise, it only looks worse. */
		Com_WPrintf("Using white noise instead: the image will be noisier. "
			"Install blue_noise.pkz from the Q2RTX release into baseq2.\n");
		uint32_t state = 0x9e3779b9u;
		for (size_t i = 0; i < num_texels; i++) {
			state ^= state << 13;
			state ^= state >> 17;
			state ^= state << 5;
			layers[i] = (uint16_t)(state >> 16);
		}
	}
	buffer_unmap(&staging);

	const struct RITextureDesc desc = {
		.type = RI_TEXTURE_2D, .format = RI_FORMAT_R16_UNORM,
		.width = BLUE_NOISE_RES, .height = BLUE_NOISE_RES, .depth = 1,
		.mipNum = 1, .layerNum = NUM_BLUE_NOISE_TEX,
		.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_DST,
	};
	const bool created = create_sampled_texture(&tex_blue_noise.texture, &tex_blue_noise.view, &desc,
		RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY, "blue noise");
	if (created)
		upload_layers(&tex_blue_noise.texture, BLUE_NOISE_RES, BLUE_NOISE_RES, 1, NUM_BLUE_NOISE_TEX, sizeof(uint16_t), &staging);
	buffer_destroy(&staging);
	if (!created)
		return RI_FAIL;

	vkpt_textures_write_bindless(Q2_BLOCK_BLUE_NOISE, 0,
		ri_descriptor_sampled_image(vkpt_ri_device(), &tex_blue_noise.view, RI_RESOURCE_STATE_SHADER_RESOURCE));

	return RI_SUCCESS;
}

static int
get_num_miplevels(int w, int h)
{
	return 1 + log2(max(w, h));
}


/*
================
IMG_Load
================
*/

struct filterscratch_s
{
	int num_comps;
	int pad_left, pad_right;
	float *ptr;
};

static void filterscratch_init(struct filterscratch_s* scratch, unsigned kernel_size, int stripe_size, int num_comps)
{
	scratch->num_comps = num_comps;
	scratch->pad_left = kernel_size / 2;
	scratch->pad_right = kernel_size - scratch->pad_left - 1;
	int num_scratch_pixels = scratch->pad_left + stripe_size + scratch->pad_right;
	scratch->ptr = Z_Malloc(num_scratch_pixels * num_comps * sizeof(float));
}

static void filterscratch_free(struct filterscratch_s* scratch)
{
	Z_Free(scratch->ptr);
}

static void filterscratch_fill_from_float_image(struct filterscratch_s *scratch, float *current_stripe, int stripe_size, int element_stride)
{
	const int num_comps = scratch->num_comps;
	int src = -scratch->pad_left;
	float *dest_ptr = scratch->ptr;
	if ((stripe_size >= scratch->pad_left) && (stripe_size >= scratch->pad_right))
	{
		for (; src < 0; src++)
		{
			const float *src_data = current_stripe + (src + stripe_size) * element_stride * num_comps;
			memcpy(dest_ptr, src_data, num_comps * sizeof(float));
			dest_ptr += num_comps;
		}
		for (; src < stripe_size; src++)
		{
			const float *src_data = current_stripe + src * element_stride * num_comps;
			memcpy(dest_ptr, src_data, num_comps * sizeof(float));
			dest_ptr += num_comps;
		}
		for (; src < stripe_size + scratch->pad_right; src++)
		{
			const float *src_data = current_stripe + (src - stripe_size) * element_stride * num_comps;
			memcpy(dest_ptr, src_data, num_comps * sizeof(float));
			dest_ptr += num_comps;
		}
	}
	else
	{
		// The (probably) rarer case - filter kernel is larger than image
		while(src < 0)
			src += stripe_size;
		for (int i = 0; i < scratch->pad_left + stripe_size + scratch->pad_right; i++)
		{
			const float *src_data = current_stripe + src * element_stride * num_comps;
			memcpy(dest_ptr, src_data, num_comps * sizeof(float));
			dest_ptr += scratch->num_comps;
			src = (src + 1) % stripe_size;
		}
	}
}

/* Apply a (separable) filter along one dimension of an image.
 * Whether this is done along the X or Y dimension depends on the "stripe size"
 * and "stripe stride" options. See filter_image() for how to use it practically. */
static void filter_one_dimension_float(float* pixels, int num_comps,
									   const float kernel[], unsigned kernel_size,
									   int stripe_size, int num_stripes,
									   int stripe_stride, int element_stride)
{
	struct filterscratch_s scratch;
	filterscratch_init(&scratch, kernel_size, stripe_size, num_comps);
	float *current_stripe = pixels;
	float* values = alloca(num_comps * sizeof(float));
	for (int s = 0; s < num_stripes; s++)
	{
		// back up image data to scratch buffer
		filterscratch_fill_from_float_image(&scratch, current_stripe, stripe_size, element_stride);
		// filter the stripe
		for (int i = 0; i < stripe_size; i++)
		{
			memset(values, 0, num_comps * sizeof(float));
			for (int j = 0; j < kernel_size; j++)
			{
				float f = kernel[j];
				float *src_p = scratch.ptr + (i + j) * num_comps;
				for (int c = 0; c < num_comps; c++)
				{
					values[c] += f * src_p[c];
				}
			}
			memcpy(current_stripe + i * element_stride * num_comps, values, num_comps * sizeof(float));
		}
		current_stripe += stripe_stride * num_comps;
	}
	filterscratch_free(&scratch);
}

// Apply a (separable) filter to an image.
static void filter_float_image(float* pixels, int num_comps, const float kernel[], unsigned kernel_size, int width, int height)
{
	// Filter horizontally
	filter_one_dimension_float(pixels, num_comps, kernel, kernel_size, width, height, width, 1);
	// Filter vertically
	filter_one_dimension_float(pixels, num_comps, kernel, kernel_size, height, width, 1, width);
}

struct bilerp_s
{
	int current_output_row;
	float *current_input_data;
	float *next_input_data;
	float *output_data;
};

static void bilerp_init(struct bilerp_s* bilerp, int input_w)
{
	bilerp->current_output_row = -1;
	bilerp->current_input_data = IMG_AllocPixels(input_w * sizeof(float) * 3);
	bilerp->next_input_data = IMG_AllocPixels(input_w * sizeof(float) * 3);
	bilerp->output_data = IMG_AllocPixels(input_w * 2 * sizeof(float) * 3);
}

static void bilerp_free(struct bilerp_s* bilerp)
{
	Z_Free(bilerp->current_input_data);
	Z_Free(bilerp->next_input_data);
	Z_Free(bilerp->output_data);
}

static inline void _bilerp_get_next_output_line(struct bilerp_s *bilerp, const float** output_line, const float* next_input, int input_w)
{
	if(bilerp->current_output_row == -1) {
		memcpy(bilerp->next_input_data, next_input, input_w * sizeof(float) * 3);
		bilerp->current_output_row = 0;
	}

	if((bilerp->current_output_row & 1) == 0) {
		// Even output line: use input lines
		// Swap next_input_data into current_input_data
		float *tmp = bilerp->next_input_data;
		bilerp->next_input_data = bilerp->current_input_data;
		bilerp->current_input_data = tmp;
	} else {
		// Odd output line: interpolate between input lines
		memcpy(bilerp->next_input_data, next_input, input_w * sizeof(float) * 3);

		float *color_ptr = bilerp->current_input_data;
		float *next_color_ptr = bilerp->next_input_data;
		for (int x = 0; x < input_w; x++) {
			color_ptr[0] = (color_ptr[0] + next_color_ptr[0]) * 0.5f;
			color_ptr[1] = (color_ptr[1] + next_color_ptr[1]) * 0.5f;
			color_ptr[2] = (color_ptr[2] + next_color_ptr[2]) * 0.5f;
			color_ptr += 3;
			next_color_ptr += 3;
		}
	}

	float *out_ptr = bilerp->output_data;
	float color[3];
	const float* color_ptr = bilerp->current_input_data;
	for (int out_x = 0; out_x < input_w * 2 - 1; out_x++) {
		if((out_x & 1) == 0) {
			// Even output row: direct value
			memcpy(color, color_ptr, 3 * sizeof(float));
		} else {
			// Odd output row: interpolate between colors
			color_ptr += 3;
			color[0] = (color[0] + color_ptr[0]) * 0.5f;
			color[1] = (color[1] + color_ptr[1]) * 0.5f;
			color[2] = (color[2] + color_ptr[2]) * 0.5f;
		}
		memcpy(out_ptr, color, 3 * sizeof(float));
		out_ptr += 3;
	}

	// Last row: interpolate between last and first pixel
	color[0] = (color_ptr[0] + bilerp->current_input_data[0]) * 0.5f;
	color[1] = (color_ptr[1] + bilerp->current_input_data[1]) * 0.5f;
	color[2] = (color_ptr[2] + bilerp->current_input_data[2]) * 0.5f;
	memcpy(out_ptr, color, 3 * sizeof(float));

	*output_line = bilerp->output_data;

	bilerp->current_output_row++;
}

static inline void bilerp_get_next_output_line_from_rgb_f32(struct bilerp_s *bilerp, const float** output_line, const float* input_data, int input_w, int input_h)
{
	const float *next_input = NULL;
	if (bilerp->current_output_row == -1) {
		next_input = input_data;
	} else if ((bilerp->current_output_row & 1) != 0) {
		int in_y = (bilerp->current_output_row + 1) >> 1;
		// Wraparound last line
		if(in_y >= input_h)
			in_y = 0;
		next_input = input_data + in_y * input_w * 3;
	}
	_bilerp_get_next_output_line(bilerp, output_line, next_input, input_w);
}

// Fake an emissive texture from a diffuse texture by using pixels brighter than a certain amount
static void apply_fake_emissive_threshold(image_t *image, int bright_threshold_int)
{
	int w = image->upload_width;
	int h = image->upload_height;

	float *bright_mask = IMG_AllocPixels(w * h * sizeof(float));

	/* Extract "bright" pixels by choosing all those that have one component
	   larger than some threshold. */
	byte bright_threshold = Q_clip_uint8(bright_threshold_int);

	float *current_bright_mask = bright_mask;
	byte *src_pixel = image->pix_data;
	float max_src_lum = 0;
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			float src_lum = LUMINANCE(decode_srgb(src_pixel[0]), decode_srgb(src_pixel[1]), decode_srgb(src_pixel[2]));
			byte max_comp = max(src_pixel[0], src_pixel[1]);
			max_comp = max(src_pixel[2], max_comp);
			if (max_comp < bright_threshold) {
				*current_bright_mask = 0;
			} else {
				*current_bright_mask = src_lum;
			}
			if (src_lum > max_src_lum)
				max_src_lum = src_lum;
			current_bright_mask++;
			src_pixel += 4;
		}
	}
	float src_lum_scale = max_src_lum > 0 ? 1.0f / max_src_lum : 1.0f;

	// Blur those "bright" pixels
	const float filter[] = { 0.0093f, 0.028002f, 0.065984f, 0.121703f, 0.175713f, 0.198596f, 0.175713f, 0.121703f, 0.065984f, 0.028002f, 0.0093f };
	filter_float_image(bright_mask, 1, filter, sizeof(filter) / sizeof(filter[0]), w, h);

	// Do a pass to find max luminance of bright_mask...
	current_bright_mask = bright_mask;
	float max_lum = 0;
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			float lum = *current_bright_mask;
			if (lum > max_lum)
				max_lum = lum;

			current_bright_mask++;
		}
	}
	// ...and use it to normalize max luminance to 1
	float lum_scale = max_lum > 0 ? 1.0f / max_lum : 1.0f;

	/* Combine blurred "bright" mask with original image (to retain some colorization).
	   Produce float output for upsampling pass */
	float *final = IMG_AllocPixels(w * h * 3 * sizeof(float));

	float *out_final = final;
	current_bright_mask = bright_mask;
	byte *current_img_pixel = image->pix_data;
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			vec3_t color_img;
			color_img[0] = decode_srgb(current_img_pixel[0]);
			color_img[1] = decode_srgb(current_img_pixel[1]);
			color_img[2] = decode_srgb(current_img_pixel[2]);

			/* The formula for the "emissive" color is objectively weird,
			   but is subjectively suitable for typical "light" textures...
			   It keeps the "light" pixels but avoids bleeding from neighbouring
			   "other" pixels */
			float src_lum = LUMINANCE(color_img[0], color_img[1], color_img[2]);
			/* Normalize source luminance to increase resulting emissive intensity
			 * on textures that are relatively dark */
			src_lum *= src_lum_scale;
			src_lum *= src_lum;
			float scale = *current_bright_mask * src_lum * lum_scale;
			out_final[0] = color_img[0] * scale;
			out_final[1] = color_img[1] * scale;
			out_final[2] = color_img[2] * scale;

			out_final += 3;
			current_bright_mask++;
			current_img_pixel += 4;
		}
	}
	Z_Free(bright_mask);

	// Interpolate final image to 2x size, apply a mild filter, to have it look less blocky
	int width_2x = w * 2;
	int height_2x = h * 2;
	float *final_2x = IMG_AllocPixels(width_2x * height_2x * 3 * sizeof(float));

	struct bilerp_s bilerp_final;
	bilerp_init(&bilerp_final, w);
	float *out_final_2x = final_2x;
	for (int out_y = 0; out_y < height_2x; out_y++) {
		float *img_line;
		bilerp_get_next_output_line_from_rgb_f32(&bilerp_final, (const float**)&img_line, final, w, h);
		memcpy(out_final_2x, img_line, width_2x * 3 * sizeof(float));
		out_final_2x += width_2x * 3;
	}
	bilerp_free(&bilerp_final);
	Z_Free(final);

	const float filter_final[] = { 0.157731f, 0.684538f, 0.157731f };
	filter_float_image(final_2x, 3, filter_final, sizeof(filter_final) / sizeof(filter_final[0]), width_2x, height_2x);

	// Final -> SRGB
	int new_size = width_2x * height_2x * 4;
	Z_Free(image->pix_data);
	image->pix_data = IMG_AllocPixels(new_size);
	image->upload_width = width_2x;
	image->upload_height = height_2x;

	float* current_pixel = final_2x;
	byte *out_pixel = image->pix_data;
	for (int y = 0; y < height_2x; y++) {
		for (int x = 0; x < width_2x; x++) {
			out_pixel[0] = encode_srgb(current_pixel[0]);
			out_pixel[1] = encode_srgb(current_pixel[1]);
			out_pixel[2] = encode_srgb(current_pixel[2]);
			out_pixel[3] = 255;

			current_pixel += 3;
			out_pixel += 4;
		}
	}

	Z_Free(final_2x);
}

image_t *vkpt_fake_emissive_texture(image_t *image, int bright_threshold_int)
{
	if(!image)
		return NULL;

	if((image->upload_width == 1) && (image->upload_height == 1))
	{
		// Not much to do...
		return image;
	}

	// Construct a new name for the fake emissive image
	const char emissive_image_suffix[] = "*E.wal"; // 'fake' extension needed for image lookup logic
	char emissive_image_name[MAX_QPATH];
	Q_strlcpy(emissive_image_name, image->name, sizeof(emissive_image_name));
	size_t pos = strlen(emissive_image_name) - 4;
	if (pos + sizeof(emissive_image_suffix) > sizeof(emissive_image_name))
		pos = sizeof(emissive_image_name) - sizeof(emissive_image_suffix);
	Q_strlcpy(emissive_image_name + pos, emissive_image_suffix, sizeof(emissive_image_name) - pos);

	// See if we previously created a fake emissive texture for the same base texture
	image_t *prev_image = IMG_FindExisting(emissive_image_name, image->type);
	if(prev_image != R_NOTEXTURE)
	{
		prev_image->registration_sequence = registration_sequence;
		return prev_image;
	}

	image_t *new_image = IMG_Clone(image, emissive_image_name);
	if(new_image == R_NOTEXTURE)
		return image;

	new_image->flags |= IF_FAKE_EMISSIVE | (Q_clip_uint8(bright_threshold_int) << IF_FAKE_EMISSIVE_THRESH_SHIFT);
	apply_fake_emissive_threshold(new_image, bright_threshold_int);

	return new_image;
}

void
vkpt_extract_emissive_texture_info(image_t *image)
{
	int w = image->upload_width;
	int h = image->upload_height;

	byte* current_pixel = image->pix_data;
	vec3_t emissive_color;
	VectorClear(emissive_color);

	int min_x = w;
	int max_x = -1;
	int min_y = h;
	int max_y = -1;
	
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			if(current_pixel[0] + current_pixel[1] + current_pixel[2] > 0)
			{
				vec3_t color;
				color[0] = decode_srgb(current_pixel[0]);
				color[1] = decode_srgb(current_pixel[1]);
				color[2] = decode_srgb(current_pixel[2]);

				color[0] = max(0.f, color[0] + EMISSIVE_TRANSFORM_BIAS);
				color[1] = max(0.f, color[1] + EMISSIVE_TRANSFORM_BIAS);
				color[2] = max(0.f, color[2] + EMISSIVE_TRANSFORM_BIAS);

				VectorAdd(emissive_color, color, emissive_color);

				min_x = min(min_x, x);
				min_y = min(min_y, y);
				max_x = max(max_x, x);
				max_y = max(max_y, y);
			}
			
			current_pixel += 4;
		}
	}

	if (min_x <= max_x && min_y <= max_y)
	{
		float normalization = 1.f / (float)((max_x - min_x + 1) * (max_y - min_y + 1));
		VectorScale(emissive_color, normalization, image->light_color);
	}
	else
	{
		VectorSet(image->light_color, 0.f, 0.f, 0.f);
	}

	image->min_light_texcoord[0] = (float)min_x / (float)w;
	image->min_light_texcoord[1] = (float)min_y / (float)h;
	image->max_light_texcoord[0] = (float)(max_x + 1) / (float)w;
	image->max_light_texcoord[1] = (float)(max_y + 1) / (float)h;

	image->entire_texture_emissive = (min_x == 0) && (min_y == 0) && (max_x == w - 1) && (max_y == h - 1);

	image->processing_complete = true;
}

void
IMG_Load_RTX(image_t *image, byte *pic)
{
	image->pix_data = pic;
	image_loading_dirty_flag = 1;
}

void
IMG_Unload_RTX(image_t *image)
{
	if(image->pix_data)
		Z_Free(image->pix_data);
	image->pix_data = NULL;

	retire_texture(image - r_images);
}

void IMG_ReloadAll(void)
{
    int i, reloaded=0;
    image_t * image;

    for (i = 1, image = r_images + 1; i < r_numImages; i++, image++)
    {
        if (!image->registration_sequence)
            continue;

        if (image->type == IT_FONT || image->type == IT_PIC)
            continue;

        // check if image has been updated since previous load

        char const * filepath = image->filepath[0] ? image->filepath : image->name;

        uint64_t last_modifed;
        if (FS_LastModified(filepath, &last_modifed) != Q_ERR_SUCCESS)
        {
            //Com_EPrintf("Could not find '%s' (%s)\n", image->name, image->filepath);
            continue;
        }

        if (last_modifed <= image->last_modified)
            continue; // skip if file has not been modified since last read

        // image has been modified : try loading in new_image
        image_t new_image;
        if (load_img(filepath, &new_image) == Q_ERR_SUCCESS)
        {
            Z_Free(image->pix_data);

            image->pix_data = new_image.pix_data;
            image->width = new_image.width;
            image->height = new_image.width;
            image->upload_width = new_image.upload_width;
            image->upload_height = new_image.upload_height;
            image->processing_complete = false;

            if (strstr(filepath, "_n."))
            {
                image->flags |= IF_NORMAL_MAP;
            }
            if(image->flags & IF_FAKE_EMISSIVE)
            {
                apply_fake_emissive_threshold(image, (image->flags >> IF_FAKE_EMISSIVE_THRESH_SHIFT) & 0xff);
            }

            IMG_Load(image, new_image.pix_data);

            image->last_modified = last_modifed; // reset time stamp because load_img doesn't

            // let go of the GPU texture, so that vkpt_textures_end_registration
            // makes a new one the next time a frame is drawn
            retire_texture(i);
            ++reloaded;
            Com_Printf("Reloaded '%s'\n", image->name);
        }
        //else
        //    Com_EPrintf("Skipped '%s'\n", image->name);
    }
    Com_Printf("Reloaded %d textures\n", reloaded);
}

static bool create_invalid_texture(void)
{
	const struct RITextureDesc desc = {
		.type = RI_TEXTURE_2D, .format = RI_FORMAT_RGBA8_UNORM,
		.width = 1, .height = 1, .depth = 1, .mipNum = 1, .layerNum = 1,
		.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_DST,
	};
	if (!create_sampled_texture(&tex_invalid.texture, &tex_invalid.view, &desc, RI_VIEWTYPE_SHADER_RESOURCE_2D, "invalid texture"))
		return false;

	static const byte magenta[4] = { 255, 0, 255, 255 };
	BufferResource_t staging;
	if (buffer_create(&staging, sizeof(magenta), RI_BUFFER_USAGE_TRANSFER_SRC, RI_MEMORY_HOST_UPLOAD) != RI_SUCCESS)
		return false;
	memcpy(buffer_map(&staging), magenta, sizeof(magenta));
	buffer_unmap(&staging);
	upload_layers(&tex_invalid.texture, 1, 1, 1, 1, 4, &staging);
	buffer_destroy(&staging);
	return true;
}

static bool create_samplers(void)
{
	const struct RISamplerDesc descs[Q2_NUM_SAMPLERS] = {
		[Q2_SAMPLER_LINEAR_REPEAT] = {
			.minFilter = RI_SAMPLER_FILTER_LINEAR, .magFilter = RI_SAMPLER_FILTER_LINEAR,
			.mipFilter = RI_SAMPLER_FILTER_LINEAR, .maxAnisotropy = 16,
		},
		[Q2_SAMPLER_NEAREST] = { .maxLod = 0.25f }, // base level only
		[Q2_SAMPLER_NEAREST_MIPMAP_ANISO] = {
			.minFilter = RI_SAMPLER_FILTER_LINEAR, .magFilter = RI_SAMPLER_FILTER_NEAREST,
			.mipFilter = RI_SAMPLER_FILTER_LINEAR, .maxAnisotropy = 16,
		},
		[Q2_SAMPLER_LINEAR_CLAMP] = { // base level only
			.minFilter = RI_SAMPLER_FILTER_LINEAR, .magFilter = RI_SAMPLER_FILTER_LINEAR,
			.addressU = RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE, .addressV = RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE,
			.addressW = RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE, .maxLod = 0.25f,
		},
	};

	for (int i = 0; i < Q2_NUM_SAMPLERS; i++)
	{
		samplers[i] = ri_sampler_create(vkpt_ri_device(), &descs[i]);
		if (ri_sampler_is_empty(&samplers[i]))
			return false;
	}

	return true;
}

struct RISampler *vkpt_textures_sampler(int which)
{
	return &samplers[which];
}

/* The sets of gBindless, numbered as slang/Q2SceneBindings.h says. */
static enum RIResult_e create_bindless_sets(void)
{
	struct RIDevice *dev = vkpt_ri_device();
	struct RIBindlessRange ranges[Q2_BLOCK_NUM_BINDINGS];

	for (uint32_t i = 0; i < Q2_BLOCK_NUM_BINDINGS; i++)
		ranges[i] = (struct RIBindlessRange) { RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 };
	ranges[Q2_BLOCK_TEXTURES].count = MAX_RIMAGES;
	ranges[Q2_BLOCK_SAMPLERS] = (struct RIBindlessRange) { RI_DESCRIPTOR_TYPE_SAMPLER, Q2_NUM_SAMPLERS };
	ranges[Q2_BLOCK_TEXTURE_SAMPLERS].type = RI_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	ranges[Q2_BLOCK_PRIMITIVES] = (struct RIBindlessRange) { RI_DESCRIPTOR_TYPE_STORAGE_BUFFER, Q2_NUM_PRIMITIVE_BUFFERS };

	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
	{
		ri_bindless_descriptor_set_initialize_ranges(&bindless_sets[i], dev, ranges, LENGTH(ranges));

		const size_t size = MAX_RIMAGES * sizeof(uint32_t);
		RI_CHECK(buffer_create(&buf_texture_samplers[i], size, VKPT_BUFFER_USAGE_STORAGE,
			RI_MEMORY_HOST_UPLOAD));
		buffer_attach_name(&buf_texture_samplers[i], "texture samplers");
		memset(buffer_map(&buf_texture_samplers[i]), 0, size);
		buffer_unmap(&buf_texture_samplers[i]);

		const struct RIBindlessWriteBinding write = { Q2_BLOCK_TEXTURE_SAMPLERS, 0,
			ri_descriptor_storage_buffer(dev, &buf_texture_samplers[i].ri, 0, size, sizeof(uint32_t), false, true) };
		ri_bindless_descriptor_set_write_descriptors(&bindless_sets[i], dev, &write, 1, NULL);
	}

	bindless_sets_created = true;
	for (uint32_t i = 0; i < Q2_NUM_SAMPLERS; i++)
		vkpt_textures_write_bindless(Q2_BLOCK_SAMPLERS, i, ri_descriptor_sampler(dev, &samplers[i]));

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_textures_initialize()
{
	vkpt_invalidate_texture_descriptors();
	memset(&texture_system, 0, sizeof(texture_system));

	if (!create_samplers() || !create_invalid_texture())
		return RI_FAIL;

	RI_CHECK(create_bindless_sets());

	ri_load_slang_compute(vkpt_ri_device(), &normalize_program, "normalizeNormalMap", "normalizeNormalMap", NULL, 0);

	if(load_blue_noise() != RI_SUCCESS)
		return RI_FAIL;

	LOG_FUNC();
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_textures_destroy()
{
	struct RIDevice *dev = vkpt_ri_device();

	for (int i = 0; i < MAX_RIMAGES; i++)
		destroy_gpu_texture(&tex_images[i]);
	for (uint32_t i = 0; i < DESTROY_LATENCY; i++)
		textures_destroy_unused_set(i);

	destroy_gpu_texture(&tex_blue_noise);
	destroy_gpu_texture(&tex_envmap);
	destroy_gpu_texture(&tex_invalid);

	ri_program_dispose(&normalize_program, dev);
	memset(&normalize_program, 0, sizeof(normalize_program));

	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
	{
		ri_bindless_descriptor_set_destroy(&bindless_sets[i], dev);
		memset(&bindless_sets[i], 0, sizeof(bindless_sets[i]));
		buffer_destroy(&buf_texture_samplers[i]);
	}
	bindless_sets_created = false;
	for (int i = 0; i < Q2_NUM_SAMPLERS; i++)
		ri_sampler_dispose(&samplers[i], dev);

	LOG_FUNC();
	return RI_SUCCESS;
}

static uint32_t get_image_format(const image_t *q_img)
{
	switch(q_img->pixel_format)
	{
	case PF_R8G8B8A8_UNORM:
		return q_img->is_srgb ? RI_FORMAT_RGBA8_SRGB : RI_FORMAT_RGBA8_UNORM;
	case PF_R16_UNORM:
		return RI_FORMAT_R16_UNORM;
	}
	assert(false);
	return RI_FORMAT_RGBA8_UNORM;
}

static size_t get_image_size(const image_t *q_img)
{
	const size_t bytes_per_pixel = q_img->pixel_format == PF_R16_UNORM ? 2 : 4;
	return (size_t)q_img->upload_width * q_img->upload_height * bytes_per_pixel;
}

static struct RITextureBarrier mip_barrier(struct RITexture *texture, uint32_t mip, uint32_t before, uint32_t after)
{
	struct RITextureBarrier barrier = ri_texture_barrier(texture, before, after, 0, 0);
	barrier.baseMip = mip;
	barrier.mipCount = 1;
	return barrier;
}

/* Records the upload of one texture: the base level from `staging`, the others
 * scaled down from it. */
static void
record_texture_upload(struct RICmd *cmd_buf, const image_t *q_img, gpu_texture_t *texture,
	BufferResource_t *staging, size_t offset)
{
	struct RIDevice *dev = vkpt_ri_device();
	uint32_t width = q_img->upload_width;
	uint32_t height = q_img->upload_height;
	const uint32_t num_mips = get_num_miplevels(width, height);
	const uint32_t bytes_per_pixel = q_img->pixel_format == PF_R16_UNORM ? 2 : 4;

	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(&texture->texture,
		RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST, 0, 0));

	const struct RIBufferTextureCopyDesc copy = {
		.bufferOffset = offset,
		.bufferRowLength = width, .bufferImageHeight = height,
		.bytesPerRow = width * bytes_per_pixel, .bytesPerImage = width * height * bytes_per_pixel,
		.width = width, .height = height, .depth = 1,
	};
	ri_cmd_copy_buffer_to_texture(cmd_buf, dev, &staging->ri, &texture->texture, &copy);

	uint32_t base_state = RI_RESOURCE_STATE_COPY_DST;
	if (!ri_texture_view_is_empty(&texture->view_mip0))
	{
		ri_cmd_texture_barrier(cmd_buf, mip_barrier(&texture->texture, 0, base_state, RI_RESOURCE_STATE_UNORDERED_ACCESS));
		base_state = RI_RESOURCE_STATE_UNORDERED_ACCESS;

		const struct RIProgramDescriptorBinding binding =
			ri_program_binding("gNormalMap", ri_descriptor_storage_image(dev, &texture->view_mip0));
		ri_program_bind_compute_pipeline(&normalize_program, dev, cmd_buf, 0, "normalize normal map");
		ri_program_bind_descriptors(&normalize_program, dev, cmd_buf, (uint32_t)qvk.frame_counter, &binding, 1,
			RI_BIND_POINT_COMPUTE);
		ri_cmd_dispatch(cmd_buf, dev, (width + 15) / 16, (height + 15) / 16, 1);
	}
	ri_cmd_texture_barrier(cmd_buf, mip_barrier(&texture->texture, 0, base_state, RI_RESOURCE_STATE_COPY_SRC));

	for (uint32_t mip = 1; mip < num_mips; mip++)
	{
		const uint32_t next_width = max(width >> 1, 1);
		const uint32_t next_height = max(height >> 1, 1);
		const struct RIImageBlitDesc blit = {
			.srcMipLevel = mip - 1, .srcWidth = width, .srcHeight = height,
			.dstMipLevel = mip, .dstWidth = next_width, .dstHeight = next_height,
			.filter = RI_BLIT_FILTER_LINEAR,
		};
		ri_cmd_blit_image(cmd_buf, dev, &texture->texture, &texture->texture, &blit);
		ri_cmd_texture_barrier(cmd_buf, mip_barrier(&texture->texture, mip, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC));
		width = next_width;
		height = next_height;
	}

	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(&texture->texture,
		RI_RESOURCE_STATE_COPY_SRC, RI_RESOURCE_STATE_SHADER_RESOURCE, 0, 0));
}

enum RIResult_e
vkpt_textures_end_registration()
{
	if(!image_loading_dirty_flag)
		return RI_SUCCESS;
	image_loading_dirty_flag = 0;

	// Phase 1: create the new textures and count the memory their base levels take.

	struct RIDevice *dev = vkpt_ri_device();
	static uint16_t new_images[MAX_RIMAGES];
	uint32_t new_image_num = 0;
	size_t   total_size = 0;
	for(int i = 0; i < MAX_RIMAGES; i++)
	{
		const image_t *q_img = r_images + i;
		gpu_texture_t *texture = tex_images + i;

		if (!ri_texture_is_empty(&texture->texture) || !q_img->registration_sequence || q_img->pix_data == NULL)
			continue;

		const bool normalize = (q_img->flags & IF_NORMAL_MAP) && !q_img->is_srgb && q_img->pixel_format == PF_R8G8B8A8_UNORM;
		const struct RITextureDesc desc = {
			.type = RI_TEXTURE_2D, .format = get_image_format(q_img),
			.width = q_img->upload_width, .height = q_img->upload_height, .depth = 1,
			.mipNum = get_num_miplevels(q_img->upload_width, q_img->upload_height), .layerNum = 1,
			// the lower levels are drawn on Metal
			.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST
				| RI_USAGE_COLOR_ATTACHMENT | (normalize ? RI_USAGE_SHADER_RESOURCE_STORAGE : 0),
		};
		if (!create_sampled_texture(&texture->texture, &texture->view, &desc, RI_VIEWTYPE_SHADER_RESOURCE_2D, q_img->name))
		{
			Com_Error(ERR_FATAL, "Failed to allocate GPU memory for game textures!\n");
			return RI_FAIL;
		}
		if (normalize)
		{
			const struct RITextureViewDesc view = {
				.viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D, .format = desc.format, .mipNum = 1, .layerNum = 1,
			};
			texture->view_mip0 = ri_texture_view_create(dev, &texture->texture, &view, 0);
		}

		total_size = align(total_size, 256) + get_image_size(q_img);
		new_images[new_image_num++] = i;
	}

	if (new_image_num == 0)
		return RI_SUCCESS;

	// Phase 2: upload the image data and generate the mipmaps.

	BufferResource_t staging;
	if (buffer_create(&staging, total_size, RI_BUFFER_USAGE_TRANSFER_SRC, RI_MEMORY_HOST_UPLOAD) != RI_SUCCESS)
	{
		Com_Error(ERR_FATAL, "Failed to allocate memory for uploading game textures!\n");
		return RI_FAIL;
	}

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

	byte *staging_data = buffer_map(&staging);
	size_t offset = 0;
	for (uint32_t i = 0; i < new_image_num; i++)
	{
		const image_t *q_img = r_images + new_images[i];
		offset = align(offset, 256);
		memcpy(staging_data + offset, q_img->pix_data, get_image_size(q_img));
		record_texture_upload(cmd_buf, q_img, &tex_images[new_images[i]], &staging, offset);
		offset += get_image_size(q_img);
	}
	buffer_unmap(&staging);

	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);

	// Schedule the upload buffer for delayed destruction.

	const uint32_t destroy_frame_index = (qvk.frame_counter + MAX_FRAMES_IN_FLIGHT) % DESTROY_LATENCY;
	UnusedResources* unused_resources = texture_system.unused_resources + destroy_frame_index;
	if (unused_resources->buffer_num == MAX_RBUFFERS)
	{
		vkpt_ri_wait_idle();
		for (uint32_t i = 0; i < unused_resources->buffer_num; i++)
			buffer_destroy(&unused_resources->buffers[i]);
		unused_resources->buffer_num = 0;
	}
	unused_resources->buffers[unused_resources->buffer_num++] = staging;

	vkpt_invalidate_texture_descriptors();

	Com_DPrintf("Uploaded %u textures, %.2f MB\n", new_image_num, (float)total_size / megabyte);

	return RI_SUCCESS;
}

/* Q2_SAMPLER_* for a material texture. */
static uint32_t select_sampler(const image_t *q_img)
{
	if (q_img->type == IT_WALL || q_img->type == IT_SKIN) {
		if (cvar_pt_nearest->integer == 1)
			return Q2_SAMPLER_NEAREST_MIPMAP_ANISO;
		if (cvar_pt_nearest->integer >= 2)
			return Q2_SAMPLER_NEAREST;
		return Q2_SAMPLER_LINEAR_REPEAT;
	}
	if (q_img->flags & IF_NEAREST)
		return Q2_SAMPLER_NEAREST;
	if ((q_img->flags & IF_BILERP) || q_img->type == IT_SPRITE)
		return Q2_SAMPLER_LINEAR_CLAMP;
	if (q_img->type == IT_FONT)
		return cvar_pt_bilerp_chars->integer == 0 ? Q2_SAMPLER_NEAREST : Q2_SAMPLER_LINEAR_CLAMP;
	if (q_img->type == IT_PIC)
		return cvar_pt_bilerp_pics->integer == 0 ? Q2_SAMPLER_NEAREST : Q2_SAMPLER_LINEAR_CLAMP;
	return Q2_SAMPLER_LINEAR_REPEAT;
}

void vkpt_textures_update_descriptor_set()
{
	if (!descriptor_set_dirty_flags[qvk.current_frame_index])
		return;

	descriptor_set_dirty_flags[qvk.current_frame_index] = 0;

	enum { BATCH = 256 };
	static struct RIBindlessWriteBinding writes[BATCH];

	struct RIDevice *dev = vkpt_ri_device();
	uint32_t *texture_samplers = buffer_map(&buf_texture_samplers[qvk.current_frame_index]);

	for (uint32_t first = 0; first < MAX_RIMAGES; first += BATCH)
	{
		const uint32_t count = min(BATCH, MAX_RIMAGES - first);
		for (uint32_t i = 0; i < count; i++)
		{
			struct RITextureView *view = &tex_images[first + i].view;
			if (ri_texture_view_is_empty(view))
				view = &tex_invalid.view;

			const uint32_t sampler = select_sampler(r_images + first + i);
			texture_samplers[first + i] = sampler;

			writes[i].binding = Q2_BLOCK_TEXTURES;
			writes[i].arrayElement = first + i;
			writes[i].descriptor = ri_descriptor_sampled_image(dev, view, RI_RESOURCE_STATE_SHADER_RESOURCE);
		}

		ri_bindless_descriptor_set_write_descriptors(&bindless_sets[qvk.current_frame_index], dev, writes, count, NULL);
	}

	buffer_unmap(&buf_texture_samplers[qvk.current_frame_index]);
}

/* Creates an image passes render to, read and write; it stays in the GENERAL state. */
static bool
create_frame_image(struct RITexture *image, struct RITextureView *view, struct RITextureView *storage_view,
	uint32_t format, uint32_t width, uint32_t height, const char *name)
{
	struct RIDevice *dev = vkpt_ri_device();
	const struct RITextureDesc desc = {
		.type = RI_TEXTURE_2D, .format = format,
		.width = width, .height = height, .depth = 1, .mipNum = 1, .layerNum = 1,
		.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_SHADER_RESOURCE_STORAGE | RI_USAGE_COLOR_ATTACHMENT
			| RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST | RI_USAGE_SIMULTANEOUS_ACCESS,
	};
	*image = ri_texture_create(dev, &desc, 0);
	if (ri_texture_is_empty(image))
		return false;
	ri_texture_set_debug_object_name(image, dev, name);

	struct RITextureViewDesc view_desc = {
		.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D, .format = format, .mipNum = 1, .layerNum = 1,
	};
	*view = ri_texture_view_create(dev, image, &view_desc, 0);
	if (ri_texture_view_is_empty(view))
		return false;
	if (storage_view)
	{
		view_desc.viewType = RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D;
		*storage_view = ri_texture_view_create(dev, image, &view_desc, 0);
		if (ri_texture_view_is_empty(storage_view))
			return false;
	}
	return true;
}

/* Points the bindings of the frame images at them, in both sets. */
static void write_frame_image_descriptors(void)
{
	struct RIDevice *dev = vkpt_ri_device();

	/* The image each binding shows in even and in odd frames: `_A` and `_B` swap. */
	static const uint8_t images_of_set[2][NUM_IMAGES] = {
#define IMG_DO(_name, _binding, ...) [_binding] = VKPT_IMG_##_name,
		{ LIST_IMAGES LIST_IMAGES_A_B },
		{ LIST_IMAGES LIST_IMAGES_B_A },
#undef IMG_DO
	};

	for (int set = 0; set < 2; set++)
	{
		struct RIBindlessWriteBinding writes[NUM_IMAGES];
		for (int binding = 0; binding < NUM_IMAGES; binding++)
		{
			writes[binding].binding = Q2_BLOCK_IMAGES + binding;
			writes[binding].arrayElement = 0;
			writes[binding].descriptor = ri_descriptor_sampled_image(dev,
				&qvk.frame_views[images_of_set[set][binding]], RI_RESOURCE_STATE_GENERAL);
		}
		ri_bindless_descriptor_set_write_descriptors(&bindless_sets[set], dev, writes, NUM_IMAGES, NULL);
	}
}

struct RITextureView *vkpt_frame_image_storage_view(int binding)
{
	static const uint8_t swapped[NUM_IMAGES] = {
#define IMG_DO(_name, _binding, ...) [_binding] = VKPT_IMG_##_name,
		LIST_IMAGES LIST_IMAGES_B_A
#undef IMG_DO
	};
	return &qvk.frame_storage_views[(qvk.frame_counter & 1) ? swapped[binding] : binding];
}

enum RIResult_e
vkpt_create_images()
{
	const struct {
		const char *name;
		uint32_t format;
		uint32_t width, height;
	} infos[NUM_IMAGES] = {
#define IMG_DO(_name, _binding, _format, _glslformat, _w, _h) \
		[VKPT_IMG_##_name] = { #_name, RI_FORMAT_##_format, _w, _h },
		LIST_IMAGES
		LIST_IMAGES_A_B
#undef IMG_DO
	};

	struct RIDevice *dev = vkpt_ri_device();
	uint64_t total_size = 0;

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

	for(int i = 0; i < NUM_IMAGES; i++)
	{
		const uint32_t format = infos[i].format;
		const uint64_t image_size = (uint64_t)infos[i].width * infos[i].height * GetRIFormatProps(format)->stride;
		total_size += image_size;
		if (!create_frame_image(&qvk.frame_images[i], &qvk.frame_views[i], &qvk.frame_storage_views[i],
				format, infos[i].width, infos[i].height, infos[i].name))
		{
            Com_Printf("Memory allocation error. Current total = %.2f MB, failed chunk = %.2f MB\n", (float)total_size / megabyte, (float)image_size / megabyte);
            Com_Error(ERR_FATAL, "Failed to allocate GPU memory for screen-space textures!\n");
			return RI_FAIL;
		}

		ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(&qvk.frame_images[i],
			RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_GENERAL, 0, 0));
	}

	const uint64_t video_memory_size = dev->physicalAdapter.videoMemorySize;
	if(video_memory_size != 0 && total_size > video_memory_size / 2)
	{
		Com_WPrintf("Warning: The renderer uses %.2f MB for internal screen-space resources, which is\n"
		            "more than half of the available video memory (%.2f MB). This may cause poor performance.\n"
		            "Consider limiting the maximum dynamic resolution scale, using a lower fixed resolution\n"
		            "scale, or lowering the output resolution.\n",
		            (float)total_size / megabyte, (float)video_memory_size / megabyte);
	}
	else
	{
		Com_DPrintf("Screen-space image memory: %.2f MB\n", (float)total_size / megabyte);
	}

	write_frame_image_descriptors();

	if (qvk.swapchain)
	{
		const struct RITextureDesc desc = {
			.type = RI_TEXTURE_2D, .format = qvk.swapchain->format,
			.width = qvk.extent_unscaled.width, .height = qvk.extent_unscaled.height, .depth = 1,
			.mipNum = 1, .layerNum = 1,
			.usage = RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST,
		};
		qvk.screenshot_image = ri_texture_create(dev, &desc, 0);
		ri_texture_set_debug_object_name(&qvk.screenshot_image, dev, "screenshot image");
	}

	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);
	ri_queue_wait_idle(qvk.queue_graphics, dev);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_destroy_images()
{
	struct RIDevice *dev = vkpt_ri_device();

	for(int i = 0; i < NUM_VKPT_IMAGES; i++) {
		ri_texture_view_dispose(&qvk.frame_views[i], dev);
		ri_texture_view_dispose(&qvk.frame_storage_views[i], dev);
		ri_texture_dispose(&qvk.frame_images[i], dev);
	}

	ri_texture_dispose(&qvk.screenshot_image, dev);
	memset(&qvk.screenshot_image, 0, sizeof(qvk.screenshot_image));

	return RI_SUCCESS;
}

enum RIResult_e vkpt_prepare_lazy_image(vkpt_lazy_image_t *lazy_image, int w, int h, uint32_t format, const char *descr)
{
	if (!ri_texture_is_empty(&lazy_image->texture))
		return RI_SUCCESS;

	if (!create_frame_image(&lazy_image->texture, &lazy_image->view, NULL, format, w, h, descr))
	{
		Com_Error(ERR_FATAL, "Failed to allocate GPU memory for screen-space textures!\n");
		return RI_FAIL;
	}

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(&lazy_image->texture,
		RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_GENERAL, 0, 0));
	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);
	ri_queue_wait_idle(qvk.queue_graphics, vkpt_ri_device());

	return RI_SUCCESS;
}

enum RIResult_e vkpt_destroy_lazy_image(vkpt_lazy_image_t *lazy_image)
{
	ri_texture_view_dispose(&lazy_image->view, vkpt_ri_device());
	ri_texture_dispose(&lazy_image->texture, vkpt_ri_device());
	memset(lazy_image, 0, sizeof(*lazy_image));

	return RI_SUCCESS;
}

// vim: shiftwidth=4 noexpandtab tabstop=4 cindent
