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

#ifndef  _TEXTURES_H_
#define  _TEXTURES_H_

#include "constants.h"

#define IMG_WIDTH  (qvk.extent_screen_images.width)
#define IMG_HEIGHT (qvk.extent_screen_images.height)
#define IMG_WIDTH_RENDER  (qvk.extent_render.width)
#define IMG_HEIGHT_RENDER (qvk.extent_render.height)
#define IMG_WIDTH_UNSCALED  (qvk.extent_unscaled.width)
#define IMG_HEIGHT_UNSCALED (qvk.extent_unscaled.height)

#define IMG_WIDTH_TAA  (qvk.extent_taa_images.width)
#define IMG_HEIGHT_TAA  (qvk.extent_taa_images.height)

/* These are images that are to be used as render targets and buffers, but not textures. */
#define LIST_IMAGES \
	IMG_DO(PT_MOTION,                  0, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_TRANSPARENT,             1, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(ASVGF_COLOR,                2, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_SHADING_POSITION,        3, RGBA32_SFLOAT, rgba32f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(FLAT_COLOR,                 4, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(FLAT_MOTION,                5, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_GODRAYS_THROUGHPUT_DIST, 6, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(BLOOM_HBLUR,                7, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA / 4,   IMG_HEIGHT_TAA / 4 ) \
	IMG_DO(BLOOM_VBLUR,                8, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA / 4,   IMG_HEIGHT_TAA / 4 ) \
	IMG_DO(TAA_OUTPUT,                 9, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA,       IMG_HEIGHT_TAA ) \
	IMG_DO(PT_VIEW_DIRECTION,         10, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(CLEAR,                     11, RGBA8_UNORM,      rgba8,   1,                   1              ) \
	IMG_DO(PT_THROUGHPUT,             12, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_BOUNCE_THROUGHPUT,      13, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(UPSCALE_COMPOSITION_MASK,    14, R8_UNORM,            r8,      IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_COLOR_LF_SH,            15, RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_COLOR_LF_COCG,          16, RG16_SFLOAT,       rg16f,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_COLOR_HF,               17, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_COLOR_SPEC,             18, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(UPSCALE_REACTIVE_MASK,        19, R8_UNORM,            r8,      IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(UPSCALE_DEPTH,                20, R32_SFLOAT,          r32f,    IMG_WIDTH,           IMG_HEIGHT     ) \

#define NUM_IMAGES_BASE     21

#define LIST_IMAGES_A_B \
	IMG_DO(PT_VISBUF_PRIM_A,          NUM_IMAGES_BASE + 0,  RG32_UINT,         rg32ui,  IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VISBUF_PRIM_B,          NUM_IMAGES_BASE + 1,  RG32_UINT,         rg32ui,  IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VISBUF_BARY_A,          NUM_IMAGES_BASE + 2,  RG16_SFLOAT,       rg16f,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VISBUF_BARY_B,          NUM_IMAGES_BASE + 3,  RG16_SFLOAT,       rg16f,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_CLUSTER_A,              NUM_IMAGES_BASE + 4,  R16_UINT,            r16ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_CLUSTER_B,              NUM_IMAGES_BASE + 5,  R16_UINT,            r16ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_BASE_COLOR_A,           NUM_IMAGES_BASE + 6,  RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_BASE_COLOR_B,           NUM_IMAGES_BASE + 7,  RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_METALLIC_A,             NUM_IMAGES_BASE + 8,  RG8_UNORM,          rg8,     IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_METALLIC_B,             NUM_IMAGES_BASE + 9,  RG8_UNORM,          rg8,     IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VIEW_DEPTH_A,           NUM_IMAGES_BASE + 10, R16_SFLOAT,          r16f,    IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VIEW_DEPTH_B,           NUM_IMAGES_BASE + 11, R16_SFLOAT,          r16f,    IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_NORMAL_A,               NUM_IMAGES_BASE + 12, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_NORMAL_B,               NUM_IMAGES_BASE + 13, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_GEO_NORMAL_A,           NUM_IMAGES_BASE + 14, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_GEO_NORMAL_B,           NUM_IMAGES_BASE + 15, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(ASVGF_TAA_A,               NUM_IMAGES_BASE + 16, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA,       IMG_HEIGHT_TAA ) \
	IMG_DO(ASVGF_TAA_B,               NUM_IMAGES_BASE + 17, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA,       IMG_HEIGHT_TAA ) \
	IMG_DO(ASVGF_RNG_SEED_A,          NUM_IMAGES_BASE + 18, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(ASVGF_RNG_SEED_B,          NUM_IMAGES_BASE + 19, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \

#define LIST_IMAGES_B_A \
	IMG_DO(PT_VISBUF_PRIM_B,          NUM_IMAGES_BASE + 0,  RG32_UINT,         rg32ui,  IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VISBUF_PRIM_A,          NUM_IMAGES_BASE + 1,  RG32_UINT,         rg32ui,  IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VISBUF_BARY_B,          NUM_IMAGES_BASE + 2,  RG16_SFLOAT,       rg16f,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VISBUF_BARY_A,          NUM_IMAGES_BASE + 3,  RG16_SFLOAT,       rg16f,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_CLUSTER_B,              NUM_IMAGES_BASE + 4,  R16_UINT,            r16ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_CLUSTER_A,              NUM_IMAGES_BASE + 5,  R16_UINT,            r16ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_BASE_COLOR_B,           NUM_IMAGES_BASE + 6,  RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_BASE_COLOR_A,           NUM_IMAGES_BASE + 7,  RGBA16_SFLOAT, rgba16f, IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_METALLIC_B,             NUM_IMAGES_BASE + 8,  RG8_UNORM,          rg8,     IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_METALLIC_A,             NUM_IMAGES_BASE + 9,  RG8_UNORM,          rg8,     IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VIEW_DEPTH_B,           NUM_IMAGES_BASE + 10, R16_SFLOAT,          r16f,    IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_VIEW_DEPTH_A,           NUM_IMAGES_BASE + 11, R16_SFLOAT,          r16f,    IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_NORMAL_B,               NUM_IMAGES_BASE + 12, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_NORMAL_A,               NUM_IMAGES_BASE + 13, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_GEO_NORMAL_B,           NUM_IMAGES_BASE + 14, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(PT_GEO_NORMAL_A,           NUM_IMAGES_BASE + 15, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(ASVGF_TAA_B,               NUM_IMAGES_BASE + 16, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA,       IMG_HEIGHT_TAA ) \
	IMG_DO(ASVGF_TAA_A,               NUM_IMAGES_BASE + 17, RGBA16_SFLOAT, rgba16f, IMG_WIDTH_TAA,       IMG_HEIGHT_TAA ) \
	IMG_DO(ASVGF_RNG_SEED_B,          NUM_IMAGES_BASE + 18, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \
	IMG_DO(ASVGF_RNG_SEED_A,          NUM_IMAGES_BASE + 19, R32_UINT,            r32ui,   IMG_WIDTH,           IMG_HEIGHT     ) \

#define NUM_IMAGES (NUM_IMAGES_BASE + 20) /* this really sucks but I don't know how to fix it
                                             counting with enum does not work in GLSL */

// todo: make naming consistent!


#ifndef VKPT_SHADER
/***************************************************************************/
/* HOST CODE                                                               */
/***************************************************************************/

#if MAX_RIMAGES != NUM_GLOBAL_TEXTURES
#error need to fix the constant here as well
#endif


enum QVK_IMAGES {
#define IMG_DO(_name, ...) \
	VKPT_IMG_##_name,
	LIST_IMAGES
	LIST_IMAGES_A_B
#undef IMG_DO
	NUM_VKPT_IMAGES
};

typedef char compile_time_check_num_images[(NUM_IMAGES == NUM_VKPT_IMAGES)*2-1];

#endif

#endif /*_TEXTURES_H_*/
// vim: shiftwidth=4 noexpandtab tabstop=4 cindent
