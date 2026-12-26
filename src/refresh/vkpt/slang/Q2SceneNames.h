// The scene's names that are macros. Macros do not cross a module import, so
// every file that uses them includes this next to `import Q2Scene`.
#ifndef Q2_SCENE_NAMES_H
#define Q2_SCENE_NAMES_H

#include "Q2SceneBindings.h"

#define global_ubo q2_global_ubo[0]
#define sun_color_ubo q2_sun_color_buffer[0]
#define primitive_buffers gBindless.primitives
#define TEX_BLUE_NOISE gBindless.blue_noise

// The frame images: one line per image of LIST_IMAGES and LIST_IMAGES_A_B in
// shader/global_textures.h.
#define TEX_PT_MOTION gBindless.PT_MOTION
#define TEX_PT_TRANSPARENT gBindless.PT_TRANSPARENT
#define TEX_ASVGF_COLOR gBindless.ASVGF_COLOR
#define TEX_PT_SHADING_POSITION gBindless.PT_SHADING_POSITION
#define TEX_FLAT_COLOR gBindless.FLAT_COLOR
#define TEX_FLAT_MOTION gBindless.FLAT_MOTION
#define TEX_PT_GODRAYS_THROUGHPUT_DIST gBindless.PT_GODRAYS_THROUGHPUT_DIST
#define TEX_BLOOM_HBLUR gBindless.BLOOM_HBLUR
#define TEX_BLOOM_VBLUR gBindless.BLOOM_VBLUR
#define TEX_TAA_OUTPUT gBindless.TAA_OUTPUT
#define TEX_PT_VIEW_DIRECTION gBindless.PT_VIEW_DIRECTION
#define TEX_CLEAR gBindless.CLEAR
#define TEX_PT_THROUGHPUT gBindless.PT_THROUGHPUT
#define TEX_PT_BOUNCE_THROUGHPUT gBindless.PT_BOUNCE_THROUGHPUT
#define TEX_UPSCALE_COMPOSITION_MASK gBindless.UPSCALE_COMPOSITION_MASK
#define TEX_PT_COLOR_LF_SH gBindless.PT_COLOR_LF_SH
#define TEX_PT_COLOR_LF_COCG gBindless.PT_COLOR_LF_COCG
#define TEX_PT_COLOR_HF gBindless.PT_COLOR_HF
#define TEX_PT_COLOR_SPEC gBindless.PT_COLOR_SPEC
#define TEX_UPSCALE_REACTIVE_MASK gBindless.UPSCALE_REACTIVE_MASK
#define TEX_UPSCALE_DEPTH gBindless.UPSCALE_DEPTH
#define TEX_PT_VISBUF_PRIM_A gBindless.PT_VISBUF_PRIM_A
#define TEX_PT_VISBUF_PRIM_B gBindless.PT_VISBUF_PRIM_B
#define TEX_PT_VISBUF_BARY_A gBindless.PT_VISBUF_BARY_A
#define TEX_PT_VISBUF_BARY_B gBindless.PT_VISBUF_BARY_B
#define TEX_PT_CLUSTER_A gBindless.PT_CLUSTER_A
#define TEX_PT_CLUSTER_B gBindless.PT_CLUSTER_B
#define TEX_PT_BASE_COLOR_A gBindless.PT_BASE_COLOR_A
#define TEX_PT_BASE_COLOR_B gBindless.PT_BASE_COLOR_B
#define TEX_PT_METALLIC_A gBindless.PT_METALLIC_A
#define TEX_PT_METALLIC_B gBindless.PT_METALLIC_B
#define TEX_PT_VIEW_DEPTH_A gBindless.PT_VIEW_DEPTH_A
#define TEX_PT_VIEW_DEPTH_B gBindless.PT_VIEW_DEPTH_B
#define TEX_PT_NORMAL_A gBindless.PT_NORMAL_A
#define TEX_PT_NORMAL_B gBindless.PT_NORMAL_B
#define TEX_PT_GEO_NORMAL_A gBindless.PT_GEO_NORMAL_A
#define TEX_PT_GEO_NORMAL_B gBindless.PT_GEO_NORMAL_B
#define TEX_ASVGF_TAA_A gBindless.ASVGF_TAA_A
#define TEX_ASVGF_TAA_B gBindless.ASVGF_TAA_B
#define TEX_ASVGF_RNG_SEED_A gBindless.ASVGF_RNG_SEED_A
#define TEX_ASVGF_RNG_SEED_B gBindless.ASVGF_RNG_SEED_B

#endif
