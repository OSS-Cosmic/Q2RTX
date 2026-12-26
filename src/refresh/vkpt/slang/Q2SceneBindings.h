// Numbers shared between the C host and slang/Q2Scene.slang: what sits where in
// the scene's argument block and in its set of single bindings.
#ifndef Q2_SCENE_BINDINGS_H
#define Q2_SCENE_BINDINGS_H

// The samplers of the block, and the values of texture_samplers.
#define Q2_SAMPLER_LINEAR_REPEAT 0 // anisotropic
#define Q2_SAMPLER_NEAREST 1
#define Q2_SAMPLER_NEAREST_MIPMAP_ANISO 2
#define Q2_SAMPLER_LINEAR_CLAMP 3
#define Q2_NUM_SAMPLERS 4

// VERTEX_BUFFER_FIRST_MODEL + MAX_MODELS (vkpt.h checks it).
#define Q2_NUM_PRIMITIVE_BUFFERS 8194

// gBindless (set 0), in the order of Q2SceneBlock. The frame images follow each
// other from Q2_BLOCK_IMAGES on, NUM_IMAGES of them (shader/global_textures.h).
#define Q2_BLOCK_TEXTURES 0
#define Q2_BLOCK_SAMPLERS 1
#define Q2_BLOCK_TEXTURE_SAMPLERS 2
#define Q2_BLOCK_PRIMITIVES 3
#define Q2_BLOCK_IMAGES 4
#define Q2_BLOCK_BLUE_NOISE (Q2_BLOCK_IMAGES + NUM_IMAGES)
#define Q2_BLOCK_ENVMAP (Q2_BLOCK_BLUE_NOISE + 1)
#define Q2_BLOCK_PHYSICAL_SKY (Q2_BLOCK_BLUE_NOISE + 2)
#define Q2_BLOCK_SKY_TRANSMITTANCE (Q2_BLOCK_BLUE_NOISE + 3)
#define Q2_BLOCK_SKY_SCATTERING (Q2_BLOCK_BLUE_NOISE + 4)
#define Q2_BLOCK_SKY_IRRADIANCE (Q2_BLOCK_BLUE_NOISE + 5)
#define Q2_BLOCK_SKY_CLOUDS (Q2_BLOCK_BLUE_NOISE + 6)
#define Q2_BLOCK_TERRAIN_ALBEDO (Q2_BLOCK_BLUE_NOISE + 7)
#define Q2_BLOCK_TERRAIN_NORMALS (Q2_BLOCK_BLUE_NOISE + 8)
#define Q2_BLOCK_TERRAIN_DEPTH (Q2_BLOCK_BLUE_NOISE + 9)
#define Q2_BLOCK_TERRAIN_SHADOWMAP (Q2_BLOCK_BLUE_NOISE + 10)
#define Q2_BLOCK_NUM_BINDINGS (Q2_BLOCK_BLUE_NOISE + 11)

// Single bindings (set 1 on Vulkan; by name on Metal). The frame images as
// storage images, IMG_<name>, follow from Q2_BINDING_IMAGES on.
#define Q2_BINDING_UBO 0         // q2_global_ubo
#define Q2_BINDING_INSTANCES 1   // q2_instance_buffer
#define Q2_BINDING_LIGHTS 2      // q2_light_buffer
#define Q2_BINDING_SUN_COLOR 3   // q2_sun_color_buffer
#define Q2_BINDING_IMAGES 16

// Set of the resources a pass owns itself. The cascades have theirs at RC_SET.
#define Q2_SET_PASS 2

#endif
