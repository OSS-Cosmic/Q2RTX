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

#ifndef  __VKPT_H__
#define  __VKPT_H__

#include <SDL2/SDL.h>

#if !defined(HAVE_M_PI)
#define HAVE_M_PI
#endif // !defined(HAVE_M_PI)

#include "ri_types.h"
#include "ri_command.h"
#include "ri_timeline.h"
#include "ri_texture.h"
#include "ri_texture_view.h"
#include "ri_descriptor.h"
#include "ri_program.h"
#include "ri_swapchain.h"
#include "ri_host.h"
#include "vk_util.h"
#include "accel.h"

#include "shared/shared.h"
#include "common/bsp.h"
#include "common/cmd.h"
#include "common/common.h"
#include "common/cvar.h"
#include "common/files.h"
#include "common/math.h"
#include "client/video.h"
#include "client/client.h"
#include "refresh/refresh.h"
#include "refresh/images.h"
#include "refresh/models.h"
#include "system/hunk.h"

#include "shader/global_ubo.h"
#include "shader/global_textures.h"
#include "shader/vertex_buffer.h"

#define LENGTH(a) ((sizeof (a)) / (sizeof(*(a))))

#define LOG_FUNC_(f) do {} while(0)
//#define LOG_FUNC_(f) Com_Printf("%s\n", f)
#define LOG_FUNC() LOG_FUNC_(__func__)

#ifdef USE_DEBUG
#define RI_CHECK(...) \
	do { \
		enum RIResult_e _res = __VA_ARGS__; \
		if(_res != RI_SUCCESS) { \
			Com_EPrintf("error %d executing %s! %s:%d\n", _res, # __VA_ARGS__, __FILE__, __LINE__); \
		} \
	} while(0)
#else
#define RI_CHECK(...) do { __VA_ARGS__; } while(0)
#endif

#define MAX_FRAMES_IN_FLIGHT 2

typedef struct vkpt_extent_s {
	uint32_t width;
	uint32_t height;
} vkpt_extent_t;

struct RICommandRingBuffer;

// The command buffers of one queue. They belong to RI: one pool per frame in
// flight, see ri_host.h.
typedef struct cmd_buf_group_s {
	struct RICommandRingBuffer* ring;
} cmd_buf_group_t;

typedef struct QVK_s {
	struct RIQueue*             queue_graphics;
	struct RIQueue*             queue_transfer;
	struct RISwapchain*         swapchain; // NULL while minimized
	bool                        frame_active; // between a successful R_BeginFrame and R_EndFrame
	bool                        surf_is_hdr;
	bool                        surf_vsync;
	vkpt_extent_t               extent_screen_images;
	vkpt_extent_t               extent_render;
	vkpt_extent_t               extent_render_prev;
	vkpt_extent_t               extent_unscaled;
	vkpt_extent_t               extent_taa_images;
	vkpt_extent_t               extent_taa_output;
	uint32_t                    gpu_slice_width;
	uint32_t                    gpu_slice_width_prev;
	
	cmd_buf_group_t             cmd_buffers_graphics;
	cmd_buf_group_t             cmd_buffers_transfer;
	// The renderer's submits signal and wait for these (vkpt_submit_command_buffer).
	struct RITimeline           timeline_transfer; // the transfers a frame starts with
	struct RITimeline           timeline_trace;    // the end of a frame's ray tracing
	struct RITimeline           timeline_frame;    // the end of a frame
	uint64_t                    frame_end[MAX_FRAMES_IN_FLIGHT]; // timeline_frame values

	int                         draw_width;
	int                         draw_height;
	uint64_t                    frame_counter;

	int                         effective_aa_mode;

	SDL_Window                  *window;

	uint32_t                    current_swap_chain_image_index;
	uint32_t                    current_frame_index;
	// when set, we'll do a WFI before acquire for this many frames
	uint32_t                    wait_for_idle_frames;
	float                       timestampPeriod;
	bool                        frame_menu_mode;

	struct RITexture            frame_images[NUM_VKPT_IMAGES];
	struct RITextureView        frame_views[NUM_VKPT_IMAGES]; // sampled
	struct RITextureView        frame_storage_views[NUM_VKPT_IMAGES];

	BufferResource_t            buf_world;
	BufferResource_t            buf_primitive_instanced;
	BufferResource_t            buf_positions_instanced;

	BufferResource_t            buf_light;
	BufferResource_t            buf_light_staging[MAX_FRAMES_IN_FLIGHT];
	
	BufferResource_t            buf_iqm_matrices;
	BufferResource_t            buf_iqm_matrices_staging[MAX_FRAMES_IN_FLIGHT];
	float*                      iqm_matrices_shadow;
	float*                      iqm_matrices_prev;

	BufferResource_t            buf_readback;
	BufferResource_t            buf_readback_staging[MAX_FRAMES_IN_FLIGHT];

	BufferResource_t            buf_tonemap;
	BufferResource_t            buf_sun_color;

	float                       sintab[256];

	struct RITexture screenshot_image; // copy of the last frame on the swapchain

	image_t *raw_image; // "raw" image, for cinematics

} QVK_t;

extern QVK_t qvk;

#define MAX_SKY_CLUSTERS 1024

typedef mat3 prim_positions_t;

typedef struct
{
	uint8_t* geometry_storage;
	struct RIAccelGeometryDesc* geometries;
	uint32_t* prim_counts;
	uint32_t* prim_offsets;
	uint32_t num_geometries;
	uint32_t max_geometries;
	vkpt_accel_t blas;
	uint32_t instance_flags; // RIAccelInstanceBits_e
	uint32_t instance_mask;
	uint32_t sbt_offset; // the instances' class, SBTO_*
} model_geometry_t;

typedef struct {
	BufferResource_t buffer;
	BufferResource_t staging_buffer;
	int registration_sequence;
	model_geometry_t geom_opaque;
	model_geometry_t geom_transparent;
	model_geometry_t geom_masked;
	size_t vertex_data_offset;
	uint32_t total_tris;
	bool is_static;
} model_vbo_t;

typedef struct
{
	model_geometry_t geometry;

	vec3_t center;
	vec3_t aabb_min;
	vec3_t aabb_max;

	int num_light_polys;
	int allocated_light_polys;
	light_poly_t *light_polys;

	bool transparent;
	bool masked;
} bsp_model_t;

typedef struct aabb_s {
	vec3_t mins;
	vec3_t maxs;
} aabb_t;

typedef struct bsp_mesh_s {
	bsp_model_t *models;
	int num_models;

	aabb_t world_aabb;

	VboPrimitive* primitives;
	uint32_t num_primitives_allocated;
	uint32_t num_primitives;
	size_t vertex_data_offset;

	model_geometry_t geom_opaque;
	model_geometry_t geom_transparent;
	model_geometry_t geom_masked;
	model_geometry_t geom_sky;
	model_geometry_t geom_custom_sky;

	int num_clusters;

	int num_cluster_lights;
	int *cluster_light_offsets;
	int *cluster_lights;

	int num_light_polys;
	int allocated_light_polys;
	light_poly_t *light_polys;

	uint32_t sky_clusters[MAX_SKY_CLUSTERS];
	int num_sky_clusters;
	bool all_lava_emissive;

	struct { vec3_t pos; vec3_t dir; } cameras[MAX_CAMERAS];
	int num_cameras;

	byte sky_visibility[VIS_MAX_BYTES];

	aabb_t* cluster_aabbs;
} bsp_mesh_t;

void bsp_mesh_create_from_bsp(bsp_mesh_t *wm, bsp_t *bsp, const char* map_name);
void bsp_mesh_destroy(bsp_mesh_t *wm);
void bsp_mesh_register_textures(bsp_t *bsp);
void bsp_mesh_animate_light_polys(bsp_mesh_t *wm);
uint32_t encode_normal(const vec3_t normal);

typedef struct vkpt_refdef_s {
	QVKUniformBuffer_t uniform_buffer;
	InstanceBuffer uniform_instance_buffer;
	refdef_t *fd;
	float view_matrix[16];
	float view_matrix_inv[16];

	float z_near, z_far;

	bsp_mesh_t bsp_mesh_world;
	int bsp_mesh_world_loaded;

	lightstyle_t prev_lightstyles[MAX_LIGHTSTYLES];
} vkpt_refdef_t;

extern vkpt_refdef_t vkpt_refdef;

typedef struct sun_light_s {
	vec3_t direction;
	vec3_t direction_envmap;
	vec3_t color;
	float angular_size_rad;
	bool use_physical_sky;
	bool visible;
} sun_light_t;

void mult_matrix_matrix(mat4_t p, const mat4_t a, const mat4_t b);
void mult_matrix_vector(vec4_t v, const mat4_t a, const vec4_t b);
void create_entity_matrix(mat4_t matrix, entity_t *e);
void create_viewweapon_matrix(mat4_t matrix, entity_t *e);
void create_projection_matrix(mat4_t matrix, float znear, float zfar, float fov_x, float fov_y);
void create_view_matrix(mat4_t matrix, refdef_t *fd);
void inverse(const mat4_t m, mat4_t inv);
void create_orthographic_matrix(mat4_t matrix, float xmin, float xmax,
		float ymin, float ymax, float znear, float zfar);

#define PROFILER_LIST \
	PROFILER_DO(FRAME_TIME,                 0) \
	PROFILER_DO(INSTANCE_GEOMETRY,          1) \
	PROFILER_DO(BVH_UPDATE,                 1) \
	PROFILER_DO(PRIMARY_RAYS,               1) \
	PROFILER_DO(REFLECT_REFRACT_1,          1) \
	PROFILER_DO(REFLECT_REFRACT_2,          1) \
	PROFILER_DO(RC_PROBES,                  1) \
	PROFILER_DO(RC_SCREEN,                  1) \
	PROFILER_DO(INTERLEAVE,                 1) \
	PROFILER_DO(ASVGF_TAA,                  2) \
	PROFILER_DO(BLOOM,                      1) \
	PROFILER_DO(TONE_MAPPING,               1) \
	PROFILER_DO(UPSCALE,                    1) \
	PROFILER_DO(UPDATE_ENVIRONMENT,         1) \
	PROFILER_DO(GOD_RAYS,                   1) \
	PROFILER_DO(GOD_RAYS_REFLECT_REFRACT,   1) \
	PROFILER_DO(GOD_RAYS_FILTER,            1) \
	PROFILER_DO(SHADOW_MAP,                 1) \
	PROFILER_DO(COMPOSITING,                1) \

enum {
#define PROFILER_DO(a, ...) PROFILER_##a,
	PROFILER_LIST
#undef PROFILER_DO
	NUM_PROFILER_ENTRIES,
};

#define NUM_PROFILER_QUERIES_PER_FRAME (NUM_PROFILER_ENTRIES * 2)

typedef enum {
	PROFILER_START, 
	PROFILER_STOP,
} VKPTProfilerAction;

typedef struct EntityUploadInfo
{
	uint32_t num_instances;
	uint32_t num_prims;
	uint32_t opaque_prim_count;
	uint32_t transparent_prim_offset;
	uint32_t transparent_prim_count;
	uint32_t masked_prim_offset;
	uint32_t masked_prim_count;
	uint32_t viewer_model_prim_offset;
	uint32_t viewer_model_prim_count;
	uint32_t viewer_weapon_prim_offset;
	uint32_t viewer_weapon_prim_count;
	uint32_t explosions_prim_offset;
	uint32_t explosions_prim_count;
	bool weapon_left_handed;
} EntityUploadInfo;


enum RIResult_e vkpt_profiler_initialize(void);
enum RIResult_e vkpt_profiler_destroy(void);
enum RIResult_e vkpt_profiler_query(struct RICmd *cmd_buf, int idx, VKPTProfilerAction action);
enum RIResult_e vkpt_profiler_next_frame(struct RICmd *cmd_buf);
void vkpt_profiler_end_frame(struct RICmd *cmd_buf);
void draw_profiler(int enable_asvgf);
double vkpt_get_profiler_result(int idx);

enum RIResult_e vkpt_readback(ReadbackBuffer* dst);

enum RIResult_e vkpt_textures_initialize(void);
enum RIResult_e vkpt_textures_destroy(void);
enum RIResult_e vkpt_textures_end_registration(void);
enum RIResult_e vkpt_textures_upload_envmap(int w, int h, byte *data);
void vkpt_textures_destroy_unused(void);
void vkpt_textures_update_descriptor_set(void);
// gBindless of slang/Q2Scene.slang: this frame's set, the layout, and a write to every
// frame's set (the GPU must not be reading the element).
struct RIBindlessDescriptorSet *vkpt_textures_bindless_set(void);
struct RIBindlessLayout vkpt_textures_bindless_layout(void);
void vkpt_textures_write_bindless(uint32_t binding, uint32_t element, struct RIDescriptor descriptor);
struct RISampler *vkpt_textures_sampler(int which); // Q2_SAMPLER_*
// The storage view behind IMG_<name> this frame, by its binding in LIST_IMAGES / LIST_IMAGES_A_B.
struct RITextureView *vkpt_frame_image_storage_view(int binding);
image_t *vkpt_fake_emissive_texture(image_t *image, int bright_threshold_int);
void vkpt_extract_emissive_texture_info(image_t *image);
void vkpt_textures_prefetch(void);
void vkpt_invalidate_texture_descriptors(void);
void vkpt_init_light_textures(void);

struct RICmd *vkpt_begin_command_buffer(cmd_buf_group_t* group);
void vkpt_free_command_buffers(cmd_buf_group_t* group);
void vkpt_reset_command_buffers(cmd_buf_group_t* group);
void vkpt_wait_idle(struct RIQueue *queue, cmd_buf_group_t* group);

// Ends the command buffer and submits it.
void vkpt_submit_command_buffer(
	struct RICmd *cmd_buf,
	struct RIQueue *queue,
	uint32_t wait_count,
	const struct RITimelineOp *waits,
	uint32_t signal_count,
	const struct RITimelineOp *signals);

void vkpt_submit_command_buffer_simple(
	struct RICmd *cmd_buf,
	struct RIQueue *queue);


#ifdef __cplusplus
extern "C" {
#endif
#ifdef __cplusplus
}
#endif


enum RIResult_e vkpt_draw_initialize(void);
enum RIResult_e vkpt_draw_destroy(void);
enum RIResult_e vkpt_draw_destroy_pipelines(void);
enum RIResult_e vkpt_draw_create_pipelines(void);
void vkpt_draw_submit_stretch_pics(struct RICmd *cmd_buf);
void vkpt_final_blit(struct RICmd *cmd_buf, unsigned int image_index, vkpt_extent_t extent, bool filtered, bool warped);
enum RIResult_e vkpt_draw_clear_stretch_pics(void);

enum RIResult_e vkpt_uniform_buffer_create(void);
enum RIResult_e vkpt_uniform_buffer_destroy(void);
enum RIResult_e vkpt_uniform_buffer_upload_to_staging(void);
void vkpt_uniform_buffer_copy_from_staging(struct RICmd *command_buffer);
// The buffers the shaders read: a QVKUniformBuffer_t and an InstanceBuffer.
BufferResource_t *vkpt_uniform_buffer_get(void);
BufferResource_t *vkpt_instance_buffer_get(void);

void vkpt_init_model_geometry(model_geometry_t* info, uint32_t max_geometries);
void vkpt_destroy_model_geometry(model_geometry_t* info);
void vkpt_append_model_geometry(model_geometry_t* info, uint32_t num_prims, uint32_t prim_offset, const char* model_name);
enum RIResult_e vkpt_vertex_buffer_create(void);
enum RIResult_e vkpt_vertex_buffer_destroy(void);
void vkpt_vertex_buffer_ensure_primbuf_size(uint32_t prim_count);
enum RIResult_e vkpt_vertex_buffer_upload_bsp_mesh(bsp_mesh_t* bsp_mesh);
void vkpt_vertex_buffer_cleanup_bsp_mesh(bsp_mesh_t *bsp_mesh);
enum RIResult_e vkpt_vertex_buffer_create_pipelines(void);
enum RIResult_e vkpt_vertex_buffer_destroy_pipelines(void);
enum RIResult_e vkpt_instance_geometry(struct RICmd *cmd_buf, uint32_t num_instances, bool update_world_animations);
void vkpt_vertex_buffer_invalidate_static_model_vbos(int material_index);
enum RIResult_e vkpt_vertex_buffer_upload_models(void);
void vkpt_light_buffer_reset_counts(void);
enum RIResult_e vkpt_light_buffer_upload_to_staging(bool render_world, bsp_mesh_t *bsp_mesh, bsp_t* bsp, int num_model_lights, light_poly_t* transformed_model_lights, const float* sky_radiance);
enum RIResult_e vkpt_light_buffer_upload_staging(struct RICmd *cmd_buf);
bool vkpt_model_is_static(const model_t* model);
const model_vbo_t* vkpt_get_model_vbo(const model_t* model);

enum RIResult_e vkpt_iqm_matrix_buffer_upload_staging(struct RICmd *cmd_buf);

typedef struct {
	struct RITexture texture;
	struct RITextureView view;
} vkpt_lazy_image_t;

enum RIResult_e vkpt_create_images(void);
// Fill a "lazy" image with actual GPU resources
enum RIResult_e vkpt_prepare_lazy_image(vkpt_lazy_image_t *lazy_image, int w, int h, uint32_t format, const char *descr);
enum RIResult_e vkpt_destroy_images(void);
// Destroy resources associated with a "lazy" image
/* A texture that is filled once from `data` (every layer, or depth slice, tightly
 * packed) and then sampled. Waits for the upload; free it with vkpt_destroy_lazy_image. */
enum RIResult_e vkpt_create_sampled_image(vkpt_lazy_image_t *image, const struct RITextureDesc *desc,
	enum RITextureViewType_e view_type, uint32_t bytes_per_pixel, const void *data, const char *name);
enum RIResult_e vkpt_destroy_lazy_image(vkpt_lazy_image_t *lazy_image);

enum RIResult_e vkpt_pt_init(void);
// tlas_index is TLAS_INDEX_GEOMETRY or TLAS_INDEX_EFFECTS. The handle changes
// whenever the TLAS is rebuilt larger, so fetch it every frame.
// NULL before the first frame.
struct RIAccelStructure* vkpt_pt_get_tlas(int tlas_index, int frame_index);
enum RIResult_e vkpt_pt_destroy(void);
enum RIResult_e vkpt_pt_create_pipelines(void);
enum RIResult_e vkpt_pt_destroy_pipelines(void);

void vkpt_pt_reset_instances(void);
void vkpt_pt_instance_model_blas(const model_geometry_t* geom, const mat4 transform, uint32_t buffer_idx, int model_instance_index, uint32_t override_instance_mask);

enum RIResult_e vkpt_pt_create_toplevel(struct RICmd *cmd_buf, int idx, const EntityUploadInfo* upload_info, bool weapon_left_handed);
enum RIResult_e vkpt_pt_trace_primary_rays(struct RICmd *cmd_buf);
enum RIResult_e vkpt_pt_trace_reflections(struct RICmd *cmd_buf, int bounce);
enum RIResult_e vkpt_pt_create_all_dynamic(struct RICmd *cmd_buf, int idx, const EntityUploadInfo* upload_info);

enum RIResult_e vkpt_asvgf_create_pipelines(void);
enum RIResult_e vkpt_asvgf_destroy_pipelines(void);
enum RIResult_e vkpt_compositing(struct RICmd *cmd_buf);
enum RIResult_e vkpt_interleave(struct RICmd *cmd_buf);
enum RIResult_e vkpt_taa(struct RICmd *cmd_buf);

/* Temporal upscaling (upscale.c): the host side of ri/upscale, which holds
 * the MetalFX provider. vkpt_upscaler_negotiate prepares the
 * provider for a display extent and returns the render extent it owns.
 * Dispatch hands the interleaved frame to the provider and writes the result
 * to VKPT_IMG_TAA_OUTPUT before bloom and tone mapping; on failure it latches
 * the provider off and the caller resolves with TAA. */
void vkpt_upscaler_init_cvars(void);
void vkpt_upscaler_shutdown_cvars(void);
enum RIResult_e vkpt_upscaler_initialize(void);
enum RIResult_e vkpt_upscaler_destroy(void);
bool vkpt_upscaler_negotiate(vkpt_extent_t display, vkpt_extent_t *render);
bool vkpt_upscaler_is_enabled(void);
bool vkpt_upscaler_is_requested(void);
bool vkpt_upscaler_get_jitter(float *x, float *y);
float vkpt_upscaler_mip_bias(void);
void vkpt_upscaler_reset(void);
void vkpt_upscaler_clear_failure(void);
enum RIResult_e vkpt_upscaler_dispatch(struct RICmd *cmd_buf, float frame_time, bool reset);

enum RIResult_e vkpt_bloom_initialize(void);
enum RIResult_e vkpt_bloom_create_pipelines(void);
enum RIResult_e vkpt_bloom_destroy_pipelines(void);
void vkpt_bloom_reset(void);
void vkpt_bloom_update(QVKUniformBuffer_t * ubo, float frame_time, bool under_water, bool menu_mode);
enum RIResult_e vkpt_bloom_record_cmd_buffer(struct RICmd *cmd_buf);

enum RIResult_e vkpt_tone_mapping_create_pipelines(void);
enum RIResult_e vkpt_tone_mapping_reset(struct RICmd *cmd_buf);
enum RIResult_e vkpt_tone_mapping_destroy_pipelines(void);
enum RIResult_e vkpt_tone_mapping_record_cmd_buffer(struct RICmd *cmd_buf, float frame_time);
void vkpt_tone_mapping_request_reset(void);
void vkpt_tone_mapping_draw_debug(void);

enum RIResult_e vkpt_shadow_map_initialize(void);
/* A depth-only rendering scope over one layer of a D32 texture, cleared to 1, for
 * vkpt_shadow_map_draw. `texture` must be in the depth write state. */
void vkpt_shadow_map_begin(struct RICmd *cmd_buf, struct RITextureView *target, uint32_t size);
void vkpt_shadow_map_draw(struct RICmd *cmd_buf, const float *mvp, const BufferResource_t *vertices, size_t vertex_offset,
	const BufferResource_t *indices, uint32_t first, uint32_t count);
void vkpt_shadow_map_end(struct RICmd *cmd_buf);
void vkpt_shadow_map_barrier(struct RICmd *cmd_buf, struct RITexture *texture, uint32_t before, uint32_t after);
enum RIResult_e vkpt_shadow_map_destroy(void);
enum RIResult_e vkpt_shadow_map_create_pipelines(void);
enum RIResult_e vkpt_shadow_map_destroy_pipelines(void);
enum RIResult_e vkpt_shadow_map_render(struct RICmd *cmd_buf, float* view_projection_matrix,
	uint32_t static_offset, uint32_t num_static_verts,
	uint32_t dynamic_offset, uint32_t num_dynamic_verts,
	uint32_t transparent_offset, uint32_t num_transparent_verts);
struct RITextureView *vkpt_shadow_map_get_view(void);
void vkpt_shadow_map_setup(const sun_light_t* light, const float* bbox_min, const float* bbox_max,
	float* VP, float* depth_scale, bool random_sampling);
void vkpt_shadow_map_reset_instances(void);
void vkpt_shadow_map_add_instance(const float* model_matrix, const BufferResource_t* buffer, size_t vertex_offset, uint32_t prim_count);

int load_img(const char *name, image_t *image);
// Transparency module API

bool initialize_transparency(void);
void destroy_transparency(void);

void update_transparency(struct RICmd *command_buffer, const float* view_matrix,
	const particle_t* particles, int particle_num, const entity_t* entities, int entity_num);

typedef enum {
	VKPT_TRANSPARENCY_PARTICLES,
	VKPT_TRANSPARENCY_SPRITES,

	VKPT_TRANSPARENCY_COUNT
} vkpt_transparency_t;

void vkpt_get_transparency_buffers(
	vkpt_transparency_t ttype, 
	BufferResource_t** vertex_buffer,
	uint64_t* vertex_offset, 
	BufferResource_t** index_buffer,
	uint64_t* index_offset,
	uint32_t* num_vertices,
	uint32_t* num_indices);
void vkpt_get_beam_aabb_buffer(
	BufferResource_t** aabb_buffer,
	uint64_t* aabb_offset,
	uint32_t* num_aabbs);

BufferResource_t* vkpt_get_particle_color_buffer(void); // vec4 each
BufferResource_t* vkpt_get_beam_color_buffer(void);     // vec4 each
BufferResource_t* vkpt_get_beam_intersect_buffer(void); // 3 uvec4 each
BufferResource_t* vkpt_get_sprite_info_buffer(void);    // uvec2 each
void get_transparency_counts(int* particle_num, int* beam_num, int* sprite_num);
void vkpt_build_beam_lights(light_poly_t* light_list, int* num_lights, int max_lights, bsp_t *bsp, entity_t* entities, int num_entites, float adapted_luminance);
bool vkpt_build_cylinder_light(light_poly_t* light_list, int* num_lights, int max_lights, bsp_t *bsp, vec3_t begin, vec3_t end, vec3_t color, float radius);
bool get_triangle_off_center(const float* positions, float* center, float* anti_center, float offset);

enum RIResult_e vkpt_initialize_god_rays(void);
enum RIResult_e vkpt_destroy_god_rays(void);
enum RIResult_e vkpt_god_rays_create_pipelines(void);
enum RIResult_e vkpt_god_rays_destroy_pipelines(void);
bool vkpt_god_rays_enabled(const sun_light_t* sun_light);
void vkpt_record_god_rays_trace_command_buffer(struct RICmd *command_buffer, int pass);
void vkpt_record_god_rays_filter_command_buffer(struct RICmd *command_buffer);
void vkpt_god_rays_prepare_ubo(
	QVKUniformBuffer_t * ubo, 
	const aabb_t* world_aabb,
	const float* proj, 
	const float* view, 
	const float* shadowmap_viewproj, 
	float shadowmap_depth_scale);

void vkpt_freecam_reset(void);
void vkpt_freecam_update(float frame_time);
void vkpt_reset_history(void);

typedef struct maliasframe_s {
    vec3_t  scale;
    vec3_t  translate;
    vec3_t  bounds[2];
    vec_t   radius;
} maliasframe_t;

typedef struct maliasmesh_s {
    int             numverts;
    int             numtris;
    int             numindices;
    int             numskins;
    int             tri_offset; /* offset in vertex buffer on device */
    int             *indices;
    vec3_t          *positions;
    vec3_t          *normals;
    vec2_t          *tex_coords;
	vec3_t          *tangents;
	uint32_t        *blend_indices; // iqm only
	uint32_t        *blend_weights; // iqm only
	struct pbr_material_s **materials;
	bool            handedness;
} maliasmesh_t;

// needed for model.c
#define TESS_MAX_VERTICES   16384
#define TESS_MAX_INDICES    (3 * TESS_MAX_VERTICES)

#define QGL_INDEX_TYPE  GLuint

typedef struct {
    color_t     colors[2]; // 0 - actual color, 1 - transparency (for text drawing)
    float scale;
	float alpha_scale;
} drawStatic_t;

// Performance marker debug labels
extern const char *perf_marker_labels[NUM_PROFILER_ENTRIES];

static inline void begin_perf_marker(struct RICmd *command_buffer, int index)
{
	RI_CHECK(vkpt_profiler_query(command_buffer, index, PROFILER_START));

	ri_cmd_begin_label(command_buffer, perf_marker_labels[index]);
}

static inline void end_perf_marker(struct RICmd *command_buffer, int index)
{
	ri_cmd_end_label(command_buffer);

	RI_CHECK(vkpt_profiler_query(command_buffer, index, PROFILER_STOP));
}

#define BEGIN_PERF_MARKER(command_buffer, name)  begin_perf_marker(command_buffer, name)
#define END_PERF_MARKER(command_buffer, name)    end_perf_marker(command_buffer, name)

void R_SetClipRect_RTX(const clipRect_t *clip);
void R_ClearColor_RTX(void);
void R_SetAlpha_RTX(float alpha);
void R_SetAlphaScale_RTX(float alpha);
void R_SetColor_RTX(uint32_t color);
void R_LightPoint_RTX(const vec3_t origin, vec3_t light);
void R_SetScale_RTX(float scale);
void R_DrawStretchPic_RTX(int x, int y, int w, int h, qhandle_t pic);
void R_DrawKeepAspectPic_RTX(int x, int y, int w, int h, qhandle_t pic);
void R_DrawPic_RTX(int x, int y, qhandle_t pic);
void R_DrawStretchRaw_RTX(int x, int y, int w, int h);
void R_UpdateRawPic_RTX(int pic_w, int pic_h, const uint32_t *pic);
void R_DiscardRawPic_RTX(void);
void R_TileClear_RTX(int x, int y, int w, int h, qhandle_t pic);
void R_DrawFill8_RTX(int x, int y, int w, int h, int c);
void R_DrawFill32_RTX(int x, int y, int w, int h, uint32_t color);
void R_DrawChar_RTX(int x, int y, int flags, int c, qhandle_t font);
int R_DrawString_RTX(int x, int y, int flags, size_t maxlen, const char *s, qhandle_t font);
bool R_InterceptKey_RTX(unsigned key, bool down);

void IMG_Load_RTX(image_t *image, byte *pic);
void IMG_Unload_RTX(image_t *image);
void IMG_ReadPixels_RTX(screenshot_t *s);
void IMG_ReadPixelsHDR_RTX(screenshot_t *s);

int MOD_LoadMD2_RTX(model_t *model, const void *rawdata, size_t length, const char* mod_name);
int MOD_LoadMD3_RTX(model_t* model, const void* rawdata, size_t length, const char* mod_name);
int MOD_LoadIQM_RTX(model_t *model, const void *rawdata, size_t length, const char* mod_name);
void MOD_Reference_RTX(model_t *model);

bool vkpt_debugdraw_supported(void);
void vkpt_debugdraw_addtext(const vec3_t origin, const vec3_t angles, const char *text, float size, uint32_t color, uint32_t time, bool depth_test);
bool vkpt_debugdraw_have(void);
void vkpt_debugdraw_draw(struct RICmd *cmd_buf);
enum RIResult_e vkpt_debugdraw_create(void);
enum RIResult_e vkpt_debugdraw_create_pipelines(void);
void vkpt_debugdraw_prepare(void);
struct RITextureView *vpkt_debugdraw_imageview(void);
enum RIResult_e vkpt_debugdraw_destroy(void);
enum RIResult_e vkpt_debugdraw_destroy_pipelines(void);

#endif  /*__VKPT_H__*/
