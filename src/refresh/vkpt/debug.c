/*
Copyright (C) 1997-2001 Id Software, Inc.
Copyright (C) 2024-2025 Frank Richter
Copyright (C) 2024-2025 Andrey Nazarov
Copyright (C) 2024-2025 Jonathan "Paril" Barkley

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
#include "ri_program_helpers.h"
#include "shared/list.h"
#include "refresh/debug.h"

static cvar_t *vkpt_debug_linewidth;
static cvar_t *vkpt_debug_distfrac;

static vkpt_lazy_image_t lazy_image_debug_line;
static struct RIProgram program_debug_line;

static uint64_t debug_lines_drawn;

// DebugLine in slang/DebugLine.slang
typedef struct {
	vec3_t start;
	uint32_t color;
	vec3_t end;
	uint32_t padding;
} debug_line_t;

static BufferResource_t debug_line_buffers[MAX_FRAMES_IN_FLIGHT];

bool vkpt_debugdraw_supported(void)
{
	return true;
}

void vkpt_debugdraw_addtext(const vec3_t origin, const vec3_t angles, const char *text,
							float size, uint32_t color, uint32_t time, bool depth_test)
{
	// The text faces the viewer, who is unknown before the first frame.
	if (!vkpt_refdef.fd)
		return;

	R_AddDebugText_Lines(vkpt_refdef.fd->vieworg, origin, angles, text, size, color, time, depth_test);
}

static inline void mult_matrix_vector3(vec3_t v, const mat4_t a, const vec3_t b)
{
	vec4_t b4 = {b[0], b[1], b[2], 1.f};
	vec4_t v4;
	mult_matrix_vector(v4, a, b4);
	v[0] = v4[0];
	v[1] = v4[1];
	v[2] = v4[2];
}

// Clip line A->B to 'near' plane (points to +Z, small distance from the origin)
static inline bool intersect_z_near(vec3_t a, vec3_t b)
{
	const float clip_z = vkpt_refdef.z_near;

	// Simple cases
	bool a_vis = a[2] >= clip_z;
	bool b_vis = b[2] >= clip_z;
	if (a_vis == b_vis)
		return a_vis;

	vec3_t dir;
	VectorSubtract(b, a, dir);
	float t = (a[2] - clip_z) / (-dir[2]);
	vec3_t intersect_p;
	VectorMA(a, t, dir, intersect_p);
	if (!a_vis)
		VectorCopy(intersect_p, a);
	else
		VectorCopy(intersect_p, b);
	return true;
}

static void VKPT_DrawDebugLines(struct RICmd *cmd_buf)
{
	if (LIST_EMPTY(&r_debug_lines_active))
		return;

	struct RIDevice *dev = vkpt_ri_device();
	BufferResource_t *line_buf = &debug_line_buffers[qvk.current_frame_index];
	debug_line_t *lines = buffer_map(line_buf);

	r_debug_line_t *l, *next;
	uint32_t num_lines = 0;
	LIST_FOR_EACH_SAFE(r_debug_line_t, l, next, &r_debug_lines_active, entry) {
		vec3_t view_start, view_end;
		mult_matrix_vector3(view_start, vkpt_refdef.view_matrix, l->start);
		mult_matrix_vector3(view_end, vkpt_refdef.view_matrix, l->end);
		if (!intersect_z_near(view_start, view_end))
			// Cull line behind camera.
			continue;
		if (!l->depth_test) {
			// Negative Z coord indicates disabled depth testing
			view_start[2] = -view_start[2];
			view_end[2] = -view_end[2];
		}
		debug_line_t *line = &lines[num_lines++];
		VectorCopy(view_start, line->start);
		VectorCopy(view_end, line->end);
		line->color = LittleLong(l->color.u32);

		if (!l->time) { // one-frame render
			List_Remove(&l->entry);
			List_Insert(&r_debug_lines_free, &l->entry);
		}
	}

	buffer_unmap(line_buf);

	const struct RIRenderingAttachment color = {
		.view = lazy_image_debug_line.view,
		.loadOp = RI_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = RI_ATTACHMENT_STORE_OP_STORE,
	};
	const struct RIRect area = { .width = qvk.extent_unscaled.width, .height = qvk.extent_unscaled.height };
	const struct RIBeginRenderingDesc rendering = { .renderArea = area, .colorCount = 1, .colors = &color };
	const struct RIViewport viewport = {
		.y = (float)area.height, .width = (float)area.width, .height = -(float)area.height, .depthMax = 1.f,
	};

	struct RIGraphicsPipelineDesc pipeline = ri_graphics_pipeline_desc_default();
	pipeline.topology = RI_TOPOLOGY_TRIANGLE_STRIP;
	pipeline.raster.cullMode = RI_CULL_MODE_NONE;
	pipeline.depthStencil.depthTest = false;
	pipeline.depthStencil.depthWrite = false;
	pipeline.blendCount = 1;
	pipeline.blend[0] = ri_blend_attachment_desc_default();
	pipeline.blend[0].blendEnable = true;
	pipeline.blend[0].srcColor = RI_BLEND_SRC_ALPHA;
	pipeline.blend[0].srcAlpha = RI_BLEND_ONE;
	pipeline.blend[0].dstColor = pipeline.blend[0].dstAlpha = RI_BLEND_ONE_MINUS_SRC_ALPHA;
	pipeline.blend[0].colorOp = pipeline.blend[0].alphaOp = RI_BLEND_OP_ADD;
	pipeline.renderTarget.colorCount = 1;
	pipeline.renderTarget.colorFormats[0] = RI_FORMAT_RGBA8_UNORM;

	const struct RIProgramDescriptorBinding bindings[] = {
		ri_program_binding("gDebugLines", vkpt_structured_buffer(line_buf, sizeof(debug_line_t))),
		ri_program_binding("q2_global_ubo", vkpt_structured_buffer(vkpt_uniform_buffer_get(), sizeof(QVKUniformBuffer_t))),
	};
	const float line_width = max(vkpt_debug_linewidth->value, 1.f);

	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(&lazy_image_debug_line.texture,
		RI_RESOURCE_STATE_GENERAL, RI_RESOURCE_STATE_RENDER_TARGET_READ, 0, 0));
	ri_cmd_begin_rendering(cmd_buf, dev, &rendering);
	ri_cmd_set_viewport(cmd_buf, dev, &viewport);
	ri_cmd_set_scissor(cmd_buf, dev, &area);
	ri_program_bind_pipeline(&program_debug_line, dev, cmd_buf, 0, "debug lines", &pipeline);
	ri_program_bind_bindless_descriptor_set(&program_debug_line, cmd_buf, vkpt_textures_bindless_set(), 0,
		RI_BIND_POINT_GRAPHICS);
	ri_program_bind_descriptors(&program_debug_line, dev, cmd_buf, (uint32_t)qvk.frame_counter, bindings,
		LENGTH(bindings), RI_BIND_POINT_GRAPHICS);
	ri_cmd_set_push_constants(cmd_buf, dev, &program_debug_line, 0, sizeof(line_width), &line_width);
	if (num_lines)
		ri_cmd_draw(cmd_buf, dev, 4, num_lines, 0, 0);
	ri_cmd_end_rendering(cmd_buf, dev);
	ri_cmd_texture_barrier(cmd_buf, ri_texture_barrier(&lazy_image_debug_line.texture,
		RI_RESOURCE_STATE_RENDER_TARGET_READ, RI_RESOURCE_STATE_GENERAL, 0, 0));

	debug_lines_drawn = qvk.frame_counter;
}

bool vkpt_debugdraw_have(void)
{
	return !LIST_EMPTY(&r_debug_lines_active);
}

void vkpt_debugdraw_draw(struct RICmd *cmd_buf)
{
	VKPT_DrawDebugLines(cmd_buf);
}

enum RIResult_e vkpt_debugdraw_create(void)
{
	LOG_FUNC();

	vkpt_debug_linewidth = Cvar_Get("pt_debug_linewidth", "2", 0);
	vkpt_debug_distfrac = Cvar_Get("pt_debug_distfrac", "0.004", 0);

	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
		RI_CHECK(buffer_create(&debug_line_buffers[i], sizeof(debug_line_t) * MAX_DEBUG_LINES,
			VKPT_BUFFER_USAGE_STORAGE,
			RI_MEMORY_HOST_UPLOAD));
		buffer_attach_name(&debug_line_buffers[i], va("debug lines %d", i));
	}

	return RI_SUCCESS;
}

enum RIResult_e vkpt_debugdraw_create_pipelines(void)
{
	LOG_FUNC();

	const struct RIBindlessLayout scene = vkpt_textures_bindless_layout();
	ri_load_slang_graphics(vkpt_ri_device(), &program_debug_line, "debugLineVs", "debugLineFs",
		"debugLineVs", "debugLineFs", &scene, 1);

	return RI_SUCCESS;
}

// The image is only created once there are lines to draw.
void vkpt_debugdraw_prepare(void)
{
	vkpt_prepare_lazy_image(&lazy_image_debug_line, IMG_WIDTH_UNSCALED, IMG_HEIGHT_UNSCALED, RI_FORMAT_RGBA8_UNORM, "debug lines");
}

struct RITextureView *vpkt_debugdraw_imageview(void)
{
	return debug_lines_drawn == qvk.frame_counter && !ri_texture_view_is_empty(&lazy_image_debug_line.view)
		? &lazy_image_debug_line.view : NULL;
}

enum RIResult_e vkpt_debugdraw_destroy(void)
{
	LOG_FUNC();

	for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		buffer_destroy(&debug_line_buffers[i]);

	return RI_SUCCESS;
}

enum RIResult_e vkpt_debugdraw_destroy_pipelines(void)
{
	LOG_FUNC();

	ri_program_dispose(&program_debug_line, vkpt_ri_device());
	memset(&program_debug_line, 0, sizeof(program_debug_line));
	vkpt_destroy_lazy_image(&lazy_image_debug_line);

	return RI_SUCCESS;
}
