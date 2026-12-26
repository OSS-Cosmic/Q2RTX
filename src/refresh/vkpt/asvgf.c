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
#include "ri_pass.h"

enum {
	TAAU,
	CHECKERBOARD_INTERLEAVE,
	COMPOSITING,
	NUM_PASSES
};

static const char *const pass_entries[NUM_PASSES] = {
	[TAAU] = "taau",
	[CHECKERBOARD_INTERLEAVE] = "interleave",
	[COMPOSITING] = "compositing",
};
static vkpt_pass_t passes[NUM_PASSES];

enum RIResult_e
vkpt_asvgf_create_pipelines()
{
	for (int i = 0; i < NUM_PASSES; i++)
		vkpt_pass_load(&passes[i], pass_entries[i]);
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_asvgf_destroy_pipelines()
{
	for (int i = 0; i < NUM_PASSES; i++)
		vkpt_pass_unload(&passes[i]);
	return RI_SUCCESS;
}

enum RIResult_e
vkpt_compositing(struct RICmd *cmd_buf)
{
	BEGIN_PERF_MARKER(cmd_buf, PROFILER_COMPOSITING);

	vkpt_pass_bind(&passes[COMPOSITING], cmd_buf, NULL, 0);
	vkpt_pass_dispatch(cmd_buf,
		(qvk.gpu_slice_width + 15) / 16,
		(qvk.extent_render.height + 15) / 16,
		1);

	END_PERF_MARKER(cmd_buf, PROFILER_COMPOSITING);

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_interleave(struct RICmd *cmd_buf)
{
	BEGIN_PERF_MARKER(cmd_buf, PROFILER_INTERLEAVE);

	// dispatch using the image dimensions, not render dimensions - to clear the unused area with black color
	vkpt_pass_bind(&passes[CHECKERBOARD_INTERLEAVE], cmd_buf, NULL, 0);
	vkpt_pass_dispatch(cmd_buf,
		(qvk.extent_screen_images.width + 15) / 16,
		(qvk.extent_screen_images.height + 15) / 16,
		1);

	END_PERF_MARKER(cmd_buf, PROFILER_INTERLEAVE);

	return RI_SUCCESS;
}

enum RIResult_e vkpt_taa(struct RICmd *cmd_buf)
{
	vkpt_extent_t dispatch_size = qvk.extent_taa_output;

	if (dispatch_size.width < qvk.extent_taa_images.width)
		dispatch_size.width += 8;

	if (dispatch_size.height < qvk.extent_taa_images.height)
		dispatch_size.height += 8;

	BEGIN_PERF_MARKER(cmd_buf, PROFILER_ASVGF_TAA);

	vkpt_pass_bind(&passes[TAAU], cmd_buf, NULL, 0);
	vkpt_pass_dispatch(cmd_buf,
		(dispatch_size.width + 15) / 16,
		(dispatch_size.height + 15) / 16,
		1);

	END_PERF_MARKER(cmd_buf, PROFILER_ASVGF_TAA);

	return RI_SUCCESS;
}
