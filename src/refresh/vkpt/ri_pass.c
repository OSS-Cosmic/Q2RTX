/*
Copyright (C) 2021, NVIDIA CORPORATION. All rights reserved.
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

#include "vkpt.h"
#include "ri_host.h"
#include "ri_pass.h"
#include "ri_program_helpers.h"
#include "slang/Q2SceneBindings.h"

#include <assert.h>

void vkpt_pass_load(vkpt_pass_t *pass, const char *entry)
{
	const struct RIBindlessLayout external = vkpt_textures_bindless_layout();

	memset(pass, 0, sizeof(*pass));
	ri_load_slang_compute(vkpt_ri_device(), &pass->program, entry, entry, &external, 1);
	pass->entry = entry;
}

void vkpt_pass_unload(vkpt_pass_t *pass)
{
	if (pass->entry)
		ri_program_dispose(&pass->program, vkpt_ri_device());
	memset(pass, 0, sizeof(*pass));
}

struct RIDescriptor vkpt_structured_buffer(BufferResource_t *buf, uint32_t stride)
{
	struct RIDescriptor none = { 0 };
	if (ri_buffer_is_empty(&buf->ri))
		return none;
	return ri_descriptor_storage_buffer(vkpt_ri_device(), &buf->ri, 0, buf->size, stride, false, true);
}

void vkpt_pass_bind(vkpt_pass_t *pass, struct RICmd *cmd,
	const struct RIProgramDescriptorBinding *own, uint32_t num_own)
{
	struct RIDevice *dev = vkpt_ri_device();
	struct RIProgramDescriptorBinding bindings[NUM_VKPT_IMAGES + 32];
	uint32_t num = 0;

	bindings[num++] = ri_program_binding("q2_global_ubo",
		vkpt_structured_buffer(vkpt_uniform_buffer_get(), sizeof(QVKUniformBuffer_t)));
	bindings[num++] = ri_program_binding("q2_instance_buffer",
		vkpt_structured_buffer(vkpt_instance_buffer_get(), sizeof(InstanceBuffer)));
	bindings[num++] = ri_program_binding("q2_light_buffer",
		vkpt_structured_buffer(&qvk.buf_light, sizeof(LightBuffer)));
	bindings[num++] = ri_program_binding("q2_sun_color_buffer",
		vkpt_structured_buffer(&qvk.buf_sun_color, sizeof(SunColorBuffer)));
	bindings[num++] = ri_program_binding("q2_tonemap_buffer",
		vkpt_structured_buffer(&qvk.buf_tonemap, sizeof(ToneMappingBuffer)));
	bindings[num++] = ri_program_binding("q2_readback",
		vkpt_structured_buffer(&qvk.buf_readback, sizeof(ReadbackBuffer)));

#define IMG_DO(_name, _binding, ...) \
	bindings[num++] = ri_program_binding("IMG_" #_name, \
		ri_descriptor_storage_image(dev, vkpt_frame_image_storage_view(_binding)));
	LIST_IMAGES
	LIST_IMAGES_A_B
#undef IMG_DO

	assert(num + num_own <= LENGTH(bindings));
	for (uint32_t i = 0; i < num_own; i++)
		bindings[num++] = own[i];

	ri_program_bind_compute_pipeline(&pass->program, dev, cmd, 0, pass->entry);
	ri_program_bind_bindless_descriptor_set(&pass->program, cmd, vkpt_textures_bindless_set(), 0,
		RI_BIND_POINT_COMPUTE);
	ri_program_bind_descriptors(&pass->program, dev, cmd, (uint32_t)qvk.frame_counter, bindings, num,
		RI_BIND_POINT_COMPUTE);
}

void vkpt_pass_push_constants(vkpt_pass_t *pass, struct RICmd *cmd, const void *data, uint32_t size)
{
	ri_cmd_set_push_constants(cmd, vkpt_ri_device(), &pass->program, 0, size, data);
}

void vkpt_pass_dispatch(struct RICmd *cmd, uint32_t x, uint32_t y, uint32_t z)
{
	ri_cmd_dispatch(cmd, vkpt_ri_device(), x, y, z);
	vkpt_compute_barrier(cmd);
}

void vkpt_compute_barrier(struct RICmd *cmd)
{
	/* GENERAL: the frame images are also read as sampled images. */
	ri_cmd_memory_barrier(cmd, ri_memory_barrier(RI_RESOURCE_STATE_UNORDERED_ACCESS,
		RI_RESOURCE_STATE_GENERAL, RI_STAGE_COMPUTE, RI_STAGE_COMPUTE));
}
