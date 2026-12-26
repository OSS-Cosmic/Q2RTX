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
#include "ri_host.h"
#include "ri_barrier.h"
#include "ri_command.h"
#include "ri_descriptor.h"

#include <assert.h>

/* What a frame uploads for its shaders: a staging buffer per frame in flight, and
 * the copy the GPU reads. */
typedef struct {
	const char *name;
	const void *data; // in vkpt_refdef
	size_t size;
	BufferResource_t staging[MAX_FRAMES_IN_FLIGHT];
	BufferResource_t device;
} uniform_data_t;

static uniform_data_t globals = {
	.name = "uniform buffer",
	.data = &vkpt_refdef.uniform_buffer,
	.size = sizeof(QVKUniformBuffer_t),
};
static uniform_data_t instances = {
	.name = "instance buffer",
	.data = &vkpt_refdef.uniform_instance_buffer,
	.size = sizeof(InstanceBuffer),
};
static uniform_data_t *const uniforms[] = { &globals, &instances };

BufferResource_t *vkpt_uniform_buffer_get(void) { return &globals.device; }
BufferResource_t *vkpt_instance_buffer_get(void) { return &instances.device; }

enum RIResult_e
vkpt_uniform_buffer_create()
{
	for (int u = 0; u < LENGTH(uniforms); u++)
	{
		uniform_data_t *uniform = uniforms[u];

		for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
		{
			RI_CHECK(buffer_create(&uniform->staging[i], uniform->size, RI_BUFFER_USAGE_TRANSFER_SRC,
				RI_MEMORY_HOST_UPLOAD));
			buffer_attach_name(&uniform->staging[i], va("%s staging %d", uniform->name, i));
		}

		RI_CHECK(buffer_create(&uniform->device, uniform->size,
			RI_BUFFER_USAGE_CONSTANT_BUFFER | VKPT_BUFFER_USAGE_STORAGE | RI_BUFFER_USAGE_TRANSFER_DST,
			RI_MEMORY_DEVICE));
		buffer_attach_name(&uniform->device, uniform->name);
	}

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_uniform_buffer_destroy()
{
	for (int u = 0; u < LENGTH(uniforms); u++)
	{
		for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++)
			buffer_destroy(&uniforms[u]->staging[i]);
		buffer_destroy(&uniforms[u]->device);
	}

	return RI_SUCCESS;
}

enum RIResult_e
vkpt_uniform_buffer_upload_to_staging()
{
	for (int u = 0; u < LENGTH(uniforms); u++)
	{
		BufferResource_t *staging = &uniforms[u]->staging[qvk.current_frame_index];

		void *mapped = buffer_map(staging);
		assert(mapped);
		if (!mapped)
			return RI_FAIL;

		memcpy(mapped, uniforms[u]->data, uniforms[u]->size);
		buffer_unmap(staging);
	}

	return RI_SUCCESS;
}

void
vkpt_uniform_buffer_copy_from_staging(struct RICmd *cmd_buf)
{
	struct RIDevice *dev = vkpt_ri_device();

	for (int u = 0; u < LENGTH(uniforms); u++)
	{
		uniform_data_t *uniform = uniforms[u];

		ri_cmd_copy_buffer(cmd_buf, dev, &uniform->staging[qvk.current_frame_index].ri, 0,
			&uniform->device.ri, 0, uniform->size);
		ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&uniform->device.ri, RI_RESOURCE_STATE_COPY_DST,
			RI_RESOURCE_STATE_CONSTANT_BUFFER | RI_RESOURCE_STATE_STORAGE_READ, RI_STAGE_COPY, RI_STAGE_COMPUTE));
	}
}
