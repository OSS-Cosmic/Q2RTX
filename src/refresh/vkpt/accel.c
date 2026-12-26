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
#include "accel.h"
#include "ri_barrier.h"
#include "ri_command.h"
#include "ri_device.h"

#include <assert.h>

#define SCRATCH_SIZE (1 << 25)
#define MAX_PENDING_BUILDS 32

static struct RIBuffer scratch;

static struct {
	struct RIBuildBlasDesc blas[MAX_PENDING_BUILDS];
	struct RIBuildTlasDesc tlas[MAX_PENDING_BUILDS];
	uint32_t num_blas;
	uint32_t num_tlas;
	uint64_t scratch_used;
} pending;

static uint64_t scratch_align(uint64_t offset)
{
	const uint32_t alignment = vkpt_ri_device()->physicalAdapter.accelerationStructureScratchOffsetAlignment;
	return align(offset, max(alignment, 256));
}

static struct RIBuffer create_buffer(uint64_t size, uint32_t usage, const char *name)
{
	const struct RIBufferDesc desc = {
		.size = size, .usage = usage, .location = RI_MEMORY_DEVICE, .alignment = 256,
	};
	struct RIBuffer buffer = ri_buffer_create(vkpt_ri_device(), &desc, 0);
	if (!ri_buffer_is_empty(&buffer))
		ri_buffer_set_debug_object_name(&buffer, vkpt_ri_device(), name);
	return buffer;
}

bool vkpt_accel_scratch_create(void)
{
	memset(&pending, 0, sizeof(pending));
	scratch = create_buffer(SCRATCH_SIZE, RI_BUFFER_USAGE_SCRATCH | RI_BUFFER_USAGE_DEVICE_ADDRESS, "accel scratch");
	return !ri_buffer_is_empty(&scratch);
}

void vkpt_accel_scratch_destroy(void)
{
	ri_buffer_dispose(&scratch, vkpt_ri_device());
	memset(&scratch, 0, sizeof(scratch));
}

bool vkpt_accel_create(vkpt_accel_t *accel, enum RIAccelStructureType_e type, uint32_t flags,
	const struct RIAccelGeometryDesc *geometries, uint32_t count, const char *name)
{
	struct RIDevice *dev = vkpt_ri_device();
	struct RIAccelStructureDesc desc = {
		.type = type, .flags = flags, .geometryOrInstanceNum = count, .geometries = geometries,
	};

	memset(accel, 0, sizeof(*accel));
	ri_accel_structure_desc_get_memory_reqs(&desc, dev, &desc.storageSize, &accel->scratch_size, NULL);

	if (accel->scratch_size > SCRATCH_SIZE)
	{
		Com_WPrintf("Acceleration structure '%s' needs %llu bytes of scratch memory to build, only %d are available.\n",
			name, (unsigned long long)accel->scratch_size, SCRATCH_SIZE);
		return false;
	}

	if (!VKPT_USE_METAL)
	{
		accel->storage = create_buffer(desc.storageSize,
			RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE | RI_BUFFER_USAGE_DEVICE_ADDRESS, name);
		if (ri_buffer_is_empty(&accel->storage))
			return false;
		desc.storage = &accel->storage;
	}

	if (ri_accel_structure_init(&accel->as, dev, &desc) != RI_SUCCESS)
	{
		Com_EPrintf("Failed to create acceleration structure '%s'\n", name);
		vkpt_accel_destroy(accel);
		return false;
	}
	ri_accel_structure_set_debug_object_name(&accel->as, dev, name);
	return true;
}

void vkpt_accel_destroy(vkpt_accel_t *accel)
{
	if (!ri_accel_structure_is_empty(&accel->as))
		ri_accel_structure_dispose(&accel->as, vkpt_ri_device());
	if (!ri_buffer_is_empty(&accel->storage))
		ri_buffer_dispose(&accel->storage, vkpt_ri_device());
	memset(accel, 0, sizeof(*accel));
}

bool vkpt_accel_is_empty(const vkpt_accel_t *accel)
{
	return ri_accel_structure_is_empty(&accel->as);
}

uint64_t vkpt_accel_address(const vkpt_accel_t *accel)
{
	return ri_accel_structure_get_device_address(&accel->as, vkpt_ri_device());
}

static uint64_t reserve_scratch(struct RICmd *cmd, uint64_t size, uint32_t num_builds)
{
	uint64_t offset = scratch_align(pending.scratch_used);
	if (num_builds == MAX_PENDING_BUILDS || offset + size > SCRATCH_SIZE)
	{
		vkpt_accel_flush_builds(cmd);
		offset = 0;
	}
	pending.scratch_used = offset + size;
	return offset;
}

void vkpt_accel_build_blas(struct RICmd *cmd, vkpt_accel_t *accel,
	const struct RIAccelGeometryDesc *geometries, uint32_t num_geometries)
{
	const uint64_t offset = reserve_scratch(cmd, accel->scratch_size, pending.num_blas);

	pending.blas[pending.num_blas++] = (struct RIBuildBlasDesc) {
		.dst = &accel->as,
		.mode = RI_ACCEL_BUILD_MODE_BUILD,
		.geometries = geometries,
		.geometryNum = num_geometries,
		.scratchBuffer = &scratch,
		.scratchOffset = offset,
	};
}

void vkpt_accel_build_tlas(struct RICmd *cmd, vkpt_accel_t *accel,
	struct RIBuffer *instances, uint64_t offset, uint32_t num_instances)
{
	const uint64_t scratch_offset = reserve_scratch(cmd, accel->scratch_size, pending.num_tlas);

	pending.tlas[pending.num_tlas++] = (struct RIBuildTlasDesc) {
		.dst = &accel->as,
		.mode = RI_ACCEL_BUILD_MODE_BUILD,
		.instanceNum = num_instances,
		.instanceBuffer = instances,
		.instanceOffset = offset,
		.scratchBuffer = &scratch,
		.scratchOffset = scratch_offset,
	};
}

void vkpt_accel_flush_builds(struct RICmd *cmd)
{
	struct RIDevice *dev = vkpt_ri_device();

	if (pending.num_blas)
		ri_cmd_build_blas(cmd, dev, pending.blas, pending.num_blas);
	if (pending.num_tlas)
		ri_cmd_build_tlas(cmd, dev, pending.tlas, pending.num_tlas);

	if (pending.num_blas || pending.num_tlas)
	{
		// The scratch memory is written by the next builds, too.
		ri_cmd_memory_barrier(cmd, ri_memory_barrier(
			RI_RESOURCE_STATE_ACCEL_WRITE | RI_RESOURCE_STATE_ACCEL_READ,
			RI_RESOURCE_STATE_ACCEL_WRITE | RI_RESOURCE_STATE_ACCEL_READ,
			RI_STAGE_ACCEL_BUILD, RI_STAGE_ACCEL_BUILD | RI_STAGE_COMPUTE));
	}

	pending.num_blas = 0;
	pending.num_tlas = 0;
	pending.scratch_used = 0;
}

struct RIAccelGeometryDesc vkpt_accel_triangles(struct RIBuffer *positions, uint64_t offset, uint32_t num_prims)
{
	return (struct RIAccelGeometryDesc) {
		.type = RI_ACCEL_GEOMETRY_TYPE_TRIANGLES,
		.triangles = {
			.vertexBuffer = positions,
			.vertexOffset = offset,
			.vertexNum = num_prims * 3,
			.vertexStride = 3 * sizeof(float),
			.vertexFormat = RI_FORMAT_RGB32_SFLOAT,
		},
	};
}
