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

/* Acceleration structures on RI: an RIAccelStructure with the storage Vulkan
 * needs for it, and the scratch memory all builds share. */
#ifndef VKPT_ACCEL_H_
#define VKPT_ACCEL_H_

#include <stdbool.h>
#include <stdint.h>

#include "ri_types.h"
#include "ri_buffer.h"
#include "ri_descriptor.h"

struct RICmd;

typedef struct vkpt_accel_s {
	struct RIAccelStructure as;
	struct RIBuffer storage; // empty on Metal, whose structures own their memory
	uint64_t scratch_size;   // what a build takes
} vkpt_accel_t;

bool vkpt_accel_scratch_create(void);
void vkpt_accel_scratch_destroy(void);

/* `geometries` describes the layout of a bottom-level structure and is NULL for a
 * top-level one; `count` is the number of geometries or the most instances. */
bool vkpt_accel_create(vkpt_accel_t *accel, enum RIAccelStructureType_e type, uint32_t flags,
	const struct RIAccelGeometryDesc *geometries, uint32_t count, const char *name);
void vkpt_accel_destroy(vkpt_accel_t *accel);
bool vkpt_accel_is_empty(const vkpt_accel_t *accel);
/* What an instance record refers to the structure by. */
uint64_t vkpt_accel_address(const vkpt_accel_t *accel);

/* Builds are collected and recorded together, each with its own part of the
 * scratch memory. A flush makes them visible to later builds and to ray queries.
 * `geometries` must stay valid until the flush, which happens on its own when a
 * build no longer fits. */
void vkpt_accel_build_blas(struct RICmd *cmd, vkpt_accel_t *accel,
	const struct RIAccelGeometryDesc *geometries, uint32_t num_geometries);
void vkpt_accel_build_tlas(struct RICmd *cmd, vkpt_accel_t *accel,
	struct RIBuffer *instances, uint64_t offset, uint32_t num_instances);
void vkpt_accel_flush_builds(struct RICmd *cmd);

/* `num_prims` unindexed triangles of tightly packed positions. */
struct RIAccelGeometryDesc vkpt_accel_triangles(struct RIBuffer *positions, uint64_t offset, uint32_t num_prims);

#endif /* VKPT_ACCEL_H_ */
