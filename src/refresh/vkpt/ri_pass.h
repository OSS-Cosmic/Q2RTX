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

/* A compute pass on RI: one Slang entry point that sees the scene the way
 * slang/Q2Scene.slang declares it. Binding a pass binds the whole scene (the
 * gBindless block, the uniform, light and shared buffers, the frame images as
 * storage images) by name; what the shader does not use is skipped. */
#ifndef VKPT_RI_PASS_H_
#define VKPT_RI_PASS_H_

#include <stdint.h>

#include "ri_types.h"
#include "ri_barrier.h"
#include "ri_buffer.h"
#include "ri_descriptor.h"
#include "ri_command.h"
#include "ri_program.h"

typedef struct vkpt_pass_s {
	struct RIProgram program;
	const char *entry; /* NULL when not loaded */
} vkpt_pass_t;

/* `entry` names both the entry point and the shader file. It must outlive the pass. */
void vkpt_pass_load(vkpt_pass_t *pass, const char *entry);
void vkpt_pass_unload(vkpt_pass_t *pass);

/* Binds the pipeline, the scene, and the pass's own resources. */
void vkpt_pass_bind(vkpt_pass_t *pass, struct RICmd *cmd,
	const struct RIProgramDescriptorBinding *own, uint32_t num_own);
void vkpt_pass_push_constants(vkpt_pass_t *pass, struct RICmd *cmd, const void *data, uint32_t size);
/* Followed by vkpt_compute_barrier. */
void vkpt_pass_dispatch(struct RICmd *cmd, uint32_t x, uint32_t y, uint32_t z);

/* Everything compute shaders wrote becomes visible to later compute shaders. */
void vkpt_compute_barrier(struct RICmd *cmd);

/* A whole buffer as a (RW)StructuredBuffer of `stride`-sized elements. */
struct RIDescriptor vkpt_structured_buffer(BufferResource_t *buf, uint32_t stride);

#endif /* VKPT_RI_PASS_H_ */
