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

#ifndef  __VK_UTIL_H__
#define  __VK_UTIL_H__

#include "ri_types.h"
#include "ri_buffer.h"

#ifdef __cplusplus
extern "C" {
#endif

char * sgets(char * str, int num, char const ** input);


// A buffer that shaders read and write as a structured buffer.
#define VKPT_BUFFER_USAGE_STORAGE (RI_BUFFER_USAGE_SHADER_RESOURCE | RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE)

typedef struct BufferResource_s {
	struct RIBuffer ri;
	uint64_t address; // with RI_BUFFER_USAGE_DEVICE_ADDRESS
	size_t size;
	int is_mapped;
} BufferResource_t;

enum RIResult_e
buffer_create(
		BufferResource_t *buf,
		uint64_t size,
		uint32_t usage, // RI_BUFFER_USAGE_*
		enum RIMemoryLocation_e location);
enum RIResult_e buffer_destroy(BufferResource_t *buf);
void *buffer_map(BufferResource_t *buf);
void buffer_unmap(BufferResource_t *buf);

void buffer_attach_name(BufferResource_t *buf, const char *name);


static inline size_t align(size_t x, size_t alignment)
{
	return (x + (alignment - 1)) & ~(alignment - 1);
}


#ifdef __cplusplus
}
#endif

#endif  /*__VK_UTIL_H__*/
