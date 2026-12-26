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

#include "shared/shared.h"
#include "vk_util.h"
#include "vkpt.h"
#include "ri_host.h"

#include <assert.h>

char * sgets(char * str, int num, char const ** input)
{
    char const *next = *input;
    int  numread = 0;
    while (numread + 1 < num && *next) {
        int isnewline = (*next == '\n');
        *str++ = *next++;
        numread++;
        if (isnewline)
            break;
    }
    if (numread == 0)
        return NULL;  // "eof"
    *str = '\0';
    *input = next;
    return str;
}

enum RIResult_e
buffer_create(
		BufferResource_t *buf,
		uint64_t size,
		uint32_t usage,
		enum RIMemoryLocation_e location)
{
	assert(size > 0);
	assert(buf);

	struct RIBufferDesc desc = { .size = size, .usage = usage, .location = location };

	// Acceleration structure scratch memory is addressed from the start of its
	// buffer, and needs up to 256 bytes of alignment.
	if (desc.usage & RI_BUFFER_USAGE_DEVICE_ADDRESS)
		desc.alignment = 256;

	memset(buf, 0, sizeof(*buf));
	buf->ri = ri_buffer_create(vkpt_ri_device(), &desc, 0);
	if (ri_buffer_is_empty(&buf->ri))
		return RI_FAIL;

	buf->size = size;
	if (desc.usage & RI_BUFFER_USAGE_DEVICE_ADDRESS) {
		buf->address = ri_buffer_get_device_handle(&buf->ri, vkpt_ri_device());
		assert(buf->address);
	}

	return RI_SUCCESS;
}

enum RIResult_e
buffer_destroy(BufferResource_t *buf)
{
	assert(!buf->is_mapped);
	ri_buffer_dispose(&buf->ri, vkpt_ri_device());
	memset(buf, 0, sizeof(*buf));

	return RI_SUCCESS;
}

// Host-visible buffers stay mapped; map and unmap bracket the host's access.
void *
buffer_map(BufferResource_t *buf)
{
	assert(!buf->is_mapped);
	assert(buf->ri.mappedAddress);
	buf->is_mapped = 1;
	ri_buffer_invalidate_mapped_range(&buf->ri, vkpt_ri_device(), 0, 0);
	return buf->ri.mappedAddress;
}

void
buffer_unmap(BufferResource_t *buf)
{
	assert(buf->is_mapped);
	buf->is_mapped = 0;
	ri_buffer_flush_mapped_range(&buf->ri, vkpt_ri_device(), 0, 0);
}

void buffer_attach_name(BufferResource_t *buf, const char *name)
{
	ri_buffer_set_debug_object_name(&buf->ri, vkpt_ri_device(), name);
}

