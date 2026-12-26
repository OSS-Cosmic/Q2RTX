/*
Copyright (C) 2018 Christoph Schied
Copyright (C) 2019-2021, NVIDIA CORPORATION. All rights reserved.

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

#ifndef _VERTEX_BUFFER_H_
#define _VERTEX_BUFFER_H_

#include "shader_structs.h"

#define MAX_LIGHT_LISTS         (1 << 14)
#define MAX_LIGHT_LIST_NODES    (1 << 19)
#define LIGHT_COUNT_HISTORY     3 // one for previous frame rendered, one for current frame rendering, one for upload

#define MAX_IQM_MATRICES        32768

#define MAX_LIGHT_POLYS         4096
#define LIGHT_POLY_VEC4S        4
#define MATERIAL_UINTS          6

// should match the same constant declared in material.h
#define MAX_PBR_MATERIALS      4096

#define LIGHT_TEXTURE_SCALE     0

#define ALIGN_SIZE_4(x, n)  ((x * n + 3) & (~3))


#define VERTEX_BUFFER_WORLD 0
#define VERTEX_BUFFER_INSTANCED 1
#define VERTEX_BUFFER_FIRST_MODEL 2


// A structure that is used in primitive buffers to store complete information about one triangle. 
// Its size is 8x float4 or 128 bytes to align with GPU cache lines.
// Path tracing accesses the primitive information in a very incoherent way, where every thread
// is likely to read a different primitive. Packing the info into one struct should reduce the
// total traffic from video memory by reading entire cache lines instead of sparse values from
// different buffers.
BEGIN_SHADER_STRUCT( VboPrimitive )
{
	vec3 pos0;
	uint material_id;

	vec3 pos1;
	int cluster;

	vec3 pos2;
	uint shell;

	uvec3 normals;
	uint instance;

	uvec3 tangents;
	/* packed half2x16, with emissive in x component/low 16 bits and
	 * alpha in y component/high 16 bits */
	uint emissive_and_alpha;

	vec2 uv0;
	vec2 uv1;
	vec2 uv2;
	uvec2 custom0;  // The custom fields store motion for instanced meshes in the animated buffer,
	uvec2 custom1;  // or blend indices and weights for skinned meshes before they're animated.
	uvec2 custom2;
}
END_SHADER_STRUCT( VboPrimitive )


BEGIN_SHADER_STRUCT( LightBuffer )
{
	uint material_table[MAX_PBR_MATERIALS * MATERIAL_UINTS];
	vec4 light_polys[MAX_LIGHT_POLYS * LIGHT_POLY_VEC4S];
	uint light_list_offsets[MAX_LIGHT_LISTS];
	uint light_list_lights[MAX_LIGHT_LIST_NODES];
	float light_styles[MAX_LIGHT_STYLES];
	uint cluster_debug_mask[MAX_LIGHT_LISTS / 32];
	uint sky_visibility[MAX_LIGHT_LISTS / 32];
}
END_SHADER_STRUCT( LightBuffer )


BEGIN_SHADER_STRUCT( IqmMatrixBuffer )
{
	vec4 iqm_matrices[MAX_IQM_MATRICES * 3];
}
END_SHADER_STRUCT( IqmMatrixBuffer )


BEGIN_SHADER_STRUCT( ToneMappingBuffer )
{
	int accumulator[HISTOGRAM_BINS];
	float curve[HISTOGRAM_BINS];
	float normalized[HISTOGRAM_BINS];
	float adapted_luminance;
	float tonecurve;
}
END_SHADER_STRUCT( ToneMappingBuffer )


BEGIN_SHADER_STRUCT( ReadbackBuffer )
{
	uint material;
	uint cluster;
	float sun_luminance;
	float sky_luminance;

	vec3 hdr_color;
	float adapted_luminance;
}
END_SHADER_STRUCT( ReadbackBuffer )


BEGIN_SHADER_STRUCT( SunColorBuffer )
{
	ivec3 accum_sun_color;
	int padding1;

	ivec4 accum_sky_color;

	vec3 sun_color;
	float sun_luminance;

	vec3 sky_color;
	float sky_luminance;
}
END_SHADER_STRUCT( SunColorBuffer )

#endif
