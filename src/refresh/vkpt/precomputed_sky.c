/*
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
#include "precomputed_sky.h"
#include "ri_host.h"
#include "ri_pass.h"
#include "slang/Q2SceneBindings.h"
#include "refresh/refresh.h"
#define _USE_MATH_DEFINES
#include <math.h>

#include <assert.h>
#include "dds.h"

// ----------------------------------------------------------------------------

static const struct AtmosphereParameters* Constants = NULL;

#define EARTH_SURFACE_RADIUS (6360.0f)
#define EARTH_ATMOSPHERE_RADIUS (6420.f)
#define STROGGOS_SURFACE_RADIUS (6360.0f)
#define STROGGOS_ATMOSPHERE_RADIUS (6520.f)
#define DIST_TO_HORIZON(LOW,HIGH) ( HIGH*HIGH - LOW*LOW )

static struct AtmosphereParameters Params_Earth = {
	.solar_irradiance = { 1.47399998f, 1.85039997f, 1.91198003f },
	.sun_angular_radius = 0.00467499997f,
	.rayleigh_scattering = { 0.00580233941f, 0.0135577619f, 0.0331000052f },
	.bottom_radius = EARTH_SURFACE_RADIUS,
	.mie_scattering = { 0.0014985f, 0.0014985f, 0.0014985f },
	.top_radius = EARTH_ATMOSPHERE_RADIUS,
	.mie_phase_function_g = 0.8f,
	.SqDistanceToHorizontalBoundary = DIST_TO_HORIZON(EARTH_SURFACE_RADIUS, EARTH_ATMOSPHERE_RADIUS),
	.AtmosphereHeight = EARTH_ATMOSPHERE_RADIUS - EARTH_SURFACE_RADIUS,
};

static struct AtmosphereParameters Params_Stroggos = {
	.solar_irradiance = { 2.47399998, 1.85039997, 1.01198006 },
	.sun_angular_radius = 0.00934999995f,
	.rayleigh_scattering = { 0.0270983186, 0.0414223559, 0.0647224262 },
	.bottom_radius = STROGGOS_SURFACE_RADIUS,
	.mie_scattering = { 0.00342514296, 0.00342514296, 0.00342514296 },
	.top_radius = STROGGOS_ATMOSPHERE_RADIUS,
	.mie_phase_function_g = 0.9f,
	.SqDistanceToHorizontalBoundary = DIST_TO_HORIZON(STROGGOS_SURFACE_RADIUS, STROGGOS_ATMOSPHERE_RADIUS),
	.AtmosphereHeight = STROGGOS_ATMOSPHERE_RADIUS - STROGGOS_SURFACE_RADIUS,
};

// ----------------------------------------------------------------------------

static vkpt_lazy_image_t SkyTransmittance;
static vkpt_lazy_image_t SkyInscatter;
static vkpt_lazy_image_t SkyIrradiance;
static vkpt_lazy_image_t SkyClouds;

static vkpt_lazy_image_t TerrainAlbedo;
static vkpt_lazy_image_t TerrainNormals;
static vkpt_lazy_image_t TerrainDepth;

static BufferResource_t atmosphere_params_buffer;

float terrain_shadowmap_viewproj[16] = { 0.f };

// ----------------------------------------------------------------------------

static size_t BytesPerPixel(uint32_t Format)
{
	return Format == RI_FORMAT_RGBA32_SFLOAT ? 16 : 4;
}

static bool UploadImage(const void* FirstPixel, unsigned int Width, unsigned int Height, unsigned int Depth, unsigned int ArraySize, enum RITextureViewType_e ViewType, uint32_t PixelFormat, uint32_t Binding, vkpt_lazy_image_t* Info, const char* DebugName)
{
	const bool Cube = ViewType == RI_VIEWTYPE_SHADER_RESOURCE_CUBE;
	const struct RITextureDesc desc = {
		.type = ViewType == RI_VIEWTYPE_SHADER_RESOURCE_3D ? RI_TEXTURE_3D : RI_TEXTURE_2D,
		.format = PixelFormat,
		.width = Width, .height = Height, .depth = Depth, .mipNum = 1, .layerNum = ArraySize,
		.usage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_DST,
		.flags = Cube ? RI_TEXTURE_FLAG_CUBE_COMPATIBLE : 0,
	};

	if (vkpt_create_sampled_image(Info, &desc, ViewType, BytesPerPixel(PixelFormat), FirstPixel, DebugName) != RI_SUCCESS)
		return false;

	vkpt_textures_write_bindless(Binding, 0,
		ri_descriptor_sampled_image(vkpt_ri_device(), &Info->view, RI_RESOURCE_STATE_SHADER_RESOURCE));
	return true;
}

#define ISBITMASK(header,r,g,b,a) ( header.RBitMask == r && header.GBitMask == g && header.BBitMask == b && header.ABitMask == a )

// Loads the file into the bindless slot `Binding`, which the shaders sample as a `ViewType`.
// When that fails the slot gets a single black texel, so that it is always valid.
static bool LoadImageFromDDS(const char* FileName, uint32_t Binding, enum RITextureViewType_e ViewType, vkpt_lazy_image_t* Info, const char* DebugName)
{
	unsigned char* data = NULL;
	bool retval = false;
	int len = FS_LoadFile(FileName, (void**)&data);

	if (!data)
	{
		Com_EPrintf("Couldn't read file %s\n", FileName);
		goto done;
	}

	const DDS_HEADER* dds = (DDS_HEADER*)data;
	const DDS_HEADER_DXT10* dxt10 = (DDS_HEADER_DXT10*)(data + sizeof(DDS_HEADER));

	if (dds->magic != DDS_MAGIC || dds->size != sizeof(DDS_HEADER) - 4)
	{
		Com_EPrintf("File %s does not have the expected DDS file format\n", FileName);
		goto done;
	}

	int Cube = 0;
	int ArraySize = 1;
	uint32_t PixelFormat = RI_FORMAT_UNKNOWN;
	size_t dds_header_size = sizeof(DDS_HEADER);

	if (dds->ddspf.fourCC == MAKEFOURCC('D', 'X', '1', '0'))
	{
		if (dxt10->dxgiFormat == DXGI_FORMAT_B8G8R8A8_UNORM)
			PixelFormat = RI_FORMAT_RGBA8_UNORM;
		else if (dxt10->dxgiFormat == DXGI_FORMAT_R32_FLOAT)
			PixelFormat = RI_FORMAT_R32_SFLOAT;
		else if (dxt10->dxgiFormat == DXGI_FORMAT_R32G32B32A32_FLOAT)
			PixelFormat = RI_FORMAT_RGBA32_SFLOAT;
		else
		{
			Com_EPrintf("File %s uses an unsupported pixel format (%d)\n", FileName, dxt10->dxgiFormat);
			goto done;
		}

		Cube = (dxt10->miscFlag & D3D11_RESOURCE_MISC_TEXTURECUBE) != 0;
		ArraySize = dxt10->arraySize * (Cube ? 6 : 1);
		dds_header_size = sizeof(DDS_HEADER) + sizeof(DDS_HEADER_DXT10);
	}
	else
	{
		if (dds->caps2 & DDS_CUBEMAP && ((dds->caps2 & DDS_CUBEMAP_ALLFACES) == DDS_CUBEMAP_ALLFACES))
		{
			Cube = 1;
			ArraySize = 6;
		}

		if (ISBITMASK(dds->ddspf, 0x00ff0000, 0x0000ff00, 0x000000ff, 0xff000000))
			PixelFormat = RI_FORMAT_RGBA8_UNORM;
		else if (ISBITMASK(dds->ddspf, 0x000000ff, 0x0000ff00, 0x00ff0000, 0xff000000))
			PixelFormat = RI_FORMAT_RGBA8_UNORM;
		else if (ISBITMASK(dds->ddspf, 0xffffffff, 0x00000000, 0x00000000, 0x00000000))
			PixelFormat = RI_FORMAT_R32_SFLOAT;
		else
		{
			Com_EPrintf("File %s uses an unsupported pixel format.\n", FileName);
			goto done;
		}
	}

	const uint32_t Depth = max(dds->depth, 1);
	const enum RITextureViewType_e FileViewType = Cube ? RI_VIEWTYPE_SHADER_RESOURCE_CUBE
		: Depth > 1 ? RI_VIEWTYPE_SHADER_RESOURCE_3D : RI_VIEWTYPE_SHADER_RESOURCE_2D;
	const size_t size = (size_t)dds->width * dds->height * Depth * ArraySize * BytesPerPixel(PixelFormat);

	if (FileViewType != ViewType || dds_header_size + size > len)
	{
		Com_EPrintf("File %s does not have the expected contents\n", FileName);
		goto done;
	}

	retval = UploadImage(data + dds_header_size, dds->width, dds->height, Depth, ArraySize, ViewType, PixelFormat, Binding, Info, DebugName);

done:
	FS_FreeFile(data);
	if (!retval)
	{
		static const uint32_t black[6] = { 0 };
		UploadImage(black, 1, 1, 1, ViewType == RI_VIEWTYPE_SHADER_RESOURCE_CUBE ? 6 : 1, ViewType, RI_FORMAT_RGBA8_UNORM, Binding, Info, DebugName);
	}
	return retval;
}

struct RIDescriptor SkyGetParametersDescriptor()
{
	return vkpt_structured_buffer(&atmosphere_params_buffer, sizeof(struct AtmosphereParameters));
}

static void UpdateParametersBuffer(void)
{
	memcpy(buffer_map(&atmosphere_params_buffer), Constants, sizeof(struct AtmosphereParameters));
	buffer_unmap(&atmosphere_params_buffer);
}

#define MATRIX(row, col) (row * 4 + col)

void create_identity_matrix(float matrix[16])
{
	uint32_t size = 16 * sizeof(float);
	memset(matrix, 0, size);
	matrix[MATRIX(0, 0)] = 1.0f;
	matrix[MATRIX(1, 1)] = 1.0f;
	matrix[MATRIX(2, 2)] = 1.0f;
	matrix[MATRIX(3, 3)] = 1.0f;
}

void create_look_at_matrix(float matrix[16], vec3_t EyePosition, vec3_t EyeDirection, vec3_t UpDirection)
{
	vec3_t f; 
	VectorNormalize2(EyeDirection, f);

	vec3_t s;
	CrossProduct(UpDirection, f, s);
	VectorNormalize2(s, s);

	vec3_t u;
	CrossProduct(f, s, u);

	float D0 = DotProduct(s, EyePosition);
	float D1 = DotProduct(u, EyePosition);
	float D2 = DotProduct(f, EyePosition);

	// Set identity
	create_identity_matrix(matrix);

	matrix[MATRIX(0, 0)] = s[0];
	matrix[MATRIX(1, 0)] = s[1];
	matrix[MATRIX(2, 0)] = s[2];
	matrix[MATRIX(0, 1)] = u[0];

	matrix[MATRIX(1, 1)] = u[1];
	matrix[MATRIX(2, 1)] = u[2];
	matrix[MATRIX(0, 2)] = f[0];
	matrix[MATRIX(1, 2)] = f[1];

	matrix[MATRIX(2, 2)] = f[2];
	matrix[MATRIX(3, 0)] = -D0;
	matrix[MATRIX(3, 1)] = -D1;
	matrix[MATRIX(3, 2)] = -D2;
}

void
create_centered_orthographic_matrix(float matrix[16], float xmin, float xmax,
	float ymin, float ymax, float znear, float zfar)
{
	float width, height;

	width = xmax - xmin;
	height = ymax - ymin;
	//float fRange = 1.0f / (znear - zfar);
	float fRange = 1.0f / (zfar - znear);

	matrix[0] = 2 / width;
	matrix[4] = 0;
	matrix[8] = 0;
	matrix[12] = -(xmax + xmin) / width;

	matrix[1] = 0;
	matrix[5] = 2 / height;
	matrix[9] = 0;
	matrix[13] = -(ymax + ymin) / height;

	matrix[2] = 0;
	matrix[6] = 0;
	matrix[10] = fRange;
	matrix[14] = -fRange * znear;

	matrix[3] = 0;
	matrix[7] = 0;
	matrix[11] = 0;
	matrix[15] = 1;
}

void UpdateTerrainShadowMapView(vec3_t forward)
{
	float Proj[16];
	float View[16];

	float BoundingOffset = ShadowmapWorldSize * 0.75f;
	create_centered_orthographic_matrix(Proj, -BoundingOffset, BoundingOffset, -BoundingOffset, BoundingOffset, -ShadowmapWorldSize * 0.75f, ShadowmapWorldSize * 0.75f);
	vec3_t up = { 0, 0, 1.0f };
	vec3_t origin = { 0.f };
	create_look_at_matrix(View, origin, forward, up);

	mult_matrix_matrix(terrain_shadowmap_viewproj, Proj, View);
}


enum RIResult_e SkyLoadScatterParameters(SkyPreset preset)
{
	const char* Planet = "UNKNOWN";

	if (preset == SKY_EARTH)
	{
		Planet = "earth";
		Constants = &Params_Earth;
	}
	else if (preset == SKY_STROGGOS)
	{
		Planet = "stroggos";
		Constants = &Params_Stroggos;
	}

	else
		return RI_SUCCESS;

	vkpt_ri_wait_idle();

	vkpt_destroy_lazy_image(&SkyTransmittance);
	vkpt_destroy_lazy_image(&SkyInscatter);
	vkpt_destroy_lazy_image(&SkyIrradiance);

	char FileBuf[MAX_QPATH];
	Q_snprintf(FileBuf, sizeof(FileBuf), "env/transmittance_%s.dds", Planet);
	LoadImageFromDDS(FileBuf, Q2_BLOCK_SKY_TRANSMITTANCE, RI_VIEWTYPE_SHADER_RESOURCE_2D, &SkyTransmittance, "SkyTransmittance");
	Q_snprintf(FileBuf, sizeof(FileBuf), "env/inscatter_%s.dds", Planet);
	LoadImageFromDDS(FileBuf, Q2_BLOCK_SKY_SCATTERING, RI_VIEWTYPE_SHADER_RESOURCE_3D, &SkyInscatter, "SkyInscatter");
	Q_snprintf(FileBuf, sizeof(FileBuf), "env/irradiance_%s.dds", Planet);
	LoadImageFromDDS(FileBuf, Q2_BLOCK_SKY_IRRADIANCE, RI_VIEWTYPE_SHADER_RESOURCE_2D, &SkyIrradiance, "SkyIrradiance");

	UpdateParametersBuffer();

	return RI_SUCCESS;
}

enum RIResult_e SkyInitializeDataGPU()
{
	LoadImageFromDDS("env/clouds.dds", Q2_BLOCK_SKY_CLOUDS, RI_VIEWTYPE_SHADER_RESOURCE_3D, &SkyClouds, "SkyClouds");

	LoadImageFromDDS("env/terrain_albedo.dds", Q2_BLOCK_TERRAIN_ALBEDO, RI_VIEWTYPE_SHADER_RESOURCE_CUBE, &TerrainAlbedo, "SkyGBufferAlbedo");
	LoadImageFromDDS("env/terrain_normal.dds", Q2_BLOCK_TERRAIN_NORMALS, RI_VIEWTYPE_SHADER_RESOURCE_CUBE, &TerrainNormals, "SkyGBufferNormals");
	LoadImageFromDDS("env/terrain_depth.dds", Q2_BLOCK_TERRAIN_DEPTH, RI_VIEWTYPE_SHADER_RESOURCE_CUBE, &TerrainDepth, "SkyGBufferDepth");
	
	RI_CHECK(buffer_create(&atmosphere_params_buffer, sizeof(struct AtmosphereParameters),
		VKPT_BUFFER_USAGE_STORAGE,
		RI_MEMORY_HOST_UPLOAD));
	buffer_attach_name(&atmosphere_params_buffer, "AtmosphereParameters");

	return RI_SUCCESS;
}

void SkyReleaseDataGPU()
{
	vkpt_destroy_lazy_image(&SkyTransmittance);
	vkpt_destroy_lazy_image(&SkyInscatter);
	vkpt_destroy_lazy_image(&SkyIrradiance);

	vkpt_destroy_lazy_image(&SkyClouds);

	vkpt_destroy_lazy_image(&TerrainAlbedo);
	vkpt_destroy_lazy_image(&TerrainNormals);
	vkpt_destroy_lazy_image(&TerrainDepth);

	buffer_destroy(&atmosphere_params_buffer);
}

// ----------------------------------------------------------------------------
//				--Shadows--
//
//				   Data
// ----------------------------------------------------------------------------

struct ShadowVertex
{
	float x;
	float y;
	float z;
};

struct ShadowFace
{
	uint32_t A;
	uint32_t B;
	uint32_t C;
};

struct ShadowmapGeometry
{
	BufferResource_t		Vertexes;
	BufferResource_t		Indexes;
	uint32_t				IndexCount;
};

// ----------------------------------------------------------------------------
//				Data
// ----------------------------------------------------------------------------

static struct RITexture			ShadowmapTexture;
static struct RITextureView		ShadowmapTargetView;
static struct RITextureView		ShadowmapView;
static struct ShadowmapGeometry	ShadowmapGrid;

// ----------------------------------------------------------------------------
//				Functions
// ----------------------------------------------------------------------------

static struct ShadowmapGeometry FillVertexAndIndexBuffers(const char* FileName, unsigned int SideSize, float size_km)
{
	struct  ShadowmapGeometry result = { 0 };

	unsigned char* file_data = NULL;
	FS_LoadFile(FileName, (void**)&file_data);

	if (!file_data)
	{
		Com_EPrintf("Couldn't read file %s\n", FileName);
		goto done;
	}

	DDS_HEADER* dds = (DDS_HEADER*)file_data;
	DDS_HEADER_DXT10* dxt10 = (DDS_HEADER_DXT10*)(file_data + sizeof(DDS_HEADER));

	if (dds->magic != DDS_MAGIC || dds->size != sizeof(DDS_HEADER) - 4 || dds->ddspf.fourCC != MAKEFOURCC('D', 'X', '1', '0') || dxt10->dxgiFormat != DXGI_FORMAT_R32_FLOAT)
	{
		Com_EPrintf("File %s does not have the expected DDS file format\n", FileName);
		goto done;
	}

	float* file_pixels = (float*)(file_data + sizeof(DDS_HEADER) + sizeof(DDS_HEADER_DXT10));
	

	size_t VertexBufferSize = SideSize * SideSize * sizeof(struct ShadowVertex);	
	size_t IndexBufferSize = (SideSize - 1) * (SideSize - 1) * 2 * sizeof(struct ShadowFace);
	size_t IndexCount = IndexBufferSize / sizeof(uint32_t);

	VertexBufferSize = align(VertexBufferSize, 64 * 1024);
	IndexBufferSize = align(IndexBufferSize, 64 * 1024);

	BufferResource_t upload_buffer;
	buffer_create(&upload_buffer, VertexBufferSize + IndexBufferSize,
		RI_BUFFER_USAGE_TRANSFER_SRC,
		RI_MEMORY_HOST_UPLOAD);

	byte* mapped_upload_buf = (byte*)buffer_map(&upload_buffer);

	struct ShadowVertex* vertexes = (struct ShadowVertex*)mapped_upload_buf;
	struct ShadowFace* indexes = (struct ShadowFace*)(mapped_upload_buf + VertexBufferSize);

	result.IndexCount = IndexCount;

	float delta = size_km / (float)SideSize;
	float X = -0.5f * size_km;
	float Y = -0.5f * size_km;

	for (unsigned int y = 0; y < SideSize; y++)
	{
		for (unsigned int x = 0; x < SideSize; x++)
		{
			unsigned int index = y * SideSize + x;

			float Z = file_pixels[index];

			vertexes[index].x = X;
			vertexes[index].y = Y;
			vertexes[index].z = (x == 0) || (y == 0) || (x == SideSize - 1) || (y == SideSize - 1) ? -6.f : Z * 3.f;
			X += delta;
		}
		X = -0.5f * size_km;
		Y += delta;
	}

	unsigned int i = 0;
	for (unsigned int y = 0; y < SideSize-1; y++)
	{
		for (unsigned int x = 0; x < SideSize-1; x++)
		{
			unsigned int upper_index = (y + 1) * SideSize + x;
			unsigned int lower_index = y * SideSize + x;
			indexes[i].A = lower_index;
			indexes[i].B = upper_index + 1;
			indexes[i].C = lower_index + 1;
			i++;
			indexes[i].A = lower_index;
			indexes[i].B = upper_index;
			indexes[i].C = upper_index + 1;
			i++;
		}
	}

	buffer_unmap(&upload_buffer);


	buffer_create(&result.Vertexes, VertexBufferSize,
		RI_BUFFER_USAGE_TRANSFER_DST | RI_BUFFER_USAGE_VERTEX_BUFFER,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&result.Vertexes, "Shadowmap Vertex Buffer");

	buffer_create(&result.Indexes, IndexBufferSize,
		RI_BUFFER_USAGE_TRANSFER_DST | RI_BUFFER_USAGE_INDEX_BUFFER,
		RI_MEMORY_DEVICE);
	buffer_attach_name(&result.Indexes, "Shadowmap Index Buffer");

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);

	ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &upload_buffer.ri, 0, &result.Vertexes.ri, 0, VertexBufferSize);
	ri_cmd_copy_buffer(cmd_buf, vkpt_ri_device(), &upload_buffer.ri, VertexBufferSize, &result.Indexes.ri, 0, IndexBufferSize);
	ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&result.Vertexes.ri,
		RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_VERTEX_BUFFER, 0, 0));
	ri_cmd_buffer_barrier(cmd_buf, ri_buffer_barrier(&result.Indexes.ri,
		RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_INDEX_BUFFER, 0, 0));

	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);

	ri_queue_wait_idle(qvk.queue_graphics, vkpt_ri_device());
	buffer_destroy(&upload_buffer);

done:
	if (file_data)
		FS_FreeFile(file_data);

	return result;
}


// ----------------------------------------------------------------------------

static void CreateShadowMap(void)
{
	struct RIDevice *dev = vkpt_ri_device();
	const struct RITextureDesc desc = {
		.type = RI_TEXTURE_2D, .format = RI_FORMAT_D32_SFLOAT,
		.width = ShadowmapSize, .height = ShadowmapSize, .depth = 1, .mipNum = 1, .layerNum = 1,
		.usage = RI_USAGE_DEPTH_STENCIL_ATTACHMENT | RI_USAGE_SHADER_RESOURCE,
	};
	ShadowmapTexture = ri_texture_create(dev, &desc, 0);
	ri_texture_set_debug_object_name(&ShadowmapTexture, dev, "EnvShadowMap");

	struct RITextureViewDesc view = {
		.viewType = RI_VIEWTYPE_DEPTH_STENCIL_ATTACHMENT, .format = desc.format, .mipNum = 1, .layerNum = 1,
	};
	ShadowmapTargetView = ri_texture_view_create(dev, &ShadowmapTexture, &view, 0);
	view.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D;
	ShadowmapView = ri_texture_view_create(dev, &ShadowmapTexture, &view, 0);

	struct RICmd *cmd_buf = vkpt_begin_command_buffer(&qvk.cmd_buffers_graphics);
	vkpt_shadow_map_barrier(cmd_buf, &ShadowmapTexture, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_SHADER_RESOURCE);
	vkpt_submit_command_buffer_simple(cmd_buf, qvk.queue_graphics);

	vkpt_textures_write_bindless(Q2_BLOCK_TERRAIN_SHADOWMAP, 0,
		ri_descriptor_sampled_image(dev, &ShadowmapView, RI_RESOURCE_STATE_SHADER_RESOURCE));
}

// ----------------------------------------------------------------------------

void InitializeShadowmapResources()
{
	CreateShadowMap();
	ShadowmapGrid = FillVertexAndIndexBuffers("env/terrain_heightmap.dds", ShadowmapGridSize, ShadowmapWorldSize);
}

void ReleaseShadowmapResources()
{
	struct RIDevice *dev = vkpt_ri_device();

	buffer_destroy(&ShadowmapGrid.Indexes);
	buffer_destroy(&ShadowmapGrid.Vertexes);
	memset(&ShadowmapGrid, 0, sizeof(ShadowmapGrid));

	ri_texture_view_dispose(&ShadowmapTargetView, dev);
	ri_texture_view_dispose(&ShadowmapView, dev);
	ri_texture_dispose(&ShadowmapTexture, dev);
	memset(&ShadowmapTargetView, 0, sizeof(ShadowmapTargetView));
	memset(&ShadowmapView, 0, sizeof(ShadowmapView));
	memset(&ShadowmapTexture, 0, sizeof(ShadowmapTexture));
}
// ----------------------------------------------------------------------------

void RecordCommandBufferShadowmap(struct RICmd *cmd_buf)
{
	vkpt_shadow_map_barrier(cmd_buf, &ShadowmapTexture, RI_RESOURCE_STATE_SHADER_RESOURCE, RI_RESOURCE_STATE_DEPTH_WRITE);

	vkpt_shadow_map_begin(cmd_buf, &ShadowmapTargetView, ShadowmapSize);
	vkpt_shadow_map_draw(cmd_buf, terrain_shadowmap_viewproj, &ShadowmapGrid.Vertexes, 0, &ShadowmapGrid.Indexes,
		0, ShadowmapGrid.IndexCount);
	vkpt_shadow_map_end(cmd_buf);

	vkpt_shadow_map_barrier(cmd_buf, &ShadowmapTexture, RI_RESOURCE_STATE_DEPTH_WRITE, RI_RESOURCE_STATE_SHADER_RESOURCE);
}
