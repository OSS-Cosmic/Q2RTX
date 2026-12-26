/*
Copyright (C) 2018 Christoph Schied
Copyright (C) 2019, NVIDIA CORPORATION. All rights reserved.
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

// The renderer's scene, for Slang shaders: the uniform buffer, the G-buffer and
// texture set and the vertex-buffer set that the GLSL passes use, at the same
// bindings, plus Slang versions of the GLSL helpers that read them
// (shader/vertex_buffer.h, utils.glsl, brdf.glsl, light_lists.h,
// path_tracer_rgen.h). The structures come from the shared headers.
//
// No declaration here carries a visibility modifier, on purpose: the shared
// headers cannot, and a module without any is visible to its importers whole.
//
// One argument block, gBindless, at set 0 (Q2SceneBindings.h numbers its members
// for the host), and everything else bound one by one by name at set 1.

typedef float2 vec2;
typedef float3 vec3;
typedef float4 vec4;
typedef uint2 uvec2;
typedef uint3 uvec3;
typedef uint4 uvec4;
typedef int2 ivec2;
typedef int3 ivec3;
typedef int4 ivec4;
typedef float3x3 mat3;
typedef float4x4 mat4;

#define VKPT_SHADER
#define VKPT_SLANG
#include "../shader/constants.h"
#include "../shader/global_ubo.h"
// shader_structs.h has no include guard of its own to define.
#define SHADER_STRUCTS_H
#include "../shader/vertex_buffer.h"
#include "../shader/global_textures.h"

// The primitive buffer of the static world (BSP) geometry.
static const uint q2_world_buffer = VERTEX_BUFFER_WORLD;
// That of the animated meshes, written every frame.
static const uint q2_instanced_buffer = VERTEX_BUFFER_INSTANCED;

#include "Q2SceneNames.h"

// Sizes of the light buffer, for the files that import this one: its header
// would declare the buffer structures a second time there.
static const uint kQ2MaxLightPolys = MAX_LIGHT_POLYS;
static const uint kQ2MaxLightLists = MAX_LIGHT_LISTS;

#define Q2_TEXEL_r16ui uint4
#define Q2_TEXEL_r32ui uint4
#define Q2_TEXEL_rg32ui uint4
#define Q2_TEXEL_r32i int4
#define Q2_TEXEL_r16f float4
#define Q2_TEXEL_r32f float4
#define Q2_TEXEL_rg32f float4
#define Q2_TEXEL_rg16f float4
#define Q2_TEXEL_rgba32f float4
#define Q2_TEXEL_rgba16f float4
#define Q2_TEXEL_rgba8 float4
#define Q2_TEXEL_r8 float4
#define Q2_TEXEL_rg8 float4

#define Q2_SET_SCENE 1

// Resources only, in ascending binding order, arrays of fixed size: the Metal
// argument buffer is laid out from exactly this, eight bytes per element.
struct Q2SceneBlock
{
    Texture2D<float4> textures[NUM_GLOBAL_TEXTURES];
    SamplerState samplers[Q2_NUM_SAMPLERS];
    // Q2_SAMPLER_* of each entry of `textures`.
    StructuredBuffer<uint> texture_samplers;
    StructuredBuffer<VboPrimitive> primitives[Q2_NUM_PRIMITIVE_BUFFERS];
    // The frame images. `_A` is this frame's image, `_B` the previous frame's.
#define IMG_DO(_name, _binding, _format, _glslformat, _w, _h) \
    Texture2D<Q2_TEXEL_##_glslformat> _name;
    LIST_IMAGES
    LIST_IMAGES_A_B
#undef IMG_DO
    Texture2DArray<float4> blue_noise;
    TextureCube<float4> envmap;
    TextureCube<float4> physical_sky;
    Texture2D<float4> sky_transmittance;
    Texture3D<float4> sky_scattering;
    Texture2D<float4> sky_irradiance;
    Texture3D<float4> sky_clouds;
    TextureCube<float4> terrain_albedo;
    TextureCube<float4> terrain_normals;
    TextureCube<float4> terrain_depth;
    Texture2D<float4> terrain_shadowmap;
};
ParameterBlock<Q2SceneBlock> gBindless;

// Uniform data is read through one-element structured buffers: a constant
// buffer pads float3 members on Metal, a structured buffer matches C.
[[vk::binding(Q2_BINDING_UBO, Q2_SET_SCENE)]]
StructuredBuffer<GlobalUniformBuffer> q2_global_ubo;
[[vk::binding(Q2_BINDING_INSTANCES, Q2_SET_SCENE)]]
StructuredBuffer<InstanceBuffer> q2_instance_buffer;
[[vk::binding(Q2_BINDING_LIGHTS, Q2_SET_SCENE)]]
StructuredBuffer<LightBuffer> q2_light_buffer;
[[vk::binding(Q2_BINDING_SUN_COLOR, Q2_SET_SCENE)]]
StructuredBuffer<SunColorBuffer> q2_sun_color_buffer;

// The frame images as storage images, to write only: Metal allows no more than
// eight textures per shader to be read and written through one binding. Read
// them through TEX_<name>.
#define Q2_IMAGE_r16ui uint
#define Q2_IMAGE_r32ui uint
#define Q2_IMAGE_rg32ui uint2
#define Q2_IMAGE_r16f float
#define Q2_IMAGE_r32f float
#define Q2_IMAGE_rg16f float2
#define Q2_IMAGE_rgba32f float4
#define Q2_IMAGE_rgba16f float4
#define Q2_IMAGE_rgba8 float4
#define Q2_IMAGE_r8 float
#define Q2_IMAGE_rg8 float2
#define IMG_DO(_name, _binding, _format, _glslformat, _w, _h) \
    [[vk::binding(Q2_BINDING_IMAGES + _binding, Q2_SET_SCENE)]] [[vk::image_format(#_glslformat)]] \
    WTexture2D<Q2_IMAGE_##_glslformat> IMG_##_name;
LIST_IMAGES
LIST_IMAGES_A_B
#undef IMG_DO

float4 q2_sample_texture(uint idx, float2 uv, float lod)
{
    uint which = gBindless.texture_samplers[idx];
    return gBindless.textures[NonUniformResourceIndex(idx)].SampleLevel(
        gBindless.samplers[NonUniformResourceIndex(which)], uv, lod);
}
float4 q2_sample_envmap(float3 dir)
{
    return gBindless.envmap.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], dir, 0);
}
float4 q2_sample_physical_sky(float3 dir)
{
    return gBindless.physical_sky.SampleLevel(gBindless.samplers[Q2_SAMPLER_LINEAR_REPEAT], dir, 0);
}


// ---- utils.glsl ------------------------------------------------------------
float square(float x) { return x * x; }

float luminance(float3 color) { return dot(color, float3(0.299f, 0.587f, 0.114f)); }

// A 16-bit float from its bits. Done by hand: f16tof32 goes through the
// 16-bit types, which need device features the renderer does not ask for.
float q2_half_to_float(uint h)
{
    uint sign = (h & 0x8000u) << 16u;
    uint exponent = (h >> 10u) & 0x1fu;
    uint mantissa = h & 0x3ffu;
    if (exponent == 0u) // zero and denormals
        return asfloat(sign | asuint(float(mantissa) * (1.0f / 16777216.0f)));
    if (exponent == 31u) // infinity and NaN
        return asfloat(sign | 0x7f800000u | (mantissa << 13u));
    return asfloat(sign | ((exponent + 112u) << 23u) | (mantissa << 13u));
}
// The bits of the 16-bit float nearest to v (round to nearest even), v >= 0 or not.
uint q2_float_to_half(float v)
{
    uint bits = asuint(v);
    uint sign = (bits >> 16u) & 0x8000u;
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) // infinity and NaN
        return sign | 0x7c00u | (magnitude > 0x7f800000u ? 0x200u : 0u);
    if (magnitude >= 0x477ff000u) // rounds past the largest half
        return sign | 0x7c00u;
    if (magnitude < 0x33000001u) // rounds to zero
        return sign;
    int exponent = int(magnitude >> 23u) - 127;
    uint mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    // Bits to drop: 13 for a normal half, more for a denormal one.
    uint shift = exponent < -14 ? uint(-1 - exponent) : 13u;
    uint kept = mantissa >> shift;
    uint rest = mantissa & ((1u << shift) - 1u);
    uint halfway = 1u << (shift - 1u);
    if (rest > halfway || (rest == halfway && (kept & 1u) != 0u)) kept += 1u;
    // A normal half adds its exponent; the carry of a rounded-up mantissa
    // lands in it by itself.
    uint result = exponent < -14 ? kept : (uint(exponent + 15) << 10u) + (kept - 0x400u);
    return sign | result;
}
float2 unpackHalf2x16(uint v) { return float2(q2_half_to_float(v & 0xffffu), q2_half_to_float(v >> 16u)); }

float3 decode_normal(uint enc)
{
    float2 p = float2(float(enc & 0xffffu), float(enc >> 16u)) / 65535.0f;
    p = p * 2.0f - 1.0f;
    float3 n = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
    float t = max(0.0f, -n.z);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return normalize(n);
}

uint encode_normal(float3 normal)
{
    float invL1Norm = 1.0f / (abs(normal.x) + abs(normal.y) + abs(normal.z));
    float2 p = normal.xy * invL1Norm;
    if (normal.z < 0.0f)
        p = (1.0f - abs(p.yx)) * float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
    p = saturate(p * 0.5f + 0.5f);
    uint2 u = uint2(p * 65535.0f);
    return u.x | (u.y << 16u);
}

uint packRGBE(float3 v)
{
    float3 va = max(float3(0), v);
    float max_abs = max(va.r, max(va.g, va.b));
    if (max_abs == 0.0f)
        return 0u;
    float exponent = floor(log2(max_abs));
    uint result = uint(clamp(exponent + 20.0f, 0.0f, 31.0f)) << 27u;
    float scale = exp2(-exponent) * 256.0f;
    uint3 vu = min(uint3(511u), uint3(round(va * scale)));
    return result | vu.r | (vu.g << 9u) | (vu.b << 18u);
}

float3 unpackRGBE(uint x)
{
    int exponent = int(x >> 27u) - 20;
    float scale = exp2(float(exponent)) / 256.0f;
    return float3(float(x & 0x1ffu), float((x >> 9u) & 0x1ffu), float((x >> 18u) & 0x1ffu)) * scale;
}

float2 sample_disk(float2 uv)
{
    float theta = 2.0f * M_PI * uv.x;
    float r = sqrt(uv.y);
    return float2(cos(theta), sin(theta)) * r;
}

// Tangent and bitangent of `normal` (the first and third vector of the GLSL
// construct_ONB_frisvad; the second is the normal).
void construct_ONB_frisvad(float3 normal, out float3 tangent, out float3 bitangent)
{
    if (normal.z < -0.999805696f)
    {
        tangent = float3(0.0f, -1.0f, 0.0f);
        bitangent = float3(-1.0f, 0.0f, 0.0f);
    }
    else
    {
        float a = 1.0f / (1.0f + normal.z);
        float b = -normal.x * normal.y * a;
        tangent = float3(1.0f - normal.x * normal.x * a, b, -normal.x);
        bitangent = float3(b, 1.0f - normal.y * normal.y * a, -normal.y);
    }
}

float2 lava_uv_warp(float2 uv, float time)
{
    return uv + sin(frac(uv.yx * 0.5f + time * 20.0f / 128.0f) * 2.0f * M_PI) * 0.125f;
}

void perturb_tex_coord(uint material_id, float time, inout float2 tex_coord)
{
    if ((material_id & MATERIAL_FLAG_FLOWING) != 0u)
        tex_coord.x -= time * 0.5f;
    if ((material_id & MATERIAL_FLAG_WARP) != 0u)
        tex_coord = lava_uv_warp(tex_coord, time);
}

uint q2_material_kind(uint material_id) { return material_id & MATERIAL_KIND_MASK; }
bool is_sky(uint material_id) { return q2_material_kind(material_id) == MATERIAL_KIND_SKY; }

// ---- global_textures.h -----------------------------------------------------
float4 global_textureLod(uint idx, float2 tex_coord, float lod)
{
    if (idx >= NUM_GLOBAL_TEXTURES)
        return float4(1, 1, 0, 0);
    return q2_sample_texture(idx, tex_coord, lod);
}

float4 global_textureGrad(uint idx, float2 tex_coord, float2 d_x, float2 d_y)
{
    if (idx >= NUM_GLOBAL_TEXTURES)
        return float4(1, 1, 0, 0);
    uint which = gBindless.texture_samplers[idx];
    return gBindless.textures[NonUniformResourceIndex(idx)].SampleGrad(
        gBindless.samplers[NonUniformResourceIndex(which)], tex_coord, d_x, d_y);
}

int2 global_textureSize(uint idx)
{
    if (idx >= NUM_GLOBAL_TEXTURES)
        return int2(0);
    uint width, height;
    gBindless.textures[NonUniformResourceIndex(idx)].GetDimensions(width, height);
    return int2(width, height);
}

// ---- vertex_buffer.h -------------------------------------------------------
struct MaterialInfo
{
    uint base_texture;
    uint normals_texture;
    uint emissive_texture;
    uint mask_texture;
    float bump_scale;
    float roughness_override;
    float metalness_factor;
    float emissive_factor;
    float specular_factor;
    float base_factor;
    uint num_frames;
    uint next_frame;
};

struct LightPolygon
{
    float3 positions[3];
    float3 color;
    float light_style_scale;
    float prev_style_scale;
};

// One triangle, in world space.
struct Triangle
{
    float3 positions[3];
    float3 positions_prev[3]; // in the previous frame
    float3 normals[3];
    float3 tangents[3];
    float2 tex_coords[3];
    uint material_id;
    uint shell;
    int cluster;
    uint instance_index;
    uint instance_prim; // relative to the instance; the world primitive without one
    float emissive_factor;
    float alpha;
};

float3 q2_bary3(float2 bary) { return float3(1.0f - bary.x - bary.y, bary.x, bary.y); }
float3 q2_interpolate(float3 v[3], float3 bary) { return v[0] * bary.x + v[1] * bary.y + v[2] * bary.z; }
float2 q2_interpolate(float2 v[3], float3 bary) { return v[0] * bary.x + v[1] * bary.y + v[2] * bary.z; }

MaterialInfo get_material_info(uint material_id)
{
    uint at = (material_id & MATERIAL_INDEX_MASK) * MATERIAL_UINTS;
    uint data0 = q2_light_buffer[0].material_table[at + 0];
    uint data1 = q2_light_buffer[0].material_table[at + 1];
    uint data2 = q2_light_buffer[0].material_table[at + 2];
    uint data3 = q2_light_buffer[0].material_table[at + 3];
    uint data4 = q2_light_buffer[0].material_table[at + 4];
    uint data5 = q2_light_buffer[0].material_table[at + 5];

    MaterialInfo minfo;
    minfo.base_texture = data0 & 0xffffu;
    minfo.normals_texture = data0 >> 16u;
    minfo.emissive_texture = data1 & 0xffffu;
    minfo.mask_texture = data1 >> 16u;
    minfo.bump_scale = unpackHalf2x16(data2).x;
    minfo.roughness_override = unpackHalf2x16(data2).y;
    minfo.metalness_factor = unpackHalf2x16(data3).x;
    minfo.emissive_factor = unpackHalf2x16(data3).y;
    minfo.specular_factor = unpackHalf2x16(data5).x;
    minfo.base_factor = unpackHalf2x16(data5).y;
    minfo.num_frames = data4 & 0xffffu;
    minfo.next_frame = (data4 >> 16u) & (MAX_PBR_MATERIALS - 1);

    // Camera materials use the light style bits for the camera ID.
    if ((material_id & MATERIAL_KIND_MASK) != MATERIAL_KIND_CAMERA)
    {
        uint light_style = (material_id & MATERIAL_LIGHT_STYLE_MASK) >> MATERIAL_LIGHT_STYLE_SHIFT;
        if (light_style != 0u)
            minfo.emissive_factor *= q2_light_buffer[0].light_styles[light_style];
    }
    return minfo;
}

uint animate_material(uint material, int frame)
{
    if (frame > 0)
    {
        uint new_material = material;
        MaterialInfo minfo = get_material_info(new_material);
        frame = frame % int(max(minfo.num_frames, 1u));
        // The chain is as long as the animation; bounded in case the table is not.
        for (int i = 0; i < 64 && frame > 0; ++i, --frame)
        {
            new_material = minfo.next_frame;
            minfo = get_material_info(new_material);
        }
        material = new_material | (material & ~MATERIAL_INDEX_MASK);
    }
    return material;
}

LightPolygon get_light_polygon(uint index)
{
    float4 p0 = q2_light_buffer[0].light_polys[index * LIGHT_POLY_VEC4S + 0];
    float4 p1 = q2_light_buffer[0].light_polys[index * LIGHT_POLY_VEC4S + 1];
    float4 p2 = q2_light_buffer[0].light_polys[index * LIGHT_POLY_VEC4S + 2];
    float4 p3 = q2_light_buffer[0].light_polys[index * LIGHT_POLY_VEC4S + 3];

    LightPolygon light;
    light.positions[0] = p0.xyz;
    light.positions[1] = p1.xyz;
    light.positions[2] = p2.xyz;
    light.color = float3(p0.w, p1.w, p2.w);
    light.light_style_scale = p3.x;
    light.prev_style_scale = p3.y;
    return light;
}

// The first three of four 16-bit floats.
float3 q2_unpack_offset(uint2 v) { return float3(unpackHalf2x16(v.x), unpackHalf2x16(v.y).x); }

Triangle load_triangle(uint buffer_idx, uint prim_id)
{
    VboPrimitive prim = primitive_buffers[NonUniformResourceIndex(buffer_idx)][prim_id];

    Triangle t;
    t.positions[0] = prim.pos0;
    t.positions[1] = prim.pos1;
    t.positions[2] = prim.pos2;
    t.positions_prev[0] = prim.pos0 + q2_unpack_offset(prim.custom0);
    t.positions_prev[1] = prim.pos1 + q2_unpack_offset(prim.custom1);
    t.positions_prev[2] = prim.pos2 + q2_unpack_offset(prim.custom2);
    t.tangents[0] = decode_normal(prim.tangents.x);
    t.tangents[1] = decode_normal(prim.tangents.y);
    t.tangents[2] = decode_normal(prim.tangents.z);
    t.normals[0] = decode_normal(prim.normals.x);
    t.normals[1] = decode_normal(prim.normals.y);
    t.normals[2] = decode_normal(prim.normals.z);
    t.tex_coords[0] = prim.uv0;
    t.tex_coords[1] = prim.uv1;
    t.tex_coords[2] = prim.uv2;
    t.material_id = prim.material_id;
    t.shell = prim.shell;
    t.cluster = prim.cluster;
    t.instance_index = prim.instance;
    t.instance_prim = 0;
    float2 emissive_and_alpha = unpackHalf2x16(prim.emissive_and_alpha);
    t.emissive_factor = emissive_and_alpha.x;
    t.alpha = emissive_and_alpha.y;
    return t;
}

Triangle load_and_transform_triangle(int instance_idx, uint buffer_idx, uint prim_id)
{
    Triangle t = load_triangle(buffer_idx, prim_id);

    if (instance_idx >= 0)
    {
        // Instance of a static mesh: transform the vertices.
        float4x4 transform = q2_instance_buffer[0].model_instances[instance_idx].transform;
        float4x4 transform_prev = q2_instance_buffer[0].model_instances[instance_idx].transform_prev;
        uint material = q2_instance_buffer[0].model_instances[instance_idx].material;
        uint alpha_and_frame = q2_instance_buffer[0].model_instances[instance_idx].alpha_and_frame;

        for (uint i = 0; i < 3; ++i)
        {
            t.positions[i] = mul(transform, float4(t.positions[i], 1.0f)).xyz;
            t.positions_prev[i] = mul(transform_prev, float4(t.positions_prev[i], 1.0f)).xyz;
            t.normals[i] = normalize(mul(transform, float4(t.normals[i], 0.0f)).xyz);
            t.tangents[i] = normalize(mul(transform, float4(t.tangents[i], 0.0f)).xyz);
        }

        if (material != 0u)
        {
            t.material_id = material;
            t.shell = q2_instance_buffer[0].model_instances[instance_idx].shell;
        }
        t.material_id = animate_material(t.material_id, int(alpha_and_frame >> 16u));
        t.cluster = q2_instance_buffer[0].model_instances[instance_idx].cluster;
        t.emissive_factor = 1.0f;
        t.alpha *= unpackHalf2x16(alpha_and_frame).x;
        t.instance_index = uint(instance_idx);
        t.instance_prim = prim_id - q2_instance_buffer[0].model_instances[instance_idx].render_prim_offset;
    }
    else if (buffer_idx == VERTEX_BUFFER_INSTANCED)
    {
        // An animated mesh, already in world space: only its primitive offset is missing.
        t.instance_prim = prim_id - q2_instance_buffer[0].model_instances[t.instance_index].render_prim_offset;
    }
    else if (buffer_idx == VERTEX_BUFFER_WORLD)
    {
        t.instance_index = ~0u;
        t.instance_prim = prim_id;
    }
    return t;
}

// A ray-query hit to (model instance, primitive), as
// get_model_index_and_prim_offset in path_tracer_hit_shaders.h.
// `instanceIndex` is the instance's position in the acceleration structure.
void get_model_index_and_prim_offset(uint instanceIndex, uint geometryIndex, out int model_index, out uint prim_offset)
{
    model_index = q2_instance_buffer[0].tlas_instance_model_indices[instanceIndex];
    if (model_index >= 0)
    {
        model_index += int(geometryIndex);
        prim_offset = q2_instance_buffer[0].model_instances[model_index].render_prim_offset;
    }
    else
    {
        prim_offset = q2_instance_buffer[0].tlas_instance_prim_offsets[instanceIndex];
    }
}

// Alpha test of a masked surface (pt_logic_masked): true when the ray stops.
bool q2_masked_hit(uint instanceIndex, uint geometryIndex, uint buffer, uint primitiveIndex, float2 bary)
{
    int model;
    uint offset;
    get_model_index_and_prim_offset(instanceIndex, geometryIndex, model, offset);
    Triangle t = load_and_transform_triangle(model, buffer, primitiveIndex + offset);
    MaterialInfo m = get_material_info(t.material_id);
    if (m.mask_texture == 0u) return true;
    float2 uv = q2_interpolate(t.tex_coords, q2_bary3(bary));
    perturb_tex_coord(t.material_id, global_ubo.time, uv);
    return global_textureLod(m.mask_texture, uv, 0.0f).x >= 0.5f;
}

// ---- brdf.glsl -------------------------------------------------------------
float RoughnessSquareToSpecPower(float alpha) { return max(0.01f, 2.0f / (square(alpha) + 1e-4f) - 2.0f); }

float G_Smith_over_4_NdotV(float roughness, float NdotV, float NdotL)
{
    float alpha = square(roughness);
    float g1 = NdotL / (NdotL + sqrt(square(alpha) + (1.0f - square(alpha)) * square(NdotL)));
    float g2 = 1.0f / (NdotV + sqrt(square(alpha) + (1.0f - square(alpha)) * square(NdotV)));
    return g1 * g2;
}

float3 schlick_fresnel(float3 F0, float HdotV, float specular_factor)
{
    float3 F = F0 + (float3(1.0f) - F0) * pow(1.0f - HdotV, 5.0f);
    return saturate(F * specular_factor);
}

// V points towards the surface (the view direction of the G-buffer).
float3 GGX_times_NdotL(float3 V, float3 L, float3 N, float roughness, float3 F0, float NoH_offset,
                       float specular_factor, out float3 F)
{
    float3 H = normalize(L - V);
    float NoL = max(0.0f, dot(N, L));
    float VoH = max(0.0f, -dot(V, H));
    float NoV = max(0.0f, -dot(N, V));
    float NoH = saturate(dot(N, H) + NoH_offset);

    F = schlick_fresnel(F0, VoH, specular_factor);
    if (NoL > 0.0f && VoH > 0.0f)
    {
        float G = G_Smith_over_4_NdotV(roughness, NoV, NoL);
        float alpha = square(max(roughness, 0.02f));
        float D = square(alpha) / (M_PI * square(square(NoH) * square(alpha) + (1.0f - square(NoH))));
        return F * (D * G);
    }
    return float3(0);
}

void get_reflectivity(float3 base_color, float metallic, out float3 o_albedo, out float3 o_base_reflectivity)
{
    const float dielectric_specular = 0.04f;
    o_albedo = lerp(base_color * (1.0f - dielectric_specular), float3(0), metallic);
    o_base_reflectivity = lerp(float3(dielectric_specular), base_color, metallic);
}

// ---- path_tracer_rgen.h ----------------------------------------------------
float3 env_map(float3 direction, bool remove_sun)
{
    direction = mul(global_ubo.environment_rotation_matrix, float4(direction, 0)).xyz;

    float3 envmap = float3(0);
    if (global_ubo.environment_type == ENVIRONMENT_DYNAMIC)
    {
        envmap = q2_sample_physical_sky(direction.xzy).rgb;
        if (remove_sun)
        {
            // roughly remove the sun from the env map
            envmap = min(envmap, float3((1.0f - dot(direction, global_ubo.sun_direction_envmap)) * 200.0f));
        }
    }
    else if (global_ubo.environment_type == ENVIRONMENT_STATIC)
    {
        envmap = q2_sample_envmap(direction.xzy).rgb;
        float avg = (envmap.x + envmap.y + envmap.z) / 3.0f;
        envmap = lerp(envmap, float3(avg), global_ubo.pt_envmap_desaturate) * global_ubo.pt_envmap_brightness;
    }
    return envmap;
}

float3 correct_emissive(float3 emissive) { return max(float3(0), emissive + float3(EMISSIVE_TRANSFORM_BIAS)); }

float3 sample_emissive_texture(MaterialInfo minfo, float2 tex_coord, float mip_level)
{
    if (minfo.emissive_texture == 0u)
        return float3(0);
    return correct_emissive(global_textureLod(minfo.emissive_texture, tex_coord, mip_level).rgb) * minfo.emissive_factor;
}

// Whether the sun can reach a cluster at all (~0u: unknown, so yes).
bool q2_sky_visible(uint cluster_idx)
{
    return cluster_idx == ~0u || cluster_idx >= MAX_LIGHT_LISTS ||
           (q2_light_buffer[0].sky_visibility[cluster_idx >> 5u] & (1u << (cluster_idx & 31u))) != 0u;
}

// A direction to the sun's disk, chosen by `u`.
float3 q2_sun_direction(float2 u)
{
    float2 disk = sample_disk(u) * global_ubo.sun_tan_half_angle;
    return normalize(global_ubo.sun_direction + global_ubo.sun_tangent * disk.x + global_ubo.sun_bitangent * disk.y);
}

// ---- light_lists.h ---------------------------------------------------------
// Arvo's stratified sampling of a spherical triangle (see light_lists.h).
float3 sample_projected_triangle(float3 pt, float3 positions[3], float2 rnd, out float3 light_normal, out float pdfw)
{
    light_normal = normalize(cross(positions[1] - positions[0], positions[2] - positions[0]));

    float3 a = positions[0] - pt, b = positions[1] - pt, c = positions[2] - pt;
    float o = dot(light_normal, a);

    float3 A = normalize(a), B = normalize(b), C = normalize(c);
    float3 cross_BC = cross(B, C);
    float3 norm_AB = normalize(cross(A, B));
    float3 norm_CA = normalize(cross(C, A));

    float cos_c = dot(A, B);
    float cos_alpha = dot(norm_AB, -norm_CA);
    float area = 2.0f * atan2(abs(dot(A, cross_BC)), 1.0f + cos_c + dot(B, C) + dot(A, C));

    float new_area = rnd.x * area;
    float sin_alpha = sqrt(max(0.0f, 1.0f - cos_alpha * cos_alpha));
    float sin_new_area = sin(new_area);
    float cos_new_area = cos(new_area);

    float p = sin_new_area * cos_alpha - cos_new_area * sin_alpha;
    float q = cos_new_area * cos_alpha + sin_new_area * sin_alpha;
    float u = q - cos_alpha;
    float v = p + sin_alpha * cos_c;

    float cos_b = clamp(((v * q - u * p) * cos_alpha - v) / ((v * p + u * q) * sin_alpha), -1.0f, 1.0f);
    float3 new_C = cos_b * A + sqrt(1.0f - cos_b * cos_b) * normalize(C - dot(C, A) * A);

    float z = 1.0f - rnd.y * (1.0f - dot(new_C, B));
    float3 direction = z * B + sqrt(max(0.0f, 1.0f - z * z)) * normalize(new_C - dot(new_C, B) * B);

    float3 lo = direction * (o / dot(light_normal, direction));
    pdfw = 1.0f / area;
    return pt + lo;
}

float compute_dynlight_sphere(DynLightData light, float3 p, out float3 position_light, float3 rng)
{
    float3 c = light.center - p;
    float dist = length(c);
    float rdist = 1.0f / dist;
    float3 L = c * rdist;

    float irradiance = 2.0f * (1.0f - sqrt(max(0.0f, 1.0f - square(light.radius * rdist))));

    float3 tangent, bitangent;
    construct_ONB_frisvad(L, tangent, bitangent);

    float3 diskpt;
    diskpt.xy = sample_disk(rng.yz);
    diskpt.z = sqrt(max(0.0f, 1.0f - diskpt.x * diskpt.x - diskpt.y * diskpt.y));

    position_light = light.center + (tangent * diskpt.x + bitangent * diskpt.y - L * diskpt.z) * light.radius;
    return irradiance;
}

float compute_dynlight_spot(DynLightData light, uint spot_style, float3 p, out float3 position_light, float3 rng)
{
    float3 tangent, bitangent;
    construct_ONB_frisvad(light.spot_direction, tangent, bitangent);

    float2 diskpt = sample_disk(rng.yz);
    position_light = light.center + (tangent * diskpt.x + bitangent * diskpt.y) * light.radius;

    float3 c = position_light - p;
    float rdist = 1.0f / length(c);
    float3 L = c * rdist;

    // Cosine of the angle between the spot's axis and the emitted ray.
    float cosTheta = dot(-L, light.spot_direction);

    float falloff = 0.0f;
    if (spot_style == DYNLIGHT_SPOT_EMISSION_PROFILE_FALLOFF)
    {
        float2 spot_falloff = unpackHalf2x16(light.spot_data);
        float cosTotalWidth = spot_falloff.x;
        float cosFalloffStart = spot_falloff.y;
        if (cosTheta < cosTotalWidth)
            falloff = 0.0f;
        else if (cosTheta > cosFalloffStart)
            falloff = 1.0f;
        else
        {
            float delta = (cosTheta - cosTotalWidth) / (cosFalloffStart - cosTotalWidth);
            falloff = (delta * delta) * (delta * delta);
        }
    }
    else if (spot_style == DYNLIGHT_SPOT_EMISSION_PROFILE_AXIS_ANGLE_TEXTURE)
    {
        float totalWidth = unpackHalf2x16(light.spot_data).x;
        uint texture_num = light.spot_data >> 16u;
        if (cosTheta >= 0.0f)
        {
            float tc = saturate(acos(cosTheta) / totalWidth);
            falloff = global_textureLod(texture_num, float2(tc, 0), 0).r;
        }
    }

    return 2.0f * falloff * square(rdist);
}

// Unshadowed size (irradiance per unit of radiance) of one dynamic light at p
// and a point of it, chosen by rng.yz; rng 0 gives its middle.
float q2_dynamic_light(DynLightData light, float3 p, out float3 position_light, float3 rng)
{
    if ((light.type & 0xffffu) == DYNLIGHT_SPHERE)
        return compute_dynlight_sphere(light, p, position_light, rng);
    return compute_dynlight_spot(light, light.type >> 16u, p, position_light, rng);
}

// ---- Frame layout ----------------------------------------------------------
// The lighting passes work on the checkerboarded frame: two fields of half
// the width side by side, each holding every other pixel of the screen (see
// checkerboard_interleave.comp).
int2 q2_frame_size() { return int2(global_ubo.width, global_ubo.height); }
int q2_field_width() { return global_ubo.width / 2; }
int q2_field_of(int2 ipos) { return ipos.x >= q2_field_width() ? 1 : 0; }

// Screen pixel of a pixel of the checkerboarded frame (get_image_position in
// path_tracer_rgen.h).
int2 q2_screen_pixel(int2 ipos)
{
    int field = q2_field_of(ipos);
    int x = ipos.x - field * q2_field_width();
    bool even = field == 0;
    if (global_ubo.pt_swap_checkerboard != 0)
        even = !even;
    return int2(even ? x * 2 + (ipos.y & 1) : x * 2 + 1 - (ipos.y & 1), ipos.y);
}
