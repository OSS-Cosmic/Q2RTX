/*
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
#pragma once
// shader/sky.h and shader/god_rays_shared.h, binding-free.
//
// sky.h: the flag tests take global_ubo.physical_sky_flags as a parameter.
// god_rays_shared.h: only GetRotatedGridOffset is arithmetic. Its shadow map
// (TEX_SHADOW_MAP), push constant (pass_index) and the
// IMG_/TEX_GODRAYS_INTERMEDIATE aliases belong to the binding layer.

#define PHYSICAL_SKY_FLAG_NONE            (0)

#define PHYSICAL_SKY_FLAG_USE_SKYBOX      (1 << 0)
#define PHYSICAL_SKY_FLAG_DRAW_MOUNTAINS  (1 << 1)
#define PHYSICAL_SKY_FLAG_DRAW_CLOUDS     (1 << 2)

#define PHYSICAL_SKY_MASK_OFFSET (PHYSICAL_SKY_FLAG_DRAW_CLOUDS - 1)

bool useSkybox(int physical_sky_flags)
{
    return (physical_sky_flags & PHYSICAL_SKY_FLAG_USE_SKYBOX) != 0;
}

bool drawMountains(int physical_sky_flags)
{
    return (physical_sky_flags & PHYSICAL_SKY_FLAG_DRAW_MOUNTAINS) != 0;
}

bool drawClouds(int physical_sky_flags)
{
    return (physical_sky_flags & PHYSICAL_SKY_FLAG_DRAW_CLOUDS) != 0;
}

// ---- god_rays_shared.h -----------------------------------------------------
int2 GetRotatedGridOffset(int2 pixelPos)
{
    return int2(pixelPos.y & 0x1, 1 - (pixelPos.x & 0x1));
}
