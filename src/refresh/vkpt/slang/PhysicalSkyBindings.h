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

#pragma once
// Bindings of the environment shaders (physical_sky.c).
[[vk::binding(0, Q2_SET_PASS)]] [[vk::image_format("rgba16f")]] WTexture2DArray<float4> gPhysicalSkyOut; // the cube's faces
// SunColorBuffer, as plain integers for the atomics.
[[vk::binding(1, Q2_SET_PASS)]] RWStructuredBuffer<int> gSunColor;
#define SUN_COLOR_ACCUM_SUN 0
#define SUN_COLOR_ACCUM_SKY 4
