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
#pragma once
// The buffers, besides the scene's, that several passes read and write.
// ri_pass.c binds them by name. Include after `import Q2Scene;`; a file's own
// resources in Q2_SET_PASS start at Q2_PASS_BINDING_FIRST.
#include "Q2SceneBindings.h"

#define Q2_PASS_BINDING_FIRST 8

[[vk::binding(0, Q2_SET_PASS)]] RWStructuredBuffer<ToneMappingBuffer> q2_tonemap_buffer;
[[vk::binding(1, Q2_SET_PASS)]] RWStructuredBuffer<ReadbackBuffer> q2_readback;
