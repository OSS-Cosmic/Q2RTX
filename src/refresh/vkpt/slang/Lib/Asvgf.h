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
#pragma once
// shader/asvgf.glsl: the constants and kernels of the A-SVGF passes. The
// notes about the filters are in the GLSL file. It defines no function; its
// SH helpers are in Utils.h.
#include "Utils.h"

#define STRATUM_OFFSET_SHIFT 3
#define STRATUM_OFFSET_MASK ((1 << STRATUM_OFFSET_SHIFT) - 1)

static const float gaussian_kernel[2][2] = {
    { 1.0f / 4.0f, 1.0f / 8.0f },
    { 1.0f / 8.0f, 1.0f / 16.0f }
};

static const float wavelet_factor = 0.5f;
static const float wavelet_kernel[2][2] = {
    { 1.0f, wavelet_factor },
    { wavelet_factor, wavelet_factor * wavelet_factor }
};
