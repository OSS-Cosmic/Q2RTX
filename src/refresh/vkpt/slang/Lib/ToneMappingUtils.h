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
// shader/tone_mapping_utils.glsl: the constants shared by the tone mapping
// shaders (see tone_mapping_histogram.comp for the tone mapper).

// These constants determine how we convert from floating-point to fixed-point
// when performing atomic additions in the histogram computation code.
#define FIXED_POINT_FRAC_BITS 7
#define FIXED_POINT_FRAC_MULTIPLIER (1 << FIXED_POINT_FRAC_BITS)

// These are the maximum log (base 2) luminance values (i.e. photographic stops)
// represented in the tone mapping histogram.
// Anything below min_log_luminance will not be counted in the tone mapping
// histogram, and will be an inky black on-screen.
static const float min_log_luminance = -24.0f;
static const float max_log_luminance = 8.0f;

// To map min_log_luminance to 0 and max_log_luminance to 1, we can use the
// function f(x) = (x - min_log_luminance)/(max_log_luminance - min_log_luminance).
// However, if we instead express this as
// x/(max_log_luminance - min_log_luminance) - min_log_luminance/(max_log_luminance - min_log_luminance),
// then we can compute f(x) using a single fused multiply-add instruction.
static const float log_luminance_scale = 1.0f / (max_log_luminance - min_log_luminance);
static const float log_luminance_bias = -min_log_luminance * log_luminance_scale;
