/*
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


/* Radiance cascades: the renderer's lighting. World-space probes arranged in
 * cascades carry the bounce light, per-pixel shadow rays the direct light. The
 * result lands in the PT_COLOR_* images that compositing reads; primary rays
 * and reflections/refractions (path_tracer.c) provide the G-buffer.
 *
 * The passes are compute shaders written in Slang (slang/RC) that trace with
 * inline ray queries, recorded through RI. They need VK_KHR_ray_query. */
#ifndef VKPT_RC_H_
#define VKPT_RC_H_

#include <stdbool.h>
#include "ri_types.h"

/* Init-table rows ("rc", "rc|", "rcI" in main.c). */
enum RIResult_e vkpt_rc_initialize(void);
enum RIResult_e vkpt_rc_destroy(void);
enum RIResult_e vkpt_rc_create_pipelines(void);
enum RIResult_e vkpt_rc_destroy_pipelines(void);
enum RIResult_e vkpt_rc_create_images(void);
enum RIResult_e vkpt_rc_destroy_images(void);

/* Forget what the probes and the screen histories hold (a new map). */
void vkpt_rc_reset(void);

/* Records the frame's lighting. Returns false, having recorded nothing, only
 * for an empty frame (no pixels, or no acceleration structure yet). */
bool vkpt_rc_record(struct RICmd *cmd_buf);

#endif
