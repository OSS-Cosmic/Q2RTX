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

#ifndef VKPT_RI_HOST_H_
#define VKPT_RI_HOST_H_

/* The renderer's connection to RI (src/refresh/ri), on Vulkan or Metal. RI owns the
 * device and its queues, the swapchain, and the per-frame command rings; this
 * interface starts it for the game's window and hands out what the passes record
 * through. */

#include <stdbool.h>
#include <stdint.h>
#include "ri_types.h"
#include "ri_swapchain.h"

#ifdef __cplusplus
extern "C" {
#endif

struct RIDevice;
struct RICmd;
struct RIQueue;
struct RISwapchain;
struct RICommandRingBuffer;

/* --- device -------------------------------------------------------------- */

/* The graphics API is chosen by the build: Metal where RI has it, else Vulkan. */
#define VKPT_USE_METAL (DEVICE_IMPL_MTL)

/* Starts RI on the window SDL has made, and makes a device on the first GPU
 * with ray queries. On failure `error` receives a message for the user. */
bool vkpt_ri_create_device(bool validation, char *error, size_t error_size);

/* Destroys the surface, the device and the renderer. Rings and the swapchain must be
 * gone already. */
void vkpt_ri_destroy(void);

/* NULL until vkpt_ri_create_device succeeds. */
struct RIDevice *vkpt_ri_device(void);
struct RIQueue *vkpt_ri_graphics_queue(void);
/* The graphics queue when the GPU has no separate one. */
struct RIQueue *vkpt_ri_transfer_queue(void);
/* Waits until the GPU has finished everything submitted so far. */
void vkpt_ri_wait_idle(void);

/* --- swapchain ----------------------------------------------------------- */

typedef struct vkpt_ri_swapchain_desc_s {
	bool hdr; /* scRGB; see vkpt_ri_supports_hdr */
	bool vsync;
	uint32_t width;
	uint32_t height;
} vkpt_ri_swapchain_desc_t;

/* False while the window is minimized and cannot have a swapchain. */
bool vkpt_ri_window_has_area(void);
/* Whether the window can be given an HDR swapchain. */
bool vkpt_ri_supports_hdr(void);

/* There is one swapchain at a time. Returns NULL on failure. */
struct RISwapchain *vkpt_ri_create_swapchain(const vkpt_ri_swapchain_desc_t *desc);
void vkpt_ri_destroy_swapchain(void);

/* Acquires the next image. The submit that renders into it takes the wait and
 * the signal of ri_swapchain_submit_sync(); vkpt_ri_present() comes after it. */
enum RISwapchainStatus_e vkpt_ri_acquire_image(uint32_t *image_index);
enum RISwapchainStatus_e vkpt_ri_present(void);

/* --- command rings ------------------------------------------------------- */

/* One pool of command buffers per frame in flight, on the graphics or the
 * transfer queue. */
struct RICommandRingBuffer *vkpt_ri_ring_create(bool transfer_queue, uint32_t frames_in_flight);
void vkpt_ri_ring_destroy(struct RICommandRingBuffer *ring);
/* Selects the pool of `frame_index` and makes all of its command buffers
 * available again. */
void vkpt_ri_ring_rewind(struct RICommandRingBuffer *ring, uint32_t frame_index);
/* Returns a command buffer that is already recording, or NULL when the
 * frame's pool is used up. */
struct RICmd *vkpt_ri_ring_begin(struct RICommandRingBuffer *ring);

#ifdef __cplusplus
}
#endif

#endif /* VKPT_RI_HOST_H_ */
