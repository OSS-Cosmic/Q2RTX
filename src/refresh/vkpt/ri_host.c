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

/* See ri_host.h. */

#include "shared/shared.h"
#include "common/common.h"
#include "common/files.h"

#include "ri_host.h"

#include "ri_types.h"
#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_swapchain.h"
#include "ri_command_ring_buffer.h"
#include "ri_program.h"
#include "ri_window.h"

/* unix/video/sdl.c, which every platform builds */
#if (DEVICE_IMPL_MTL)
extern void *get_sdl_metal_layer(void);
#endif
#if (DEVICE_IMPL_VULKAN)
extern bool get_sdl_vulkan_extensions(const char **names, unsigned *count);
extern bool create_sdl_vulkan_surface(void *instance, uint64_t *surface);
#endif

static struct RIDevice ri_device;
static bool ri_device_valid = false;
static bool ri_renderer_valid = false;
static struct RIWindowSurface ri_surface;
static struct RISwapchain ri_swapchain;
static bool ri_swapchain_valid = false;

/* --- hooks ---------------------------------------------------------------- */

static void log_sink(enum RILogLevel_e level, const char *message, void *user)
{
	(void)user;
	switch (level) {
	case RI_LOG_FATAL:
		Com_Error(ERR_FATAL, "RI: %s", message);
		break;
	case RI_LOG_ERROR:
		Com_EPrintf("RI: %s\n", message);
		break;
	case RI_LOG_WARNING:
		Com_WPrintf("RI: %s\n", message);
		break;
	default:
		Com_DPrintf("RI: %s\n", message);
		break;
	}
}

/* RI asks for "<name>.spv" on Vulkan, and on Metal for "<name>.metal", then
 * "<name>.metal.meta" and the reflection document the latter names
 * ("<name>.metal.reflection-v1.json"); all of them live next to the GLSL
 * shaders. cmake/compileSlang.cmake keeps the longest of these names short
 * enough for a pak. RI releases the buffer with free(), so the file is copied
 * out of the zone allocator. */
static void *load_shader(void *user, const char *name, size_t *out_size)
{
	(void)user;
	*out_size = 0;

	char path[MAX_OSPATH];
	if (Q_snprintf(path, sizeof(path), "shader_vkpt/%s", name) >= sizeof(path))
		return NULL;

	void *file = NULL;
	int len = FS_LoadFile(path, &file);
	if (!file || len <= 0) {
		if (file)
			FS_FreeFile(file);
		return NULL;
	}

	void *copy = malloc((size_t)len);
	if (copy) {
		memcpy(copy, file, (size_t)len);
		*out_size = (size_t)len;
	}
	FS_FreeFile(file);
	return copy;
}

/* --- device --------------------------------------------------------------- */

static bool init_renderer(bool validation, char *error, size_t error_size)
{
	struct RIWindowInit init;
	memset(&init, 0, sizeof(init));
	init.api = VKPT_USE_METAL ? RI_DEVICE_API_MTL : RI_DEVICE_API_VK;
	init.applicationName = "quake 2 pathtracing";
	init.validation = validation;

#if (VKPT_USE_METAL)
	init.window.metalLayer = get_sdl_metal_layer();
#else
	const char *extensions[16];
	unsigned num_extensions = q_countof(extensions);
	if (!get_sdl_vulkan_extensions(extensions, &num_extensions)) {
		Q_snprintf(error, error_size, "Couldn't get SDL2 Vulkan extensions");
		return false;
	}
	init.window.vkInstanceExtensions = extensions;
	init.window.vkInstanceExtensionCount = num_extensions;
	init.window.vkCreateSurface = create_sdl_vulkan_surface;
#endif

	const enum RIResult_e result = ri_window_init_renderer(&init);
	if (result != RI_SUCCESS) {
		Q_snprintf(error, error_size, result == RI_INCOMPLETE_DEVICE
			? "A Vulkan instance extension the window requires is not available."
			: "%s is not available.", VKPT_USE_METAL ? "Metal" : "Vulkan");
		return false;
	}
	ri_renderer_valid = true;

	if (validation) {
		if (RIValidationIsActive())
			Com_WPrintf("Graphics API validation is enabled, expect degraded game performance.\n");
		else
			Com_WPrintf("The Vulkan validation layer was requested through cvar vk_validation but is not available.\n");
	}

	if (!ri_window_surface_create(&ri_surface, &init.window)) {
		Q_snprintf(error, error_size, "The window has no surface to present to.");
		return false;
	}
	return true;
}

static bool init_device(char *error, size_t error_size)
{
	uint32_t num_adapters = 0;
	EnumerateRIAdapters(NULL, &num_adapters);
	struct RIPhysicalAdapter *adapters = calloc(max(num_adapters, 1), sizeof(*adapters));
	EnumerateRIAdapters(adapters, &num_adapters);

	/* The first GPU with ray queries is used; every pass that traces needs them. */
	struct RIPhysicalAdapter *adapter = NULL;
	for (uint32_t i = 0; i < num_adapters; i++) {
		Com_Printf("GPU %u: %s%s\n", i, adapters[i].name,
			adapters[i].isRayQuerySupported ? "" : " (no ray queries)");
		if (!adapter && adapters[i].isRayQuerySupported)
			adapter = adapters + i;
	}
	if (!adapter) {
		free(adapters);
		Q_snprintf(error, error_size, "No ray tracing capable GPU found.");
		return false;
	}
	Com_Printf("Using %s through %s\n", adapter->name, VKPT_USE_METAL ? "Metal" : "Vulkan");

	struct RIDeviceDesc device_desc;
	memset(&device_desc, 0, sizeof(device_desc));
	device_desc.physicalAdapter = adapter;
	device_desc.requestRayTracing = 1;
	device_desc.requestRayQuery = 1;

	memset(&ri_device, 0, sizeof(ri_device));
	const int result = ri_device_init(&ri_device, &device_desc);
	free(adapters); /* ri_device_init copied the adapter it was given */
	if (result != RI_SUCCESS || !RIDeviceIsValid(&ri_device)) {
		Q_snprintf(error, error_size, "Failed to create a graphics device%s.", VKPT_USE_METAL ? ""
			: " (Vulkan 1.3, or 1.2 with VK_KHR_synchronization2, and scalar block layout are required)");
		return false;
	}
	ri_device_valid = true;

	if (!ri_device.rayQueryEnabled || !ri_device.accelerationStructureEnabled) {
		Q_snprintf(error, error_size, "The graphics device was created without ray query support.");
		return false;
	}
	if (!ri_window_surface_is_presentable(&ri_surface, &ri_device)) {
		Q_snprintf(error, error_size, "Could not find a suitable graphics queue for the window.");
		return false;
	}
	return true;
}

bool vkpt_ri_create_device(bool validation, char *error, size_t error_size)
{
	error[0] = 0;
	ri_set_log_sink(log_sink, NULL);
	ri_set_shader_loader(load_shader, NULL);

	if (!init_renderer(validation, error, error_size) || !init_device(error, error_size)) {
		vkpt_ri_destroy();
		return false;
	}
	return true;
}

void vkpt_ri_destroy(void)
{
	if (ri_device_valid) {
		ri_device_dispose(&ri_device);
		ri_device_valid = false;
	}
	if (ri_renderer_valid) {
		ri_window_surface_dispose(&ri_surface);
		ShutdownRIRenderer();
		ri_renderer_valid = false;
	}
}

struct RIDevice *vkpt_ri_device(void)
{
	return ri_device_valid ? &ri_device : NULL;
}

struct RIQueue *vkpt_ri_graphics_queue(void)
{
	return &ri_device.queues[RI_QUEUE_GRAPHICS];
}

struct RIQueue *vkpt_ri_transfer_queue(void)
{
	return ri_device_get_queue(&ri_device, RI_QUEUE_COPY);
}

void vkpt_ri_wait_idle(void)
{
	if (ri_device_valid)
		ri_device_wait_idle(&ri_device);
}

/* --- swapchain ------------------------------------------------------------ */

static struct RISwapchainDesc get_swapchain_desc(bool hdr)
{
	struct RISwapchainDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.format = hdr ? RI_SWAPCHAIN_BT709_G10_16BIT : RI_SWAPCHAIN_BT709_G22_8BIT;
	desc.srgb = true;
	desc.requestImageCount = VKPT_USE_METAL ? 3 : 2;
	desc.queue = &ri_device.queues[RI_QUEUE_GRAPHICS];
	desc.sourceType = RI_SWAPCHAIN_SOURCE_SURFACE;
	desc.source.surface = &ri_surface;
	return desc;
}

bool vkpt_ri_window_has_area(void)
{
	return ri_device_valid && ri_window_surface_has_area(&ri_surface, &ri_device);
}

bool vkpt_ri_supports_hdr(void)
{
	const struct RISwapchainDesc desc = get_swapchain_desc(true);
	return ri_device_valid && ri_swapchain_format_is_supported(&ri_device, &desc);
}

struct RISwapchain *vkpt_ri_create_swapchain(const vkpt_ri_swapchain_desc_t *desc)
{
	if (!ri_device_valid || ri_swapchain_valid)
		return NULL;

	struct RISwapchainDesc swapchain_desc = get_swapchain_desc(desc->hdr);
	swapchain_desc.width = (uint16_t)desc->width;
	swapchain_desc.height = (uint16_t)desc->height;
	swapchain_desc.vsync = desc->vsync;

	ri_swapchain = ri_swapchain_create(&ri_device, &swapchain_desc);
	if (ri_swapchain_is_empty(&ri_swapchain)) {
		ri_swapchain_dispose(&ri_swapchain, &ri_device);
		memset(&ri_swapchain, 0, sizeof(ri_swapchain));
		return NULL;
	}
	ri_swapchain_valid = true;
	return &ri_swapchain;
}

void vkpt_ri_destroy_swapchain(void)
{
	if (!ri_swapchain_valid)
		return;
	ri_swapchain_dispose(&ri_swapchain, &ri_device);
	memset(&ri_swapchain, 0, sizeof(ri_swapchain));
	ri_swapchain_valid = false;
}

enum RISwapchainStatus_e vkpt_ri_acquire_image(uint32_t *image_index)
{
	if (!ri_swapchain_valid)
		return RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
	return RISwapchainAcquireNextTexture(&ri_device, &ri_swapchain, image_index);
}

enum RISwapchainStatus_e vkpt_ri_present(void)
{
	if (!ri_swapchain_valid)
		return RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
	return RISwapchainPresent(&ri_device, &ri_swapchain);
}

/* --- command rings -------------------------------------------------------- */

struct RICommandRingBuffer *vkpt_ri_ring_create(bool transfer_queue, uint32_t frames_in_flight)
{
	if (!ri_device_valid)
		return NULL;

	struct RIQueue *queue = transfer_queue ? vkpt_ri_transfer_queue() : vkpt_ri_graphics_queue();

	struct RICommandRingBuffer *ring = calloc(1, sizeof(*ring));
	/* The renderer orders its submits with timelines (vkpt_submit_command_buffer). */
	ri_command_ring_buffer_init(ring, &ri_device, queue, frames_in_flight,
		RI_COMMAND_RING_CMD_PER_POOL, false);
	return ring;
}

void vkpt_ri_ring_destroy(struct RICommandRingBuffer *ring)
{
	if (!ring)
		return;
	ri_command_ring_buffer_dispose(ring, &ri_device);
	free(ring);
}

void vkpt_ri_ring_rewind(struct RICommandRingBuffer *ring, uint32_t frame_index)
{
	ri_command_ring_buffer_rewind(ring, frame_index);
}

struct RICmd *vkpt_ri_ring_begin(struct RICommandRingBuffer *ring)
{
	if (ring->cmdIndex >= ring->cmdPerPool)
		return NULL;

	struct RICommandRingElement element = ri_command_ring_buffer_acquire(ring, &ri_device, 1);
	/* The pools allow per-buffer reset, so beginning a buffer that was used in
	 * an earlier frame resets it. */
	ri_cmd_begin(&element.cmds[0], &ri_device);
	return &element.cmds[0];
}
