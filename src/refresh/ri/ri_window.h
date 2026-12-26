#ifndef RI_WINDOW_H
#define RI_WINDOW_H

/* Starting RI for an application that has one window. The host names its window
 * once, in a RIWindowSystem; everything a backend needs beyond that (instance
 * extensions, a surface that outlives the swapchains made on it) is handled here. */

#include "ri_preamble.h"
#include "ri_swapchain.h"
#include <stdbool.h>
#include <stdint.h>

struct RIDevice;
#if (DEVICE_IMPL_VULKAN)
struct RIVkInstanceRequirements;
#endif

struct RIWindowSystem {
  /* [mtl] The window's CAMetalLayer. */
  void *metalLayer;
  /* [vk] The instance extensions the window's surface needs. */
  const char *const *vkInstanceExtensions;
  uint32_t vkInstanceExtensionCount;
  /* [vk] Makes the surface: `vkInstance` is the VkInstance, and the VkSurfaceKHR goes
   * into `surface`. SDL_Vulkan_CreateSurface, for example. */
  bool (*vkCreateSurface)(void *vkInstance, uint64_t *surface);
};

struct RIWindowInit {
  uint8_t api; /* RIDeviceAPI_e */
  const char *applicationName;
  bool validation;
  struct RIWindowSystem window;
#if (DEVICE_IMPL_VULKAN)
  /* Further instance requirements, each accepted or rejected on its own. */
  const struct RIVkInstanceRequirements *vkRequirements;
  uint32_t vkRequirementCount;
#endif
};

/* InitRIRenderer, plus what the window needs from it. RI_INCOMPLETE_DEVICE means that
 * the window system's extensions are missing; the renderer is shut down again then. */
enum RIResult_e ri_window_init_renderer(const struct RIWindowInit *init);

/* The surface stays with the host across any number of swapchains; dispose of it after
 * the last one and before the renderer. */
bool ri_window_surface_create(struct RIWindowSurface *surface, const struct RIWindowSystem *window);
void ri_window_surface_dispose(struct RIWindowSurface *surface);
/* True when the device's graphics queue also computes and can present to the surface. */
bool ri_window_surface_is_presentable(const struct RIWindowSurface *surface,
                                      const struct RIDevice *device);
/* False while the surface has no extent (a minimized window on Windows, whatever size the
 * window system reports for it); no swapchain can be made then. */
bool ri_window_surface_has_area(const struct RIWindowSurface *surface,
                                const struct RIDevice *device);

#endif
