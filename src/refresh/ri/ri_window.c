#include "ri_window.h"
#include "ri_device.h"
#include "ri_platform.h"
#include "ri_types.h"
#include "ri_vk.h"

#include <string.h>

#if (DEVICE_IMPL_VULKAN)
#define RI_WINDOW_MAX_REQUIREMENTS 8

static void ri__window_extensions_rejected(void *user, const char *reason) {
  (void)reason;
  *(bool *)user = true;
}
#endif

enum RIResult_e ri_window_init_renderer(const struct RIWindowInit *desc) {
  struct RIBackendInit init;
  memset(&init, 0, sizeof(init));
  init.api = desc->api;
  init.applicationName = desc->applicationName;
#if (DEVICE_IMPL_MTL)
  if (desc->api == RI_DEVICE_API_MTL) {
    init.mtl.enableValidation = desc->validation ? 1 : 0;
    return InitRIRenderer(&init) == RI_SUCCESS ? RI_SUCCESS : RI_FAIL;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (desc->api == RI_DEVICE_API_VK) {
    struct RIVkInstanceRequirements requirements[RI_WINDOW_MAX_REQUIREMENTS];
    uint32_t count = 0;
    bool rejected = false;
    memset(requirements, 0, sizeof(requirements));
    requirements[count].debugName = "window system";
    requirements[count].extensionNames = desc->window.vkInstanceExtensions;
    requirements[count].extensionCount = desc->window.vkInstanceExtensionCount;
    requirements[count].userData = &rejected;
    requirements[count].onRejected = ri__window_extensions_rejected;
    count++;
    RI_Assert(desc->vkRequirementCount < RI_WINDOW_MAX_REQUIREMENTS);
    for (uint32_t i = 0; i < desc->vkRequirementCount && count < RI_WINDOW_MAX_REQUIREMENTS; i++)
      requirements[count++] = desc->vkRequirements[i];

    init.vk.enableValidationLayer = desc->validation ? 1 : 0;
    init.vk.optionalRequirements = requirements;
    init.vk.optionalRequirementCount = count;
    if (InitRIRenderer(&init) != RI_SUCCESS)
      return RI_FAIL;
    if (rejected) {
      ShutdownRIRenderer();
      return RI_INCOMPLETE_DEVICE;
    }
    return RI_SUCCESS;
  }
#endif
  return RI_FAIL;
}

bool ri_window_surface_create(struct RIWindowSurface *surface, const struct RIWindowSystem *window) {
  memset(surface, 0, sizeof(*surface));
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    surface->window.type = RI_WINDOW_METAL;
    surface->window.metal.caMetalLayer = window->metalLayer;
    return window->metalLayer != NULL;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    uint64_t handle = 0;
    if (!window->vkCreateSurface || !window->vkCreateSurface((void *)RIGetVkInstance(), &handle))
      return false;
    /* A non-dispatchable handle is a pointer or a 64-bit integer. */
    _Static_assert(sizeof(surface->vk) <= sizeof(handle), "VkSurfaceKHR fits 64 bits");
    memcpy(&surface->vk, &handle, sizeof(surface->vk));
    return surface->vk != VK_NULL_HANDLE;
  }
#endif
  (void)window;
  return false;
}

void ri_window_surface_dispose(struct RIWindowSurface *surface) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && surface->vk != VK_NULL_HANDLE)
    vkDestroySurfaceKHR(RIGetVkInstance(), surface->vk, NULL);
#endif
  memset(surface, 0, sizeof(*surface));
}

bool ri_window_surface_is_presentable(const struct RIWindowSurface *surface,
                                      const struct RIDevice *device) {
  (void)surface;
  (void)device;
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    const struct RIQueue *graphics = &device->queues[RI_QUEUE_GRAPHICS];
    if (graphics->vk.queue == VK_NULL_HANDLE || !(graphics->vk.queueFlags & VK_QUEUE_COMPUTE_BIT))
      return false;
    VkBool32 supported = VK_FALSE;
    VK_WrapResult(vkGetPhysicalDeviceSurfaceSupportKHR(device->physicalAdapter.vk.physicalDevice,
                                                       graphics->vk.queueFamilyIdx, surface->vk,
                                                       &supported));
    return supported == VK_TRUE;
  }
#endif
  return true;
}

bool ri_window_surface_has_area(const struct RIWindowSurface *surface,
                                const struct RIDevice *device) {
  (void)surface;
  (void)device;
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkSurfaceCapabilitiesKHR caps;
    memset(&caps, 0, sizeof(caps));
    if (!VK_WrapResult(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
            device->physicalAdapter.vk.physicalDevice, surface->vk, &caps)))
      return false;
    return caps.currentExtent.width != 0 && caps.currentExtent.height != 0;
  }
#endif
  return true;
}
