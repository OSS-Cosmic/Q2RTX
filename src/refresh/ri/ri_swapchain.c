#include "ri_swapchain.h"
#include "ri_renderer.h"
#include "ri_types.h"
#include "ri_platform.h"

#include "ri_vk.h"
#if (DEVICE_IMPL_D3D12)
#include "d3d12/ri_d3d12.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (DEVICE_IMPL_MTL)
#include "mtl/ri_mtl.h"
#include "mtl/ri_mtl_internal.h"

// CAMetalLayer only presents BGRA8, RGB10A2, BGR10A2 and RGBA16F.
static uint32_t ri_mtl_swapchain_format(uint8_t format) {
  switch (format) {
  case RI_SWAPCHAIN_BT709_G10_16BIT:
    return RI_FORMAT_RGBA16_SFLOAT;
  case RI_SWAPCHAIN_BT709_G22_10BIT:
    return RI_FORMAT_R10_G10_B10_A2_UNORM;
  case RI_SWAPCHAIN_BT2020_G2084_10BIT:
    // HDR10 needs an EDR colour space on the layer; until that is wired up
    // present the same bits as SDR 10-bit.
    RI_Warning("Graphics", false, "RI MTL: HDR10 swapchain not supported yet; using SDR 10-bit");
    return RI_FORMAT_R10_G10_B10_A2_UNORM;
  case RI_SWAPCHAIN_BT709_G22_8BIT:
  default:
    return RI_FORMAT_BGRA8_UNORM;
  }
}

// Points image slot `index` at the drawable's texture. Swapchain textures
// and views only ever borrow it: the drawable owns the texture.
static void ri_mtl_swapchain_bind(struct RISwapchain *sc, uint32_t index,
                                  struct mtlc_texture texture) {
  sc->textures[index].mtl.texture = texture;
  struct RITextureView *view = &sc->views[index];
  view->mtl.texture = texture;
  view->mtl.parent = texture;
}

// The Metal branch of ri_swapchain_create. `sc` arrives zeroed with
// width/height/presentQueue set and stays empty on failure.
static void ri_mtl_swapchain_create(struct RIDevice *device, const struct RISwapchainDesc *desc,
                                    struct RISwapchain *sc) {
  void *arp = RI_MTL_POOL_PUSH();
  struct ca_metal_layer layer = ca_metal_layer_from_id(NULL);
  if (desc->sourceType == RI_SWAPCHAIN_SOURCE_WINDOW) {
    if (desc->source.window.type == RI_WINDOW_METAL)
      layer = ca_metal_layer_from_id(desc->source.window.metal.caMetalLayer);
  } else if (desc->sourceType == RI_SWAPCHAIN_SOURCE_SURFACE) {
    if (desc->source.surface && desc->source.surface->window.type == RI_WINDOW_METAL)
      layer = ca_metal_layer_from_id(desc->source.surface->window.metal.caMetalLayer);
  } else if (desc->sourceType == RI_SWAPCHAIN_SOURCE_SWAPCHAIN) {
    if (desc->source.swapchain)
      layer = desc->source.swapchain->mtl.layer;
  }
  if (ca_metal_layer_is_nil(layer)) {
    RI_Error("Graphics", false, "RI MTL: swapchain needs a CAMetalLayer window handle");
    RI_MTL_POOL_POP(arp);
    return;
  }
  uint32_t format = ri_mtl_swapchain_format(desc->format);
  if (desc->srgb && format == RI_FORMAT_BGRA8_UNORM)
    format = RI_FORMAT_BGRA8_SRGB;
  ca_metal_layer_set_device(layer, device->mtl.device);
  ca_metal_layer_set_pixel_format(layer, RIFormatToMTL(format));
  // Post effects may blit or sample the back buffer, so keep it a real
  // texture rather than a display-only one.
  ca_metal_layer_set_framebuffer_only(layer, false);
  const uint32_t imageCount =
      ri_mtl_min_u32(ri_mtl_max_u32(desc->requestImageCount, 2u), 3u);
  ca_metal_layer_set_maximum_drawable_count(layer, imageCount);
  ca_metal_layer_set_display_sync_enabled(layer, desc->vsync);
  ca_metal_layer_set_allows_next_drawable_timeout(layer, true);
  // A 0 extent means "size to the window", as on the other backends.
  struct cg_size size = ca_metal_layer_drawable_size(layer);
  if (desc->width && desc->height) {
    size.width = (double)desc->width;
    size.height = (double)desc->height;
  }
  if (size.width < 1.0 || size.height < 1.0) {
    RI_MTL_POOL_POP(arp);
    return;
  }
  ca_metal_layer_set_drawable_size(layer, size);

  sc->mtl.layer = layer;
  sc->mtl.drawable = ca_metal_drawable_from_id(NULL);
  sc->mtl.textureIndex = imageCount - 1; // first acquire lands on slot 0
  sc->mtl.vsync = desc->vsync ? 1 : 0;
  sc->width = (uint16_t)size.width;
  sc->height = (uint16_t)size.height;
  sc->format = format;
  sc->imageCount = (uint16_t)imageCount;
  for (uint32_t i = 0; i < imageCount; ++i) {
    struct RITexture *texture = &sc->textures[i];
    texture->format = format;
    texture->type = RI_TEXTURE_2D;
    texture->mtl.width = sc->width;
    texture->mtl.height = sc->height;
    texture->mtl.depth = 1;
    texture->mtl.mipNum = 1;
    texture->mtl.layerNum = 1;
    texture->mtl.sampleCount = 1;
    texture->mtl.usage = RI_USAGE_COLOR_ATTACHMENT;
    texture->mtl.textureType = MTLC_TEXTURE_TYPE_2D;
    texture->mtl.borrowed = 1;
    struct RITextureView *view = &sc->views[i];
    view->mtl.baseMip = 0;
    view->mtl.baseLayer = 0;
    view->mtl.layerNum = 1;
    view->mtl.borrowed = 1;
    // The slot is re-pointed at a live drawable texture on every acquire.
  }
  RI_Info("Graphics", "RI MTL: swapchain %ux%u, %u drawables, vsync %s", sc->width, sc->height,
          imageCount, desc->vsync ? "on" : "off");
  RI_MTL_POOL_POP(arp);
}
#endif

#if (DEVICE_IMPL_VULKAN)

static uint32_t __priority_BT709_G22_16BIT(const VkSurfaceFormatKHR *surface) {
  const struct RIFormatProps *props =
      GetRIFormatProps(VKToRIFormat(surface->format));
  return ((surface->format == VK_FORMAT_R16G16B16A16_SFLOAT) << 0) |
         (props->isSrgb << 1);
};

static uint32_t __priority_BT709_G22_8BIT(const VkSurfaceFormatKHR *surface) {

  // https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/vkGetPhysicalDeviceSurfaceFormatsKHR.html
  // There is always a corresponding UNORM, SRGB just need to consider UNORM
  return ((surface->format == VK_FORMAT_R8G8B8A8_UNORM ||
           surface->format == VK_FORMAT_B8G8R8A8_UNORM)
          << 0) |
         ((surface->colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) << 1);
}

static uint32_t __priority_BT709_G22_10BIT(const VkSurfaceFormatKHR *surface) {
  return ((surface->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32) << 0) |
         ((surface->colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) << 1);
}

static uint32_t
__priority_BT2020_G2084_10BIT(const VkSurfaceFormatKHR *surface) {
  return ((surface->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32) << 0) |
         ((surface->colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT) << 1);
}

#endif

#if (DEVICE_IMPL_VULKAN)
static const char *ri__present_mode_name(VkPresentModeKHR m) {
  switch (m) {
  case VK_PRESENT_MODE_IMMEDIATE_KHR: return "IMMEDIATE";
  case VK_PRESENT_MODE_MAILBOX_KHR: return "MAILBOX";
  case VK_PRESENT_MODE_FIFO_KHR: return "FIFO";
  case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
  default: return "OTHER";
  }
}
#endif

VkSurfaceKHR RICreateWindowSurface(const struct RIWindowHandle *handle) {
#if (DEVICE_IMPL_VULKAN)
  RI_Assert(handle);
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VkResult result = VK_SUCCESS;
  switch (handle->type) {
#ifdef VK_USE_PLATFORM_XLIB_KHR
  case RI_WINDOW_X11: {
    VkXlibSurfaceCreateInfoKHR xlibSurfaceInfo = {
        VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR};
    xlibSurfaceInfo.dpy = (Display *)handle->x11.dpy;
    xlibSurfaceInfo.window = (Window)handle->x11.window;
    result = vkCreateXlibSurfaceKHR(RIGetVkInstance(), &xlibSurfaceInfo, NULL,
                                    &surface);
    if (result != VK_SUCCESS) {
      VK_WrapResult(result);
      return VK_NULL_HANDLE;
    }
    break;
  }
#endif
#ifdef VK_USE_PLATFORM_WIN32_KHR
  case RI_WINDOW_WIN32: {
    VkWin32SurfaceCreateInfoKHR win32SurfaceInfo = {
        VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    win32SurfaceInfo.hwnd = (HWND)handle->windows.hwnd;
    result = vkCreateWin32SurfaceKHR(RIGetVkInstance(), &win32SurfaceInfo, NULL,
                                     &surface);
    if (result != VK_SUCCESS) {
      VK_WrapResult(result);
      return VK_NULL_HANDLE;
    }
    break;
  }
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
  case RI_WINDOW_WAYLAND: {
    VkWaylandSurfaceCreateInfoKHR waylandSurfaceInfo = {
        VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR};
    waylandSurfaceInfo.display = (wl_display *)handle->wayland.display;
    waylandSurfaceInfo.surface = (wl_surface *)handle->wayland.surface;
    result = vkCreateWaylandSurfaceKHR(RIGetVkInstance(), &waylandSurfaceInfo,
                                       NULL, &surface);
    if (result != VK_SUCCESS) {
      VK_WrapResult(result);
      return VK_NULL_HANDLE;
    }
    break;
  }
#endif
  default:
    break;
  }
  return surface;
#else
  return VK_NULL_HANDLE;
#endif
}




struct RISwapchain ri_swapchain_create(struct RIDevice *device,
                                const struct RISwapchainDesc *desc) {
  struct RISwapchain sc = {0};
  RI_Assert(desc->requestImageCount <= RI_MAX_SWAPCHAIN_IMAGES &&
         desc->requestImageCount > 0);
  sc.width = desc->width;
  sc.height = desc->height;
  sc.presentQueue = desc->queue;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    ri_mtl_swapchain_create(device, desc, &sc);
    return sc;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CreateSwapchain(device, desc, &sc);
    return sc;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkResult result = VK_SUCCESS;
    // The swapchain owns its surface. desc->source selects where it comes from:
    //  - RIWindowHandle : first create — make a fresh surface here (adopted by
    //                     this swapchain on success; freed here on failure).
    //  - RISwapchain*   : recreate — reuse the old swapchain's surface (ownership
    //                     transferred below on success) and hand its
    //                     VkSwapchainKHR to oldSwapchain so the driver can reuse
    //                     resources.
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR retiringSwapchain = VK_NULL_HANDLE;
    struct RISwapchain *oldSwapchain = NULL;
    bool ownsFreshSurface = false;
    if (desc->sourceType == RI_SWAPCHAIN_SOURCE_WINDOW) {
      surface = RICreateWindowSurface(&desc->source.window);
      ownsFreshSurface = true;
    } else if (desc->sourceType == RI_SWAPCHAIN_SOURCE_SURFACE) {
      // The host's own surface, never adopted.
      surface = desc->source.surface ? desc->source.surface->vk : VK_NULL_HANDLE;
    } else if (desc->sourceType == RI_SWAPCHAIN_SOURCE_SWAPCHAIN) {
      oldSwapchain = desc->source.swapchain;
      if (oldSwapchain) {
        surface = oldSwapchain->vk.surface;
        retiringSwapchain = oldSwapchain->vk.swapchain;
      }
    }
    // No usable surface (surface creation failed, or a null/handle-less source):
    // return an empty swapchain so the caller can retry.
    if (surface == VK_NULL_HANDLE) {
      return sc;
    }
    VkSurfaceCapabilitiesKHR surfaceCaps = {0};
    {
      VkBool32 supported = VK_FALSE;
      result = vkGetPhysicalDeviceSurfaceSupportKHR(
          device->physicalAdapter.vk.physicalDevice,
          desc->queue->vk.queueFamilyIdx, surface, &supported);
      VK_WrapResult(result);

      result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
          device->physicalAdapter.vk.physicalDevice, surface, &surfaceCaps);
      VK_WrapResult(result);
    }
    // A minimized window: no swapchain can be made until it has an area again.
    if (surfaceCaps.currentExtent.width == 0 || surfaceCaps.currentExtent.height == 0) {
      if (ownsFreshSurface)
        vkDestroySurfaceKHR(RIGetVkInstance(), surface, NULL);
      return sc;
    }

    uint32_t numSurfaceFormats = 0;
    result = vkGetPhysicalDeviceSurfaceFormatsKHR(
        device->physicalAdapter.vk.physicalDevice, surface, &numSurfaceFormats,
        NULL);
    VK_WrapResult(result);
    VkSurfaceFormatKHR *surfaceFormats = (VkSurfaceFormatKHR *)malloc(
        sizeof(VkSurfaceFormatKHR) * numSurfaceFormats);
    result = vkGetPhysicalDeviceSurfaceFormatsKHR(
        device->physicalAdapter.vk.physicalDevice, surface, &numSurfaceFormats,
        surfaceFormats);
    VK_WrapResult(result);
    VkSurfaceFormatKHR *selectedSurf = surfaceFormats;
    VkFormat viewFormat = VK_FORMAT_UNDEFINED; // of the views, when not the surface's
    {
      uint32_t (*priorityHandler)(const VkSurfaceFormatKHR *surface) =
          __priority_BT709_G22_8BIT;
      switch (desc->format) {
      case RI_SWAPCHAIN_BT709_G10_16BIT:
        priorityHandler = __priority_BT709_G22_16BIT;
        break;
      case RI_SWAPCHAIN_BT709_G22_8BIT:
        priorityHandler = __priority_BT709_G22_8BIT;
        break;
      case RI_SWAPCHAIN_BT709_G22_10BIT:
        priorityHandler = __priority_BT709_G22_10BIT;
        break;
      case RI_SWAPCHAIN_BT2020_G2084_10BIT:
        priorityHandler = __priority_BT2020_G2084_10BIT;
        break;
      }
      RI_Assert(priorityHandler);

      if (desc->srgb) {
        const int picked = ri_vk_pick_linear_surface_format(surfaceFormats, numSurfaceFormats,
                                                            desc->format, &viewFormat);
        selectedSurf = picked >= 0 ? surfaceFormats + picked : NULL;
      } else if (numSurfaceFormats > 0) {
        uint32_t selectedPriority = priorityHandler(selectedSurf);
        for (size_t i = 1; i < numSurfaceFormats; i++) {
          uint32_t candidatePriority = priorityHandler(surfaceFormats + i);
          if (candidatePriority > selectedPriority) {
            selectedSurf = surfaceFormats + i;
            selectedPriority = candidatePriority;
          }
        }
      }
    }
    if (!selectedSurf || numSurfaceFormats == 0) {
      RI_Info("Graphics", "RI VK: the surface offers no format for swapchain format %u",
              (unsigned)desc->format);
      free(surfaceFormats);
      return sc;
    }

    uint32_t presentModeCount = 0;
    result = vkGetPhysicalDeviceSurfacePresentModesKHR(
        device->physicalAdapter.vk.physicalDevice, surface, &presentModeCount,
        NULL);
    VK_WrapResult(result);
    VkPresentModeKHR *supportedPresentMode =
        (VkPresentModeKHR *)malloc(presentModeCount * sizeof(VkPresentModeKHR));
    result = vkGetPhysicalDeviceSurfacePresentModesKHR(
        device->physicalAdapter.vk.physicalDevice, surface, &presentModeCount,
        supportedPresentMode);
    VK_WrapResult(result);

    // The VK_PRESENT_MODE_FIFO_KHR mode must always be present as per spec
    // This mode waits for the vertical blank ("v-sync")
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;

    // vsync on  -> FIFO: wait for the v-blank, no tearing, frame-capped.
    // vsync off -> prefer IMMEDIATE (may tear), then MAILBOX (no tearing, never
    // blocks on present; the only uncapped mode Mesa's Wayland WSI always
    // offers), then FIFO_RELAXED, falling back to FIFO.
    VkPresentModeKHR vsyncModeList[] = {VK_PRESENT_MODE_FIFO_KHR};
    VkPresentModeKHR noVsyncModeList[] = {VK_PRESENT_MODE_IMMEDIATE_KHR,
                                          VK_PRESENT_MODE_MAILBOX_KHR,
                                          VK_PRESENT_MODE_FIFO_RELAXED_KHR,
                                          VK_PRESENT_MODE_FIFO_KHR};
    const VkPresentModeKHR *preferredModeList =
        desc->vsync ? vsyncModeList : noVsyncModeList;
    const size_t preferredModeCount =
        desc->vsync ? ARRAY_COUNT(vsyncModeList) : ARRAY_COUNT(noVsyncModeList);
    for (size_t j = 0; j < preferredModeCount; j++) {
      VkPresentModeKHR mode = preferredModeList[j];
      uint32_t i = 0;
      for (; i < presentModeCount; ++i) {
        if (supportedPresentMode[i] == mode) {
          break;
        }
      }
      if (i < presentModeCount) {
        presentMode = mode;
        break;
      }
    }
    {
      char supported[128] = {0};
      size_t used = 0;
      for (uint32_t i = 0; i < presentModeCount && used < sizeof(supported); ++i)
        used += (size_t)snprintf(supported + used, sizeof(supported) - used,
                                 "%s%s", i ? "," : "",
                                 ri__present_mode_name(supportedPresentMode[i]));
      RI_Info("Graphics", "RI VK: present mode %s (vsync %d; supported: %s)",
               ri__present_mode_name(presentMode), (int)desc->vsync, supported);
    }
    {
      VkSwapchainCreateInfoKHR swapChainCreateInfo = {
          VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
      swapChainCreateInfo.flags = 0;
      swapChainCreateInfo.surface = surface;
      // clamp the requested image count to the surface capabilities. maxImageCount == 0 means "no upper limit" per Vulkan spec.
      uint32_t desiredImageCount = desc->requestImageCount;
      // MAILBOX needs a spare image to replace; with only two the acquire
      // blocks on the image being scanned out, which is FIFO again.
      if (presentMode == VK_PRESENT_MODE_MAILBOX_KHR && desiredImageCount < 3u)
        desiredImageCount = 3u;
      if (surfaceCaps.minImageCount > 0 &&
          desiredImageCount < surfaceCaps.minImageCount)
        desiredImageCount = surfaceCaps.minImageCount;
      if (surfaceCaps.maxImageCount > 0 &&
          desiredImageCount > surfaceCaps.maxImageCount)
        desiredImageCount = surfaceCaps.maxImageCount;
      swapChainCreateInfo.minImageCount = desiredImageCount;
      swapChainCreateInfo.imageFormat = selectedSurf->format;
      swapChainCreateInfo.imageColorSpace = selectedSurf->colorSpace;
      // Clamp the requested extent to what the surface actually allows. When
      // currentExtent is defined (width != 0xFFFFFFFF), the compositor dictates
      // the size (common on Wayland) and the requested size must be ignored;
      // otherwise clamp to [minImageExtent, maxImageExtent]. This keeps
      // vkCreateSwapchainKHR well-formed even when the OS/compositor disagrees
      // with the window size we were handed.
      VkExtent2D imageExtent = {(uint32_t)desc->width, (uint32_t)desc->height};
      if (surfaceCaps.currentExtent.width != 0xFFFFFFFFu) {
        imageExtent = surfaceCaps.currentExtent;
      } else {
        if (imageExtent.width < surfaceCaps.minImageExtent.width)
          imageExtent.width = surfaceCaps.minImageExtent.width;
        if (imageExtent.width > surfaceCaps.maxImageExtent.width)
          imageExtent.width = surfaceCaps.maxImageExtent.width;
        if (imageExtent.height < surfaceCaps.minImageExtent.height)
          imageExtent.height = surfaceCaps.minImageExtent.height;
        if (imageExtent.height > surfaceCaps.maxImageExtent.height)
          imageExtent.height = surfaceCaps.maxImageExtent.height;
      }
      swapChainCreateInfo.imageExtent = imageExtent;
      // Reflect the extent actually used (may differ from the requested size
      // after the surface-caps clamp) so viewport sizing / the "nothing changed"
      // resize check read the real backbuffer dimensions.
      sc.width = (uint16_t)imageExtent.width;
      sc.height = (uint16_t)imageExtent.height;
      swapChainCreateInfo.imageArrayLayers = 1;
      // MainCompositePass now writes into the pogo buffer (a separate
      // color attachment) instead of the swapchain image, so STORAGE_BIT
      // is no longer required on the swapchain — and many sRGB swapchain
      // formats (e.g. VK_FORMAT_B8G8R8A8_SRGB with OPTIMAL tiling) don't
      // advertise STORAGE in their format-feature flags, which the
      // validation layer flags via VUID-VkSwapchainCreateInfoKHR-imageFormat-01778.
      swapChainCreateInfo.imageUsage =
          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
          (VkImageUsageFlags)desc->vkExtraImageUsage;
      swapChainCreateInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
      swapChainCreateInfo.queueFamilyIndexCount = 0;
      swapChainCreateInfo.pQueueFamilyIndices = NULL;
      swapChainCreateInfo.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
      swapChainCreateInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
      swapChainCreateInfo.presentMode = presentMode;
      swapChainCreateInfo.clipped = VK_TRUE;
      swapChainCreateInfo.oldSwapchain = retiringSwapchain;
      result = vkCreateSwapchainKHR(device->vk.device, &swapChainCreateInfo,
                                    NULL, &sc.vk.swapchain);
      if (result != VK_SUCCESS) {
        VK_WrapResult(result);
        // Only a first-create surface is ours to free; a recreate surface
        // still belongs to oldSwapchain (ownership isn't transferred on failure).
        if (ownsFreshSurface)
          vkDestroySurfaceKHR(RIGetVkInstance(), surface, NULL);
        free(supportedPresentMode);
        free(surfaceFormats);
        return sc;
      }
    }

    {
      uint32_t imageNum = 0;
      vkGetSwapchainImagesKHR(device->vk.device, sc.vk.swapchain, &imageNum,
                              NULL);
      RI_Assert(imageNum <= RI_MAX_SWAPCHAIN_IMAGES);
      vkGetSwapchainImagesKHR(device->vk.device, sc.vk.swapchain, &imageNum,
                              sc.vk.images);
      for (size_t i = 0; i < imageNum; i++) {
        sc.textures[i].vk.image = sc.vk.images[i];
      }
      sc.imageCount = imageNum;
      sc.vk.surfaceFormat = *selectedSurf;
      sc.vk.viewFormat = viewFormat != VK_FORMAT_UNDEFINED ? viewFormat : selectedSurf->format;
      sc.format = VKToRIFormat(sc.vk.viewFormat);
      sc.vk.presentMode = presentMode;
      // Fresh swapchain, fresh frame bookkeeping.
      sc.vk.frameIndex = 0;
      sc.vk.textureIndex = 0;
      sc.vk.presentID = 0;

      for (size_t i = 0; i < RI_MAX_SWAPCHAIN_IMAGES; i++) {
        VkSemaphoreCreateInfo createInfo = {
            VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphoreTypeCreateInfo timelineCreateInfo = {
            VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timelineCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_BINARY;
        R_VK_ADD_STRUCT(&createInfo, &timelineCreateInfo);

        result = vkCreateSemaphore(device->vk.device, &createInfo, NULL,
                                   &sc.vk.imageAcquireSem[i]);
        VK_WrapResult(result);

        result = vkCreateSemaphore(device->vk.device, &createInfo, NULL,
                                   &sc.vk.finishSem[i]);
        VK_WrapResult(result);
      }
    }

    // Per-image color-attachment views owned by the swapchain.
    for (uint32_t i = 0; i < sc.imageCount; i++) {
      VkImageViewUsageCreateInfo usageInfo = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
      VkImageViewCreateInfo createInfo = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      createInfo.pNext = &usageInfo;
      createInfo.subresourceRange = (VkImageSubresourceRange){
          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1,
      };
      // MainCompositePass + the post-effect chain write into the viewport
      // backbuffer, so the swapchain view only needs COLOR_ATTACHMENT.
      usageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        ((VkImageUsageFlags)desc->vkExtraImageUsage & VK_IMAGE_USAGE_SAMPLED_BIT);
      createInfo.image = sc.vk.images[i];
      createInfo.format = sc.vk.viewFormat;
      createInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
      VK_WrapResult(vkCreateImageView(device->vk.device, &createInfo, NULL,
                                      &sc.views[i].vk.image));
    }

    // Success: the new swapchain adopts the surface. On a recreate transfer
    // ownership away from the retiring swapchain so exactly one owner remains
    // (its dispose() then frees only the VkSwapchainKHR, not the shared surface).
    // This runs only here — the failure return above leaves the surface with the
    // old swapchain so the caller can retry.
    // A host-owned surface is not taken over at all.
    sc.vk.surface = desc->sourceType == RI_SWAPCHAIN_SOURCE_SURFACE ? VK_NULL_HANDLE : surface;
    if (oldSwapchain)
      oldSwapchain->vk.surface = VK_NULL_HANDLE;

    free(supportedPresentMode);
    free(surfaceFormats);
  }
#endif
  return sc;
}

#if (DEVICE_IMPL_VULKAN)
int ri_vk_pick_linear_surface_format(const VkSurfaceFormatKHR *formats, uint32_t count,
                                     uint8_t swapchainFormat, VkFormat *viewFormat) {
  if (swapchainFormat == RI_SWAPCHAIN_BT709_G10_16BIT) {
    for (uint32_t i = 0; i < count; i++) {
      if (formats[i].format == VK_FORMAT_R16G16B16A16_SFLOAT &&
          formats[i].colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) {
        *viewFormat = formats[i].format;
        return (int)i;
      }
    }
    return -1;
  }
  if (swapchainFormat != RI_SWAPCHAIN_BT709_G22_8BIT)
    return -1;
  // sRGB surfaces first, then UNORM ones seen through sRGB views.
  static const struct {
    VkFormat surface, view;
  } candidates[] = {
      {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB},
      {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB},
      {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB},
      {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB},
  };
  for (size_t c = 0; c < ARRAY_COUNT(candidates); c++) {
    for (uint32_t i = 0; i < count; i++) {
      if (formats[i].format == candidates[c].surface &&
          formats[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
        *viewFormat = candidates[c].view;
        return (int)i;
      }
    }
  }
  return -1;
}
#endif

bool ri_swapchain_format_is_supported(struct RIDevice *device, const struct RISwapchainDesc *desc) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && desc->srgb) {
    if (desc->sourceType != RI_SWAPCHAIN_SOURCE_SURFACE || !desc->source.surface ||
        desc->source.surface->vk == VK_NULL_HANDLE)
      return false;
    const VkPhysicalDevice gpu = device->physicalAdapter.vk.physicalDevice;
    uint32_t count = 0;
    if (!VK_WrapResult(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, desc->source.surface->vk, &count,
                                                            NULL)) ||
        count == 0)
      return false;
    VkSurfaceFormatKHR *formats = (VkSurfaceFormatKHR *)malloc(sizeof(*formats) * count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, desc->source.surface->vk, &count, formats);
    VkFormat viewFormat;
    const bool found =
        ri_vk_pick_linear_surface_format(formats, count, desc->format, &viewFormat) >= 0;
    free(formats);
    return found;
  }
#endif
  (void)device;
  (void)desc;
  return true;
}

void ri_swapchain_dispose(struct RISwapchain *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Drawable textures may still be referenced by in-flight frames.
    if (self->presentQueue)
      ri_queue_wait_idle(self->presentQueue, device);
    if (!ca_metal_drawable_is_nil(self->mtl.drawable))
      ca_metal_drawable_release(self->mtl.drawable);
    self->mtl.drawable = ca_metal_drawable_from_id(NULL);
    memset(self->views, 0, sizeof(self->views));
    memset(self->textures, 0, sizeof(self->textures));
    // The layer belongs to the window (SDL_Metal_CreateView).
    self->mtl.layer = ca_metal_layer_from_id(NULL);
    self->imageCount = 0;
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    uint64_t highestFrameFenceValue = 0;
    for (uint32_t i = 0; i < self->imageCount; ++i)
      highestFrameFenceValue =
          RI_MAX(highestFrameFenceValue, self->d3d12.frameFenceValues[i]);
    struct RIQueue *presentQueue = self->presentQueue;
    if (presentQueue) {
      if (highestFrameFenceValue == 0) {
        ri_queue_wait_idle(presentQueue, device);
      } else if (presentQueue->d3d12.fence && presentQueue->d3d12.fenceEvent) {
        if (ID3D12Fence_GetCompletedValue(presentQueue->d3d12.fence) <
            highestFrameFenceValue) {
          HRESULT hr = ID3D12Fence_SetEventOnCompletion(
              presentQueue->d3d12.fence, highestFrameFenceValue,
              presentQueue->d3d12.fenceEvent);
          if (D3D12_WrapResult(hr))
            WaitForSingleObject(presentQueue->d3d12.fenceEvent, INFINITE);
          else
            ri_queue_wait_idle(presentQueue, device);
        }
      } else {
        ri_queue_wait_idle(presentQueue, device);
      }
    }
    for (uint32_t i = 0; i < RI_MAX_SWAPCHAIN_IMAGES; ++i) {
      memset(&self->views[i], 0, sizeof(self->views[i]));
      memset(&self->textures[i], 0, sizeof(self->textures[i]));
      if (self->d3d12.images[i]) {
        ID3D12Resource_Release(self->d3d12.images[i]);
        self->d3d12.images[i] = NULL;
      }
    }
    if (self->d3d12.swapchain) {
      IDXGISwapChain4_Release(self->d3d12.swapchain);
      self->d3d12.swapchain = NULL;
    }
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    for (uint32_t p = 0; p < RI_MAX_SWAPCHAIN_IMAGES; p++) {
      ri_texture_view_dispose(&self->views[p], device);
      if (self->vk.imageAcquireSem[p])
        vkDestroySemaphore(device->vk.device, self->vk.imageAcquireSem[p], NULL);
      if (self->vk.finishSem[p])
        vkDestroySemaphore(device->vk.device, self->vk.finishSem[p], NULL);
    }
    if (self->vk.swapchain)
      vkDestroySwapchainKHR(device->vk.device, self->vk.swapchain, NULL);
    if (self->vk.surface)
      vkDestroySurfaceKHR(RIGetVkInstance(), self->vk.surface, NULL);
  }
#endif
}

void ri_swapchain_submit_sync(struct RISwapchain *swapchain, struct RISwapchainSubmitSync *out) {
  memset(out, 0, sizeof(*out));
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && swapchain && swapchain->vk.swapchain) {
    // Binary semaphores ride in the same VkSemaphoreSubmitInfo as timelines;
    // Vulkan ignores `value` for them.
    out->timelines[0].vk.semaphore = swapchain->vk.imageAcquireSem[swapchain->vk.frameIndex];
    out->timelines[1].vk.semaphore = swapchain->vk.finishSem[swapchain->vk.frameIndex];
    out->wait.timeline = &out->timelines[0];
    out->wait.stages = RI_STAGE_ALL_COMMANDS;
    out->signal.timeline = &out->timelines[1];
    out->signal.stages = RI_STAGE_ALL_COMMANDS;
    out->count = 1;
  }
#else
  (void)swapchain;
#endif
}

enum RISwapchainStatus_e RISwapchainAcquireNextTexture(struct RIDevice *dev,
                                                  struct RISwapchain *swapchain,
                                                  uint32_t *outTextureIndex) {
  RI_Assert(swapchain->imageCount > 0);
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)dev;
    void *arp = RI_MTL_POOL_PUSH();
    if (!ca_metal_drawable_is_nil(swapchain->mtl.drawable)) {
      // Acquired but never presented (e.g. a skipped frame): give it back.
      ca_metal_drawable_release(swapchain->mtl.drawable);
      swapchain->mtl.drawable = ca_metal_drawable_from_id(NULL);
    }
    struct ca_metal_drawable drawable = ca_metal_layer_next_drawable(swapchain->mtl.layer);
    if (ca_metal_drawable_is_nil(drawable)) {
      // Timed out (1 s): every drawable is still queued behind GPU work.
      const struct RIQueue *q = swapchain->presentQueue;
      RI_Warning("Graphics", false, "RI MTL: nextDrawable timed out (queue completed %llu of %llu)",
                 q ? (unsigned long long)mtlc_shared_event_signaled_value(q->mtl.event) : 0ull,
                 q ? (unsigned long long)q->mtl.nextValue : 0ull);
      RI_MTL_POOL_POP(arp);
      return RI_SWAPCHAIN_STATUS_NOT_READY;
    }
    ca_metal_drawable_retain(drawable);
    swapchain->mtl.drawable = drawable;
    struct mtlc_texture texture = ca_metal_drawable_texture(drawable);
    // The layer resizes with its view; report a mismatch so the caller
    // rebuilds at the new extent.
    const bool resized = mtlc_texture_width(texture) != swapchain->width ||
                         mtlc_texture_height(texture) != swapchain->height;
    const uint32_t index = (swapchain->mtl.textureIndex + 1) % swapchain->imageCount;
    swapchain->mtl.textureIndex = index;
    ri_mtl_swapchain_bind(swapchain, index, texture);
    if (outTextureIndex)
      *outTextureIndex = index;
    RI_MTL_POOL_POP(arp);
    return resized ? RI_SWAPCHAIN_STATUS_SUBOPTIMAL : RI_SWAPCHAIN_STATUS_OK;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    swapchain->d3d12.bufferIndex =
        IDXGISwapChain4_GetCurrentBackBufferIndex(swapchain->d3d12.swapchain);
    if (swapchain->presentQueue && swapchain->presentQueue->d3d12.fence &&
        swapchain->presentQueue->d3d12.fenceEvent) {
      const uint64_t frameFenceValue =
          swapchain->d3d12.frameFenceValues[swapchain->d3d12.bufferIndex];
      const uint64_t completedFenceValue =
          ID3D12Fence_GetCompletedValue(swapchain->presentQueue->d3d12.fence);
      // A removed device reports UINT64_MAX for every fence.
      if (completedFenceValue == UINT64_MAX)
        RID3D12_CheckDeviceRemoved(dev, "SwapchainAcquire");
      if (frameFenceValue != 0 && completedFenceValue < frameFenceValue) {
        HRESULT hr = ID3D12Fence_SetEventOnCompletion(
            swapchain->presentQueue->d3d12.fence, frameFenceValue,
            swapchain->presentQueue->d3d12.fenceEvent);
        if (!D3D12_WrapResult(hr))
          return RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
        WaitForSingleObject(swapchain->presentQueue->d3d12.fenceEvent,
                            INFINITE);
      }
    }
    if (outTextureIndex)
      *outTextureIndex = swapchain->d3d12.bufferIndex;
    return RI_SWAPCHAIN_STATUS_OK;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VkSemaphore imageAcquiredSemaphore =
        swapchain->vk.imageAcquireSem[swapchain->vk.frameIndex];
    VkResult result = vkAcquireNextImageKHR(
        dev->vk.device, swapchain->vk.swapchain, 5000 * 1000000ull,
        imageAcquiredSemaphore, VK_NULL_HANDLE, &swapchain->vk.textureIndex);
    // The surface changed (usually a resize): the caller must recreate the
    // swapchain before it can acquire again. Don't touch outTextureIndex.
    if (result == VK_ERROR_OUT_OF_DATE_KHR)
      return RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
    if (result == VK_TIMEOUT || result == VK_NOT_READY)
      return RI_SWAPCHAIN_STATUS_NOT_READY;
    // SUBOPTIMAL still produced a usable image this frame; anything else that
    // isn't success is genuinely unexpected, so log it.
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
      VK_WrapResult(result);
      RI_Fatal("Graphics", "Vulkan swapchain image acquisition failed (VkResult %i). "
                      "See hpl.log for details.", (int)result);
    }
    if (outTextureIndex)
      *outTextureIndex = swapchain->vk.textureIndex;
    return result == VK_SUBOPTIMAL_KHR ? RI_SWAPCHAIN_STATUS_SUBOPTIMAL
                                       : RI_SWAPCHAIN_STATUS_OK;
  }
#endif
  if (outTextureIndex)
    *outTextureIndex = 0;
  return RI_SWAPCHAIN_STATUS_OK;
}

enum RISwapchainStatus_e RISwapchainPresent(struct RIDevice *dev,
                                       struct RISwapchain *swapchain) {
  enum RISwapchainStatus_e status = RI_SWAPCHAIN_STATUS_OK;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)dev;
    if (ca_metal_drawable_is_nil(swapchain->mtl.drawable))
      return RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
    void *arp = RI_MTL_POOL_PUSH();
    // All three RI queues share one serial MTLCommandQueue, so presenting
    // from a fresh command buffer orders after the frame just submitted.
    struct mtlc_command_buffer cb =
        mtlc_command_queue_command_buffer(swapchain->presentQueue->mtl.queue);
    mtlc_command_buffer_present_drawable(cb, ca_metal_drawable_id(swapchain->mtl.drawable));
    mtlc_command_buffer_commit(cb);
    ca_metal_drawable_release(swapchain->mtl.drawable);
    swapchain->mtl.drawable = ca_metal_drawable_from_id(NULL);
    ri_mtl_swapchain_bind(swapchain, swapchain->mtl.textureIndex, mtlc_texture_from_id(NULL));
    RI_MTL_POOL_POP(arp);
    return status;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    const UINT flags =
        swapchain->d3d12.allowTearing && swapchain->d3d12.syncInterval == 0
            ? DXGI_PRESENT_ALLOW_TEARING
            : 0;
    HRESULT result = IDXGISwapChain4_Present(
        swapchain->d3d12.swapchain, swapchain->d3d12.syncInterval, flags);
    // Device loss is not a resize: recreating the swapchain would hide the
    // fault until some later API call fails with a misleading error.
    if (result == DXGI_ERROR_DEVICE_REMOVED ||
        result == DXGI_ERROR_DEVICE_RESET) {
      RID3D12_CheckDeviceRemoved(dev, "Present");
      status = RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
    } else if (!D3D12_WrapResult(result))
      status = RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
    if (status == RI_SWAPCHAIN_STATUS_OK) {
      if (!swapchain->presentQueue || !swapchain->presentQueue->d3d12.fence ||
          !swapchain->presentQueue->d3d12.queue) {
        status = RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
      } else {
        uint64_t signalValue = ++swapchain->presentQueue->d3d12.nextFenceValue;
        HRESULT signalResult = ID3D12CommandQueue_Signal(
            swapchain->presentQueue->d3d12.queue,
            swapchain->presentQueue->d3d12.fence, signalValue);
        if (!D3D12_WrapResult(signalResult))
          status = RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
        else
          swapchain->d3d12.frameFenceValues[swapchain->d3d12.bufferIndex] =
              signalValue;
      }
    }
    swapchain->d3d12.frameIndex++;
    return status;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VkSemaphore renderingFinishedSemaphore =
        swapchain->vk.finishSem[swapchain->vk.frameIndex];
    {
      VkPresentInfoKHR presentInfo = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
      presentInfo.waitSemaphoreCount = 1;
      presentInfo.pWaitSemaphores = &renderingFinishedSemaphore;
      presentInfo.swapchainCount = 1;
      presentInfo.pSwapchains = &swapchain->vk.swapchain;
      presentInfo.pImageIndices = &swapchain->vk.textureIndex;

      VkPresentIdKHR presentId = {VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
      presentId.swapchainCount = 1;
      presentId.pPresentIds = &swapchain->vk.presentID;

      if (dev->physicalAdapter.vk.isPresentIDSupported)
        presentInfo.pNext = &presentId;
      VkResult result =
          vkQueuePresentKHR(swapchain->presentQueue->vk.queue, &presentInfo);
      if (result == VK_ERROR_OUT_OF_DATE_KHR)
        status = RI_SWAPCHAIN_STATUS_OUT_OF_DATE;
      else if (result == VK_SUBOPTIMAL_KHR)
        status = RI_SWAPCHAIN_STATUS_SUBOPTIMAL;
      else if (result != VK_SUCCESS)
        VK_WrapResult(result);
    }
    swapchain->vk.presentID++;
    swapchain->vk.frameIndex =
        (swapchain->vk.frameIndex + 1) % RI_MAX_SWAPCHAIN_IMAGES;
  }
#endif
  return status;
}
