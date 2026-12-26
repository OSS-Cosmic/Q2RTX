/* ri_vk_pick_linear_surface_format: which surface format a swapchain with
 * RISwapchainDesc::srgb gets, for the lists drivers report. */
#include "ri_swapchain.h"

#include <stdio.h>

#if (DEVICE_IMPL_VULKAN)

#define SRGB VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
#define SCRGB VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
#define HDR10 VK_COLOR_SPACE_HDR10_ST2084_EXT

static int failures = 0;

static void expect(const char *name, const VkSurfaceFormatKHR *formats, uint32_t count,
                   uint8_t swapchainFormat, int index, VkFormat view) {
  VkFormat got = VK_FORMAT_UNDEFINED;
  const int picked = ri_vk_pick_linear_surface_format(formats, count, swapchainFormat, &got);
  if (picked != index || got != view) {
    fprintf(stderr, "%s: picked %d (view %d), expected %d (view %d)\n", name, picked, (int)got,
            index, (int)view);
    failures++;
  }
}

int main(void) {
  const uint8_t sdr = RI_SWAPCHAIN_BT709_G22_8BIT, hdr = RI_SWAPCHAIN_BT709_G10_16BIT;

  const VkSurfaceFormatKHR desktop[] = {
      {VK_FORMAT_B8G8R8A8_UNORM, SRGB},
      {VK_FORMAT_B8G8R8A8_SRGB, SRGB},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, HDR10},
      {VK_FORMAT_R16G16B16A16_SFLOAT, SCRGB},
  };
  expect("sRGB before UNORM", desktop, 4, sdr, 1, VK_FORMAT_B8G8R8A8_SRGB);
  expect("scRGB", desktop, 4, hdr, 3, VK_FORMAT_R16G16B16A16_SFLOAT);

  const VkSurfaceFormatKHR unormOnly[] = {
      {VK_FORMAT_B8G8R8A8_UNORM, SRGB},
      {VK_FORMAT_R8G8B8A8_UNORM, SRGB},
  };
  expect("UNORM through sRGB views, RGBA first", unormOnly, 2, sdr, 1, VK_FORMAT_R8G8B8A8_SRGB);
  expect("no HDR on an SDR surface", unormOnly, 2, hdr, -1, VK_FORMAT_UNDEFINED);

  const VkSurfaceFormatKHR wrongSpace[] = {
      {VK_FORMAT_R16G16B16A16_SFLOAT, SRGB},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, HDR10},
  };
  expect("float without the linear color space", wrongSpace, 2, hdr, -1, VK_FORMAT_UNDEFINED);
  expect("nothing 8-bit", wrongSpace, 2, sdr, -1, VK_FORMAT_UNDEFINED);
  expect("empty list", wrongSpace, 0, sdr, -1, VK_FORMAT_UNDEFINED);

  if (!failures)
    printf("ok\n");
  return failures ? 1 : 0;
}

#else
int main(void) { return 0; }
#endif
