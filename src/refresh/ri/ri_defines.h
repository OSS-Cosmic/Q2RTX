#ifndef RI_DEFINES_H
#define RI_DEFINES_H

/* Backend selection. Vulkan is on unless the build asks for a Metal-only library
 * (RI_NO_VULKAN); D3D12 and Metal are opt-in through DEVICE_SUPPORT_D3D12 /
 * DEVICE_SUPPORT_MTL. Every RI struct sizes its backend union from these macros, so
 * they must be set on the compiler command line, never per translation unit. */
#if !defined(RI_NO_VULKAN) && !defined(DEVICE_SUPPORT_VULKAN)
#define DEVICE_SUPPORT_VULKAN
#endif

#define RI_MAX_SWAPCHAIN_IMAGES 8

enum RIDeviceAPI_e {
	RI_DEVICE_API_UNKNOWN,
	RI_DEVICE_API_VK,
	RI_DEVICE_API_D3D11,
	RI_DEVICE_API_D3D12,
	RI_DEVICE_API_MTL
};

#ifdef DEVICE_SUPPORT_VULKAN
#define DEVICE_IMPL_VULKAN 1
#else
#define DEVICE_IMPL_VULKAN 0
#endif

#ifdef DEVICE_SUPPORT_MTL
#define DEVICE_IMPL_MTL 1
#else
#define DEVICE_IMPL_MTL 0
#endif

#ifdef DEVICE_SUPPORT_D3D12
#define DEVICE_IMPL_D3D12 1
#else
#define DEVICE_IMPL_D3D12 0
#endif

#endif
