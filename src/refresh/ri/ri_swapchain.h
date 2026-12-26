#ifndef RI_SWAPCHAIN_H
#define RI_SWAPCHAIN_H

// Swapchain types + acquire/present API. The inline dispose() dereferences
// RIDevice and calls RIGetVkInstance / RIIsTargetSelected, so the full
// RIDevice.h is included here; RIDevice never references RISwapchain, so the
// dependency stays one-way.
#include "ri_preamble.h"
#include "ri_texture.h"      // RITexture textures[]
#include "ri_texture_view.h" // RITextureView views[]
#include "ri_command.h"     // RIQueue (presentQueue)
#include "ri_device.h"      // RIDevice (inline dispose) + backend helpers
#include "ri_timeline.h"    // RITimeline (RISwapchainSubmitSync)
#include <stdbool.h>

enum RISwapchainFormat_e {
  RI_SWAPCHAIN_BT709_G10_16BIT,
  RI_SWAPCHAIN_BT709_G22_8BIT,
  RI_SWAPCHAIN_BT709_G22_10BIT,
  RI_SWAPCHAIN_BT2020_G2084_10BIT
};

enum RIWindowType_e {
  RI_WINDOW_UNKNOWN,
  RI_WINDOW_X11,
  RI_WINDOW_WIN32,
  RI_WINDOW_METAL,
  RI_WINDOW_WAYLAND
};

// The GPU swapchain: per-image render targets plus the binary acquire/finish
// semaphores. The struct + dispose() below use RITexture / RIQueue / RIDevice /
// RIGetVkInstance / RIIsTargetSelected from the domain headers included above.
struct RISwapchain {
  struct RIQueue *presentQueue;
  uint16_t imageCount;
  uint16_t width;
  uint16_t height;
  uint32_t format; // RI_Format_e of the views
  // Borrowed aliases for images[]. They carry metadata for barriers/views but
  // never own or release the ID3D12Resource references.
  struct RITexture textures[RI_MAX_SWAPCHAIN_IMAGES];
  // Per-image color-attachment views (owned by the swapchain). RITextureView is
  // cross-backend so this lives outside the vk union.
  struct RITextureView views[RI_MAX_SWAPCHAIN_IMAGES];
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      uint32_t frameIndex;
      uint32_t textureIndex;
      uint64_t presentID;
      // Owned by the swapchain; transferred to the successor on recreate and
      // freed by dispose() on the last live swapchain (NULL once transferred).
      VkSurfaceKHR surface;
      VkSwapchainKHR swapchain;
      VkImage images[RI_MAX_SWAPCHAIN_IMAGES];
      VkSemaphore imageAcquireSem[RI_MAX_SWAPCHAIN_IMAGES];
      VkSemaphore finishSem[RI_MAX_SWAPCHAIN_IMAGES];
      // What create() settled on.
      VkSurfaceFormatKHR surfaceFormat;
      VkFormat viewFormat;
      VkPresentModeKHR presentMode;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      IDXGISwapChain4 *swapchain;                         // owned; on successful recreate ownership transfers to the new swapchain
      ID3D12Resource *images[RI_MAX_SWAPCHAIN_IMAGES];    // sole COM owners; on successful recreate ownership transfers to the new swapchain
      void *hwnd;                                         // Kept from first create so the RISwapchain* recreate branch can reuse the same HWND
      uint32_t bufferIndex;                               // last DXGI back-buffer index acquired
      uint32_t frameIndex;                                // monotonic frame counter (for fence values)
      uint32_t allowTearing;                              // DXGI tearing capability (0/1)
      uint32_t syncInterval;                              // Present() sync interval (1 = vsync, 0 = tearing)
      // Per-image fence values written by the caller after each submit; the
      // presentQueue's d3d12.fence signals these. dispose() waits on the last
      // frame value before releasing the swapchain images to avoid tearing
      // down GPU-in-flight resources.
      uint64_t frameFenceValues[RI_MAX_SWAPCHAIN_IMAGES];
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      // CAMetalLayer from the window (SDL_Metal_GetLayer); borrowed.
      struct ca_metal_layer layer;
      // Drawable acquired by RISwapchainAcquireNextTexture and presented by
      // RISwapchainPresent; retained in between. CAMetalLayer hands out
      // drawables, not a fixed image ring, so textures[0]/views[0] are
      // re-pointed at the acquired drawable's texture every frame.
      struct ca_metal_drawable drawable;
      uint32_t textureIndex;
      uint8_t vsync;
    } mtl;
#endif
  };
};

struct RIWindowHandle {
	uint8_t type; // RIWindowType_e
	union {
		struct {
    	void* hwnd; // HWND
    	//void* surface; //HSURFACE
		} windows;
		struct {
    	void* dpy; // Display*
    	uint64_t window; // Window
		} x11;
		struct {
    	void* display; // wl_display*
    	void* surface; // wl_surface*
		} wayland;
		struct {
    	void* caMetalLayer; // CAMetalLayer*
		} metal;
	};
};

/* What a swapchain presents to, owned by the host; see ri_window.h. */
struct RIWindowSurface {
	struct RIWindowHandle window; // unused on Vulkan
#if (DEVICE_IMPL_VULKAN)
	VkSurfaceKHR vk;
#endif
};

struct RISwapchainDesc {
	uint8_t format; // RISwapchainFormat_e
	uint16_t requestImageCount;
	struct RIQueue* queue;
	uint16_t width, height;
	// The views take linear values from the shaders: an 8-bit SDR swapchain gets sRGB
	// views, and a 16-bit one must be scRGB. [vk] create() fails when the surface offers
	// nothing of the kind (ri_swapchain_format_is_supported tells beforehand).
	bool srgb;
	bool vsync; // true -> FIFO (v-synced); false -> IMMEDIATE/MAILBOX when supported
	// Where the surface comes from:
	//  - RI_SWAPCHAIN_SOURCE_WINDOW     : first create; create() makes a fresh surface
	//                                     (RICreateWindowSurface) that the new swapchain adopts.
	//  - RI_SWAPCHAIN_SOURCE_SWAPCHAIN  : recreate; reuse that swapchain's surface (ownership is
	//                                     transferred to the new swapchain) and hand its
	//                                     VkSwapchainKHR to oldSwapchain so the driver can reuse
	//                                     resources.
	//  - RI_SWAPCHAIN_SOURCE_SURFACE    : a surface the host made (ri_window.h) and keeps,
	//                                     across any number of swapchains.
	uint8_t sourceType; // RISwapchainSource_e
	union {
		struct RIWindowHandle window;
		struct RISwapchain *swapchain;
		const struct RIWindowSurface *surface;
	} source;
	// [vk] VkImageUsageFlags added to COLOR_ATTACHMENT | TRANSFER_SRC, for hosts that
	// blit or copy into the backbuffer.
	uint32_t vkExtraImageUsage;
};

// Result of a swapchain acquire/present. OUT_OF_DATE means the swapchain is no
// longer usable (window/surface resized) and must be recreated before the next
// acquire; SUBOPTIMAL means it still presented this frame but should be recreated
// soon (e.g. the surface size drifted).
enum RISwapchainSource_e {
	RI_SWAPCHAIN_SOURCE_WINDOW = 0,
	RI_SWAPCHAIN_SOURCE_SWAPCHAIN,
	RI_SWAPCHAIN_SOURCE_SURFACE,
};

enum RISwapchainStatus_e {
	RI_SWAPCHAIN_STATUS_OK = 0,
	RI_SWAPCHAIN_STATUS_OUT_OF_DATE,
	RI_SWAPCHAIN_STATUS_SUBOPTIMAL,
	// No image was acquired; retry on the next frame without rebuilding.
	RI_SWAPCHAIN_STATUS_NOT_READY,
};

// Creates a platform VkSurfaceKHR from a window handle. Owned by the caller
// (cGraphics), destroyed with vkDestroySurfaceKHR. Returns VK_NULL_HANDLE on
// failure / unsupported platform.
/* A zeroed RISwapchain is empty. create returns an empty swapchain when no surface is
 * usable, so the caller can retry on a later frame. */
struct RISwapchain ri_swapchain_create(struct RIDevice *device, const struct RISwapchainDesc *desc);
void ri_swapchain_dispose(struct RISwapchain *swapchain, struct RIDevice *device);
/* Whether the surface can be given desc->format (with desc->srgb). Looks at the queue,
 * the source surface and those two only. */
bool ri_swapchain_format_is_supported(struct RIDevice *device, const struct RISwapchainDesc *desc);
#if (DEVICE_IMPL_VULKAN)
/* The choice behind desc->srgb: the index of the surface format to use, or -1, and the
 * format of the views. */
int ri_vk_pick_linear_surface_format(const VkSurfaceFormatKHR *formats, uint32_t count,
                                     uint8_t swapchainFormat, VkFormat *viewFormat);
#endif
static inline bool ri_swapchain_is_empty(const struct RISwapchain *swapchain) {
  return swapchain->imageCount == 0;
}
static inline bool ri_swapchain_is_valid(const struct RISwapchain *swapchain) {
  return swapchain->imageCount > 0 && swapchain->width > 0 && swapchain->height > 0;
}

#if (DEVICE_IMPL_VULKAN)
VkSurfaceKHR RICreateWindowSurface(const struct RIWindowHandle *handle);
#endif
#if (DEVICE_IMPL_D3D12)
/* The D3D12 branch of ri_swapchain_create (d3d12/ri_d3d12_swapchain.c). `sc` arrives
 * zeroed with width/height/presentQueue set and stays empty on failure. */
void RID3D12_CreateSwapchain(struct RIDevice *device, const struct RISwapchainDesc *desc,
                             struct RISwapchain *sc);
#endif
// What the submit that renders into the acquired image must wait for and signal
// so that present is ordered after it. Vulkan: the acquire and render-finished
// binary semaphores of the current frame, wrapped as timeline ops (their value is
// ignored); the other backends need nothing (count 0). Fill it after a successful
// acquire and append `wait` / `signal` to RISubmitDesc::waits / signals when
// count is 1. The ops point into the struct: do not copy or move it before the
// submit.
struct RISwapchainSubmitSync {
  uint32_t count; // 0 or 1
  struct RITimelineOp wait;
  struct RITimelineOp signal;
  struct RITimeline timelines[2]; // storage for the two ops
};
void ri_swapchain_submit_sync(struct RISwapchain *swapchain, struct RISwapchainSubmitSync *out);

// Acquires the next swapchain image. On OK/SUBOPTIMAL the image index is written to
// *outTextureIndex; on OUT_OF_DATE nothing is written and the caller must recreate.
// NOT_READY also leaves the index untouched and must skip submission/presentation.
enum RISwapchainStatus_e RISwapchainAcquireNextTexture(struct RIDevice* dev, struct RISwapchain* swapchain, uint32_t* outTextureIndex);
enum RISwapchainStatus_e RISwapchainPresent(struct RIDevice* dev, struct RISwapchain* swapchain);

#endif

