#ifndef RI_PREAMBLE_H
#define RI_PREAMBLE_H

/* Prelude for every RI header: backend macros, the backend API headers, result
 * codes and the per-backend result wrappers. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ri_defines.h"
#include "ri_platform.h"

#ifdef DEVICE_SUPPORT_VULKAN
/* RI calls core Vulkan through the loader the host links, and reaches extension
 * entry points through the RIVkFunctions table (ri_vk.h). volk is deliberately not
 * used: its globals share the loader's symbol names. */
#include <vulkan/vulkan.h>

/* VMA is consumed through its C API; ri_vma_impl.cpp holds the implementation and
 * is the only translation unit that defines VMA_IMPLEMENTATION. */
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include "vk_mem_alloc.h"
/* After every Vulkan/VMA declaration: redirects non-1.0 vkFoo call sites to g_riVk. */
#include "ri_vk_funcs.h"
#else
/* No Vulkan backend. Backend-neutral code still uses Vulkan enums and plain structs
 * as data (VkDescriptorType, VkShaderStageFlags, ...), so pull in the types only. */
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>
#endif

#ifdef DEVICE_SUPPORT_MTL
/* metal-c: plain C over the Objective-C runtime, no Objective-C compiler. */
#include "metal-c/metal-c.h"
#endif

#ifdef DEVICE_SUPPORT_D3D12
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef COBJMACROS
#define COBJMACROS
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
/* D3D12MA is C++; RI reaches it through the opaque handles of ri_d3d12ma_shim. */
struct RID3D12MAAllocator;
struct RID3D12MAAllocation;
#endif

/* Backend-neutral result code returned across the RI API. */
enum RIResult_e {
	RI_INCOMPLETE_DEVICE = -2,
	RI_FAIL = -1,
	RI_SUCCESS = 0,
	RI_INCOMPLETE
};

/* Queue-capability bits (adapter queue families / ri_queue_get_flags). */
#define RI_QUEUE_GRAPHICS_BIT 0x1
#define RI_QUEUE_COMPUTE_BIT 0x2
#define RI_QUEUE_TRANSFER_BIT 0x4
#define RI_QUEUE_SPARSE_BINDING_BIT 0x8
#define RI_QUEUE_VIDEO_DECODE_BIT 0x10
#define RI_QUEUE_VIDEO_ENCODE_BIT 0x20
#define RI_QUEUE_PROTECTED_BIT 0x40
#define RI_QUEUE_OPTICAL_FLOW_BIT_NV 0x80
#define RI_QUEUE_INVALID 0x0

#ifdef DEVICE_SUPPORT_D3D12
/* Logs and returns false on a failed HRESULT; true otherwise. */
#define D3D12_WrapResult(res) ri__d3d12_wrap_result(res, __FILE__, __func__, __LINE__)

static inline bool ri__d3d12_wrap_result(HRESULT result, const char *sourceFilename,
										 const char *functionName, int sourceLine)
{
	if (FAILED(result)) {
		RI_Info("Graphics", "RI: D3D12 HRESULT 0x%08lX, file %s:%i (%s)",
				(unsigned long)result, sourceFilename, sourceLine, functionName);
		return false;
	}
	return true;
}
#endif

#ifdef DEVICE_SUPPORT_MTL
/* Logs and returns false when a Metal call reported an NSError; true otherwise.
 * `err` is the autoreleased ns_error a metal-c *_error call wrote (nil on success). */
#define MTL_WrapError(err, what) ri__mtl_wrap_error(err, what, __FILE__, __func__, __LINE__)

static inline bool ri__mtl_wrap_error(struct ns_error err, const char *what,
									  const char *sourceFilename,
									  const char *functionName, int sourceLine)
{
	if (err.obj != NULL) {
		const char *desc = ns_string_utf8(ns_error_localized_description(err));
		RI_Info("Graphics", "RI: MTL %s failed: %s, file %s:%i (%s)", what ? what : "call",
				desc ? desc : "(no description)", sourceFilename, sourceLine, functionName);
		return false;
	}
	return true;
}
#endif

#ifdef DEVICE_SUPPORT_VULKAN
/* Splice `next` into the front of `current`'s pNext chain. */
#define R_VK_ADD_STRUCT(current, next)                                         \
	{                                                                          \
		void *ri__pNext = (void *)((current)->pNext);                          \
		(current)->pNext = (next);                                             \
		(next)->pNext = ri__pNext;                                             \
	}

/* Device loss is terminal: continuing can reuse unfinished resources or wait on
 * semaphores that will never signal. Other failures are returned to callers. */
#define VK_WrapResult(res) ri__vk_wrap_result(res, __FILE__, __func__, __LINE__)

static inline bool ri__vk_wrap_result(VkResult result, const char *sourceFilename,
									  const char *functionName, int sourceLine)
{
	if (result != VK_SUCCESS) {
		RI_Info("Graphics", "RI: VK %i, file %s:%i (%s)", (int)result, sourceFilename,
				sourceLine, functionName);
		if (result == VK_ERROR_DEVICE_LOST)
			RI_Fatal("Graphics", "Vulkan device lost in %s (%s:%i). Rendering cannot continue.",
					 functionName, sourceFilename, sourceLine);
		return false;
	}
	return true;
}
#endif

#endif
