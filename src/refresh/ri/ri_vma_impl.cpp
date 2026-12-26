// The one translation unit that instantiates VulkanMemoryAllocator. RI itself is C
// and uses VMA only through its C API. VMA fetches every Vulkan function it needs
// through vkGetInstanceProcAddr / vkGetDeviceProcAddr (handed over at allocator
// creation), so it does not depend on the loader exporting anything past 1.0.
#include <vulkan/vulkan.h>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"
