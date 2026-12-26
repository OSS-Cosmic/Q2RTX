#include "ri_renderer.h"
#include "ri_gpu_preset.h"
#include "ri_program.h"
#include "ri_query.h"
#include "ri_types.h"
#include "ri_vk.h"
#include "ri_timeline.h"
#include "ri_hasher.h"
#include "ri_platform.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include "ri_stb_ds.h"
#include <math.h>
#include <string.h>
#include <stddef.h>

// The single renderer instance (declared in RITypes.h). File-scope / internal
// linkage: the rest of the engine reaches it only through the top-level
// RI*Renderer functions below, never by referencing this object directly.
static struct RIRenderer g_renderer;

uint8_t RIActiveBackendApi(void) { return g_renderer.api; }
bool RIValidationIsActive(void) { return g_renderer.validationActive; }
#if (DEVICE_IMPL_D3D12)
IDXGIFactory6 *RIGetDXGIFactory(void) { return g_renderer.d3d12.factory; }
#endif

#if (DEVICE_IMPL_VULKAN)


VkInstance RIGetVkInstance(void) { return g_renderer.vk.instance; }


static inline enum RIVendor_e VendorFromID(uint32_t vendorID) {
  switch (vendorID) {
  case 0x10DE:
    return RI_NVIDIA;
  case 0x1002:
    return RI_AMD;
  case 0x8086:
    return RI_INTEL;
  }
  return RI_UNKNOWN;
}

const static char *DefaultDeviceExtension[] = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    VK_KHR_LINE_RASTERIZATION_EXTENSION_NAME,
    VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
    VK_KHR_MAINTENANCE1_EXTENSION_NAME,
    VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME,
    VK_EXT_SHADER_SUBGROUP_BALLOT_EXTENSION_NAME,
    VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME,
    VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,
    VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,

    VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME,
    VK_EXT_DEVICE_FAULT_EXTENSION_NAME,
    // Fragment shader interlock extension to be used for ROV type functionality
    // in Vulkan
    VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME,

    /************************************************************************/
    // AMD Specific Extensions
    /************************************************************************/
    VK_AMD_DRAW_INDIRECT_COUNT_EXTENSION_NAME,
    VK_AMD_SHADER_BALLOT_EXTENSION_NAME,
    VK_AMD_GCN_SHADER_EXTENSION_NAME,
    VK_AMD_BUFFER_MARKER_EXTENSION_NAME,
    VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME,
    /************************************************************************/
    // Multi GPU Extensions
    /************************************************************************/
    VK_KHR_DEVICE_GROUP_EXTENSION_NAME,
    /************************************************************************/
    // Bindless & Non Uniform access Extensions
    /************************************************************************/
    VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
    VK_KHR_MAINTENANCE3_EXTENSION_NAME,
    // Required by raytracing and the new bindless descriptor API if we use it
    // in future
    VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
    /************************************************************************/
    // Shader Atomic Int 64 Extension
    /************************************************************************/
    VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME,
    /************************************************************************/
    // YCbCr format support
    /************************************************************************/
    // Requirement for VK_KHR_sampler_ycbcr_conversion
    VK_KHR_BIND_MEMORY_2_EXTENSION_NAME,
    VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME,
    VK_KHR_BIND_MEMORY_2_EXTENSION_NAME,
    VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
    VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
    VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME,
    /************************************************************************/
    // Dynamic rendering
    /************************************************************************/
    VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
    VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME, // Required by
                                                 // VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME
    VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME, // Required by
                                               // VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME
    VK_KHR_MULTIVIEW_EXTENSION_NAME, // Required by
                                     // VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME
    /************************************************************************/
    // Present ID / Present Wait (chained into vkQueuePresentKHR for frame
    // pacing)
    /************************************************************************/
    VK_KHR_PRESENT_ID_EXTENSION_NAME,
    VK_KHR_PRESENT_WAIT_EXTENSION_NAME,
    /************************************************************************/
    // Nsight Aftermath
    /************************************************************************/
    VK_EXT_ASTC_DECODE_MODE_EXTENSION_NAME,
    /************************************************************************/
    // Shader debug printf (required by GL_EXT_debug_printf in GLSL)
    /************************************************************************/
    VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME,
    /************************************************************************/
    // SV_Barycentrics support — VBufferRaster's psMain reads barycentric
    // coords directly off the fragment input to pack into the visibility
    // buffer (see soma/slang/VBuffer/VBufferRaster.3d.slang).
    /************************************************************************/
    VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
    /************************************************************************/
    // Quad derivatives in compute. NRD's REBLUR passes read across the quad
    // (QuadReadAcrossX/Y), and a compute shader has no implicit quad layout, so
    // DXC declares ComputeDerivativeGroupQuadsKHR to define one. Only the
    // ray-traced backend runs NRD, but this is kept out of
    // RayTracingDeviceExtension so the device flag describes the hardware
    // rather than the capability mode. The KHR form supersedes the NV one;
    // both are listed because the collection loop below keeps whichever the
    // driver advertises, and the feature struct is shared between them.
    /************************************************************************/
    VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
    VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
};

// Only enabled when RIDeviceDesc::requestRayTracing is set. Also the
// definition of a "ray tracing extension" when screening host requirements in
// raster mode.
const static char *RayTracingDeviceExtension[] = {
    VK_KHR_RAY_QUERY_EXTENSION_NAME,
    VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    // Required by VK_KHR_ray_tracing_pipeline
    VK_KHR_SPIRV_1_4_EXTENSION_NAME,
    // Required by VK_KHR_spirv_1_4
    VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME,

    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    // Required by VK_KHR_acceleration_structure
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
};

void VK_ConfigureBufferQueueFamilies(VkBufferCreateInfo *info,
                                     struct RIQueue *queues, size_t numQueues,
                                     uint32_t *queueFamilies,
                                     size_t reservedLen) {
  uint32_t uniqueQueue = 0;
  size_t queueFamilyIndexCount = 0;
  for (size_t i = 0; i < numQueues; i++) {
    if (queues[i].vk.queue) {
      const uint32_t queueBit = (1 << queues[i].vk.queueFamilyIdx);
      if ((uniqueQueue & queueBit) == 0) {
        queueFamilies[queueFamilyIndexCount++] =
            queues[i].vk.queueFamilyIdx; // dev->queues[i].vk.queueFamilyIdx;
      }
      uniqueQueue |= queueBit;
    }
  }
  info->queueFamilyIndexCount = (uint32_t)(queueFamilyIndexCount);
  info->pQueueFamilyIndices = queueFamilies;
  info->sharingMode = (queueFamilyIndexCount > 1) ? VK_SHARING_MODE_CONCURRENT
                                                  : VK_SHARING_MODE_EXCLUSIVE;
}

void VK_ConfigureImageQueueFamilies(VkImageCreateInfo *info,
                                    struct RIQueue *queues, size_t numQueues,
                                    uint32_t *queueFamilies,
                                    size_t reservedLen) {
  uint32_t uniqueQueue = 0;
  size_t queueFamilyIndexCount = 0;
  for (size_t i = 0; i < numQueues; i++) {
    if (queues[i].vk.queue) {
      const uint32_t queueBit = (1 << queues[i].vk.queueFamilyIdx);
      if ((uniqueQueue & queueBit) == 0) {
        queueFamilies[queueFamilyIndexCount++] =
            queues[i].vk.queueFamilyIdx; // dev->queues[i].vk.queueFamilyIdx;
      }
      uniqueQueue |= queueBit;
    }
  }
  info->queueFamilyIndexCount = (uint32_t)(queueFamilyIndexCount);
  info->pQueueFamilyIndices = queueFamilies;
  info->sharingMode = (queueFamilyIndexCount > 1) ? VK_SHARING_MODE_CONCURRENT
                                                  : VK_SHARING_MODE_EXCLUSIVE;
}

void VK_FillQueueFamilies(struct RIDevice *dev, uint32_t *queueFamilies,
                          uint32_t *queueFamiliesIdx, size_t reservedLen) {
  uint32_t uniqueQueue = 0;
  for (size_t i = 0; i < RI_QUEUE_LEN; i++) {
    if (dev->queues[i].vk.queue) {
      const uint32_t queueBit = (1 << dev->queues[i].vk.queueFamilyIdx);
      if ((uniqueQueue & queueBit) > 0) {
        RI_Assert((*queueFamiliesIdx) < reservedLen);
        queueFamilies[(*queueFamiliesIdx)++] = dev->queues[i].vk.queueFamilyIdx;
      }
      uniqueQueue |= queueBit;
    }
  }
}

static VkBool32 VKAPI_PTR __VK_DebugUtilsMessenger(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT *callbackData, void *userData) {
  switch (messageSeverity) {
  case VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT:
    // GENERAL-only errors come from the LOADER, not from a validation layer:
    // stale implicit-layer registrations (an overlay/capture app uninstalled but
    // its HKLM\SOFTWARE\Khronos\Vulkan\ImplicitLayers value left behind, so
    // loader_get_json fails to open the .json), missing optional ICDs, and
    // similar third-party debris. The loader logs these and carries on; they say
    // nothing about our own API usage, and taking the process down over another
    // program's leftover registry key is never right. Warn and continue.
    if ((messageType & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) == 0 &&
        (messageType & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT) == 0) {
      RI_Warning("Graphics", false, "VK LOADER: %s", callbackData->pMessage);
      break;
    }
    // Reported, not fatal: the host decides what a validation error means.
    RI_Error("Graphics", false, "VK ERROR: %s", callbackData->pMessage);
    break;
  case VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT:
    RI_Warning("Graphics", false, "VK WARNING: %s", callbackData->pMessage);
    break;
  default:
    RI_Info("Graphics", "VK INFO: %s", callbackData->pMessage);
    break;
  }
  return VK_FALSE;
}

inline static bool __VK_isExtensionNamesSupported(const char *extension,
                                                  const char **extensions,
                                                  size_t len) {
  for (size_t i = 0; i < len; i++) {
    if (strcmp(extension, extensions[i]) == 0) {
      return true;
    }
  }
  return false;
}

inline static bool __VK_isExtensionSupported(const char *targetExt,
                                             VkExtensionProperties *properties,
                                             size_t numExtensions) {
  for (size_t i = 0; i < numExtensions; i++) {
    if (strcmp(properties[i].extensionName, targetExt) == 0) {
      return true;
    }
  }
  return false;
}

static bool __VK_SupportExtension(VkExtensionProperties *properties, size_t len,
                                  const char *extension) {
  for (size_t i = 0; i < len; i++) {
    if (strcmp(extension, properties[i].extensionName) == 0) {
      return true;
    }
  }
  return false;
}

// Validation for a feature chain that came back from an outside contributor
// (see RIVkDeviceRequirements). Nothing here knows which SDK is asking; the
// contributor's name is only used to label the log line.
static bool __VK_ForeignFeatureBitsSupported(const VkBool32 *requested,
                                             const VkBool32 *supported,
                                             size_t count, const char *name,
                                             const char *debugName) {
  for (size_t i = 0; i < count; i++) {
    if (requested[i] != VK_FALSE && supported[i] == VK_FALSE) {
      RI_Info("Graphics", "%s: required device feature is unsupported in %s (field %u)",
               debugName, name, (unsigned)i);
      return false;
    }
  }
  return true;
}

static bool __VK_ValidateForeignFeatureChain(
    const void *chain, const VkBaseOutStructure *const *engineNodes,
    size_t engineNodeCount, const char **reason) {
  const VkBaseOutStructure *node =
      (const VkBaseOutStructure *)(chain);
  const VkBaseOutStructure *seenNodes[32] = {0};
  size_t seenNodeCount = 0;
  while (node) {
    if (seenNodeCount == sizeof(seenNodes) / sizeof(seenNodes[0])) {
      if (reason)
        *reason = "returned an excessively long or cyclic feature chain";
      return false;
    }
    for (size_t i = 0; i < seenNodeCount; i++) {
      if (seenNodes[i] == node) {
        if (reason)
          *reason = "returned a duplicate or cyclic feature chain";
        return false;
      }
    }
    seenNodes[seenNodeCount++] = node;

    bool isEngineNode = false;
    for (size_t i = 0; i < engineNodeCount; i++) {
      if (engineNodes[i] == node) {
        isEngineNode = true;
        break;
      }
    }
    if (!isEngineNode) {
      RI_Info("Graphics", "RI: foreign feature structure sType %d", (int)node->sType);
      if (reason)
        *reason = "returned a feature structure not owned by the engine";
      return false;
    }
    node = node->pNext;
  }

  for (size_t i = 0; i < engineNodeCount; i++) {
    bool present = false;
    for (size_t j = 0; j < seenNodeCount; j++) {
      if (engineNodes[i] == seenNodes[j]) {
        present = true;
        break;
      }
    }
    if (!present) {
      if (reason)
        *reason = "removed an engine-owned feature structure";
      return false;
    }
  }
  return true;
}

#define VK_FOREIGN_CHECK_FEATURES(type, firstMember, requested, supported,      \
                                  debugName)                                   \
  __VK_ForeignFeatureBitsSupported(                                            \
      &(requested).firstMember, &(supported).firstMember,                      \
      (sizeof(type) - offsetof(type, firstMember)) / sizeof(VkBool32), #type,  \
      (debugName))

// An engine-owned feature structure and its size. With the size a chain can be
// snapshotted, restored and bit-compared without a line per structure type:
// every feature structure is {sType, pNext} followed by nothing but VkBool32.
struct RIVkFeatureNode {
  VkBaseOutStructure *node;
  size_t size;
};
#define RI_VK_FEATURE_NODE(s) {(VkBaseOutStructure *)&(s), sizeof(s)}
#define RI_VK_FEATURE_NODE_MAX 24
#define RI_VK_FEATURE_NODE_BYTES 256

// Byte copies of every node of a feature chain, links included. A contributor
// may patch the engine's structures and relink the chain; restoring the copies
// puts the ordinary Vulkan path back without querying the GPU again.
struct RIVkFeatureChainSnapshot {
  size_t count;
  VkBaseOutStructure *nodes[RI_VK_FEATURE_NODE_MAX];
  size_t sizes[RI_VK_FEATURE_NODE_MAX];
  uint8_t bytes[RI_VK_FEATURE_NODE_MAX][RI_VK_FEATURE_NODE_BYTES];
};

static bool __VK_SnapshotFeatureChain(struct RIVkFeatureChainSnapshot *snapshot, void *chain,
                                      const struct RIVkFeatureNode *known, size_t knownCount) {
  snapshot->count = 0;
  for (VkBaseOutStructure *node = (VkBaseOutStructure *)chain; node; node = node->pNext) {
    size_t size = 0;
    for (size_t i = 0; i < knownCount; i++) {
      if (known[i].node == node) {
        size = known[i].size;
        break;
      }
    }
    if (size == 0 || size > RI_VK_FEATURE_NODE_BYTES ||
        snapshot->count == RI_VK_FEATURE_NODE_MAX)
      return false;
    snapshot->nodes[snapshot->count] = node;
    snapshot->sizes[snapshot->count] = size;
    memcpy(snapshot->bytes[snapshot->count], node, size);
    snapshot->count++;
  }
  return true;
}

static void __VK_RestoreFeatureChain(const struct RIVkFeatureChainSnapshot *snapshot) {
  for (size_t i = 0; i < snapshot->count; i++)
    memcpy(snapshot->nodes[i], snapshot->bytes[i], snapshot->sizes[i]);
}

// Every bit set in the live chain must be one the adapter reported. `supported`
// holds the adapter's answer for the engine's own structures; a node it does
// not hold (one chained on a contributor's behalf) is compared against
// `extraSupported`, the separately queried copy of `extraNode`.
static bool __VK_ForeignFeatureChainSupported(const void *chain,
                                              const struct RIVkFeatureChainSnapshot *supported,
                                              const VkBaseOutStructure *extraNode,
                                              const void *extraSupported, size_t extraSize,
                                              const char *debugName) {
  const size_t header = sizeof(VkBaseOutStructure);
  for (const VkBaseOutStructure *node = (const VkBaseOutStructure *)chain; node;
       node = node->pNext) {
    const uint8_t *supportedBytes = NULL;
    size_t size = 0;
    for (size_t i = 0; i < supported->count; i++) {
      if (supported->nodes[i] == node) {
        supportedBytes = supported->bytes[i];
        size = supported->sizes[i];
        break;
      }
    }
    if (!supportedBytes && extraNode && node == extraNode) {
      supportedBytes = (const uint8_t *)extraSupported;
      size = extraSize;
    }
    if (!supportedBytes || size < header)
      return false;
    char name[48];
    snprintf(name, sizeof(name), "feature structure sType %d", (int)node->sType);
    if (!__VK_ForeignFeatureBitsSupported(
            (const VkBool32 *)((const uint8_t *)node + header),
            (const VkBool32 *)(supportedBytes + header), (size - header) / sizeof(VkBool32),
            name, debugName))
      return false;
  }
  return true;
}

#endif

int EnumerateRIAdapters(struct RIPhysicalAdapter *adapters,
                        uint32_t *numAdapters) {
  // Return RI_FAIL if the renderer was never (or unsuccessfully) initialized,
  // rather than dereferencing an unpublished native handle.
  if (g_renderer.api == RI_DEVICE_API_UNKNOWN)
    return RI_FAIL;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    return RIMTL_EnumerateAdapters(&g_renderer, adapters, numAdapters);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    return RID3D12_EnumerateAdapters(&g_renderer, adapters, numAdapters);
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    uint32_t deviceGroupNum = 0;
    if (!VK_WrapResult(vkEnumeratePhysicalDeviceGroups(
            g_renderer.vk.instance, &deviceGroupNum, NULL))) {
      return RI_FAIL;
    }

    if (adapters) {
      VkPhysicalDeviceGroupProperties *physicalDeviceGroupProperties =
          (VkPhysicalDeviceGroupProperties *)calloc(
              deviceGroupNum, sizeof(VkPhysicalDeviceGroupProperties));
      for (size_t i = 0; i < deviceGroupNum; i++) {
        physicalDeviceGroupProperties[i].sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
      }
      if (!VK_WrapResult(vkEnumeratePhysicalDeviceGroups(
              g_renderer.vk.instance, &deviceGroupNum, physicalDeviceGroupProperties))) {
        free(physicalDeviceGroupProperties);
        return RI_FAIL;
      }
      RI_Assert((*numAdapters) >= deviceGroupNum);
      for (size_t i = 0; i < deviceGroupNum; i++) {
        struct RIPhysicalAdapter *physicalAdapter = &adapters[i];
        memset(physicalAdapter, 0, sizeof(struct RIPhysicalAdapter));
        physicalAdapter->vk.physicalDevice =
            physicalDeviceGroupProperties[i].physicalDevices[0];

        uint32_t extensionNum = 0;
        vkEnumerateDeviceExtensionProperties(physicalAdapter->vk.physicalDevice,
                                             NULL, &extensionNum, NULL);
        VkExtensionProperties *extensionProperties =
            (VkExtensionProperties *)malloc(extensionNum *
                                            sizeof(VkExtensionProperties));
        vkEnumerateDeviceExtensionProperties(physicalAdapter->vk.physicalDevice,
                                             NULL, &extensionNum,
                                             extensionProperties);

        VkPhysicalDeviceProperties2 properties = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        VkPhysicalDeviceVulkan11Properties props11 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
        VkPhysicalDeviceVulkan12Properties props12 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceVulkan13Properties props13 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceIDProperties deviceIDProperties = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceDriverProperties driverProps = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        R_VK_ADD_STRUCT(&properties, &driverProps);
        R_VK_ADD_STRUCT(&properties, &props11);
        R_VK_ADD_STRUCT(&properties, &props12);
        // The instance is 1.3, but a device may be older (MoltenVK reports 1.2).
        // A core-1.3 structure may only be chained to a device that is 1.3; on
        // an older one the same features come from their original extensions.
        uint32_t deviceApiVersion = 0;
        {
          VkPhysicalDeviceProperties baseProperties;
          vkGetPhysicalDeviceProperties(physicalAdapter->vk.physicalDevice, &baseProperties);
          deviceApiVersion = baseProperties.apiVersion;
        }
        const bool deviceIs13 = deviceApiVersion >= VK_API_VERSION_1_3;
        if (deviceIs13)
          R_VK_ADD_STRUCT(&properties, &props13);
        R_VK_ADD_STRUCT(&properties, &deviceIDProperties);

        VkPhysicalDeviceFeatures2 features = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features features11 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features features12 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features features13 = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};

        R_VK_ADD_STRUCT(&features, &features11);
        R_VK_ADD_STRUCT(&features, &features12);
        VkPhysicalDeviceSynchronization2Features sync2Features = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
        VkPhysicalDeviceDynamicRenderingFeatures dynamicRenderingFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
        if (deviceIs13) {
          R_VK_ADD_STRUCT(&features, &features13);
        } else {
          if (__VK_SupportExtension(extensionProperties, extensionNum,
                                    VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME))
            R_VK_ADD_STRUCT(&features, &sync2Features);
          if (__VK_SupportExtension(extensionProperties, extensionNum,
                                    VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME))
            R_VK_ADD_STRUCT(&features, &dynamicRenderingFeatures);
        }

        VkPhysicalDevicePresentIdFeaturesKHR presentIdFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
        if (__VK_SupportExtension(
                extensionProperties, extensionNum,
                VK_KHR_PRESENT_ID_EXTENSION_NAME)) {
          R_VK_ADD_STRUCT(&features, &presentIdFeatures);
        }

        const bool hasAccelStructExt = __VK_SupportExtension(
            extensionProperties, extensionNum,
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        const bool hasRayTracingPipelineExt = __VK_SupportExtension(
            extensionProperties, extensionNum,
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        const bool hasRayQueryExt =
            __VK_SupportExtension(extensionProperties, extensionNum,
                                  VK_KHR_RAY_QUERY_EXTENSION_NAME);
        const bool hasDeferredHostOpsExt = __VK_SupportExtension(
            extensionProperties, extensionNum,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        const bool hasSpirv14Ext = __VK_SupportExtension(
            extensionProperties, extensionNum,
            VK_KHR_SPIRV_1_4_EXTENSION_NAME);
        const bool hasShaderFloatControlsExt = __VK_SupportExtension(
            extensionProperties, extensionNum,
            VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);

        VkPhysicalDeviceAccelerationStructurePropertiesKHR accelStructProps = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accelStructFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        if (hasAccelStructExt) {
          R_VK_ADD_STRUCT(&properties, &accelStructProps);
          R_VK_ADD_STRUCT(&features, &accelStructFeatures);
        }

        VkPhysicalDeviceRayTracingPipelinePropertiesKHR rayTracingProps = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracingFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        if (hasRayTracingPipelineExt) {
          R_VK_ADD_STRUCT(&properties, &rayTracingProps);
          R_VK_ADD_STRUCT(&features, &rayTracingFeatures);
        }

        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        if (hasRayQueryExt) {
          R_VK_ADD_STRUCT(&features, &rayQueryFeatures);
        }

        VkPhysicalDeviceCoherentMemoryFeaturesAMD amdCoherentMemoryFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};
        const bool hasAmdCoherentMemoryExt = __VK_SupportExtension(
            extensionProperties, extensionNum,
            VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
        if (hasAmdCoherentMemoryExt) {
          R_VK_ADD_STRUCT(&features, &amdCoherentMemoryFeatures);
        }

        // One struct serves both extensions: the NV struct and its sType are
        // aliases of the KHR ones, so only the name has to be tried twice.
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR
            computeShaderDerivativesFeatures = {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
        const bool hasComputeShaderDerivativesExt =
            __VK_SupportExtension(
                extensionProperties, extensionNum,
                VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) ||
            __VK_SupportExtension(
                extensionProperties, extensionNum,
                VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
        if (hasComputeShaderDerivativesExt) {
          R_VK_ADD_STRUCT(&features, &computeShaderDerivativesFeatures);
        }

        VkPhysicalDeviceMemoryProperties memoryProperties = {0};
        vkGetPhysicalDeviceMemoryProperties(physicalAdapter->vk.physicalDevice,
                                            &memoryProperties);
        vkGetPhysicalDeviceProperties2(physicalAdapter->vk.physicalDevice,
                                       &properties);
        vkGetPhysicalDeviceFeatures2(physicalAdapter->vk.physicalDevice,
                                     &features);
        if (!deviceIs13) {
          features13.synchronization2 = sync2Features.synchronization2;
          features13.dynamicRendering = dynamicRenderingFeatures.dynamicRendering;
          // maxBufferSize arrived with 1.3; the largest storage range is the
          // closest limit an older device states.
          props13.maxBufferSize = properties.properties.limits.maxStorageBufferRange;
        }

        // Fill desc
        physicalAdapter->luid = *(uint64_t *)&deviceIDProperties.deviceLUID[0];
        physicalAdapter->deviceId = properties.properties.deviceID;
        memcpy(physicalAdapter->name, properties.properties.deviceName,
               sizeof(properties.properties.deviceName));
        RI_Assert(sizeof(physicalAdapter->name) >=
               sizeof(properties.properties.deviceName));
        physicalAdapter->vendor = VendorFromID(properties.properties.vendorID);
        physicalAdapter->vk.apiVersion = properties.properties.apiVersion;
        {
          const uint32_t version = properties.properties.driverVersion;
          const bool nvidia = physicalAdapter->vendor == RI_NVIDIA;
          physicalAdapter->driverVersion[0] =
              nvidia ? (version >> 22) & 0x3ff : VK_API_VERSION_MAJOR(version);
          physicalAdapter->driverVersion[1] =
              nvidia ? (version >> 14) & 0xff : VK_API_VERSION_MINOR(version);
          snprintf(physicalAdapter->driverInfo, sizeof(physicalAdapter->driverInfo), "%s",
                   driverProps.driverInfo);
          physicalAdapter->isAMDProprietaryDriver =
              driverProps.driverID == VK_DRIVER_ID_AMD_PROPRIETARY;
        }
        physicalAdapter->presetLevel = RI_GPU_PRESET_NONE;
        // selected preset
        for (size_t i = 0; i < ARRAY_COUNT(gpuPCPresets); i++) {
          if (gpuPCPresets[i].vendorId == properties.properties.vendorID &&
              gpuPCPresets[i].modelId == properties.properties.deviceID) {
            physicalAdapter->presetLevel = gpuPCPresets[i].preset;
            break;
          }
        }

        switch (properties.properties.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
          physicalAdapter->type = RI_ADAPTER_TYPE_INTEGRATED_GPU;
          break;
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
          physicalAdapter->type = RI_ADAPTER_TYPE_DISCRETE_GPU;
          break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
          physicalAdapter->type = RI_ADAPTER_TYPE_VIRTUAL_GPU;
          break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
          physicalAdapter->type = RI_ADAPTER_TYPE_CPU;
          break;
        case VK_PHYSICAL_DEVICE_TYPE_OTHER:
        default:
          physicalAdapter->type = RI_ADAPTER_TYPE_OTHER;
          break;
        }

        physicalAdapter->isSwapChainSupported =
            __VK_SupportExtension(extensionProperties, extensionNum,
                                  VK_KHR_SWAPCHAIN_EXTENSION_NAME);

        physicalAdapter->vk.isPresentIDSupported =
            presentIdFeatures.presentId > 0;
        physicalAdapter->isBufferDeviceAddressSupported =
            physicalAdapter->vk.apiVersion >= VK_API_VERSION_1_2 ||
            __VK_SupportExtension(
                extensionProperties, extensionNum,
                VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
        physicalAdapter->vk.isAMDDeviceCoherentMemorySupported =
            hasAmdCoherentMemoryExt &&
            amdCoherentMemoryFeatures.deviceCoherentMemory > 0;

        const VkPhysicalDeviceLimits *limits = &properties.properties.limits;

        physicalAdapter->viewportMaxNum = limits->maxViewports;
        physicalAdapter->viewportBoundsRange[0] =
            (int32_t)(limits->viewportBoundsRange[0]);
        physicalAdapter->viewportBoundsRange[1] =
            (int32_t)(limits->viewportBoundsRange[1]);

        physicalAdapter->attachmentMaxDim =
            RI_MIN(limits->maxFramebufferWidth, limits->maxFramebufferHeight);
        physicalAdapter->attachmentLayerMaxNum = limits->maxFramebufferLayers;
        physicalAdapter->colorAttachmentMaxNum = limits->maxColorAttachments;

        physicalAdapter->colorSampleMaxNum =
            limits->framebufferColorSampleCounts;
        physicalAdapter->depthSampleMaxNum =
            limits->framebufferDepthSampleCounts;
        physicalAdapter->stencilSampleMaxNum =
            limits->framebufferStencilSampleCounts;
        physicalAdapter->zeroAttachmentsSampleMaxNum =
            limits->framebufferNoAttachmentsSampleCounts;
        physicalAdapter->textureColorSampleMaxNum =
            limits->sampledImageColorSampleCounts;
        physicalAdapter->textureIntegerSampleMaxNum =
            limits->sampledImageIntegerSampleCounts;
        physicalAdapter->textureDepthSampleMaxNum =
            limits->sampledImageDepthSampleCounts;
        physicalAdapter->textureStencilSampleMaxNum =
            limits->sampledImageStencilSampleCounts;
        physicalAdapter->storageTextureSampleMaxNum =
            limits->storageImageSampleCounts;

        physicalAdapter->texture1DMaxDim = limits->maxImageDimension1D;
        physicalAdapter->texture2DMaxDim = limits->maxImageDimension2D;
        physicalAdapter->texture3DMaxDim = limits->maxImageDimension3D;
        physicalAdapter->textureArrayLayerMaxNum = limits->maxImageArrayLayers;
        physicalAdapter->typedBufferMaxDim = limits->maxTexelBufferElements;

        for (uint32_t i = 0; i < memoryProperties.memoryHeapCount; i++) {
          if ((memoryProperties.memoryHeaps[i].flags &
               VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 &&
              physicalAdapter->type != RI_ADAPTER_TYPE_INTEGRATED_GPU)
            physicalAdapter->videoMemorySize +=
                memoryProperties.memoryHeaps[i].size;
          else
            physicalAdapter->systemMemorySize +=
                memoryProperties.memoryHeaps[i].size;
        }

        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++) {
          const uint32_t uploadHeapFlags =
              (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
          if ((memoryProperties.memoryTypes[i].propertyFlags &
               uploadHeapFlags) == uploadHeapFlags)
            physicalAdapter->deviceUploadHeapSize +=
                memoryProperties.memoryHeaps[i].size;
        }

        physicalAdapter->memoryAllocationMaxNum =
            limits->maxMemoryAllocationCount;
        physicalAdapter->samplerAllocationMaxNum =
            limits->maxSamplerAllocationCount;
        physicalAdapter->constantBufferMaxRange = limits->maxUniformBufferRange;
        physicalAdapter->storageBufferMaxRange = limits->maxStorageBufferRange;
        physicalAdapter->bufferTextureGranularity =
            (uint32_t)limits->bufferImageGranularity;
        physicalAdapter->bufferMaxSize = props13.maxBufferSize;

        physicalAdapter->uploadBufferTextureRowAlignment =
            (uint32_t)limits->optimalBufferCopyRowPitchAlignment;
        physicalAdapter->uploadBufferOffsetAlignment =
            (uint32_t)limits->optimalBufferCopyOffsetAlignment;
        physicalAdapter->bufferShaderResourceOffsetAlignment =
            (uint32_t)RI_MAX(limits->minTexelBufferOffsetAlignment,
                               limits->minStorageBufferOffsetAlignment);
        physicalAdapter->constantBufferOffsetAlignment =
            (uint32_t)limits->minUniformBufferOffsetAlignment;
        if (hasAccelStructExt) {
          physicalAdapter->accelerationStructureScratchOffsetAlignment =
              accelStructProps.minAccelerationStructureScratchOffsetAlignment;
        }
        // physicalAdapter->shaderBindingTableAlignment =
        // rayTracingProps.shaderGroupBaseAlignment;

        physicalAdapter->pipelineLayoutDescriptorSetMaxNum =
            limits->maxBoundDescriptorSets;
        physicalAdapter->pipelineLayoutRootConstantMaxSize =
            limits->maxPushConstantsSize;
        // physicalAdapter->pipelineLayoutRootDescriptorMaxNum =
        // pushDescriptorProps.maxPushDescriptors;

        physicalAdapter->perStageDescriptorSamplerMaxNum =
            limits->maxPerStageDescriptorSamplers;
        physicalAdapter->perStageDescriptorConstantBufferMaxNum =
            limits->maxPerStageDescriptorUniformBuffers;
        physicalAdapter->perStageDescriptorStorageBufferMaxNum =
            limits->maxPerStageDescriptorStorageBuffers;
        physicalAdapter->perStageDescriptorTextureMaxNum =
            limits->maxPerStageDescriptorSampledImages;
        physicalAdapter->perStageDescriptorStorageTextureMaxNum =
            limits->maxPerStageDescriptorStorageImages;
        physicalAdapter->perStageResourceMaxNum = limits->maxPerStageResources;

        physicalAdapter->descriptorSetSamplerMaxNum =
            limits->maxDescriptorSetSamplers;
        physicalAdapter->descriptorSetConstantBufferMaxNum =
            limits->maxDescriptorSetUniformBuffers;
        physicalAdapter->descriptorSetStorageBufferMaxNum =
            limits->maxDescriptorSetStorageBuffers;
        physicalAdapter->descriptorSetTextureMaxNum =
            limits->maxDescriptorSetSampledImages;
        physicalAdapter->descriptorSetStorageTextureMaxNum =
            limits->maxDescriptorSetStorageImages;

        physicalAdapter->vertexShaderAttributeMaxNum =
            limits->maxVertexInputAttributes;
        physicalAdapter->vertexShaderStreamMaxNum =
            limits->maxVertexInputBindings;
        physicalAdapter->vertexShaderOutputComponentMaxNum =
            limits->maxVertexOutputComponents;

        physicalAdapter->tessControlShaderGenerationMaxLevel =
            (float)limits->maxTessellationGenerationLevel;
        physicalAdapter->tessControlShaderPatchPointMaxNum =
            limits->maxTessellationPatchSize;
        physicalAdapter->tessControlShaderPerVertexInputComponentMaxNum =
            limits->maxTessellationControlPerVertexInputComponents;
        physicalAdapter->tessControlShaderPerVertexOutputComponentMaxNum =
            limits->maxTessellationControlPerVertexOutputComponents;
        physicalAdapter->tessControlShaderPerPatchOutputComponentMaxNum =
            limits->maxTessellationControlPerPatchOutputComponents;
        physicalAdapter->tessControlShaderTotalOutputComponentMaxNum =
            limits->maxTessellationControlTotalOutputComponents;
        physicalAdapter->tessEvaluationShaderInputComponentMaxNum =
            limits->maxTessellationEvaluationInputComponents;
        physicalAdapter->tessEvaluationShaderOutputComponentMaxNum =
            limits->maxTessellationEvaluationOutputComponents;

        physicalAdapter->geometryShaderInvocationMaxNum =
            limits->maxGeometryShaderInvocations;
        physicalAdapter->geometryShaderInputComponentMaxNum =
            limits->maxGeometryInputComponents;
        physicalAdapter->geometryShaderOutputComponentMaxNum =
            limits->maxGeometryOutputComponents;
        physicalAdapter->geometryShaderOutputVertexMaxNum =
            limits->maxGeometryOutputVertices;
        physicalAdapter->geometryShaderTotalOutputComponentMaxNum =
            limits->maxGeometryTotalOutputComponents;

        physicalAdapter->fragmentShaderInputComponentMaxNum =
            limits->maxFragmentInputComponents;
        physicalAdapter->fragmentShaderOutputAttachmentMaxNum =
            limits->maxFragmentOutputAttachments;
        physicalAdapter->fragmentShaderDualSourceAttachmentMaxNum =
            limits->maxFragmentDualSrcAttachments;

        physicalAdapter->computeShaderSharedMemoryMaxSize =
            limits->maxComputeSharedMemorySize;
        physicalAdapter->computeShaderWorkGroupMaxNum[0] =
            limits->maxComputeWorkGroupCount[0];
        physicalAdapter->computeShaderWorkGroupMaxNum[1] =
            limits->maxComputeWorkGroupCount[1];
        physicalAdapter->computeShaderWorkGroupMaxNum[2] =
            limits->maxComputeWorkGroupCount[2];
        physicalAdapter->computeShaderWorkGroupInvocationMaxNum =
            limits->maxComputeWorkGroupInvocations;
        physicalAdapter->computeShaderWorkGroupMaxDim[0] =
            limits->maxComputeWorkGroupSize[0];
        physicalAdapter->computeShaderWorkGroupMaxDim[1] =
            limits->maxComputeWorkGroupSize[1];
        physicalAdapter->computeShaderWorkGroupMaxDim[2] =
            limits->maxComputeWorkGroupSize[2];

        if (hasRayTracingPipelineExt) {
          physicalAdapter->rayTracingShaderGroupIdentifierSize =
              rayTracingProps.shaderGroupHandleSize;
          physicalAdapter->rayTracingShaderTableMaxStride =
              rayTracingProps.maxShaderGroupStride;
          physicalAdapter->rayTracingShaderRecursionMaxDepth =
              rayTracingProps.maxRayRecursionDepth;
        }
        if (hasAccelStructExt) {
          physicalAdapter->rayTracingGeometryObjectMaxNum =
              (uint32_t)accelStructProps.maxGeometryCount;
        }

        // physicalAdapter->meshControlSharedMemoryMaxSize =
        // meshShaderProps.maxTaskSharedMemorySize;
        // physicalAdapter->meshControlWorkGroupInvocationMaxNum =
        // meshShaderProps.maxTaskWorkGroupInvocations;
        // physicalAdapter->meshControlPayloadMaxSize =
        // meshShaderProps.maxTaskPayloadSize;
        // physicalAdapter->meshEvaluationOutputVerticesMaxNum =
        // meshShaderProps.maxMeshOutputVertices;
        // physicalAdapter->meshEvaluationOutputPrimitiveMaxNum =
        // meshShaderProps.maxMeshOutputPrimitives;
        // physicalAdapter->meshEvaluationOutputComponentMaxNum =
        // meshShaderProps.maxMeshOutputComponents;
        // physicalAdapter->meshEvaluationSharedMemoryMaxSize =
        // meshShaderProps.maxMeshSharedMemorySize;
        // physicalAdapter->meshEvaluationWorkGroupInvocationMaxNum =
        // meshShaderProps.maxMeshWorkGroupInvocations;

        physicalAdapter->viewportPrecisionBits = limits->viewportSubPixelBits;
        physicalAdapter->subPixelPrecisionBits = limits->subPixelPrecisionBits;
        physicalAdapter->subTexelPrecisionBits = limits->subTexelPrecisionBits;
        physicalAdapter->mipmapPrecisionBits = limits->mipmapPrecisionBits;

        physicalAdapter->timestampFrequencyHz =
            (uint64_t)(1e9 / (double)limits->timestampPeriod + 0.5);
        physicalAdapter->drawIndirectMaxNum = limits->maxDrawIndirectCount;
        physicalAdapter->samplerLodBiasMin = -limits->maxSamplerLodBias;
        physicalAdapter->samplerLodBiasMax = limits->maxSamplerLodBias;
        physicalAdapter->samplerAnisotropyMax = limits->maxSamplerAnisotropy;
        physicalAdapter->texelOffsetMin = limits->minTexelOffset;
        physicalAdapter->texelOffsetMax = limits->maxTexelOffset;
        physicalAdapter->texelGatherOffsetMin = limits->minTexelGatherOffset;
        physicalAdapter->texelGatherOffsetMax = limits->maxTexelGatherOffset;
        physicalAdapter->clipDistanceMaxNum = limits->maxClipDistances;
        physicalAdapter->cullDistanceMaxNum = limits->maxCullDistances;
        physicalAdapter->combinedClipAndCullDistanceMaxNum =
            limits->maxCombinedClipAndCullDistances;
        // physicalAdapter->shadingRateAttachmentTileSize =
        // (uint8_t)shadingRateProps.minFragmentShadingRateAttachmentTexelSize.width;

        // Based on
        // https://docs.vulkan.org/guide/latest/hlsl.html#_shader_model_coverage
        // // TODO: code below needs to be improved physicalAdapter->shaderModel
        // = 51; if (physicalAdapter->isShaderNativeI64Supported)
        //    physicalAdapter->shaderModel = 60;
        // if (features11.multiview)
        //    physicalAdapter->shaderModel = 61;
        // if (physicalAdapter->isShaderNativeF16Supported ||
        // physicalAdapter->isShaderNativeI16Supported)
        //    physicalAdapter->shaderModel = 62;
        // if (physicalAdapter->shadingRateTier >= 2)
        //    physicalAdapter->shaderModel = 64;
        // if (physicalAdapter->isMeshShaderSupported ||
        // physicalAdapter->rayTracingTier >= 2)
        //    physicalAdapter->shaderModel = 65;
        // if (physicalAdapter->isShaderAtomicsI64Supported)
        //    physicalAdapter->shaderModel = 66;
        // if (features.features.shaderStorageImageMultisample)
        //    physicalAdapter->shaderModel = 67;

        // if (physicalAdapter->conservativeRasterTier) {
        //     if (conservativeRasterProps.primitiveOverestimationSize < 1.0f
        //     / 2.0f && conservativeRasterProps.degenerateTrianglesRasterized)
        //         physicalAdapter->conservativeRasterTier = 2;
        //     if (conservativeRasterProps.primitiveOverestimationSize <= 1.0 /
        //     256.0f && conservativeRasterProps.degenerateTrianglesRasterized)
        //         physicalAdapter->conservativeRasterTier = 3;
        // }

        // if (physicalAdapter->sampleLocationsTier) {
        //     if (sampleLocationsProps.variableSampleLocations) // TODO: it's
        //     weird...
        //         physicalAdapter->sampleLocationsTier = 2;
        // }

        physicalAdapter->vk.accelerationStructureExtension = hasAccelStructExt;
        physicalAdapter->vk.rayTracingPipelineExtension = hasRayTracingPipelineExt;
        physicalAdapter->vk.rayQueryExtension = hasRayQueryExt;
        physicalAdapter->vk.deferredHostOperationsExtension =
            (hasDeferredHostOpsExt) ? 1 : 0;

        physicalAdapter->isRayQuerySupported =
            (physicalAdapter->vk.accelerationStructureExtension &&
             physicalAdapter->vk.rayQueryExtension &&
             accelStructFeatures.accelerationStructure &&
             rayQueryFeatures.rayQuery &&
             hasDeferredHostOpsExt &&
             (properties.properties.apiVersion >= VK_API_VERSION_1_2 ||
              (hasSpirv14Ext && hasShaderFloatControlsExt)) &&
             physicalAdapter->isBufferDeviceAddressSupported)
                ? 1
                : 0;

        // Ray tracing needs its extension and feature, the buffer device
        // addresses acceleration structures are built from, deferred host
        // operations, and the SPIR-V 1.4 / shader float controls that
        // VK_KHR_ray_tracing_pipeline requires. Folding all of that into one
        // backend-neutral bit is what lets the capability policy stay free of
        // Vulkan vocabulary.
        physicalAdapter->isRayTracingSupported =
            (hasAccelStructExt && accelStructFeatures.accelerationStructure &&
             hasRayTracingPipelineExt &&
             rayTracingFeatures.rayTracingPipeline && hasDeferredHostOpsExt &&
             features12.bufferDeviceAddress &&
             (properties.properties.apiVersion >= VK_API_VERSION_1_2 ||
              (hasSpirv14Ext && hasShaderFloatControlsExt)))
                ? 1
                : 0;
        // Advertised extension AND the reported feature bit: the extension
        // alone says the entry points exist, not that the quad layout can be
        // requested. NRD's REBLUR SPIR-V declares the capability
        // unconditionally, so a shortfall here has to be caught before the
        // ray-traced backend is offered.
        physicalAdapter->isComputeShaderDerivativesSupported =
            (hasComputeShaderDerivativesExt &&
             computeShaderDerivativesFeatures.computeDerivativeGroupQuads)
                ? 1
                : 0;

        // Tier 2 mirrors DXR 1.1: the tier-1 foundation plus inline ray query
        // and indirect trace dispatch.
        physicalAdapter->rayTracingTier =
            !physicalAdapter->isRayTracingSupported ? 0
            : (hasRayQueryExt && rayQueryFeatures.rayQuery &&
               rayTracingFeatures.rayTracingPipelineTraceRaysIndirect)
                ? 2
                : 1;

        // if (physicalAdapter->shadingRateTier) {
        //     physicalAdapter->isAdditionalShadingRatesSupported =
        //     shadingRateProps.maxFragmentSize.height > 2 ||
        //     shadingRateProps.maxFragmentSize.width > 2; if
        //     (shadingRateFeatures.primitiveFragmentShadingRate &&
        //     shadingRateFeatures.attachmentFragmentShadingRate)
        //         physicalAdapter->shadingRateTier = 2;
        // }

        // Descriptor indexing alone is not enough to run the bindless set: the
        // renderer leaves slots unwritten, indexes them non-uniformly, and
        // rewrites them while they are bound.
        physicalAdapter->bindlessTier =
            (features12.descriptorIndexing &&
             features12.descriptorBindingPartiallyBound &&
             features12.shaderSampledImageArrayNonUniformIndexing &&
             features12.descriptorBindingSampledImageUpdateAfterBind)
                ? 1
                : 0;
        physicalAdapter->isShaderStorageScalarLayoutSupported =
            features12.scalarBlockLayout ? 1 : 0;
        physicalAdapter->isDynamicRenderingSupported =
            features13.dynamicRendering ? 1 : 0;

        physicalAdapter->isTextureFilterMinMaxSupported =
            features12.samplerFilterMinmax;
        physicalAdapter->isLogicFuncSupported = features.features.logicOp;
        physicalAdapter->isDepthBoundsTestSupported =
            features.features.depthBounds;
        physicalAdapter->isDrawIndirectCountSupported =
            features12.drawIndirectCount;
        physicalAdapter
            ->isIndependentFrontAndBackStencilReferenceAndMasksSupported = true;
        // physicalAdapter->isLineSmoothingSupported =
        // lineRasterizationFeatures.smoothLines;
        physicalAdapter->isCopyQueueTimestampSupported =
            limits->timestampComputeAndGraphics;
        // physicalAdapter->isMeshShaderPipelineStatsSupported =
        // meshShaderFeatures.meshShaderQueries == VK_TRUE;
        physicalAdapter->isEnchancedBarrierSupported = true;
        physicalAdapter->isMemoryTier2Supported =
            true; // TODO: seems to be the best match
        physicalAdapter->isDynamicDepthBiasSupported = true;
        physicalAdapter->isViewportOriginBottomLeftSupported = true;
        physicalAdapter->isRegionResolveSupported = true;

        physicalAdapter->isShaderNativeI16Supported =
            features.features.shaderInt16;
        physicalAdapter->isShaderNativeF16Supported = features12.shaderFloat16;
        physicalAdapter->isShaderNativeI32Supported = true;
        physicalAdapter->isShaderNativeF32Supported = true;
        physicalAdapter->isShaderNativeI64Supported =
            features.features.shaderInt64;
        physicalAdapter->isShaderNativeF64Supported =
            features.features.shaderFloat64;
        // physicalAdapter->isShaderAtomicsF16Supported =
        // (shaderAtomicFloat2Features.shaderBufferFloat16Atomics ||
        // shaderAtomicFloat2Features.shaderSharedFloat16Atomics) ? true :
        // false;
        physicalAdapter->isShaderAtomicsI32Supported = true;
        // physicalAdapter->isShaderAtomicsF32Supported =
        // (shaderAtomicFloatFeatures.shaderBufferFloat32Atomics ||
        // shaderAtomicFloatFeatures.shaderSharedFloat32Atomics) ? true : false;
        physicalAdapter->isShaderAtomicsI64Supported =
            (features12.shaderBufferInt64Atomics ||
             features12.shaderSharedInt64Atomics)
                ? true
                : false;
        // physicalAdapter->isShaderAtomicsF64Supported =
        // (shaderAtomicFloatFeatures.shaderBufferFloat64Atomics ||
        // shaderAtomicFloatFeatures.shaderSharedFloat64Atomics) ? true : false;

        free(extensionProperties);
      }
      free(physicalDeviceGroupProperties);
    } else {
      (*numAdapters) = deviceGroupNum;
    }
  }
#endif
  return RI_SUCCESS;
}

static inline VkDeviceQueueCreateInfo *
__VK_findQueueCreateInfo(VkDeviceQueueCreateInfo *queues, size_t numQueues,
                         uint32_t queueIndex) {
  for (size_t i = 0; i < numQueues; i++) {
    if (queues[i].queueFamilyIndex == queueIndex) {
      return queues + i;
    }
  }
  return NULL;
}

int ri_device_init(struct RIDevice *self, struct RIDeviceDesc *init) {
  RI_Assert(init->physicalAdapter);
  // Ray query traces the structures ray tracing provides, so asking for it
  // without the foundation is a caller error rather than an adapter shortfall.
  RI_Assert(!init->requestRayQuery || init->requestRayTracing);
  // Whether the adapter can service a request is deliberately NOT asserted:
  // this builds whatever the adapter can give and publishes what it actually
  // enabled below. Deciding an adapter is unfit for a particular renderer
  // belongs to the caller (see cGraphics::Init).
  memset(self, 0, sizeof(*self));
  struct RIDevice *device = self; // body below predates the method form

  int riResult = RI_SUCCESS;
  struct RIPhysicalAdapter *physicalAdapter = init->physicalAdapter;
  device->physicalAdapter = *init->physicalAdapter;
  // Physical support is not the same thing as a feature enabled on this device.
  device->rayTracingEnabled = false;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    return RIMTL_InitDevice(self, init);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    return RID3D12_InitDevice(self, init);
  }
#endif

#if (DEVICE_IMPL_VULKAN)
  {
    const char **enabledExtensionNames = NULL;
    // Outside contributions (see RIVkDeviceRequirements) are merged once the
    // engine's own extensions and feature chain are settled, and are dropped
    // wholesale if vkCreateDevice then refuses them.
    size_t plainExtensionCount = 0;
    bool foreignRequirementsMerged = false;
    bool *requirementMerged = NULL;
    struct RIVkFeatureChainSnapshot *plainFeatureChain = NULL;
    struct RIVkFeatureChainSnapshot *contributorFeatureChain = NULL;

    uint32_t extensionNum = 0;
    vkEnumerateDeviceExtensionProperties(physicalAdapter->vk.physicalDevice,
                                         NULL, &extensionNum, NULL);
    VkExtensionProperties *extensionProperties =
        (VkExtensionProperties *)malloc(extensionNum *
                                        sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(physicalAdapter->vk.physicalDevice,
                                         NULL, &extensionNum,
                                         extensionProperties);

    const bool hasAccelStructExt = __VK_SupportExtension(
        extensionProperties, extensionNum,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    const bool hasRayTracingPipelineExt = __VK_SupportExtension(
        extensionProperties, extensionNum,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    const bool hasRayQueryExt = __VK_SupportExtension(
        extensionProperties, extensionNum,
        VK_KHR_RAY_QUERY_EXTENSION_NAME);
    const bool hasDeferredHostOpsExt = __VK_SupportExtension(
        extensionProperties, extensionNum,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    const bool hasShaderFloatControlsExt = __VK_SupportExtension(
        extensionProperties, extensionNum,
        VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);

    for (size_t i = 0; i < extensionNum; i++) {
      RI_Info("Graphics", "VK Extension %s - %u", extensionProperties[i].extensionName,
               extensionProperties[i].specVersion);
    }

    uint32_t familyNum = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(
        init->physicalAdapter->vk.physicalDevice, &familyNum, NULL);

    VkQueueFamilyProperties *queueFamilyProps =
        (VkQueueFamilyProperties *)malloc(
            (familyNum * sizeof(VkQueueFamilyProperties)));
    vkGetPhysicalDeviceQueueFamilyProperties(
        init->physicalAdapter->vk.physicalDevice, &familyNum, queueFamilyProps);

    VkDeviceQueueCreateInfo deviceQueueCreateInfo[8] = {0};
    VkDeviceCreateInfo deviceCreateInfo = {
        VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceCreateInfo.pQueueCreateInfos = deviceQueueCreateInfo;
    const float priorities[] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f};

    {
      static const struct {
        VkQueueFlags bit;
        const char *name;
      } kQueueFlagNames[] = {
          {VK_QUEUE_GRAPHICS_BIT, "VK_QUEUE_GRAPHICS_BIT"},
          {VK_QUEUE_COMPUTE_BIT, "VK_QUEUE_COMPUTE_BIT"},
          {VK_QUEUE_TRANSFER_BIT, "VK_QUEUE_TRANSFER_BIT"},
          {VK_QUEUE_SPARSE_BINDING_BIT, "VK_QUEUE_SPARSE_BINDING_BIT"},
          {VK_QUEUE_PROTECTED_BIT, "VK_QUEUE_PROTECTED_BIT"},
          {VK_QUEUE_VIDEO_DECODE_BIT_KHR, "VK_QUEUE_VIDEO_DECODE_BIT_KHR"},
          {VK_QUEUE_VIDEO_ENCODE_BIT_KHR, "VK_QUEUE_VIDEO_ENCODE_BIT_KHR"},
          {VK_QUEUE_OPTICAL_FLOW_BIT_NV, "VK_QUEUE_OPTICAL_FLOW_BIT_NV"},
      };
      for (size_t i = 0; i < familyNum; i++) {
        char names[512] = "";
        for (size_t f = 0; f < ARRAY_COUNT(kQueueFlagNames); f++) {
          if (!(queueFamilyProps[i].queueFlags & kQueueFlagNames[f].bit))
            continue;
          if (names[0])
            strncat(names, ",", sizeof(names) - strlen(names) - 1);
          strncat(names, kQueueFlagNames[f].name, sizeof(names) - strlen(names) - 1);
        }
        RI_Info("Graphics", "VK Queue - %u: %s", (unsigned)i, names);
      }
    }

    struct {
      uint32_t requiredBits;
      uint8_t queueType;
    } configureQueue[] = {
        {VK_QUEUE_GRAPHICS_BIT, RI_QUEUE_GRAPHICS},
        {VK_QUEUE_COMPUTE_BIT, RI_QUEUE_COMPUTE},
        {VK_QUEUE_TRANSFER_BIT, RI_QUEUE_COPY},
    };
    for (uint32_t configureIdx = 0; configureIdx < ARRAY_COUNT(configureQueue);
         configureIdx++) {
      // bool found = false;
      const uint32_t requiredBits = configureQueue[configureIdx].requiredBits;

      uint32_t minQueueFlag = UINT32_MAX;
      uint32_t bestQueueFamilyIdx = 0;
      for (size_t familyIdx = 0; familyIdx < familyNum; familyIdx++) {
        // for the graphics queue we select the first avaliable
        if (configureQueue[configureIdx].queueType == RI_QUEUE_GRAPHICS &&
            (configureQueue[configureIdx].requiredBits &
             queueFamilyProps[familyIdx].queueFlags) > 0) {
          bestQueueFamilyIdx = (uint32_t)(familyIdx);
          break;
        }
        VkDeviceQueueCreateInfo *createInfo = __VK_findQueueCreateInfo(
            deviceQueueCreateInfo, deviceCreateInfo.queueCreateInfoCount,
            (uint32_t)(familyIdx));
        if (queueFamilyProps[familyIdx].queueCount == 0) {
          continue;
        }

        const uint32_t matchingQueueFlags =
            (queueFamilyProps[familyIdx].queueFlags & requiredBits);
        // Example: Required flag is VK_QUEUE_TRANSFER_BIT and the queue family
        // has only VK_QUEUE_TRANSFER_BIT set
        if (matchingQueueFlags &&
            ((queueFamilyProps[familyIdx].queueFlags & ~requiredBits) == 0) &&
            (queueFamilyProps[familyIdx].queueCount -
             (createInfo ? createInfo->queueCount : 0)) > 0) {
          bestQueueFamilyIdx = (uint32_t)(familyIdx);
          break;
        }

        // Queue family 1 has VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT
        // Queue family 2 has VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT |
        // VK_QUEUE_SPARSE_BINDING_BIT Since 1 has less flags, we choose queue
        // family 1
        if (matchingQueueFlags && ((queueFamilyProps[familyIdx].queueFlags -
                                    matchingQueueFlags) < minQueueFlag)) {
          bestQueueFamilyIdx = (uint32_t)(familyIdx);
          minQueueFlag =
              (queueFamilyProps[familyIdx].queueFlags - matchingQueueFlags);
        }
      }

      VkDeviceQueueCreateInfo *createInfo = __VK_findQueueCreateInfo(
          deviceQueueCreateInfo, deviceCreateInfo.queueCreateInfoCount,
          bestQueueFamilyIdx);
      if (createInfo == NULL)
        createInfo =
            &deviceQueueCreateInfo[deviceCreateInfo.queueCreateInfoCount++];
      createInfo->queueFamilyIndex = bestQueueFamilyIdx;
      createInfo->pQueuePriorities = priorities;
      createInfo->sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;

      struct RIQueue *queue =
          &device->queues[configureQueue[configureIdx].queueType];
      if (createInfo->queueCount >=
          queueFamilyProps[createInfo->queueFamilyIndex].queueCount) {
        struct RIQueue *dupQueue = NULL;
        minQueueFlag = UINT32_MAX;
        for (size_t i = 0; i < ARRAY_COUNT(device->queues); i++) {
          const uint32_t matchingQueueFlags =
              (device->queues[i].vk.queueFlags & requiredBits);
          if (matchingQueueFlags &&
              ((device->queues[i].vk.queueFlags & ~requiredBits) == 0)) {
            dupQueue = &device->queues[i];
            break;
          }

          if (matchingQueueFlags && ((device->queues[i].vk.queueFlags -
                                      matchingQueueFlags) < minQueueFlag)) {
            minQueueFlag =
                (device->queues[i].vk.queueFlags - matchingQueueFlags);
            dupQueue = &device->queues[i];
          }
        }
        if (dupQueue) {
          device->queues[configureQueue[configureIdx].queueType] = *dupQueue;
        }
      } else {
        queue->vk.queueFlags =
            queueFamilyProps[createInfo->queueFamilyIndex].queueFlags;
        queue->vk.slotIdx = createInfo->queueCount++;
        queue->vk.queueFamilyIdx = createInfo->queueFamilyIndex;
      }
    }

    // for( uint32_t initIdx = 0; initIdx < ARRAY_COUNT( configureQueue );
    // initIdx++ ) { 	VkDeviceQueueCreateInfo *selectedQueue = NULL; 	bool
    // found =
    // false; 	uint32_t minQueueFlag = UINT32_MAX; 	const uint32_t
    // requiredFlags = configureQueue[initIdx].requiredBits; 	for( size_t
    // familyIdx = 0; familyIdx < familyNum; familyIdx++ ) { 		uint32_t
    // avaliableQueues = 0; 		size_t createQueueIdx = 0;
    // for( ; createQueueIdx < ARRAY_COUNT( deviceQueueCreateInfo );
    // createQueueIdx++ ) { 			const bool foundQueueFamily =
    // deviceQueueCreateInfo[createQueueIdx].queueFamilyIndex == familyIdx;
    // const bool isQueueEmpty
    //=(deviceQueueCreateInfo[createQueueIdx].queueCount == 0);
    // if( foundQueueFamily || isQueueEmpty) {
    // selectedQueue = &deviceQueueCreateInfo[createQueueIdx];
    // if(isQueueEmpty) {
    // deviceCreateInfo.queueCreateInfoCount = Q_MAX(
    // deviceCreateInfo.queueCreateInfoCount, createQueueIdx + 1);
    //					selectedQueue->pQueuePriorities =
    // priorities; 					selectedQueue->sType =
    // VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    //				}
    //				selectedQueue->queueFamilyIndex = familyIdx;
    //				avaliableQueues =
    // queueFamilyProps[familyIdx].queueCount - selectedQueue->queueCount;
    // break;
    //			}
    //		}

    //		// for the graphics queue we select the first avaliable
    //		if( configureQueue[initIdx].queueType == RI_QUEUE_GRAPHICS && (
    // configureQueue[initIdx].requiredBits &
    // queueFamilyProps[familyIdx].queueFlags ) > 0 ) {
    // found = true; 			break;
    //		}

    //		assert( createQueueIdx < ARRAY_COUNT( deviceQueueCreateInfo ) );
    //		if( avaliableQueues == 0 ) {
    //			continue; // skip queue family there is no more
    // avaliable
    //		}
    //		const uint32_t matchingQueueFlags = (
    // queueFamilyProps[familyIdx].queueFlags & requiredFlags );

    //		// Example: Required flag is VK_QUEUE_TRANSFER_BIT and the queue
    // family has only VK_QUEUE_TRANSFER_BIT set 		if(
    // matchingQueueFlags && ( ( queueFamilyProps[familyIdx].queueFlags &
    // ~requiredFlags ) == 0 ) && avaliableQueues > 0 ) {
    // found = true; 			break;
    //		}

    //		// Queue family 1 has VK_QUEUE_TRANSFER_BIT |
    // VK_QUEUE_COMPUTE_BIT
    //		// Queue family 2 has VK_QUEUE_TRANSFER_BIT |
    // VK_QUEUE_COMPUTE_BIT | VK_QUEUE_SPARSE_BINDING_BIT
    //		// Since 1 has less flags, we choose queue family 1
    //		if( matchingQueueFlags && ( (
    // queueFamilyProps[familyIdx].queueFlags - matchingQueueFlags ) <
    // minQueueFlag ) ) { 			found = true;
    // minQueueFlag = ( queueFamilyProps[familyIdx].queueFlags -
    // matchingQueueFlags );
    //		}
    //	}

    //	if( found ) {
    //		struct RIQueue *queue =
    //&device->queues[configureQueue[initIdx].queueType];
    // queue->vk.queueFlags =
    // queueFamilyProps[selectedQueue->queueFamilyIndex].queueFlags;
    //		queue->vk.slotIdx = selectedQueue->queueCount++;
    //		queue->vk.queueFamilyIdx = selectedQueue->queueFamilyIndex;
    //	} else {
    //		struct RIQueue *dupQueue = NULL;
    //		minQueueFlag = UINT32_MAX;
    //		for( size_t i = 0; i < ARRAY_COUNT( device->queues ); i++ ) {
    //			const uint32_t matchingQueueFlags = (
    // device->queues[i].vk.queueFlags & requiredFlags ); if( matchingQueueFlags
    //&& ( ( device->queues[i].vk.queueFlags & ~requiredFlags ) == 0 ) ) {
    //				dupQueue = &device->queues[i];
    //				break;
    //			}

    //			if( matchingQueueFlags && ( (
    // device->queues[i].vk.queueFlags - matchingQueueFlags ) < minQueueFlag ) )
    //{ 				found = true;
    // minQueueFlag = ( device->queues[i].vk.queueFlags - matchingQueueFlags );
    // dupQueue = &device->queues[i];
    //			}
    //		}
    //		if( dupQueue ) {
    //			device->queues[configureQueue[initIdx].queueType] =
    //*dupQueue;
    //		}
    //	}
    //}

    for (size_t idx = 0; idx < ARRAY_COUNT(DefaultDeviceExtension); idx++) {
      if (__VK_SupportExtension(extensionProperties, extensionNum,
                                DefaultDeviceExtension[idx])) {
        RI_Info("Graphics", "Enabled Extension: %s", DefaultDeviceExtension[idx]);
        arrpush(enabledExtensionNames, DefaultDeviceExtension[idx]);
      }
    }
    if (init->requestRayTracing) {
      for (size_t idx = 0; idx < ARRAY_COUNT(RayTracingDeviceExtension); idx++) {
        if (__VK_SupportExtension(extensionProperties, extensionNum,
                                  RayTracingDeviceExtension[idx])) {
          RI_Info("Graphics", "Enabled Extension: %s", RayTracingDeviceExtension[idx]);
          arrpush(enabledExtensionNames, RayTracingDeviceExtension[idx]);
        }
      }
    } else {
      RI_Info("Graphics", "Ray tracing extensions skipped: raster capability mode");
    }

    VkPhysicalDeviceFeatures2 features = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};

    VkPhysicalDeviceVulkan11Features features11 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    R_VK_ADD_STRUCT(&features, &features11);

    VkPhysicalDeviceVulkan12Features features12 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    R_VK_ADD_STRUCT(&features, &features12);

    // See EnumerateRIAdapters: a pre-1.3 device takes what RI needs from 1.3
    // (synchronization2, dynamic rendering) through the original extensions.
    static const char *const Pre13DeviceExtension[] = {
        VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
        VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
        VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME,
        VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_4_EXTENSION_NAME,
    };
    const bool deviceIs13 = physicalAdapter->vk.apiVersion >= VK_API_VERSION_1_3;
    if (!deviceIs13) {
      for (size_t idx = 0; idx < ARRAY_COUNT(Pre13DeviceExtension); idx++) {
        if (__VK_SupportExtension(extensionProperties, extensionNum,
                                  Pre13DeviceExtension[idx])) {
          RI_Info("Graphics", "Enabled Extension: %s", Pre13DeviceExtension[idx]);
          arrpush(enabledExtensionNames, Pre13DeviceExtension[idx]);
        }
      }
    }
    // A layered implementation must have its portability extension enabled
    // (VUID-VkDeviceCreateInfo-pProperties-04451).
    if (__VK_SupportExtension(extensionProperties, extensionNum, "VK_KHR_portability_subset"))
      arrpush(enabledExtensionNames, "VK_KHR_portability_subset");

    VkPhysicalDeviceVulkan13Features features13 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceSynchronization2Features sync2Features = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    VkPhysicalDeviceDynamicRenderingFeatures dynamicRenderingFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    if (deviceIs13) {
      R_VK_ADD_STRUCT(&features, &features13);
    } else {
      if (__VK_isExtensionNamesSupported(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
                                         enabledExtensionNames, arrlen(enabledExtensionNames)))
        R_VK_ADD_STRUCT(&features, &sync2Features);
      if (__VK_isExtensionNamesSupported(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
                                         enabledExtensionNames, arrlen(enabledExtensionNames)))
        R_VK_ADD_STRUCT(&features, &dynamicRenderingFeatures);
    }

    VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5Features = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &maintenance5Features);
      device->vk.maintenance5Features = true;
    }

    // VkPhysicalDeviceFragmentShadingRateFeaturesKHR shadingRateFeatures = {
    // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR };
    // if( __VK_isExtensionSupported(
    // VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME, , extensionProperties,
    // extensionNum ) ) {
    //	APPEND_EXT( shadingRateFeatures );
    // }

    VkPhysicalDevicePresentIdFeaturesKHR presentIdFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_PRESENT_ID_EXTENSION_NAME, enabledExtensionNames,
            arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &presentIdFeatures);
    }

    VkPhysicalDeviceCoherentMemoryFeaturesAMD amdCoherentMemoryFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};
    const bool amdCoherentMemoryExtensionEnabled =
        __VK_isExtensionNamesSupported(
            VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames));
    if (amdCoherentMemoryExtensionEnabled) {
      R_VK_ADD_STRUCT(&features, &amdCoherentMemoryFeatures);
    }

    VkPhysicalDevicePresentWaitFeaturesKHR presentWaitFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_PRESENT_WAIT_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &presentWaitFeatures);
    }

    VkPhysicalDeviceLineRasterizationFeaturesKHR lineRasterizationFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_LINE_RASTERIZATION_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &lineRasterizationFeatures);
    }

    // VkPhysicalDeviceMeshShaderFeaturesEXT meshShaderFeatures = {
    // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT }; if(
    // IsExtensionSupported( VK_EXT_MESH_SHADER_EXTENSION_NAME,
    // desiredDeviceExts ) ) { 	APPEND_EXT( meshShaderFeatures );
    // }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures =
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &accelerationStructureFeatures);
    }

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracingPipelineFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &rayTracingPipelineFeatures);
    }

    VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_RAY_QUERY_EXTENSION_NAME, enabledExtensionNames,
            arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &rayQueryFeatures);
    }

    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR
        fragmentBarycentricFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    if (__VK_isExtensionNamesSupported(
            VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames))) {
      R_VK_ADD_STRUCT(&features, &fragmentBarycentricFeatures);
    }

    // NRD's REBLUR SPIR-V declares ComputeDerivativeGroupQuadsKHR, so without
    // self the first denoiser dispatch fails in vkCreateShaderModule. The NV
    // struct is an alias of the KHR one, so a single node covers whichever
    // extension name survived the filter above.
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR
        computeShaderDerivativesFeatures = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    const bool computeShaderDerivativesExtensionEnabled =
        __VK_isExtensionNamesSupported(
            VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames)) ||
        __VK_isExtensionNamesSupported(
            VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames));
    if (computeShaderDerivativesExtensionEnabled) {
      R_VK_ADD_STRUCT(&features, &computeShaderDerivativesFeatures);
    }

    // VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR
    // rayTracingMaintenanceFeatures =
    // {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR};
    // if (IsExtensionSupported(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(rayTracingMaintenanceFeatures);
    // }

    // VkPhysicalDeviceOpacityMicromapFeaturesEXT micromapFeatures =
    // {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT}; if
    // (IsExtensionSupported(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(micromapFeatures);
    // }

    // VkPhysicalDeviceShaderAtomicFloatFeaturesEXT shaderAtomicFloatFeatures =
    // {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT}; if
    // (IsExtensionSupported(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(shaderAtomicFloatFeatures);
    // }

    // VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT shaderAtomicFloat2Features
    // = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT};
    // if (IsExtensionSupported(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(shaderAtomicFloat2Features);
    // }

    // VkPhysicalDeviceMemoryPriorityFeaturesEXT memoryPriorityFeatures =
    // {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT}; if
    // (IsExtensionSupported(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(memoryPriorityFeatures);
    // }

    // VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT slicedViewFeatures =
    // {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
    // if (IsExtensionSupported(VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(slicedViewFeatures);
    // }

    // VkPhysicalDeviceCustomBorderColorFeaturesEXT borderColorFeatures =
    // {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT}; if
    // (IsExtensionSupported(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
    // desiredDeviceExts)) {
    //     APPEND_EXT(borderColorFeatures);
    // }

    vkGetPhysicalDeviceFeatures2(physicalAdapter->vk.physicalDevice, &features);

    // Nothing is re-derived from the feature structs here: what self device
    // actually enables is published after vkCreateDevice below, and the
    // adapter's backend-neutral capability bits were set during enumeration.

    // Outside contributions (see RIVkDeviceRequirements). A contributor names the
    // device extensions it needs; it is accepted only when the adapter advertises
    // all of them. Every feature the adapter supports in the engine-owned
    // structures above is enabled regardless, so most contributors need no
    // feature callback. One that has a `mergeFeatureChain` patches the chain
    // itself, and RI validates what comes back. A refused contributor never
    // fails device creation.
    plainExtensionCount = arrlen(enabledExtensionNames);

    // Feature structures for extensions the engine never enables itself but a
    // contributor may (a host asking for VK_EXT_mutable_descriptor_type). If the
    // chain already holds an engine-owned node for it, the contributor patches
    // that in place instead of appending a structure of its own, which the
    // validation rightly refuses. Spliced in only once a contributor has
    // enabled the extension, and dropped again when the chain is restored.
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mutableDescriptorFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT};
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT supportedMutableDescriptorFeatures =
        mutableDescriptorFeatures;
    bool mutableDescriptorFeaturesChained = false;

    const struct RIVkFeatureNode featureNodes[] = {
        RI_VK_FEATURE_NODE(features),
        RI_VK_FEATURE_NODE(features11),
        RI_VK_FEATURE_NODE(features12),
        RI_VK_FEATURE_NODE(features13),
        RI_VK_FEATURE_NODE(sync2Features),
        RI_VK_FEATURE_NODE(dynamicRenderingFeatures),
        RI_VK_FEATURE_NODE(maintenance5Features),
        RI_VK_FEATURE_NODE(presentIdFeatures),
        RI_VK_FEATURE_NODE(amdCoherentMemoryFeatures),
        RI_VK_FEATURE_NODE(presentWaitFeatures),
        RI_VK_FEATURE_NODE(lineRasterizationFeatures),
        RI_VK_FEATURE_NODE(accelerationStructureFeatures),
        RI_VK_FEATURE_NODE(rayTracingPipelineFeatures),
        RI_VK_FEATURE_NODE(rayQueryFeatures),
        RI_VK_FEATURE_NODE(fragmentBarycentricFeatures),
        RI_VK_FEATURE_NODE(computeShaderDerivativesFeatures),
        RI_VK_FEATURE_NODE(mutableDescriptorFeatures),
    };
    const size_t featureNodeCount = sizeof(featureNodes) / sizeof(featureNodes[0]);
    // What goes to vkCreateDevice; a contributor may hand back another head.
    void *deviceFeatureChain = &features;
    bool featureChainMerged = false;

    if (init->optionalRequirementCount > 0)
      requirementMerged = (bool *)calloc(init->optionalRequirementCount, sizeof(bool));
    for (size_t i = 0; i < init->optionalRequirementCount; i++) {
      const struct RIVkDeviceRequirements *req = &init->optionalRequirements[i];
      const char *debugName = req->debugName ? req->debugName : "device requirement";
      if (req->extensionCount && !req->extensionNames) {
        const char *reason = "required device extension list is missing";
        RI_Info("Graphics", "%s: %s", debugName, reason);
        if (req->onRejected)
          req->onRejected(req->userData, reason);
        continue;
      }
      const char *missing = NULL;
      for (uint32_t e = 0; e < req->extensionCount && !missing; e++) {
        if (!req->extensionNames[e])
          missing = "<null>";
        else if (!__VK_SupportExtension(extensionProperties, extensionNum, req->extensionNames[e]))
          missing = req->extensionNames[e];
      }
      if (missing) {
        char reason[256];
        snprintf(reason, sizeof(reason), "device extension %s is unsupported", missing);
        RI_Info("Graphics", "%s: %s", debugName, reason);
        if (req->onRejected)
          req->onRejected(req->userData, reason);
        continue;
      }
      const size_t extensionCountBefore = arrlen(enabledExtensionNames);
      for (uint32_t e = 0; e < req->extensionCount; e++) {
        if (!__VK_isExtensionNamesSupported(req->extensionNames[e], enabledExtensionNames,
                                            arrlen(enabledExtensionNames)))
          arrpush(enabledExtensionNames, req->extensionNames[e]);
      }

      if (req->mergeFeatureChain) {
        // Past the snapshot the chain may be mutated, so a failure unwinds by
        // restoring it: a declined contributor may leave the chain
        // half-patched.
        const char *declineReason = NULL;
        bool chainSnapshotted = false;
        const bool mutableWasChained = mutableDescriptorFeaturesChained;
        // The chain as the adapter reported it, before any contributor mutates
        // it: both the reference for "is this bit supported" and what a plain
        // device is rebuilt from.
        if (!plainFeatureChain) {
          plainFeatureChain =
              (struct RIVkFeatureChainSnapshot *)malloc(sizeof(*plainFeatureChain));
          if (plainFeatureChain && !__VK_SnapshotFeatureChain(plainFeatureChain, &features,
                                                              featureNodes, featureNodeCount)) {
            free(plainFeatureChain);
            plainFeatureChain = NULL;
          }
        }
        if (!contributorFeatureChain)
          contributorFeatureChain =
              (struct RIVkFeatureChainSnapshot *)malloc(sizeof(*contributorFeatureChain));
        if (!plainFeatureChain || !contributorFeatureChain ||
            !__VK_SnapshotFeatureChain(contributorFeatureChain, deviceFeatureChain, featureNodes,
                                       featureNodeCount)) {
          declineReason = "engine feature chain could not be captured";
        } else {
          chainSnapshotted = true;
          if (!mutableDescriptorFeaturesChained &&
              __VK_isExtensionNamesSupported(VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME,
                                             enabledExtensionNames,
                                             arrlen(enabledExtensionNames))) {
            VkPhysicalDeviceFeatures2 supportQuery = {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            supportedMutableDescriptorFeatures.pNext = NULL;
            supportQuery.pNext = &supportedMutableDescriptorFeatures;
            vkGetPhysicalDeviceFeatures2(physicalAdapter->vk.physicalDevice, &supportQuery);
            supportedMutableDescriptorFeatures.pNext = NULL;
            // Requested bits start clear; the contributor sets what it needs.
            mutableDescriptorFeatures.mutableDescriptorType = VK_FALSE;
            R_VK_ADD_STRUCT(&features, &mutableDescriptorFeatures);
            mutableDescriptorFeaturesChained = true;
          }

          // Capture the exact engine-owned nodes before the contributor sees
          // the chain. A contributor's node must not be accepted just because
          // it uses a known sType.
          const VkBaseOutStructure *engineFeatureNodes[RI_VK_FEATURE_NODE_MAX + 1] = {0};
          size_t engineFeatureNodeCount = 0;
          for (const VkBaseOutStructure *node = (const VkBaseOutStructure *)deviceFeatureChain;
               node && engineFeatureNodeCount <
                           sizeof(engineFeatureNodes) / sizeof(engineFeatureNodes[0]);
               node = node->pNext)
            engineFeatureNodes[engineFeatureNodeCount++] = node;

          void *foreignFeatureChain = deviceFeatureChain;
          if (!req->mergeFeatureChain(req->userData, &foreignFeatureChain)) {
            declineReason = "required device feature query failed";
          } else if (!foreignFeatureChain) {
            declineReason = "required device feature query returned no chain";
          } else if (!__VK_ValidateForeignFeatureChain(foreignFeatureChain, engineFeatureNodes,
                                                       engineFeatureNodeCount, &declineReason)) {
            if (!declineReason)
              declineReason = "returned an invalid feature chain";
          } else if (!__VK_ForeignFeatureChainSupported(
                         foreignFeatureChain, plainFeatureChain,
                         (const VkBaseOutStructure *)&mutableDescriptorFeatures,
                         &supportedMutableDescriptorFeatures,
                         sizeof(supportedMutableDescriptorFeatures), debugName)) {
            declineReason = "required device feature unsupported";
          } else {
            deviceFeatureChain = foreignFeatureChain;
          }
        }
        if (declineReason) {
          if (chainSnapshotted) {
            __VK_RestoreFeatureChain(contributorFeatureChain);
            mutableDescriptorFeaturesChained = mutableWasChained;
          }
          arrsetlen(enabledExtensionNames, extensionCountBefore);
          RI_Info("Graphics", "%s: %s", debugName, declineReason);
          if (req->onRejected)
            req->onRejected(req->userData, declineReason);
          continue;
        }
        featureChainMerged = true;
        requirementMerged[i] = true;
        RI_Info("Graphics", "%s: device extensions and feature requirements accepted", debugName);
        continue;
      }

      requirementMerged[i] = true;
      RI_Info("Graphics", "%s: device extension requirements accepted", debugName);
    }
    foreignRequirementsMerged =
        featureChainMerged || arrlen(enabledExtensionNames) > (ptrdiff_t)plainExtensionCount;

    // Declared up front so the scalar-block-layout `goto vk_done` below
    // doesn't skip an initialization (MSVC C2362). Reused by both the
    // vkCreateDevice and vmaCreateAllocator calls further down.
    VkResult result = VK_SUCCESS;

    // Scalar block layout is load-bearing: the Slang structs in
    // SceneTypes.slang are compiled with -fvk-use-scalar-layout and the host
    // C++ packing matches that layout (no _pad fields). Without self feature,
    // SSBO/UBO reads land at the wrong offsets and validation layers emit
    // VUID-...-Layout errors.
    // Every RI barrier and submit goes through synchronization2.
    if (!(deviceIs13 ? features13.synchronization2 : sync2Features.synchronization2)) {
      RI_Info("Graphics", "ERROR: Vulkan device has no synchronization2 (needs Vulkan 1.3 "
               "or VK_KHR_synchronization2)");
      riResult = RI_FAIL;
      goto vk_done;
    }
    if (!features12.scalarBlockLayout) {
      RI_Info("Graphics", "ERROR: Vulkan device does not advertise scalarBlockLayout — "
               "required by SceneTypes.slang scalar layout");
      riResult = RI_FAIL;
      goto vk_done;
    }

    deviceCreateInfo.pNext = deviceFeatureChain;
    deviceCreateInfo.pQueueCreateInfos = deviceQueueCreateInfo;
    deviceCreateInfo.enabledExtensionCount =
        (uint32_t)arrlen(enabledExtensionNames);
    deviceCreateInfo.ppEnabledExtensionNames = enabledExtensionNames;

    result = vkCreateDevice(physicalAdapter->vk.physicalDevice,
                            &deviceCreateInfo, NULL, &device->vk.device);
    if (!VK_WrapResult(result) && foreignRequirementsMerged) {
      // The adapter advertised everything the contributors asked for, yet the
      // driver still refused. Drop every contribution and retry plain: a
      // contributed feature is never worth failing device creation over.
      char reason[128];
      snprintf(reason, sizeof(reason),
               "device creation with contributed requirements failed (%d); "
               "fell back to plain device",
               (int)result);
      for (size_t i = 0; i < init->optionalRequirementCount; i++) {
        if (!requirementMerged[i])
          continue;
        const struct RIVkDeviceRequirements *dropped = &init->optionalRequirements[i];
        RI_Info("Graphics", "%s: %s",
                dropped->debugName ? dropped->debugName : "device requirement", reason);
        if (dropped->onRejected)
          dropped->onRejected(dropped->userData, reason);
        requirementMerged[i] = false;
      }
      arrsetlen(enabledExtensionNames, plainExtensionCount);
      foreignRequirementsMerged = false;
      // Unlink and unpatch whatever the contributors did to the feature chain.
      if (featureChainMerged)
        __VK_RestoreFeatureChain(plainFeatureChain);
      deviceFeatureChain = &features;
      deviceCreateInfo.pNext = &features;
      deviceCreateInfo.enabledExtensionCount =
          (uint32_t)arrlen(enabledExtensionNames);
      deviceCreateInfo.ppEnabledExtensionNames = enabledExtensionNames;
      result = vkCreateDevice(physicalAdapter->vk.physicalDevice,
                              &deviceCreateInfo, NULL, &device->vk.device);
    }
    if (!VK_WrapResult(result)) {
      riResult = RI_FAIL;
      goto vk_done;
    }
    // Publish logical capability state only after vkCreateDevice succeeds.
    // These flags describe the feature bits actually submitted to Vulkan,
    // rather than physical-adapter advertisements or a failed attempt.
    device->accelerationStructureEnabled =
        init->requestRayTracing &&
        accelerationStructureFeatures.accelerationStructure != VK_FALSE;
    device->rayTracingPipelineEnabled =
        init->requestRayTracing &&
        rayTracingPipelineFeatures.rayTracingPipeline != VK_FALSE;
    device->rayQueryEnabled =
        init->requestRayQuery && rayQueryFeatures.rayQuery != VK_FALSE;
    device->fragmentShaderBarycentricEnabled =
        __VK_isExtensionNamesSupported(
            VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames)) &&
        fragmentBarycentricFeatures.fragmentShaderBarycentric != VK_FALSE;
    device->computeShaderDerivativesEnabled =
        computeShaderDerivativesExtensionEnabled &&
        computeShaderDerivativesFeatures.computeDerivativeGroupQuads != VK_FALSE;
    device->shaderInt16Enabled = features.features.shaderInt16 != VK_FALSE;
    device->shaderFloat16Enabled = features12.shaderFloat16 != VK_FALSE;
    device->geometryShaderEnabled = features.features.geometryShader != VK_FALSE;
    device->occlusionQueryPreciseEnabled =
        features.features.occlusionQueryPrecise != VK_FALSE;
    device->rayTracingEnabled = device->accelerationStructureEnabled &&
                                device->rayTracingPipelineEnabled;
    device->vk.accelerationStructureExtensionEnabled =
        __VK_isExtensionNamesSupported(
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames));
    device->vk.rayTracingPipelineExtensionEnabled =
        __VK_isExtensionNamesSupported(
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames));
    device->vk.rayQueryExtensionEnabled = __VK_isExtensionNamesSupported(
        VK_KHR_RAY_QUERY_EXTENSION_NAME, enabledExtensionNames,
        arrlen(enabledExtensionNames));
    device->vk.deferredHostOperationsExtensionEnabled =
        __VK_isExtensionNamesSupported(
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames));
    device->vk.spirv14ExtensionEnabled = __VK_isExtensionNamesSupported(
        VK_KHR_SPIRV_1_4_EXTENSION_NAME, enabledExtensionNames,
        arrlen(enabledExtensionNames));
    device->vk.shaderFloatControlsExtensionEnabled =
        __VK_isExtensionNamesSupported(
            VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME,
            enabledExtensionNames, arrlen(enabledExtensionNames));
    device->vk.deviceCoherentMemoryEnabled =
        amdCoherentMemoryExtensionEnabled &&
        amdCoherentMemoryFeatures.deviceCoherentMemory != 0;
    RI_Info("Graphics", "Device coherent memory enabled: %u",
             (unsigned)device->vk.deviceCoherentMemoryEnabled);
    // Resolve the extension entry points RI calls on this device.
    ri_vk_load_device(device->vk.device);

    // Keep the list for hosts and libraries that adopt this device. The names
    // point into static tables or contributor-owned storage.
    device->vk.enabledExtensionCount = (uint32_t)arrlen(enabledExtensionNames);
    device->vk.enabledExtensionNames =
        (const char **)malloc(sizeof(const char *) * (device->vk.enabledExtensionCount + 1));
    memcpy((void *)device->vk.enabledExtensionNames, enabledExtensionNames,
           sizeof(const char *) * device->vk.enabledExtensionCount);

    // the request size
    for (size_t q = 0; q < ARRAY_COUNT(device->queues); q++) {
      // the queue
      if (device->queues[q].vk.queueFlags == 0)
        continue;
      vkGetDeviceQueue(device->vk.device, device->queues[q].vk.queueFamilyIdx,
                       device->queues[q].vk.slotIdx,
                       &device->queues[q].vk.queue);
    }

    {
      // VMA resolves everything else it needs through these two.
      VmaVulkanFunctions vulkanFunctions = {0};
      vulkanFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
      vulkanFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

      VmaAllocatorCreateInfo createInfo = {0};
      createInfo.physicalDevice = device->physicalAdapter.vk.physicalDevice;
      createInfo.device = device->vk.device;
      createInfo.instance = g_renderer.vk.instance;
      createInfo.pVulkanFunctions = &vulkanFunctions;
      createInfo.vulkanApiVersion = deviceIs13 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_2;

      if (device->physicalAdapter.isBufferDeviceAddressSupported) {
        createInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
      }

      if (device->vk.deviceCoherentMemoryEnabled) {
        createInfo.flags |= VMA_ALLOCATOR_CREATE_AMD_DEVICE_COHERENT_MEMORY_BIT;
      }

      result = vmaCreateAllocator(&createInfo, &device->vk.vmaAllocator);
      if (!VK_WrapResult(result)) {
        riResult = RI_FAIL;
        goto vk_done;
      }
    }

  vk_done:
    free(plainFeatureChain);
    free(contributorFeatureChain);
    free(requirementMerged);
    free(queueFamilyProps);
    free(extensionProperties);
    arrfree(enabledExtensionNames);
  }
#endif
  return riResult;
}

int InitRIRenderer(const struct RIBackendInit *init) {
  memset(&g_renderer, 0, sizeof(g_renderer));
#if (DEVICE_IMPL_MTL)
  if (init->api == RI_DEVICE_API_MTL) {
    // Set first: backend init code already asks RIIsTargetSelected. Every
    // failure path below memsets g_renderer, which resets it to UNKNOWN.
    g_renderer.api = RI_DEVICE_API_MTL;
    int rc = RIMTL_InitRenderer(&g_renderer, init);
    if (rc != RI_SUCCESS) {
      memset(&g_renderer, 0, sizeof(g_renderer));
      return rc;
    }
    return RI_SUCCESS;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (init->api == RI_DEVICE_API_D3D12) {
    g_renderer.api = RI_DEVICE_API_D3D12;
    int rc = RID3D12_InitRenderer(&g_renderer, init);
    if (rc != RI_SUCCESS) {
      memset(&g_renderer, 0, sizeof(g_renderer));
      return rc;
    }
    return RI_SUCCESS;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (init->api == RI_DEVICE_API_VK) {
    g_renderer.api = RI_DEVICE_API_VK;

    VkApplicationInfo appInfo = {0};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pNext = NULL;
    appInfo.pApplicationName = init->applicationName;
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "RI";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    g_renderer.vk.apiVersion = appInfo.apiVersion;

    // No extra validation features are enabled. GPU-assisted validation is left
    // off: its TLAS-instance check rejects valid BLAS device addresses
    // (VUID-12281), and it adds notable per-dispatch overhead.
    VkValidationFeaturesEXT validationFeatures = {
        VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    validationFeatures.enabledValidationFeatureCount = 0;
    validationFeatures.pEnabledValidationFeatures = NULL;

    // Chained into VkInstanceCreateInfo::pNext so the validation layer has
    // an INFO-severity-capable messenger during vkCreateInstance itself.
    // Without this, debug-printf output emitted during instance creation
    // (and the validation layer's own setup messages) is lost, and the
    // layer prints a hint warning that INFO logging is not enabled.
    VkDebugUtilsMessengerCreateInfoEXT instanceDebugCreateInfo = {
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    instanceDebugCreateInfo.pfnUserCallback = __VK_DebugUtilsMessenger;
    instanceDebugCreateInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    instanceDebugCreateInfo.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;

    VkInstanceCreateInfo instanceCreateInfo = {
        VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceCreateInfo.pApplicationInfo = &appInfo;
    const char *enabledLayerNames[8] = {0};
    const char **enabledExtensionNames = NULL;
    instanceCreateInfo.ppEnabledLayerNames = enabledLayerNames;
    instanceCreateInfo.enabledLayerCount = 0;
    instanceCreateInfo.ppEnabledExtensionNames = enabledExtensionNames;
    instanceCreateInfo.enabledExtensionCount = 0;

    VkLayerProperties *layerProperties = NULL;
    VkExtensionProperties *extProperties = NULL;
    uint32_t extensionNum = 0;
    {
      RI_Assert(1 <= ARRAY_COUNT(enabledLayerNames));
      uint32_t enumInstanceLayers = 0;
      vkEnumerateInstanceLayerProperties(&enumInstanceLayers, NULL);
      layerProperties = (VkLayerProperties *)malloc(enumInstanceLayers *
                                                    sizeof(VkLayerProperties));
      vkEnumerateInstanceLayerProperties(&enumInstanceLayers, layerProperties);
      for (size_t i = 0; i < enumInstanceLayers; i++) {
        bool useLayer = false;
        useLayer |= (init->vk.enableValidationLayer &&
                     strcmp(layerProperties[i].layerName,
                            "VK_LAYER_KHRONOS_validation") == 0);
        RI_Info("Graphics", "Instance Layer: %s(%d): %s", layerProperties[i].layerName,
                 layerProperties[i].specVersion,
                 useLayer ? "ENABLED" : "DISABLED");
        if (useLayer) {
          RI_Assert(instanceCreateInfo.enabledLayerCount <
                 ARRAY_COUNT(enabledLayerNames));
          enabledLayerNames[instanceCreateInfo.enabledLayerCount++] =
              layerProperties[i].layerName;
        }
      }
    }
    {
      vkEnumerateInstanceExtensionProperties(NULL, &extensionNum, NULL);
      extProperties = (VkExtensionProperties *)malloc(
          extensionNum * sizeof(VkExtensionProperties));
      vkEnumerateInstanceExtensionProperties(NULL, &extensionNum,
                                             extProperties);

      const bool supportSurfaceExtension = __VK_isExtensionSupported(
          VK_KHR_SURFACE_EXTENSION_NAME, extProperties, extensionNum);
      for (size_t i = 0; i < extensionNum; i++) {
        bool useExtension = false;

        if (supportSurfaceExtension) {
#ifdef VK_USE_PLATFORM_WIN32_KHR
          useExtension |= (strcmp(extProperties[i].extensionName,
                                  VK_KHR_WIN32_SURFACE_EXTENSION_NAME) == 0);
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
          useExtension |= (strcmp(extProperties[i].extensionName,
                                  VK_KHR_XLIB_SURFACE_EXTENSION_NAME) == 0);
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
          useExtension |= (strcmp(extProperties[i].extensionName,
                                  VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME) == 0);
#endif
        }
        useExtension |= (strcmp(extProperties[i].extensionName,
                                VK_KHR_SURFACE_EXTENSION_NAME) == 0);
        useExtension |=
            (strcmp(extProperties[i].extensionName,
                    VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0);
        useExtension |= (strcmp(extProperties[i].extensionName,
                                VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0);
        // Layered drivers (MoltenVK) are hidden from enumeration unless the
        // instance opts in to portability drivers.
        if (strcmp(extProperties[i].extensionName,
                   VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
          useExtension = true;
          instanceCreateInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        RI_Info("Graphics", "Instance Extensions: %s(%d): %s",
                 extProperties[i].extensionName, extProperties[i].specVersion,
                 useExtension ? "ENABLED" : "DISABLED");
        if (useExtension) {
          arrpush(enabledExtensionNames, extProperties[i].extensionName);
          instanceCreateInfo.enabledExtensionCount++;
        }
      }
    }

    // Instance prerequisites contributed from outside RI (see
    // RIVkInstanceRequirements). Each is judged on its own: one contributor
    // asking for something this instance cannot provide has no bearing on
    // another, because nothing is mutated until every check has passed.
    for (size_t reqIdx = 0; reqIdx < init->vk.optionalRequirementCount;
         reqIdx++) {
      const struct RIVkInstanceRequirements *req =
          &init->vk.optionalRequirements[reqIdx];
      const char *debugName =
          req->debugName ? req->debugName : "instance requirement";
#define decline(reason)                                                        \
  do {                                                                         \
    RI_Info("Graphics", "%s: %s", debugName, (reason));                        \
    if (req->onRejected)                                                       \
      req->onRejected(req->userData, (reason));                                \
  } while (0)

      if (req->extensionCount && !req->extensionNames) {
        decline("required instance extension list is missing");
        continue;
      }
      if (req->minInstanceApiVersion > appInfo.apiVersion) {
        char reason[128];
        snprintf(reason, sizeof(reason),
                 "required Vulkan API version %u exceeds requested %u",
                 req->minInstanceApiVersion, appInfo.apiVersion);
        decline(reason);
        continue;
      }

      bool instanceExtensionsSupported = true;
      for (uint32_t extensionIdx = 0; extensionIdx < req->extensionCount;
           extensionIdx++) {
        const char *requiredName = req->extensionNames[extensionIdx];
        if (!requiredName ||
            !__VK_isExtensionSupported(requiredName, extProperties,
                                        extensionNum)) {
          char reason[128];
          snprintf(reason, sizeof(reason),
                   "required instance extension unsupported: %s",
                   requiredName ? requiredName : "<null>");
          decline(reason);
          instanceExtensionsSupported = false;
          break;
        }
      }
      if (!instanceExtensionsSupported)
        continue;

      for (uint32_t extensionIdx = 0; extensionIdx < req->extensionCount;
           extensionIdx++) {
        const char *requiredName = req->extensionNames[extensionIdx];
        if (!__VK_isExtensionNamesSupported(requiredName,
                                            enabledExtensionNames,
                                            arrlen(enabledExtensionNames))) {
          arrpush(enabledExtensionNames, requiredName);
          instanceCreateInfo.enabledExtensionCount++;
          RI_Info("Graphics", "%s: enabled instance extension %s", debugName,
                   requiredName);
        }
      }
      RI_Info("Graphics", "%s: instance requirements accepted", debugName);
    }

#undef decline

    // stb_ds may relocate the extension array while the instance extensions
    // are being enumerated and while host requirements are merged.
    instanceCreateInfo.ppEnabledExtensionNames = enabledExtensionNames;
    if (init->vk.enableValidationLayer) {
      R_VK_ADD_STRUCT(&instanceCreateInfo, &validationFeatures);
      R_VK_ADD_STRUCT(&instanceCreateInfo, &instanceDebugCreateInfo);
    }

    VkResult result = vkCreateInstance(&instanceCreateInfo, NULL, &g_renderer.vk.instance);
    free(layerProperties);
    free(extProperties);
    arrfree(enabledExtensionNames);
    if (!VK_WrapResult(result)) {
      memset(&g_renderer, 0, sizeof(g_renderer));
      return RI_FAIL;
    }
    ri_vk_load_instance(g_renderer.vk.instance);
    g_renderer.validationActive = instanceCreateInfo.enabledLayerCount > 0;
    if (init->vk.enableValidationLayer && vkCreateDebugUtilsMessengerEXT) {
      VkDebugUtilsMessengerCreateInfoEXT createInfo = {
          VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
      createInfo.pUserData = &g_renderer;
      createInfo.pfnUserCallback = __VK_DebugUtilsMessenger;

      createInfo.messageSeverity =
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
      createInfo.messageSeverity |=
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;

      createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
      createInfo.messageType |= VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      vkCreateDebugUtilsMessengerEXT(g_renderer.vk.instance, &createInfo, NULL,
                                     &g_renderer.vk.debugMessageUtils);
    }
    return RI_SUCCESS;
  }
#endif
  return RI_FAIL;
}

// ---- Owned sampler --------------------------------------------------------
void ri_sampler_dispose(struct RISampler *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DisposeSampler(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_DisposeSampler(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.sampler)
      vkDestroySampler(device->vk.device, self->vk.sampler, NULL);
    self->vk.sampler = VK_NULL_HANDLE;
    return;
  }
#endif
}

// ---- RIDescriptor backend handle accessors --------------------------------
// Read the handle resolved into the inline vk union at build time.
#if (DEVICE_IMPL_VULKAN)
VkImageView ri_descriptor_vk_image_view(const struct RIDescriptor *self) { return self->vk.image.imageView; }
VkBuffer ri_descriptor_vk_buffer(const struct RIDescriptor *self) { return self->vk.buffer.buffer; }
VkSampler ri_descriptor_vk_sampler(const struct RIDescriptor *self) { return self->vk.image.sampler; }
VkAccelerationStructureKHR ri_descriptor_vk_accel(const struct RIDescriptor *self) {
  return self->vk.accelStructure;
}
VkImageLayout ri_descriptor_vk_layout(const struct RIDescriptor *self) { return self->vk.image.imageLayout; }
#endif

// ---- Idiomatic descriptor builders ----------------------------------------
// Each snapshots value data and resolves backend handles while the source
// object is available. D3D12 handles in the payload are borrowed only; the
// descriptor does not retain or release COM resources or allocator wrappers.
// Fold a resource's identity cookie with the binding parameters into the
// descriptor's cache key. A zero resource cookie (uncreated) stays zero so the
// descriptor reads as empty.
static inline hash_t ri_descriptor_cookie(hash_t resourceCookie, uint8_t type) {
  if (resourceCookie == 0)
    return 0;
  return hash_u64(resourceCookie, type);
}

static inline hash_t ri_buffer_descriptor_cookie(hash_t resourceCookie,
                                                 uint8_t type, uint64_t offset,
                                                 uint64_t range, uint32_t stride,
                                                 bool raw, bool structured) {
  if (resourceCookie == 0)
    return 0;
  hash_t h = hash_u64(hash_u64(hash_u64(resourceCookie, type), offset), range);
  h = hash_u64(h, stride);
  h = hash_u64(h, raw ? 1u : 0u);
  return hash_u64(h, structured ? 1u : 0u);
}

struct RIDescriptor ri_descriptor_uniform_buffer(struct RIDevice *device,
                                         struct RIBuffer *buffer,
                                         uint64_t offset, uint64_t range,
                                         uint32_t stride, bool raw,
                                         bool structured) {
  (void)device;
  struct RIDescriptor d = {0};
  d.type = RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  d.payload.buffer.resource = buffer;
  d.payload.buffer.offset = offset;
  d.payload.buffer.range = range;
  d.payload.buffer.stride = stride;
  d.payload.buffer.raw = (uint8_t)raw;
  d.payload.buffer.structured = (uint8_t)structured;
#if (DEVICE_IMPL_D3D12)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    d.payload.buffer.nativeResource = buffer ? buffer->d3d12.resource : NULL;
    d.payload.buffer.allocation = buffer ? buffer->d3d12.allocation : NULL;
    d.payload.buffer.size = buffer ? buffer->d3d12.requestedSize : 0;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    d.payload.buffer.mtlBuffer = buffer ? buffer->mtl.buffer.obj : NULL;
    d.payload.buffer.mtlGpuAddress = buffer ? buffer->mtl.gpuAddress : 0;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK))
    d.vk.buffer = (VkDescriptorBufferInfo){buffer ? buffer->vk.buffer : VK_NULL_HANDLE, offset, range};
#endif
  if (buffer && buffer->cookie)
    d.cookie =
        ri_buffer_descriptor_cookie(buffer->cookie, d.type, offset, range,
                                    stride, raw, structured);
  return d;
}

struct RIDescriptor ri_descriptor_storage_buffer(struct RIDevice *device,
                                         struct RIBuffer *buffer,
                                         uint64_t offset, uint64_t range,
                                         uint32_t stride, bool raw,
                                         bool structured) {
  (void)device;
  struct RIDescriptor d = {0};
  d.type = RI_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  d.payload.buffer.resource = buffer;
  d.payload.buffer.offset = offset;
  d.payload.buffer.range = range;
  d.payload.buffer.stride = stride;
  d.payload.buffer.raw = (uint8_t)raw;
  d.payload.buffer.structured = (uint8_t)structured;
#if (DEVICE_IMPL_D3D12)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    d.payload.buffer.nativeResource = buffer ? buffer->d3d12.resource : NULL;
    d.payload.buffer.allocation = buffer ? buffer->d3d12.allocation : NULL;
    d.payload.buffer.size = buffer ? buffer->d3d12.requestedSize : 0;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    d.payload.buffer.mtlBuffer = buffer ? buffer->mtl.buffer.obj : NULL;
    d.payload.buffer.mtlGpuAddress = buffer ? buffer->mtl.gpuAddress : 0;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK))
    d.vk.buffer = (VkDescriptorBufferInfo){buffer ? buffer->vk.buffer : VK_NULL_HANDLE, offset, range};
#endif
  if (buffer && buffer->cookie)
    d.cookie =
        ri_buffer_descriptor_cookie(buffer->cookie, d.type, offset, range,
                                    stride, raw, structured);
  return d;
}

struct RIDescriptor ri_descriptor_sampled_image(struct RIDevice *device,
                                        struct RITextureView *view,
                                        enum RIResourceState_e state) {
  (void)device;
  struct RIDescriptor d = {0};
  d.type = RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  d.payload.texture.resource = view ? view->resource : NULL;
  d.payload.texture.dimension = view ? view->dimension : 0;
  d.payload.texture.viewType = view ? view->viewType : 0;
  d.payload.texture.format = view ? view->format : 0;
  d.payload.texture.baseMip = view ? view->baseMip : 0;
  d.payload.texture.mipNum = view ? view->mipNum : 0;
  d.payload.texture.baseLayer = view ? view->baseLayer : 0;
  d.payload.texture.layerNum = view ? view->layerNum : 0;
#if (DEVICE_IMPL_D3D12)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // Copy the complete view snapshot. The native resource is borrowed; the
    // descriptor owns neither it nor the texture's D3D12MA allocation.
    d.payload.texture.nativeResource = view ? view->d3d12.resource : NULL;
    d.payload.texture.allocation = view ? view->d3d12.allocation : NULL;
    d.payload.texture.nativeFormat = view ? view->d3d12.format : 0;
  }
#endif
  d.payload.texture.state = state;
#if (DEVICE_IMPL_MTL)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_MTL))
    d.payload.texture.mtlTexture = view ? view->mtl.texture.obj : NULL;
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK))
    d.vk.image = (VkDescriptorImageInfo){VK_NULL_HANDLE, view ? view->vk.image : VK_NULL_HANDLE,
                  ri_vk_RIResourceStateToImageLayout(state)};
#endif
  if (view && view->cookie)
    d.cookie = hash_u64(hash_u64(view->cookie, d.type), (uint64_t)state);
  return d;
}

struct RIDescriptor ri_descriptor_storage_image(struct RIDevice *device,
                                        struct RITextureView *view) {
  (void)device;
  struct RIDescriptor d = {0};
  d.type = RI_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  d.payload.texture.resource = view ? view->resource : NULL;
  d.payload.texture.dimension = view ? view->dimension : 0;
  d.payload.texture.viewType = view ? view->viewType : 0;
  d.payload.texture.format = view ? view->format : 0;
  d.payload.texture.baseMip = view ? view->baseMip : 0;
  d.payload.texture.mipNum = view ? view->mipNum : 0;
  d.payload.texture.baseLayer = view ? view->baseLayer : 0;
  d.payload.texture.layerNum = view ? view->layerNum : 0;
#if (DEVICE_IMPL_D3D12)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    d.payload.texture.nativeResource = view ? view->d3d12.resource : NULL;
    d.payload.texture.allocation = view ? view->d3d12.allocation : NULL;
    d.payload.texture.nativeFormat = view ? view->d3d12.format : 0;
  }
#endif
  d.payload.texture.state = RI_RESOURCE_STATE_UNORDERED_ACCESS;
#if (DEVICE_IMPL_MTL)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_MTL))
    d.payload.texture.mtlTexture = view ? view->mtl.texture.obj : NULL;
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK))
    d.vk.image = (VkDescriptorImageInfo){VK_NULL_HANDLE, view ? view->vk.image : VK_NULL_HANDLE,
                  VK_IMAGE_LAYOUT_GENERAL};
#endif
  d.cookie = ri_descriptor_cookie(view ? view->cookie : 0, d.type);
  return d;
}

struct RIDescriptor ri_descriptor_acceleration_structure(struct RIDevice *device,
                                                 struct RIAccelStructure *as) {
  (void)device;
  struct RIDescriptor d = {0};
  d.type = RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE;
  d.payload.accel.gpuVA = as ? ri_accel_structure_get_device_address(as, device) : 0;
#if (DEVICE_IMPL_MTL)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_MTL))
    d.payload.accel.mtlAccel = as ? as->mtl.structure.obj : NULL;
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK))
    d.vk.accelStructure = as ? as->vk.handle : VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    d.payload.accel.nativeResource = as ? as->d3d12.resource : NULL;
    d.payload.accel.allocation = as ? as->d3d12.allocation : NULL;
  }
#endif
  d.cookie = ri_descriptor_cookie(as ? as->cookie : 0, d.type);
  return d;
}

struct RIDescriptor ri_descriptor_sampler(struct RIDevice *device,
                                   struct RISampler *sampler) {
  (void)device;
  struct RIDescriptor d = {0};
  d.type = RI_DESCRIPTOR_TYPE_SAMPLER;
  d.payload.sampler.wrapS = sampler ? sampler->wrapS : 0;
  d.payload.sampler.wrapT = sampler ? sampler->wrapT : 0;
  d.payload.sampler.wrapR = sampler ? sampler->wrapR : 0;
  d.payload.sampler.filter = sampler ? sampler->filter : 0;
#if (DEVICE_IMPL_D3D12)
  if ((!device || RIIsTargetSelected(RI_DEVICE_API_D3D12)) && sampler) {
    d.payload.sampler.d3d12Desc = sampler->d3d12.desc;
    d.payload.sampler.initialized = sampler->d3d12.initialized;
  }
#endif
#if (DEVICE_IMPL_MTL)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_MTL))
    d.payload.sampler.mtlSampler = sampler ? sampler->mtl.sampler.obj : NULL;
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK))
    d.vk.image.sampler = sampler ? sampler->vk.sampler : VK_NULL_HANDLE;
#endif
  d.cookie = ri_descriptor_cookie(sampler ? sampler->cookie : 0, d.type);
  return d;
}

void ri_texture_dispose(struct RITexture *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DisposeTexture(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_DisposeTexture(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.image && !self->vk.borrowed) {
      if (self->vk.allocation) {
        vmaDestroyImage(device->vk.vmaAllocator, self->vk.image, self->vk.allocation);
        self->vk.allocation = NULL;
      } else {
        vkDestroyImage(device->vk.device, self->vk.image, NULL);
      }
      self->vk.image = NULL;
    }
  }
#endif
}

void ri_texture_set_debug_object_name(struct RITexture *self, struct RIDevice *device, const char *name) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_SetTextureDebugName(device, self, name);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_SetTextureDebugName(device, self, name);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (vkSetDebugUtilsObjectNameEXT && self->vk.image && name) {
      VkDebugUtilsObjectNameInfoEXT nameInfo = {
          VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, NULL,
          VK_OBJECT_TYPE_IMAGE, (uint64_t)self->vk.image, name};
      VK_WrapResult(vkSetDebugUtilsObjectNameEXT(device->vk.device, &nameInfo));
    }
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

struct RITexture ri_texture_create(struct RIDevice *device,
                                   const struct RITextureDesc *desc,
                                   hash_t hash) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    struct RITexture tex = {0};
    if (RIMTL_CreateTexture(device, desc, &tex) != RI_SUCCESS)
      return (struct RITexture){0};
    tex.format = desc->format;
    tex.type = desc->type;
    tex.cookie = (hash ? hash : hash_random());
    return tex;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    struct RITexture tex = {0};
    if (RID3D12_CreateTexture(device, desc, &tex) != RI_SUCCESS)
      return (struct RITexture){0};
    tex.format = desc->format;
    tex.type = desc->type;
    tex.cookie = (hash ? hash : hash_random());
    return tex;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    uint32_t queueFamilies[RI_QUEUE_LEN] = {0};
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                 VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    if (desc->flags & RI_TEXTURE_FLAG_CUBE_COMPATIBLE)
      info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (desc->flags & RI_TEXTURE_FLAG_BLOCK_TEXEL_VIEW_COMPATIBLE)
      info.flags |= VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
    info.imageType = ri_vk_RITextureTypeToVKImageType(desc->type);
    info.format = RIFormatToVK(desc->format);
    info.extent = (VkExtent3D){desc->width, desc->height, desc->depth ? desc->depth : 1};
    info.mipLevels = desc->mipNum ? desc->mipNum : 1;
    info.arrayLayers = desc->layerNum ? desc->layerNum : 1;
    info.samples =
        (VkSampleCountFlagBits)(desc->sampleCount ? desc->sampleCount : 1);
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.pQueueFamilyIndices = queueFamilies;
    VK_ConfigureImageQueueFamilies(&info, device->queues, RI_QUEUE_LEN,
                                   queueFamilies, RI_QUEUE_LEN);
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    info.usage = ri_vk_RITextureUsageToVK(desc->usage);
    VmaAllocationCreateInfo memReqs = {0};
    memReqs.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    struct RITexture tex = {0};
    VK_WrapResult(vmaCreateImage(device->vk.vmaAllocator, &info, &memReqs,
                                 &tex.vk.image, &tex.vk.allocation, NULL));
    tex.type = desc->type;
    tex.format = desc->format;
    tex.cookie = (hash ? hash : hash_random());
    return tex;
  }
#endif
  RI_Assert(false, "unhandled backend");
  return (struct RITexture){0};
}

struct RITextureView ri_texture_view_create(struct RIDevice *device,
                                           const struct RITexture *tex,
                                           const struct RITextureViewDesc *desc,
                                           hash_t hash) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    struct RITextureView view = {0};
    if (!tex || RIMTL_CreateTextureView(device, tex, desc, &view) != RI_SUCCESS)
      return (struct RITextureView){0};
    view.resource = tex;
    view.dimension = tex->type;
    view.format = desc->format;
    view.viewType = desc->viewType;
    view.baseMip = desc->baseMip;
    view.mipNum = desc->mipNum;
    view.baseLayer = desc->baseLayer;
    view.layerNum = desc->layerNum;
    view.cookie = (hash ? hash : hash_random());
    return view;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    struct RITextureView view = {0};
    if (RID3D12_CreateTextureView(device, tex, desc, &view) != RI_SUCCESS)
      return (struct RITextureView){0};
    view.resource = tex;
    view.dimension = tex ? tex->type : 0;
    view.format = desc->format;
    view.viewType = desc->viewType;
    view.baseMip = desc->baseMip;
    view.mipNum = desc->mipNum;
    view.baseLayer = desc->baseLayer;
    view.layerNum = desc->layerNum;
    view.cookie = (hash ? hash : hash_random());
    return view;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    const struct RIFormatProps *props = GetRIFormatProps(desc->format);
    // A sampled (shader-resource) view of a depth/stencil image must select a
    // SINGLE aspect — Vulkan forbids sampling a combined DEPTH|STENCIL view. So
    // an SRV over a D32S8 image (e.g. the soft-particle scene-depth read) gets
    // the depth aspect only; attachment views keep the combined aspect (the
    // LuxEffect outline pass binds the depth view as a stencil attachment).
    const bool isShaderResourceView =
        desc->viewType < RI_VIEWTYPE_COLOR_ATTACHMENT;
    VkImageAspectFlags aspect;
    if (props->isDepth) {
      aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
      if (props->isStencil && !isShaderResourceView)
        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    } else {
      aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    }
    VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.image = tex->vk.image;
    ci.viewType = ri_vk_RITextureViewTypeToVK(desc->viewType);
    ci.format = RIFormatToVK(desc->format);
    ci.subresourceRange.aspectMask = aspect;
    ci.subresourceRange.baseMipLevel = desc->baseMip;
    ci.subresourceRange.levelCount =
        desc->mipNum ? desc->mipNum : VK_REMAINING_MIP_LEVELS;
    ci.subresourceRange.baseArrayLayer = desc->baseLayer;
    ci.subresourceRange.layerCount =
        desc->layerNum ? desc->layerNum : VK_REMAINING_ARRAY_LAYERS;
    struct RITextureView view = {0};
    VK_WrapResult(
        vkCreateImageView(device->vk.device, &ci, NULL, &view.vk.image));
    view.resource = tex;
    view.dimension = tex ? tex->type : 0;
    view.format = desc->format;
    view.viewType = desc->viewType;
    view.baseMip = desc->baseMip;
    view.mipNum = desc->mipNum;
    view.baseLayer = desc->baseLayer;
    view.layerNum = desc->layerNum;
    view.cookie = (hash ? hash : hash_random());
    return view;
  }
#endif
  RI_Assert(false, "unhandled backend");
  return (struct RITextureView){0};
}

void ri_texture_view_dispose(struct RITextureView *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DisposeTextureView(device, self);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    RID3D12_DisposeTextureView(device, self);
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.image && !self->vk.borrowed) {
      vkDestroyImageView(device->vk.device, self->vk.image, NULL);
      self->vk.image = VK_NULL_HANDLE;
    }
  }
#endif
  memset(self, 0, sizeof(*self));
}

void ri_pool_init(struct RIPool *self, struct RIDevice *device, struct RIQueue *queue) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_PoolInit(device, self, queue);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_PoolInit(device, self, queue);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VkCommandPoolCreateInfo cmdPoolCreateInfo = {
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdPoolCreateInfo.queueFamilyIndex = queue->vk.queueFamilyIdx;
    cmdPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_WrapResult(vkCreateCommandPool(device->vk.device, &cmdPoolCreateInfo,
                                      NULL, &self->vk.pool));
    self->vk.queue = queue->vk.queue;
    return;
  }
#endif
  RI_Assert(false);
}

void ri_pool_dispose(struct RIPool *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_PoolDispose(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_PoolDispose(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkDestroyCommandPool(device->vk.device, self->vk.pool, NULL);
    self->vk.pool = VK_NULL_HANDLE;
    return;
  }
#endif
  RI_Assert(false);
}

void ri_pool_reset(struct RIPool *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_PoolReset(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_PoolReset(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VK_WrapResult(vkResetCommandPool(device->vk.device, self->vk.pool, 0));
  }
#endif
}

void ri_cmd_init(struct RICmd *self, struct RIDevice *device, struct RIPool *pool) {
  self->barrierCapabilities.rayTracingPipelineEnabled =
      device->rayTracingPipelineEnabled;
  self->barrierCapabilities.accelerationStructureEnabled =
      device->accelerationStructureEnabled;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CmdInit(device, self, pool);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdInit(device, self, pool);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VkCommandBufferAllocateInfo command_allocate_info = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command_allocate_info.commandPool = pool->vk.pool;
    command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate_info.commandBufferCount = 1;
    VK_WrapResult(vkAllocateCommandBuffers(device->vk.device,
                                           &command_allocate_info, &self->vk.cmd));
    self->vk.pool = pool->vk.pool;
    return;
  }
#endif
}

void ri_cmd_begin(struct RICmd *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CmdBegin(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdBegin(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VkCommandBufferBeginInfo info = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_WrapResult(vkBeginCommandBuffer(self->vk.cmd, &info));
    return;
  }
#endif
}

void ri_cmd_end(struct RICmd *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CmdEnd(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdEnd(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  {
    VK_WrapResult(vkEndCommandBuffer(self->vk.cmd));
    return;
  }
#endif
}

void ri_command_ring_element_wait(struct RICommandRingElement *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Same aggregate-token scheme as D3D12, on the queue's MTLSharedEvent.
    struct mtlc_shared_event event =
        self->mtl.backingEvent ? *self->mtl.backingEvent : self->mtl.event;
    const uint64_t value = self->mtl.backingValue ? *self->mtl.backingValue : self->mtl.value;
    if (mtlc_shared_event_is_nil(event) || value == 0)
      return;
    while (mtlc_shared_event_signaled_value(event) < value)
      mtlc_shared_event_wait_until_signaled_value(event, value, 1000);
    self->mtl.value = 0;
    if (self->mtl.backingValue && *self->mtl.backingValue == value)
      *self->mtl.backingValue = 0;
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // The ring may expose persistent per-pool storage alongside the copied
    // element fields. Read the aggregate token once, so a reused element
    // covers every successful submit made through its pool before reset.
    ID3D12Fence *fence = self->d3d12.backingFence ? *self->d3d12.backingFence
                                                  : self->d3d12.fence;
    uint64_t value = self->d3d12.backingValue ? *self->d3d12.backingValue
                                              : self->d3d12.value;
    if (!fence || value == 0)
      return;
    if (ID3D12Fence_GetCompletedValue(fence) < value) {
      HANDLE ev = CreateEventEx(NULL, NULL, 0,
                                EVENT_MODIFY_STATE | SYNCHRONIZE);
      if (!ev)
        return;
      const bool armed =
          D3D12_WrapResult(ID3D12Fence_SetEventOnCompletion(fence, value, ev));
      if (armed)
        WaitForSingleObject(ev, INFINITE);
      CloseHandle(ev);
      if (!armed || ID3D12Fence_GetCompletedValue(fence) < value)
        return;
    }
    // The pool is reusable once its aggregate token completes.  Clear both
    // this view and the shared token so the next acquisition is unsubmitted.
    self->d3d12.value = 0;
    if (self->d3d12.backingValue && *self->d3d12.backingValue == value)
      *self->d3d12.backingValue = 0;
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.fence) {
      VK_WrapResult(vkWaitForFences(device->vk.device, 1, &self->vk.fence, VK_TRUE,
                                    UINT64_MAX));
    }
    return;
  }
#endif
  (void)device;
}

void ri_cmd_dispose(struct RICmd *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CmdDispose(device, self);
    self->barrierCapabilities = (struct RIBarrierCapabilities){0};
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdDispose(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.cmd && !self->vk.borrowed) {
      vkFreeCommandBuffers(device->vk.device, self->vk.pool, 1, &self->vk.cmd);
    }
    self->vk.cmd = VK_NULL_HANDLE;
    self->vk.pool = VK_NULL_HANDLE;
  }
#endif
  self->barrierCapabilities = (struct RIBarrierCapabilities){0};
}

void ShutdownRIRenderer(void) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ShutdownRenderer(&g_renderer);
    memset(&g_renderer, 0, sizeof(g_renderer));
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_ShutdownRenderer(&g_renderer);
    memset(&g_renderer, 0, sizeof(g_renderer));
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (g_renderer.vk.debugMessageUtils)
      vkDestroyDebugUtilsMessengerEXT(g_renderer.vk.instance,
                                      g_renderer.vk.debugMessageUtils, NULL);
    vkDestroyInstance(g_renderer.vk.instance, NULL);
    memset(&g_renderer, 0, sizeof(g_renderer));
    return;
  }
#endif
}

bool RIDeviceIsValid(const struct RIDevice *device) {
  if (!device)
    return false;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    return RIMTL_DeviceIsValid(device);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_DeviceIsValid(device);
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return device->vk.device != NULL;
#endif
  return false;
}

bool RIQueryMemoryStats(const struct RIDevice *device,
                        struct RIMemoryStats *out) {
  if (!device || !out)
    return false;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    return RIMTL_QueryMemoryStats(device, out);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_QueryMemoryStats(device, out);
#endif
  return false;
}

void RISealRetiredBuffers(struct RIDevice *device, uint64_t timelineValue) {
#if (DEVICE_IMPL_D3D12)
  if (device && RIIsTargetSelected(RI_DEVICE_API_D3D12))
    RID3D12_SealRetiredBuffers(device, timelineValue);
#endif
  (void)device;
  (void)timelineValue;
}

void RIReclaimRetiredBuffers(struct RIDevice *device, uint64_t completedValue) {
#if (DEVICE_IMPL_D3D12)
  if (device && RIIsTargetSelected(RI_DEVICE_API_D3D12))
    RID3D12_ReclaimRetiredBuffers(device, completedValue);
#endif
  (void)device;
  (void)completedValue;
}

struct RIQueue *ri_device_get_queue(struct RIDevice *device, uint32_t slot) {
  RI_Assert(slot < RI_QUEUE_LEN);
  struct RIQueue *queue = &device->queues[slot];
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && queue->vk.queue == VK_NULL_HANDLE)
    return &device->queues[RI_QUEUE_GRAPHICS];
#endif
  return queue;
}

void ri_device_wait_idle(struct RIDevice *device) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VK_WrapResult(vkDeviceWaitIdle(device->vk.device));
    return;
  }
#endif
  for (uint32_t i = 0; i < RI_QUEUE_LEN; i++)
    ri_queue_wait_idle(&device->queues[i], device);
}

void ri_queue_wait_idle(struct RIQueue *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_QueueWaitIdle(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_QueueWaitIdle(device, self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  VK_WrapResult(vkQueueWaitIdle(self->vk.queue));
#endif
}

#if (DEVICE_IMPL_VULKAN)
static VkPipelineStageFlags2 ri__submit_stage(struct RIDevice *device, uint32_t stageBits) {
  if (stageBits == RI_STAGE_NONE)
    return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  const struct RIBarrierCapabilities capabilities = {
      device->rayTracingPipelineEnabled,
      device->accelerationStructureEnabled,
  };
  return ri_vk_RIStageBitsToVK(stageBits, 0, capabilities, NULL);
}
#endif

enum RIResult_e ri_queue_submit(struct RIQueue *self, struct RIDevice *device,
                                const struct RISubmitDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    return RIMTL_QueueSubmit(device, self, desc);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_QueueSubmitRI(device, self, desc);
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    // Small stack scratch; heap fallback for large batches.
    VkCommandBufferSubmitInfo stackCmds[16];
    VkSemaphoreSubmitInfo stackWaits[8];
    VkSemaphoreSubmitInfo stackSignals[8];

    VkCommandBufferSubmitInfo *heapCmds = NULL;
    VkSemaphoreSubmitInfo *heapWaits = NULL;
    VkSemaphoreSubmitInfo *heapSignals = NULL;

    VkCommandBufferSubmitInfo *cmds = stackCmds;
    VkSemaphoreSubmitInfo *waits = stackWaits;
    VkSemaphoreSubmitInfo *signals = stackSignals;

    if (desc->cmdCount > (sizeof(stackCmds) / sizeof(stackCmds[0]))) {
      heapCmds = (VkCommandBufferSubmitInfo *)malloc(desc->cmdCount * sizeof(*heapCmds));
      cmds = heapCmds;
    }
    if (desc->waitCount > (sizeof(stackWaits) / sizeof(stackWaits[0]))) {
      heapWaits = (VkSemaphoreSubmitInfo *)malloc(desc->waitCount * sizeof(*heapWaits));
      waits = heapWaits;
    }
    if (desc->signalCount > (sizeof(stackSignals) / sizeof(stackSignals[0]))) {
      heapSignals = (VkSemaphoreSubmitInfo *)malloc(desc->signalCount * sizeof(*heapSignals));
      signals = heapSignals;
    }

    for (uint32_t i = 0; i < desc->cmdCount; ++i) {
      cmds[i] = (VkCommandBufferSubmitInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      cmds[i].commandBuffer = desc->cmds[i] ? desc->cmds[i]->vk.cmd : VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < desc->waitCount; ++i) {
      waits[i] = (VkSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
      waits[i].semaphore = desc->waits[i].timeline
                               ? desc->waits[i].timeline->vk.semaphore
                               : VK_NULL_HANDLE;
      waits[i].value = desc->waits[i].value;
      waits[i].stageMask = ri__submit_stage(device, desc->waits[i].stages);
    }
    for (uint32_t i = 0; i < desc->signalCount; ++i) {
      signals[i] = (VkSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
      signals[i].semaphore = desc->signals[i].timeline
                                 ? desc->signals[i].timeline->vk.semaphore
                                 : VK_NULL_HANDLE;
      signals[i].value = desc->signals[i].value;
      signals[i].stageMask = ri__submit_stage(device, desc->signals[i].stages);
    }

    VkSubmitInfo2 submitInfo = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submitInfo.commandBufferInfoCount = desc->cmdCount;
    submitInfo.pCommandBufferInfos = cmds;
    submitInfo.waitSemaphoreInfoCount = desc->waitCount;
    submitInfo.pWaitSemaphoreInfos = waits;
    submitInfo.signalSemaphoreInfoCount = desc->signalCount;
    submitInfo.pSignalSemaphoreInfos = signals;

    VkFence completionFence = VK_NULL_HANDLE;
    if (desc->completion) {
      completionFence = desc->completion->vk.fence;
      if (completionFence != VK_NULL_HANDLE)
        VK_WrapResult(vkResetFences(device->vk.device, 1, &completionFence));
    }
    const bool submitted =
        VK_WrapResult(vkQueueSubmit2(self->vk.queue, 1, &submitInfo, completionFence));
    free(heapCmds);
    free(heapWaits);
    free(heapSignals);
    return submitted ? RI_SUCCESS : RI_FAIL;
  }
#endif
  (void)device;
  (void)desc;
  return RI_FAIL;
}

void ri_device_dispose(struct RIDevice *self) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DisposeDevice(self);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_DisposeDevice(self);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
  if (self->vk.vmaAllocator) {
    // Leak diagnostic: vmaDestroyAllocator asserts if any allocation survives.
    // Dump what is still live (count/bytes + the detailed per-block JSON, whose
    // sizes identify the offending resource) before the assert fires.
    VmaTotalStatistics stats = {0};
    vmaCalculateStatistics(self->vk.vmaAllocator, &stats);
    if (stats.total.statistics.allocationCount > 0) {
      fprintf(stderr,
              "[VMA LEAK] %u allocation(s) still live at device teardown, "
              "%llu bytes\n",
              stats.total.statistics.allocationCount,
              (unsigned long long)stats.total.statistics.allocationBytes);
      char *json = NULL;
      vmaBuildStatsString(self->vk.vmaAllocator, &json, VK_TRUE);
      if (json) {
        fprintf(stderr, "[VMA LEAK] %s\n", json);
        vmaFreeStatsString(self->vk.vmaAllocator, json);
      }
      fflush(stderr);
    }
    vmaDestroyAllocator(self->vk.vmaAllocator);
  }
  if (self->vk.device)
    free((void *)self->vk.enabledExtensionNames);
    vkDestroyDevice(self->vk.device, NULL);

  self->vk.device = NULL;
  self->vk.vmaAllocator = NULL;
  }
#endif
}

// =================================================================================================
// Acceleration structures (VK_KHR_acceleration_structure)
// =================================================================================================

#if (DEVICE_IMPL_VULKAN)

// Returns 0 if buffer is NULL. Callers ORing this with an offset get a
// device-side pointer suitable for VkDeviceOrHostAddressConstKHR /
// VkDeviceOrHostAddressKHR.
static VkDeviceAddress RI_VK_BufferDeviceAddress(struct RIDevice *dev,
                                                 struct RIBuffer *buf) {
  if (!buf || buf->vk.buffer == VK_NULL_HANDLE)
    return 0;
  VkBufferDeviceAddressInfo info = {
      VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  info.buffer = buf->vk.buffer;
  return vkGetBufferDeviceAddress(dev->vk.device, &info);
}

// Fill VkAccelerationStructureGeometryKHR + maxPrimitiveCount from an
// RIAccelGeometryDesc. resolveAddresses=false skips reading buffer device
// addresses (used by the size query, which only needs the geometry layout /
// formats / counts).
static void RI_VK_FillGeometry(struct RIDevice *dev,
                               const struct RIAccelGeometryDesc *src,
                               VkAccelerationStructureGeometryKHR *outGeom,
                               uint32_t *outMaxPrimitiveCount,
                               bool resolveAddresses) {
  memset(outGeom, 0, sizeof(*outGeom));
  outGeom->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  outGeom->flags = RI_VK_AccelGeometryFlags(src->flags);

  switch (src->type) {
  case RI_ACCEL_GEOMETRY_TYPE_TRIANGLES: {
    const struct RIAccelTrianglesDesc *tri = &src->triangles;
    outGeom->geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    VkAccelerationStructureGeometryTrianglesDataKHR *t =
        &outGeom->geometry.triangles;
    t->sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    t->vertexFormat = RIFormatToVK((uint32_t)tri->vertexFormat);
    t->vertexStride = tri->vertexStride;
    t->maxVertex = tri->vertexNum ? tri->vertexNum - 1 : 0;
    t->indexType = (tri->indexBuffer) ? ri_vk_RIIndexTypeToVK(tri->indexType)
                                      : VK_INDEX_TYPE_NONE_KHR;
    if (resolveAddresses) {
      t->vertexData.deviceAddress =
          ri_buffer_get_device_handle(tri->vertexBuffer, dev) + tri->vertexOffset;
      // indexBuffer/transformBuffer are optional: unindexed geometry
      // passes a null indexBuffer (indexType already set to NONE_KHR
      // above), and per-triangle transforms are opt-in (identity if
      // transformData.deviceAddress == 0).
      t->indexData.deviceAddress =
          tri->indexBuffer
              ? ri_buffer_get_device_handle(tri->indexBuffer, dev) + tri->indexOffset
              : 0;
      t->transformData.deviceAddress =
          tri->transformBuffer ? ri_buffer_get_device_handle(tri->transformBuffer, dev) +
                                     tri->transformOffset
                               : 0;
    }
    // Build range covers triangleCount = indexNum/3 (indexed) or vertexNum/3
    // (unindexed).
    const uint32_t indexCount =
        tri->indexBuffer ? tri->indexNum : tri->vertexNum;
    *outMaxPrimitiveCount = indexCount / 3;
    break;
  }
  case RI_ACCEL_GEOMETRY_TYPE_AABBS: {
    const struct RIAccelAabbsDesc *aab = &src->aabbs;
    outGeom->geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    VkAccelerationStructureGeometryAabbsDataKHR *a = &outGeom->geometry.aabbs;
    a->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    a->stride = aab->stride ? aab->stride : sizeof(struct RIAccelAabb);
    if (resolveAddresses) {
      a->data.deviceAddress =
          RI_VK_BufferDeviceAddress(dev, aab->buffer) + aab->offset;
    }
    *outMaxPrimitiveCount = aab->num;
    break;
  }
  }
}

#endif // DEVICE_IMPL_VULKAN

void ri_accel_structure_desc_get_memory_reqs(const struct RIAccelStructureDesc *self, struct RIDevice *dev,
                                         uint64_t *outStorageSize,
                                         uint64_t *outBuildScratchSize,
                                         uint64_t *outUpdateScratchSize) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RI_Assert(dev);
    RIMTL_AccelStructureGetMemoryReqs(dev, self, outStorageSize, outBuildScratchSize,
                                      outUpdateScratchSize);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RI_Assert(dev);
    RID3D12_AccelStructureGetMemoryReqs(dev, self, outStorageSize,
                                        outBuildScratchSize, outUpdateScratchSize);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  RI_Assert(dev);
  const struct RIAccelStructureDesc *desc = self;

  VkAccelerationStructureBuildGeometryInfoKHR buildInfo = {
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  buildInfo.type = RI_VK_AccelStructureType(desc->type);
  buildInfo.flags = RI_VK_AccelBuildFlags(desc->flags);
  buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

  // VkAccelerationStructureBuildSizesInfoKHR scales with maxPrimitiveCounts[];
  // addresses ignored.
  const uint32_t geomNum =
      desc->type == RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL ? desc->geometryOrInstanceNum : 1;
  VkAccelerationStructureGeometryKHR *geoms =
      (VkAccelerationStructureGeometryKHR *)calloc(geomNum ? geomNum : 1, sizeof(*geoms));
  uint32_t *maxPrims = (uint32_t *)calloc(geomNum ? geomNum : 1, sizeof(*maxPrims));
  if (desc->type == RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL) {
    for (uint32_t i = 0; i < desc->geometryOrInstanceNum; ++i) {
      RI_VK_FillGeometry(dev, &desc->geometries[i], &geoms[i], &maxPrims[i],
                         false);
    }
    buildInfo.geometryCount = geomNum;
    buildInfo.pGeometries = geoms;
  } else {
    // TLAS: a single instances geometry with maxPrim = instance count.
    memset(&geoms[0], 0, sizeof(geoms[0]));
    geoms[0].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geoms[0].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geoms[0].geometry.instances.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    maxPrims[0] = desc->geometryOrInstanceNum;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = geoms;
  }

  VkAccelerationStructureBuildSizesInfoKHR sizesInfo = {
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetAccelerationStructureBuildSizesKHR(
      dev->vk.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
      &buildInfo, maxPrims, &sizesInfo);
  free(geoms);
  free(maxPrims);

  //// CmdBuildRI{Blas,Tlas} rounds scratchData.deviceAddress up to
  //// minAccelerationStructureScratchOffsetAlignment, consuming up to
  //// (alignment - 1) bytes off the front of the buffer. Pad the reported
  //// scratch sizes so callers allocate enough headroom to absorb that
  //// round-up regardless of where vmaCreateBuffer landed the base address.
  // const uint64_t scratchPad =
  //	dev->physicalAdapter.accelerationStructureScratchOffsetAlignment > 1
  //		?
  //(uint64_t)dev->physicalAdapter.accelerationStructureScratchOffsetAlignment -
  // 1 		: 0;

  if (outStorageSize)
    *outStorageSize = sizesInfo.accelerationStructureSize;
  if (outBuildScratchSize)
    *outBuildScratchSize = sizesInfo.buildScratchSize;
  if (outUpdateScratchSize)
    *outUpdateScratchSize = sizesInfo.updateScratchSize;
#endif
}

int ri_accel_structure_init(struct RIAccelStructure *self, struct RIDevice *device,
                           const struct RIAccelStructureDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return RIMTL_InitAccelStructure(device, self, desc);
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return RID3D12_InitAccelStructure(device, self, desc);
#endif
#if (DEVICE_IMPL_VULKAN)
  RI_Assert(device);
  RI_Assert(desc);
  RI_Assert(desc->storage);
  RI_Assert(!ri_buffer_is_empty(desc->storage));
  RI_Assert(desc->storageSize > 0);

  self->type = desc->type;
  self->flags = desc->flags;
  // storageOffset = desc->storageOffset;

  VkAccelerationStructureCreateInfoKHR createInfo = {
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  createInfo.buffer = desc->storage->vk.buffer;
  createInfo.offset = desc->storageOffset;
  createInfo.size = desc->storageSize;
  createInfo.type = RI_VK_AccelStructureType(desc->type);

  VkResult res = vkCreateAccelerationStructureKHR(
      device->vk.device, &createInfo, NULL, &self->vk.handle);
  if (!VK_WrapResult(res))
    return RI_FAIL;

  VkAccelerationStructureDeviceAddressInfoKHR addrInfo = {
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
  addrInfo.accelerationStructure = self->vk.handle;
  self->vk.deviceAddress =
      vkGetAccelerationStructureDeviceAddressKHR(device->vk.device, &addrInfo);
  // Globally-unique identity: the backend handle can be reused by a later
  // allocation, which would collide in the descriptor-set cache.
  self->cookie = hash_random();

  return RI_SUCCESS;
#else
  return RI_FAIL;
#endif
}

uint64_t ri_accel_structure_get_device_address(const struct RIAccelStructure *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  // What a TLAS instance references: the BLAS's gpuResourceID
  // (RIMTL_WriteAccelInstances passes it through).
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return self->mtl.resourceId;
#endif
#if (DEVICE_IMPL_VULKAN)
  if (!device || RIIsTargetSelected(RI_DEVICE_API_VK)) {
    (void)device;
    return self->vk.deviceAddress;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return self->d3d12.deviceAddress;
#endif
  (void)device;
  return 0;
}

uint32_t RIAccelInstanceRecordSize(struct RIDevice *device) {
  (void)device;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    return (uint32_t)sizeof(struct mtlc_indirect_instance_descriptor);
#endif
  return 64u; // VkAccelerationStructureInstanceKHR / D3D12_RAYTRACING_INSTANCE_DESC
}

#if (DEVICE_IMPL_VULKAN)
// The records go to Vulkan as they are.
_Static_assert(sizeof(struct RIAccelInstance) == sizeof(VkAccelerationStructureInstanceKHR) &&
                   offsetof(struct RIAccelInstance, blasAddress) ==
                       offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference),
               "RIAccelInstance matches VkAccelerationStructureInstanceKHR");
_Static_assert((int)RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE ==
                       (int)VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR &&
                   (int)RI_ACCEL_INSTANCE_TRIANGLE_FLIP_FACING ==
                       (int)VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR &&
                   (int)RI_ACCEL_INSTANCE_FORCE_OPAQUE ==
                       (int)VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR &&
                   (int)RI_ACCEL_INSTANCE_FORCE_NON_OPAQUE ==
                       (int)VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR,
               "RIAccelInstanceBits_e matches VkGeometryInstanceFlagBitsKHR");
_Static_assert(sizeof(struct RIAccelAabb) == sizeof(VkAabbPositionsKHR),
               "RIAccelAabb matches VkAabbPositionsKHR");
#endif

void RIWriteAccelInstances(struct RIDevice *device, void *dst,
                           const struct RIAccelInstance *instances, uint32_t count) {
  (void)device;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_WriteAccelInstances(dst, instances, count);
    return;
  }
#endif
  memcpy(dst, instances, (size_t)count * sizeof(*instances));
}

void ri_cmd_build_blas(struct RICmd *self, struct RIDevice *device,
                      const struct RIBuildBlasDesc *descs, uint32_t numDescs) {
  struct RIDevice *dev = device;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RI_Assert(dev);
    RIMTL_BuildBlas(dev, self, descs, numDescs);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RI_Assert(dev);
    RID3D12_BuildBlas(dev, self, descs, numDescs);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (numDescs == 0)
      return;
    RI_Assert(dev);
    RI_Assert(descs);

    // Each build needs: a geometry array (one entry per BLAS geometry), a range
    // array (one entry per geometry) and a build-geometry-info that points to
    // both. Vulkan takes parallel arrays: one
    // VkAccelerationStructureBuildGeometryInfoKHR per build, one
    // VkAccelerationStructureBuildRangeInfoKHR* per build.
    uint32_t totalGeometry = 0;
    for (uint32_t i = 0; i < numDescs; ++i)
      totalGeometry += descs[i].geometryNum;
    VkAccelerationStructureBuildGeometryInfoKHR *buildInfos =
        (VkAccelerationStructureBuildGeometryInfoKHR *)calloc(numDescs, sizeof(*buildInfos));
    VkAccelerationStructureGeometryKHR *geomPool =
        (VkAccelerationStructureGeometryKHR *)calloc(totalGeometry ? totalGeometry : 1,
                                                     sizeof(*geomPool));
    VkAccelerationStructureBuildRangeInfoKHR *rangePool =
        (VkAccelerationStructureBuildRangeInfoKHR *)calloc(totalGeometry ? totalGeometry : 1,
                                                           sizeof(*rangePool));
    const VkAccelerationStructureBuildRangeInfoKHR **rangePtrs =
        (const VkAccelerationStructureBuildRangeInfoKHR **)calloc(numDescs, sizeof(*rangePtrs));
    uint32_t geometryCursor = 0;

    for (uint32_t i = 0; i < numDescs; ++i) {
      const struct RIBuildBlasDesc *d = &descs[i];
      RI_Assert(d->dst);
      RI_Assert(
          d->dst->vk.handle !=
          VK_NULL_HANDLE); // dst BLAS must be created (RIAccelStructure::init)
      RI_Assert(d->scratchBuffer);
      RI_Assert(d->geometryNum > 0);
      RI_Assert(d->geometries);

      VkAccelerationStructureGeometryKHR *geomSlice = &geomPool[geometryCursor];
      VkAccelerationStructureBuildRangeInfoKHR *rangeSlice = &rangePool[geometryCursor];
      geometryCursor += d->geometryNum;
      for (uint32_t g = 0; g < d->geometryNum; ++g) {
        uint32_t maxPrims = 0;
        RI_VK_FillGeometry(dev, &d->geometries[g], &geomSlice[g],
                           &maxPrims, true);
        // A BLAS built over unbound/freed geometry (zero vertex device address
        // or zero primitives) produces an invalid acceleration structure whose
        // device address later trips vkCmdBuildAccelerationStructures when a
        // TLAS instance references it. Catch it at the source instead.
        RI_Assert(maxPrims > 0);
        if (geomSlice[g].geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR)
          RI_Assert(
              geomSlice[g].geometry.triangles.vertexData.deviceAddress !=
              0);
        rangeSlice[g].primitiveCount = maxPrims;
        rangeSlice[g].primitiveOffset = 0;
        rangeSlice[g].firstVertex = 0;
        rangeSlice[g].transformOffset = 0;
      }
      rangePtrs[i] = rangeSlice;

      VkAccelerationStructureBuildGeometryInfoKHR *bi = &buildInfos[i];
      bi->sType =
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      bi->type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      bi->flags = RI_VK_AccelBuildFlags(d->dst->flags);
      bi->mode = (d->mode == RI_ACCEL_BUILD_MODE_UPDATE)
                     ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                     : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      bi->srcAccelerationStructure =
          (d->src ? d->src->vk.handle : VK_NULL_HANDLE);
      bi->dstAccelerationStructure = d->dst->vk.handle;
      bi->geometryCount = d->geometryNum;
      bi->pGeometries = geomSlice;
      // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03710:
      // scratchData.deviceAddress must be a multiple of
      // minAccelerationStructureScratchOffsetAlignment. The buffer base address
      // VMA hands back is not guaranteed to satisfy that, so round up.
      {
        const uint64_t scratchAddr =
            RI_VK_BufferDeviceAddress(dev, d->scratchBuffer) + d->scratchOffset;
        RI_Assert((scratchAddr %
                dev->physicalAdapter
                    .accelerationStructureScratchOffsetAlignment) == 0);
        bi->scratchData.deviceAddress = scratchAddr;
      }
    }

    vkCmdBuildAccelerationStructuresKHR(self->vk.cmd, numDescs, buildInfos, rangePtrs);
    free(buildInfos);
    free(geomPool);
    free(rangePool);
    free(rangePtrs);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_build_tlas(struct RICmd *self, struct RIDevice *device,
                      const struct RIBuildTlasDesc *descs, uint32_t numDescs) {
  struct RIDevice *dev = device;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RI_Assert(dev);
    RIMTL_BuildTlas(dev, self, descs, numDescs);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RI_Assert(dev);
    RID3D12_BuildTlas(dev, self, descs, numDescs);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (numDescs == 0)
      return;
    RI_Assert(dev);
    RI_Assert(descs);

    VkAccelerationStructureBuildGeometryInfoKHR *buildInfos =
        (VkAccelerationStructureBuildGeometryInfoKHR *)calloc(numDescs, sizeof(*buildInfos));
    VkAccelerationStructureGeometryKHR *geoms =
        (VkAccelerationStructureGeometryKHR *)calloc(numDescs, sizeof(*geoms));
    VkAccelerationStructureBuildRangeInfoKHR *ranges =
        (VkAccelerationStructureBuildRangeInfoKHR *)calloc(numDescs, sizeof(*ranges));
    const VkAccelerationStructureBuildRangeInfoKHR **rangePtrs =
        (const VkAccelerationStructureBuildRangeInfoKHR **)calloc(numDescs, sizeof(*rangePtrs));

    for (uint32_t i = 0; i < numDescs; ++i) {
      const struct RIBuildTlasDesc *d = &descs[i];
      RI_Assert(d->dst);
      RI_Assert(d->dst->vk.handle != VK_NULL_HANDLE); // dst TLAS must be created
      RI_Assert(d->scratchBuffer);
      RI_Assert(d->instanceBuffer);
      // instanceNum == 0 is a legal build (HybridRenderer emits an empty
      // TLAS for worlds with no RT geometry — e.g. a fresh editor scene —
      // so the RT descriptor pushes always have a valid handle).

      VkAccelerationStructureGeometryKHR *g = &geoms[i];
      memset(g, 0, sizeof(*g));
      g->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      g->geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
      g->geometry.instances.sType =
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
      g->geometry.instances.arrayOfPointers = VK_FALSE;
      VkDeviceAddress instanceAddress =
          RI_VK_BufferDeviceAddress(dev, d->instanceBuffer);
      RI_Assert(instanceAddress != 0);
      g->geometry.instances.data.deviceAddress =
          instanceAddress + d->instanceOffset;

      ranges[i].primitiveCount = d->instanceNum;
      ranges[i].primitiveOffset = 0;
      ranges[i].firstVertex = 0;
      ranges[i].transformOffset = 0;
      rangePtrs[i] = &ranges[i];

      VkAccelerationStructureBuildGeometryInfoKHR *bi = &buildInfos[i];
      bi->sType =
          VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      bi->type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      bi->flags = RI_VK_AccelBuildFlags(d->dst->flags);
      bi->mode = (d->mode == RI_ACCEL_BUILD_MODE_UPDATE)
                     ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                     : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      bi->srcAccelerationStructure =
          (d->src ? d->src->vk.handle : VK_NULL_HANDLE);
      bi->dstAccelerationStructure = d->dst->vk.handle;
      bi->geometryCount = 1;
      bi->pGeometries = g;
      // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03710 (same as BLAS).
      {
        const uint64_t scratchAlign =
            dev->physicalAdapter.accelerationStructureScratchOffsetAlignment;
        const uint64_t scratchAddr =
            RI_VK_BufferDeviceAddress(dev, d->scratchBuffer) + d->scratchOffset;
        bi->scratchData.deviceAddress =
            (scratchAlign > 1)
                ? ((scratchAddr + scratchAlign - 1) & ~(scratchAlign - 1))
                : scratchAddr;
        // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03710 (matches the
        // BLAS assert).
        RI_Assert(scratchAlign == 0 ||
               (bi->scratchData.deviceAddress % scratchAlign) == 0);
      }
    }

    vkCmdBuildAccelerationStructuresKHR(self->vk.cmd, numDescs, buildInfos, rangePtrs);
    free(buildInfos);
    free(geoms);
    free(ranges);
    free(rangePtrs);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_dispatch(struct RICmd *self, struct RIDevice *device, uint32_t groupCountX,
                     uint32_t groupCountY, uint32_t groupCountZ) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_Dispatch(self, groupCountX, groupCountY, groupCountZ);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RI_Assert(self->d3d12.cmdList);
    RID3D12_CheckRootArguments(self, "dispatch");
    ID3D12GraphicsCommandList_Dispatch(self->d3d12.cmdList, groupCountX,
                                       groupCountY, groupCountZ);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdDispatch(self->vk.cmd, groupCountX, groupCountY, groupCountZ);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_dispatch_indirect(struct RICmd *self, struct RIDevice *device, struct RIBuffer *buffer,
                             RIDeviceSize offset) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DispatchIndirect(self, buffer, offset);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // TODO: D3D12 dispatchIndirect requires an ID3D12CommandSignature built
    // from D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH. The signature builder is
    // not yet in the backend; deferred until pipeline/root-signature plumbing
    // lands.
    (void)buffer;
    (void)offset;
    RI_Assert(false, "d3d12 dispatchIndirect not implemented");
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdDispatchIndirect(self->vk.cmd, buffer->vk.buffer, offset);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_draw(struct RICmd *self, struct RIDevice *device, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex,
                 uint32_t firstInstance) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_Draw(self, vertexCount, instanceCount, firstVertex, firstInstance);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CheckRootArguments(self, "draw");
    if (!self->d3d12.cmdList ||
        (!self->d3d12.activeColorCount && !self->d3d12.activeDepth))
      return;
    ID3D12GraphicsCommandList_DrawInstanced(self->d3d12.cmdList, vertexCount,
                                            instanceCount, firstVertex,
                                            firstInstance);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdDraw(self->vk.cmd, vertexCount, instanceCount, firstVertex, firstInstance);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_draw_indexed(struct RICmd *self, struct RIDevice *device, uint32_t indexCount,
                        uint32_t instanceCount, uint32_t firstIndex,
                        int32_t vertexOffset, uint32_t firstInstance) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DrawIndexed(self, indexCount, instanceCount, firstIndex, vertexOffset,
                      firstInstance);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CheckRootArguments(self, "drawIndexed");
    if (!self->d3d12.cmdList ||
        (!self->d3d12.activeColorCount && !self->d3d12.activeDepth))
      return;
    ID3D12GraphicsCommandList_DrawIndexedInstanced(
        self->d3d12.cmdList, indexCount, instanceCount, firstIndex,
        vertexOffset, firstInstance);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdDrawIndexed(self->vk.cmd, indexCount, instanceCount, firstIndex,
                     vertexOffset, firstInstance);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_draw_indirect(struct RICmd *self, struct RIDevice *device, struct RIBuffer *buffer,
                         RIDeviceSize offset, uint32_t drawCount,
                         uint32_t stride) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DrawIndirect(self, buffer, offset, drawCount, stride);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList || !buffer || !buffer->d3d12.resource ||
        (!self->d3d12.activeColorCount && !self->d3d12.activeDepth) ||
        drawCount == 0)
      return;
    ID3D12CommandSignature *signature =
        stride == sizeof(D3D12_DRAW_ARGUMENTS)
            ? device->d3d12.drawIndirectSignature
            : stride == sizeof(D3D12_DRAW_INDEXED_ARGUMENTS)
                  ? device->d3d12.drawIndirectPaddedSignature
                  : NULL;
    const uint64_t required = (uint64_t)(drawCount - 1u) * stride +
                              sizeof(D3D12_DRAW_ARGUMENTS);
    if (!signature || offset > buffer->d3d12.requestedSize ||
        required > buffer->d3d12.requestedSize - offset)
      return;
    RID3D12_CheckRootArguments(self, "drawIndirect");
    ID3D12GraphicsCommandList_ExecuteIndirect(self->d3d12.cmdList, signature,
                                              drawCount, buffer->d3d12.resource,
                                              offset, NULL, 0);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdDrawIndirect(self->vk.cmd, buffer->vk.buffer, offset, drawCount, stride);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_draw_indirect_count(struct RICmd *self, struct RIDevice *device, struct RIBuffer *buffer,
                             RIDeviceSize offset, struct RIBuffer *countBuffer,
                             RIDeviceSize countOffset, uint32_t maxDrawCount,
                             uint32_t stride) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // isDrawIndirectCountSupported is 0 on Metal; callers must not get here.
    RI_Assert(false, "drawIndirectCount is unsupported on Metal");
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList || !buffer || !countBuffer ||
        !buffer->d3d12.resource || !countBuffer->d3d12.resource ||
        (!self->d3d12.activeColorCount && !self->d3d12.activeDepth) ||
        maxDrawCount == 0)
      return;
    ID3D12CommandSignature *signature =
        stride == sizeof(D3D12_DRAW_ARGUMENTS)
            ? device->d3d12.drawIndirectSignature
            : stride == sizeof(D3D12_DRAW_INDEXED_ARGUMENTS)
                  ? device->d3d12.drawIndirectPaddedSignature
                  : NULL;
    const uint64_t required = (uint64_t)(maxDrawCount - 1u) * stride +
                              sizeof(D3D12_DRAW_ARGUMENTS);
    if (!signature || offset > buffer->d3d12.requestedSize ||
        required > buffer->d3d12.requestedSize - offset ||
        countOffset > countBuffer->d3d12.requestedSize ||
        sizeof(uint32_t) > countBuffer->d3d12.requestedSize - countOffset)
      return;
    RID3D12_CheckRootArguments(self, "drawIndirectCount");
    ID3D12GraphicsCommandList_ExecuteIndirect(
        self->d3d12.cmdList, signature, maxDrawCount, buffer->d3d12.resource,
        offset, countBuffer->d3d12.resource, countOffset);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    RI_Assert(device->physicalAdapter.isDrawIndirectCountSupported, "drawIndirectCount used on a device that does not support it");
    vkCmdDrawIndirectCount(self->vk.cmd, buffer->vk.buffer, offset,
                           countBuffer->vk.buffer, countOffset, maxDrawCount,
                           stride);
    return;
  }
#endif
  // Deliberately no Metal path: a GPU-sourced draw count needs an indirect
  // command buffer there, which self layer does not model. The capability bit
  // is only ever set on the Vulkan path, so a caller that honours it never
  // reaches here.
  (void)buffer;
  (void)offset;
  (void)countBuffer;
  (void)countOffset;
  (void)maxDrawCount;
  (void)stride;
  RI_Assert(false, "drawIndirectCount unsupported on self backend");
}

void ri_cmd_draw_indexed_indirect(struct RICmd *self, struct RIDevice *device,
                                struct RIBuffer *buffer, RIDeviceSize offset,
                                uint32_t drawCount, uint32_t stride) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_DrawIndexedIndirect(self, buffer, offset, drawCount, stride);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList || !buffer || !buffer->d3d12.resource ||
        (!self->d3d12.activeColorCount && !self->d3d12.activeDepth) ||
        drawCount == 0)
      return;
    if (stride != sizeof(D3D12_DRAW_INDEXED_ARGUMENTS) ||
        !device->d3d12.drawIndexedIndirectSignature)
      return;
    const uint64_t required = (uint64_t)(drawCount - 1u) * stride +
                              sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    if (offset > buffer->d3d12.requestedSize ||
        required > buffer->d3d12.requestedSize - offset)
      return;
    RID3D12_CheckRootArguments(self, "drawIndexedIndirect");
    ID3D12GraphicsCommandList_ExecuteIndirect(
        self->d3d12.cmdList, device->d3d12.drawIndexedIndirectSignature,
        drawCount, buffer->d3d12.resource, offset, NULL, 0);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdDrawIndexedIndirect(self->vk.cmd, buffer->vk.buffer, offset, drawCount,
                             stride);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_bind_index_buffer(struct RICmd *self, struct RIDevice *device, struct RIBuffer *buffer,
                            RIDeviceSize offset, enum RIIndexType_e indexType) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_BindIndexBuffer(self, buffer, offset, indexType);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList || !buffer || !buffer->d3d12.resource)
      return;
    const uint64_t indexSize = indexType == RI_INDEX_TYPE_16 ? 2u :
                               indexType == RI_INDEX_TYPE_32 ? 4u : 0u;
    if (!indexSize || offset % indexSize || offset > buffer->d3d12.requestedSize ||
        buffer->d3d12.requestedSize - offset == 0 ||
        buffer->d3d12.requestedSize - offset > UINT_MAX)
      return;
    D3D12_INDEX_BUFFER_VIEW view = {0};
    view.BufferLocation = ri_buffer_get_device_handle(buffer, device) + offset;
    view.SizeInBytes = (UINT)(buffer->d3d12.requestedSize - offset);
    view.Format = indexSize == 2 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
    ID3D12GraphicsCommandList_IASetIndexBuffer(self->d3d12.cmdList, &view);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdBindIndexBuffer(self->vk.cmd, buffer->vk.buffer, offset,
                         ri_vk_RIIndexTypeToVK(indexType));
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_copy_buffer(struct RICmd *self, struct RIDevice *device, struct RIBuffer *src,
                       RIDeviceSize srcOffset, struct RIBuffer *dst,
                       RIDeviceSize dstOffset, RIDeviceSize size) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CopyBuffer(self, src, srcOffset, dst, dstOffset, size);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RI_Assert(self->d3d12.cmdList && src && dst && src->d3d12.resource && dst->d3d12.resource);
    ID3D12GraphicsCommandList_CopyBufferRegion(self->d3d12.cmdList,
                                               dst->d3d12.resource, dstOffset,
                                               src->d3d12.resource, srcOffset,
                                               size);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkBufferCopy region = {0};
    region.srcOffset = srcOffset;
    region.dstOffset = dstOffset;
    region.size = size;
    vkCmdCopyBuffer(self->vk.cmd, src->vk.buffer, dst->vk.buffer, 1, &region);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_reset_query_pool(struct RICmd *self, struct RIDevice *device,
                                    struct RIQueryPool *pool, uint32_t first,
                                    uint32_t count) {
  if (!pool || ri_query_pool_is_empty(pool) || count == 0 || first > pool->queryCount ||
      count > pool->queryCount - first)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ResetQueryPool(self, pool, first, count);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // D3D12 has no reset concept: EndQuery overwrites its slot unconditionally.
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdResetQueryPool(self->vk.cmd, pool->vk.pool, first, count);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_begin_query(struct RICmd *self, struct RIDevice *device,
                                struct RIQueryPool *pool, uint32_t index) {
  if (!pool || ri_query_pool_is_empty(pool) || index >= pool->queryCount)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_BeginQuery(self, pool, index);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList)
      return;
    ID3D12GraphicsCommandList_BeginQuery(self->d3d12.cmdList, pool->d3d12.heap,
                                         ri_query_pool_is_precise(pool)
                                             ? D3D12_QUERY_TYPE_OCCLUSION
                                             : D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                                         index);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdBeginQuery(self->vk.cmd, pool->vk.pool, index,
                    ri_query_pool_is_precise(pool) ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_end_query(struct RICmd *self, struct RIDevice *device,
                              struct RIQueryPool *pool, uint32_t index) {
  if (!pool || ri_query_pool_is_empty(pool) || index >= pool->queryCount)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_EndQuery(self, pool, index);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList)
      return;
    ID3D12GraphicsCommandList_EndQuery(self->d3d12.cmdList, pool->d3d12.heap,
                                       ri_query_pool_is_precise(pool)
                                           ? D3D12_QUERY_TYPE_OCCLUSION
                                           : D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                                       index);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdEndQuery(self->vk.cmd, pool->vk.pool, index);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_write_accel_compacted_size(struct RICmd *self, struct RIDevice *device,
                                       struct RIQueryPool *pool,
                                       uint32_t index,
                                       struct RIAccelStructure *as) {
  (void)device;
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    RI_Assert(pool && as);
    RI_Assert(pool->type == RI_QUERY_TYPE_ACCEL_COMPACTED_SIZE);
    RI_Assert(index < pool->queryCount);
    RI_Assert(as->vk.handle != VK_NULL_HANDLE);
    RI_Assert(as->flags & RI_ACCEL_BUILD_ALLOW_COMPACTION);
    vkCmdWriteAccelerationStructuresPropertiesKHR(
        self->vk.cmd, 1, &as->vk.handle,
        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, pool->vk.pool,
        index);
    return;
  }
#endif
  (void)pool;
  (void)index;
  (void)as;
  RI_Assert(false, "acceleration structure compaction is Vulkan only");
}

void ri_cmd_compact_accel_structure(struct RICmd *self, struct RIDevice *device,
                                     struct RIAccelStructure *dst,
                                     struct RIAccelStructure *src) {
  (void)device;
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    RI_Assert(dst && src);
    RI_Assert(dst->vk.handle != VK_NULL_HANDLE);
    RI_Assert(src->vk.handle != VK_NULL_HANDLE);
    VkCopyAccelerationStructureInfoKHR info = {
        VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
    info.src = src->vk.handle;
    info.dst = dst->vk.handle;
    info.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
    vkCmdCopyAccelerationStructureKHR(self->vk.cmd, &info);
    return;
  }
#endif
  (void)dst;
  (void)src;
  RI_Assert(false, "acceleration structure compaction is Vulkan only");
}

void ri_cmd_resolve_query_pool(struct RICmd *self, struct RIDevice *device,
                                      struct RIQueryPool *pool, uint32_t first,
                                      uint32_t count) {
  if (!pool || ri_query_pool_is_empty(pool) || count == 0 || first > pool->queryCount ||
      count > pool->queryCount - first)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Visibility results land in a Shared buffer: readable once the command
    // buffer completes, no resolve step.
    if (pool->resolvedCount < first + count)
      pool->resolvedCount = first + count;
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList || !pool->d3d12.readback.d3d12.resource)
      return;
    // The readback heap lives permanently in COPY_DEST, so no barrier is
    // needed around the resolve.
    ID3D12GraphicsCommandList_ResolveQueryData(
        self->d3d12.cmdList, pool->d3d12.heap,
        ri_query_pool_is_timestamp(pool) ? D3D12_QUERY_TYPE_TIMESTAMP
        : ri_query_pool_is_precise(pool) ? D3D12_QUERY_TYPE_OCCLUSION
                                         : D3D12_QUERY_TYPE_BINARY_OCCLUSION,
        first, count, pool->d3d12.readback.d3d12.resource,
        (uint64_t)first * sizeof(uint64_t));
    if (pool->resolvedCount < first + count)
      pool->resolvedCount = first + count;
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    // The pool is host-readable directly; nothing to resolve.
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

#if (DEVICE_IMPL_VULKAN)
// Buffer<->image copies address one aspect: depth for a depth (or depth+stencil)
// format, stencil for a stencil-only one, colour otherwise.
static inline VkImageAspectFlags ri_vk_CopyAspect(uint32_t format) {
  const struct RIFormatProps *props = GetRIFormatProps(format);
  if (props->isDepth)
    return VK_IMAGE_ASPECT_DEPTH_BIT;
  if (props->isStencil)
    return VK_IMAGE_ASPECT_STENCIL_BIT;
  return VK_IMAGE_ASPECT_COLOR_BIT;
}
#endif

void ri_cmd_copy_buffer_to_texture(struct RICmd *self, struct RIDevice *device, struct RIBuffer *src,
                                struct RITexture *dst,
                                const struct RIBufferTextureCopyDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CopyBufferToTexture(self, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdCopyBufferToTexture(self, device, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkBufferImageCopy region = {0};
    region.bufferOffset = desc->bufferOffset;
    region.bufferRowLength = desc->bufferRowLength;
    region.bufferImageHeight = desc->bufferImageHeight;
    region.imageOffset.x = desc->x;
    region.imageOffset.y = desc->y;
    region.imageOffset.z = desc->z;
    region.imageExtent.width = desc->width;
    region.imageExtent.height = desc->height;
    region.imageExtent.depth = desc->depth;
    region.imageSubresource.mipLevel = desc->mipLevel;
    region.imageSubresource.baseArrayLayer = desc->arrayLayer;
    region.imageSubresource.layerCount = 1;
    region.imageSubresource.aspectMask = ri_vk_CopyAspect(dst->format);
    vkCmdCopyBufferToImage(self->vk.cmd, src->vk.buffer, dst->vk.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/d3d12/mtl] Texture-to-buffer region copy, the reverse of the above.
void ri_cmd_copy_texture_to_buffer(struct RICmd *self, struct RIDevice *device, struct RITexture *src,
                                struct RIBuffer *dst,
                                const struct RIBufferTextureCopyDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CopyTextureToBuffer(self, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdCopyTextureToBuffer(self, device, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkBufferImageCopy region = {0};
    region.bufferOffset = desc->bufferOffset;
    region.bufferRowLength = desc->bufferRowLength;
    region.bufferImageHeight = desc->bufferImageHeight;
    region.imageOffset = (VkOffset3D){desc->x, desc->y, desc->z};
    region.imageExtent = (VkExtent3D){desc->width, desc->height, desc->depth};
    region.imageSubresource = (VkImageSubresourceLayers){ri_vk_CopyAspect(src->format),
                               desc->mipLevel, desc->arrayLayer, 1};
    vkCmdCopyImageToBuffer(self->vk.cmd, src->vk.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           dst->vk.buffer, 1, &region);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/d3d12/mtl] Image-to-image 1:1 region copy. Not valid inside a rendering
// scope (Metal records it on a blit encoder).
void ri_cmd_copy_image(struct RICmd *self, struct RIDevice *device, struct RITexture *src,
                      struct RITexture *dst,
                      const struct RIImageCopyDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_CopyImage(self, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdCopyImage(self, device, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkImageCopy region = {0};
    region.srcSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, desc->srcMipLevel,
                             desc->srcArrayLayer, 1};
    region.srcOffset = (VkOffset3D){desc->srcX, desc->srcY, desc->srcZ};
    region.dstSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, desc->dstMipLevel,
                             desc->dstArrayLayer, 1};
    region.dstOffset = (VkOffset3D){desc->dstX, desc->dstY, desc->dstZ};
    region.extent = (VkExtent3D){desc->width, desc->height, desc->depth};
    vkCmdCopyImage(self->vk.cmd, src->vk.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst->vk.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                   &region);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/mtl] Clear a storage image (full color subresource, GENERAL layout).
void ri_cmd_clear_storage_image(struct RICmd *self, struct RIDevice *device, struct RITexture *image,
                              const float color[4]) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ClearStorageImage(device, self, image, color);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdClearStorageImage(self, device, image, color);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkClearColorValue clr = {0};
    memcpy(clr.float32, color, sizeof(float) * 4);
    VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(self->vk.cmd, image->vk.image, VK_IMAGE_LAYOUT_GENERAL, &clr,
                         1, &range);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/mtl] Clear one mip / layer of a colour texture, float or integer format.
// D3D12 forwards the mip 0 / layer 0 float case to its UAV clear.
void ri_cmd_clear_texture(struct RICmd *self, struct RIDevice *device, struct RITexture *texture,
                          const struct RIClearTextureDesc *desc) {
  if (!texture || !desc)
    return;
  const struct RIFormatProps *props = GetRIFormatProps(texture->format);
  if (props->isDepth || props->isStencil) {
    RI_Error("Graphics", false, "ri_cmd_clear_texture: '%s' is not a colour format", props->name);
    return;
  }
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_ClearTexture(device, self, texture, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (desc->mipLevel != 0 || desc->arrayLayer != 0 || props->isInteger) {
      RI_Error("Graphics", false,
               "ri_cmd_clear_texture: D3D12 clears only mip 0 / layer 0 of a float-format "
               "storage image (asked for mip %u layer %u of '%s')",
               desc->mipLevel, desc->arrayLayer, props->name);
      return;
    }
    RID3D12_CmdClearStorageImage(self, device, texture, desc->color.f);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkClearColorValue clr;
    memcpy(&clr, &desc->color, sizeof(clr)); // same union: float32 / int32 / uint32 [4]
    const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, desc->mipLevel, 1,
                                           desc->arrayLayer, 1};
    const VkImageLayout layout = (desc->state & RI_RESOURCE_STATE_COPY_DST)
                                     ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                     : VK_IMAGE_LAYOUT_GENERAL;
    vkCmdClearColorImage(self->vk.cmd, texture->vk.image, layout, &clr, 1, &range);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/mtl] Scaled, filtered copy between colour subresources.
void ri_cmd_blit_image(struct RICmd *self, struct RIDevice *device, struct RITexture *src,
                       struct RITexture *dst, const struct RIImageBlitDesc *desc) {
  if (!src || !dst || !desc)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_BlitImage(device, self, src, dst, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // D3D12 has no scaling copy; it needs a draw with an internal pipeline, as
    // the Metal backend does.
    RI_Error("Graphics", false, "ri_cmd_blit_image is not implemented on D3D12");
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    // RI keeps no extent on a Vulkan texture, so "to the end of the mip" cannot
    // be resolved here: the caller states both rectangles.
    if (!desc->srcWidth || !desc->srcHeight || !desc->dstWidth || !desc->dstHeight) {
      RI_Error("Graphics", false, "ri_cmd_blit_image: zero-sized rectangle (Vulkan needs "
                                  "explicit src and dst extents)");
      return;
    }
    VkImageBlit region = {0};
    region.srcSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, desc->srcMipLevel,
                                                       desc->srcArrayLayer, 1};
    region.srcOffsets[0] = (VkOffset3D){desc->srcX, desc->srcY, 0};
    region.srcOffsets[1] = (VkOffset3D){desc->srcX + (int32_t)desc->srcWidth,
                                        desc->srcY + (int32_t)desc->srcHeight, 1};
    region.dstSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, desc->dstMipLevel,
                                                       desc->dstArrayLayer, 1};
    region.dstOffsets[0] = (VkOffset3D){desc->dstX, desc->dstY, 0};
    region.dstOffsets[1] = (VkOffset3D){desc->dstX + (int32_t)desc->dstWidth,
                                        desc->dstY + (int32_t)desc->dstHeight, 1};
    vkCmdBlitImage(self->vk.cmd, src->vk.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->vk.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   desc->filter == RI_BLIT_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/mtl] Fill a buffer range with a repeated 32-bit word.
void ri_cmd_fill_buffer(struct RICmd *self, struct RIDevice *device, struct RIBuffer *buffer,
                        RIDeviceSize offset, RIDeviceSize size, uint32_t value) {
  if (!buffer || !size)
    return;
  if ((offset & 3u) || (size & 3u)) {
    RI_Error("Graphics", false, "ri_cmd_fill_buffer: offset and size must be multiples of 4");
    return;
  }
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_FillBuffer(device, self, buffer, offset, size, value);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RI_Error("Graphics", false, "ri_cmd_fill_buffer is not implemented on D3D12");
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdFillBuffer(self->vk.cmd, buffer->vk.buffer, offset, size, value);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [vk/d3d12/mtl] GPU clock sample into a timestamp query (RI_QUERY_TYPE_TIMESTAMP).
void ri_cmd_write_timestamp(struct RICmd *self, struct RIDevice *device, struct RIQueryPool *pool,
                            uint32_t index, uint8_t edge) {
  if (!pool || ri_query_pool_is_empty(pool) || index >= pool->queryCount)
    return;
  if (!ri_query_pool_is_timestamp(pool)) {
    RI_Assert(false, "ri_cmd_write_timestamp on a pool that is not RI_QUERY_TYPE_TIMESTAMP");
    return;
  }
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_WriteTimestamp(self, pool, index, edge);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (self->d3d12.cmdList)
      ID3D12GraphicsCommandList_EndQuery(self->d3d12.cmdList, pool->d3d12.heap,
                                         D3D12_QUERY_TYPE_TIMESTAMP, index);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    // BEGIN samples once everything recorded so far has started executing is not
    // expressible; both edges take the "all prior commands completed" clock, which
    // is what a begin/end pair around a pass needs.
    vkCmdWriteTimestamp(self->vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool->vk.pool, index);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

#if (DEVICE_IMPL_VULKAN)
static inline VkAttachmentLoadOp ri_vk_LoadOp(uint8_t op) {
  switch ((enum RIAttachmentLoadOp_e)op) {
  case RI_ATTACHMENT_LOAD_OP_LOAD:
    return VK_ATTACHMENT_LOAD_OP_LOAD;
  case RI_ATTACHMENT_LOAD_OP_CLEAR:
    return VK_ATTACHMENT_LOAD_OP_CLEAR;
  default:
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  }
}
static inline VkAttachmentStoreOp ri_vk_StoreOp(uint8_t op) {
  return op == RI_ATTACHMENT_STORE_OP_STORE ? VK_ATTACHMENT_STORE_OP_STORE
                                            : VK_ATTACHMENT_STORE_OP_DONT_CARE;
}
#endif


#if (DEVICE_IMPL_MTL)
// One render encoder per scope, whichever of ri_cmd_begin_rendering /
// ri_cmd_mtl_begin_recording the caller uses. A caller that issues both for
// the same pass (the pre-unification idiom) joins the scope the first call
// opened; the same entry point twice without an end is a real nesting error.
static void ri_mtl_begin_scope(struct RICmd *self, struct RIDevice *device,
                               const struct RIBeginRenderingDesc *desc, uint8_t api) {
  if (!mtlc_render_command_encoder_is_nil(self->mtl.render)) {
    RI_Assert(!(self->mtl.renderScopeApi & api), "nested rendering scope");
    self->mtl.renderScopeApi |= api;
    return;
  }
  RIMTL_BeginRecording(device, self, desc);
  self->mtl.renderScopeApi = api;
}
static void ri_mtl_end_scope(struct RICmd *self, struct RIDevice *device) {
  RIMTL_EndRecording(device, self); // no-op when the paired call already ended it
  self->mtl.renderScopeApi = 0;
}
#endif

// [vk/d3d12/mtl] Rendering scope: dynamic rendering on Vulkan / D3D12, one
// render command encoder on Metal.
void ri_cmd_begin_rendering(struct RICmd *self, struct RIDevice *device,
                                        const struct RIBeginRenderingDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    ri_mtl_begin_scope(self, device, desc, 1u);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdBeginRendering(self, device, desc);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkRenderingAttachmentInfo colors[8] = {0};
    RI_Assert(desc->colorCount <= 8);
    for (uint32_t i = 0; i < desc->colorCount; i++) {
      const struct RIRenderingAttachment *src = &desc->colors[i];
      colors[i] = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      colors[i].imageView = src->view.vk.image;
      colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      colors[i].loadOp = ri_vk_LoadOp(src->loadOp);
      colors[i].storeOp = ri_vk_StoreOp(src->storeOp);
      memcpy(colors[i].clearValue.color.float32, src->clearValue.color,
             sizeof(float) * 4);
    }
    VkRenderingAttachmentInfo depth = {
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo stencil = {
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    const bool hasStencil = desc->depthStencil && desc->depthStencil->hasStencil;
    if (desc->depthStencil) {
      depth.imageView = desc->depthStencil->view.vk.image;
      // Writable depth always binds as DEPTH_ATTACHMENT_OPTIMAL (the stencil
      // aspect binds separately below when hasStencil). This matches the
      // RI_RESOURCE_STATE_DEPTH_WRITE barrier mapping and
      // RI_VK_FillDepthAttachment, so the declared layout agrees with the
      // image's barriered layout.
      depth.imageLayout = desc->depthStencil->readOnly
                              ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
                              : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
      depth.loadOp = ri_vk_LoadOp(desc->depthStencil->loadOp);
      depth.storeOp = ri_vk_StoreOp(desc->depthStencil->storeOp);
      depth.clearValue.depthStencil.depth = desc->depthStencil->clearValue.depth;
      depth.clearValue.depthStencil.stencil =
          desc->depthStencil->clearValue.stencil;
      if (hasStencil) {
        stencil.imageView = depth.imageView;
        stencil.imageLayout = desc->depthStencil->readOnly
                                  ? VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL
                                  : VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
        stencil.loadOp = ri_vk_LoadOp(desc->depthStencil->stencilLoadOp);
        stencil.storeOp = ri_vk_StoreOp(desc->depthStencil->stencilStoreOp);
        stencil.clearValue.depthStencil.stencil =
            desc->depthStencil->clearValue.stencil;
      }
    }
    VkRenderingInfo render = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    const VkRect2D renderArea = RIToVKRect2D(&desc->renderArea);
    render.renderArea = renderArea;
    render.layerCount = 1;
    render.colorAttachmentCount = desc->colorCount;
    render.pColorAttachments = desc->colorCount ? colors : NULL;
    render.pDepthAttachment = desc->depthStencil ? &depth : NULL;
    render.pStencilAttachment = hasStencil ? &stencil : NULL;
    vkCmdBeginRendering(self->vk.cmd, &render);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_end_rendering(struct RICmd *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    ri_mtl_end_scope(self, device);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    RID3D12_CmdEndRendering(self, device);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdEndRendering(self->vk.cmd);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

// [mtl] Deprecated spelling of begin/end rendering for Metal only: joins the
// scope ri_cmd_begin_rendering opened, or opens it when called alone. Does
// nothing on the other backends.
void ri_cmd_mtl_begin_recording(struct RICmd *self, struct RIDevice *device,
                                const struct RIBeginRenderingDesc *desc) {
#if (DEVICE_IMPL_MTL)
  if (RIIsRecordingTarget(RI_DEVICE_API_MTL))
    ri_mtl_begin_scope(self, device, desc, 2u);
#else
  (void)self;
  (void)device;
  (void)desc;
#endif
}

void ri_cmd_mtl_end_recording(struct RICmd *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsRecordingTarget(RI_DEVICE_API_MTL))
    ri_mtl_end_scope(self, device);
#else
  (void)self;
  (void)device;
#endif
}

void ri_cmd_set_viewport(struct RICmd *self, struct RIDevice *device,
                        const struct RIViewport *viewport) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_SetViewport(self, viewport);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // D3D12 accepts only positive viewport extents. RI's signed height is
    // converted by moving TopLeftY to the lower endpoint for the Y-flipped
    // form; this is equivalent to Vulkan's {y, -height} mapping used by all
    // current raster passes. A bottom-left-origin viewport has no D3D12
    // viewport equivalent, so it is rejected above instead of losing parity.
    if (!self->d3d12.cmdList || viewport->originBottomLeft ||
        !isfinite(viewport->x) || !isfinite(viewport->y) ||
        !isfinite(viewport->width) || !isfinite(viewport->height) ||
        !isfinite(viewport->depthMin) || !isfinite(viewport->depthMax) ||
        viewport->width <= 0.0f || viewport->height == 0.0f ||
        viewport->depthMin < 0.0f || viewport->depthMax > 1.0f ||
        viewport->depthMin > viewport->depthMax)
      return;
    if (viewport->height > 0.0f)
      RID3D12_WarnViewportConvention();
    const float topLeftY = viewport->height < 0.0f
                               ? viewport->y + viewport->height
                               : viewport->y;
    const float positiveHeight = fabsf(viewport->height);
    if (!isfinite(topLeftY) || !isfinite(positiveHeight) ||
        positiveHeight <= 0.0f)
      return;
    D3D12_VIEWPORT vp = {0};
    vp.TopLeftX = viewport->x;
    vp.TopLeftY = topLeftY;
    vp.Width = viewport->width;
    vp.Height = positiveHeight;
    vp.MinDepth = viewport->depthMin;
    vp.MaxDepth = viewport->depthMax;
    ID3D12GraphicsCommandList_RSSetViewports(self->d3d12.cmdList, 1, &vp);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    VkViewport vp = {viewport->x,      viewport->y,        viewport->width,
                     viewport->height, viewport->depthMin, viewport->depthMax};
    vkCmdSetViewport(self->vk.cmd, 0, 1, &vp);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_set_scissor(struct RICmd *self, struct RIDevice *device, const struct RIRect *scissor) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_SetScissor(self, scissor);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!self->d3d12.cmdList || !scissor->width || !scissor->height)
      return;
    const int64_t right = (int64_t)(scissor->x) + scissor->width;
    const int64_t bottom = (int64_t)(scissor->y) + scissor->height;
    if (right > LONG_MAX || bottom > LONG_MAX)
      return;
    D3D12_RECT rect = {scissor->x, scissor->y, (LONG)(right),
                       (LONG)(bottom)};
    ID3D12GraphicsCommandList_RSSetScissorRects(self->d3d12.cmdList, 1, &rect);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (!scissor->width || !scissor->height)
      return;
    const VkRect2D rect = RIToVKRect2D(scissor);
    vkCmdSetScissor(self->vk.cmd, 0, 1, &rect);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}

void ri_cmd_set_push_constants(struct RICmd *self, struct RIDevice *device,
                                      struct RIProgram *program, uint32_t offset,
                                      uint32_t size, const void *data) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RIMTL_SetPushConstants(self, program, offset, size, data);
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // The pipeline/root-signature bind must precede this call. D3D12 resets
    // root parameters whenever the root signature changes.
    (void)device;
    const uint32_t rootParameter = ri_program_get_d3d12_push_constant_root_parameter(program);
    const uint32_t rangeOffset = ri_program_get_d3d12_push_constant_offset(program);
    const uint32_t rangeSize = ri_program_get_d3d12_push_constant_size(program);
    if (size == 0)
      return;
    if (!self->d3d12.cmdList || !ri_program_get_d3d12_root_signature(program) ||
        rootParameter == UINT32_MAX || rangeSize == 0) {
      RI_Error("Graphics", false, "D3D12 push-constant write requested for a program with no push-constant range");
      return;
    }
    if (!data || (offset & 3u) || (size & 3u) || offset < rangeOffset ||
        offset > UINT32_MAX - size || size > rangeSize - (offset - rangeOffset)) {
      RI_Error("Graphics", false, "D3D12 push-constant write is not DWORD-aligned or is outside the reflected range");
      return;
    }
    const UINT dwordOffset = offset / 4;
    const UINT dwordCount = size / 4;
    if (self->d3d12.computePipelineBound)
      RID3D12_SetComputeRoot32BitConstants(self, rootParameter, dwordCount,
                                           data, dwordOffset);
    else
      RID3D12_SetGraphicsRoot32BitConstants(self, rootParameter, dwordCount,
                                            data, dwordOffset);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    vkCmdPushConstants(self->vk.cmd, ri_program_get_pipeline_layout(program),
                       ri_program_get_push_constant_stage_flags(program), offset, size, data);
    return;
  }
#endif
  RI_Assert(false, "unhandled backend");
}
