#include "ri_query.h"

#include "ri_types.h"

#include <string.h>

bool ri_query_pool_is_empty(const struct RIQueryPool *self) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    // A zeroed pool has base 0 (C has no member initializer for Soma's
    // UINT32_MAX default), so an uninitialized pool is told by its count.
    return self->queryCount == 0 ||
           (self->mtl.base == UINT32_MAX && !self->mtl.timestamps);
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK))
    return self->vk.pool == VK_NULL_HANDLE;
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12))
    return self->d3d12.heap == NULL;
#endif
  return true;
}

bool ri_query_pool_init(struct RIQueryPool *self, struct RIDevice *device,
                       const struct RIQueryPoolDesc *desc) {
  // ri_query_pool_dispose(self) is tolerant of a null or partially initialized device.
  ri_query_pool_dispose(self, device);
  if (!device || desc->queryCount == 0)
    return false;
  const bool compactedSize = desc->type == RI_QUERY_TYPE_ACCEL_COMPACTED_SIZE;
  const bool timestamp = desc->type == RI_QUERY_TYPE_TIMESTAMP;
  // Only the Vulkan backend can copy-compact an acceleration structure.
  if (compactedSize && !(RIIsTargetSelected(RI_DEVICE_API_VK) &&
                         device->accelerationStructureEnabled))
    return false;

#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Counts land in the device visibility buffer, which is CPU-visible, so
    // a pool needs no resolve step; precise counting is always available.
    if (timestamp) {
      if (!RIMTL_TimestampPoolInit(device, self, desc->queryCount))
        return false;
    } else if (!RIMTL_QueryPoolInit(device, self, desc->queryCount))
      return false;
    self->queryCount = desc->queryCount;
    self->resolvedCount = 0;
    self->type = (uint8_t)desc->type;
    return true;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (!device->vk.device)
      return false;
    // Precise counting is a device feature on Vulkan. Downgrade rather than
    // fail, and republish what was granted so callers read it back from self->type.
    const bool precise = desc->type == RI_QUERY_TYPE_OCCLUSION &&
                         device->occlusionQueryPreciseEnabled;
    VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    if (timestamp && device->physicalAdapter.timestampFrequencyHz == 0)
      return false;
    ci.queryType = compactedSize
                       ? VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR
                   : timestamp ? VK_QUERY_TYPE_TIMESTAMP
                               : VK_QUERY_TYPE_OCCLUSION;
    ci.queryCount = desc->queryCount;
    if (!VK_WrapResult(
            vkCreateQueryPool(device->vk.device, &ci, NULL, &self->vk.pool))) {
      self->vk.pool = VK_NULL_HANDLE;
      return false;
    }
    self->queryCount = desc->queryCount;
    // The pool itself is always host-readable on Vulkan.
    self->resolvedCount = desc->queryCount;
    self->type = compactedSize ? RI_QUERY_TYPE_ACCEL_COMPACTED_SIZE
           : timestamp   ? RI_QUERY_TYPE_TIMESTAMP
           : precise     ? RI_QUERY_TYPE_OCCLUSION
                         : RI_QUERY_TYPE_OCCLUSION_BINARY;
    return true;
  }
#endif

#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!device->d3d12.device)
      return false;
    // One heap type serves both occlusion variants; the variant is chosen per
    // BeginQuery/EndQuery/ResolveQueryData call instead.
    const D3D12_QUERY_HEAP_DESC heapDesc = {timestamp ? D3D12_QUERY_HEAP_TYPE_TIMESTAMP
                                                      : D3D12_QUERY_HEAP_TYPE_OCCLUSION,
                                            desc->queryCount, 0};
    if (!D3D12_WrapResult(ID3D12Device_CreateQueryHeap(
            device->d3d12.device, &heapDesc, &IID_ID3D12QueryHeap,
            (void **)&self->d3d12.heap))) {
      self->d3d12.heap = NULL;
      return false;
    }
    // A query heap cannot be read from the CPU; results must be resolved into
    // a buffer first. 8 bytes (UINT64) per occlusion query.
    const struct RIBufferDesc readbackDesc = {
        sizeof(uint64_t) * (uint64_t)desc->queryCount,
        RI_BUFFER_USAGE_TRANSFER_DST, RI_MEMORY_HOST_READBACK, 0};
    self->d3d12.readback = ri_buffer_create(device, &readbackDesc, 0);
    if (ri_buffer_is_empty(&self->d3d12.readback) ||
        !self->d3d12.readback.mappedAddress) {
      ri_buffer_dispose(&self->d3d12.readback, device);
      memset(&self->d3d12.readback, 0, sizeof(self->d3d12.readback));
      ID3D12QueryHeap_Release(self->d3d12.heap);
      self->d3d12.heap = NULL;
      return false;
    }
    self->d3d12.mapped = (uint64_t *)self->d3d12.readback.mappedAddress;
    self->queryCount = desc->queryCount;
    // Nothing has been resolved yet; getResults must not hand back stale memory.
    self->resolvedCount = 0;
    // D3D12_QUERY_TYPE_OCCLUSION always returns exact counts, no feature gate.
    self->type = (uint8_t)desc->type;
    return true;
  }
#endif

  // A backend with no occlusion-query support: the caller degrades.
  return false;
}

void ri_query_pool_dispose(struct RIQueryPool *self, struct RIDevice *device) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL) && device)
    RIMTL_QueryPoolDispose(device, self);
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (self->vk.pool && device && device->vk.device)
      vkDestroyQueryPool(device->vk.device, self->vk.pool, NULL);
    self->vk.pool = VK_NULL_HANDLE;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (!ri_buffer_is_empty(&self->d3d12.readback) && device)
      ri_buffer_dispose(&self->d3d12.readback, device);
    memset(&self->d3d12.readback, 0, sizeof(self->d3d12.readback));
    self->d3d12.mapped = NULL;
    if (self->d3d12.heap)
      ID3D12QueryHeap_Release(self->d3d12.heap);
    self->d3d12.heap = NULL;
  }
#endif
  (void)device;
  self->queryCount = 0;
  self->resolvedCount = 0;
  self->type = RI_QUERY_TYPE_OCCLUSION_BINARY;
}

void ri_query_pool_set_debug_object_name(struct RIQueryPool *self, struct RIDevice *device,
                                     const char *name) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    if (vkSetDebugUtilsObjectNameEXT && self->vk.pool && name && device) {
      VkDebugUtilsObjectNameInfoEXT nameInfo = {
          VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, NULL,
          VK_OBJECT_TYPE_QUERY_POOL, (uint64_t)self->vk.pool, name};
      VK_WrapResult(vkSetDebugUtilsObjectNameEXT(device->vk.device, &nameInfo));
    }
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    if (self->d3d12.heap && name) {
      wchar_t wide[128] = {0};
      const int written = MultiByteToWideChar(
          CP_UTF8, 0, name, -1, wide, (int)(sizeof(wide) / sizeof(wide[0])));
      if (written > 0)
        ID3D12QueryHeap_SetName(self->d3d12.heap, wide);
    }
    if (!ri_buffer_is_empty(&self->d3d12.readback) && device)
      ri_buffer_set_debug_object_name(&self->d3d12.readback, device, name);
    return;
  }
#endif
  (void)device;
  (void)name;
}

double ri_query_pool_timestamp_period_ns(const struct RIDevice *device) {
  const uint64_t hz = device ? device->physicalAdapter.timestampFrequencyHz : 0;
  return hz ? 1.0e9 / (double)hz : 0.0;
}

bool ri_query_pool_get_results(struct RIQueryPool *self, struct RIDevice *device, uint32_t first,
                             uint32_t count, uint64_t *results) {
  if (!device || !results || count == 0 || ri_query_pool_is_empty(self))
    return false;
  // Guards the D3D12 memcpy and the Vulkan read alike; also catches a
  // first + count that wrapped.
  if (first > self->queryCount || count > self->queryCount - first)
    return false;

#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    // Mirrors D3D12: a range no resolve has published reads as not ready.
    if (first + count > self->resolvedCount)
      return false;
    return RIMTL_QueryPoolResults(device, self, first, count, results);
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    // No WAIT bit: VK_NOT_READY is a valid "try again next frame", not an error.
    const VkResult r = vkGetQueryPoolResults(
        device->vk.device, self->vk.pool, first, count, sizeof(uint64_t) * count,
        results, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    return r == VK_SUCCESS;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    // Reject a range no resolve has filled -- the readback buffer would
    // otherwise hand back the previous frame's counts as if they were current.
    if (!self->d3d12.mapped || first + count > self->resolvedCount)
      return false;
    ri_buffer_invalidate_mapped_range(&self->d3d12.readback, device,
                                      sizeof(uint64_t) * first,
                                      sizeof(uint64_t) * count);
    memcpy(results, self->d3d12.mapped + first, sizeof(uint64_t) * count);
    return true;
  }
#endif
  return false;
}
