#include "ri_d3d12.h"

#if DEVICE_IMPL_D3D12

#include "ri_buffer.h"
#include "ri_device.h"
#include "ri_descriptor_set_allocator.h"
#include "ri_platform.h"
#include "ri_stb_ds.h"

#include <assert.h>
#include <limits.h>
#include <string.h>

// Registration is deliberately device-local and bounded by the fixed
// geometry namespace.  The public buffer-dispose API does not identify the
// submission fence that last used the buffer, so a retired entry keeps the
// native allocation alive until the frame it retired in has been sealed
// against the graphics timeline (RID3D12_SealRetiredBuffers) and that value
// has completed (RID3D12_ReclaimRetiredBuffers). Device teardown drains
// whatever is left. The geometry descriptor slot is recycled at that same
// point, never earlier.
struct RID3D12BufferRegistration {
  struct RIDevice *device;
  hash_t cookie;
  ID3D12Resource *resource;
  struct RID3D12MAAllocation *allocation;
  struct RIDescriptorArenaAllocation descriptor;
  uint32_t owners;
  bool retired;
  // Timeline value that must complete before the native references drop.
  // Zero while retired but not yet sealed.
  uint64_t retireValue;
  uint64_t bytes;
};

static struct RID3D12BufferRegistration *g_bufferRegistrations; // stb_ds array

static struct RID3D12BufferRegistration *ri_d3d12_find_buffer_registration(
    struct RIDevice *device, const struct RIBuffer *buffer, bool includeRetired) {
  for (size_t i = 0; i < (size_t)arrlen(g_bufferRegistrations); ++i) {
    struct RID3D12BufferRegistration *entry = &g_bufferRegistrations[i];
    if (entry->device != device || entry->resource != buffer->d3d12.resource ||
        entry->cookie != buffer->cookie || (!includeRetired && entry->retired))
      continue;
    return entry;
  }
  return NULL;
}

static void ri_d3d12_release_registration_refs(
    struct RID3D12BufferRegistration *entry) {
  if (entry->resource)
    ID3D12Resource_Release(entry->resource);
  if (entry->allocation)
    ri_d3d12ma_allocation_release(entry->allocation);
  entry->resource = NULL;
  entry->allocation = NULL;
}

static bool ri_d3d12_track_buffer_resource(struct RIDevice *device,
                                           struct RIBuffer *buffer) {
  struct RID3D12BufferRegistration *existing =
      ri_d3d12_find_buffer_registration(device, buffer, false);
  if (existing) {
    ++existing->owners;
    return true;
  }
  if ((size_t)arrlen(g_bufferRegistrations) >= RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY)
    return false;

  // The registry keeps the resource/allocation alive after the caller's
  // RIBuffer releases its own references.  This is the quarantine proof for
  // submissions whose completion fence is not available at disposal time.
  if (buffer->d3d12.resource)
    ID3D12Resource_AddRef(buffer->d3d12.resource);
  if (buffer->d3d12.allocation)
    ri_d3d12ma_allocation_add_ref(buffer->d3d12.allocation);
  struct RID3D12BufferRegistration entry = {0};
  entry.device = device;
  entry.cookie = buffer->cookie;
  entry.resource = buffer->d3d12.resource;
  entry.allocation = buffer->d3d12.allocation;
  entry.owners = 1;
  entry.retired = false;
  entry.retireValue = 0;
  entry.bytes = buffer->d3d12.allocation
                    ? ri_d3d12ma_allocation_get_size(buffer->d3d12.allocation)
                    : 0;
  arrput(g_bufferRegistrations, entry);
  return true;
}

static bool ri_d3d12_set_buffer_descriptor(
    struct RIDevice *device, struct RIBuffer *buffer,
    const struct RIDescriptorArenaAllocation *descriptor) {
  struct RID3D12BufferRegistration *entry =
      ri_d3d12_find_buffer_registration(device, buffer, false);
  if (!entry || entry->retired)
    return false;
  if (entry->descriptor.resourceCount)
    return entry->descriptor.resourceOffset == descriptor->resourceOffset;
  entry->descriptor = *descriptor;
  return true;
}

static void ri_d3d12_retire_buffer_registration(struct RIDevice *device,
                                                 struct RIBuffer *buffer) {
  struct RID3D12BufferRegistration *entry =
      ri_d3d12_find_buffer_registration(device, buffer, false);
  if (!entry || entry->retired || !entry->owners)
    return;
  if (--entry->owners)
    return;

  // Drop live ownership of the geometry slot now; the slot itself (and the
  // registry-held native references) stay quarantined until
  // RID3D12_ReclaimRetiredBuffers sees the retire value complete.
  releaseGeometryDescriptorArena(device, &entry->descriptor);
  entry->retired = true;
}

// D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT is the alignment of a resource
// within a heap, not a guarantee about the GPU VA returned for an allocated
// buffer.  Ordinary buffer GPU addresses are only guaranteed to meet the
// buffer-use alignment required by CBVs and ray-tracing scratch buffers.
#define kRiD3D12BufferGpuVaAlignment                                           \
  ((uint64_t)D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT)
static_assert(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT ==
                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT,
              "D3D12 buffer GPU-VA alignment contract must cover CBV and AS scratch");

static bool ri_d3d12_buffer_range_is_valid(const struct RIBuffer *buffer,
                                           uint64_t offset, uint64_t size) {
  if (size == 0)
    return true;
  if (offset > buffer->d3d12.requestedSize ||
      size > buffer->d3d12.requestedSize - offset) {
    RI_Warning("Graphics", false, "RI D3D12: buffer range (%llu, %llu) exceeds requested size %llu",
                 (unsigned long long)offset, (unsigned long long)size,
                 (unsigned long long)buffer->d3d12.requestedSize);
    return false;
  }
  return true;
}

static void ri_d3d12_release_buffer(struct RIBuffer *buffer) {
  if (buffer->mappedAddress && buffer->d3d12.resource)
    ID3D12Resource_Unmap(buffer->d3d12.resource, 0, NULL);
  buffer->mappedAddress = NULL;

  // CreateResource returns an explicit resource reference in addition to the
  // allocation reference. Release the resource first, but tolerate buffers
  // created by older code that only retained the raw resource.
  if (buffer->d3d12.resource)
    ID3D12Resource_Release(buffer->d3d12.resource);
  if (buffer->d3d12.allocation)
    ri_d3d12ma_allocation_release(buffer->d3d12.allocation);
  *buffer = (struct RIBuffer){0};
}

int RID3D12_CreateBuffer(struct RIDevice *device, const struct RIBufferDesc *desc,
                         struct RIBuffer *out) {
  const hash_t cookie = out->cookie;
  *out = (struct RIBuffer){0};
  out->cookie = cookie;

  // Descriptor validity is the caller's contract: violations are programming
  // errors, so they assert in debug and are not re-checked in release.
  // Upload heaps cannot carry ALLOW_UNORDERED_ACCESS. Storage usage is still
  // allowed there as a read-only SRV (host-written, GPU-read cull inputs);
  // binding such a buffer as a UAV is rejected at descriptor-write time.
  const uint32_t forbiddenHostUsage =
      RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE | RI_BUFFER_USAGE_SCRATCH;
  const uint32_t rawViewUsage =
      RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE | RI_BUFFER_USAGE_DEVICE_ADDRESS;
  RI_Assert(desc->size != 0, "RI D3D12: buffer size must be non-zero");
  RI_Assert((desc->alignment == 0 ||
          ((desc->alignment & (desc->alignment - 1)) == 0 &&
           desc->alignment <= kRiD3D12BufferGpuVaAlignment)) &&
         "RI D3D12: buffer alignment must be a power of two no larger than "
         "the D3D12MA buffer GPU-VA alignment contract (256 bytes)");
  RI_Assert((desc->location == RI_MEMORY_DEVICE ||
          desc->location == RI_MEMORY_HOST_UPLOAD ||
          desc->location == RI_MEMORY_HOST_READBACK), "RI D3D12: invalid buffer memory location");
  RI_Assert(!(desc->location == RI_MEMORY_HOST_UPLOAD &&
           (desc->usage & forbiddenHostUsage)) &&
         "RI D3D12: upload buffers cannot use acceleration-structure or "
         "scratch usage");
  RI_Assert(!(desc->location == RI_MEMORY_HOST_READBACK &&
           (desc->usage & ~(RI_BUFFER_USAGE_TRANSFER_SRC |
                           RI_BUFFER_USAGE_TRANSFER_DST))) &&
         "RI D3D12: readback buffers may only use transfer source/destination "
         "usage");
  RI_Assert(!(desc->location != RI_MEMORY_DEVICE &&
           (desc->usage & RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE)), "RI D3D12: acceleration-structure storage requires device memory");
  // DEVICE_ADDRESS is published as the same raw ByteAddressBuffer SRV on
  // D3D12.  Raw views address DWORDs, so the complete registered resource
  // must satisfy the raw-view alignment/range contract as well.
  RI_Assert(!((desc->usage & rawViewUsage) &&
           (desc->size < 4 || (desc->size % 4) != 0)), "RI D3D12: raw geometry buffers must be a multiple of 4 bytes");
  RI_Assert(!((desc->usage & rawViewUsage) && desc->size / 4ull > UINT_MAX), "RI D3D12: raw geometry buffer is too large for a D3D12 SRV");
  RI_Assert(!((desc->usage & RI_BUFFER_USAGE_CONSTANT_BUFFER) &&
           desc->size > UINT64_MAX - 255ull), "RI D3D12: constant buffer size overflows 256-byte alignment");
  RI_Assert(device->d3d12.device);
  RI_Assert(device->d3d12.allocator);

  D3D12_RESOURCE_DESC rd = {0};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  // D3D12 buffers use their natural resource alignment when this is
  // zero. The RIBufferDesc alignment is a GPU-address postcondition, not a
  // request to put an unsupported value into this resource descriptor.
  rd.Alignment = 0;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = DXGI_FORMAT_UNKNOWN;
  rd.SampleDesc.Count = 1;
  rd.SampleDesc.Quality = 0;
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  rd.Flags = D3D12_RESOURCE_FLAG_NONE;
  if (desc->location == RI_MEMORY_DEVICE &&
      (desc->usage & (RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE |
                     RI_BUFFER_USAGE_SCRATCH |
                     RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE)))
    rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  rd.Width = desc->size;
  if (desc->usage & RI_BUFFER_USAGE_CONSTANT_BUFFER)
    rd.Width = (rd.Width + 255ull) & ~255ull;

  D3D12_HEAP_PROPERTIES heap = {0};
  D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON;
  if (desc->location == RI_MEMORY_HOST_UPLOAD) {
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    initialState = D3D12_RESOURCE_STATE_GENERIC_READ;
  } else if (desc->location == RI_MEMORY_HOST_READBACK) {
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    initialState = D3D12_RESOURCE_STATE_COPY_DEST;
  } else {
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    if (desc->usage & RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE)
      initialState = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
  }

  struct RID3D12MAAllocationDesc allocationDesc = {0};
  allocationDesc.Flags = RI_D3D12MA_ALLOCATION_FLAG_NONE;
  allocationDesc.HeapType = heap.Type;
  allocationDesc.ExtraHeapFlags = D3D12_HEAP_FLAG_NONE;
  HRESULT hr = ri_d3d12ma_allocator_create_resource(
      device->d3d12.allocator, &allocationDesc, &rd, initialState, NULL,
      &out->d3d12.allocation, &IID_ID3D12Resource, (void **)&out->d3d12.resource);
  if (FAILED(hr)) {
    HRESULT reason = hr;
    if (hr == DXGI_ERROR_DEVICE_REMOVED)
      reason = ID3D12Device_GetDeviceRemovedReason(device->d3d12.device);
    RI_Fatal("Graphics", "RI D3D12: failed to create buffer (size %llu, usage 0x%x, location %u): "
        "HRESULT 0x%08lX (reason 0x%08lX)",
        (unsigned long long)desc->size, desc->usage, (unsigned)desc->location,
        (unsigned long)hr, (unsigned long)reason);
  }

  if (desc->alignment != 0 &&
      ID3D12Resource_GetGPUVirtualAddress(out->d3d12.resource) % desc->alignment != 0)
    RI_Fatal("Graphics", "RI D3D12: allocator buffer GPU address does not satisfy requested "
        "alignment of %llu bytes",
        (unsigned long long)desc->alignment);

  out->d3d12.requestedSize = desc->size;
  D3D12_RESOURCE_DESC createdDesc;
  ID3D12Resource_GetDesc(out->d3d12.resource, &createdDesc);
  out->d3d12.allocationSize = createdDesc.Width;
  out->d3d12.usage = desc->usage;
  out->d3d12.location = (uint8_t)(desc->location);
  out->d3d12.shaderResourceIndex = UINT32_MAX;
  out->d3d12.shaderResourceArenaOwned = false;

  if (desc->location == RI_MEMORY_HOST_UPLOAD ||
      desc->location == RI_MEMORY_HOST_READBACK) {
    D3D12_RANGE readRange = {0, 0};
    void *mapped = NULL;
    hr = ID3D12Resource_Map(out->d3d12.resource, 0, desc->location == RI_MEMORY_HOST_UPLOAD ? &readRange : NULL,
        &mapped);
    if (FAILED(hr))
      RI_Fatal("Graphics", "RI D3D12: failed to map host buffer (size %llu): HRESULT 0x%08lX",
          (unsigned long long)desc->size, (unsigned long)hr);
    out->mappedAddress = mapped;
  }

  // DEVICE_ADDRESS is the cross-backend geometry-pull contract: Vulkan uses
  // a BDA while D3D12 publishes the same buffer as a raw ByteAddressBuffer
  // SRV. This also covers host-upload particle scratch rings. Geometry slots
  // are recycled once retired, so running out means a leak.
  if ((desc->usage & rawViewUsage) &&
      !RID3D12_RegisterBufferShaderResource(device, out))
    RI_Fatal("Graphics", "RI D3D12: failed to register geometry SRV for buffer (size %llu)",
        (unsigned long long)desc->size);
  return RI_SUCCESS;
}

void RID3D12_DisposeBuffer(struct RIDevice *device, struct RIBuffer *buffer) {
  // No queue-wide wait here.  The registration quarantine retains the native
  // resource/allocation until the retiring frame's timeline value completes
  // (or device teardown, for a device that never seals).
  if (buffer->d3d12.resource || buffer->d3d12.allocation)
    ri_d3d12_retire_buffer_registration(device, buffer);
  if (!buffer->d3d12.resource && !buffer->d3d12.allocation)
    return;
  ri_d3d12_release_buffer(buffer);
}

void RID3D12_DrainBufferRegistry(struct RIDevice *device) {
  // Release, then compact in place (std::remove_if + erase in Soma).
  size_t kept = 0;
  for (size_t i = 0; i < (size_t)arrlen(g_bufferRegistrations); ++i) {
    struct RID3D12BufferRegistration *entry = &g_bufferRegistrations[i];
    if (entry->device != device) {
      g_bufferRegistrations[kept++] = *entry;
      continue;
    }
    if (!entry->retired)
      releaseGeometryDescriptorArena(device, &entry->descriptor);
    ri_d3d12_release_registration_refs(entry);
  }
  if (g_bufferRegistrations)
    arrsetlen(g_bufferRegistrations, kept);
  if (kept == 0)
    arrfree(g_bufferRegistrations);
}

void RID3D12_SealRetiredBuffers(struct RIDevice *device,
                                uint64_t timelineValue) {
  for (size_t i = 0; i < (size_t)arrlen(g_bufferRegistrations); ++i) {
    struct RID3D12BufferRegistration *entry = &g_bufferRegistrations[i];
    if (entry->device == device && entry->retired && entry->retireValue == 0)
      entry->retireValue = timelineValue;
  }
}

static bool ri_d3d12_registration_reclaimable(
    const struct RID3D12BufferRegistration *entry, const struct RIDevice *device,
    uint64_t completedValue) {
  return entry->device == device && entry->retired &&
         entry->retireValue != 0 && entry->retireValue <= completedValue;
}

void RID3D12_ReclaimRetiredBuffers(struct RIDevice *device,
                                   uint64_t completedValue) {
  size_t kept = 0;
  for (size_t i = 0; i < (size_t)arrlen(g_bufferRegistrations); ++i) {
    struct RID3D12BufferRegistration *entry = &g_bufferRegistrations[i];
    if (!ri_d3d12_registration_reclaimable(entry, device, completedValue)) {
      g_bufferRegistrations[kept++] = *entry;
      continue;
    }
    // The retire value has completed, so no submitted frame can still read
    // this geometry slot; hand it back for reuse.
    if (entry->descriptor.resourceCount)
      recycleGeometryDescriptorArena(device, &entry->descriptor);
    ri_d3d12_release_registration_refs(entry);
  }
  if (g_bufferRegistrations)
    arrsetlen(g_bufferRegistrations, kept);
}

void RID3D12_BufferRegistryStats(const struct RIDevice *device,
                                 uint32_t *registered, uint64_t *retiredBytes) {
  uint32_t count = 0;
  uint64_t bytes = 0;
  for (size_t i = 0; i < (size_t)arrlen(g_bufferRegistrations); ++i) {
    const struct RID3D12BufferRegistration *entry = &g_bufferRegistrations[i];
    if (entry->device != device)
      continue;
    ++count;
    if (entry->retired)
      bytes += entry->bytes;
  }
  *registered = count;
  *retiredBytes = bytes;
}

void RID3D12_SetBufferDebugName(struct RIDevice *device, struct RIBuffer *buffer,
                                const char *name) {
  (void)device;
  if (!buffer->d3d12.resource || !name)
    return;

  wchar_t wide[256] = {0};
  int sourceLength = (int)(strlen(name));
  int converted = 0;
  while (sourceLength > 0) {
    converted = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name,
                                    sourceLength, wide, 255);
    if (converted > 0)
      break;
    --sourceLength;
  }
  if (converted > 0) {
    wide[converted] = L'\0';
    ID3D12Resource_SetName(buffer->d3d12.resource, wide);
    if (buffer->d3d12.allocation)
      ri_d3d12ma_allocation_set_name(buffer->d3d12.allocation, wide);
  }
}

uint64_t RID3D12_BufferGpuAddress(struct RIDevice *device,
                                  struct RIBuffer *buffer) {
  (void)device;
  return buffer->d3d12.resource ? ID3D12Resource_GetGPUVirtualAddress(buffer->d3d12.resource) : 0;
}

void RID3D12_SetBufferShaderResourceIndex(struct RIBuffer *buffer,
                                          uint32_t descriptorIndex) {
  if (buffer->d3d12.resource) {
    buffer->d3d12.shaderResourceIndex = descriptorIndex;
    buffer->d3d12.shaderResourceArenaOwned = false;
  }
}

bool RID3D12_RegisterBufferShaderResource(struct RIDevice *device,
                                          struct RIBuffer *buffer) {
  if (!device->d3d12.device || !buffer->d3d12.resource ||
      buffer->d3d12.shaderResourceIndex != UINT32_MAX)
    return false;

  // Track only buffers that enter the geometry SRV namespace. Ordinary
  // buffers have no published packed handle and can retain their normal
  // disposal behavior instead of being quarantined behind the timeline.
  if (!ri_d3d12_find_buffer_registration(device, buffer, false) &&
      !ri_d3d12_track_buffer_resource(device, buffer))
    return false;

  // Reuse the descriptor for an
  // identical cookie/native-resource pair without allocating or overwriting
  // another live heap slot.
  struct RID3D12BufferRegistration *existing =
      ri_d3d12_find_buffer_registration(device, buffer, false);
  if (existing) {
    if (existing->descriptor.resourceCount) {
      buffer->d3d12.shaderResourceIndex =
          existing->descriptor.resourceOffset;
      buffer->d3d12.shaderResourceArenaOwned = true;
      return true;
    }
  }

  struct RIDescriptorArenaAllocation allocation = {0};
  if (!allocateGeometryDescriptorArena(device, 1, &allocation)) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      RI_Warning("Graphics", false, "RI D3D12: geometry descriptor namespace exhausted (%u slots)",
                   RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY);
    }
    return false;
  }
  const uint32_t index = allocation.resourceOffset;
  if (index >= RI_D3D12_GEOMETRY_DESCRIPTOR_CAPACITY) {
    releaseGeometryDescriptorArena(device, &allocation);
    return false;
  }
  device->d3d12.nextGeometrySrvIndex =
      RI_MAX(device->d3d12.nextGeometrySrvIndex, index + 1);
  D3D12_SHADER_RESOURCE_VIEW_DESC srv = {0};
  srv.Format = DXGI_FORMAT_R32_TYPELESS;
  srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv.Buffer.FirstElement = 0;
  srv.Buffer.NumElements = (UINT)(buffer->d3d12.requestedSize / 4u);
  srv.Buffer.StructureByteStride = 0;
  srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
  ID3D12DescriptorHeap *resourceHeap = NULL;
  if (!getDescriptorArenaHeaps(device, &resourceHeap, NULL)) {
    releaseGeometryDescriptorArena(device, &allocation);
    return false;
  }
  const uint32_t stride = ID3D12Device_GetDescriptorHandleIncrementSize(device->d3d12.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE dst;
  ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(resourceHeap, &dst);
  dst.ptr += (SIZE_T)(index) * stride;
  // Do not publish the heap index until the view exists.  A failed view
  // creation would otherwise leave a non-zero packed geometry handle that
  // resolves to an unrelated/stale descriptor in the shader-visible heap.
  // (CreateShaderResourceView is void, so the descriptor itself is the only
  // observable result; validate the inputs that can make this operation
  // invalid before publishing the index.)
  if (srv.Buffer.NumElements == 0 ||
      (uint64_t)(srv.Buffer.NumElements) * 4ull > buffer->d3d12.requestedSize) {
    releaseGeometryDescriptorArena(device, &allocation);
    return false;
  }
  ID3D12Device_CreateShaderResourceView(device->d3d12.device, buffer->d3d12.resource, &srv,
                                                 dst);
  if (!ri_d3d12_set_buffer_descriptor(device, buffer, &allocation)) {
    releaseGeometryDescriptorArena(device, &allocation);
    return false;
  }
  buffer->d3d12.shaderResourceIndex = index;
  buffer->d3d12.shaderResourceArenaOwned = true;
  return true;
}

void RID3D12_FlushBufferRange(struct RIDevice *device, struct RIBuffer *buffer,
                              uint64_t offset, uint64_t size) {
  (void)device;
  if (!buffer->d3d12.resource || !buffer->mappedAddress)
    return;
  ri_d3d12_buffer_range_is_valid(buffer, offset, size);
}

void RID3D12_InvalidateBufferRange(struct RIDevice *device,
                                   struct RIBuffer *buffer, uint64_t offset,
                                   uint64_t size) {
  (void)device;
  if (!buffer->d3d12.resource || !buffer->mappedAddress)
    return;
  ri_d3d12_buffer_range_is_valid(buffer, offset, size);
  if (buffer->d3d12.location == RI_MEMORY_HOST_READBACK) {
    buffer->mappedAddress = NULL;
    ID3D12Resource_Unmap(buffer->d3d12.resource, 0, NULL);
    void *mapped = NULL;
    HRESULT hr = ID3D12Resource_Map(buffer->d3d12.resource, 0, NULL, &mapped);
    if (!D3D12_WrapResult(hr)) {
      RI_Warning("Graphics", false, "RI D3D12: readback buffer remap failed with HRESULT 0x%08lX",
                   (unsigned long)(hr));
      return;
    }
    buffer->mappedAddress = mapped;
  }
}

bool RID3D12_BufferIsEmpty(const struct RIBuffer *buffer) {
  return buffer->d3d12.resource == NULL;
}

#endif // DEVICE_IMPL_D3D12
