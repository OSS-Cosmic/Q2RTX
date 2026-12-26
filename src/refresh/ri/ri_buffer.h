#ifndef RI_BUFFER_H
#define RI_BUFFER_H

#include "ri_defines.h"
#include "ri_preamble.h"
#include "ri_hasher.h"
#include <stdint.h>


struct RIDevice;
struct RIRenderer;

enum RIBufferUsage_e {
  RI_BUFFER_USAGE_NONE = 0,
  RI_BUFFER_USAGE_SHADER_RESOURCE = 0x1,
  RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE = 0x2,
  RI_BUFFER_USAGE_VERTEX_BUFFER = 0x4,
  RI_BUFFER_USAGE_INDEX_BUFFER = 0x8,
  RI_BUFFER_USAGE_CONSTANT_BUFFER = 0x10,
  RI_BUFFER_USAGE_ARGUMENT_BUFFER = 0x20,

  RI_BUFFER_USAGE_SCRATCH = 0x40,
  RI_BUFFER_USAGE_BINDING_TABLE = 0x80,
  RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT = 0x100,
  RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE = 0x200,
  RI_BUFFER_USAGE_TRANSFER_SRC = 0x400,
  RI_BUFFER_USAGE_TRANSFER_DST = 0x800,
  RI_BUFFER_USAGE_INDIRECT = 0x1000,
  // Buffer must be addressable as a raw GPU pointer (Vulkan BDA /
  // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT).
  RI_BUFFER_USAGE_DEVICE_ADDRESS = 0x2000,
};

// Where a buffer's memory lives. Maps to VMA usage + flags on Vulkan, to a
// D3D12MA heap type on D3D12.
enum RIMemoryLocation_e {
  // Device-local, not host-mapped (VMA AUTO_PREFER_DEVICE). mappedAddress is
  // null; seed via the resource uploader.
  RI_MEMORY_DEVICE,
  // Persistently mapped for sequential host writes
  // (VMA AUTO + MAPPED + HOST_ACCESS_SEQUENTIAL_WRITE).
  RI_MEMORY_HOST_UPLOAD,
  // Persistently mapped for random host reads — a GPU->CPU readback
  // destination (VMA AUTO + MAPPED + HOST_ACCESS_RANDOM). mappedAddress is
  // host-readable; invalidate the allocation before reading if it landed in
  // HOST_CACHED memory.
  RI_MEMORY_HOST_READBACK,
};

// Backend-neutral buffer creation descriptor consumed by ri_buffer_create.
struct RIBufferDesc {
  uint64_t size;
  uint32_t usage; // RIBufferUsage_e bitmask
  enum RIMemoryLocation_e location;
  // 0 = no requirement; otherwise the buffer's GPU address is a multiple of
  // this. Vulkan passes it to VMA unchanged. D3D12 follows D3D12MA, which
  // aligns every buffer to at least 256 bytes (the 64 KiB resource-placement
  // constant is not itself a GPU-VA guarantee).
  uint64_t alignment;
};

struct RIBuffer {

  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      struct VmaAllocation_T *allocation;
      VkBuffer buffer;
      uint8_t borrowed; /* not owned: dispose leaves the VkBuffer alone */
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12Resource *resource;
      struct RID3D12MAAllocation *allocation;
      uint64_t requestedSize;
      uint64_t allocationSize;
      uint32_t usage;
      uint8_t location;
      // UINT32_MAX means that the D3D12 binding layer has not registered the
      // buffer in the geometry raw-SRV table yet. It must never be confused
      // with a GPU virtual address.
      uint32_t shaderResourceIndex;
      bool shaderResourceArenaOwned;
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      struct mtlc_buffer buffer; // owned
      uint64_t gpuAddress;       // -[MTLBuffer gpuAddress], cached at create
      uint8_t storageMode;       // mtlc_storage_mode
      uint8_t location;          // RIMemoryLocation_e snapshot
      uint8_t resident;          // registered in RIDevice::mtl.residency
    } mtl;
#endif
  };
  void *mappedAddress;
  // Stable identity / descriptor-set cache key, stamped at creation from the
  // backend handle (0 == empty). RIDescriptor derives its cookie from this.
  hash_t cookie;
};

/* Allocates the buffer (VMA / D3D12MA), sets mappedAddress for host-mapped
 * locations and stamps the cookie. The cookie is a unique random value, since handle
 * reuse makes the backend handle unsafe as an identity; pass a non-zero `hash` for a
 * stable or shared cookie instead. */
struct RIBuffer ri_buffer_create(struct RIDevice *device, const struct RIBufferDesc *desc,
                                 hash_t hash);
/* No-op on an empty buffer. Borrowed buffers (ri_buffer_wrap_vk) are only zeroed. */
void ri_buffer_dispose(struct RIBuffer *buffer, struct RIDevice *device);
void ri_buffer_set_debug_object_name(struct RIBuffer *buffer, struct RIDevice *device,
                                     const char *name);
/* The buffer's GPU virtual address (VK buffer device address / D3D12 GPU VA), 0 when
 * empty. Not a descriptor index. */
uint64_t ri_buffer_get_device_handle(struct RIBuffer *buffer, struct RIDevice *device);
/* Handle used by geometry-pull shaders. Vulkan: the buffer device address. D3D12:
 * ((SRV index + 1) << 32), low word reserved for the stream byte offset. */
uint64_t ri_buffer_get_shader_resource_handle(const struct RIBuffer *buffer,
                                              struct RIDevice *device);
void ri_buffer_flush_mapped_range(struct RIBuffer *buffer, struct RIDevice *device,
                                  uint64_t offset, uint64_t size);
void ri_buffer_invalidate_mapped_range(struct RIBuffer *buffer, struct RIDevice *device,
                                       uint64_t offset, uint64_t size);
bool ri_buffer_is_empty(const struct RIBuffer *buffer);

#if (DEVICE_IMPL_VULKAN)
/* Wraps a VkBuffer the caller owns so it can be bound through RI. dispose never
 * destroys it. `mappedAddress` may be NULL. */
struct RIBuffer ri_buffer_wrap_vk(VkBuffer buffer, void *mappedAddress);
#endif

#endif
