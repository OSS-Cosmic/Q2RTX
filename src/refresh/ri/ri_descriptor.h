#ifndef RI_DESCRIPTOR_H
#define RI_DESCRIPTOR_H

// Descriptors, samplers and acceleration structures. Depends only on the
// prelude + resource leaf headers; RIDevice is used by pointer only, so a
// forward declaration keeps this below RIDevice.h in the include layering.
#include "ri_preamble.h"
#include "ri_barrier.h"    // RIResourceState_e (RIDescriptor::sampledImage)
#include "ri_buffer.h"     // RIBuffer (descriptor / accel geometry refs)
#include "ri_format.h"     // RI_Format_e (RIAccelTrianglesDesc)
#include "ri_pipeline.h"   // RIIndexType_e (RIAccelTrianglesDesc)
#include "ri_texture_view.h" // RITextureView (image descriptors)
#include "ri_hasher.h"         // hash_t / hash_data / HASH_INITIAL_VALUE
#include <string.h>                 // memset / strlen

struct RIDevice;

// Backend-neutral descriptor type (RIDescriptor::type); Vulkan maps it at bind
// via ri_vk_BindlessDescriptorType. The engine uses separate sampled images +
// samplers (no combined-image-sampler).
enum RIDescriptorType_e {
  RI_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
  RI_DESCRIPTOR_TYPE_STORAGE_IMAGE,
  RI_DESCRIPTOR_TYPE_SAMPLER,
  RI_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  RI_DESCRIPTOR_TYPE_STORAGE_BUFFER,
  RI_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE,
};

enum RIAccelStructureType_e {
  RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL,
  RI_ACCEL_STRUCTURE_TYPE_TOP_LEVEL
};

enum RIAccelStructureBuildBits_e {
  RI_ACCEL_BUILD_NONE = 0,
  RI_ACCEL_BUILD_ALLOW_UPDATE = 0x1,
  RI_ACCEL_BUILD_ALLOW_COMPACTION = 0x2,
  RI_ACCEL_BUILD_ALLOW_DATA_ACCESS = 0x4,
  RI_ACCEL_BUILD_PREFER_FAST_TRACE = 0x8,
  RI_ACCEL_BUILD_PREFER_FAST_BUILD = 0x10,
  RI_ACCEL_BUILD_MINIMIZE_MEMORY = 0x20
};

enum RIAccelGeometryType_e {
  RI_ACCEL_GEOMETRY_TYPE_TRIANGLES,
  RI_ACCEL_GEOMETRY_TYPE_AABBS
};

enum RIAccelGeometryBits_e {
  RI_ACCEL_GEOMETRY_NONE = 0,
  RI_ACCEL_GEOMETRY_OPAQUE = 0x1,
  RI_ACCEL_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION = 0x2
};

enum RIAccelInstanceBits_e {
  RI_ACCEL_INSTANCE_NONE = 0,
  RI_ACCEL_INSTANCE_TRIANGLE_CULL_DISABLE = 0x1,
  RI_ACCEL_INSTANCE_TRIANGLE_FLIP_FACING = 0x2,
  RI_ACCEL_INSTANCE_FORCE_OPAQUE = 0x4,
  RI_ACCEL_INSTANCE_FORCE_NON_OPAQUE = 0x8
};

// requires src and dst, both built with RI_ACCEL_BUILD_ALLOW_UPDATE
enum RIAccelBuildMode_e {
  RI_ACCEL_BUILD_MODE_BUILD,
  RI_ACCEL_BUILD_MODE_UPDATE
};

enum RIDescriptorFlags_e {
  RI_VK_DESC_BEGIN = 0,
  RI_VK_DESC_OWN_SAMPLER = 0x1,   // owns the backing sampler
  RI_VK_DESC_OWN_IMAGE_VIEW = 0x2 // owns the backing image view
};

/* Sampler addressing and filtering, stored on RISampler / sampler descriptors. */
enum RITextureWrap_e {
  RI_TEXTURE_WRAP_REPEAT,
  RI_TEXTURE_WRAP_CLAMP,
  RI_TEXTURE_WRAP_CLAMP_TO_EDGE,
  RI_TEXTURE_WRAP_CLAMP_TO_BORDER,
};

enum RITextureFilter_e {
  RI_TEXTURE_FILTER_NEAREST,
  RI_TEXTURE_FILTER_BILINEAR,
  RI_TEXTURE_FILTER_TRILINEAR,
};

/* ---- RISamplerDesc: what ri_sampler_create builds a sampler from. ---- */
enum RISamplerFilter_e {
  RI_SAMPLER_FILTER_NEAREST,
  RI_SAMPLER_FILTER_LINEAR,
};

enum RISamplerAddressMode_e {
  RI_SAMPLER_ADDRESS_REPEAT,
  RI_SAMPLER_ADDRESS_MIRRORED_REPEAT,
  RI_SAMPLER_ADDRESS_CLAMP_TO_EDGE,
  RI_SAMPLER_ADDRESS_CLAMP_TO_BORDER,
};

enum RISamplerBorderColor_e {
  RI_SAMPLER_BORDER_TRANSPARENT_BLACK, // (0, 0, 0, 0)
  RI_SAMPLER_BORDER_OPAQUE_BLACK,      // (0, 0, 0, 1)
  RI_SAMPLER_BORDER_OPAQUE_WHITE,      // (1, 1, 1, 1)
};

/* How the texels a filter covers are combined. MIN / MAX need
 * RIPhysicalAdapter::isTextureFilterMinMaxSupported (Vulkan samplerFilterMinmax;
 * always on D3D12; never on Metal) and, on Vulkan, a format that advertises
 * VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT. */
enum RISamplerReduction_e {
  RI_SAMPLER_REDUCTION_AVERAGE,
  RI_SAMPLER_REDUCTION_MIN,
  RI_SAMPLER_REDUCTION_MAX,
};

/* A zeroed desc is a valid sampler: nearest filtering, repeat addressing, no
 * anisotropy, no comparison, every mip level reachable. */
struct RISamplerDesc {
  uint8_t minFilter;   // RISamplerFilter_e
  uint8_t magFilter;   // RISamplerFilter_e
  uint8_t mipFilter;   // RISamplerFilter_e
  uint8_t addressU;    // RISamplerAddressMode_e
  uint8_t addressV;    // RISamplerAddressMode_e
  uint8_t addressW;    // RISamplerAddressMode_e
  uint8_t borderColor; // RISamplerBorderColor_e, read by CLAMP_TO_BORDER
  uint8_t reduction;   // RISamplerReduction_e
  // RICompareFunc_e. RI_COMPARE_NONE (0) is an ordinary sampler; anything else
  // makes a comparison sampler (SamplerComparisonState in Slang).
  uint8_t compareFunc;
  // <= 1 disables anisotropic filtering; larger values are clamped to
  // RIPhysicalAdapter::samplerAnisotropyMax.
  float maxAnisotropy;
  // Added to the computed level of detail. Clamped to the adapter's
  // samplerLodBiasMin/Max. Metal has no sampler LOD bias before macOS 26: there a
  // non-zero bias is dropped with a warning and the sampler is still created.
  float mipBias;
  // Level-of-detail clamp. maxLod == 0 means "no upper clamp", so that a zeroed
  // desc does not pin sampling to the base level; to pin it, use a small
  // positive maxLod (0.25, with a nearest mip filter).
  float minLod;
  float maxLod;
};

// Six floats: the layout of VkAabbPositionsKHR / D3D12_RAYTRACING_AABB.
struct RIAccelAabb {
  float minX, minY, minZ;
  float maxX, maxY, maxZ;
};

struct RIAccelTrianglesDesc {
  struct RIBuffer *vertexBuffer;
  uint64_t vertexOffset;
  uint32_t vertexNum;
  uint16_t vertexStride;
  enum RI_Format_e vertexFormat;

  struct RIBuffer *indexBuffer; // optional, NULL = unindexed
  uint64_t indexOffset;
  uint32_t indexNum;
  enum RIIndexType_e indexType;

  struct RIBuffer
      *transformBuffer; // optional, points to RIAccelTransform entries
  uint64_t transformOffset;
};

// Procedural geometry: the shader intersects whatever lies inside each box and
// commits the hit itself (RayQuery::CommitProceduralPrimitiveHit). Portable
// layout: offset and stride multiples of 8, stride >= 24.
struct RIAccelAabbsDesc {
  struct RIBuffer *buffer; // points to RIAccelAabb entries
  uint64_t offset;
  uint32_t num;
  uint32_t stride; // 0 = sizeof(RIAccelAabb)
};

struct RIAccelGeometryDesc {
  enum RIAccelGeometryType_e type;
  uint32_t flags; // RIAccelGeometryBits_e
  union {
    struct RIAccelTrianglesDesc triangles;
    struct RIAccelAabbsDesc aabbs;
  };
};

struct DescriptorBindingID {
  const char *name;
  hash_t hash;
};

static inline struct DescriptorBindingID
CreateDescriptorBindingID(const char *name) {
  struct DescriptorBindingID key;
  key.name = name;
  key.hash = hash_data(HASH_INITIAL_VALUE, name, strlen(name));
  return key;
}

struct RIAccelStructure;
struct RIAccelStructureDesc;

// Backend sampler object. Created/cached once (cGraphics filter cache) and
// freed via dispose(); RIDescriptor snapshots the description it needs.
struct RISampler {
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkSampler sampler;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      D3D12_SAMPLER_DESC desc;
      uint32_t initialized;
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      struct mtlc_sampler_state sampler; // owned; supportArgumentBuffers set
    } mtl;
#endif
  };
  // Backend-neutral sampler description retained alongside the native object.
  // RITextureWrap_e / RITextureFilter_e values.
  uint32_t wrapS;
  uint32_t wrapT;
  uint32_t wrapR;
  uint32_t filter;
  hash_t cookie;
};

struct RIDescriptorBufferPayload {
  const struct RIBuffer *resource; // borrowed RI resource identity
#if (DEVICE_IMPL_D3D12)
  ID3D12Resource *nativeResource; // borrowed native handle; no COM ownership
  struct RID3D12MAAllocation *allocation; // borrowed allocation identity snapshot
  uint64_t size;
#endif
#if (DEVICE_IMPL_MTL)
  // Snapshots taken when the descriptor is built: `resource` often points at a
  // short-lived RIBuffer copy (scratch allocations), as on the other backends.
  void *mtlBuffer;        // borrowed id<MTLBuffer>
  uint64_t mtlGpuAddress; // -[MTLBuffer gpuAddress], 0 below Metal 3
#endif
  uint64_t offset;
  uint64_t range;
  uint32_t stride;
  uint8_t raw;
  uint8_t structured;
};

struct RIDescriptorTexturePayload {
  const struct RITexture *resource; // borrowed backing RI resource identity
  uint32_t dimension; // RITextureType_e (texture resource dimension)
  uint32_t viewType;  // RITextureViewType_e (including array/cube/storage)
  uint32_t format;    // RI_Format_e
  uint32_t baseMip;
  uint32_t mipNum;
  uint32_t baseLayer;
  uint32_t layerNum;
#if (DEVICE_IMPL_D3D12)
  ID3D12Resource *nativeResource; // borrowed native handle; no COM ownership
  struct RID3D12MAAllocation *allocation; // borrowed allocation identity snapshot
  uint32_t nativeFormat;
#endif
  uint32_t state; // RIResourceState_e requested for image access
#if (DEVICE_IMPL_MTL)
  void *mtlTexture; // borrowed id<MTLTexture> of the view
#endif
};

struct RIDescriptorSamplerPayload {
  uint32_t wrapS;
  uint32_t wrapT;
  uint32_t wrapR;
  uint32_t filter;
#if (DEVICE_IMPL_D3D12)
  D3D12_SAMPLER_DESC d3d12Desc;
  uint32_t initialized;
#endif
#if (DEVICE_IMPL_MTL)
  void *mtlSampler; // borrowed id<MTLSamplerState>
#endif
};

struct RIDescriptorAccelPayload {
  uint64_t gpuVA;
#if (DEVICE_IMPL_D3D12)
  ID3D12Resource *nativeResource; // borrowed native handle; no COM ownership
  struct RID3D12MAAllocation *allocation; // borrowed allocation identity snapshot
#endif
#if (DEVICE_IMPL_MTL)
  void *mtlAccel; // borrowed id<MTLAccelerationStructure>
#endif
};

#if (DEVICE_IMPL_VULKAN)
// Resolved Vulkan descriptor payload. This is deliberately a named native
// payload rather than a cast of the backend-neutral payload; D3D12 consumers
// must never reinterpret Vulkan storage (and vice versa).
struct RIDescriptorVulkanPayload {
  union {
    VkDescriptorImageInfo image;
    VkDescriptorBufferInfo buffer;
    VkAccelerationStructureKHR accelStructure;
  };
};
#endif

struct RIDescriptor {

  // Builders snapshot value data and copy borrowed native handles; the handles
  // carry no ownership, so the consumer must keep the underlying resource alive
  // for the descriptor's use. `cookie` is derived from the resource's own cookie
  // folded with the binding parameters, and a resource with cookie == 0 yields
  // an empty descriptor. `state` selects the image layout/resource state.
  hash_t cookie;
  // Backend-neutral descriptor type (RIDescriptorType_e).
  uint8_t type;
  // Kept separate from native backend storage so no backend needs to
  // reinterpret another backend's resource representation.
  union {
    struct RIDescriptorBufferPayload buffer;
    struct RIDescriptorTexturePayload texture;
    struct RIDescriptorSamplerPayload sampler;
    struct RIDescriptorAccelPayload accel;
  } payload;
  // Resolved backend descriptor info, filled in by the builders. Exactly one
  // union member is live per `type`; VkDescriptorImageInfo / VkDescriptorBufferInfo
  // are what the descriptor-set writer consumes directly.
  union {
#if (DEVICE_IMPL_VULKAN)
    struct RIDescriptorVulkanPayload vk;
#else
    uint8_t backendPayloadUnused; // keeps the anonymous union non-empty
#endif
  };
};

struct RIAccelStructure {

  // VK: creates a VkAccelerationStructureKHR over caller-allocated storage,
  // which must carry ACCELERATION_STRUCTURE_STORAGE + SHADER_DEVICE_ADDRESS
  // usage. D3D12 has no separate AS object and allocates its own resource
  // instead; see RID3D12_InitAccelStructure.
  enum RIAccelStructureType_e type;
  uint32_t flags; // RIAccelStructureBuildBits_e snapshot
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkAccelerationStructureKHR handle;
      VkDeviceAddress deviceAddress;
      uint8_t borrowed; /* not owned: dispose leaves the handle alone */
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12Resource *resource;  // owned; ray-tracing storage
      struct RID3D12MAAllocation *allocation; // owned; released after resource
      uint64_t deviceAddress;
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      // Owned. Metal acceleration structures own their memory, so the
      // desc's storage buffer is not used (RIMTLAccelStructure.cpp).
      struct mtlc_acceleration_structure structure;
      uint64_t resourceId; // gpuResourceID, what TLAS instances reference
    } mtl;
#endif
  };
  hash_t cookie;
};

struct RIAccelStructureDesc {

  // Query backing-storage and scratch sizes before RIAccelStructure::init;
  // any out-pointer may be NULL. For BLAS, geometries describes the geometry
  // layout used to compute sizes; the actual vertex/index buffer addresses
  // don't need to be valid until the build command.
  enum RIAccelStructureType_e type;
  uint32_t flags; // RIAccelStructureBuildBits_e
  uint32_t
      geometryOrInstanceNum; // BLAS: geometry count, TLAS: max instance count
  const struct RIAccelGeometryDesc *geometries; // BLAS only; NULL for TLAS
  struct RIBuffer *storage;
  uint64_t storageOffset;
  uint64_t storageSize; // from getMemoryReqs
};

struct RIBuildBlasDesc {
  struct RIAccelStructure *dst;
  struct RIAccelStructure *src; // NULL unless mode==UPDATE
  enum RIAccelBuildMode_e mode;
  const struct RIAccelGeometryDesc *geometries;
  uint32_t geometryNum;
  struct RIBuffer *scratchBuffer;
  uint64_t scratchOffset;
};

// A TLAS instance record: the layout of VkAccelerationStructureInstanceKHR and
// D3D12_RAYTRACING_INSTANCE_DESC. RIWriteAccelInstances puts records into the
// instance buffer, converting them for a backend with another native layout (Metal);
// RIAccelInstanceRecordSize is the per-instance stride of that buffer.
//
// What a ray query reports for an instance, on every backend:
//   * instance index (CandidateInstanceIndex / CommittedInstanceIndex): the
//     record's position in the array the TLAS was built from. Instances a ray
//     cannot see (mask 0 included) still take an index.
//   * instance ID (CommittedInstanceID): the record's 24-bit custom index.
//   * the mask is 8 bits; only the low 8 bits of a ray's mask are portable.
// The record's SBT offset (instance contribution to the hit group index) is
// not available to a ray query on Metal and is dropped there. Keep per-instance
// data a query needs (a material class, say) in a buffer indexed by the
// instance index, written in the same order as the instance records.
struct RIAccelInstance {
  float transform[3][4]; // row-major, object to world
  uint32_t customIndex : 24;
  uint32_t mask : 8;
  uint32_t sbtOffset : 24;
  uint32_t flags : 8;    // RIAccelInstanceBits_e
  uint64_t blasAddress;  // ri_accel_structure_get_device_address
};
_Static_assert(sizeof(struct RIAccelInstance) == 64, "instance records are 64 bytes");

uint32_t RIAccelInstanceRecordSize(struct RIDevice *device);
void RIWriteAccelInstances(struct RIDevice *device, void *dst,
                           const struct RIAccelInstance *instances, uint32_t count);

struct RIBuildTlasDesc {
  struct RIAccelStructure *dst;
  struct RIAccelStructure *src; // NULL unless mode==UPDATE
  enum RIAccelBuildMode_e mode;
  uint32_t instanceNum;
  struct RIBuffer *instanceBuffer; // RIAccelInstance entries
  uint64_t instanceOffset;
  struct RIBuffer *scratchBuffer;
  uint64_t scratchOffset;
};

/* Creates a sampler the caller owns and disposes. On every backend it can be
 * bound both as a discrete named binding and inside a bindless set. Returns an
 * empty sampler (ri_sampler_is_empty) and logs a warning when the active backend
 * cannot provide what `desc` asks for (see RISamplerReduction_e); a failed
 * native creation is logged as an error. */
struct RISampler ri_sampler_create(struct RIDevice *device, const struct RISamplerDesc *desc);
void ri_sampler_dispose(struct RISampler *sampler, struct RIDevice *device);
bool ri_sampler_is_empty(const struct RISampler *sampler);

/* Descriptor builders. `stride`, `raw` and `structured` only matter to D3D12/Metal;
 * pass 0/false when unsure. An empty resource yields an empty descriptor (cookie 0),
 * which ri_program_bind_descriptors skips. */
struct RIDescriptor ri_descriptor_uniform_buffer(struct RIDevice *device, struct RIBuffer *buffer,
                                                 uint64_t offset, uint64_t range, uint32_t stride,
                                                 bool raw, bool structured);
struct RIDescriptor ri_descriptor_storage_buffer(struct RIDevice *device, struct RIBuffer *buffer,
                                                 uint64_t offset, uint64_t range, uint32_t stride,
                                                 bool raw, bool structured);
/* `state` is the state the image is in while sampled: RI_RESOURCE_STATE_SHADER_RESOURCE
 * normally, RI_RESOURCE_STATE_UNORDERED_ACCESS / GENERAL for images kept in GENERAL. */
struct RIDescriptor ri_descriptor_sampled_image(struct RIDevice *device, struct RITextureView *view,
                                                enum RIResourceState_e state);
struct RIDescriptor ri_descriptor_storage_image(struct RIDevice *device, struct RITextureView *view);
struct RIDescriptor ri_descriptor_acceleration_structure(struct RIDevice *device,
                                                         struct RIAccelStructure *as);
struct RIDescriptor ri_descriptor_sampler(struct RIDevice *device, struct RISampler *sampler);

static inline bool ri_descriptor_is_empty(const struct RIDescriptor *descriptor) {
  return descriptor->cookie == 0;
}

#if (DEVICE_IMPL_VULKAN)
VkImageView ri_descriptor_vk_image_view(const struct RIDescriptor *descriptor);
VkBuffer ri_descriptor_vk_buffer(const struct RIDescriptor *descriptor);
VkSampler ri_descriptor_vk_sampler(const struct RIDescriptor *descriptor);
VkAccelerationStructureKHR ri_descriptor_vk_accel(const struct RIDescriptor *descriptor);
VkImageLayout ri_descriptor_vk_layout(const struct RIDescriptor *descriptor);
#endif

int ri_accel_structure_init(struct RIAccelStructure *as, struct RIDevice *device,
                            const struct RIAccelStructureDesc *desc);
void ri_accel_structure_dispose(struct RIAccelStructure *as, struct RIDevice *device);
bool ri_accel_structure_is_empty(const struct RIAccelStructure *as);
uint64_t ri_accel_structure_get_device_address(const struct RIAccelStructure *as,
                                               struct RIDevice *device);
void ri_accel_structure_set_debug_object_name(struct RIAccelStructure *as, struct RIDevice *device,
                                              const char *name);
void ri_accel_structure_desc_get_memory_reqs(const struct RIAccelStructureDesc *desc,
                                             struct RIDevice *device, uint64_t *outStorageSize,
                                             uint64_t *outBuildScratchSize,
                                             uint64_t *outUpdateScratchSize);

#if (DEVICE_IMPL_VULKAN)
/* Wraps an acceleration structure the caller built and owns, so it can be bound
 * through RI. dispose never destroys it. */
struct RIAccelStructure ri_accel_wrap_vk(VkAccelerationStructureKHR handle,
                                         enum RIAccelStructureType_e type);
#endif

#endif
