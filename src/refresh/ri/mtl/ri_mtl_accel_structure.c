// Metal backend: acceleration structures for inline ray queries.
//
// Slang lowers RayQuery to Metal's intersection_query against an
// acceleration_structure<instancing>, so the Standard renderer's radiance
// cascades can trace on Metal once these exist. There are no ray-tracing
// pipelines on this backend; only builds, refits and per-dispatch binding.
//
// Differences from the Vulkan/D3D12 paths:
//   * A Metal acceleration structure owns its memory. The caller's storage
//     buffer (RIAccelStructureDesc::storage) is not used.
//   * A TLAS references its BLASes by gpuResourceID through indirect instance
//     descriptors (RIWriteAccelInstances converts the records), and
//     Metal only makes resident what an encoder names, so every live
//     acceleration structure is kept in device->mtl.accelResidency and declared
//     by each encoder that builds or traces a TLAS.
#include "ri_mtl.h"

#if DEVICE_IMPL_MTL

#include "ri_mtl_internal.h"
#include "ri_buffer.h"
#include "ri_command.h"
#include "ri_descriptor.h"
#include "ri_format.h"
#include "ri_hasher.h"
#include "ri_platform.h"

#include <stdlib.h>
#include <string.h>

// MTLAccelerationStructureUsage
#define kUsageRefit ((mtlc_uinteger)1u << 0)
#define kUsagePreferFastBuild ((mtlc_uinteger)1u << 1)
// MTLAttributeFormatFloat3
#define kAttributeFormatFloat3 ((mtlc_uinteger)30)
// MTLAccelerationStructureInstanceDescriptorTypeIndirect (macOS 14+)
#define kInstanceDescriptorTypeIndirect ((mtlc_uinteger)3)

_Static_assert(sizeof(struct mtlc_indirect_instance_descriptor) == 72,
               "MTLIndirectAccelerationStructureInstanceDescriptor is 72 bytes");

_Static_assert(sizeof(struct RIAccelAabb) == 24, "MTLAxisAlignedBoundingBox is 24 bytes");

// metal-c's release is a plain -release send, so any handle type serves.
static inline void ri_mtl_release_id(void *obj) {
  mtlc_acceleration_structure_release(mtlc_acceleration_structure_from_id(obj));
}

static mtlc_uinteger ri_mtl_accel_usage(uint32_t flags) {
  mtlc_uinteger usage = 0;
  if (flags & RI_ACCEL_BUILD_ALLOW_UPDATE)
    usage |= kUsageRefit;
  if (flags & RI_ACCEL_BUILD_PREFER_FAST_BUILD)
    usage |= kUsagePreferFastBuild;
  return usage;
}

// Owned descriptor; the caller releases it. Must run inside an autorelease
// pool (the geometry array is autoreleased). Buffers may be NULL for a size
// query: Metal sizes a structure from counts and formats alone.
//
// Geometry i of the desc is geometry i of the structure (what the shader's
// geometry index reports), so an entry that cannot be expressed is fatal rather
// than skipped. Triangles: RGB32_SFLOAT positions at any offset and stride,
// unindexed or uint16 / uint32 indexed; no per-geometry transform. AABBs:
// RIAccelAabb records (MTLAxisAlignedBoundingBox has the same layout) at any
// offset, with a stride of at least 24 bytes.
static struct mtlc_primitive_acceleration_structure_descriptor
ri_mtl_blas_descriptor(const struct RIAccelGeometryDesc *geometries, uint32_t count, uint32_t flags) {
  void **objects = count ? (void **)malloc(count * sizeof(void *)) : NULL;
  size_t objectNum = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const struct RIAccelGeometryDesc *g = &geometries[i];
    const bool opaque = (g->flags & RI_ACCEL_GEOMETRY_OPAQUE) != 0;
    const bool allowDuplicates = (g->flags & RI_ACCEL_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION) == 0;
    if (g->type == RI_ACCEL_GEOMETRY_TYPE_AABBS) {
      const struct RIAccelAabbsDesc *a = &g->aabbs;
      const uint32_t stride = a->stride ? a->stride : (uint32_t)sizeof(struct RIAccelAabb);
      RI_Assert(stride >= sizeof(struct RIAccelAabb) && (stride & 3u) == 0 && (a->offset & 3u) == 0,
                "RI MTL: AABB stride/offset must be 4-byte aligned and the stride at least 24");
      struct mtlc_acceleration_structure_bounding_box_geometry_descriptor d =
          mtlc_acceleration_structure_bounding_box_geometry_descriptor_init();
      if (a->buffer)
        mtlc_acceleration_structure_bounding_box_geometry_descriptor_set_bounding_box_buffer(
            d, a->buffer->mtl.buffer);
      mtlc_acceleration_structure_bounding_box_geometry_descriptor_set_bounding_box_buffer_offset(
          d, a->offset);
      mtlc_acceleration_structure_bounding_box_geometry_descriptor_set_bounding_box_stride(d,
                                                                                           stride);
      mtlc_acceleration_structure_bounding_box_geometry_descriptor_set_bounding_box_count(d,
                                                                                          a->num);
      mtlc_acceleration_structure_bounding_box_geometry_descriptor_set_opaque(d, opaque);
      mtlc_acceleration_structure_bounding_box_geometry_descriptor_set_allow_duplicate_intersection_function_invocation(
          d, allowDuplicates);
      objects[objectNum++] = d.obj;
      continue;
    }
    if (g->type != RI_ACCEL_GEOMETRY_TYPE_TRIANGLES) {
      RI_Fatal("Graphics", "RI MTL: unknown BLAS geometry type %u", (unsigned)g->type);
      continue;
    }
    const struct RIAccelTrianglesDesc *t = &g->triangles;
    if (t->vertexFormat != RI_FORMAT_RGB32_SFLOAT)
      RI_Error("Graphics", false, "RI MTL: BLAS vertex format %u is not RGB32_SFLOAT",
                (unsigned)t->vertexFormat);
    RI_Assert(!t->transformBuffer, "RI MTL: BLAS geometry transforms are not supported");
    struct mtlc_acceleration_structure_triangle_geometry_descriptor d =
        mtlc_acceleration_structure_triangle_geometry_descriptor_init();
    if (t->vertexBuffer)
      mtlc_acceleration_structure_triangle_geometry_descriptor_set_vertex_buffer(
          d, t->vertexBuffer->mtl.buffer);
    mtlc_acceleration_structure_triangle_geometry_descriptor_set_vertex_buffer_offset(
        d, t->vertexOffset);
    mtlc_acceleration_structure_triangle_geometry_descriptor_set_vertex_stride(d, t->vertexStride);
    mtlc_acceleration_structure_triangle_geometry_descriptor_set_vertex_format(
        d, kAttributeFormatFloat3);
    uint32_t triangleCount = t->vertexNum / 3;
    // Indexed when there is an index buffer, as on Vulkan; a size query names
    // no buffers, so there the index count alone says so.
    if (t->indexBuffer || (!t->vertexBuffer && t->indexNum)) {
      if (t->indexBuffer)
        mtlc_acceleration_structure_triangle_geometry_descriptor_set_index_buffer(
            d, t->indexBuffer->mtl.buffer);
      mtlc_acceleration_structure_triangle_geometry_descriptor_set_index_buffer_offset(
          d, t->indexOffset);
      mtlc_acceleration_structure_triangle_geometry_descriptor_set_index_type(
          d, t->indexType == RI_INDEX_TYPE_16 ? MTLC_INDEX_TYPE_UINT16 : MTLC_INDEX_TYPE_UINT32);
      triangleCount = t->indexNum / 3;
    }
    mtlc_acceleration_structure_triangle_geometry_descriptor_set_triangle_count(d, triangleCount);
    mtlc_acceleration_structure_triangle_geometry_descriptor_set_opaque(d, opaque);
    mtlc_acceleration_structure_triangle_geometry_descriptor_set_allow_duplicate_intersection_function_invocation(
        d, allowDuplicates);
    objects[objectNum++] = d.obj;
  }
  // The array retains its elements, so the init references are dropped now.
  struct ns_array array = ns_array_with_objects(objects, objectNum);
  for (size_t i = 0; i < objectNum; ++i)
    ri_mtl_release_id(objects[i]);
  free(objects);
  struct mtlc_primitive_acceleration_structure_descriptor desc =
      mtlc_primitive_acceleration_structure_descriptor_init();
  mtlc_primitive_acceleration_structure_descriptor_set_geometry_descriptors(desc, array);
  mtlc_primitive_acceleration_structure_descriptor_set_usage(desc, ri_mtl_accel_usage(flags));
  return desc;
}

// Owned descriptor; the caller releases it. instanceBuffer may be NULL for a
// size query.
static struct mtlc_instance_acceleration_structure_descriptor
ri_mtl_tlas_descriptor(const struct RIBuffer *instanceBuffer, uint64_t offset, uint32_t count,
                       uint32_t flags) {
  struct mtlc_instance_acceleration_structure_descriptor desc =
      mtlc_instance_acceleration_structure_descriptor_init();
  mtlc_instance_acceleration_structure_descriptor_set_instance_descriptor_type(
      desc, kInstanceDescriptorTypeIndirect);
  mtlc_instance_acceleration_structure_descriptor_set_instance_descriptor_stride(
      desc, sizeof(struct mtlc_indirect_instance_descriptor));
  if (instanceBuffer)
    mtlc_instance_acceleration_structure_descriptor_set_instance_descriptor_buffer(
        desc, instanceBuffer->mtl.buffer);
  mtlc_instance_acceleration_structure_descriptor_set_instance_descriptor_buffer_offset(desc,
                                                                                        offset);
  mtlc_instance_acceleration_structure_descriptor_set_instance_count(desc, count);
  mtlc_instance_acceleration_structure_descriptor_set_usage(desc, ri_mtl_accel_usage(flags));
  return desc;
}

static void ri_mtl_accel_residency_add(struct RIDevice *device, void *obj) {
  struct RIMTLResidency *r = device->mtl.accelResidency;
  if (!r || !obj || hmgeti(r->index, obj) >= 0)
    return;
  hmput(r->index, obj, (uint32_t)arrlenu(r->objects));
  arrput(r->objects, obj);
}

static void ri_mtl_accel_residency_remove(struct RIDevice *device, void *obj) {
  struct RIMTLResidency *r = device->mtl.accelResidency;
  if (!r || !obj)
    return;
  const ptrdiff_t it = hmgeti(r->index, obj);
  if (it < 0)
    return;
  const uint32_t pos = r->index[it].value;
  void *last = arrlast(r->objects);
  r->objects[pos] = last;
  hmput(r->index, last, pos);
  (void)arrpop(r->objects);
  (void)hmdel(r->index, obj);
}

void RIMTL_AccelStructureGetMemoryReqs(struct RIDevice *device,
                                       const struct RIAccelStructureDesc *desc,
                                       uint64_t *outStorageSize, uint64_t *outBuildScratchSize,
                                       uint64_t *outUpdateScratchSize) {
  if (outStorageSize)
    *outStorageSize = 0;
  if (outBuildScratchSize)
    *outBuildScratchSize = 0;
  if (outUpdateScratchSize)
    *outUpdateScratchSize = 0;
  if (!desc || !device->accelerationStructureEnabled)
    return;
  void *arp = RI_MTL_POOL_PUSH();
  struct mtlc_acceleration_structure_sizes sizes = {0};
  if (desc->type == RI_ACCEL_STRUCTURE_TYPE_TOP_LEVEL) {
    struct mtlc_instance_acceleration_structure_descriptor d =
        ri_mtl_tlas_descriptor(NULL, 0, desc->geometryOrInstanceNum, desc->flags);
    sizes = mtlc_device_acceleration_structure_sizes_with_descriptor(device->mtl.device, d.obj);
    mtlc_instance_acceleration_structure_descriptor_release(d);
  } else {
    struct mtlc_primitive_acceleration_structure_descriptor d =
        ri_mtl_blas_descriptor(desc->geometries, desc->geometryOrInstanceNum, desc->flags);
    sizes = mtlc_device_acceleration_structure_sizes_with_descriptor(device->mtl.device, d.obj);
    mtlc_primitive_acceleration_structure_descriptor_release(d);
  }
  RI_MTL_POOL_POP(arp);
  if (outStorageSize)
    *outStorageSize = sizes.acceleration_structure_size;
  if (outBuildScratchSize)
    *outBuildScratchSize = sizes.build_scratch_buffer_size;
  if (outUpdateScratchSize)
    *outUpdateScratchSize = sizes.refit_scratch_buffer_size;
}

int RIMTL_InitAccelStructure(struct RIDevice *device, struct RIAccelStructure *as,
                             const struct RIAccelStructureDesc *desc) {
  if (!desc || !device->accelerationStructureEnabled)
    return RI_FAIL;
  uint64_t size = desc->storageSize;
  if (size == 0)
    RIMTL_AccelStructureGetMemoryReqs(device, desc, &size, NULL, NULL);
  if (size == 0)
    return RI_FAIL;
  void *arp = RI_MTL_POOL_PUSH();
  as->mtl.structure = mtlc_device_new_acceleration_structure_with_size(device->mtl.device, size);
  if (mtlc_acceleration_structure_is_nil(as->mtl.structure)) {
    RI_Error("Graphics", false, "RI MTL: could not allocate a %llu-byte acceleration structure",
              (unsigned long long)size);
    RI_MTL_POOL_POP(arp);
    return RI_FAIL;
  }
  as->mtl.resourceId = mtlc_acceleration_structure_gpu_resource_id(as->mtl.structure).impl;
  ri_mtl_accel_residency_add(device, as->mtl.structure.obj);
  as->type = desc->type;
  as->flags = desc->flags;
  as->cookie = hash_random();
  RI_MTL_POOL_POP(arp);
  return RI_SUCCESS;
}

void RIMTL_DisposeAccelStructure(struct RIDevice *device, struct RIAccelStructure *as) {
  if (!mtlc_acceleration_structure_is_nil(as->mtl.structure)) {
    ri_mtl_accel_residency_remove(device, as->mtl.structure.obj);
    mtlc_acceleration_structure_release(as->mtl.structure);
  }
  memset(&as->mtl, 0, sizeof(as->mtl));
  as->cookie = 0;
}

void RIMTL_SetAccelStructureDebugName(struct RIDevice *device, struct RIAccelStructure *as,
                                      const char *name) {
  (void)device;
  if (mtlc_acceleration_structure_is_nil(as->mtl.structure) || !name)
    return;
  void *arp = RI_MTL_POOL_PUSH();
  mtlc_acceleration_structure_set_label(as->mtl.structure, ri_mtl_str(name));
  RI_MTL_POOL_POP(arp);
}

void RIMTL_BuildBlas(struct RIDevice *device, struct RICmd *cmd,
                     const struct RIBuildBlasDesc *descs, uint32_t numDescs) {
  (void)device;
  if (!numDescs)
    return;
  void *arp = RI_MTL_POOL_PUSH();
  struct mtlc_acceleration_structure_command_encoder enc = RIMTL_AccelEncoder(cmd);
  for (uint32_t i = 0; i < numDescs; ++i) {
    const struct RIBuildBlasDesc *b = &descs[i];
    if (!b->dst || mtlc_acceleration_structure_is_nil(b->dst->mtl.structure) || !b->scratchBuffer)
      continue;
    struct mtlc_primitive_acceleration_structure_descriptor d =
        ri_mtl_blas_descriptor(b->geometries, b->geometryNum, b->dst->flags);
    if (b->mode == RI_ACCEL_BUILD_MODE_UPDATE && b->src &&
        !mtlc_acceleration_structure_is_nil(b->src->mtl.structure))
      mtlc_acceleration_structure_command_encoder_refit(enc, b->src->mtl.structure, d.obj,
                                                        b->dst->mtl.structure,
                                                        b->scratchBuffer->mtl.buffer,
                                                        b->scratchOffset);
    else
      mtlc_acceleration_structure_command_encoder_build(enc, b->dst->mtl.structure, d.obj,
                                                        b->scratchBuffer->mtl.buffer,
                                                        b->scratchOffset);
    mtlc_primitive_acceleration_structure_descriptor_release(d);
  }
  RI_MTL_POOL_POP(arp);
}

void RIMTL_BuildTlas(struct RIDevice *device, struct RICmd *cmd,
                     const struct RIBuildTlasDesc *descs, uint32_t numDescs) {
  if (!numDescs)
    return;
  void *arp = RI_MTL_POOL_PUSH();
  struct mtlc_acceleration_structure_command_encoder enc = RIMTL_AccelEncoder(cmd);
  // The instances name their BLASes by resource ID: make them all resident
  // (and visible to hazard tracking) for the build.
  const struct RIMTLResidency *r = device->mtl.accelResidency;
  if (r && arrlenu(r->objects) != 0)
    mtlc_acceleration_structure_command_encoder_use_resources(enc, r->objects,
                                                              arrlenu(r->objects),
                                                              MTLC_RESOURCE_USAGE_READ);
  for (uint32_t i = 0; i < numDescs; ++i) {
    const struct RIBuildTlasDesc *b = &descs[i];
    if (!b->dst || mtlc_acceleration_structure_is_nil(b->dst->mtl.structure) || !b->scratchBuffer ||
        !b->instanceBuffer)
      continue;
    struct mtlc_instance_acceleration_structure_descriptor d =
        ri_mtl_tlas_descriptor(b->instanceBuffer, b->instanceOffset, b->instanceNum, b->dst->flags);
    if (b->mode == RI_ACCEL_BUILD_MODE_UPDATE && b->src &&
        !mtlc_acceleration_structure_is_nil(b->src->mtl.structure))
      mtlc_acceleration_structure_command_encoder_refit(enc, b->src->mtl.structure, d.obj,
                                                        b->dst->mtl.structure,
                                                        b->scratchBuffer->mtl.buffer,
                                                        b->scratchOffset);
    else
      mtlc_acceleration_structure_command_encoder_build(enc, b->dst->mtl.structure, d.obj,
                                                        b->scratchBuffer->mtl.buffer,
                                                        b->scratchOffset);
    mtlc_instance_acceleration_structure_descriptor_release(d);
  }
  RI_MTL_POOL_POP(arp);
}

void RIMTL_WriteAccelInstances(void *dst, const struct RIAccelInstance *instances,
                               uint32_t count) {
  struct mtlc_indirect_instance_descriptor *out = (struct mtlc_indirect_instance_descriptor *)dst;
  for (uint32_t i = 0; i < count; ++i) {
    const struct RIAccelInstance *s = &instances[i];
    struct mtlc_indirect_instance_descriptor d;
    memset(&d, 0, sizeof(d));
    // MTLPackedFloat4x3 is column-major: column c holds row entries m[0..2][c].
    for (int c = 0; c < 4; ++c)
      for (int r = 0; r < 3; ++r)
        d.transformation_matrix[c][r] = s->transform[r][c];
    // The instance flag bits match MTLAccelerationStructureInstanceOptions:
    // cull disable 1, flip facing / front counter-clockwise 2, opaque 4,
    // non-opaque 8.
    d.options = s->flags & 0xFu;
    d.mask = s->mask;
    d.intersection_function_table_offset = 0;
    // Slang lowers InstanceID() to the user instance ID.
    d.user_id = s->customIndex;
    d.acceleration_structure_id.impl = s->blasAddress; // getDeviceAddress = gpuResourceID
    memcpy(&out[i], &d, sizeof(d));
  }
}

#endif // DEVICE_IMPL_MTL
