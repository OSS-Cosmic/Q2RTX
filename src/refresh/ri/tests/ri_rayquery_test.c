/* End-to-end check of acceleration structures and inline ray queries in a compute
 * shader, on a real device. `ri_rayquery_test` runs on Vulkan, `ri_rayquery_test
 * metal` on Metal. Every result is read back and compared.
 *
 * Covered:
 *   - triangle BLASes: unindexed, uint16 indexed and uint32 indexed, with a vertex
 *     stride / vertex offset / index offset, and a BLAS with two geometries;
 *   - a procedural (AABB) BLAS with a stride and offset, intersected in the shader
 *     (a sphere per box) and committed with CommitProceduralPrimitiveHit;
 *   - a TLAS with several instances: closest-hit distance, instance index,
 *     instance custom index, primitive index, geometry index, barycentrics, a
 *     rotated + scaled instance transform, tMin / tMax;
 *   - instance masks (including an instance with mask 0, which still takes an
 *     instance index);
 *   - non-opaque triangles resolved by an alpha-test rule in the Proceed() loop,
 *     mixed with FORCE_OPAQUE / FORCE_NON_OPAQUE instances and RAY_FLAG_FORCE_OPAQUE;
 *   - two TLASes bound to one program under two names;
 *   - a per-instance class side buffer indexed by the instance index;
 *   - a second frame: one BLAS refitted, one TLAS rebuilt with a different
 *     instance list, the other TLAS refitted;
 *   - a second compute program after the ray query in the same command buffer,
 *     behind a copy (a new encoder on Metal), whose buffers take the Metal buffer
 *     indices the acceleration structures had.
 *
 * Exit codes: 0 pass, 1 fail, 77 skipped (no adapter, or no ray query on it). */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_program.h"
#include "ri_program_helpers.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"
#include "ri_timeline.h"
#include "ri_types.h"

static int g_errors;

static void log_sink(enum RILogLevel_e level, const char *message, void *user) {
  (void)user;
  static const char *names[] = {"info", "warn", "error", "fatal"};
  if (level >= RI_LOG_WARNING)
    fprintf(stderr, "[ri %s] %s\n", names[level], message);
  if (level >= RI_LOG_ERROR)
    g_errors++;
  if (level == RI_LOG_FATAL)
    exit(1);
}

static void *load_shader(void *user, const char *name, size_t *outSize) {
  (void)user;
  char path[1024];
  snprintf(path, sizeof(path), "%s/%s", RI_TEST_SHADER_DIR, name);
  *outSize = 0;
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  fseek(f, 0, SEEK_END);
  const long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *data = len > 0 ? malloc((size_t)len) : NULL;
  if (data && fread(data, 1, (size_t)len, f) == (size_t)len)
    *outSize = (size_t)len;
  fclose(f);
  return data;
}

#define CHECK(cond, ...)                                      \
  do {                                                        \
    if (!(cond)) {                                            \
      fprintf(stderr, "ri_rayquery_test: FAIL: " __VA_ARGS__); \
      fprintf(stderr, "\n");                                  \
      return 1;                                               \
    }                                                         \
  } while (0)

/* --- shader-side layouts (ri_rayquery_test.slang) --- */

struct RayIn {
  float origin[3], tMin;
  float dir[3], tMax;
  uint32_t mask, tlas, flags, pad;
};

struct HitOut {
  float t;
  uint32_t kind, instanceIndex, instanceId, primitive;
  float baryU, baryV;
  uint32_t cls, candidates, rejected, candidateTrace, geometry;
};

enum { KIND_MISS = 0, KIND_TRIANGLE = 1, KIND_PROCEDURAL = 2 };
enum { CLASS_OPAQUE = 0, CLASS_MASKED = 1, CLASS_PARTICLE = 2, CLASS_SPHERE = 3 };
enum { TLAS_SCENE = 0, TLAS_EFFECTS = 1 };
#define RAY_FLAG_FORCE_OPAQUE 0x01u
#define NONE 0xffffffffu
#define ANY 0xfffffffeu /* expected field is not checked */

struct Instance {
  struct RIAccelStructure *blas;
  float x, y, z;
  uint32_t mask, customIndex, flags, cls;
  bool rotated; /* rotate 90 degrees about Z and scale X/Y by 0.5 */
};

struct Expect {
  float x, y;
  uint32_t mask, tlas, flags;
  float tMin, tMax;
  /* expected */
  uint32_t kind;
  float t;
  uint32_t instanceIndex, instanceId, primitive, geometry;
  float baryU, baryV;
  uint32_t cls, candidates, rejected, candidateTrace;
  const char *what;
};

#define MAX_RAYS 64
#define MAX_INSTANCES 16
#define RAY_Z (-10.0f)

struct Accel {
  struct RIAccelStructure as;
  struct RIBuffer storage; /* Vulkan / D3D12 only: Metal structures own their memory */
  uint64_t buildScratch, updateScratch;
};

static struct RIDevice g_device;
static bool g_metal;

static struct RIBuffer make_buffer(uint64_t size, uint32_t usage, enum RIMemoryLocation_e location,
                                   uint64_t alignment, const char *name) {
  struct RIBufferDesc desc = {0};
  desc.size = size;
  desc.usage = usage;
  desc.location = location;
  desc.alignment = alignment;
  struct RIBuffer buffer = ri_buffer_create(&g_device, &desc, 0);
  if (!ri_buffer_is_empty(&buffer))
    ri_buffer_set_debug_object_name(&buffer, &g_device, name);
  return buffer;
}

static int make_accel(struct Accel *a, enum RIAccelStructureType_e type, uint32_t flags,
                      const struct RIAccelGeometryDesc *geometries, uint32_t count,
                      const char *name) {
  memset(a, 0, sizeof(*a));
  struct RIAccelStructureDesc desc = {0};
  desc.type = type;
  desc.flags = flags;
  desc.geometryOrInstanceNum = count;
  desc.geometries = geometries;
  uint64_t storageSize = 0;
  ri_accel_structure_desc_get_memory_reqs(&desc, &g_device, &storageSize, &a->buildScratch,
                                          &a->updateScratch);
  CHECK(storageSize && a->buildScratch, "%s: memory requirements %llu / %llu", name,
        (unsigned long long)storageSize, (unsigned long long)a->buildScratch);
  /* Metal may report that a refit needs no scratch memory at all. */
  if ((flags & RI_ACCEL_BUILD_ALLOW_UPDATE) && !g_metal)
    CHECK(a->updateScratch, "%s: no update scratch size", name);
  if (!g_metal) {
    a->storage = make_buffer(storageSize,
                             RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE |
                                 RI_BUFFER_USAGE_DEVICE_ADDRESS,
                             RI_MEMORY_DEVICE, 0, name);
    CHECK(!ri_buffer_is_empty(&a->storage), "%s: storage buffer", name);
    desc.storage = &a->storage;
  }
  desc.storageSize = storageSize;
  CHECK(ri_accel_structure_init(&a->as, &g_device, &desc) == RI_SUCCESS, "%s: init", name);
  ri_accel_structure_set_debug_object_name(&a->as, &g_device, name);
  CHECK(ri_accel_structure_get_device_address(&a->as, &g_device) != 0, "%s: no address", name);
  return 0;
}

static void dispose_accel(struct Accel *a) {
  ri_accel_structure_dispose(&a->as, &g_device);
  ri_buffer_dispose(&a->storage, &g_device);
}

static void write_instances(struct RIBuffer *buffer, uint64_t offset, const struct Instance *list,
                            uint32_t count) {
  struct RIAccelInstance records[MAX_INSTANCES];
  memset(records, 0, sizeof(records));
  for (uint32_t i = 0; i < count; i++) {
    const struct Instance *in = &list[i];
    struct RIAccelInstance *r = &records[i];
    if (in->rotated) {
      /* world = (-0.5 * y, 0.5 * x, z) + translation */
      r->transform[0][1] = -0.5f;
      r->transform[1][0] = 0.5f;
      r->transform[2][2] = 1.0f;
    } else {
      r->transform[0][0] = r->transform[1][1] = r->transform[2][2] = 1.0f;
    }
    r->transform[0][3] = in->x;
    r->transform[1][3] = in->y;
    r->transform[2][3] = in->z;
    r->customIndex = in->customIndex;
    r->mask = in->mask;
    r->sbtOffset = 0;
    r->flags = in->flags;
    r->blasAddress = ri_accel_structure_get_device_address(in->blas, &g_device);
  }
  RIWriteAccelInstances(&g_device, (uint8_t *)buffer->mappedAddress + offset, records, count);
  ri_buffer_flush_mapped_range(buffer, &g_device, 0, 0);
}

static bool near(float a, float b) { return fabsf(a - b) <= 2e-3f; }

static int check_hits(const char *frame, const struct Expect *expect, uint32_t count,
                      const struct HitOut *hits) {
  int failures = 0;
  const bool verbose = getenv("RI_RAYQUERY_VERBOSE") != NULL;
  for (uint32_t i = 0; i < count; i++) {
    const struct Expect *e = &expect[i];
    const struct HitOut *h = &hits[i];
    if (verbose)
      printf("%s ray %2u: kind %u t %8.4f instance %2d id %8d prim %2d geom %2d bary %.4f %.4f "
             "class %2d candidates %u rejected %u  (%s)\n",
             frame, i, h->kind, h->t, (int)h->instanceIndex, (int)h->instanceId, (int)h->primitive,
             (int)h->geometry, h->baryU, h->baryV, (int)h->cls, h->candidates, h->rejected, e->what);
    bool ok = h->kind == e->kind;
    if (e->kind == KIND_MISS) {
      ok = ok && h->instanceIndex == NONE && h->t < 0.0f;
    } else {
      ok = ok && near(h->t, e->t) && h->instanceIndex == e->instanceIndex &&
           h->instanceId == e->instanceId && h->primitive == e->primitive &&
           h->geometry == e->geometry && h->cls == e->cls;
      if (e->kind == KIND_TRIANGLE)
        ok = ok && near(h->baryU, e->baryU) && near(h->baryV, e->baryV);
    }
    ok = ok && h->candidates == e->candidates && h->rejected == e->rejected;
    if (e->candidateTrace != ANY)
      ok = ok && h->candidateTrace == e->candidateTrace;
    if (!ok) {
      failures++;
      fprintf(stderr,
              "ri_rayquery_test: FAIL: %s ray %u (%s)\n"
              "    got      kind %u t %.4f instance %d id %d prim %d geom %d bary %.4f %.4f "
              "class %d candidates %u rejected %u trace %#x\n"
              "    expected kind %u t %.4f instance %d id %d prim %d geom %d bary %.4f %.4f "
              "class %d candidates %u rejected %u trace %#x\n",
              frame, i, e->what, h->kind, h->t, (int)h->instanceIndex, (int)h->instanceId,
              (int)h->primitive, (int)h->geometry, h->baryU, h->baryV, (int)h->cls, h->candidates,
              h->rejected, h->candidateTrace, e->kind, e->t, (int)e->instanceIndex,
              (int)e->instanceId, (int)e->primitive, (int)e->geometry, e->baryU, e->baryV,
              (int)e->cls, e->candidates, e->rejected, e->candidateTrace);
    }
  }
  return failures;
}

/* Candidate trace the shader records: (instance index << 8 | class) + 1. */
#define TRACE(instance, cls) ((((uint32_t)(instance) << 8) | (uint32_t)(cls)) + 1u)

#define HIT_TRI(x, y, mask, tlas, flags, tMin, tMax, t, inst, id, prim, geom, u, v, cls, cand, rej, \
                trace, what)                                                                        \
  { x, y, mask, tlas, flags, tMin, tMax, KIND_TRIANGLE, t, inst, id, prim, geom, u, v, cls, cand,   \
    rej, trace, what }
#define HIT_BOX(x, y, tlas, t, inst, id, prim, cls, cand, rej, trace, what)                         \
  { x, y, 0xff, tlas, 0, 0.0f, 100.0f, KIND_PROCEDURAL, t, inst, id, prim, 0, 0, 0, cls, cand, rej, \
    trace, what }
#define MISS(x, y, mask, tlas, tMin, tMax, cand, rej, trace, what)                                  \
  { x, y, mask, tlas, 0, tMin, tMax, KIND_MISS, -1.0f, NONE, NONE, NONE, NONE, 0, 0, NONE, cand,    \
    rej, trace, what }

int main(int argc, char **argv) {
  ri_set_log_sink(log_sink, NULL);
  ri_set_shader_loader(load_shader, NULL);

  g_metal = argc > 1 && strcmp(argv[1], "metal") == 0;
  const char *api = g_metal ? "metal" : "vulkan";

  struct RIBackendInit backend;
  memset(&backend, 0, sizeof(backend));
  backend.applicationName = "ri_rayquery_test";
  if (g_metal) {
#if (DEVICE_IMPL_MTL)
    backend.api = RI_DEVICE_API_MTL;
    backend.mtl.enableValidation = 1;
#else
    fprintf(stderr, "ri_rayquery_test: SKIP: built without the Metal backend\n");
    return 77;
#endif
  } else {
#if (DEVICE_IMPL_VULKAN)
    backend.api = RI_DEVICE_API_VK;
    backend.vk.enableValidationLayer = 1;
#else
    fprintf(stderr, "ri_rayquery_test: SKIP: built without the Vulkan backend\n");
    return 77;
#endif
  }
  if (InitRIRenderer(&backend) != RI_SUCCESS) {
    fprintf(stderr, "ri_rayquery_test: SKIP: no %s instance\n", api);
    return 77;
  }

  uint32_t adapterCount = 0;
  EnumerateRIAdapters(NULL, &adapterCount);
  if (adapterCount == 0) {
    fprintf(stderr, "ri_rayquery_test: SKIP: no %s adapter\n", api);
    ShutdownRIRenderer();
    return 77;
  }
  struct RIPhysicalAdapter *adapters =
      (struct RIPhysicalAdapter *)calloc(adapterCount, sizeof(*adapters));
  EnumerateRIAdapters(adapters, &adapterCount);
  if (!adapters[0].isRayQuerySupported) {
    fprintf(stderr, "ri_rayquery_test: SKIP: %s adapter '%s' has no ray query\n", api,
            adapters[0].name);
    ShutdownRIRenderer();
    return 77;
  }

  memset(&g_device, 0, sizeof(g_device));
  struct RIDeviceDesc deviceDesc;
  memset(&deviceDesc, 0, sizeof(deviceDesc));
  deviceDesc.physicalAdapter = &adapters[0];
  deviceDesc.requestRayTracing = 1;
  deviceDesc.requestRayQuery = 1;
  if (ri_device_init(&g_device, &deviceDesc) != RI_SUCCESS || !RIDeviceIsValid(&g_device)) {
    fprintf(stderr, "ri_rayquery_test: SKIP: adapter 0 cannot create an RI device\n");
    ShutdownRIRenderer();
    return 77;
  }
  if (!g_device.rayQueryEnabled || !g_device.accelerationStructureEnabled) {
    fprintf(stderr, "ri_rayquery_test: SKIP: the %s device did not enable ray query\n", api);
    ri_device_dispose(&g_device);
    ShutdownRIRenderer();
    return 77;
  }
  g_errors = 0; /* from here on any RI error or validation message fails the test */

  const uint32_t inputUsage =
      RI_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPT | RI_BUFFER_USAGE_DEVICE_ADDRESS;

  /* --- geometry ---
   * Quad: 16-byte vertices behind one unused vertex, uint16 indices behind two
   * unused indices. Triangle 0 is (v0 v1 v2), the half with x > y; triangle 1 is
   * (v0 v2 v3). */
  struct RIBuffer quadVertices = make_buffer(5 * 16, inputUsage, RI_MEMORY_HOST_UPLOAD, 0, "quad.vb");
  struct RIBuffer quadIndices = make_buffer(8 * 2, inputUsage, RI_MEMORY_HOST_UPLOAD, 0, "quad.ib");
  /* Two triangles for a two-geometry BLAS: 12-byte vertices, geometry 0 is uint32
   * indexed (0,0) (2,0) (0,2); geometry 1 is unindexed (0,0) (-2,0) (0,-2). */
  struct RIBuffer pairVertices = make_buffer(6 * 12, inputUsage, RI_MEMORY_HOST_UPLOAD, 0, "pair.vb");
  struct RIBuffer pairIndices = make_buffer(3 * 4, inputUsage, RI_MEMORY_HOST_UPLOAD, 0, "pair.ib");
  /* A single unindexed triangle that frame 2 moves and refits. */
  struct RIBuffer dynVertices = make_buffer(3 * 12, inputUsage, RI_MEMORY_HOST_UPLOAD, 0, "dyn.vb");
  /* Two boxes, 32-byte records behind one unused record. */
  struct RIBuffer boxes = make_buffer(3 * 32, inputUsage, RI_MEMORY_HOST_UPLOAD, 0, "boxes");
  CHECK(quadVertices.mappedAddress && quadIndices.mappedAddress && pairVertices.mappedAddress &&
            pairIndices.mappedAddress && dynVertices.mappedAddress && boxes.mappedAddress,
        "geometry buffers");
  {
    const float qv[5][4] = {{9, 9, 9, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {1, 1, 0, 0}, {-1, 1, 0, 0}};
    const uint16_t qi[8] = {3, 3, 0, 1, 2, 0, 2, 3};
    const float pv[6][3] = {{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {0, 0, 0}, {-2, 0, 0}, {0, -2, 0}};
    const uint32_t pi[3] = {0, 1, 2};
    const float dv[3][3] = {{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}};
    struct BoxRecord {
      struct RIAccelAabb box;
      float pad[2];
    } bx[3] = {{{50, 50, 50, 60, 60, 60}, {0, 0}},
               {{-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f}, {0, 0}},
               {{-0.25f, 1.75f, -0.25f, 0.25f, 2.25f, 0.25f}, {0, 0}}};
    memcpy(quadVertices.mappedAddress, qv, sizeof(qv));
    memcpy(quadIndices.mappedAddress, qi, sizeof(qi));
    memcpy(pairVertices.mappedAddress, pv, sizeof(pv));
    memcpy(pairIndices.mappedAddress, pi, sizeof(pi));
    memcpy(dynVertices.mappedAddress, dv, sizeof(dv));
    memcpy(boxes.mappedAddress, bx, sizeof(bx));
  }

  struct RIAccelGeometryDesc quadGeometry = {0};
  quadGeometry.type = RI_ACCEL_GEOMETRY_TYPE_TRIANGLES;
  quadGeometry.flags = RI_ACCEL_GEOMETRY_OPAQUE;
  quadGeometry.triangles.vertexBuffer = &quadVertices;
  quadGeometry.triangles.vertexOffset = 16;
  quadGeometry.triangles.vertexNum = 4;
  quadGeometry.triangles.vertexStride = 16;
  quadGeometry.triangles.vertexFormat = RI_FORMAT_RGB32_SFLOAT;
  quadGeometry.triangles.indexBuffer = &quadIndices;
  quadGeometry.triangles.indexOffset = 4;
  quadGeometry.triangles.indexNum = 6;
  quadGeometry.triangles.indexType = RI_INDEX_TYPE_16;
  struct RIAccelGeometryDesc quadAlphaGeometry = quadGeometry; /* same data, non-opaque */
  quadAlphaGeometry.flags = RI_ACCEL_GEOMETRY_NONE;

  struct RIAccelGeometryDesc pairGeometry[2];
  memset(pairGeometry, 0, sizeof(pairGeometry));
  pairGeometry[0].type = RI_ACCEL_GEOMETRY_TYPE_TRIANGLES;
  pairGeometry[0].flags = RI_ACCEL_GEOMETRY_OPAQUE;
  pairGeometry[0].triangles.vertexBuffer = &pairVertices;
  pairGeometry[0].triangles.vertexNum = 3;
  pairGeometry[0].triangles.vertexStride = 12;
  pairGeometry[0].triangles.vertexFormat = RI_FORMAT_RGB32_SFLOAT;
  pairGeometry[0].triangles.indexBuffer = &pairIndices;
  pairGeometry[0].triangles.indexNum = 3;
  pairGeometry[0].triangles.indexType = RI_INDEX_TYPE_32;
  pairGeometry[1].type = RI_ACCEL_GEOMETRY_TYPE_TRIANGLES;
  pairGeometry[1].flags = RI_ACCEL_GEOMETRY_OPAQUE;
  pairGeometry[1].triangles.vertexBuffer = &pairVertices;
  pairGeometry[1].triangles.vertexOffset = 3 * 12;
  pairGeometry[1].triangles.vertexNum = 3;
  pairGeometry[1].triangles.vertexStride = 12;
  pairGeometry[1].triangles.vertexFormat = RI_FORMAT_RGB32_SFLOAT;

  struct RIAccelGeometryDesc dynGeometry = {0};
  dynGeometry.type = RI_ACCEL_GEOMETRY_TYPE_TRIANGLES;
  dynGeometry.flags = RI_ACCEL_GEOMETRY_OPAQUE;
  dynGeometry.triangles.vertexBuffer = &dynVertices;
  dynGeometry.triangles.vertexNum = 3;
  dynGeometry.triangles.vertexStride = 12;
  dynGeometry.triangles.vertexFormat = RI_FORMAT_RGB32_SFLOAT;

  struct RIAccelGeometryDesc boxGeometry = {0};
  boxGeometry.type = RI_ACCEL_GEOMETRY_TYPE_AABBS;
  boxGeometry.flags = RI_ACCEL_GEOMETRY_OPAQUE;
  boxGeometry.aabbs.buffer = &boxes;
  boxGeometry.aabbs.offset = 32;
  boxGeometry.aabbs.num = 2;
  boxGeometry.aabbs.stride = 32;

  /* --- acceleration structures --- */
  enum { SCENE_MAX = 11, EFFECTS_MAX = 2 };
  struct Accel quad, quadAlpha, pair, dyn, box, scene, effects;
  if (make_accel(&quad, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_TRACE,
                 &quadGeometry, 1, "blas.quad") ||
      make_accel(&quadAlpha, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_TRACE,
                 &quadAlphaGeometry, 1, "blas.quadAlpha") ||
      make_accel(&pair, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_TRACE,
                 pairGeometry, 2, "blas.pair") ||
      make_accel(&dyn, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL,
                 RI_ACCEL_BUILD_ALLOW_UPDATE | RI_ACCEL_BUILD_PREFER_FAST_BUILD, &dynGeometry, 1,
                 "blas.dyn") ||
      make_accel(&box, RI_ACCEL_STRUCTURE_TYPE_BOTTOM_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_TRACE,
                 &boxGeometry, 1, "blas.box") ||
      make_accel(&scene, RI_ACCEL_STRUCTURE_TYPE_TOP_LEVEL, RI_ACCEL_BUILD_PREFER_FAST_TRACE, NULL,
                 SCENE_MAX, "tlas.scene") ||
      make_accel(&effects, RI_ACCEL_STRUCTURE_TYPE_TOP_LEVEL,
                 RI_ACCEL_BUILD_ALLOW_UPDATE | RI_ACCEL_BUILD_PREFER_FAST_BUILD, NULL, EFFECTS_MAX,
                 "tlas.effects"))
    return 1;

  /* One scratch buffer, a disjoint aligned range per build. */
  struct Accel *all[7] = {&quad, &quadAlpha, &pair, &dyn, &box, &scene, &effects};
  uint64_t scratchAlign = g_device.physicalAdapter.accelerationStructureScratchOffsetAlignment;
  if (scratchAlign < 16)
    scratchAlign = 16;
  uint64_t scratchOffset[7], scratchSize = 0;
  for (int i = 0; i < 7; i++) {
    uint64_t need = all[i]->buildScratch > all[i]->updateScratch ? all[i]->buildScratch
                                                                 : all[i]->updateScratch;
    scratchOffset[i] = scratchSize;
    scratchSize += (need + scratchAlign - 1) / scratchAlign * scratchAlign;
  }
  struct RIBuffer scratch =
      make_buffer(scratchSize, RI_BUFFER_USAGE_SCRATCH | RI_BUFFER_USAGE_DEVICE_ADDRESS,
                  RI_MEMORY_DEVICE, scratchAlign, "accel.scratch");
  CHECK(!ri_buffer_is_empty(&scratch), "scratch buffer");

  const uint32_t recordSize = RIAccelInstanceRecordSize(&g_device);
  CHECK(recordSize >= 64, "instance record size %u", recordSize);
  /* Both instance lists live in one buffer: the effects list starts at an offset. */
  const uint64_t effectsInstanceOffset = (uint64_t)SCENE_MAX * recordSize;
  struct RIBuffer instances =
      make_buffer((uint64_t)(SCENE_MAX + EFFECTS_MAX) * recordSize, inputUsage,
                  RI_MEMORY_HOST_UPLOAD, 16, "tlas.instances");
  CHECK(instances.mappedAddress, "instance buffer");

  /* --- shader resources --- */
  const uint32_t srvUsage = RI_BUFFER_USAGE_SHADER_RESOURCE_STORAGE;
  struct RIBuffer rays =
      make_buffer(MAX_RAYS * sizeof(struct RayIn), srvUsage, RI_MEMORY_HOST_UPLOAD, 0, "rays");
  struct RIBuffer hits =
      make_buffer(MAX_RAYS * sizeof(struct HitOut), srvUsage | RI_BUFFER_USAGE_TRANSFER_SRC,
                  RI_MEMORY_HOST_READBACK, 0, "hits");
  struct RIBuffer classes = make_buffer((SCENE_MAX + EFFECTS_MAX) * sizeof(uint32_t), srvUsage,
                                        RI_MEMORY_HOST_UPLOAD, 0, "instanceClass");
  struct RIBuffer spheres =
      make_buffer(2 * 4 * sizeof(float), srvUsage, RI_MEMORY_HOST_UPLOAD, 0, "spheres");
  CHECK(rays.mappedAddress && hits.mappedAddress && classes.mappedAddress && spheres.mappedAddress,
        "shader buffers");
  /* The post pass: a copy of the hits, and a buffer the second program writes. */
  struct RIBuffer hitsCopy = make_buffer(MAX_RAYS * sizeof(struct HitOut), RI_BUFFER_USAGE_TRANSFER_DST,
                                         RI_MEMORY_HOST_READBACK, 0, "hits.copy");
  struct RIBuffer postOut = make_buffer((SCENE_MAX + EFFECTS_MAX) * sizeof(uint32_t), srvUsage,
                                        RI_MEMORY_HOST_READBACK, 0, "post.out");
  CHECK(hitsCopy.mappedAddress && postOut.mappedAddress, "post buffers");
  {
    const float s[2][4] = {{0, 0, 0, 0.5f}, {0, 2, 0, 0.25f}};
    memcpy(spheres.mappedAddress, s, sizeof(s));
    ri_buffer_flush_mapped_range(&spheres, &g_device, 0, 0);
  }

  struct RIProgram program;
  memset(&program, 0, sizeof(program));
  ri_load_slang_compute(&g_device, &program, "ri_rayquery_test", "csMain", NULL, 0);
  if (!g_metal) {
    const struct DescriptorBindingID sceneId = CreateDescriptorBindingID("gSceneTlas");
    const struct DescriptorBindingID effectsId = CreateDescriptorBindingID("gEffectsTlas");
    CHECK(ri_program_find_reflection(&program, &sceneId), "gSceneTlas was not reflected");
    CHECK(ri_program_find_reflection(&program, &effectsId), "gEffectsTlas was not reflected");
  }
  struct RIProgram postProgram;
  memset(&postProgram, 0, sizeof(postProgram));
  ri_load_slang_compute(&g_device, &postProgram, "ri_rayquery_post", "csMain", NULL, 0);

  struct RIQueue *queue = &g_device.queues[RI_QUEUE_GRAPHICS];
  struct RIPool pool;
  memset(&pool, 0, sizeof(pool));
  ri_pool_init(&pool, &g_device, queue);

  /* --- the two frames --- */
  enum { Q_FRONT = 0, Q_HIDDEN, Q_DISABLED, Q_ALPHA, Q_BEHIND, Q_FORCED_ALPHA, I_BOX, I_PAIR, I_DYN,
         I_ROTATED, I_PARTICLE };
  const struct Instance sceneFrame1[SCENE_MAX] = {
      [Q_FRONT] = {&quad.as, 0, 0, 5, 0x01, 100, 0, CLASS_OPAQUE, false},
      [Q_HIDDEN] = {&quad.as, 0, 0, 3, 0x02, 101, 0, CLASS_OPAQUE, false},
      /* Mask 0: no ray can see it, but it still occupies instance index 2. */
      [Q_DISABLED] = {&quad.as, 4, 0, 1, 0x00, 150, 0, CLASS_OPAQUE, false},
      [Q_ALPHA] = {&quadAlpha.as, 4, 0, 2, 0xff, 200, 0, CLASS_MASKED, false},
      [Q_BEHIND] = {&quadAlpha.as, 4, 0, 6, 0xff, 201, RI_ACCEL_INSTANCE_FORCE_OPAQUE, CLASS_OPAQUE,
                    false},
      [Q_FORCED_ALPHA] = {&quad.as, 8, 0, 2, 0xff, 300, RI_ACCEL_INSTANCE_FORCE_NON_OPAQUE,
                          CLASS_MASKED, false},
      [I_BOX] = {&box.as, 12, 0, 4, 0xff, 400, 0, CLASS_SPHERE, false},
      [I_PAIR] = {&pair.as, 11.5f, -0.5f, 8, 0xff, 500, 0, CLASS_OPAQUE, false},
      [I_DYN] = {&dyn.as, 16, 0, 0, 0xff, 600, 0, CLASS_OPAQUE, false},
      [I_ROTATED] = {&pair.as, 20, 0, 1, 0xff, 700, 0, CLASS_OPAQUE, true},
      /* 24-bit custom index, every bit used. */
      [I_PARTICLE] = {&quadAlpha.as, 24, 0, 2, 0xff, 0xABCDEF, 0, CLASS_PARTICLE, false},
  };
  const struct Instance effectsFrame1[EFFECTS_MAX] = {
      {&pair.as, 0, 0, 1, 0xff, 900, 0, CLASS_PARTICLE, false},
      {&box.as, 4, 0, 1, 0xff, 901, 0, CLASS_SPHERE, false},
  };
  /* Frame 2: a different, shorter scene list in a different order; the effects
   * instances only move (a refit). */
  enum { F2_DYN = 0, F2_ALPHA, F2_FRONT, F2_BOX, F2_SCENE_NUM };
  const struct Instance sceneFrame2[F2_SCENE_NUM] = {
      [F2_DYN] = {&dyn.as, 16, 0, 0, 0xff, 600, 0, CLASS_OPAQUE, false},
      [F2_ALPHA] = {&quadAlpha.as, 4, 0, 2, 0xff, 200, 0, CLASS_MASKED, false},
      [F2_FRONT] = {&quad.as, 0, 0, 4, 0x01, 100, 0, CLASS_OPAQUE, false},
      [F2_BOX] = {&box.as, 12, 0, 6, 0xff, 400, 0, CLASS_SPHERE, false},
  };
  const struct Instance effectsFrame2[EFFECTS_MAX] = {
      {&pair.as, 0, 0, 2, 0xff, 900, 0, CLASS_PARTICLE, false},
      {&box.as, 4, 0, 3, 0xff, 901, 0, CLASS_SPHERE, false},
  };

  const uint32_t S = TLAS_SCENE, E = TLAS_EFFECTS;
  const struct Expect expect1[] = {
      /* closest hit, masks */
      HIT_TRI(0.5f, 0, 0x01, S, 0, 0, 100, 15, Q_FRONT, 100, 0, 0, 0.25f, 0.5f, CLASS_OPAQUE, 0, 0,
              0, "mask 0x01 sees the far quad only"),
      HIT_TRI(0.5f, 0, 0x02, S, 0, 0, 100, 13, Q_HIDDEN, 101, 0, 0, 0.25f, 0.5f, CLASS_OPAQUE, 0, 0,
              0, "mask 0x02 sees the near quad only"),
      HIT_TRI(0.5f, 0, 0x03, S, 0, 0, 100, 13, Q_HIDDEN, 101, 0, 0, 0.25f, 0.5f, CLASS_OPAQUE, 0, 0,
              0, "mask 0x03 sees both, nearest wins"),
      MISS(0.5f, 0, 0x04, S, 0, 100, 0, 0, 0, "mask 0x04 sees neither"),
      HIT_TRI(-0.6f, 0.2f, 0x01, S, 0, 0, 100, 15, Q_FRONT, 100, 1, 0, 0.2f, 0.4f, CLASS_OPAQUE, 0,
              0, 0, "second triangle of the uint16 quad"),
      MISS(0.5f, 0, 0x01, S, 0, 14, 0, 0, 0, "tMax in front of the quad"),
      HIT_TRI(0.5f, 0, 0x03, S, 0, 13.5f, 100, 15, Q_FRONT, 100, 0, 0, 0.25f, 0.5f, CLASS_OPAQUE, 0,
              0, 0, "tMin behind the near quad"),
      /* alpha test on a non-opaque instance, FORCE_OPAQUE instance behind it */
      HIT_TRI(4.2f, -0.2f, 0xff, S, 0, 0, 100, 12, Q_ALPHA, 200, 0, 0, 0.2f, 0.4f, CLASS_MASKED, 1,
              0, TRACE(Q_ALPHA, CLASS_MASKED), "alpha test accepts"),
      HIT_TRI(4.8f, -0.8f, 0xff, S, 0, 0, 100, 16, Q_BEHIND, 201, 0, 0, 0.8f, 0.1f, CLASS_OPAQUE, 1,
              1, TRACE(Q_ALPHA, CLASS_MASKED), "alpha test rejects by barycentrics"),
      HIT_TRI(3.5f, 0.5f, 0xff, S, 0, 0, 100, 16, Q_BEHIND, 201, 1, 0, 0.25f, 0.5f, CLASS_OPAQUE, 1,
              1, TRACE(Q_ALPHA, CLASS_MASKED), "alpha test rejects by primitive index"),
      HIT_TRI(4.8f, -0.8f, 0xff, S, RAY_FLAG_FORCE_OPAQUE, 0, 100, 12, Q_ALPHA, 200, 0, 0, 0.8f,
              0.1f, CLASS_MASKED, 0, 0, 0, "RAY_FLAG_FORCE_OPAQUE skips the alpha test"),
      /* FORCE_NON_OPAQUE on opaque geometry */
      MISS(8.8f, -0.8f, 0xff, S, 0, 100, 1, 1, TRACE(Q_FORCED_ALPHA, CLASS_MASKED),
           "FORCE_NON_OPAQUE instance, rejected"),
      HIT_TRI(8.2f, -0.2f, 0xff, S, 0, 0, 100, 12, Q_FORCED_ALPHA, 300, 0, 0, 0.2f, 0.4f,
              CLASS_MASKED, 1, 0, TRACE(Q_FORCED_ALPHA, CLASS_MASKED),
              "FORCE_NON_OPAQUE instance, accepted"),
      /* procedural spheres */
      HIT_BOX(12, 0, S, 13.5f, I_BOX, 400, 0, CLASS_SPHERE, 1, 0, TRACE(I_BOX, CLASS_SPHERE),
              "sphere centre"),
      HIT_BOX(12.3f, 0, S, 13.6f, I_BOX, 400, 0, CLASS_SPHERE, 1, 0, TRACE(I_BOX, CLASS_SPHERE),
              "sphere off centre"),
      HIT_TRI(12.45f, 0.45f, 0xff, S, 0, 0, 100, 18, I_PAIR, 500, 0, 0, 0.475f, 0.475f,
              CLASS_OPAQUE, 1, 1, TRACE(I_BOX, CLASS_SPHERE),
              "inside the box, outside the sphere: the triangle behind"),
      HIT_BOX(12, 2, S, 13.75f, I_BOX, 400, 1, CLASS_SPHERE, 1, 0, TRACE(I_BOX, CLASS_SPHERE),
              "second box"),
      /* geometry index, refittable triangle, instance transform, custom index */
      HIT_TRI(11.0f, -0.8f, 0xff, S, 0, 0, 100, 18, I_PAIR, 500, 0, 1, 0.25f, 0.15f, CLASS_OPAQUE, 0,
              0, 0, "second geometry of a BLAS"),
      HIT_TRI(16, 0, 0xff, S, 0, 0, 100, 10, I_DYN, 600, 0, 0, 0.25f, 0.5f, CLASS_OPAQUE, 0, 0, 0,
              "unindexed triangle"),
      HIT_TRI(19.5f, 0.125f, 0xff, S, 0, 0, 100, 11, I_ROTATED, 700, 0, 0, 0.125f, 0.5f,
              CLASS_OPAQUE, 0, 0, 0, "rotated and scaled instance"),
      MISS(20.25f, 0.125f, 0xff, S, 0, 100, 0, 0, 0, "beside the rotated instance"),
      HIT_TRI(24.2f, -0.2f, 0xff, S, 0, 0, 100, 12, I_PARTICLE, 0xABCDEF, 0, 0, 0.2f, 0.4f,
              CLASS_PARTICLE, 1, 0, TRACE(I_PARTICLE, CLASS_PARTICLE),
              "non-opaque, accepted by class"),
      /* the second TLAS */
      HIT_TRI(0.5f, 0.25f, 0xff, E, 0, 0, 100, 11, 0, 900, 0, 0, 0.25f, 0.125f, CLASS_PARTICLE, 0, 0,
              0, "effects TLAS triangle"),
      HIT_BOX(4, 0, E, 10.5f, 1, 901, 0, CLASS_SPHERE, 1, 0, TRACE(1, CLASS_SPHERE),
              "effects TLAS sphere"),
      MISS(8.2f, -0.2f, 0xff, E, 0, 100, 0, 0, 0, "scene geometry is not in the effects TLAS"),
  };
  const struct Expect expect2[] = {
      HIT_TRI(0.5f, 0, 0x01, S, 0, 0, 100, 14, F2_FRONT, 100, 0, 0, 0.25f, 0.5f, CLASS_OPAQUE, 0, 0,
              0, "moved quad, new instance index"),
      MISS(0.5f, 0, 0x02, S, 0, 100, 0, 0, 0, "removed instance"),
      HIT_TRI(16, 0, 0xff, S, 0, 0, 100, 11, F2_DYN, 600, 0, 0, 1.0f / 6.0f, 2.0f / 3.0f, CLASS_OPAQUE, 0, 0, 0,
              "refitted BLAS"),
      MISS(16, 0.9f, 0xff, S, 0, 100, 0, 0, 0, "refitted BLAS, where the old apex was"),
      HIT_TRI(4.2f, -0.2f, 0xff, S, 0, 0, 100, 12, F2_ALPHA, 200, 0, 0, 0.2f, 0.4f, CLASS_MASKED, 1,
              0, TRACE(F2_ALPHA, CLASS_MASKED), "alpha test accepts"),
      MISS(4.8f, -0.8f, 0xff, S, 0, 100, 1, 1, TRACE(F2_ALPHA, CLASS_MASKED),
           "alpha test rejects, nothing behind any more"),
      HIT_BOX(12, 0, S, 15.5f, F2_BOX, 400, 0, CLASS_SPHERE, 1, 0, TRACE(F2_BOX, CLASS_SPHERE),
              "moved sphere"),
      MISS(11.0f, -0.8f, 0xff, S, 0, 100, 0, 0, 0, "removed two-geometry instance"),
      HIT_TRI(0.5f, 0.25f, 0xff, E, 0, 0, 100, 12, 0, 900, 0, 0, 0.25f, 0.125f, CLASS_PARTICLE, 0, 0,
              0, "refitted effects TLAS triangle"),
      HIT_BOX(4, 0, E, 12.5f, 1, 901, 0, CLASS_SPHERE, 1, 0, TRACE(1, CLASS_SPHERE),
              "refitted effects TLAS sphere"),
  };

  int failures = 0;
  for (int frame = 0; frame < 2; frame++) {
    const struct Instance *sceneList = frame == 0 ? sceneFrame1 : sceneFrame2;
    const uint32_t sceneNum = frame == 0 ? SCENE_MAX : F2_SCENE_NUM;
    const struct Instance *effectsList = frame == 0 ? effectsFrame1 : effectsFrame2;
    const struct Expect *expect = frame == 0 ? expect1 : expect2;
    const uint32_t rayNum =
        frame == 0 ? (uint32_t)ARRAY_COUNT(expect1) : (uint32_t)ARRAY_COUNT(expect2);
    CHECK(rayNum <= MAX_RAYS, "too many rays");

    /* CPU-side data for this frame. The previous frame has been waited for. */
    write_instances(&instances, 0, sceneList, sceneNum);
    write_instances(&instances, effectsInstanceOffset, effectsList, EFFECTS_MAX);
    /* The class buffer follows the instance lists: entry i is the class of the
     * instance at index i of that TLAS build. */
    uint32_t *cls = (uint32_t *)classes.mappedAddress;
    const uint32_t effectsClassBase = sceneNum;
    for (uint32_t i = 0; i < sceneNum; i++)
      cls[i] = sceneList[i].cls;
    for (uint32_t i = 0; i < EFFECTS_MAX; i++)
      cls[effectsClassBase + i] = effectsList[i].cls;
    ri_buffer_flush_mapped_range(&classes, &g_device, 0, 0);
    struct RayIn *rayData = (struct RayIn *)rays.mappedAddress;
    memset(rayData, 0, MAX_RAYS * sizeof(struct RayIn));
    for (uint32_t i = 0; i < rayNum; i++) {
      rayData[i].origin[0] = expect[i].x;
      rayData[i].origin[1] = expect[i].y;
      rayData[i].origin[2] = RAY_Z;
      rayData[i].tMin = expect[i].tMin;
      rayData[i].dir[2] = 1.0f;
      rayData[i].tMax = expect[i].tMax;
      rayData[i].mask = expect[i].mask;
      rayData[i].tlas = expect[i].tlas;
      rayData[i].flags = expect[i].flags;
    }
    ri_buffer_flush_mapped_range(&rays, &g_device, 0, 0);
    memset(hits.mappedAddress, 0xee, MAX_RAYS * sizeof(struct HitOut));
    if (frame == 1) {
      /* Same topology, moved: one unit further along the ray, apex lowered. */
      const float dv[3][3] = {{-1, -1, 1}, {1, -1, 1}, {0, 0.5f, 1}};
      memcpy(dynVertices.mappedAddress, dv, sizeof(dv));
      ri_buffer_flush_mapped_range(&dynVertices, &g_device, 0, 0);
    }

    struct RICmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    ri_cmd_init(&cmd, &g_device, &pool);
    CHECK(!ri_cmd_is_empty(&cmd), "command buffer");
    ri_cmd_begin(&cmd, &g_device);

    if (frame == 0) {
      const struct RIAccelGeometryDesc *geometry[5] = {&quadGeometry, &quadAlphaGeometry,
                                                       pairGeometry, &dynGeometry, &boxGeometry};
      const uint32_t geometryNum[5] = {1, 1, 2, 1, 1};
      struct RIBuildBlasDesc builds[5];
      memset(builds, 0, sizeof(builds));
      for (int i = 0; i < 5; i++) {
        builds[i].dst = &all[i]->as;
        builds[i].mode = RI_ACCEL_BUILD_MODE_BUILD;
        builds[i].geometries = geometry[i];
        builds[i].geometryNum = geometryNum[i];
        builds[i].scratchBuffer = &scratch;
        builds[i].scratchOffset = scratchOffset[i];
      }
      ri_cmd_build_blas(&cmd, &g_device, builds, 5);
    } else {
      struct RIBuildBlasDesc refit = {0};
      refit.dst = &dyn.as;
      refit.src = &dyn.as;
      refit.mode = RI_ACCEL_BUILD_MODE_UPDATE;
      refit.geometries = &dynGeometry;
      refit.geometryNum = 1;
      refit.scratchBuffer = &scratch;
      refit.scratchOffset = scratchOffset[3];
      ri_cmd_build_blas(&cmd, &g_device, &refit, 1);
    }
    ri_cmd_memory_barrier(&cmd, ri_memory_barrier(RI_RESOURCE_STATE_ACCEL_WRITE,
                                                  RI_RESOURCE_STATE_ACCEL_READ,
                                                  RI_STAGE_ACCEL_BUILD, RI_STAGE_ACCEL_BUILD));

    struct RIBuildTlasDesc tlasBuilds[2];
    memset(tlasBuilds, 0, sizeof(tlasBuilds));
    /* The scene TLAS is rebuilt from scratch every frame, in place. */
    tlasBuilds[0].dst = &scene.as;
    tlasBuilds[0].mode = RI_ACCEL_BUILD_MODE_BUILD;
    tlasBuilds[0].instanceNum = sceneNum;
    tlasBuilds[0].instanceBuffer = &instances;
    tlasBuilds[0].instanceOffset = 0;
    tlasBuilds[0].scratchBuffer = &scratch;
    tlasBuilds[0].scratchOffset = scratchOffset[5];
    /* The effects TLAS is built once and then refitted in place. */
    tlasBuilds[1].dst = &effects.as;
    tlasBuilds[1].src = frame == 0 ? NULL : &effects.as;
    tlasBuilds[1].mode = frame == 0 ? RI_ACCEL_BUILD_MODE_BUILD : RI_ACCEL_BUILD_MODE_UPDATE;
    tlasBuilds[1].instanceNum = EFFECTS_MAX;
    tlasBuilds[1].instanceBuffer = &instances;
    tlasBuilds[1].instanceOffset = effectsInstanceOffset;
    tlasBuilds[1].scratchBuffer = &scratch;
    tlasBuilds[1].scratchOffset = scratchOffset[6];
    ri_cmd_build_tlas(&cmd, &g_device, tlasBuilds, 2);
    ri_cmd_memory_barrier(&cmd, ri_memory_barrier(RI_RESOURCE_STATE_ACCEL_WRITE,
                                                  RI_RESOURCE_STATE_ACCEL_READ,
                                                  RI_STAGE_ACCEL_BUILD, RI_STAGE_COMPUTE));

    ri_program_bind_compute_pipeline(&program, &g_device, &cmd, 1, "rayquery.pipeline");
    const struct RIProgramDescriptorBinding bindings[] = {
        ri_program_binding("gSceneTlas", ri_descriptor_acceleration_structure(&g_device, &scene.as)),
        ri_program_binding("gEffectsTlas",
                           ri_descriptor_acceleration_structure(&g_device, &effects.as)),
        ri_program_binding("gInstanceClass",
                           ri_descriptor_storage_buffer(&g_device, &classes, 0,
                                                        (SCENE_MAX + EFFECTS_MAX) * sizeof(uint32_t),
                                                        sizeof(uint32_t), false, true)),
        ri_program_binding("gSpheres", ri_descriptor_storage_buffer(&g_device, &spheres, 0,
                                                                    2 * 4 * sizeof(float),
                                                                    4 * sizeof(float), false, true)),
        ri_program_binding("gRays",
                           ri_descriptor_storage_buffer(&g_device, &rays, 0,
                                                        MAX_RAYS * sizeof(struct RayIn),
                                                        sizeof(struct RayIn), false, true)),
        ri_program_binding("gHits",
                           ri_descriptor_storage_buffer(&g_device, &hits, 0,
                                                        MAX_RAYS * sizeof(struct HitOut),
                                                        sizeof(struct HitOut), false, true)),
    };
    ri_program_bind_descriptors(&program, &g_device, &cmd, 0, bindings, ARRAY_COUNT(bindings),
                                RI_BIND_POINT_COMPUTE);
    const uint32_t params[2] = {rayNum, effectsClassBase};
    ri_cmd_set_push_constants(&cmd, &g_device, &program, 0, sizeof(params), params);
    ri_cmd_dispatch(&cmd, &g_device, (rayNum + 15) / 16, 1, 1);

    /* Post pass: copy the hits, then run a program with no acceleration structures. */
    ri_cmd_buffer_barrier(&cmd, ri_buffer_barrier(&hits, RI_RESOURCE_STATE_STORAGE_WRITE,
                                                  RI_RESOURCE_STATE_COPY_SRC, RI_STAGE_COMPUTE,
                                                  RI_STAGE_COPY));
    ri_cmd_copy_buffer(&cmd, &g_device, &hits, 0, &hitsCopy, 0, MAX_RAYS * sizeof(struct HitOut));
    const uint32_t classNum = sceneNum + EFFECTS_MAX;
    memset(postOut.mappedAddress, 0xee, (SCENE_MAX + EFFECTS_MAX) * sizeof(uint32_t));
    ri_program_bind_compute_pipeline(&postProgram, &g_device, &cmd, 1, "rayquery.post");
    const struct RIProgramDescriptorBinding postBindings[] = {
        ri_program_binding("gPostOut",
                           ri_descriptor_storage_buffer(&g_device, &postOut, 0,
                                                        (SCENE_MAX + EFFECTS_MAX) * sizeof(uint32_t),
                                                        sizeof(uint32_t), false, true)),
        ri_program_binding("gPostIn",
                           ri_descriptor_storage_buffer(&g_device, &classes, 0,
                                                        (SCENE_MAX + EFFECTS_MAX) * sizeof(uint32_t),
                                                        sizeof(uint32_t), false, true)),
    };
    ri_program_bind_descriptors(&postProgram, &g_device, &cmd, 0, postBindings,
                                ARRAY_COUNT(postBindings), RI_BIND_POINT_COMPUTE);
    const uint32_t postParams[2] = {classNum, 1000u + (uint32_t)frame};
    ri_cmd_set_push_constants(&cmd, &g_device, &postProgram, 0, sizeof(postParams), postParams);
    ri_cmd_dispatch(&cmd, &g_device, (classNum + 15) / 16, 1, 1);
    ri_cmd_end(&cmd, &g_device);

    struct RICmd *cmds[1] = {&cmd};
    struct RISubmitDesc submit;
    memset(&submit, 0, sizeof(submit));
    submit.cmds = cmds;
    submit.cmdCount = 1;
    CHECK(ri_queue_submit(queue, &g_device, &submit) == RI_SUCCESS, "submit");
    ri_queue_wait_idle(queue, &g_device);
    ri_cmd_dispose(&cmd, &g_device);

    ri_buffer_invalidate_mapped_range(&hits, &g_device, 0, 0);
    failures += check_hits(frame == 0 ? "frame 1" : "frame 2", expect, rayNum,
                           (const struct HitOut *)hits.mappedAddress);
    ri_buffer_invalidate_mapped_range(&hitsCopy, &g_device, 0, 0);
    ri_buffer_invalidate_mapped_range(&postOut, &g_device, 0, 0);
    CHECK(memcmp(hits.mappedAddress, hitsCopy.mappedAddress, rayNum * sizeof(struct HitOut)) == 0,
          "frame %d: the copied hits differ", frame + 1);
    for (uint32_t i = 0; i < classNum; i++) {
      const uint32_t got = ((const uint32_t *)postOut.mappedAddress)[i];
      CHECK(got == cls[i] + 1000u + (uint32_t)frame, "frame %d: post pass wrote [%u] = %#x, expected %u",
            frame + 1, i, got, cls[i] + 1000u + (uint32_t)frame);
    }
  }

  /* --- teardown --- */
  ri_program_dispose(&postProgram, &g_device);
  ri_program_dispose(&program, &g_device);
  ri_pool_dispose(&pool, &g_device);
  for (int i = 6; i >= 0; i--)
    dispose_accel(all[i]);
  ri_buffer_dispose(&postOut, &g_device);
  ri_buffer_dispose(&hitsCopy, &g_device);
  ri_buffer_dispose(&spheres, &g_device);
  ri_buffer_dispose(&classes, &g_device);
  ri_buffer_dispose(&hits, &g_device);
  ri_buffer_dispose(&rays, &g_device);
  ri_buffer_dispose(&instances, &g_device);
  ri_buffer_dispose(&scratch, &g_device);
  ri_buffer_dispose(&boxes, &g_device);
  ri_buffer_dispose(&dynVertices, &g_device);
  ri_buffer_dispose(&pairIndices, &g_device);
  ri_buffer_dispose(&pairVertices, &g_device);
  ri_buffer_dispose(&quadIndices, &g_device);
  ri_buffer_dispose(&quadVertices, &g_device);
  ri_device_dispose(&g_device);
  ShutdownRIRenderer();
  free(adapters);

  CHECK(failures == 0, "%d ray(s) returned the wrong result", failures);
  CHECK(g_errors == 0, "%d RI error / validation message(s) were logged", g_errors);
  printf("ri_rayquery_test: ok (%s, %u + %u rays)\n", api, (unsigned)ARRAY_COUNT(expect1),
         (unsigned)ARRAY_COUNT(expect2));
  return 0;
}
