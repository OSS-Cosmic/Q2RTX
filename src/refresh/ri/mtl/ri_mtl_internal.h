#ifndef RI_MTL_INTERNAL_H
#define RI_MTL_INTERNAL_H

// Private helpers shared by the ri_mtl*.c translation units.
#include "ri_device.h"
#include "ri_mtl.h"

#include "ri_pipeline_desc.h"
#include "ri_hasher.h"
#include "ri_stb_ds.h"

#include "metal-c/metal_residency.h"

#if DEVICE_IMPL_MTL

// Autorelease pool scope. Metal hands out autoreleased objects (command
// buffers, encoders, descriptors, NSStrings, drawables), and nothing in the
// host's frame loop drains a pool on its behalf, so every backend entry point
// that creates one pushes a pool, retains whatever must outlive it, and pops
// the pool on every exit path. (Soma's RAII RIMTLAutoreleasePool.)
#define RI_MTL_POOL_PUSH() mtlc_autorelease_pool_push()
#define RI_MTL_POOL_POP(pool) mtlc_autorelease_pool_pop(pool)

// Autoreleased NSString; only valid inside an autorelease pool scope.
static inline struct ns_string ri_mtl_str(const char *s) {
  return ns_string_from_utf8(s ? s : "");
}

static inline uint32_t ri_mtl_max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }
static inline uint32_t ri_mtl_min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Device-wide set of buffers reachable through raw gpuAddress pointers, and,
// where the OS has residency sets, of textures the GPU only ever samples or
// uploads to (never renders to or writes from a shader).
//
// Declaring all of them with useResources costs the GPU ~2.7 ms per render
// encoder at a few thousand buffers. Where the OS has residency sets (macOS
// 15+) `set` keeps them resident on the queue instead. A residency set does
// not order accesses, so resources the GPU writes and shaders reach without a
// slot are still declared per encoder: `declared`. Without a set, encoders
// declare all of `objects`, and the bindless table declares its own textures.
//
// Textures matter as much as buffers: declaring a large map's ~1500 bindless
// textures costs over 1 ms per render encoder.
enum RIMTLResidencyWriteState_e {
  RI_MTL_RESIDENCY_NEVER_WRITTEN,
  RI_MTL_RESIDENCY_IDLE,    // uploaded once; that copy has completed
  RI_MTL_RESIDENCY_PENDING, // uploaded once; the copy may still be running
  RI_MTL_RESIDENCY_DYNAMIC, // written by a dispatch, or uploaded again: declared for good
};
struct RIMTLResidencyWrite {
  uint64_t submit; // submitted count when last copied to (Pending)
  uint8_t state;   // RIMTLResidencyWriteState_e
  bool addressed;  // its gpuAddress was handed out
};
struct RIMTLResidencyIndexEntry {
  void *key;      // obj
  uint32_t value; // position in objects
};
struct RIMTLResidencyWriteEntry {
  void *key; // obj
  struct RIMTLResidencyWrite value;
};
struct RIMTLResidency {
  struct RIMTLResidencyIndexEntry *index; // stb_ds hash map: obj -> position in objects
  void **objects;                         // stb_ds array

  struct mtlc_residency_set set;
  bool setDirty;      // allocations changed since the last commit
  bool declaredDirty; // `declared` must be rebuilt
  bool drain;         // the next submit waits for all earlier work
  uint32_t pendingCount;
  uint32_t textureRemovals; // bindless tables rebuild their lists on a change
  uint64_t submitted;       // command buffers committed with a handler
  struct mtlc_shared_event lastEvent; // newest completion signalled (not retained)
  uint64_t lastValue;
  struct RIMTLResidencyWriteEntry *writes; // stb_ds hash map
  void **declared;                         // stb_ds array
};
// What an encoder that follows gpuAddress pointers must declare (stb_ds array,
// owned by the residency; read its length with arrlenu).
void **RIMTL_ResidencyEncoderList(struct RIMTLResidency *residency);
static inline bool RIMTL_ResidencyContains(const struct RIMTLResidency *residency, void *obj) {
  return residency && hmgeti(((struct RIMTLResidency *)residency)->index, obj) >= 0;
}
// A copy or (dispatch) a compute storage slot writes the resource. Ignored for
// objects that were never added. (RIMTL_ResidencyAddressed is in ri_mtl.h.)
void RIMTL_ResidencyWritten(struct RIDevice *device, void *obj, bool dispatch);
void RIMTL_ResidencyAdd(struct RIDevice *device, void *obj);
void RIMTL_ResidencyRemove(struct RIDevice *device, void *obj);

// Shadow binding state for RIProgram (ri_mtl_program.c). ri_renderer.c only
// needs to create/destroy it, invalidate it when a new encoder opens, and flush
// it before a draw or dispatch.
struct RIMTLBindingState *RIMTL_CreateBindingState(void);
void RIMTL_DestroyBindingState(struct RIMTLBindingState *state);
void RIMTL_ResetBindingState(struct RIMTLBindingState *state);
void RIMTL_InvalidateBindings(struct RICmd *cmd);
void RIMTL_FlushRenderBindings(struct RICmd *cmd);
void RIMTL_FlushComputeBindings(struct RICmd *cmd);

#endif // DEVICE_IMPL_MTL

#endif // RI_MTL_INTERNAL_H
