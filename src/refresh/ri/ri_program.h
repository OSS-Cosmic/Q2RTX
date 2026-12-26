#ifndef RI_PROGRAM_H
#define RI_PROGRAM_H

/* RIProgram: a set of shader stages plus everything derived from them.
 *
 * initialize() reflects the SPIR-V, builds descriptor-set layouts and the pipeline
 * layout, and records every resource by the hash of its shader name. After that:
 *   - bind*Pipeline creates the pipeline on first use and caches it by hash;
 *   - bindDescriptors takes (name, descriptor) pairs, finds or writes a cached
 *     descriptor set per set index, and binds it.
 * A set index can instead be "external": its layout is supplied by the caller and
 * the program neither allocates nor writes it (see RIBindlessDescriptorSet).
 *
 * All calls are render-thread only. A program must not be copied or moved once
 * initialized (its descriptor allocators are found by address). */

#include "ri_preamble.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ri_buffer.h"
#include "ri_descriptor.h"
#include "ri_descriptor_set_allocator.h"
#include "ri_hasher.h"
#include "ri_pipeline_desc.h"
#include "ri_shader_artifact.h"

struct RIDevice;
struct RICmd;
struct RIShaderArtifact;
struct RIShaderArtifactMeta; /* ri_shader_reflection.h */
struct RIShaderReflection;   /* ri_shader_reflection.h */

#define RI_PROGRAM_DESCRIPTOR_SET_MAX 4
#define RI_PROGRAM_MAX_VERTEX_ATTRIBUTES 16
#define RI_PROGRAM_ENTRY_POINT_LEN 64
#define RI_PROGRAM_DEBUG_NAME_LEN 64

/* ------------------------------------------------------------------ */
/* Caller-owned ("bindless" / external) descriptor sets                 */
/* ------------------------------------------------------------------ */

enum RIBindlessRegisterClass_e {
  RI_BINDLESS_REGISTER_CBV,
  RI_BINDLESS_REGISTER_SRV,
  RI_BINDLESS_REGISTER_UAV,
  RI_BINDLESS_REGISTER_SAMPLER
};

#if (DEVICE_IMPL_D3D12)
/* Soma gives these fields default member initializers; C cannot, so start from
 * RI_BINDLESS_D3D12_BINDING_INIT instead of a zeroed struct. */
struct RIBindlessD3D12Binding {
  uint32_t binding;
  uint8_t registerClass; /* RIBindlessRegisterClass_e */
  uint32_t descriptorCount;
  uint32_t registerIndex;
  uint32_t registerSpace;
  uint32_t descriptorOffset;
  VkDescriptorType descriptorType;
  D3D12_SRV_DIMENSION srvDimension;
  D3D12_UAV_DIMENSION uavDimension;
  DXGI_FORMAT format;
  /* Geometry handles are absolute indices into the device-wide raw-SRV arena,
   * rather than indices relative to this bindless set's allocation. */
  bool geometryHeap;
};
#define RI_BINDLESS_D3D12_BINDING_INIT                                         \
  {0, RI_BINDLESS_REGISTER_SRV, 1, 0, 0, 0, VK_DESCRIPTOR_TYPE_MAX_ENUM,       \
   D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER, DXGI_FORMAT_UNKNOWN, \
   false}

/* A layout with bindingCount == 0 is "no layout" (the set is not external). When
 * there are bindings, start from RI_BINDLESS_D3D12_LAYOUT_INIT: UINT32_MAX, not 0,
 * means the layout has no such table. */
struct RIBindlessD3D12Layout {
  ID3D12RootSignature *rootSignature;             /* borrowed */
  const struct RIBindlessD3D12Binding *bindings;  /* borrowed */
  size_t bindingCount;
  /* Whole-table root-parameter metadata, copied onto the program at
   * initialize() and used by the bind path alongside the per-binding contract
   * above. UINT32_MAX means the layout has no such table. */
  uint32_t resourceRootParameter;
  uint32_t geometryRootParameter;
  uint32_t samplerRootParameter;
  uint32_t geometryRangeCount;
  uint32_t geometryRangeOffset;
};
#define RI_BINDLESS_D3D12_LAYOUT_INIT                                          \
  {NULL, NULL, 0, UINT32_MAX, UINT32_MAX, UINT32_MAX, 0, UINT32_MAX}
#endif

/* Backend-neutral reference to a caller-owned set layout. Vulkan uses its
 * descriptor-set-layout handle; D3D12 keeps a borrowed description so callers do
 * not have to manufacture or inspect a Vulkan value. */
struct RIBindlessLayout {
#if (DEVICE_IMPL_VULKAN)
  VkDescriptorSetLayout vk;
#endif
#if (DEVICE_IMPL_D3D12)
  struct RIBindlessD3D12Layout d3d12;
#endif
#if !(DEVICE_IMPL_VULKAN) && !(DEVICE_IMPL_D3D12)
  uint8_t unused;
#endif
};

struct RIBindlessBinding {
  uint32_t binding;
  VkDescriptorType descriptorType;
  uint32_t descriptorCount;
  VkShaderStageFlags stageFlags;
  VkDescriptorBindingFlags flags;
#if (DEVICE_IMPL_D3D12)
  /* Reflected view metadata for typed null initialization. Read only when
   * d3d12HasViewInfo is set; otherwise Soma's defaults apply (descriptor type
   * VK_DESCRIPTOR_TYPE_MAX_ENUM = "use descriptorType", buffer dimensions,
   * DXGI_FORMAT_UNKNOWN). The flag exists because a zeroed C struct cannot carry
   * those non-zero defaults. */
  bool d3d12HasViewInfo;
  VkDescriptorType d3d12DescriptorType;
  D3D12_SRV_DIMENSION d3d12SrvDimension;
  D3D12_UAV_DIMENSION d3d12UavDimension;
  DXGI_FORMAT d3d12Format;
#endif
};

struct RIBindlessWriteBinding {
  uint32_t binding;
  uint32_t arrayElement;
  struct RIDescriptor descriptor;
};

/* One long-lived descriptor set the caller writes and binds itself. A zeroed
 * struct is empty. */
struct RIBindlessDescriptorSet {
#if (DEVICE_IMPL_VULKAN)
  struct {
    VkDescriptorSetLayout layout;
    VkDescriptorPool pool;
    VkDescriptorSet set;
    uint8_t borrowed; /* wrap_vk: layout and set belong to the host */
  } vk;
#endif
#if (DEVICE_IMPL_D3D12)
  struct {
    struct RIDescriptorArenaAllocation allocation;
    ID3D12RootSignature *rootSignature; /* borrowed */
    uint32_t resourceRootParameter;     /* UINT32_MAX: none (set by initialize) */
    uint32_t geometryRootParameter;
    uint32_t samplerRootParameter;
    uint32_t geometryRangeCount;
    uint32_t geometryRangeOffset;
    uint32_t resourceTableBase;
    struct RIDescriptorArenaAllocation geometryAllocation;
    bool usesGeometryAllocation;
    bool ownsAllocation;
    bool hasBeenBound;
    struct RIBindlessD3D12Binding *bindings;   /* stb_ds array */
    ID3D12Resource **resources;                /* stb_ds array, one per slot */
    struct RID3D12MAAllocation **allocations;  /* stb_ds array, one per slot */
  } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
  struct {
    struct RIMTLBindlessState *state; /* argument buffer + residency lists */
  } mtl;
#endif
#if !(DEVICE_IMPL_VULKAN) && !(DEVICE_IMPL_D3D12) && !(DEVICE_IMPL_MTL)
  uint8_t unused;
#endif
};

/* Creates the layout (UPDATE_AFTER_BIND pool), a pool of `poolSizes`, and the set. */
void ri_bindless_descriptor_set_initialize(struct RIBindlessDescriptorSet *set,
                                           struct RIDevice *device,
                                           const struct RIBindlessBinding *bindings,
                                           size_t bindingCount,
                                           const VkDescriptorPoolSize *poolSizes,
                                           size_t poolSizeCount);
/* The same from a list of ranges: range i is binding i. Every stage sees all of them,
 * elements may stay unwritten, and the pool is sized to fit. */
struct RIBindlessRange {
  uint8_t type; /* RIDescriptorType_e */
  uint32_t count;
};
void ri_bindless_descriptor_set_initialize_ranges(struct RIBindlessDescriptorSet *set,
                                                  struct RIDevice *device,
                                                  const struct RIBindlessRange *ranges,
                                                  size_t rangeCount);
/* Idempotent. The GPU must be done with the set. Does nothing to a wrapped set. */
void ri_bindless_descriptor_set_destroy(struct RIBindlessDescriptorSet *set,
                                        struct RIDevice *device);
/* Writes the non-empty descriptors; an empty descriptor is skipped (on Vulkan,
 * releasing a slot is a no-op). The caller guarantees the GPU is not reading the
 * elements being replaced. `completionFence` is used by D3D12 only. Returns false
 * when the active backend has no implementation. */
bool ri_bindless_descriptor_set_write_descriptors(struct RIBindlessDescriptorSet *set,
                                                  struct RIDevice *device,
                                                  const struct RIBindlessWriteBinding *writes,
                                                  size_t writeCount,
                                                  const struct RIDescriptorArenaFence *completionFence);
struct RIBindlessLayout ri_bindless_descriptor_set_layout(const struct RIBindlessDescriptorSet *set);

#if (DEVICE_IMPL_D3D12)
/* [d3d12] Convert descriptor kinds with an unambiguous D3D12 register class and
 * preserve reflected view metadata for typed null initialization. */
bool ri_bindless_descriptor_set_convert_binding(const struct RIBindlessBinding *binding,
                                                struct RIBindlessD3D12Binding *out);
/* [d3d12] Initialize from explicit register bindings and a root-signature layout. */
bool ri_bindless_descriptor_set_initialize_d3d12(struct RIBindlessDescriptorSet *set,
                                                 struct RIDevice *device,
                                                 const struct RIBindlessD3D12Binding *bindings,
                                                 size_t bindingCount,
                                                 const struct RIBindlessD3D12Layout *layout);
#endif

#if (DEVICE_IMPL_VULKAN)
/* Presents a descriptor set the host created and maintains (layout + set) as an
 * external set, so it can occupy a set index of an RI program. Nothing is owned. */
struct RIBindlessDescriptorSet ri_bindless_descriptor_set_wrap_vk(VkDescriptorSetLayout layout,
                                                                  VkDescriptorSet set);
#endif

/* ------------------------------------------------------------------ */
/* Program                                                              */
/* ------------------------------------------------------------------ */

enum RIProgramStage_e {
  RI_PROGRAM_STAGE_VERTEX,
  RI_PROGRAM_STAGE_FRAGMENT,
  RI_PROGRAM_STAGE_COMPUTE,
  RI_PROGRAM_STAGE_RAYGEN,
  RI_PROGRAM_STAGE_MISS,
  RI_PROGRAM_STAGE_CLOSEST_HIT,
  RI_PROGRAM_STAGE_ANY_HIT,
  RI_PROGRAM_STAGE_INTERSECTION,
  RI_PROGRAM_STAGE_CALLABLE,
  RI_PROGRAM_STAGES_MAX
};

/* One shader stage handed to initialize. `data` is only read during the call. */
struct RIProgramModuleStage {
  uint8_t stage; /* RIProgramStage_e */
  const void *data;
  size_t size;
  /* SPIR-V entry-point name. NULL or "" means "main". Slang shaders compiled
   * with -fvk-use-entrypoint-name keep their function name (e.g. "csMain"). */
  const char *entryPoint;
  uint8_t format; /* RIShaderArtifactFormat_e; UNKNOWN = detect from the magic */
  /* The loaded artifact `data` came from, or NULL for a caller-owned blob. It
   * carries the reflection document and sidecar a DXIL stage cannot do without
   * (D3D12 rejects a stage that has none). Only read during initialize. */
  const struct RIShaderArtifact *artifact;
};

/* A (resource, descriptor) pair for bindDescriptors. Build with the
 * ri_program_binding* helpers. */
/* The kind of pipeline a descriptor binding is for. */
enum RIBindPoint_e {
  RI_BIND_POINT_GRAPHICS,
  RI_BIND_POINT_COMPUTE,
  RI_BIND_POINT_RAY_TRACING,
};

struct RIProgramDescriptorBinding {
  struct DescriptorBindingID handle; /* by reflected name ... */
  uint32_t registerOffset;           /* array element, or binding offset for non-arrays */
  struct RIDescriptor descriptor;
  /* The binding may legitimately be empty (e.g. a TLAS before its first build):
   * exempts it from the debug unwritten-binding report. */
  bool optional;
  bool useSlot; /* ... or by numeric (set, binding) */
  uint32_t slotSet;
  uint32_t slotBinding;
};

static inline struct RIProgramDescriptorBinding
ri_program_binding_at(const char *name, struct RIDescriptor descriptor, uint32_t registerOffset) {
  struct RIProgramDescriptorBinding b = {0};
  b.handle = CreateDescriptorBindingID(name);
  b.registerOffset = registerOffset;
  b.descriptor = descriptor;
  return b;
}
static inline struct RIProgramDescriptorBinding ri_program_binding(const char *name,
                                                                   struct RIDescriptor descriptor) {
  return ri_program_binding_at(name, descriptor, 0);
}
static inline struct RIProgramDescriptorBinding
ri_program_binding_optional(const char *name, struct RIDescriptor descriptor) {
  struct RIProgramDescriptorBinding b = ri_program_binding_at(name, descriptor, 0);
  b.optional = true;
  return b;
}
static inline struct RIProgramDescriptorBinding
ri_program_binding_slot(uint32_t set, uint32_t binding, struct RIDescriptor descriptor) {
  struct RIProgramDescriptorBinding b = {0};
  b.descriptor = descriptor;
  b.useSlot = true;
  b.slotSet = set;
  b.slotBinding = binding;
  return b;
}

struct RIProgramPipelineSlot {
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkPipeline handle;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12PipelineState *handle;
      uint32_t topology;
      /* Stencil reference is PSO state in Vulkan but command-list state in
       * D3D12 (OMSetStencilRef), so it rides along here and is replayed at
       * bind time, exactly like topology and the vertex strides. */
      uint32_t stencilRef;
      uint32_t vertexBindingCount;
      uint32_t vertexBindingStrides[RI_PROGRAM_MAX_VERTEX_ATTRIBUTES];
    } d3d12;
#endif
    uint8_t unused;
  };
};

/* Ray-tracing cache slot: the pipeline plus its shader binding table and the four
 * regions vkCmdTraceRaysKHR needs. */
struct RIProgramRTPipelineSlot {
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkPipeline handle;
      VkBuffer sbtBuffer;
      VmaAllocation sbtAlloc;
      VkStridedDeviceAddressRegionKHR raygenRegion;
      VkStridedDeviceAddressRegionKHR missRegion;
      VkStridedDeviceAddressRegionKHR hitRegion;
      VkStridedDeviceAddressRegionKHR callableRegion;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      /* A DXR pipeline is a state object, not an ID3D12PipelineState, so it
       * is bound with SetPipelineState1 rather than SetPipelineState. */
      ID3D12StateObject *handle;
      /* Hash of the shaders and desc this state object was built from. The
       * map is keyed by the caller's variant tag alone -- as the Vulkan path
       * keys it -- so that traceRays, which is handed nothing else, can find
       * the slot again. A mismatch rebuilds the slot in place rather than
       * leaving a second entry aliasing the same state object. */
      hash_t contentKey;
      /* Precomputed SBT regions, copied straight into a
       * D3D12_DISPATCH_RAYS_DESC by traceRays. */
      D3D12_GPU_VIRTUAL_ADDRESS_RANGE raygenRange;
      D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE missRange;
      D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE hitRange;
      D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE callableRange;
    } d3d12;
#endif
    uint8_t unused;
  };
#if (DEVICE_IMPL_D3D12)
  /* The shader binding table backing the addresses above. Held whole because a
   * D3D12 buffer must be torn down through ri_buffer_dispose -- releasing the
   * ID3D12Resource directly would skip the buffer registration registry. */
  struct RIBuffer sbt;
#endif
};

#if (DEVICE_IMPL_D3D12)
struct RIProgramD3D12ExternalTable {
  uint32_t binding;
  uint8_t registerClass; /* RIBindlessRegisterClass_e */
  uint32_t registerIndex;
  uint32_t registerSpace;
  uint32_t rootParameter; /* UINT32_MAX: none */
  bool geometryHeap;
};
#endif

struct RIProgramDescriptorSetSlot {
#if (DEVICE_IMPL_VULKAN)
  struct {
    VkDescriptorSetLayout setLayout;
  } vk;
#endif
#if (DEVICE_IMPL_D3D12)
  struct {
    ID3D12RootSignature *rootSignature;
    uint32_t resourceRootParameter;
    uint32_t geometryRootParameter;
    uint32_t samplerRootParameter;
    uint32_t geometryRangeOffset;
  } d3d12;
  struct RIProgramD3D12ExternalTable *d3d12ExternalTables; /* stb_ds array */
#endif
  struct RIDescriptorSetAlloc alloc; /* LRU cache of written sets */
  /* Descriptor counts per type in one set; they size the pools. */
  uint16_t samplerMaxNum;
  uint16_t combinedImageSamplerMaxNum;
  uint16_t constantBufferMaxNum;
  uint16_t dynamicConstantBufferMaxNum;
  uint16_t textureMaxNum;
  uint16_t storageTextureMaxNum;
  uint16_t bufferMaxNum;
  uint16_t storageBufferMaxNum;
  uint16_t structuredBufferMaxNum;
  uint16_t storageStructuredBufferMaxNum;
  uint16_t accelerationStructureMaxNum;
  /* The layout is borrowed from the caller, who also binds the set. */
  bool isExternal;
};

struct RIProgramShaderBinary {
  char *buf; /* owned copy of the SPIR-V; NULL when the stage is absent */
  size_t size;
  char entryPoint[RI_PROGRAM_ENTRY_POINT_LEN];
  /* [d3d12] Parsed Slang reflection of this stage's entry point; one reference,
   * dropped by dispose. NULL on Vulkan, which reflects the SPIR-V itself. */
  struct RIShaderReflection *reflection;
};

struct RIProgramBindingReflection {
  hash_t hash; /* hash of the resource name */
  uint16_t isArray : 1;
  uint16_t dimCount : 8;
  uint16_t set : 3;
  uint16_t baseRegisterIndex;
#if (DEVICE_IMPL_D3D12)
  uint8_t registerClass;          /* RIBindlessRegisterClass_e */
  uint32_t descriptorCount;       /* 1 unless an array */
  uint32_t d3d12DescriptorOffset;
  bool d3d12Sampler;
  bool d3d12External;
  uint8_t d3d12ExternalSet;       /* UINT8_MAX: none */
#endif
#if !defined(NDEBUG)
  char debugName[48];
  bool reportedUnwritten; /* the unwritten-binding report fires once */
#endif
};

struct RIProgramPipelineEntry {
  hash_t key;
  struct RIProgramPipelineSlot value;
};
struct RIProgramRTPipelineEntry {
  hash_t key;
  struct RIProgramRTPipelineSlot value;
};

#if (DEVICE_IMPL_D3D12)
struct RIProgramD3D12DescriptorCacheEntry {
  hash_t hash;
  uint32_t lastUsedFrame;
  /* Resource range only; samplers live in a shared table (see
   * acquireSamplerTableArena) so identical sampler sets across entries and
   * programs occupy the 2048-entry sampler heap once. */
  struct RIDescriptorArenaAllocation allocation;
  uint32_t samplerOffset;
  uint32_t samplerCount;
  uint64_t samplerKey;
  ID3D12Resource **resources;               /* stb_ds array */
  struct RID3D12MAAllocation **allocations; /* stb_ds array */
};
struct RIProgramD3D12DescriptorIndexEntry {
  hash_t key;
  uint32_t value; /* index into d3d12DescriptorCache */
};
#endif

/* Zero-initialize before initialize(). */
struct RIProgram {
#if (DEVICE_IMPL_VULKAN)
  struct {
    struct {
      VkShaderStageFlags shaderStageFlags;
      uint32_t size;
    } pushConstant;
    VkPipelineLayout pipelineLayout;
  } vk;
#endif
#if (DEVICE_IMPL_D3D12)
  struct {
    ID3D12RootSignature *rootSignature;
    uint32_t resourceRootParameter;
    uint32_t geometryRootParameter;
    uint32_t samplerRootParameter;
    uint32_t geometryRangeOffset;
    uint32_t geometryRangeCount;
    uint32_t pushConstantRootParameter;
    uint32_t pushConstantOffset;
    uint32_t pushConstantSize;
    /* Bit per root parameter this program's shaders actually read. Compared
     * against what the command list has bound to catch a draw whose
     * descriptor tables were invalidated before it. */
    uint64_t rootArgumentMask;
  } d3d12;
  /* Descriptor tables keyed by binding-set hash, following the same policy as
   * Vulkan's resolveDescriptorSetAlloc: an entry untouched for more than
   * RI_NUMBER_FRAMES_FLIGHT frames is rewritten in place (clock sweep from
   * d3d12DescriptorRecycleCursor), so per-draw transient bindings cannot grow
   * the shared arena without bound. */
  struct RIProgramD3D12DescriptorCacheEntry *d3d12DescriptorCache; /* stb_ds array */
  struct RIProgramD3D12DescriptorIndexEntry *d3d12DescriptorIndex; /* stb_ds hash map */
  uint32_t d3d12DescriptorRecycleCursor;
  bool d3d12ArenaExhaustedReported;
  uint32_t d3d12VertexBindingStrides[RI_PROGRAM_MAX_VERTEX_ATTRIBUTES];
  uint32_t d3d12VertexBindingCount;
#endif
#if (DEVICE_IMPL_MTL)
  struct {
    struct RIMTLProgramState *state; /* functions, slot table, pipeline caches */
  } mtl;
#endif
  struct RIDevice *device;
  uint32_t vertex_input_mask; /* bit per reflected vertex input location */
  uint32_t vertex_input_format[RI_PROGRAM_MAX_VERTEX_ATTRIBUTES]; /* SpvReflectFormat */
  bool hasPushConstant;
  struct RIProgramDescriptorSetSlot programDescriptors[RI_PROGRAM_DESCRIPTOR_SET_MAX];
  struct RIProgramShaderBinary shaderBin[RI_PROGRAM_STAGES_MAX];
  struct RIProgramPipelineEntry *pipeline;         /* stb_ds hash map */
  struct RIProgramRTPipelineEntry *rtPipeline;     /* stb_ds hash map */
  struct RIProgramBindingReflection *bindingReflection; /* stb_ds array */
  char debugName[RI_PROGRAM_DEBUG_NAME_LEN];
};

/* Reflects `stages` and builds the layouts. `externalLayouts[i]`, when non-null,
 * makes set i external. Shader data is copied; the caller may free it afterwards.
 * A stage that is not SPIR-V, or that reflection rejects, is fatal. */
void ri_program_initialize(struct RIProgram *program, struct RIDevice *device,
                           const struct RIProgramModuleStage *stages, size_t stageCount,
                           const struct RIBindlessLayout *externalLayouts,
                           size_t externalLayoutCount, const char *debugName);
/* Destroys cached pipelines (and RT binding tables), owned set layouts and pools,
 * and the pipeline layout. External layouts are left alone. Idempotent; the GPU
 * must be idle. */
void ri_program_dispose(struct RIProgram *program, struct RIDevice *device);

/* NULL when the program does not reflect the resource. */
const struct RIProgramBindingReflection *
ri_program_find_reflection(const struct RIProgram *program, const struct DescriptorBindingID *handle);
const struct RIProgramBindingReflection *
ri_program_find_reflection_by_slot(const struct RIProgram *program, uint32_t set, uint32_t binding);

/* Bind the graphics pipeline for `desc`, creating it on first use. `pipelineHash`
 * is only a variant tag: the whole desc is hashed into the cache key. */
void ri_program_bind_pipeline(struct RIProgram *program, struct RIDevice *device, struct RICmd *cmd,
                              hash_t pipelineHash, const char *debugName,
                              const struct RIGraphicsPipelineDesc *desc);
/* A compute pipeline is fully described by the program; one per `pipelineHash`. */
void ri_program_bind_compute_pipeline(struct RIProgram *program, struct RIDevice *device,
                                      struct RICmd *cmd, hash_t pipelineHash,
                                      const char *debugName);
/* Creates (once per `pipelineHash`) and binds the ray-tracing pipeline and its
 * shader binding table. Requires a raygen stage. Hit group 0 is the triangle
 * group (closest-hit + any-hit); an intersection stage adds procedural group 1. */
void ri_program_bind_ray_tracing_pipeline(struct RIProgram *program, struct RIDevice *device,
                                          struct RICmd *cmd, hash_t pipelineHash,
                                          const char *debugName,
                                          const struct RIRayTracingPipelineDesc *desc);
/* Dispatch against the binding table cached for `pipelineHash`, which must have
 * been bound with ri_program_bind_ray_tracing_pipeline first. */
void ri_program_trace_rays(struct RIProgram *program, struct RICmd *cmd, hash_t pipelineHash,
                           uint32_t width, uint32_t height, uint32_t depth);
#if (DEVICE_IMPL_VULKAN)
/* [vk] Dimensions come from a VkTraceRaysIndirectCommandKHR at `indirectAddress`. */
void ri_program_trace_rays_indirect(struct RIProgram *program, struct RICmd *cmd,
                                    hash_t pipelineHash, VkDeviceAddress indirectAddress);
#endif

/* Finds or writes one descriptor set per non-external set index and binds them.
 * `frameIndex` is a monotonically increasing frame counter; a cached set is only
 * recycled once it has gone unused for the frames in flight. Entries this program
 * does not reflect are ignored (one list may serve several programs) and empty
 * descriptors are skipped. A set for which nothing was supplied is not bound.
 * Debug builds report each reflected, non-array binding that nobody wrote, once. */
void ri_program_bind_descriptors(struct RIProgram *program, struct RIDevice *device,
                                 struct RICmd *cmd, uint32_t frameIndex,
                                 const struct RIProgramDescriptorBinding *bindings,
                                 size_t bindingCount, enum RIBindPoint_e bindPoint);
/* Binds a caller-owned set at `setIndex`, which must have been made external at
 * initialize. Returns false (binding nothing) otherwise. */
bool ri_program_bind_bindless_descriptor_set(struct RIProgram *program, struct RICmd *cmd,
                                             const struct RIBindlessDescriptorSet *bindless,
                                             uint32_t setIndex, enum RIBindPoint_e bindPoint);

#if (DEVICE_IMPL_D3D12)
/* [d3d12] Binds the shared shader-visible arena tables and the program's reflected
 * root signature. Graphics and compute use the same table allocation; only the
 * command-list entry point differs. */
bool ri_program_bind_d3d12_bindless_descriptor_set(struct RIProgram *program, struct RICmd *cmd,
                                                   struct RIBindlessDescriptorSet *bindless,
                                                   bool compute, uint32_t setIndex);
static inline ID3D12RootSignature *
ri_program_get_d3d12_root_signature(const struct RIProgram *program) {
  return program->d3d12.rootSignature;
}
/* D3D12 root-constant contract reflected from the shader/root signature.
 * UINT32_MAX means that this program has no push-constant range. */
static inline uint32_t
ri_program_get_d3d12_push_constant_root_parameter(const struct RIProgram *program) {
  return program->d3d12.pushConstantRootParameter;
}
static inline uint32_t ri_program_get_d3d12_push_constant_offset(const struct RIProgram *program) {
  return program->d3d12.pushConstantOffset;
}
static inline uint32_t ri_program_get_d3d12_push_constant_size(const struct RIProgram *program) {
  return program->d3d12.pushConstantSize;
}
/* Translated byte strides of the graphics pipeline variant most recently bound by
 * this program; valid until the next bind or dispose. */
static inline const uint32_t *
ri_program_get_d3d12_vertex_binding_strides(const struct RIProgram *program, uint32_t *outCount) {
  *outCount = program->d3d12VertexBindingCount;
  return program->d3d12VertexBindingStrides;
}
/* Read-only observations for smoke/diagnostic tests. */
size_t ri_program_get_d3d12_pipeline_cache_size(const struct RIProgram *program);
size_t ri_program_get_d3d12_descriptor_cache_size(const struct RIProgram *program);
#endif

#if (DEVICE_IMPL_VULKAN)
static inline VkPipelineLayout ri_program_get_pipeline_layout(const struct RIProgram *program) {
  return program->vk.pipelineLayout;
}
/* Stage flags of the reflected push-constant range. */
static inline VkShaderStageFlags
ri_program_get_push_constant_stage_flags(const struct RIProgram *program) {
  return program->vk.pushConstant.shaderStageFlags;
}
#endif

/* ------------------------------------------------------------------ */
/* Shader artifacts                                                     */
/* ------------------------------------------------------------------ */

/* Shader bytes loaded by name. Release with ri_shader_artifact_free. */
struct RIShaderArtifact {
  char *bytes;
  size_t size;
  uint8_t format; /* RIShaderArtifactFormat_e */
  /* DXIL only (NULL for SPIR-V), both owned by the artifact: the unparsed Slang
   * reflection document (one reference; one document may describe several entry
   * points, initialize selects the one it is asked for) and the parsed `.meta`
   * stage/entry map. */
  struct RIShaderReflection *reflection;
  struct RIShaderArtifactMeta *meta;
};

/* A stage built from a loaded artifact (Soma's ModuleStage(stage, artifact, entry)).
 * The artifact must stay alive until ri_program_initialize returns. */
static inline struct RIProgramModuleStage
ri_program_module_stage_from_artifact(uint8_t stage, const struct RIShaderArtifact *artifact,
                                      const char *entryPoint) {
  struct RIProgramModuleStage s = {0};
  s.stage = stage;
  s.data = artifact->bytes;
  s.size = artifact->size;
  s.entryPoint = entryPoint;
  s.format = artifact->format;
  s.artifact = artifact;
  return s;
}

/* Host file access. `load` returns a malloc'd buffer (freed by RI with free())
 * and its size, or NULL when the file does not exist. `name` is the logical shader
 * name with the backend's extension appended ("RC/RcTrace.spv"). Without a loader
 * RI opens `name` relative to the working directory. */
typedef void *(*RIShaderLoadFn)(void *user, const char *name, size_t *outSize);
void ri_set_shader_loader(RIShaderLoadFn load, void *user);

/* Loads `<name>.spv` (Vulkan), or on D3D12 `<name>.dxil` together with its
 * `<name>.dxil.meta` sidecar and the reflection JSON the sidecar names (see
 * ri_shader_artifact.h). When `entryPoint` is given and `<name>.<entryPoint>.dxil`
 * exists, D3D12 prefers it: a multi-entry source is one lib_6_x library, which
 * only a ray-tracing state object can consume, with a per-entry executable beside
 * it for graphics and compute pipelines. A missing or empty file is fatal. */
struct RIShaderArtifact ri_program_load_shader_artifact(const char *name, const char *entryPoint);
void ri_shader_artifact_free(struct RIShaderArtifact *artifact);
uint8_t ri_detect_shader_format(const void *data, size_t size); /* RIShaderArtifactFormat_e */

#endif
