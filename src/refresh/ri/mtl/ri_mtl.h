#ifndef RI_MTL_H
#define RI_MTL_H

// Metal backend entry points, called from the runtime-dispatched lifecycle
// paths in ri_renderer.c (and the other ri_*.c files) when the active backend
// is RI_DEVICE_API_MTL. Mirrors ri_d3d12.h. Only visible when DEVICE_SUPPORT_MTL
// is defined by the build (macOS).
//
// The backend is written against metal-c (extern/metal-c): plain C over
// the Objective-C runtime, so none of this needs an Objective-C compiler.
//
// Scope: raster + compute, plus acceleration structures and inline ray queries
// (Slang lowers RayQuery to Metal intersection queries). Ray-tracing pipelines
// are not supported.
#include "ri_preamble.h"
#include "ri_platform.h"
#include "ri_pipeline.h" // RIBlendFactor_e, RICompareFunc_e, ...
#include "ri_hasher.h"

#if DEVICE_IMPL_MTL

struct RIProgram;
struct RIRenderer;
struct RIPhysicalAdapter;
struct RIDevice;
struct RIBackendInit;
struct RIDeviceDesc;
struct RIBufferDesc;
struct RIBuffer;
struct RITexture;
struct RITextureDesc;
struct RITextureView;
struct RITextureViewDesc;
struct RISampler;
struct RISamplerDesc;
struct RIPool;
struct RICmd;
struct RIQueue;
struct RISubmitDesc;
struct RIMemoryStats;
struct RIBeginRenderingDesc;
struct RIViewport;
struct RIRect;
struct RIBufferTextureCopyDesc;
struct RIImageCopyDesc;
struct RIQueryPool;

// -- Renderer / adapter / device --------------------------------------------
int RIMTL_InitRenderer(struct RIRenderer *renderer, const struct RIBackendInit *init);
void RIMTL_ShutdownRenderer(struct RIRenderer *renderer);
int RIMTL_EnumerateAdapters(struct RIRenderer *renderer, struct RIPhysicalAdapter *adapters,
                            uint32_t *numAdapters);
int RIMTL_InitDevice(struct RIDevice *device, const struct RIDeviceDesc *init);
void RIMTL_DisposeDevice(struct RIDevice *device);
bool RIMTL_DeviceIsValid(const struct RIDevice *device);
bool RIMTL_QueryMemoryStats(const struct RIDevice *device, struct RIMemoryStats *out);

// -- Buffers ----------------------------------------------------------------
int RIMTL_CreateBuffer(struct RIDevice *device, const struct RIBufferDesc *desc, struct RIBuffer *out);
void RIMTL_DisposeBuffer(struct RIDevice *device, struct RIBuffer *buffer);
void RIMTL_SetBufferDebugName(struct RIDevice *device, struct RIBuffer *buffer, const char *name);
// Managed (discrete-GPU host-upload) buffers need didModifyRange: after CPU
// writes; Shared buffers are coherent and these are no-ops.
void RIMTL_FlushBufferRange(struct RIDevice *device, struct RIBuffer *buffer, uint64_t offset,
                            uint64_t size);
void RIMTL_InvalidateBufferRange(struct RIDevice *device, struct RIBuffer *buffer,
                                 uint64_t offset, uint64_t size);
// The buffer's gpuAddress or the texture's resource ID is about to reach a shader.
void RIMTL_ResidencyAddressed(struct RIDevice *device, void *obj);

// -- Textures / views / samplers --------------------------------------------
int RIMTL_CreateTexture(struct RIDevice *device, const struct RITextureDesc *desc, struct RITexture *out);
void RIMTL_DisposeTexture(struct RIDevice *device, struct RITexture *texture);
void RIMTL_SetTextureDebugName(struct RIDevice *device, struct RITexture *texture, const char *name);
int RIMTL_CreateTextureView(struct RIDevice *device, const struct RITexture *tex,
                            const struct RITextureViewDesc *desc, struct RITextureView *out);
void RIMTL_DisposeTextureView(struct RIDevice *device, struct RITextureView *view);
int RIMTL_CreateSampler(struct RIDevice *device, const struct RISamplerDesc *desc,
                        struct RISampler *out);
void RIMTL_DisposeSampler(struct RIDevice *device, struct RISampler *sampler);

// -- Command pools / command buffers ----------------------------------------
void RIMTL_PoolInit(struct RIDevice *device, struct RIPool *pool, struct RIQueue *queue);
void RIMTL_PoolReset(struct RIDevice *device, struct RIPool *pool);
void RIMTL_PoolDispose(struct RIDevice *device, struct RIPool *pool);
void RIMTL_CmdInit(struct RIDevice *device, struct RICmd *cmd, struct RIPool *pool);
void RIMTL_CmdBegin(struct RIDevice *device, struct RICmd *cmd);
void RIMTL_CmdEnd(struct RIDevice *device, struct RICmd *cmd);
void RIMTL_CmdDispose(struct RIDevice *device, struct RICmd *cmd);

// Encoder management. At most one encoder is open on a command buffer.
// RenderEncoder is only valid inside ri_cmd_mtl_begin_recording/ri_cmd_mtl_end_recording.
// Compute/Blit open on demand, closing whatever non-render encoder is open;
// asking for one inside a rendering scope is a caller bug (asserts).
struct mtlc_compute_command_encoder RIMTL_ComputeEncoder(struct RICmd *cmd);
struct mtlc_blit_command_encoder RIMTL_BlitEncoder(struct RICmd *cmd);
struct mtlc_acceleration_structure_command_encoder RIMTL_AccelEncoder(struct RICmd *cmd);
// Closes an open compute/blit/acceleration-structure encoder (never the
// render encoder).
void RIMTL_CloseTransientEncoder(struct RICmd *cmd);
// Next encoder's timestamp sample indices when cmd->mtl.tsBuffer is set (and
// under its cap); false otherwise.
bool RIMTL_NextTimestampPair(struct RICmd *cmd, mtlc_uinteger *start, mtlc_uinteger *end);

// -- Acceleration structures (ri_mtl_accel_structure.c) ----------------------
struct RIAccelStructure;
struct RIAccelStructureDesc;
struct RIBuildBlasDesc;
struct RIBuildTlasDesc;
int RIMTL_InitAccelStructure(struct RIDevice *device, struct RIAccelStructure *as,
                             const struct RIAccelStructureDesc *desc);
void RIMTL_DisposeAccelStructure(struct RIDevice *device, struct RIAccelStructure *as);
void RIMTL_SetAccelStructureDebugName(struct RIDevice *device, struct RIAccelStructure *as,
                                      const char *name);
void RIMTL_AccelStructureGetMemoryReqs(struct RIDevice *device,
                                       const struct RIAccelStructureDesc *desc,
                                       uint64_t *outStorageSize, uint64_t *outBuildScratchSize,
                                       uint64_t *outUpdateScratchSize);
void RIMTL_BuildBlas(struct RIDevice *device, struct RICmd *cmd,
                     const struct RIBuildBlasDesc *descs, uint32_t numDescs);
void RIMTL_BuildTlas(struct RIDevice *device, struct RICmd *cmd,
                     const struct RIBuildTlasDesc *descs, uint32_t numDescs);
struct RIAccelInstance;
// Converts RIAccelInstance records to
// MTLIndirectAccelerationStructureInstanceDescriptor (72 bytes each).
void RIMTL_WriteAccelInstances(void *dst, const struct RIAccelInstance *instances, uint32_t count);

// -- Commands (ri_renderer.c forwards each ri_cmd_* function here) -----------
// RIMTL_BeginRecording / RIMTL_EndRecording / RIMTL_BindVertexBuffers /
// RIMTL_ResourceBarrier are declared in ri_command.h.
void RIMTL_SetViewport(struct RICmd *cmd, const struct RIViewport *viewport);
void RIMTL_SetScissor(struct RICmd *cmd, const struct RIRect *scissor);
void RIMTL_BindIndexBuffer(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset,
                           enum RIIndexType_e indexType);
void RIMTL_Draw(struct RICmd *cmd, uint32_t vertexCount, uint32_t instanceCount,
                uint32_t firstVertex, uint32_t firstInstance);
void RIMTL_DrawIndexed(struct RICmd *cmd, uint32_t indexCount, uint32_t instanceCount,
                       uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance);
void RIMTL_DrawIndirect(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset,
                        uint32_t drawCount, uint32_t stride);
void RIMTL_DrawIndexedIndirect(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset,
                               uint32_t drawCount, uint32_t stride);
void RIMTL_Dispatch(struct RICmd *cmd, uint32_t x, uint32_t y, uint32_t z);
void RIMTL_DispatchIndirect(struct RICmd *cmd, struct RIBuffer *buffer, uint64_t offset);
void RIMTL_CopyBuffer(struct RICmd *cmd, struct RIBuffer *src, uint64_t srcOffset,
                      struct RIBuffer *dst, uint64_t dstOffset, uint64_t size);
void RIMTL_CopyBufferToTexture(struct RICmd *cmd, struct RIBuffer *src, struct RITexture *dst,
                               const struct RIBufferTextureCopyDesc *desc);
void RIMTL_CopyTextureToBuffer(struct RICmd *cmd, struct RITexture *src, struct RIBuffer *dst,
                               const struct RIBufferTextureCopyDesc *desc);
void RIMTL_CopyImage(struct RICmd *cmd, struct RITexture *src, struct RITexture *dst,
                     const struct RIImageCopyDesc *desc);
void RIMTL_ClearStorageImage(struct RIDevice *device, struct RICmd *cmd, struct RITexture *image,
                             const float color[4]);
void RIMTL_GenerateMipmaps(struct RICmd *cmd, struct RITexture *texture);
// Load-action clear of one mip / layer (every depth plane of a 3D mip).
struct RIClearTextureDesc;
void RIMTL_ClearTexture(struct RIDevice *device, struct RICmd *cmd, struct RITexture *texture,
                        const struct RIClearTextureDesc *desc);
void RIMTL_FillBuffer(struct RIDevice *device, struct RICmd *cmd, struct RIBuffer *buffer,
                      uint64_t offset, uint64_t size, uint32_t value);
// Scaled blit, drawn with an internal pipeline (Metal blits only copy 1:1).
// The helper state hangs off RIDevice::mtl.blit; BlitStateDestroy frees it.
struct RIImageBlitDesc;
void RIMTL_BlitImage(struct RIDevice *device, struct RICmd *cmd, struct RITexture *src,
                     struct RITexture *dst, const struct RIImageBlitDesc *desc);
void RIMTL_BlitStateDestroy(struct RIDevice *device);

// Push constants: set*Bytes at the program's reflected gPushConstants slot,
// replayed at the next draw/dispatch (ri_mtl_program.c).
void RIMTL_SetPushConstants(struct RICmd *cmd, struct RIProgram *program, uint32_t offset,
                            uint32_t size, const void *data);

// Occlusion queries (ri_query.c / ri_renderer.c).
// Carves queryCount 8-byte slots out of the device visibility buffer. The
// range is bump-allocated and not reclaimed on dispose (pools are long-lived).
bool RIMTL_QueryPoolInit(struct RIDevice *device, struct RIQueryPool *pool, uint32_t queryCount);
void RIMTL_QueryPoolDispose(struct RIDevice *device, struct RIQueryPool *pool);
bool RIMTL_QueryPoolResults(struct RIDevice *device, struct RIQueryPool *pool, uint32_t first,
                            uint32_t count, uint64_t *results);
void RIMTL_ResetQueryPool(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t first,
                          uint32_t count);
void RIMTL_BeginQuery(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t index);
// Timestamp queries (RI_QUERY_TYPE_TIMESTAMP): encoder-boundary samples, see
// ri_query.h. Results and reset go through RIMTL_QueryPoolResults /
// RIMTL_ResetQueryPool.
bool RIMTL_TimestampPoolInit(struct RIDevice *device, struct RIQueryPool *pool, uint32_t queryCount);
void RIMTL_TimestampPoolDispose(struct RIQueryPool *pool);
void RIMTL_WriteTimestamp(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t index, uint8_t edge);
void RIMTL_EndQuery(struct RICmd *cmd, struct RIQueryPool *pool, uint32_t index);

// -- Queues ------------------------------------------------------------------
enum RIResult_e RIMTL_QueueSubmit(struct RIDevice *device, struct RIQueue *queue,
                                  const struct RISubmitDesc *desc);
void RIMTL_QueueWaitIdle(struct RIDevice *device, struct RIQueue *queue);

// -- Programs / bindless (ri_mtl_program.c) ------------------------------------
// RIProgram keeps an opaque pointer to RIMTLProgramState; everything
// Metal-specific about a program (functions, reflected slots, PSO caches) lives
// behind it. ri_program.c is the only caller.
struct RIMTLProgramState;
struct RIMTLBindlessState;
struct RIGraphicsPipelineDesc;
struct RIDescriptor;
struct RIMTLProgramStage {
  uint8_t stage;              // RIProgramStage_e
  const char *entryPoint;     // MSL function name
  const char *source;         // MSL text (not NUL-terminated)
  size_t sourceSize;
  const char *reflectionJson; // slang reflection-v1 document (not NUL-terminated)
  size_t reflectionJsonSize;
};
struct RIMTLProgramState *RIMTL_ProgramCreate(struct RIDevice *device,
                                              const struct RIMTLProgramStage *stages,
                                              size_t stageCount, const char *debugName);
void RIMTL_ProgramDestroy(struct RIDevice *device, struct RIMTLProgramState *program);
void RIMTL_ProgramBindPipeline(struct RIDevice *device, struct RIMTLProgramState *program,
                               struct RICmd *cmd, hash_t cacheKey, const char *debugName,
                               const struct RIGraphicsPipelineDesc *desc);
void RIMTL_ProgramBindComputePipeline(struct RIDevice *device, struct RIMTLProgramState *program,
                                      struct RICmd *cmd, const char *debugName);
// Writes one named descriptor into the command's shadow slots. False when the
// program does not reflect the name (the shared binding vector may serve
// several programs).
bool RIMTL_ProgramBindDescriptor(struct RIMTLProgramState *program, struct RICmd *cmd,
                                 hash_t nameHash, const struct RIDescriptor *descriptor);
bool RIMTL_ProgramBindBindless(struct RIMTLProgramState *program, struct RICmd *cmd,
                               struct RIMTLBindlessState *bindless);
void RIMTL_ProgramSetPushConstants(struct RIMTLProgramState *program, struct RICmd *cmd,
                                   uint32_t offset, uint32_t size, const void *data);

struct RIMTLBindlessBinding {
  uint32_t binding;
  uint32_t descriptorCount;
  uint32_t descriptorType; // VkDescriptorType
};
struct RIMTLBindlessState *RIMTL_BindlessCreate(struct RIDevice *device,
                                                const struct RIMTLBindlessBinding *bindings,
                                                size_t count);
void RIMTL_BindlessDestroy(struct RIDevice *device, struct RIMTLBindlessState *state);
// All-or-nothing: validates every write before touching the argument buffer.
bool RIMTL_BindlessWrite(struct RIDevice *device, struct RIMTLBindlessState *state, uint32_t binding,
                         uint32_t arrayElement, const struct RIDescriptor *descriptor,
                         bool validateOnly);

// -- Conversions ---------------------------------------------------------------
// RI_Format_e -> MTLPixelFormat; MTLC_PIXEL_FORMAT_INVALID when Metal has no
// equivalent (24-bit RGB, L8/LA8 legacy formats, packed-depth variants).
enum mtlc_pixel_format RIFormatToMTL(uint32_t format);
// RI_Format_e -> MTLVertexFormat for vertex-input attributes.
enum mtlc_vertex_format RIFormatToMTLVertexFormat(uint32_t format);
bool RIMTL_FormatHasDepth(enum mtlc_pixel_format format);
bool RIMTL_FormatHasStencil(enum mtlc_pixel_format format);

static inline enum mtlc_blend_factor ri_mtl_RIBlendFactorToMTL(enum RIBlendFactor_e f) {
  switch (f) {
  case RI_BLEND_ZERO: return MTLC_BLEND_FACTOR_ZERO;
  case RI_BLEND_ONE: return MTLC_BLEND_FACTOR_ONE;
  case RI_BLEND_SRC_COLOR: return MTLC_BLEND_FACTOR_SOURCE_COLOR;
  case RI_BLEND_ONE_MINUS_SRC_COLOR: return MTLC_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR;
  case RI_BLEND_DST_COLOR: return MTLC_BLEND_FACTOR_DESTINATION_COLOR;
  case RI_BLEND_ONE_MINUS_DST_COLOR: return MTLC_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR;
  case RI_BLEND_SRC_ALPHA: return MTLC_BLEND_FACTOR_SOURCE_ALPHA;
  case RI_BLEND_ONE_MINUS_SRC_ALPHA: return MTLC_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA;
  case RI_BLEND_DST_ALPHA: return MTLC_BLEND_FACTOR_DESTINATION_ALPHA;
  case RI_BLEND_ONE_MINUS_DST_ALPHA: return MTLC_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA;
  case RI_BLEND_CONSTANT_COLOR: return MTLC_BLEND_FACTOR_BLEND_COLOR;
  case RI_BLEND_ONE_MINUS_CONSTANT_COLOR: return MTLC_BLEND_FACTOR_ONE_MINUS_BLEND_COLOR;
  case RI_BLEND_CONSTANT_ALPHA: return MTLC_BLEND_FACTOR_BLEND_ALPHA;
  case RI_BLEND_ONE_MINUS_CONSTANT_ALPHA: return MTLC_BLEND_FACTOR_ONE_MINUS_BLEND_ALPHA;
  case RI_BLEND_SRC_ALPHA_SATURATE: return MTLC_BLEND_FACTOR_SOURCE_ALPHA_SATURATED;
  case RI_BLEND_SRC1_COLOR: return MTLC_BLEND_FACTOR_SOURCE1_COLOR;
  case RI_BLEND_ONE_MINUS_SRC1_COLOR: return MTLC_BLEND_FACTOR_ONE_MINUS_SOURCE1_COLOR;
  case RI_BLEND_SRC1_ALPHA: return MTLC_BLEND_FACTOR_SOURCE1_ALPHA;
  case RI_BLEND_ONE_MINUS_SRC1_ALPHA: return MTLC_BLEND_FACTOR_ONE_MINUS_SOURCE1_ALPHA;
  }
  RI_Assert(false);
  return MTLC_BLEND_FACTOR_ZERO;
}

static inline enum mtlc_blend_operation ri_mtl_RIBlendOpToMTL(enum RIBlendOp_e op) {
  switch (op) {
  case RI_BLEND_OP_ADD: return MTLC_BLEND_OPERATION_ADD;
  case RI_BLEND_OP_SUBTRACT: return MTLC_BLEND_OPERATION_SUBTRACT;
  case RI_BLEND_OP_REVERSE_SUBTRACT: return MTLC_BLEND_OPERATION_REVERSE_SUBTRACT;
  case RI_BLEND_OP_MIN: return MTLC_BLEND_OPERATION_MIN;
  case RI_BLEND_OP_MAX: return MTLC_BLEND_OPERATION_MAX;
  }
  RI_Assert(false);
  return MTLC_BLEND_OPERATION_ADD;
}

static inline enum mtlc_compare_function ri_mtl_RICompareFuncToMTL(enum RICompareFunc_e f) {
  switch (f) {
  case RI_COMPARE_NONE: // test disabled -> the behavioural equivalent
  case RI_COMPARE_ALWAYS: return MTLC_COMPARE_FUNCTION_ALWAYS;
  case RI_COMPARE_NEVER: return MTLC_COMPARE_FUNCTION_NEVER;
  case RI_COMPARE_EQUAL: return MTLC_COMPARE_FUNCTION_EQUAL;
  case RI_COMPARE_NOT_EQUAL: return MTLC_COMPARE_FUNCTION_NOT_EQUAL;
  case RI_COMPARE_LESS: return MTLC_COMPARE_FUNCTION_LESS;
  case RI_COMPARE_LESS_EQUAL: return MTLC_COMPARE_FUNCTION_LESS_EQUAL;
  case RI_COMPARE_GREATER: return MTLC_COMPARE_FUNCTION_GREATER;
  case RI_COMPARE_GREATER_EQUAL: return MTLC_COMPARE_FUNCTION_GREATER_EQUAL;
  }
  RI_Assert(false);
  return MTLC_COMPARE_FUNCTION_ALWAYS;
}

static inline enum mtlc_stencil_operation ri_mtl_RIStencilOpToMTL(enum RIStencilOp_e op) {
  switch (op) {
  case RI_STENCIL_OP_KEEP: return MTLC_STENCIL_OPERATION_KEEP;
  case RI_STENCIL_OP_ZERO: return MTLC_STENCIL_OPERATION_ZERO;
  case RI_STENCIL_OP_REPLACE: return MTLC_STENCIL_OPERATION_REPLACE;
  case RI_STENCIL_OP_INCREMENT_AND_CLAMP: return MTLC_STENCIL_OPERATION_INCREMENT_CLAMP;
  case RI_STENCIL_OP_DECREMENT_AND_CLAMP: return MTLC_STENCIL_OPERATION_DECREMENT_CLAMP;
  case RI_STENCIL_OP_INVERT: return MTLC_STENCIL_OPERATION_INVERT;
  case RI_STENCIL_OP_INCREMENT_AND_WRAP: return MTLC_STENCIL_OPERATION_INCREMENT_WRAP;
  case RI_STENCIL_OP_DECREMENT_AND_WRAP: return MTLC_STENCIL_OPERATION_DECREMENT_WRAP;
  }
  RI_Assert(false);
  return MTLC_STENCIL_OPERATION_KEEP;
}

// Metal has no "cull both faces"; RI_CULL_MODE_BOTH is handled by the caller
// skipping rasterization, as on D3D12.
static inline enum mtlc_cull_mode ri_mtl_RICullModeToMTL(enum RICullMode_e mode) {
  switch (mode) {
  case RI_CULL_MODE_NONE: return MTLC_CULL_MODE_NONE;
  case RI_CULL_MODE_FRONT: return MTLC_CULL_MODE_FRONT;
  case RI_CULL_MODE_BACK: return MTLC_CULL_MODE_BACK;
  case RI_CULL_MODE_BOTH: break;
  }
  RI_Assert(false);
  return MTLC_CULL_MODE_NONE;
}

static inline enum mtlc_triangle_fill_mode ri_mtl_RIPolygonModeToMTL(enum RIPolygonMode_e mode) {
  return mode == RI_POLYGON_MODE_LINE ? MTLC_TRIANGLE_FILL_MODE_LINES
                                      : MTLC_TRIANGLE_FILL_MODE_FILL;
}

// Front-face winding is stated in framebuffer space. RI's shared viewport is
// Vulkan's Y-flipped form, which D3D12 and Metal express as a positive-height
// top-left viewport without a flip, so the winding carries over unchanged.
static inline enum mtlc_winding ri_mtl_RIFrontFaceToMTL(enum RIFrontFace_e face) {
  return face == RI_FRONT_FACE_COUNTER_CLOCKWISE ? MTLC_WINDING_COUNTER_CLOCKWISE
                                                 : MTLC_WINDING_CLOCKWISE;
}

// Adjacency and patch topologies have no Metal spelling (no geometry or
// tessellation-control stages in the Standard renderer).
static inline enum mtlc_primitive_type ri_mtl_RITopologyToMTL(enum RITopology_e topology) {
  switch (topology) {
  case RI_TOPOLOGY_POINT_LIST: return MTLC_PRIMITIVE_TYPE_POINT;
  case RI_TOPOLOGY_LINE_LIST: return MTLC_PRIMITIVE_TYPE_LINE;
  case RI_TOPOLOGY_LINE_STRIP: return MTLC_PRIMITIVE_TYPE_LINE_STRIP;
  case RI_TOPOLOGY_TRIANGLE_LIST: return MTLC_PRIMITIVE_TYPE_TRIANGLE;
  case RI_TOPOLOGY_TRIANGLE_STRIP: return MTLC_PRIMITIVE_TYPE_TRIANGLE_STRIP;
  default: break;
  }
  RI_Assert(false, "topology has no Metal equivalent");
  return MTLC_PRIMITIVE_TYPE_TRIANGLE;
}

static inline enum mtlc_primitive_topology_class
ri_mtl_RITopologyClassToMTL(enum RITopology_e topology) {
  switch (topology) {
  case RI_TOPOLOGY_POINT_LIST: return MTLC_PRIMITIVE_TOPOLOGY_CLASS_POINT;
  case RI_TOPOLOGY_LINE_LIST:
  case RI_TOPOLOGY_LINE_STRIP: return MTLC_PRIMITIVE_TOPOLOGY_CLASS_LINE;
  default: return MTLC_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE;
  }
}

static inline mtlc_uinteger ri_mtl_RIColorWriteMaskToMTL(enum RIColorWriteMask_e mask) {
  mtlc_uinteger out = 0;
  if (mask & RI_COLOR_WRITE_R) out |= MTLC_COLOR_WRITE_MASK_RED;
  if (mask & RI_COLOR_WRITE_G) out |= MTLC_COLOR_WRITE_MASK_GREEN;
  if (mask & RI_COLOR_WRITE_B) out |= MTLC_COLOR_WRITE_MASK_BLUE;
  if (mask & RI_COLOR_WRITE_A) out |= MTLC_COLOR_WRITE_MASK_ALPHA;
  return out;
}

static inline enum mtlc_vertex_step_function
ri_mtl_RIVertexInputRateToMTL(enum RIVertexInputRate_e rate) {
  return rate == RI_VERTEX_INPUT_RATE_INSTANCE ? MTLC_VERTEX_STEP_FUNCTION_PER_INSTANCE
                                               : MTLC_VERTEX_STEP_FUNCTION_PER_VERTEX;
}

static inline enum mtlc_index_type ri_mtl_RIIndexTypeToMTL(enum RIIndexType_e type) {
  return type == RI_INDEX_TYPE_16 ? MTLC_INDEX_TYPE_UINT16 : MTLC_INDEX_TYPE_UINT32;
}

#endif // DEVICE_IMPL_MTL

#endif // RI_MTL_H
