#ifndef RI_COMMAND_H
#define RI_COMMAND_H

// Queues, pools, command buffers, and the rect/viewport + rendering/copy
// descriptors they consume. Depends on the prelude + resource leaf headers
// only: RIBarrier.h supplies the barrier types, ScratchBuffer and ri_vk_*
// helpers that RICmd::resourceBarrier's inline body uses, while RIDevice /
// RIRenderer / RIProgram and the BLAS/TLAS descs are forward-declared to keep
// this below RIDevice/RIDescriptor in the include layering.
#include "ri_preamble.h"
#include "ri_platform.h"
#include "ri_barrier.h"     // RIMemoryBarrier/…, ScratchBuffer, ri_vk_*
#include "ri_buffer.h"      // RIBuffer (bind / barrier / copy)
#include "ri_texture.h"     // RITexture (copy / barrier)
#include "ri_texture_view.h" // RITextureView (RIRenderingAttachment)
#include "ri_pipeline.h"    // RIIndexType_e (bindIndexBuffer)
#include <string.h>

struct RIDevice;
struct RIRenderer;
struct RICmd;
#if (DEVICE_IMPL_D3D12)
#define RI_D3D12_VERTEX_STRIDE_COUNT 16u
void RID3D12_BindVertexBuffers(struct RICmd *cmd,
                               uint32_t firstBinding, uint32_t count,
                               struct RIBuffer *const *buffers,
                               const uint64_t *offsets,
                               const uint32_t *strides);
void RID3D12_RebindCachedVertexBuffers(struct RICmd *cmd);
void RID3D12_ResourceBarrier(struct RICmd *cmd, uint32_t memoryBarrierNum,
                             const struct RIMemoryBarrier *memoryBarriers,
                             uint32_t bufferBarrierNum,
                             const struct RIBufferBarrier *bufferBarriers,
                             uint32_t textureBarrierNum,
                             const struct RITextureBarrier *textureBarriers);
#endif
#if (DEVICE_IMPL_MTL)
struct RIBeginRenderingDesc;
void RIMTL_BindVertexBuffers(struct RICmd *cmd, uint32_t firstBinding,
                             uint32_t count, struct RIBuffer *const *buffers,
                             const uint64_t *offsets);
void RIMTL_ResourceBarrier(struct RICmd *cmd, uint32_t memoryBarrierNum,
                           const struct RIMemoryBarrier *memoryBarriers,
                           uint32_t bufferBarrierNum,
                           const struct RIBufferBarrier *bufferBarriers,
                           uint32_t textureBarrierNum,
                           const struct RITextureBarrier *textureBarriers);
void RIMTL_BeginRecording(struct RIDevice *device, struct RICmd *cmd,
                          const struct RIBeginRenderingDesc *desc);
void RIMTL_EndRecording(struct RIDevice *device, struct RICmd *cmd);
#endif
struct RIBuildBlasDesc;
struct RIQueue;
struct RIAccelStructure;
struct RIBuildTlasDesc;
struct RICommandRingElement;
struct RIQueryPool;
struct RIProgram;
struct RITimeline;

enum RIQueueType_e {
  RI_QUEUE_GRAPHICS,
  RI_QUEUE_COMPUTE,
  RI_QUEUE_COPY,
  RI_QUEUE_LEN
};

typedef uint64_t RIDeviceSize;

enum RIAttachmentLoadOp_e {
  RI_ATTACHMENT_LOAD_OP_LOAD,
  RI_ATTACHMENT_LOAD_OP_CLEAR,
  RI_ATTACHMENT_LOAD_OP_DONT_CARE,
};

enum RIAttachmentStoreOp_e {
  RI_ATTACHMENT_STORE_OP_STORE,
  RI_ATTACHMENT_STORE_OP_DONT_CARE,
};

struct RIRect {
  int32_t x;
  int32_t y;
  uint32_t width;
  uint32_t height;
};

struct RIViewport {
  float x;
  float y;
  float width;
  float height;
  float depthMin;
  float depthMax;
  // THE Y CONVENTION (verified by pixels on Vulkan and Metal, tests/ri_raster_test.c):
  //
  // RI uses Vulkan-style signed-height viewports. Shared draws use exactly one
  // form, {x, y + h, w, -h} for the pixel rectangle {x, y, w, h} (so the full
  // target is {0, targetHeight, targetWidth, -targetHeight}): width positive,
  // height negative, y the BOTTOM edge. With it every backend rasterizes
  //   - clip/NDC y = +1 at the top row of the target, y = -1 at the bottom,
  //   - NDC x = -1 at the left, depth 0..1,
  //   - SV_Position / texel (0,0) at the top-left,
  //   - a triangle that is clockwise on screen as RI_FRONT_FACE_CLOCKWISE,
  // i.e. the D3D/Metal picture. Shaders pair with it by emitting
  // ndc = float2(2,-2)*uv + float2(-1,1). Scissors and renderArea are always
  // top-left-origin pixel rectangles and are not affected by the viewport sign.
  //
  // A positive height is Vulkan's native mapping (NDC y = -1 at the top) and has
  // no D3D12 or Metal equivalent (both take a positive extent and always map NDC
  // y=+1 to the top), so the image comes out vertically flipped there, with the
  // winding reversed; setViewport warns once on those backends.
  // originBottomLeft requests that form explicitly; D3D12 and Metal reject it
  // (the viewport is left unchanged) rather than silently reorienting -- keep
  // it false for shared draws.
  bool originBottomLeft;
};

struct RIClearValue {
  float color[4];
  float depth;
  uint32_t stencil;
};

// One color or depth/stencil attachment for RICmd::vk_d3d12_beginRendering.
// `view` references the RITextureView abstraction, so one call site serves
// both backends.
struct RIRenderingAttachment {
  struct RITextureView view;
  uint8_t loadOp;  // RIAttachmentLoadOp_e
  uint8_t storeOp; // RIAttachmentStoreOp_e
  // Depth attachment only: bind as DEPTH_READ_ONLY_OPTIMAL (depth-tested but
  // not written) instead of DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
  bool readOnly;
  // Depth/stencil attachment: when the view's format carries a stencil aspect,
  // set hasStencil to also bind it as a stencil attachment with its own
  // load/store (a pass may load depth but clear stencil). clearValue.stencil
  // supplies the clear. When hasStencil, the depth aspect binds as
  // DEPTH_ATTACHMENT_OPTIMAL and the stencil aspect as
  // STENCIL_ATTACHMENT_OPTIMAL.
  bool hasStencil;
  uint8_t stencilLoadOp;  // RIAttachmentLoadOp_e
  uint8_t stencilStoreOp; // RIAttachmentStoreOp_e
  struct RIClearValue clearValue;
};

// Attachments are RITextureViews; the view selects the mip and layer rendered
// to (baseMip / baseLayer, one layer). All attachments must have the same
// extent and sample count. renderArea should cover the whole attachment
// extent: Vulkan applies load/clear ops only inside it, Metal applies them to
// the whole attachment and only seeds the scissor with it.
struct RIBeginRenderingDesc {
  struct RIRect renderArea;
  uint32_t colorCount;
  const struct RIRenderingAttachment *colors;
  const struct RIRenderingAttachment *depthStencil; // nullable
};

#if (DEVICE_IMPL_D3D12)
#define RI_D3D12_RTV_DESCRIPTOR_CAPACITY 256u
#define RI_D3D12_DSV_DESCRIPTOR_CAPACITY 128u
// UAV clears per command-list recording. The ray-traced path's largest burst is
// the one-time denoiser/reservoir init (nine images in a single loop), so this
// leaves ample headroom without reserving a meaningful amount of heap.
#define RI_D3D12_UAV_CLEAR_DESCRIPTOR_CAPACITY 64u
#define RI_D3D12_MAX_COLOR_ATTACHMENTS 8u
struct RID3D12ActiveAttachment {
  ID3D12Resource *resource;
  int32_t x, y;
  uint32_t width, height;
  uint32_t baseMip, baseLayer, layerNum;
  uint8_t loadOp;
  uint8_t storeOp;
  uint8_t stencilLoadOp;
  uint8_t stencilStoreOp;
  // The caller declared the stencil aspect, i.e. the stencil load/store ops are
  // meaningful. Distinct from planeCount, which is what the resource actually
  // has: a D32S8 target is always two planes even when the pass only binds
  // depth, and DiscardResource addresses planes, not aspects.
  bool hasStencil;
  bool depthWritable;
  bool stencilWritable;
  uint8_t planeCount;
};
#endif

#if (DEVICE_IMPL_MTL)
// Vertex streams live at buffer slots [BASE, BASE+COUNT) of the vertex stage;
// the slots below BASE are left to shader resources, matching the reflection
// contract of the Metal shader build (premake/slang.lua).
#define RI_MTL_VERTEX_BUFFER_BASE 16u
#define RI_MTL_MAX_VERTEX_BUFFERS 15u
#define RI_MTL_MAX_COLOR_ATTACHMENTS 8u
struct RIMTLBindingState; // RIProgram-owned shadow binding state (RIMTL.h)

#define RI_MTL_MAX_LABELS 8

// Per-command-buffer recording state. Metal binds resources to encoders, not
// to the command buffer, and RI lets callers bind pipelines and descriptor
// sets outside a rendering scope, so everything bound is shadowed here and
// applied to whichever encoder is live when a draw/dispatch is recorded.
struct RIMTLCmdState {
  struct mtlc_command_queue queue;       // borrowed from RIPool
  struct mtlc_command_buffer cmdBuffer;  // retained from begin() to submit
  // At most one encoder is open at a time. Render encoders live exactly for
  // the mtl_beginRecording scope; compute and blit encoders open lazily
  // and close when another kind is needed or the command buffer ends.
  struct mtlc_render_command_encoder render;
  struct mtlc_compute_command_encoder compute;
  struct mtlc_blit_command_encoder blit;
  struct mtlc_acceleration_structure_command_encoder accel;
  uint32_t encoderEpoch; // bumped per encoder; residency/rebind bookkeeping

  // GPU timestamps (RIGpuProfiler): when tsBuffer is set, encoder i writes its
  // start and end into samples 2i and 2i+1, up to tsEncoderCap encoders.
  // Cleared at begin(); the profiler sets it per frame.
  struct mtlc_counter_sample_buffer tsBuffer;
  uint32_t tsEncoderCount;
  uint32_t tsEncoderCap;
  // Innermost open RIGpuProfiler scope; each new encoder takes it as its
  // label so Xcode captures read like the overlay. Interned by the profiler
  // (stable for the process); null = leave encoders unlabelled.
  const char *encoderLabel;
  // Labels opened with ri_cmd_begin_label, outermost first. Deeper ones are counted only.
  const char *labels[RI_MTL_MAX_LABELS];
  uint32_t labelDepth;

  // Active rendering scope.
  // Which entry point(s) the open scope was begun through: bit 0
  // ri_cmd_begin_rendering, bit 1 ri_cmd_mtl_begin_recording. A caller that
  // still issues both for one pass opens one encoder, not two.
  uint8_t renderScopeApi;
  uint32_t renderWidth;
  uint32_t renderHeight;
  uint32_t colorFormats[RI_MTL_MAX_COLOR_ATTACHMENTS]; // mtlc_pixel_format
  uint32_t depthFormat;   // mtlc_pixel_format, 0 = none
  uint32_t stencilFormat; // mtlc_pixel_format, 0 = none
  uint8_t colorCount;
  uint8_t sampleCount;

  // Draw state that Metal takes per draw call rather than as bound state.
  uint8_t primitiveType; // mtlc_primitive_type of the bound pipeline
  uint8_t indexType;     // mtlc_index_type
  struct mtlc_buffer indexBuffer;
  uint64_t indexOffset;
  struct mtlc_buffer vertexBuffers[RI_MTL_MAX_VERTEX_BUFFERS];
  uint64_t vertexOffsets[RI_MTL_MAX_VERTEX_BUFFERS];
  uint32_t vertexDirtyMask;

  // Compute: Metal dispatches need the threadgroup size the pipeline was
  // compiled with; captured from reflection at bindComputePipeline.
  uint32_t threadsPerThreadgroup[3];

  // Occlusion queries: the render pass must name its visibility buffer before
  // the encoder exists, so the device-wide query buffer is always attached.
  struct mtlc_buffer visibilityBuffer;

  struct RIMTLBindingState *binding; // owned; allocated by RICmd::init
  struct RIDevice *device;           // borrowed
};
#endif

struct RIBufferTextureCopyDesc {
  RIDeviceSize bufferOffset;
  // Vulkan reads the texel counts; D3D12 reads the byte pitches and copies
  // with a PLACED_FOOTPRINT source.
  uint32_t bufferRowLength;   // texels (Vulkan VkBufferImageCopy)
  uint32_t bufferImageHeight; // texels (Vulkan VkBufferImageCopy)
  uint32_t bytesPerRow;       // bytes  (D3D12 row pitch)
  uint32_t bytesPerImage;     // bytes  (D3D12 slice pitch)
  uint32_t mipLevel;
  uint32_t arrayLayer;
  int32_t x, y, z;
  uint32_t width, height, depth;
};

// NOTE the field order: the source subresource comes FIRST and the extent
// LAST. A positional `{width, height, 1}` therefore fills srcMipLevel,
// srcArrayLayer and srcX instead, leaving the extent zeroed -- set the fields
// by name. depth defaults to 1 so a 2D copy built with `= {}` is valid.
struct RIImageCopyDesc {
  uint32_t srcMipLevel;
  uint32_t srcArrayLayer;
  int32_t srcX, srcY, srcZ;
  uint32_t dstMipLevel;
  uint32_t dstArrayLayer;
  int32_t dstX, dstY, dstZ;
  uint32_t width, height;
  uint32_t depth; /* 0 is treated as 1 */
};

// Scaled / format-converting copy between two colour subresources
// (ri_cmd_blit_image). Rectangles are in texels of the named mip, must be
// non-empty and lie inside it. Mirrored blits are not supported.
enum RIBlitFilter_e {
  RI_BLIT_FILTER_NEAREST,
  RI_BLIT_FILTER_LINEAR, // not for integer formats
};

struct RIImageBlitDesc {
  uint32_t srcMipLevel;
  uint32_t srcArrayLayer;
  int32_t srcX, srcY;
  uint32_t srcWidth, srcHeight;
  uint32_t dstMipLevel;
  uint32_t dstArrayLayer;
  int32_t dstX, dstY;
  uint32_t dstWidth, dstHeight;
  uint8_t filter; // RIBlitFilter_e
};

// Clear value of a colour texture; the member read follows the texture's
// format (f: UNORM/SNORM/FLOAT/sRGB, u: UINT, i: SINT).
union RIClearColor {
  float f[4];
  uint32_t u[4];
  int32_t i[4];
};

struct RIClearTextureDesc {
  uint32_t mipLevel;
  uint32_t arrayLayer; // 3D textures: ignored, every depth slice of the mip is cleared
  // The state the texture is in (RIResourceState_e); it selects the Vulkan
  // layout. One of the storage / GENERAL / CLEAR_STORAGE states or COPY_DST.
  // 0 means RI_RESOURCE_STATE_CLEAR_STORAGE (GENERAL layout).
  uint32_t state;
  union RIClearColor color;
};

// Which side of a pass a timestamp marks (ri_cmd_write_timestamp). Vulkan and
// D3D12 sample the GPU clock at the command; Metal can only sample at encoder
// boundaries, so BEGIN resolves to the start of the first encoder recorded
// after the call and END to the end of the last encoder recorded before it.
enum RITimestampEdge_e {
  RI_TIMESTAMP_BEGIN,
  RI_TIMESTAMP_END,
};

struct RIPool {
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkQueue queue;
      VkCommandPool pool;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12CommandAllocator *allocator; // owned; released in dispose
      ID3D12CommandQueue *queue;         // borrowed from RIDevice::d3d12.queues[]
      uint8_t type;                      // D3D12_COMMAND_LIST_TYPE captured at init
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      struct mtlc_command_queue queue; // borrowed from RIDevice::mtl.queues[]
    } mtl;
#endif
  };
};

void ri_pool_init(struct RIPool *pool, struct RIDevice *device, struct RIQueue *queue);
void ri_pool_reset(struct RIPool *pool, struct RIDevice *device);
void ri_pool_dispose(struct RIPool *pool, struct RIDevice *device);

struct RICmd {
  struct RIBarrierCapabilities barrierCapabilities;
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkCommandPool pool;
      VkCommandBuffer cmd;
      uint8_t borrowed; /* wraps a host command buffer; dispose leaves it alone */
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12CommandAllocator *allocator; // borrowed from the RIPool; not owned
      ID3D12GraphicsCommandList *cmdList; // owned; released in dispose
      // Obtained via cmdList->QueryInterface at init when supported; NULL on older runtimes.
      ID3D12GraphicsCommandList7 *cmdList7;
      uint32_t enhancedBarriersSupported : 1;
      // CPU-only heaps used to materialize dynamic-rendering attachments.
      // They are command-owned because descriptors are valid only while this
      // command list is being recorded.
      ID3D12DescriptorHeap *rtvHeap;
      ID3D12DescriptorHeap *dsvHeap;
      D3D12_CPU_DESCRIPTOR_HANDLE rtvStart;
      D3D12_CPU_DESCRIPTOR_HANDLE dsvStart;
      uint32_t rtvDescriptorSize;
      uint32_t dsvDescriptorSize;
      uint32_t rtvCount;
      uint32_t dsvCount;
      // ClearUnorderedAccessView* needs the UAV in two places at once: a GPU
      // handle in the bound shader-visible heap and a CPU handle in a
      // non-shader-visible one. Neither can come from the device-wide descriptor
      // arena (its release path quarantines a range until teardown unless a
      // fence retires it), so clears carry their own pair of small command-owned
      // heaps, bump-allocated and reset per recording like the RTV/DSV arenas
      // above. clearStorageImage binds uavClearGpuHeap for the clear and
      // restores the previous heaps afterwards.
      ID3D12DescriptorHeap *uavClearCpuHeap;
      ID3D12DescriptorHeap *uavClearGpuHeap;
      D3D12_CPU_DESCRIPTOR_HANDLE uavClearCpuStart;
      D3D12_CPU_DESCRIPTOR_HANDLE uavClearGpuHeapCpuStart;
      D3D12_GPU_DESCRIPTOR_HANDLE uavClearGpuStart;
      uint32_t uavClearDescriptorSize;
      uint32_t uavClearCount;
      uint32_t activeColorCount;
      bool activeDepth;
      // Last D3D12 root-signature binding kind; selects Set*Root32BitConstants.
      bool computePipelineBound;
      // Root signature currently bound at each bind point. Setting a root
      // signature invalidates every root argument, so a redundant set has to
      // be elided: passes that bind descriptors once and then call
      // bindPipeline per draw would otherwise lose their descriptor tables on
      // every iteration after the first.
      ID3D12RootSignature *boundGraphicsRootSignature;
      ID3D12RootSignature *boundComputeRootSignature;
      // Shader-visible heaps currently bound. Changing heaps also invalidates
      // descriptor-table root arguments, so the same elision applies.
      ID3D12DescriptorHeap *boundResourceHeap;
      ID3D12DescriptorHeap *boundSamplerHeap;
      // Root-argument bookkeeping, used by the debug-only draw-time check that
      // catches a draw whose program needs a root parameter nothing has
      // written since the last invalidation. Kept out of any #if so a debug
      // and a release translation unit cannot disagree about RICmd's layout.
      // "Set" is every parameter written; "Table" is the subset that is a
      // descriptor table, which a descriptor-heap change invalidates while
      // leaving root constants intact. "Required" comes from the bound
      // program; "Reported" de-duplicates the diagnostic.
      uint64_t graphicsRootArgsSet;
      uint64_t computeRootArgsSet;
      uint64_t graphicsRootTableArgs;
      uint64_t computeRootTableArgs;
      uint64_t graphicsRootArgsRequired;
      uint64_t computeRootArgsRequired;
      uint64_t rootArgsReported;
      const char *boundPipelineDebugName;
      struct RIDevice *device;
      uint32_t vertexBindingCount;
      uint32_t vertexBindingStrides[RI_D3D12_VERTEX_STRIDE_COUNT];
      uint32_t vertexBufferCacheValidMask;
      D3D12_VERTEX_BUFFER_VIEW vertexBufferViews[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
      struct RID3D12ActiveAttachment activeColors[RI_D3D12_MAX_COLOR_ATTACHMENTS];
      struct RID3D12ActiveAttachment activeDepthAttachment;
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct RIMTLCmdState mtl;
#endif
  };
};

void ri_cmd_init(struct RICmd *cmd, struct RIDevice *device, struct RIPool *pool);
void ri_cmd_begin(struct RICmd *cmd, struct RIDevice *device);
void ri_cmd_end(struct RICmd *cmd, struct RIDevice *device);
void ri_cmd_dispose(struct RICmd *cmd, struct RIDevice *device);
bool ri_cmd_is_empty(const struct RICmd *cmd);

#if (DEVICE_IMPL_VULKAN)
/* Wraps a command buffer the host already began, so RI passes can record into it.
 * Never call begin/end/dispose-for-real on it; ri_cmd_dispose only zeroes it. */
struct RICmd ri_cmd_wrap_vk(struct RIDevice *device, VkCommandBuffer cmd);
#endif

void ri_cmd_dispatch(struct RICmd *cmd, struct RIDevice *device, uint32_t groupCountX,
                     uint32_t groupCountY, uint32_t groupCountZ);
void ri_cmd_dispatch_indirect(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *buffer,
                              RIDeviceSize offset);
void ri_cmd_draw(struct RICmd *cmd, struct RIDevice *device, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance);
void ri_cmd_draw_indexed(struct RICmd *cmd, struct RIDevice *device, uint32_t indexCount,
                         uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset,
                         uint32_t firstInstance);
void ri_cmd_draw_indirect(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *buffer,
                          RIDeviceSize offset, uint32_t drawCount, uint32_t stride);
void ri_cmd_draw_indexed_indirect(struct RICmd *cmd, struct RIDevice *device,
                                  struct RIBuffer *buffer, RIDeviceSize offset, uint32_t drawCount,
                                  uint32_t stride);
void ri_cmd_draw_indirect_count(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *buffer,
                                RIDeviceSize offset, struct RIBuffer *countBuffer,
                                RIDeviceSize countOffset, uint32_t maxDrawCount, uint32_t stride);

void ri_cmd_copy_buffer(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *src,
                        RIDeviceSize srcOffset, struct RIBuffer *dst, RIDeviceSize dstOffset,
                        RIDeviceSize size);
void ri_cmd_copy_buffer_to_texture(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *src,
                                   struct RITexture *dst,
                                   const struct RIBufferTextureCopyDesc *desc);
void ri_cmd_copy_texture_to_buffer(struct RICmd *cmd, struct RIDevice *device,
                                   struct RITexture *src, struct RIBuffer *dst,
                                   const struct RIBufferTextureCopyDesc *desc);
void ri_cmd_copy_image(struct RICmd *cmd, struct RIDevice *device, struct RITexture *src,
                       struct RITexture *dst, const struct RIImageCopyDesc *desc);
/* Clears mip 0 / layer 0 of a storage image in a storage (GENERAL) state. */
void ri_cmd_clear_storage_image(struct RICmd *cmd, struct RIDevice *device, struct RITexture *image,
                                const float color[4]);
/* Clears one mip / layer of a colour texture of any format, float or integer.
 * Outside a rendering scope. Metal clears with a render-pass load action, so the
 * texture needs RI_USAGE_SHADER_RESOURCE_STORAGE or RI_USAGE_COLOR_ATTACHMENT.
 * D3D12: only mip 0 / layer 0 of a float-format storage image (logged otherwise). */
void ri_cmd_clear_texture(struct RICmd *cmd, struct RIDevice *device, struct RITexture *texture,
                          const struct RIClearTextureDesc *desc);
/* Scaled copy with filtering (vkCmdBlitImage). src must be in COPY_SRC and dst in
 * COPY_DST state; outside a rendering scope. Uncompressed colour formats, 2D /
 * 2D-array / cube textures (not 3D, not multisampled), both float/normalized or
 * both the same integer class. Metal has no scaling blit and draws it with an
 * internal pipeline: there dst needs RI_USAGE_COLOR_ATTACHMENT or
 * RI_USAGE_SHADER_RESOURCE_STORAGE and src RI_USAGE_SHADER_RESOURCE or
 * RI_USAGE_TRANSFER_SRC. Not implemented on D3D12 (logs an error). */
void ri_cmd_blit_image(struct RICmd *cmd, struct RIDevice *device, struct RITexture *src,
                       struct RITexture *dst, const struct RIImageBlitDesc *desc);
/* Fills [offset, offset + size) with the 32-bit `value` repeated (vkCmdFillBuffer).
 * offset and size must be multiples of 4; outside a rendering scope. Not
 * implemented on D3D12 (logs an error). */
void ri_cmd_fill_buffer(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *buffer,
                        RIDeviceSize offset, RIDeviceSize size, uint32_t value);

void ri_cmd_reset_query_pool(struct RICmd *cmd, struct RIDevice *device, struct RIQueryPool *pool,
                             uint32_t first, uint32_t count);
void ri_cmd_begin_query(struct RICmd *cmd, struct RIDevice *device, struct RIQueryPool *pool,
                        uint32_t index);
void ri_cmd_end_query(struct RICmd *cmd, struct RIDevice *device, struct RIQueryPool *pool,
                      uint32_t index);
void ri_cmd_resolve_query_pool(struct RICmd *cmd, struct RIDevice *device, struct RIQueryPool *pool,
                               uint32_t first, uint32_t count);
/* Records the GPU clock into query `index` of an RI_QUERY_TYPE_TIMESTAMP pool
 * (reset the range first). `edge` is an RITimestampEdge_e; see there for what
 * Metal measures. Read the ticks back with ri_query_pool_get_results once the
 * submit has completed and convert with ri_query_pool_timestamp_period_ns. */
void ri_cmd_write_timestamp(struct RICmd *cmd, struct RIDevice *device, struct RIQueryPool *pool,
                            uint32_t index, uint8_t edge);
void ri_cmd_write_accel_compacted_size(struct RICmd *cmd, struct RIDevice *device,
                                       struct RIQueryPool *pool, uint32_t index,
                                       struct RIAccelStructure *as);
void ri_cmd_compact_accel_structure(struct RICmd *cmd, struct RIDevice *device,
                                    struct RIAccelStructure *dst, struct RIAccelStructure *src);

/* Rendering scope, on every backend: Vulkan / D3D12 dynamic rendering, on Metal
 * one MTLRenderCommandEncoder for the given attachments, load/store ops and
 * clear values.
 *
 * Inside a scope: bind pipeline / descriptors / vertex+index buffers, set
 * viewport + scissor, push constants, draws, occlusion queries. NOT inside a
 * scope: dispatch, copies, blits, clears, fills, mip generation, acceleration
 * structure builds, and (to stay portable) barriers. Compute and copy work may
 * directly precede or follow a scope in the same RICmd; Metal switches encoders
 * as needed. Set the viewport and scissor after begin_rendering in every scope:
 * a Metal encoder starts with the full target, Vulkan keeps the previous value.
 * State bound before begin_rendering (pipeline, descriptors, vertex buffers,
 * push constants) carries into the scope on all backends. */
void ri_cmd_begin_rendering(struct RICmd *cmd, struct RIDevice *device,
                            const struct RIBeginRenderingDesc *desc);
void ri_cmd_end_rendering(struct RICmd *cmd, struct RIDevice *device);
/* Deprecated Metal-only spelling of the pair above, kept for call sites that
 * issue both: when the scope is already open (or already closed) through
 * begin/end_rendering these do nothing. No-ops on the other backends. */
void ri_cmd_mtl_begin_recording(struct RICmd *cmd, struct RIDevice *device,
                                const struct RIBeginRenderingDesc *desc);
void ri_cmd_mtl_end_recording(struct RICmd *cmd, struct RIDevice *device);

void ri_cmd_set_viewport(struct RICmd *cmd, struct RIDevice *device,
                         const struct RIViewport *viewport);
void ri_cmd_set_scissor(struct RICmd *cmd, struct RIDevice *device, const struct RIRect *scissor);
void ri_cmd_set_push_constants(struct RICmd *cmd, struct RIDevice *device,
                               struct RIProgram *program, uint32_t offset, uint32_t size,
                               const void *data);

void ri_cmd_build_blas(struct RICmd *cmd, struct RIDevice *device,
                       const struct RIBuildBlasDesc *descs, uint32_t numDescs);
void ri_cmd_build_tlas(struct RICmd *cmd, struct RIDevice *device,
                       const struct RIBuildTlasDesc *descs, uint32_t numDescs);

/* Barriers. RI tracks no resource state: the caller names the before and after state
 * of every transition. */
void ri_cmd_resource_barrier(struct RICmd *cmd, uint32_t memoryBarrierNum,
                             const struct RIMemoryBarrier *memoryBarriers,
                             uint32_t bufferBarrierNum,
                             const struct RIBufferBarrier *bufferBarriers,
                             uint32_t textureBarrierNum,
                             const struct RITextureBarrier *textureBarriers);

static inline void ri_cmd_memory_barrier(struct RICmd *cmd, struct RIMemoryBarrier barrier) {
  ri_cmd_resource_barrier(cmd, 1, &barrier, 0, NULL, 0, NULL);
}
static inline void ri_cmd_buffer_barrier(struct RICmd *cmd, struct RIBufferBarrier barrier) {
  ri_cmd_resource_barrier(cmd, 0, NULL, 1, &barrier, 0, NULL);
}
static inline void ri_cmd_texture_barrier(struct RICmd *cmd, struct RITextureBarrier barrier) {
  ri_cmd_resource_barrier(cmd, 0, NULL, 0, NULL, 1, &barrier);
}
static inline void ri_cmd_texture_barriers(struct RICmd *cmd, uint32_t num,
                                           const struct RITextureBarrier *barriers) {
  ri_cmd_resource_barrier(cmd, 0, NULL, 0, NULL, num, barriers);
}

/* Names the commands up to the matching end_label in graphics debuggers. Metal labels
 * encoders, so there a pass that continues its predecessor's encoder keeps that name;
 * `name` must outlive the command buffer. */
void ri_cmd_begin_label(struct RICmd *cmd, const char *name);
void ri_cmd_end_label(struct RICmd *cmd);

void ri_cmd_bind_index_buffer(struct RICmd *cmd, struct RIDevice *device, struct RIBuffer *buffer,
                              RIDeviceSize offset, enum RIIndexType_e indexType);
/* `offsets` may be NULL for all-zero offsets. At most RI_MAX_VERTEX_BINDINGS (8). */
void ri_cmd_bind_vertex_buffers(struct RICmd *cmd, uint32_t firstBinding, uint32_t count,
                                struct RIBuffer *const *buffers, const RIDeviceSize *offsets);

struct RITimelineOp {
  struct RITimeline *timeline; /* required */
  uint64_t value;              /* returned earlier by ri_timeline_next */
  uint32_t stages;             /* RIStageBits_e mask; 0 => ALL_COMMANDS */
};

struct RISubmitDesc {
  struct RICmd *const *cmds;
  uint32_t cmdCount;
  const struct RITimelineOp *waits;
  uint32_t waitCount;
  const struct RITimelineOp *signals;
  uint32_t signalCount;
  struct RICommandRingElement *completion;
};

struct RIQueue {
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkQueueFlags queueFlags;
      uint16_t queueFamilyIdx;
      uint16_t slotIdx;
      VkQueue queue;
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12CommandQueue *queue; // borrowed from RIDevice::d3d12.queues[i]; not owned here
      uint8_t type;              // D3D12_COMMAND_LIST_TYPE (DIRECT/COMPUTE/COPY)
      uint8_t flags;             // RI_QUEUE_*_BIT bitmask (derived from `type` at creation)
      // Shared by RID3D12_QueueWaitIdle, RIRenderer completion-fence stamping
      // via RID3D12SubmitDesc::completionFence, and RISwapchainPresent; all
      // increment nextFenceValue monotonically.
      ID3D12Fence *fence;        // owned; RID3D12_InitDevice creates it, RID3D12_DisposeDevice releases
      HANDLE fenceEvent;         // manual-reset Win32 event signaled by the fence for waits
      uint64_t nextFenceValue;   // monotonic across all three users
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      struct mtlc_command_queue queue; // borrowed from RIDevice::mtl.queues[i]
      // Completion timeline for waitIdle and the command-ring tokens: every
      // submit signals ++nextValue on this event after its command buffers.
      struct mtlc_shared_event event;  // owned by RIDevice (created in init)
      uint64_t nextValue;
      uint8_t flags; // RI_QUEUE_*_BIT
    } mtl;
#endif
  };
};

void ri_queue_wait_idle(struct RIQueue *queue, struct RIDevice *device);
enum RIResult_e ri_queue_submit(struct RIQueue *queue, struct RIDevice *device,
                                const struct RISubmitDesc *desc);
/* RI_QUEUE_*_BIT capability mask. */
uint32_t ri_queue_get_flags(const struct RIQueue *queue);

#endif
