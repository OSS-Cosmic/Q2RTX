#ifndef RI_PIPELINE_DESC_H
#define RI_PIPELINE_DESC_H

// Backend-independent description of a graphics / compute / ray-tracing
// pipeline, consumed by the ri_program_bind_*_pipeline functions.
//
// This header must stay free of Vulkan and D3D12 headers, directly and
// transitively -- that is the whole point of it. Both backends translate FROM
// these structs; neither backend's vocabulary appears in one. The include set
// below is the enforced budget (see tests/graphics/ri_pipeline_desc_isolation).
//
// Everything here is a flat, copyable POD: fixed-capacity inline arrays, no
// pointers, no pNext chain. That is deliberate. The Vulkan create-info it
// replaces is a web of pXxxState pointers, which forced every call site to
// build a non-copyable holder struct whose only job was keeping those pointers
// alive. A desc can be passed by value, stored, compared and hashed
// structurally (RIHashGraphicsPipelineDesc) with none of that ceremony.
//
// The state modelled here is the INTERSECTION of what the backends support,
// not Vulkan's superset. Fields the D3D12 PSO path cannot express -- logic op,
// rasterizer discard, depth bounds, sample shading, alpha-to-one -- are absent
// by design rather than present and rejected at bind time.

#include "ri_format.h"   // RI_Format_e
#include "ri_pipeline.h" // RITopology_e, RIBlendFactor_e, ...
#include "ri_hasher.h"       // hash_t

#include <stdbool.h>
#include <stdint.h>


// Matches the Vulkan/D3D12 simultaneous render-target limit.
#define RI_MAX_COLOR_ATTACHMENTS 8
// Kept in step with RI_PROGRAM_MAX_VERTEX_ATTRIBUTES.
#define RI_MAX_VERTEX_ATTRIBUTES 16
#define RI_MAX_VERTEX_BINDINGS 8

struct RIVertexBindingDesc {
  uint32_t binding;
  uint32_t stride;
  enum RIVertexInputRate_e inputRate;
};

// Field order deliberately matches VkVertexInputAttributeDescription and
// D3D12_INPUT_ELEMENT_DESC, which both put format before offset. Porting a
// brace-initialized Vulkan attribute table is common, and format/offset sitting
// the other way round would swap two adjacent same-width fields silently.
struct RIVertexAttributeDesc {
  uint32_t location;
  uint32_t binding;
  enum RI_Format_e format;
  uint32_t offset;
};

struct RIVertexInputDesc {
  struct RIVertexBindingDesc bindings[RI_MAX_VERTEX_BINDINGS];
  uint32_t bindingCount;
  struct RIVertexAttributeDesc attributes[RI_MAX_VERTEX_ATTRIBUTES];
  uint32_t attributeCount;
};

struct RIRasterizationDesc {
  enum RIPolygonMode_e polygonMode;
  enum RICullMode_e cullMode;
  enum RIFrontFace_e frontFace;
  bool depthClamp;
  bool depthBiasEnable;
  float depthBiasConstant;
  float depthBiasClamp;
  float depthBiasSlope;
  // Vulkan-only beyond 1.0 (D3D12 has no line width); kept because every
  // current call site sets it to 1.0f and Vulkan requires a valid value.
  float lineWidth;
};

struct RIStencilFaceDesc {
  enum RIStencilOp_e failOp;
  enum RIStencilOp_e passOp;
  enum RIStencilOp_e depthFailOp;
  enum RICompareFunc_e compareFunc;
  uint32_t compareMask;
  uint32_t writeMask;
};

struct RIDepthStencilDesc {
  bool depthTest;
  bool depthWrite;
  enum RICompareFunc_e depthCompare;
  bool stencilTest;
  // Shared by both faces rather than living in RIStencilFaceDesc, because
  // D3D12 has a single stencil reference (OMSetStencilRef) where Vulkan has
  // one per face. Modelling the intersection keeps the desc portable.
  //
  // It is pipeline state on Vulkan but command-list state on D3D12, so the
  // D3D12 path carries it through PipelineSlot and replays it at bind time --
  // the same treatment topology and vertex strides get.
  uint32_t stencilReference;
  struct RIStencilFaceDesc front;
  struct RIStencilFaceDesc back;
};

struct RIBlendAttachmentDesc {
  bool blendEnable;
  enum RIBlendFactor_e srcColor;
  enum RIBlendFactor_e dstColor;
  enum RIBlendOp_e colorOp;
  enum RIBlendFactor_e srcAlpha;
  enum RIBlendFactor_e dstAlpha;
  enum RIBlendOp_e alphaOp;
  // NOTE: defaults to RGBA, where a zero-initialized
  // VkPipelineColorBlendAttachmentState means "write no channels". Writing all
  // channels is what every call site in the engine actually wants -- but when
  // porting one, do not assume a field left unset here matches a field left
  // unset there.
  enum RIColorWriteMask_e writeMask;
};

// Attachment formats the pipeline renders into. Replaces the pNext-chained
// VkPipelineRenderingCreateInfo; must agree with the RIBeginRenderingDesc the
// pass is recorded inside.
struct RIRenderTargetDesc {
  enum RI_Format_e colorFormats[RI_MAX_COLOR_ATTACHMENTS];
  uint32_t colorCount;
  enum RI_Format_e depthFormat;
  enum RI_Format_e stencilFormat;
};

// Viewport and scissor are absent: both are dynamic state on every pipeline
// this engine creates, with a single viewport and a single scissor. The
// backend translators hardcode that. Should a pass ever need static or
// multiple viewports, add it here rather than reintroducing a dynamic-state
// array.
struct RIGraphicsPipelineDesc {
  struct RIVertexInputDesc vertexInput;
  enum RITopology_e topology;
  bool primitiveRestart;
  struct RIRasterizationDesc raster;
  uint32_t sampleCount; // RISampleCount_e; 0/1 = no MSAA
  bool alphaToCoverage;
  struct RIDepthStencilDesc depthStencil;
  struct RIBlendAttachmentDesc blend[RI_MAX_COLOR_ATTACHMENTS];
  uint32_t blendCount;
  struct RIRenderTargetDesc renderTarget;
};

// No state today: a compute pipeline is fully described by the program's
// shader stage and root/pipeline layout. Named so the three bind* entry points
// stay symmetric and so per-pipeline compute state has somewhere to land.
struct RIComputePipelineDesc {
  uint8_t unused; /* C needs at least one member */
};

struct RIRayTracingPipelineDesc {
  uint32_t maxRecursionDepth;
  // Largest ray payload and hit-attribute struct any shader in the pipeline
  // declares, in bytes. Vulkan reads both out of the SPIR-V, so it ignores
  // them; DXR cannot and needs them up front
  // (D3D12_RAYTRACING_SHADER_CONFIG). Under-declaring corrupts the trace
  // silently rather than failing pipeline creation, so callers state the size
  // of the payload struct their shaders actually use.
  //
  // The default attribute size is the 2 barycentrics of
  // BuiltInTriangleIntersectionAttributes, which is what every triangle hit
  // group without an intersection shader gets.
  uint32_t maxPayloadSize;
  uint32_t maxAttributeSize;
};

// Structural hash over every field that affects pipeline compilation. Folded
// into the pipeline cache key by the bind* overloads so two distinct states
// cannot collide on a caller-supplied variant hash.
/* The descs have non-zero defaults (fill mode, write masks, depth compare, line width,
 * sample count), so start from these and override, never from a zeroed struct. */
struct RIBlendAttachmentDesc ri_blend_attachment_desc_default(void);
struct RIGraphicsPipelineDesc ri_graphics_pipeline_desc_default(void);
struct RIRayTracingPipelineDesc ri_ray_tracing_pipeline_desc_default(void);

hash_t RIHashGraphicsPipelineDesc(hash_t seed, const struct RIGraphicsPipelineDesc *desc);


#endif // RI_PIPELINE_DESC_H
