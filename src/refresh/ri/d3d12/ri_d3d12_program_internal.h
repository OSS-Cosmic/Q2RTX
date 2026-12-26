#ifndef RI_D3D12_PROGRAM_INTERNAL_H
#define RI_D3D12_PROGRAM_INTERNAL_H

/* D3D12 halves of RIProgram and RIBindlessDescriptorSet. In Soma these are private
 * methods and #if (DEVICE_IMPL_D3D12) blocks inside RIProgram.cpp; here the bodies
 * live in d3d12/ri_d3d12_program_*.c and ri_program.c dispatches to them. Not part
 * of the public RI API. */

#include "ri_preamble.h"
#include "ri_program.h"

#if (DEVICE_IMPL_D3D12)

struct RIDevice;
struct RICmd;

/* ri_program_initialize / ri_program_dispose (d3d12/ri_d3d12_program_init.c). */
void ri_program_initialize_d3d12(struct RIProgram *program, struct RIDevice *device,
                                 const struct RIProgramModuleStage *stages, size_t stageCount,
                                 const struct RIBindlessLayout *externalLayouts,
                                 size_t externalLayoutCount, const char *debugName);
void ri_program_dispose_d3d12(struct RIProgram *program, struct RIDevice *device);

/* Pipelines (d3d12/ri_d3d12_program_pipeline.c). Soma: bindD3D12Pipeline,
 * bindD3D12ComputePipeline, bindD3D12RayTracingPipeline, traceD3D12Rays. */
void ri_program_bind_d3d12_pipeline(struct RIProgram *program, struct RIDevice *device,
                                    struct RICmd *cmd, hash_t pipelineHash, const char *debugName,
                                    const struct RIGraphicsPipelineDesc *desc);
void ri_program_bind_d3d12_compute_pipeline(struct RIProgram *program, struct RIDevice *device,
                                            struct RICmd *cmd, hash_t pipelineHash,
                                            const char *debugName);
void ri_program_bind_d3d12_ray_tracing_pipeline(struct RIProgram *program, struct RIDevice *device,
                                                struct RICmd *cmd, hash_t pipelineHash,
                                                const char *debugName,
                                                const struct RIRayTracingPipelineDesc *desc);
void ri_program_trace_d3d12_rays(struct RIProgram *program, struct RICmd *cmd, hash_t pipelineHash,
                                 uint32_t width, uint32_t height, uint32_t depth);

/* The D3D12 block of bindDescriptors (d3d12/ri_d3d12_program_descriptors.c). */
void ri_program_bind_d3d12_descriptors(struct RIProgram *program, struct RIDevice *device,
                                       struct RICmd *cmd, uint32_t frameIndex,
                                       const struct RIProgramDescriptorBinding *bindings,
                                       size_t bindingCount, enum RIBindPoint_e bindPoint);

/* The D3D12 blocks of RIBindlessDescriptorSet (d3d12/ri_d3d12_bindless.c). */
void ri_bindless_descriptor_set_destroy_d3d12(struct RIBindlessDescriptorSet *set,
                                              struct RIDevice *device);
bool ri_bindless_descriptor_set_write_descriptors_d3d12(
    struct RIBindlessDescriptorSet *set, struct RIDevice *device,
    const struct RIBindlessWriteBinding *writes, size_t writeCount,
    const struct RIDescriptorArenaFence *completionFence);
/* The D3D12 block of RIBindlessDescriptorSet::layout(). */
struct RIBindlessD3D12Layout
ri_bindless_descriptor_set_layout_d3d12(const struct RIBindlessDescriptorSet *set);
/* The D3D12 block of RIProgram::bindBindlessDescriptorSet (validation, then
 * ri_program_bind_d3d12_bindless_descriptor_set). */
bool ri_program_bind_bindless_descriptor_set_d3d12(struct RIProgram *program, struct RICmd *cmd,
                                                   struct RIBindlessDescriptorSet *bindless,
                                                   uint32_t setIndex,
                                                   enum RIBindPoint_e bindPoint);

/* ------------------------------------------------------------------ */
/* Shared helpers (d3d12/ri_d3d12_program_common.c). File-static in Soma's
 * RIProgram.cpp; exported here because the D3D12 program code is split over
 * several C files.                                                     */
/* ------------------------------------------------------------------ */

/* The two fields of Soma's RIProgram::ShaderResourceReflection the bind path
 * reads: the Slang type name and the element stride. */
struct RID3D12ReflectedResource {
  const char *type; /* borrowed; never NULL once filled ("" when unknown) */
  uint32_t stride;
};
/* Soma: the `reflectedResource` lambda of bindDescriptors. Finds the Slang
 * reflection record of `binding` (same name hash and register class) in the
 * program's stage reflections (shaderBin[].reflection). Returns false when there
 * is none. */
bool ri_program_d3d12_reflected_resource(const struct RIProgram *program,
                                         const struct RIProgramBindingReflection *binding,
                                         struct RID3D12ReflectedResource *out);

struct RID3D12BufferShape {
  bool raw;
  uint32_t stride;
};

/* `oldResource`/`oldAllocation` point at the slot being replaced. */
void ri_d3d12_replace_slot(ID3D12Resource **oldResource,
                           struct RID3D12MAAllocation **oldAllocation, ID3D12Resource *resource,
                           struct RID3D12MAAllocation *allocation);
/* Drops the references a descriptor-cache entry retained for its bound resources,
 * leaving every slot null. Both arguments are stb_ds arrays (may be NULL). */
void ri_d3d12_release_cache_refs(ID3D12Resource **resources,
                                 struct RID3D12MAAllocation **allocations);
struct RIDescriptorArenaFence ri_d3d12_graphics_retire_fence(struct RIDevice *device);
void ri_d3d12_descriptor_identity(const struct RIDescriptor *descriptor,
                                  ID3D12Resource **resource,
                                  struct RID3D12MAAllocation **allocation);
D3D12_CPU_DESCRIPTOR_HANDLE ri_d3d12_cpu(ID3D12DescriptorHeap *heap, uint32_t index,
                                         uint32_t stride);
D3D12_GPU_DESCRIPTOR_HANDLE ri_d3d12_gpu(ID3D12DescriptorHeap *heap, uint32_t index,
                                         uint32_t stride);
bool ri_d3d12_bufferAllowsUav(ID3D12Resource *resource);
/* `reflection` NULL means "reflection unavailable" (an error, as in Soma). */
bool ri_d3d12_resolveBufferShape(const struct RID3D12ReflectedResource *reflection,
                                 const struct RIDescriptorBufferPayload *payload,
                                 struct RID3D12BufferShape *shape);
DXGI_FORMAT ri_d3d12_srv_format(DXGI_FORMAT format);
bool ri_d3d12_texture_view(D3D12_SHADER_RESOURCE_VIEW_DESC *desc,
                           const struct RIDescriptorTexturePayload *texture);
bool ri_d3d12_texture_uav(D3D12_UNORDERED_ACCESS_VIEW_DESC *desc,
                          const struct RIDescriptorTexturePayload *texture,
                          ID3D12Resource *resource);
bool ri_d3d12BindPointSupported(enum RIBindPoint_e bindPoint);
bool ri_d3d12ComputeRootPath(enum RIBindPoint_e bindPoint);
void ri_log_d3d12_blob(const char *prefix, ID3D10Blob *blob);
/* True for every RIDescriptorType_e value (Soma: IsValidRIDescriptorType). */
bool ri_d3d12_isValidRIDescriptorType(uint8_t type);

#endif
#endif
