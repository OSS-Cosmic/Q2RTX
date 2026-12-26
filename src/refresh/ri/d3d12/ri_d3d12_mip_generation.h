#ifndef RI_D3D12_MIP_GENERATION_H
#define RI_D3D12_MIP_GENERATION_H

#include "ri_preamble.h"
#include "ri_texture.h"

#if (DEVICE_IMPL_D3D12)

struct RIDevice;
struct RICmd;
struct RIGenerateMipsDesc;

struct RID3D12MipScratch {
  struct RITexture source;
  struct RITexture intermediate;
  uint32_t format;
  uint32_t width, height, depth, mipNum, layerNum;
  bool is3d;
};

/* A zeroed struct is the constructed-but-uninitialized state. */
struct RID3D12MipGeneration {
  ID3D12RootSignature *root_signature;
  ID3D12PipelineState *pipeline_2d_array;
  ID3D12PipelineState *pipeline_3d;
  ID3D12DescriptorHeap *descriptor_heap[2];
  ID3D12Resource *constant_buffer[2];
  struct RID3D12MAAllocation *constant_allocation[2];
  uint8_t *constant_data[2];
  uint32_t constant_offset[2];
  uint32_t descriptor_offset[2];
  uint32_t descriptor_capacity[2];
  bool constant_mapped[2];
  uint32_t descriptor_size;
  bool initialized;
  struct RID3D12MipScratch *scratch[2]; /* stb_ds arrays */
};

bool ri_d3d12_mip_generation_init(struct RID3D12MipGeneration *self, struct RIDevice *device);
static inline bool ri_d3d12_mip_generation_is_ready(const struct RID3D12MipGeneration *self) {
  return self->initialized;
}
void ri_d3d12_mip_generation_dispose(struct RID3D12MipGeneration *self, struct RIDevice *device);
void ri_d3d12_mip_generation_reclaim(struct RID3D12MipGeneration *self, struct RIDevice *device,
                                     uint32_t descriptorSet);
bool ri_d3d12_mip_generation_generate(struct RID3D12MipGeneration *self, struct RIDevice *device,
                                      struct RICmd *cmd, uint32_t descriptorSet,
                                      const struct RIGenerateMipsDesc *desc);
bool RID3D12_MipFormatSupported(struct RIDevice *device, uint32_t format, bool is3d);
#endif

#endif
