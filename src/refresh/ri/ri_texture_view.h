#ifndef RI_TEXTURE_VIEW_H
#define RI_TEXTURE_VIEW_H

#include "ri_defines.h"
#include "ri_texture.h"
#include "ri_hasher.h"
#include <stdint.h>

#include "ri_preamble.h"

struct RIDevice;
struct RIRenderer;

enum RITextureViewType_e {
  RI_VIEWTYPE_SHADER_RESOURCE_1D,
  RI_VIEWTYPE_SHADER_RESOURCE_1D_ARRAY,
  RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D,
  RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_1D_ARRAY,
  RI_VIEWTYPE_SHADER_RESOURCE_2D,
  RI_VIEWTYPE_SHADER_RESOURCE_2D_ARRAY,
  RI_VIEWTYPE_SHADER_RESOURCE_CUBE,
  RI_VIEWTYPE_SHADER_RESOURCE_CUBE_ARRAY,
  RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D,
  RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_2D_ARRAY,
  RI_VIEWTYPE_SHADER_RESOURCE_3D,
  RI_VIEWTYPE_SHADER_RESOURCE_STORAGE_3D,

  RI_VIEWTYPE_COLOR_ATTACHMENT,
  RI_VIEWTYPE_DEPTH_STENCIL_ATTACHMENT,
  RI_VIEWTYPE_DEPTH_READONLY_STENCIL_ATTACHMENT,
  RI_VIEWTYPE_DEPTH_ATTACHMENT_STENCIL_READONLY,
  RI_VIEWTYPE_DEPTH_STENCIL_READONLY,
  RI_VIEWTYPE_SHADING_RATE_ATTACHMENT
};

// Backend-neutral image-view descriptor consumed by ri_texture_view_create.
struct RITextureViewDesc {
  enum RITextureViewType_e viewType;
  uint32_t format; // RI_Format_e (view format; may reinterpret the image format)
  uint32_t baseMip;
  uint32_t mipNum;
  uint32_t baseLayer;
  uint32_t layerNum;
};

struct RITextureView {
  union {
#if (DEVICE_IMPL_VULKAN)
    struct {
      VkImageView image;
      uint8_t borrowed; /* not owned: dispose leaves the VkImageView alone */
    } vk;
#endif
#if (DEVICE_IMPL_D3D12)
    struct {
      ID3D12Resource *resource;  // borrowed from RITexture; not owned here
      struct RID3D12MAAllocation *allocation; // borrowed allocation identity snapshot
      uint32_t format;           // DXGI_FORMAT of the view
      uint32_t viewType;         // RITextureViewType_e snapshot
      uint32_t baseMip;
      uint32_t mipNum;
      uint32_t baseLayer;
      uint32_t layerNum;
    } d3d12;
#endif
#if (DEVICE_IMPL_MTL)
    struct {
      // A real MTLTexture view (newTextureViewWithPixelFormat:...), owned
      // unless `borrowed`. Attachment views keep the parent texture and pick
      // the subresource through level/slice on the render-pass descriptor,
      // which also covers swapchain drawables that cannot be re-viewed.
      struct mtlc_texture texture;
      struct mtlc_texture parent; // borrowed RITexture::mtl.texture
      uint32_t baseMip;
      uint32_t baseLayer;
      uint32_t layerNum;
      uint8_t borrowed;
    } mtl;
#endif
  };
  // Neutral view identity and subresource description, available even when
  // the active backend has no Vulkan image-view handle.
  const struct RITexture *resource;
  uint32_t dimension; // RITextureType_e
  uint32_t format;    // RI_Format_e
  uint32_t viewType;  // RITextureViewType_e
  uint32_t baseMip;
  uint32_t mipNum;
  uint32_t baseLayer;
  uint32_t layerNum;
  hash_t cookie;
};

/* Creates a view over `tex` (VK: vkCreateImageView). The caller owns the view and
 * disposes it. A non-zero `hash` overrides the random cookie. */
struct RITextureView ri_texture_view_create(struct RIDevice *device, const struct RITexture *tex,
                                            const struct RITextureViewDesc *desc, hash_t hash);
/* Destroys the view (unless borrowed) and zeroes the struct. */
void ri_texture_view_dispose(struct RITextureView *view, struct RIDevice *device);
bool ri_texture_view_is_empty(const struct RITextureView *view);

#if (DEVICE_IMPL_VULKAN)
/* Wraps a VkImageView the caller owns. `resource` may be NULL when the host has no
 * RITexture for the image; `desc` describes what the view covers. */
struct RITextureView ri_texture_view_wrap_vk(VkImageView view, const struct RITexture *resource,
                                             const struct RITextureViewDesc *desc);
#endif

#endif
