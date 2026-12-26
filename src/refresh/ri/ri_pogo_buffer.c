#include "ri_pogo_buffer.h"
#include "ri_renderer.h"

#include <stdio.h>

static void ri__pogo_release_texture(struct RIDevice *device, void *payload) {
  (void)device;
  struct RISharedTexture shared = {(struct RISharedTextureInternal *)payload};
  RISharedTexture_release(&shared);
}

static void ri__pogo_release_view(struct RIDevice *device, void *payload) {
  (void)device;
  struct RISharedTextureView shared = {(struct RISharedTextureViewInternal *)payload};
  RISharedTextureView_release(&shared);
}

/* Hands this owner's references to the deferred queue (views before the textures
 * they point into) and nulls the handles. */
static void ri__pogo_retire(struct RI_PogoBuffer *pogo, struct RIDeferredFree *deferred) {
  for (size_t p = 0; p < 2; p++) {
    if (deferred) {
      if (pogo->pogoView[p].internal)
        ri_deferred_free_push(deferred, ri__pogo_release_view, pogo->pogoView[p].internal);
      if (pogo->attachmentView[p].internal)
        ri_deferred_free_push(deferred, ri__pogo_release_view, pogo->attachmentView[p].internal);
      if (pogo->textures[p].internal)
        ri_deferred_free_push(deferred, ri__pogo_release_texture, pogo->textures[p].internal);
      pogo->pogoView[p].internal = NULL;
      pogo->attachmentView[p].internal = NULL;
      pogo->textures[p].internal = NULL;
    } else {
      RISharedTextureView_release(&pogo->pogoView[p]);
      RISharedTextureView_release(&pogo->attachmentView[p]);
      RISharedTexture_release(&pogo->textures[p]);
    }
  }
}

void RI_PogoBufferInit(struct RIDevice *device, struct RI_PogoBuffer *pogo,
                       struct RIDeferredFree *deferred, uint32_t width, uint32_t height,
                       enum RI_Format_e format) {
  ri__pogo_retire(pogo, deferred);
  pogo->attachmentIndex = 0;

  struct RITextureDesc desc = {0};
  desc.type = RI_TEXTURE_2D;
  desc.format = format;
  desc.width = width;
  desc.height = height;
  // STORAGE lets a compute pass write the attachment half via an RWTexture2D; still
  // color-attachment + sampled for raster passes. TRANSFER_SRC/DST back blits.
  desc.usage = RI_USAGE_COLOR_ATTACHMENT | RI_USAGE_SHADER_RESOURCE |
               RI_USAGE_SHADER_RESOURCE_STORAGE | RI_USAGE_TRANSFER_SRC |
               RI_USAGE_TRANSFER_DST;

  for (size_t p = 0; p < 2; p++) {
    pogo->textures[p] = RISharedTexture_make(device, ri_texture_create(device, &desc, 0));
    struct RITexture *texture = RISharedTexture_get(pogo->textures[p]);
    if (!RISharedTexture_is_empty(pogo->textures[p])) {
      char debugName[32];
      snprintf(debugName, sizeof(debugName), "PogoBuffer.half[%zu]", p);
      ri_texture_set_debug_object_name(texture, device, debugName);
    }

    struct RITextureViewDesc viewDesc = {0};
    viewDesc.viewType = RI_VIEWTYPE_SHADER_RESOURCE_2D;
    viewDesc.format = format;
    viewDesc.mipNum = 1;
    viewDesc.layerNum = 1;
    pogo->pogoView[p] =
        RISharedTextureView_make(device, ri_texture_view_create(device, texture, &viewDesc, 0));

    viewDesc.viewType = RI_VIEWTYPE_COLOR_ATTACHMENT;
    pogo->attachmentView[p] =
        RISharedTextureView_make(device, ri_texture_view_create(device, texture, &viewDesc, 0));
  }
}

void RI_PogoBufferDestroy(struct RIDevice *device, struct RI_PogoBuffer *pogo,
                          struct RIDeferredFree *deferred) {
  (void)device;
  ri__pogo_retire(pogo, deferred);
}

void RI_PogoBufferToggle(struct RIDevice *device, struct RI_PogoBuffer *pogo,
                         struct RICmd *handle) {
  (void)device;
  struct RITextureBarrier barriers[2];
  barriers[0] =
      RI_PogoShaderBarrier(RISharedTexture_get(pogo->textures[pogo->attachmentIndex]), false);
  pogo->attachmentIndex = ((pogo->attachmentIndex + 1) % 2);
  barriers[1] =
      RI_PogoAttachmentBarrier(RISharedTexture_get(pogo->textures[pogo->attachmentIndex]), false);
  ri_cmd_texture_barriers(handle, 2, barriers);
}
