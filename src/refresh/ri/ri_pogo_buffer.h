#ifndef RI_POGO_BUFFER_H
#define RI_POGO_BUFFER_H

/* Ping-pong colour target: two same-sized textures, one bound as the attachment
 * and the other sampled; RI_PogoBufferToggle swaps their roles. */

#include "ri_deferred_free.h"
#include "ri_format.h"
#include "ri_shared_pointer.h"
#include "ri_types.h"

RI_SHARED_DEFINE(RISharedTexture, struct RITexture, ri_texture_is_empty, ri_texture_dispose)
RI_SHARED_DEFINE(RISharedTextureView, struct RITextureView, ri_texture_view_is_empty,
                 ri_texture_view_dispose)

struct RI_PogoBuffer {
	struct RISharedTexture textures[2];
	// Sampled (shader-resource) view of each half.
	struct RISharedTextureView pogoView[2];
	// Color-attachment view of each half. D3D12 needs an RTV-type view to
	// render into; the sampled view is rejected by beginRendering.
	struct RISharedTextureView attachmentView[2];
	uint16_t attachmentIndex;
};

static inline struct RITextureBarrier RI_PogoShaderBarrier( struct RITexture *texture, bool initial )
{
	struct RITextureBarrier barrier = {0};
	barrier.texture = texture;
	barrier.before = initial ? RI_RESOURCE_STATE_UNDEFINED : RI_RESOURCE_STATE_RENDER_TARGET;
	barrier.after = RI_RESOURCE_STATE_SHADER_RESOURCE;
	barrier.afterStages = RI_STAGE_FRAGMENT;
	return barrier;
}

static inline struct RITextureBarrier RI_PogoAttachmentBarrier( struct RITexture *texture, bool initial )
{
	struct RITextureBarrier barrier = {0};
	barrier.texture = texture;
	barrier.before = initial ? RI_RESOURCE_STATE_UNDEFINED : RI_RESOURCE_STATE_SHADER_RESOURCE;
	barrier.beforeStages = initial ? RI_STAGE_NONE : RI_STAGE_FRAGMENT;
	barrier.after = RI_RESOURCE_STATE_RENDER_TARGET;
	return barrier;
}

/* (Re)creates both halves. `pogo` must be zeroed before its first init. Resources
 * from a previous init are released through `deferred` (so frames in flight can
 * finish with them); with a NULL `deferred` they are released immediately, which is
 * only safe once the device is idle. The same rule applies to Destroy. */
void RI_PogoBufferInit( struct RIDevice *device, struct RI_PogoBuffer *pogo, struct RIDeferredFree *deferred,
						uint32_t width, uint32_t height, enum RI_Format_e format );
void RI_PogoBufferDestroy( struct RIDevice *device, struct RI_PogoBuffer *pogo, struct RIDeferredFree *deferred );
void RI_PogoBufferToggle( struct RIDevice *device, struct RI_PogoBuffer *pogo, struct RICmd *handle );

static inline struct RIDescriptor RI_PogoBufferAttachment( struct RI_PogoBuffer *pogo )
{
	return ri_descriptor_sampled_image( NULL, RISharedTextureView_get( pogo->pogoView[pogo->attachmentIndex] ),
										RI_RESOURCE_STATE_SHADER_RESOURCE );
}

static inline struct RIDescriptor RI_PogoBufferShaderResource( struct RI_PogoBuffer *pogo )
{
	return ri_descriptor_sampled_image( NULL, RISharedTextureView_get( pogo->pogoView[( pogo->attachmentIndex + 1 ) % 2] ),
										RI_RESOURCE_STATE_SHADER_RESOURCE );
}

#endif
