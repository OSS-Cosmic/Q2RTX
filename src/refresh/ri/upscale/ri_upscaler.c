/* C port of Soma's TemporalUpscaler.cpp: provider availability, the query
 * that resolves a desired setting, and the adapter factory. */

#include "ri_upscaler.h"

#include <stddef.h>

static const char *const kProviderDisabled = "provider disabled";
static const char *const kUnknownProvider = "unknown provider";

static const char *const kMetalFxUnsupportedPlatform = "MetalFX requires macOS 13 on Apple silicon";

#if !defined(RI_UPSCALE_METALFX)
static const char *const kMetalFxNotCompiled = "MetalFX support is not compiled in";
#else
static const char *const kMetalFxGraphicsUnavailable = "MetalFX graphics device is unavailable";
static const char *const kMetalFxDeviceUnsupported = "MetalFX device is unsupported";
#endif

static const char *const kQualityUnsupported = "quality level not supported by provider";

static bool is_metalfx_platform(void) {
#if defined(__APPLE__)
  return true;
#else
  return false;
#endif
}

static bool host_has_device(const struct RIUpscalerHost *host) {
  return host != NULL && host->device != NULL;
}

/* The adapter for `provider` with no prepared state, or NULL. Constructors
 * allocate only CPU-side state, so this is safe from a menu callback. */
static struct RIUpscaler *create_adapter(const struct RIUpscalerHost *host,
                                         enum RIUpscalerProvider_e provider) {
  if (!host_has_device(host))
    return NULL;
  switch (provider) {
  case RI_UPSCALER_PROVIDER_METALFX:
#if defined(RI_UPSCALE_METALFX)
    return is_metalfx_platform() ? ri_metalfx_upscaler_create(host) : NULL;
#else
    return NULL;
#endif
  default:
    return NULL;
  }
}

/* supports() performs the real adapter capability checks without creating an
 * SDK context, allocating a GPU resource, or recording a command. */
static bool adapter_supports(const struct RIUpscalerHost *host, enum RIUpscalerProvider_e provider,
                             enum RIUpscalerQuality_e quality) {
  struct RIUpscaler *adapter = create_adapter(host, provider);
  if (!adapter)
    return false;
  const bool supported = adapter->vt->supports(adapter, provider, quality);
  adapter->vt->destroy(adapter);
  return supported;
}

static const char *provider_unavailable_reason(const struct RIUpscalerHost *host,
                                               enum RIUpscalerProvider_e provider) {
  switch (provider) {
  case RI_UPSCALER_PROVIDER_OFF:
    return kProviderDisabled;
  case RI_UPSCALER_PROVIDER_METALFX:
#if !defined(RI_UPSCALE_METALFX)
    return kMetalFxNotCompiled;
#else
    if (!is_metalfx_platform())
      return kMetalFxUnsupportedPlatform;
    if (!host_has_device(host))
      return kMetalFxGraphicsUnavailable;
    {
      /* OS too old, not the Metal backend, device rejected by MetalFX. */
      const char *reason = ri_metalfx_upscaler_unavailable_reason(host);
      return reason ? reason : kMetalFxDeviceUnsupported;
    }
#endif
  default:
    break;
  }
  (void)host;
  return kUnknownProvider;
}

bool ri_upscaler_available(const struct RIUpscalerHost *host, enum RIUpscalerProvider_e provider,
                           const char **outReason) {
  if (outReason)
    *outReason = NULL;

  if (provider == RI_UPSCALER_PROVIDER_OFF) {
    if (outReason)
      *outReason = kProviderDisabled;
    return false;
  }
  if (provider == RI_UPSCALER_PROVIDER_METALFX && !is_metalfx_platform()) {
    if (outReason)
      *outReason = kMetalFxUnsupportedPlatform;
    return false;
  }

  if (adapter_supports(host, provider, RI_UPSCALER_QUALITY_QUALITY))
    return true;

  if (outReason)
    *outReason = provider_unavailable_reason(host, provider);
  return false;
}

uint32_t ri_upscaler_available_qualities(const struct RIUpscalerHost *host,
                                         enum RIUpscalerProvider_e provider,
                                         enum RIUpscalerQuality_e *outQualities,
                                         uint32_t maxQualities) {
  if (!outQualities || maxQualities == 0 || !ri_upscaler_available(host, provider, NULL))
    return 0;

  struct RIUpscaler *adapter = create_adapter(host, provider);
  if (!adapter)
    return 0;
  uint32_t written = 0;
  for (int quality = 0; quality < RI_UPSCALER_QUALITY_COUNT && written < maxQualities; ++quality) {
    if (adapter->vt->supports(adapter, provider, (enum RIUpscalerQuality_e)quality))
      outQualities[written++] = (enum RIUpscalerQuality_e)quality;
  }
  adapter->vt->destroy(adapter);
  return written;
}

struct RIUpscalerStatus ri_upscaler_query(const struct RIUpscalerHost *host,
                                          const struct RIUpscalerSettings *desired) {
  struct RIUpscalerStatus status = { 0 };
  status.requestedProvider = desired->provider;
  status.requestedQuality = desired->quality;
  status.effectiveProvider = RI_UPSCALER_PROVIDER_OFF;
  status.effectiveQuality = RI_UPSCALER_QUALITY_QUALITY;

  if (desired->provider == RI_UPSCALER_PROVIDER_OFF) {
    /* OFF needs no adapter, so it is a valid effective setting even though
     * ri_upscaler_available(OFF) intentionally reports "provider disabled"
     * to callers deciding whether to create an adapter. */
    status.available = true;
    return status;
  }

  const char *providerReason = NULL;
  if (!ri_upscaler_available(host, desired->provider, &providerReason)) {
    status.unavailableReason = providerReason;
    return status;
  }
  if (!adapter_supports(host, desired->provider, desired->quality)) {
    status.unavailableReason = kQualityUnsupported;
    return status;
  }

  status.available = true;
  status.effectiveProvider = desired->provider;
  status.effectiveQuality = desired->quality;
  return status;
}

struct RIUpscaler *ri_upscaler_create(const struct RIUpscalerHost *host,
                                      enum RIUpscalerProvider_e provider) {
  if (provider == RI_UPSCALER_PROVIDER_OFF)
    return NULL;
  if (!ri_upscaler_available(host, provider, NULL))
    return NULL;
  return create_adapter(host, provider);
}

void ri_upscaler_destroy(struct RIUpscaler *upscaler) {
  if (upscaler)
    upscaler->vt->destroy(upscaler);
}
