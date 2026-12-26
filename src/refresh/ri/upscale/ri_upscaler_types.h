#ifndef RI_UPSCALER_TYPES_H
#define RI_UPSCALER_TYPES_H

/* C port of Soma's TemporalUpscalerTypes.h. */

#include <stdbool.h>
#include <stdint.h>

/* Vendor-independent temporal upscaling providers. New providers are appended:
 * the integer value is persisted in configs, so existing values must not move. */
enum RIUpscalerProvider_e {
  RI_UPSCALER_PROVIDER_OFF = 0,
  RI_UPSCALER_PROVIDER_METALFX = 1,
  RI_UPSCALER_PROVIDER_COUNT
};

/* NATIVE_AA keeps the output at the input resolution while applying temporal
 * anti-aliasing. Providers advertise which quality values they support;
 * unsupported values must be rejected, never silently substituted. */
enum RIUpscalerQuality_e {
  RI_UPSCALER_QUALITY_NATIVE_AA = 0,
  RI_UPSCALER_QUALITY_QUALITY = 1,
  RI_UPSCALER_QUALITY_BALANCED = 2,
  RI_UPSCALER_QUALITY_PERFORMANCE = 3,
  RI_UPSCALER_QUALITY_ULTRA_PERFORMANCE = 4,
  RI_UPSCALER_QUALITY_COUNT
};

struct RIUpscalerSettings {
  enum RIUpscalerProvider_e provider;
  enum RIUpscalerQuality_e quality;
};

struct RIUpscalerStatus {
  enum RIUpscalerProvider_e requestedProvider;
  enum RIUpscalerQuality_e requestedQuality;
  enum RIUpscalerProvider_e effectiveProvider;
  enum RIUpscalerQuality_e effectiveQuality;
  bool available;
  /* Static string, never owned by the caller; NULL when available. */
  const char *unavailableReason;
};

/* The render extent is the smaller input extent used for shading. The output
 * extent is the display-resolution extent produced by the upscaler. */
struct RIUpscalerExtent {
  uint32_t width;
  uint32_t height;
};

static inline bool ri_upscaler_extent_equal(struct RIUpscalerExtent a, struct RIUpscalerExtent b) {
  return a.width == b.width && a.height == b.height;
}

static inline const char *ri_upscaler_provider_name(enum RIUpscalerProvider_e provider) {
  switch (provider) {
  case RI_UPSCALER_PROVIDER_OFF: return "off";
  case RI_UPSCALER_PROVIDER_METALFX: return "MetalFX";
  default: return "unknown";
  }
}

#endif /* RI_UPSCALER_TYPES_H */
