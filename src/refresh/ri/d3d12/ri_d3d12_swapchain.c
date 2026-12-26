// The D3D12 branch of ri_swapchain_create. In Soma it is inline in
// RISwapchain::create (RISwapchain.cpp); the C port keeps the large body here and
// ri_swapchain.c dispatches to it.
#include "ri_swapchain.h"
#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_types.h"
#if ( DEVICE_IMPL_D3D12 )
#include "d3d12/ri_d3d12.h"
#endif

#include <stdio.h>
#include <string.h>

#if (DEVICE_IMPL_D3D12)
struct RID3D12SwapchainFormat {
  DXGI_FORMAT dxgiFormat;
  DXGI_COLOR_SPACE_TYPE colorSpace;
  RI_Format riFormat;
};

static struct RID3D12SwapchainFormat
ri_d3d12_swapchain_format(enum RISwapchainFormat_e format) {
  switch (format) {
  case RI_SWAPCHAIN_BT709_G10_16BIT:
    return (struct RID3D12SwapchainFormat){
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
        RI_FORMAT_RGBA16_SFLOAT};
  case RI_SWAPCHAIN_BT709_G22_10BIT:
    return (struct RID3D12SwapchainFormat){
        DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
        RI_FORMAT_R10_G10_B10_A2_UNORM};
  case RI_SWAPCHAIN_BT2020_G2084_10BIT:
    return (struct RID3D12SwapchainFormat){
        DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        RI_FORMAT_R10_G10_B10_A2_UNORM};
  case RI_SWAPCHAIN_BT709_G22_8BIT:
  default:
    return (struct RID3D12SwapchainFormat){
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
        RI_FORMAT_RGBA8_UNORM};
  }
}

// What the lambdas of the C++ original capture by reference.
struct RID3D12SwapchainCreate {
  struct RISwapchain *sc;
  const struct RISwapchainDesc *desc;
  HWND hwnd;
  bool allowTearing;
  UINT bufferCount;
  bool recreate;
  struct RID3D12SwapchainFormat format;
};

// Tags the back buffers with the colour space that matches their format.
// False when the output cannot present it, e.g. HDR10 on an SDR display.
static bool ri_d3d12_swapchain_apply_color_space(struct RID3D12SwapchainCreate *ctx) {
  UINT support = 0;
  if (FAILED(IDXGISwapChain4_CheckColorSpaceSupport(
          ctx->sc->d3d12.swapchain, ctx->format.colorSpace, &support)) ||
      !(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))
    return false;
  return D3D12_WrapResult(IDXGISwapChain4_SetColorSpace1(
      ctx->sc->d3d12.swapchain, ctx->format.colorSpace));
}

// Create a fresh DXGI swapchain for the initial path and for a recreate
// whose requested buffer configuration is incompatible with ResizeBuffers.
static bool ri_d3d12_swapchain_create_swapchain(struct RID3D12SwapchainCreate *ctx) {
  struct RISwapchain *sc = ctx->sc;
  const struct RISwapchainDesc *desc = ctx->desc;
  // Borrowed from the renderer, which owns it and created it with the
  // DXGI debug flag when validation is on.
  IDXGIFactory6 *factory = RIGetDXGIFactory();
  if (!factory)
    return false;
  HRESULT hr = S_OK;
  if (!ctx->recreate) {
    BOOL tearingSupport = FALSE;
    hr = IDXGIFactory6_CheckFeatureSupport(
        factory, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearingSupport,
        sizeof(tearingSupport));
    if (!D3D12_WrapResult(hr))
      return false;
    ctx->allowTearing = tearingSupport == TRUE;
  }
  for (;;) {
    DXGI_SWAP_CHAIN_DESC1 sd = {0};
    sd.Width = desc->width;
    sd.Height = desc->height;
    sd.Format = ctx->format.dxgiFormat;
    sd.Stereo = FALSE;
    sd.SampleDesc.Count = 1;
    sd.SampleDesc.Quality = 0;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = ctx->bufferCount;
    sd.Scaling = DXGI_SCALING_STRETCH;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.AlphaMode = DXGI_ALPHA_MODE_UNSPECIFIED;
    sd.Flags = ctx->allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    IDXGISwapChain1 *swapChain1 = NULL;
    hr = IDXGIFactory6_CreateSwapChainForHwnd(
        factory, (IUnknown *)desc->queue->d3d12.queue, ctx->hwnd, &sd, NULL,
        NULL, &swapChain1);
    if (!D3D12_WrapResult(hr))
      return false;
    hr = IDXGISwapChain1_QueryInterface(swapChain1, &IID_IDXGISwapChain4,
                                        (void **)&sc->d3d12.swapchain);
    IDXGISwapChain1_Release(swapChain1);
    if (!D3D12_WrapResult(hr))
      return false;
    if (ri_d3d12_swapchain_apply_color_space(ctx))
      break;
    const struct RID3D12SwapchainFormat sdr =
        ri_d3d12_swapchain_format(RI_SWAPCHAIN_BT709_G22_8BIT);
    if (ctx->format.dxgiFormat == sdr.dxgiFormat &&
        ctx->format.colorSpace == sdr.colorSpace) {
      // The default SDR colour space is implicit; nothing to fall back to.
      break;
    }
    RI_Warning("Graphics", false,
               "RI D3D12: swapchain colour space %d not presentable; "
               "falling back to 8-bit sRGB",
               (int)ctx->format.colorSpace);
    IDXGISwapChain4_Release(sc->d3d12.swapchain);
    sc->d3d12.swapchain = NULL;
    ctx->format = sdr;
  }
  if (!ctx->recreate)
    IDXGIFactory6_MakeWindowAssociation(factory, ctx->hwnd,
                                        DXGI_MWA_NO_ALT_ENTER);
  return true;
}

static void ri_d3d12_swapchain_cleanup(struct RISwapchain *sc) {
  for (uint32_t i = 0; i < RI_MAX_SWAPCHAIN_IMAGES; ++i) {
    memset(&sc->views[i], 0, sizeof(sc->views[i]));
    memset(&sc->textures[i], 0, sizeof(sc->textures[i]));
    if (sc->d3d12.images[i]) {
      ID3D12Resource_Release(sc->d3d12.images[i]);
      sc->d3d12.images[i] = NULL;
    }
  }
  if (sc->d3d12.swapchain) {
    IDXGISwapChain4_Release(sc->d3d12.swapchain);
    sc->d3d12.swapchain = NULL;
  }
}

void RID3D12_CreateSwapchain(struct RIDevice *device,
                             const struct RISwapchainDesc *desc,
                             struct RISwapchain *sc) {
  HWND hwnd = NULL;
  struct RISwapchain *oldSwapchain = NULL;
  if (desc->sourceType == RI_SWAPCHAIN_SOURCE_WINDOW) {
    const struct RIWindowHandle *handle = &desc->source.window;
    if (handle->type == RI_WINDOW_WIN32 && handle->windows.hwnd)
      hwnd = (HWND)handle->windows.hwnd;
  } else if (desc->sourceType == RI_SWAPCHAIN_SOURCE_SWAPCHAIN) {
    oldSwapchain = desc->source.swapchain;
    if (oldSwapchain && oldSwapchain->d3d12.hwnd)
      hwnd = (HWND)oldSwapchain->d3d12.hwnd;
  }
  if (!hwnd)
    return;

  struct RID3D12SwapchainCreate ctx = {0};
  ctx.sc = sc;
  ctx.desc = desc;
  ctx.hwnd = hwnd;
  ctx.allowTearing = false;
  ctx.bufferCount = RI_MIN(RI_MAX((UINT)desc->requestImageCount, 2u),
                           (UINT)RI_MAX_SWAPCHAIN_IMAGES);
  ctx.recreate = oldSwapchain != NULL;
  ctx.format = ri_d3d12_swapchain_format((enum RISwapchainFormat_e)desc->format);
  const UINT bufferCount = ctx.bufferCount;

  if (ctx.recreate) {
    ctx.allowTearing = oldSwapchain->d3d12.allowTearing != 0;
    const UINT requestedFlags =
        ctx.allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    const UINT oldFlags =
        ctx.allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    const bool compatible =
        oldSwapchain->imageCount == bufferCount &&
        RIFormatToD3D12(oldSwapchain->format) == ctx.format.dxgiFormat &&
        oldFlags == requestedFlags;
    ri_queue_wait_idle(desc->queue, device);
    for (uint32_t i = 0; i < RI_MAX_SWAPCHAIN_IMAGES; ++i) {
      memset(&oldSwapchain->views[i], 0, sizeof(oldSwapchain->views[i]));
      memset(&oldSwapchain->textures[i], 0, sizeof(oldSwapchain->textures[i]));
      if (oldSwapchain->d3d12.images[i]) {
        ID3D12Resource_Release(oldSwapchain->d3d12.images[i]);
        oldSwapchain->d3d12.images[i] = NULL;
      }
    }
    if (compatible && oldSwapchain->d3d12.swapchain) {
      sc->d3d12.swapchain = oldSwapchain->d3d12.swapchain;
      oldSwapchain->d3d12.swapchain = NULL;
      HRESULT hr = IDXGISwapChain4_ResizeBuffers(
          sc->d3d12.swapchain, bufferCount, desc->width, desc->height,
          ctx.format.dxgiFormat, requestedFlags);
      if (!D3D12_WrapResult(hr)) {
        IDXGISwapChain4_Release(sc->d3d12.swapchain);
        sc->d3d12.swapchain = NULL;
        return;
      }
      if (!ri_d3d12_swapchain_apply_color_space(&ctx)) {
        // Same buffer format, different colour space (e.g. 10-bit SDR to
        // HDR10) that the output rejects: rebuild so createSwapchain can
        // fall back.
        IDXGISwapChain4_Release(sc->d3d12.swapchain);
        sc->d3d12.swapchain = NULL;
        if (!ri_d3d12_swapchain_create_swapchain(&ctx))
          return;
      }
    } else {
      if (oldSwapchain->d3d12.swapchain) {
        IDXGISwapChain4_Release(oldSwapchain->d3d12.swapchain);
        oldSwapchain->d3d12.swapchain = NULL;
      }
      if (!ri_d3d12_swapchain_create_swapchain(&ctx))
        return;
    }
  } else {
    if (!ri_d3d12_swapchain_create_swapchain(&ctx))
      return;
  }

  HRESULT hr = S_OK;
  // Keep the neutral RI format in sync with the DXGI format actually
  // created, which may be the 8-bit fallback rather than desc->format.
  const RI_Format swapchainRIFormat = ctx.format.riFormat;
  sc->format = swapchainRIFormat;
  for (UINT i = 0; i < bufferCount; ++i) {
    hr = IDXGISwapChain4_GetBuffer(sc->d3d12.swapchain, i, &IID_ID3D12Resource,
                                   (void **)&sc->d3d12.images[i]);
    if (!D3D12_WrapResult(hr)) {
      ri_d3d12_swapchain_cleanup(sc);
      return;
    }
    D3D12_RESOURCE_DESC resourceDesc;
    ID3D12Resource_GetDesc(sc->d3d12.images[i], &resourceDesc);
    struct RITexture *texture = &sc->textures[i];
    // images[i] holds the sole COM reference returned by GetBuffer.
    // textures[i] is only a borrowed alias for barriers/views: do not AddRef,
    // release it, or populate a D3D12MA allocation for swapchain memory.
    texture->d3d12.resource = sc->d3d12.images[i];
    texture->d3d12.format = (uint32_t)resourceDesc.Format;
    texture->d3d12.width = (uint32_t)resourceDesc.Width;
    texture->d3d12.height = resourceDesc.Height;
    texture->d3d12.depth =
        resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
            ? resourceDesc.DepthOrArraySize
            : 1;
    texture->d3d12.mipNum = resourceDesc.MipLevels;
    texture->d3d12.layerNum =
        resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
            ? 1
            : resourceDesc.DepthOrArraySize;
    texture->d3d12.sampleCount = resourceDesc.SampleDesc.Count;
    texture->d3d12.usage = RI_USAGE_COLOR_ATTACHMENT;
    texture->format = swapchainRIFormat;
    texture->type =
        resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D
            ? RI_TEXTURE_1D
        : resourceDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
            ? RI_TEXTURE_3D
            : RI_TEXTURE_2D;

    // Named so the debug layer reports "Swapchain.image[N]" rather than an
    // "Unnamed ID3D12Resource Object" handle.
    char debugName[32];
    snprintf(debugName, sizeof(debugName), "Swapchain.image[%u]", (unsigned)i);
    ri_texture_set_debug_object_name(texture, device, debugName);

    struct RITextureViewDesc viewDesc = {0};
    viewDesc.viewType = RI_VIEWTYPE_COLOR_ATTACHMENT;
    viewDesc.format = swapchainRIFormat;
    viewDesc.mipNum = 1;
    viewDesc.layerNum = 1;
    sc->views[i] = ri_texture_view_create(device, texture, &viewDesc, 0);
    if (ri_texture_view_is_empty(&sc->views[i])) {
      ri_d3d12_swapchain_cleanup(sc);
      return;
    }
  }

  // Report the extent DXGI actually created (a 0 in desc means "size to the
  // window"), matching the Vulkan path's clamped imageExtent.
  sc->width = (uint16_t)sc->textures[0].d3d12.width;
  sc->height = (uint16_t)sc->textures[0].d3d12.height;
  sc->imageCount = (uint16_t)bufferCount;
  sc->d3d12.allowTearing = ctx.allowTearing;
  sc->d3d12.syncInterval = desc->vsync ? 1 : 0;
  sc->d3d12.bufferIndex = 0;
  sc->d3d12.frameIndex = 0;
  memset(sc->d3d12.frameFenceValues, 0, sizeof(sc->d3d12.frameFenceValues));
  sc->d3d12.hwnd = (void *)hwnd;
}
#endif
