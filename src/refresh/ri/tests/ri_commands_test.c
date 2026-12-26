/* The RI commands that are not draws or dispatches, on a real device, the same
 * call sequence on Vulkan and Metal, every result read back:
 *
 *   (a) ri_cmd_blit_image: nearest upscale with a format change (RGBA8 -> BGRA8),
 *       linear downscale, and a sub-rectangle between mip 1 / layer 1 of two
 *       mipmapped array textures
 *   (b) ri_cmd_fill_buffer: a 32-bit pattern, a single-byte value, a range larger
 *       than one pattern chunk
 *   (c) ri_cmd_clear_texture on every mip and layer of RGBA16F, R32F, R32UI and
 *       RG32UI storage images and of a 3D image; the legacy
 *       ri_cmd_clear_storage_image
 *   (d) timestamp queries around two groups of commands
 *
 * No shaders are involved: results come back through texture-to-buffer copies. */

#define RI_TEST_NAME "ri_commands_test"
#include "ri_test_common.h"

/* IEEE half to float; the clear values used here are exactly representable. */
static float half_to_float(uint16_t h) {
  const int exponent = (h >> 10) & 0x1f;
  const int mantissa = h & 0x3ff;
  const float sign = (h & 0x8000) ? -1.0f : 1.0f;
  if (exponent == 0)
    return sign * ldexpf((float)mantissa, -24);
  if (exponent == 31)
    return mantissa ? NAN : sign * INFINITY;
  return sign * ldexpf((float)(mantissa + 1024), exponent - 25);
}

/* The texel pattern of the blit sources: distinct per texel, mip and layer. */
static void pattern(uint8_t *p, uint32_t x, uint32_t y, uint32_t mip, uint32_t layer) {
  p[0] = (uint8_t)(x * 32 + 8);
  p[1] = (uint8_t)(y * 32 + 16);
  p[2] = (uint8_t)(mip * 100 + layer * 50 + 5);
  p[3] = 255;
}

/* Uploads `pattern` into one mip / layer (texture in COPY_DST state). */
static void upload_pattern(struct RITest *t, struct RITexture *texture, struct RIBuffer *staging,
                           uint64_t *cursor, uint32_t size, uint32_t mip, uint32_t layer) {
  uint8_t *dst = (uint8_t *)staging->mappedAddress + *cursor;
  for (uint32_t y = 0; y < size; y++)
    for (uint32_t x = 0; x < size; x++)
      pattern(&dst[(y * size + x) * 4], x, y, mip, layer);
  struct RIBufferTextureCopyDesc copy = {0};
  copy.bufferOffset = *cursor;
  copy.bufferRowLength = size;
  copy.bufferImageHeight = size;
  copy.bytesPerRow = size * 4;
  copy.bytesPerImage = size * size * 4;
  copy.mipLevel = mip;
  copy.arrayLayer = layer;
  copy.width = size;
  copy.height = size;
  copy.depth = 1;
  ri_cmd_copy_buffer_to_texture(&t->cmd, &t->device, staging, texture, &copy);
  *cursor += size * size * 4;
}

struct ClearCase {
  uint32_t format;
  const char *name;
  uint32_t channels;
  int kind; /* 0 half float, 1 float, 2 uint */
};

/* The value cleared into (mip, layer) of clear case `c`, channel `ch`. */
static double clear_value(int c, uint32_t mip, uint32_t layer, uint32_t ch) {
  const double base = (double)(c * 16 + mip * 4 + layer * 2 + ch);
  /* Float cases: exact in half precision. UINT cases: beyond 2^24, so a clear that
   * went through a float would not reproduce them. */
  return c < 2 ? base * 0.25 - 3.0 : 4000000000.0 + base;
}

int main(int argc, char **argv) {
  struct RITest test;
  struct RITest *t = &test;
  const int init = rt_init(t, argc, argv);
  if (init)
    return init;
  struct RIDevice *device = &t->device;
  struct RICmd *cmd = &t->cmd;

  /* ---------------- (a) blit resources ---------------- */
  const uint32_t kSrcUsage = RI_USAGE_SHADER_RESOURCE | RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST;
  const uint32_t kDstUsage = RI_USAGE_COLOR_ATTACHMENT | RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST;
  struct RITexture small = rt_texture(t, RI_FORMAT_RGBA8_UNORM, 4, 4, 1, 1, kSrcUsage);
  struct RITexture large = rt_texture(t, RI_FORMAT_RGBA8_UNORM, 8, 8, 1, 1, kSrcUsage);
  struct RITexture srcArray = rt_texture(t, RI_FORMAT_RGBA8_UNORM, 8, 8, 2, 2, kSrcUsage);
  struct RITexture upscaled = rt_texture(t, RI_FORMAT_BGRA8_UNORM, 8, 8, 1, 1, kDstUsage);
  struct RITexture downscaled = rt_texture(t, RI_FORMAT_RGBA8_UNORM, 4, 4, 1, 1, kDstUsage);
  struct RITexture dstArray = rt_texture(t, RI_FORMAT_RGBA8_UNORM, 16, 16, 2, 2, kDstUsage);
  CHECK(!ri_texture_is_empty(&small) && !ri_texture_is_empty(&large) && !ri_texture_is_empty(&srcArray) &&
            !ri_texture_is_empty(&upscaled) && !ri_texture_is_empty(&downscaled) &&
            !ri_texture_is_empty(&dstArray),
        "blit textures");
  struct RIBuffer staging = rt_buffer(t, 4096, RI_BUFFER_USAGE_TRANSFER_SRC, RI_MEMORY_HOST_UPLOAD);
  struct RIBuffer upscaledOut = rt_readback(t, 8 * 8 * 4);
  struct RIBuffer downscaledOut = rt_readback(t, 4 * 4 * 4);
  struct RIBuffer dstArrayOut = rt_readback(t, 2 * 8 * 8 * 4); /* mip 1 of layer 0, then of layer 1 */
  CHECK(staging.mappedAddress && upscaledOut.mappedAddress && downscaledOut.mappedAddress &&
            dstArrayOut.mappedAddress,
        "blit buffers");

  /* ---------------- (b) fill resources ---------------- */
  enum { FILL_SMALL = 256, FILL_LARGE = 200000 };
  struct RIBuffer fillSmall = rt_readback(t, FILL_SMALL);
  struct RIBuffer fillLarge = rt_readback(t, FILL_LARGE);
  CHECK(fillSmall.mappedAddress && fillLarge.mappedAddress, "fill buffers");

  /* ---------------- (c) clear resources ---------------- */
  static const struct ClearCase kClear[4] = {
      {RI_FORMAT_RGBA16_SFLOAT, "RGBA16F", 4, 0},
      {RI_FORMAT_R32_SFLOAT, "R32F", 1, 1},
      {RI_FORMAT_R32_UINT, "R32UI", 1, 2},
      {RI_FORMAT_RG32_UINT, "RG32UI", 2, 2},
  };
  const uint32_t kStorageUsage =
      RI_USAGE_SHADER_RESOURCE_STORAGE | RI_USAGE_TRANSFER_SRC | RI_USAGE_TRANSFER_DST;
  struct RITexture clearTex[4];
  struct RIBuffer clearOut[4];
  /* Per case: mip 0 (8x8) of layers 0, 1, then mip 1 (4x4) of layers 0, 1. */
  for (int c = 0; c < 4; c++) {
    clearTex[c] = rt_texture(t, kClear[c].format, 8, 8, 2, 2, kStorageUsage);
    CHECK(!ri_texture_is_empty(&clearTex[c]), "clear texture %s", kClear[c].name);
    ri_texture_set_debug_object_name(&clearTex[c], device, kClear[c].name);
    clearOut[c] = rt_readback(t, 2 * (64 + 16) * GetRIFormatProps(kClear[c].format)->stride);
    CHECK(clearOut[c].mappedAddress, "clear readback");
  }
  struct RITextureDesc volumeDesc = {0};
  volumeDesc.type = RI_TEXTURE_3D;
  volumeDesc.format = RI_FORMAT_R32_SFLOAT;
  volumeDesc.width = 4;
  volumeDesc.height = 4;
  volumeDesc.depth = 4;
  volumeDesc.usage = kStorageUsage;
  struct RITexture volume = ri_texture_create(device, &volumeDesc, 0);
  struct RITexture legacy = rt_texture(t, RI_FORMAT_RGBA16_SFLOAT, 4, 4, 1, 1, kStorageUsage);
  CHECK(!ri_texture_is_empty(&volume) && !ri_texture_is_empty(&legacy), "volume / legacy textures");
  struct RIBuffer volumeOut = rt_readback(t, 4 * 4 * 4 * sizeof(float));
  struct RIBuffer legacyOut = rt_readback(t, 4 * 4 * 8);
  CHECK(volumeOut.mappedAddress && legacyOut.mappedAddress, "volume / legacy readback");

  /* ---------------- (d) timestamps ---------------- */
  struct RIQueryPool timestamps;
  memset(&timestamps, 0, sizeof(timestamps));
  const struct RIQueryPoolDesc timestampDesc = {RI_QUERY_TYPE_TIMESTAMP, 4};
  const bool haveTimestamps = ri_query_pool_init(&timestamps, device, &timestampDesc);
  if (!haveTimestamps)
    fprintf(stderr, "ri_commands_test: device has no timestamp queries; (d) skipped\n");

  /* ================= record ================= */
  ri_cmd_begin(cmd, device);

  /* Labels nest, also deeper than Metal keeps names for; the commands below run inside one. */
  ri_cmd_begin_label(cmd, "outer");
  for (int i = 0; i < 12; i++)
    ri_cmd_begin_label(cmd, "inner");
  for (int i = 0; i < 12; i++)
    ri_cmd_end_label(cmd);
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    CHECK(cmd->mtl.encoderLabel && !strcmp(cmd->mtl.encoderLabel, "outer"), "enclosing label");
#endif
  ri_cmd_end_label(cmd);
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL))
    CHECK(cmd->mtl.encoderLabel == NULL, "no label left open");
#endif
  if (haveTimestamps) {
    ri_cmd_reset_query_pool(cmd, device, &timestamps, 0, 4);
    ri_cmd_write_timestamp(cmd, device, &timestamps, 0, RI_TIMESTAMP_BEGIN);
  }

  /* (a) sources */
  uint64_t cursor = 0;
  rt_barrier(t, &small, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST);
  rt_barrier(t, &large, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST);
  rt_barrier(t, &srcArray, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST);
  upload_pattern(t, &small, &staging, &cursor, 4, 0, 0);
  upload_pattern(t, &large, &staging, &cursor, 8, 0, 0);
  for (uint32_t layer = 0; layer < 2; layer++)
    for (uint32_t mip = 0; mip < 2; mip++)
      upload_pattern(t, &srcArray, &staging, &cursor, 8u >> mip, mip, layer);
  ri_buffer_flush_mapped_range(&staging, device, 0, 0);
  rt_barrier(t, &small, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC);
  rt_barrier(t, &large, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC);
  rt_barrier(t, &srcArray, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC);
  rt_barrier(t, &upscaled, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST);
  rt_barrier(t, &downscaled, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST);
  rt_barrier(t, &dstArray, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_COPY_DST);

  /* 4x4 -> 8x8, nearest, into BGRA8. */
  {
    struct RIImageBlitDesc blit = {0};
    blit.srcWidth = blit.srcHeight = 4;
    blit.dstWidth = blit.dstHeight = 8;
    blit.filter = RI_BLIT_FILTER_NEAREST;
    ri_cmd_blit_image(cmd, device, &small, &upscaled, &blit);
  }
  /* 8x8 -> 4x4, linear: every destination texel is the mean of a 2x2 block. */
  {
    struct RIImageBlitDesc blit = {0};
    blit.srcWidth = blit.srcHeight = 8;
    blit.dstWidth = blit.dstHeight = 4;
    blit.filter = RI_BLIT_FILTER_LINEAR;
    ri_cmd_blit_image(cmd, device, &large, &downscaled, &blit);
  }
  /* Mip 1 of both layers of the destination is cleared (in COPY_DST state), then
   * the 2x2 at (1,1) of source mip 1 / layer 1 is blown up to the 4x4 at (2,3) of
   * destination mip 1 / layer 1. Layer 0 and the rest of layer 1 keep the clear. */
  for (uint32_t layer = 0; layer < 2; layer++) {
    struct RIClearTextureDesc clear;
    memset(&clear, 0, sizeof(clear));
    clear.mipLevel = 1;
    clear.arrayLayer = layer;
    clear.state = RI_RESOURCE_STATE_COPY_DST;
    clear.color.f[0] = 0.2f;
    clear.color.f[1] = layer ? 0.4f : 0.8f;
    clear.color.f[2] = 0.6f;
    clear.color.f[3] = 1.0f;
    ri_cmd_clear_texture(cmd, device, &dstArray, &clear);
  }
  {
    struct RIImageBlitDesc blit = {0};
    blit.srcMipLevel = 1;
    blit.srcArrayLayer = 1;
    blit.srcX = 1;
    blit.srcY = 1;
    blit.srcWidth = blit.srcHeight = 2;
    blit.dstMipLevel = 1;
    blit.dstArrayLayer = 1;
    blit.dstX = 2;
    blit.dstY = 3;
    blit.dstWidth = blit.dstHeight = 4;
    blit.filter = RI_BLIT_FILTER_NEAREST;
    ri_cmd_blit_image(cmd, device, &srcArray, &dstArray, &blit);
  }
  rt_barrier(t, &upscaled, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC);
  rt_barrier(t, &downscaled, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC);
  rt_barrier(t, &dstArray, RI_RESOURCE_STATE_COPY_DST, RI_RESOURCE_STATE_COPY_SRC);
  rt_copy_to_buffer(t, &upscaled, 0, 0, 8, 8, &upscaledOut, 0);
  rt_copy_to_buffer(t, &downscaled, 0, 0, 4, 4, &downscaledOut, 0);
  rt_copy_to_buffer(t, &dstArray, 1, 0, 8, 8, &dstArrayOut, 0);
  rt_copy_to_buffer(t, &dstArray, 1, 1, 8, 8, &dstArrayOut, 8 * 8 * 4);

  if (haveTimestamps) {
    ri_cmd_write_timestamp(cmd, device, &timestamps, 1, RI_TIMESTAMP_END);
    ri_cmd_write_timestamp(cmd, device, &timestamps, 2, RI_TIMESTAMP_BEGIN);
  }

  /* (b) */
  ri_cmd_fill_buffer(cmd, device, &fillSmall, 16, 64, 0xdeadbeefu);
  ri_cmd_fill_buffer(cmd, device, &fillSmall, 128, 32, 0u);
  ri_cmd_fill_buffer(cmd, device, &fillSmall, 192, 8, 0x7f7f7f7fu);
  ri_cmd_fill_buffer(cmd, device, &fillLarge, 4, FILL_LARGE - 8, 0x01020304u);

  /* (c) */
  for (int c = 0; c < 4; c++) {
    rt_barrier(t, &clearTex[c], RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_CLEAR_STORAGE);
    for (uint32_t mip = 0; mip < 2; mip++) {
      for (uint32_t layer = 0; layer < 2; layer++) {
        struct RIClearTextureDesc clear;
        memset(&clear, 0, sizeof(clear));
        clear.mipLevel = mip;
        clear.arrayLayer = layer;
        for (uint32_t ch = 0; ch < 4; ch++) {
          const double v = clear_value(c, mip, layer, ch);
          if (kClear[c].kind == 2)
            clear.color.u[ch] = (uint32_t)v;
          else
            clear.color.f[ch] = (float)v;
        }
        ri_cmd_clear_texture(cmd, device, &clearTex[c], &clear);
      }
    }
    rt_barrier(t, &clearTex[c], RI_RESOURCE_STATE_CLEAR_STORAGE, RI_RESOURCE_STATE_COPY_SRC);
    const uint32_t stride = GetRIFormatProps(kClear[c].format)->stride;
    uint64_t offset = 0;
    for (uint32_t mip = 0; mip < 2; mip++) {
      for (uint32_t layer = 0; layer < 2; layer++) {
        rt_copy_to_buffer(t, &clearTex[c], mip, layer, 8u >> mip, 8u >> mip, &clearOut[c], offset);
        offset += (uint64_t)(8u >> mip) * (8u >> mip) * stride;
      }
    }
  }
  {
    rt_barrier(t, &volume, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_CLEAR_STORAGE);
    struct RIClearTextureDesc clear;
    memset(&clear, 0, sizeof(clear));
    clear.color.f[0] = 6.5f;
    ri_cmd_clear_texture(cmd, device, &volume, &clear);
    rt_barrier(t, &volume, RI_RESOURCE_STATE_CLEAR_STORAGE, RI_RESOURCE_STATE_COPY_SRC);
    struct RIBufferTextureCopyDesc copy = {0};
    copy.bufferRowLength = 4;
    copy.bufferImageHeight = 4;
    copy.bytesPerRow = 4 * sizeof(float);
    copy.bytesPerImage = 4 * 4 * sizeof(float);
    copy.width = 4;
    copy.height = 4;
    copy.depth = 4;
    ri_cmd_copy_texture_to_buffer(cmd, device, &volume, &volumeOut, &copy);

    rt_barrier(t, &legacy, RI_RESOURCE_STATE_UNDEFINED, RI_RESOURCE_STATE_CLEAR_STORAGE);
    const float color[4] = {0.5f, -2.0f, 8.0f, 1.0f};
    ri_cmd_clear_storage_image(cmd, device, &legacy, color);
    rt_barrier(t, &legacy, RI_RESOURCE_STATE_CLEAR_STORAGE, RI_RESOURCE_STATE_COPY_SRC);
    rt_copy_to_buffer(t, &legacy, 0, 0, 4, 4, &legacyOut, 0);
  }

  if (haveTimestamps) {
    ri_cmd_write_timestamp(cmd, device, &timestamps, 3, RI_TIMESTAMP_END);
    ri_cmd_resolve_query_pool(cmd, device, &timestamps, 0, 4);
  }
  ri_cmd_end(cmd, device);
  CHECK(rt_submit_and_wait(t), "submit");

  /* ================= verify ================= */
  /* (a) */
  ri_buffer_invalidate_mapped_range(&upscaledOut, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&downscaledOut, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&dstArrayOut, device, 0, 0);
  {
    const uint8_t *out = (const uint8_t *)upscaledOut.mappedAddress;
    for (uint32_t y = 0; y < 8; y++) {
      for (uint32_t x = 0; x < 8; x++) {
        uint8_t e[4];
        pattern(e, x / 2, y / 2, 0, 0);
        const uint8_t *p = &out[(y * 8 + x) * 4]; /* BGRA */
        EXPECT(p[2] == e[0] && p[1] == e[1] && p[0] == e[2] && p[3] == e[3],
               "(a) nearest upscale (%u,%u) = b%u g%u r%u a%u, expected r%u g%u b%u a%u", x, y, p[0],
               p[1], p[2], p[3], e[0], e[1], e[2], e[3]);
      }
    }
    out = (const uint8_t *)downscaledOut.mappedAddress;
    for (uint32_t y = 0; y < 4; y++) {
      for (uint32_t x = 0; x < 4; x++) {
        int sum[4] = {0, 0, 0, 0};
        for (uint32_t j = 0; j < 2; j++) {
          for (uint32_t i = 0; i < 2; i++) {
            uint8_t e[4];
            pattern(e, x * 2 + i, y * 2 + j, 0, 0);
            for (int ch = 0; ch < 4; ch++)
              sum[ch] += e[ch];
          }
        }
        const uint8_t *p = &out[(y * 4 + x) * 4];
        EXPECT(rt_rgba8_near(p, sum[0] / 4, sum[1] / 4, sum[2] / 4, sum[3] / 4),
               "(a) linear downscale (%u,%u) = %u,%u,%u,%u, expected %d,%d,%d,%d", x, y, p[0], p[1],
               p[2], p[3], sum[0] / 4, sum[1] / 4, sum[2] / 4, sum[3] / 4);
      }
    }
    out = (const uint8_t *)dstArrayOut.mappedAddress;
    for (uint32_t layer = 0; layer < 2; layer++) {
      for (uint32_t y = 0; y < 8; y++) {
        for (uint32_t x = 0; x < 8; x++) {
          uint8_t e[4] = {51, layer ? 102 : 204, 153, 255};
          if (layer == 1 && x >= 2 && x < 6 && y >= 3 && y < 7)
            pattern(e, 1 + (x - 2) / 2, 1 + (y - 3) / 2, 1, 1);
          const uint8_t *p = &out[(layer * 64 + y * 8 + x) * 4];
          EXPECT(rt_rgba8_near(p, e[0], e[1], e[2], e[3]),
                 "(a) mip 1 layer %u (%u,%u) = %u,%u,%u,%u, expected %u,%u,%u,%u", layer, x, y, p[0],
                 p[1], p[2], p[3], e[0], e[1], e[2], e[3]);
        }
      }
    }
  }
  /* (b) */
  ri_buffer_invalidate_mapped_range(&fillSmall, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&fillLarge, device, 0, 0);
  {
    const uint8_t *bytes = (const uint8_t *)fillSmall.mappedAddress;
    static const uint8_t beef[4] = {0xef, 0xbe, 0xad, 0xde};
    for (uint32_t i = 0; i < FILL_SMALL; i++) {
      uint8_t expected = 0xcd; /* rt_readback's initial contents */
      if (i >= 16 && i < 80)
        expected = beef[i & 3];
      else if (i >= 128 && i < 160)
        expected = 0;
      else if (i >= 192 && i < 200)
        expected = 0x7f;
      EXPECT(bytes[i] == expected, "(b) fill: byte %u = 0x%02x, expected 0x%02x", i, bytes[i], expected);
    }
    bytes = (const uint8_t *)fillLarge.mappedAddress;
    static const uint8_t word[4] = {0x04, 0x03, 0x02, 0x01};
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < FILL_LARGE; i++) {
      const uint8_t expected = (i < 4 || i >= FILL_LARGE - 4) ? 0xcd : word[i & 3];
      wrong += bytes[i] != expected;
    }
    EXPECT(wrong == 0, "(b) large fill: %u wrong byte(s)", wrong);
  }
  /* (c) */
  for (int c = 0; c < 4; c++) {
    ri_buffer_invalidate_mapped_range(&clearOut[c], device, 0, 0);
    const uint32_t stride = GetRIFormatProps(kClear[c].format)->stride;
    const uint8_t *out = (const uint8_t *)clearOut[c].mappedAddress;
    for (uint32_t mip = 0; mip < 2; mip++) {
      for (uint32_t layer = 0; layer < 2; layer++) {
        const uint32_t texels = (8u >> mip) * (8u >> mip);
        uint32_t wrong = 0;
        double seen = 0.0;
        for (uint32_t i = 0; i < texels; i++) {
          for (uint32_t ch = 0; ch < kClear[c].channels; ch++) {
            const double expected = clear_value(c, mip, layer, ch);
            double value;
            if (kClear[c].kind == 0) {
              uint16_t h;
              memcpy(&h, out + i * stride + ch * 2, 2);
              value = half_to_float(h);
            } else if (kClear[c].kind == 1) {
              float f;
              memcpy(&f, out + i * stride + ch * 4, 4);
              value = f;
            } else {
              uint32_t u;
              memcpy(&u, out + i * stride + ch * 4, 4);
              value = u;
            }
            if (value != expected) {
              wrong++;
              seen = value;
            }
          }
        }
        EXPECT(wrong == 0, "(c) clear %s mip %u layer %u: %u wrong channel value(s), e.g. %f (expected %f)",
               kClear[c].name, mip, layer, wrong, seen, clear_value(c, mip, layer, 0));
        out += (uint64_t)texels * stride;
      }
    }
  }
  ri_buffer_invalidate_mapped_range(&volumeOut, device, 0, 0);
  ri_buffer_invalidate_mapped_range(&legacyOut, device, 0, 0);
  {
    const float *v = (const float *)volumeOut.mappedAddress;
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < 4 * 4 * 4; i++)
      wrong += v[i] != 6.5f;
    EXPECT(wrong == 0, "(c) 3D clear: %u of 64 texels are not 6.5", wrong);
    const uint16_t *h = (const uint16_t *)legacyOut.mappedAddress;
    wrong = 0;
    for (uint32_t i = 0; i < 16; i++)
      wrong += half_to_float(h[i * 4]) != 0.5f || half_to_float(h[i * 4 + 1]) != -2.0f ||
               half_to_float(h[i * 4 + 2]) != 8.0f || half_to_float(h[i * 4 + 3]) != 1.0f;
    EXPECT(wrong == 0, "(c) ri_cmd_clear_storage_image: %u of 16 texels wrong", wrong);
  }
  /* (d) */
  if (haveTimestamps) {
    uint64_t ticks[4] = {0, 0, 0, 0};
    const bool ready = ri_query_pool_get_results(&timestamps, device, 0, 4, ticks);
    const double period = ri_query_pool_timestamp_period_ns(device);
    EXPECT(ready, "(d) timestamp results are not ready after the queue went idle");
    EXPECT(period > 0.0, "(d) timestamp period is %f ns", period);
    EXPECT(ticks[0] && ticks[1] && ticks[2] && ticks[3], "(d) a timestamp is zero: %llu %llu %llu %llu",
           (unsigned long long)ticks[0], (unsigned long long)ticks[1], (unsigned long long)ticks[2],
           (unsigned long long)ticks[3]);
    /* Each BEGIN/END pair is ordered. Across pairs only Vulkan is: Metal samples
     * at encoder boundaries and runs independent encoders concurrently, so the
     * second group may start before the first has ended. */
    EXPECT(ticks[0] <= ticks[1] && ticks[2] <= ticks[3] && (t->metal || ticks[1] <= ticks[2]),
           "(d) timestamps are not ordered: %llu %llu %llu %llu", (unsigned long long)ticks[0],
           (unsigned long long)ticks[1], (unsigned long long)ticks[2], (unsigned long long)ticks[3]);
    printf("ri_commands_test: timestamps: blit group %.1f us, fill+clear group %.1f us (period %.3f ns)\n",
           (double)(ticks[1] - ticks[0]) * period * 1e-3, (double)(ticks[3] - ticks[2]) * period * 1e-3,
           period);
  }

  /* --- teardown --- */
  ri_query_pool_dispose(&timestamps, device);
  struct RITexture *textures[] = {&small,       &large,       &srcArray,    &upscaled, &downscaled,
                                  &dstArray,    &clearTex[0], &clearTex[1], &clearTex[2],
                                  &clearTex[3], &volume,      &legacy};
  for (size_t i = 0; i < ARRAY_COUNT(textures); i++)
    ri_texture_dispose(textures[i], device);
  struct RIBuffer *buffers[] = {&staging,     &upscaledOut, &downscaledOut, &dstArrayOut, &fillSmall,
                                &fillLarge,   &clearOut[0], &clearOut[1],   &clearOut[2], &clearOut[3],
                                &volumeOut,   &legacyOut};
  for (size_t i = 0; i < ARRAY_COUNT(buffers); i++)
    ri_buffer_dispose(buffers[i], device);
  rt_shutdown(t);

  CHECK(g_failures == 0, "%d check(s) failed", g_failures);
  CHECK(g_errors == 0, "%d RI error / validation message(s) were logged", g_errors);
  printf("ri_commands_test: ok (%s; timestamps: %s)\n", t->metal ? "metal" : "vulkan",
         haveTimestamps ? "checked" : "unavailable");
  return 0;
}
