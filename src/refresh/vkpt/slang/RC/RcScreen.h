#pragma once
// The frame the screen-space passes work on: the checkerboarded G-buffer (two
// fields side by side, RcTypes.h rcHalfFieldWidth), its depth and its motion
// vectors.
import RC.RcCommon;

uint2 rcFrameSize() { return uint2(gRc.screenWidth, gRc.screenHeight); }
uint rcFieldOf(uint2 pixel) { return pixel.x >= gRc.fieldWidth ? 1u : 0u; }

// Distance from the eye along the view ray (negative in the G-buffer behind a
// reflection; its size is what matters here).
float rcViewDistance(uint2 pixel) { return abs(TEX_PT_VIEW_DEPTH_A.Load(int3(pixel, 0)).x); }

// Where the surface of `pixel` was last frame, in pixels of its own field
// (pixel centres at +0.5), and the view distance it had there. False when it
// was off screen.
bool rcReproject(uint2 pixel, out float2 previous, out float expectedDistance)
{
    float4 motion = TEX_PT_MOTION.Load(int3(pixel, 0));
    float2 size = float2(rcFrameSize());
    float2 uv = (float2(q2_screen_pixel(int2(pixel))) + 0.5f) / size + motion.xy;
    // Stay in the field's own pixels: going through the screen position
    // would add the checkerboard's half-pixel row offset to every lookup.
    float2 fieldSize = float2(float(gRc.fieldWidth), size.y);
    float2 inField = float2(float(pixel.x - rcFieldOf(pixel) * gRc.fieldWidth), float(pixel.y)) + 0.5f;
    previous = inField + motion.xy * fieldSize;
    // Behind a reflection or refraction both the depth and its change are
    // stored negated (reflect_refract.rgen).
    expectedDistance = abs(TEX_PT_VIEW_DEPTH_A.Load(int3(pixel, 0)).x + motion.z);
    return all(uv >= 0.0f) && all(uv < 1.0f) && all(isfinite(uv));
}

// History of a surface seen at distance `expected` with normal `normal`,
// against a sample that was at `distance` with normal `sampleNormal`.
float rcHistoryMatch(float distance, float expected, float3 sampleNormal, float3 normal)
{
    return rcHistoryConfidence((distance - expected) / gRc.unitScale, expected / gRc.unitScale,
                               dot(sampleNormal, normal), 0.0f);
}

// ---- Half-resolution blocks (the indirect images) ---------------------------
uint2 rcHalfSize() { return uint2(rcHalfWidth(gRc.fieldWidth), rcHalfHeight(gRc.screenHeight)); }

// Pixel k (0..3) of a block, in the checkerboarded frame.
uint2 rcBlockPixel(uint2 block, uint k)
{
    uint half = rcHalfFieldWidth(gRc.fieldWidth);
    uint field = block.x >= half ? 1u : 0u;
    uint x = min(2u * (block.x - field * half) + (k & 1u), gRc.fieldWidth - 1u);
    return uint2(field * gRc.fieldWidth + x, min(2u * block.y + (k >> 1u), gRc.screenHeight - 1u));
}

// Follow a real change (a lamp switched): keep the history within a factor of
// `reference`, in luminance, keeping its colour.
float3 rcFollow(float3 history, float3 reference, float factor)
{
    float lumH = rcShadowLuminance(history.r, history.g, history.b);
    float lumR = rcShadowLuminance(reference.r, reference.g, reference.b);
    float bounded = clamp(lumH, lumR / factor - 0.0005f, lumR * factor + 0.0005f);
    return lumH > 1e-6f ? history * (max(bounded, 0.0f) / lumH) : float3(max(bounded, 0.0f));
}
