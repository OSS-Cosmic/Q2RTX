/*
Copyright (C) 2026

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/

// Radiance cascades: the layout and the arithmetic that the host (rc.c) and
// the shaders (slang/RC) share. Slang reaches this file through RcTypes.slang,
// which defines RC_SLANG; everything else compiles it as C.
//
// The declarations are written once, in the subset the two languages have in
// common, with Slang's spelling of casts and vector constructors
// (`float(x)`, `float2(a, b)`). In C those are macros that are defined for
// the length of this header only.
#ifndef RC_TYPES_H_
#define RC_TYPES_H_

#ifdef RC_SLANG
#define RC_CONST public static const
#define RC_FN public
#define RC_STRUCT(name) public struct name
#define RC_FIELD public
#else
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#define RC_CONST static const
#define RC_FN static inline
#define RC_STRUCT(name) typedef struct name name; struct name
#define RC_FIELD
typedef uint32_t uint;
typedef struct { float x, y; } RcFloat2;
typedef struct { float x, y, z; } RcFloat3;
typedef struct { float x, y, z, w; } RcFloat4;
typedef struct { uint x, y; } RcUint2;
typedef struct { uint x, y, z, w; } RcUint4;
#define float2 RcFloat2
#define float3 RcFloat3
#define float4 RcFloat4
#define uint2 RcUint2
#define uint4 RcUint4
#define rcFloat2(a, b) ((RcFloat2){ (a), (b) })
#define rcFloat3(a, b, c) ((RcFloat3){ (a), (b), (c) })
#define rcFloat4(a, b, c, d) ((RcFloat4){ (a), (b), (c), (d) })
#define rcUint2(a, b) ((RcUint2){ (a), (b) })
#define float(v) ((float)(v))
#define int(v) ((int)(v))
#define uint(v) ((uint)(v))
#endif
#ifdef RC_SLANG
#define rcFloat2(a, b) float2(a, b)
#define rcFloat3(a, b, c) float3(a, b, c)
#define rcFloat4(a, b, c, d) float4(a, b, c, d)
#define rcUint2(a, b) uint2(a, b)
#endif

// The hash table is partitioned by cascade. Every slot owns a contiguous
// octahedral direction block. Cap angular growth for the outer intervals.
RC_CONST uint kRcMaxCascades = 6u;
RC_CONST uint kRcGroupSize = 8u;
// Base (cascade-0) probe slots, chosen per quality at runtime and passed as
// RcConstants::baseSlots. A power of two; at most kRcMaxBaseSlots so the
// per-probe dispatches stay under the 65535 workgroup limit.
RC_CONST uint kRcMinBaseSlots = 16384u;
RC_CONST uint kRcMaxBaseSlots = 32768u;
// Probe lifetime: rcLifetime(pixelStride), below.
RC_CONST uint kRcMaxRays = 16u;
RC_CONST uint kRcRequestGroupsX = 4096u;
RC_CONST float kRcPi = 3.14159265358979f;

RC_STRUCT(RcConstants) {
    RC_FIELD uint cascadeCount;
    RC_FIELD uint screenWidth;   // of the checkerboarded frame (both fields)
    RC_FIELD uint screenHeight;
    RC_FIELD uint indirectEnabled;
    RC_FIELD float baseInterval; // world units
    RC_FIELD uint tick;
    RC_FIELD uint fieldWidth;    // width of one checkerboard field: screenWidth / 2
    RC_FIELD uint emissionEnabled; // 0: probe hits ignore emissive surfaces
    RC_FIELD float skyScale;     // scale of the sky's light at probe hits
    RC_FIELD float historyWeight; // 0: the screen-space filters start over this frame
    RC_FIELD uint baseSlots;   // cascade-0 slots, power of two
    RC_FIELD uint debugView;   // rc_debug
    RC_FIELD uint4 geometry; // x: last frame wrote the direct light history; yz unused; w: reuse cache
    RC_FIELD uint rays;
    RC_FIELD uint pixelStride;
    RC_FIELD uint slots;
    RC_FIELD uint secondary;
    RC_FIELD uint voxelCache; // 1: bounce hits on the world use RC/RcVoxel.h
    RC_FIELD uint adaptive; // 1: settled probes trace fewer rays
    RC_FIELD uint directEnabled; // 1: per-pixel direct light this frame (RcDirect.cs.slang)
    RC_FIELD uint polygonLights; // 1: light from the emissive polygon lists
    RC_FIELD uint dynamicLights; // 1: light from the frame's sphere and spot lights
    // Radiance is stored times this: the probe formats hold 0..16 (rcPack) in
    // steps of 1/2048 per ray (rcDeposit).
    RC_FIELD float radianceScale;
    // World units per metre. Soma's distances are metres; the constants that
    // came with the algorithm are kept in metres and multiplied by this.
    RC_FIELD float unitScale;
    RC_FIELD uint sunLight;      // 1: light from the sun
};


// ---- Static-surface voxel radiance cache (RC/RcVoxel.h) ---------------------
// Open-addressed table of lit radiance per (voxel, facing axis) of static
// geometry, filled by bounce hits. An entry is reused until it is
// kRcVoxelRefresh..2*kRcVoxelRefresh-1 frames old, then reshaded and blended
// in with weight 1/count (count capped at kRcVoxelMaxCount).
RC_CONST uint kRcVoxelEntries = 1u << 18;   // power of two
RC_CONST uint kRcVoxelWords = 8u;           // claim, check, rgb (f16), count, last shade, last use
RC_CONST uint kRcVoxelProbes = 8u;          // linear probe attempts
RC_CONST uint kRcVoxelMinCount = 4u;        // samples before an entry is trusted
RC_CONST uint kRcVoxelMaxCount = 8u;
RC_CONST uint kRcVoxelRefresh = 4u;
RC_CONST uint kRcVoxelLifetime = 120u;      // frames unused before an entry is freed
RC_CONST float kRcVoxelScale = 0.5f;        // voxel edge, in probe spacings (rcSpacing) of its LOD

RC_FN bool rcVoxelFresh(uint count, uint age, uint entry)
{
    return count >= kRcVoxelMinCount && age < kRcVoxelRefresh + (entry & (kRcVoxelRefresh - 1u));
}

RC_FN uint rcSlots(uint c, uint base) {
    return base >> (c < 2u ? 2u*c : c+2u);
}
RC_FN uint rcSide(uint c) { return c < 2u ? 4u << c : 16u; }
RC_FN uint rcSlotStart(uint c, uint base) {
    uint n = 0;
    for (uint i = 0; i < c; ++i) n += rcSlots(i, base);
    return n;
}
RC_FN uint rcDirectionStart(uint c, uint base) {
    uint n = 0;
    for (uint i = 0; i < c; ++i) n += rcSlots(i, base)*rcSide(i)*rcSide(i);
    return n;
}
// 8 words per slot. Base probes additionally own 16 packed irradiance
// samples, two secondary hit records and one entry in the active list; four
// statistics words end the cache.
RC_FN uint rcCacheWords(uint slots, uint base) {
    return slots*8u + base*41u + 4u;
}
// Cascade identity is implicit in the table partition.
RC_FN uint rcKeyLow(uint x, uint y) {
    return (x & 0x7ffffu) | (y << 19u);
}
RC_FN uint rcKeyHigh(uint y, uint z, uint lod) {
    return ((y >> 13u) & 63u) | ((z & 0x7ffffu) << 6u) | (lod << 25u);
}
RC_FN float rcAbs(float v) { return v < 0.0f ? -v : v; }

RC_FN uint rcProbeCount(uint pixels, uint spacing)
{
    return spacing == 0u ? 0u : (pixels + spacing - 1u) / spacing;
}

// ---- Probe representatives ---------------------------------------------
// Registration visits one pixel per stride cell (grid index i < count) and
// then the secondary hit records (index count + j). A probe's representative,
// the surface its rays leave from, is the registrant with the smallest
// request word: a per-frame hash in the top 12 bits makes it a random pick,
// so over frames every registrant (and its normal) is traced, as chandra
// traces from every pixel.
RC_CONST uint kRcRequestIndexBits = 20u;
RC_CONST uint kRcRequestIndexMask = 0xfffffu; // (1 << kRcRequestIndexBits) - 1

RC_FN uint rcRequestCount(uint width, uint height, uint stride)
{
    return rcProbeCount(width, stride) * rcProbeCount(height, stride);
}

// Smallest stride (>= the requested one) whose grid plus the secondary
// records fits the index field; the all-ones index is reserved.
RC_FN uint rcFitStride(uint width, uint height, uint stride, uint baseSlots)
{
    uint s = stride < 1u ? 1u : stride;
    while (rcRequestCount(width, height, s) + baseSlots >= kRcRequestIndexMask) ++s;
    return s;
}

RC_FN uint rcPackRequest(uint index, uint hash)
{
    return (hash & ~kRcRequestIndexMask) | (index & kRcRequestIndexMask);
}

RC_FN uint rcRequestIndex(uint request) { return request & kRcRequestIndexMask; }

// Pixel offset inside a stride cell for a frame: an R2 sequence, so every
// position in the cell is visited at a low-discrepancy rate.
RC_FN uint2 rcStrideJitter(uint tick, uint stride)
{
    float fx = 0.5f + float(tick & 65535u) * 0.7548776662f;
    float fy = 0.5f + float(tick & 65535u) * 0.5698402910f;
    fx -= float(int(fx));
    fy -= float(int(fy));
    uint x = uint(fx * float(stride));
    uint y = uint(fy * float(stride));
    return rcUint2(x < stride ? x : stride - 1u, y < stride ? y : stride - 1u);
}

RC_FN float rcIntervalEnd(uint cascade, float r0)
{
    float end = r0;
    for (uint i = 0u; i < cascade; ++i) end *= 4.0f;
    return end;
}

RC_FN uint rcHitLevel(float distance, float end, uint count)
{
    uint level = 0u;
    while (level + 1u < count && distance > end) { end *= 4.0f; ++level; }
    return level;
}

// Near interval in front of the far one: radiance gathered nearer occludes
// everything behind it in proportion to its transmittance.
RC_FN float4 rcMergeInterval(float4 nearRadiance, float4 farRadiance)
{
    return rcFloat4(nearRadiance.x + nearRadiance.w * farRadiance.x,
                  nearRadiance.y + nearRadiance.w * farRadiance.y,
                  nearRadiance.z + nearRadiance.w * farRadiance.z,
                  nearRadiance.w * farRadiance.w);
}

RC_FN float rcEdgeWeight(float error, float tolerance)
{
    float t = rcAbs(error) / tolerance;
    return t < 1.0f ? (1.0f - t) * (1.0f - t) : 0.0f;
}

RC_FN float rcHistoryConfidence(float depthError, float depth, float alignment, float change)
{
    float tolerance = depth * 0.01f + 0.015f;
    return rcEdgeWeight(depthError, tolerance) * rcEdgeWeight(1.0f - alignment, 0.15f)
         * rcEdgeWeight(change, 0.45f);
}

RC_FN float3 rcBiasedSegment(float3 dir, float distance, float3 normal, float bias)
{
    return rcFloat3(dir.x * distance - normal.x * bias,
                  dir.y * distance - normal.y * bias,
                  dir.z * distance - normal.z * bias);
}

// ---- Indirect specular -----------------------------------------------------

#ifndef RC_SLANG
RC_FN float rcExp2(float v) { return exp2f(v); }
RC_FN float rcSqrt(float v) { return sqrtf(v); }
#else
RC_FN float rcExp2(float v) { return exp2(v); }
RC_FN float rcSqrt(float v) { return sqrt(v); }
#endif

// Split-sum environment BRDF, Karis' analytic fit ("Physically Based Shading
// on Mobile"): reflectance of a GGX lobe under uniform radiance, so
// specular = L(R) * (F0 * scale + bias). `alpha` is GGX alpha; the fit takes the
// perceptual roughness sqrt(alpha).
RC_FN float2 rcEnvBrdfScaleBias(float noV, float alpha)
{
    float r = rcSqrt(alpha < 0.0f ? 0.0f : (alpha > 1.0f ? 1.0f : alpha));
    float rx = r * -1.0f + 1.0f;
    float ry = r * -0.0275f + 0.0425f;
    float rz = r * -0.572f + 1.04f;
    float rw = r * 0.022f - 0.04f;
    float n = noV < 0.0f ? 0.0f : (noV > 1.0f ? 1.0f : noV);
    float e = rcExp2(-9.28f * n);
    float a004 = (rx * rx < e ? rx * rx : e) * rx + ry;
    return rcFloat2(-1.04f * a004 + rz, 1.04f * a004 + rw);
}

RC_FN float rcEnvBrdf(float f0, float noV, float alpha)
{
    float2 sb = rcEnvBrdfScaleBias(noV, alpha);
    float v = f0 * sb.x + sb.y;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

// Finest cascade whose direction cells (full-sphere octahedral, side
// rcSide(c), about 3.5 / side radians across) are no narrower than the GGX
// lobe. Narrow lobes read finer angular cascades, whose own intervals start
// further out; the nearer cascades' raw intervals are composited in front.
RC_FN uint rcSpecularCascade(float alpha, uint count)
{
    // Capped at cascade 1: coarser probes span walls, so they only enter
    // through the merge, behind the nearer intervals.
    uint c = alpha > 0.45f ? 0u : 1u;
    uint last = count > 0u ? count - 1u : 0u;
    return c < last ? c : last;
}

// Indirect specular may exceed the finest probes' irradiance around R by at
// most this factor (specular occlusion against coarse-cascade leaks).
RC_CONST float kRcSpecularLeak = 4.0f;

// ---- Emitters --------------------------------------------------------------

// Near plane of the retired point-light shadow cube (StandardPointShadowNear):
// it must not scale far with reach, or the walls of a hearth 0.15 m from the
// fire fall inside it and the light escapes.
RC_FN float rcPointShadowNear(float reach)
{
    float n = reach * 0.01f;
    return n < 0.01f ? 0.01f : (n > 0.05f ? 0.05f : n);
}

// Concentric (Shirley-Chiu) map of [0,1)^2 onto the unit disk: area
// preserving, so uniform u gives uniform points on the emitter's disk.
RC_FN float2 rcDiskSample(float ux, float uy)
{
    float a = 2.0f * ux - 1.0f;
    float b = 2.0f * uy - 1.0f;
    if (a == 0.0f && b == 0.0f) return rcFloat2(0.0f, 0.0f);
    float r, phi;
    if (a * a > b * b) { r = a; phi = (kRcPi * 0.25f) * (b / a); }
    else               { r = b; phi = (kRcPi * 0.5f) - (kRcPi * 0.25f) * (a / b); }
#ifndef RC_SLANG
    return rcFloat2(r * cosf(phi), r * sinf(phi));
#else
    return rcFloat2(r * cos(phi), r * sin(phi));
#endif
}

// Interleaved gradient noise (Jimenez 2014): a cheap per-pixel blue-ish rank.
RC_FN float rcIgn(float px, float py)
{
    float v = 52.9829189f * (0.06711056f * px + 0.00583715f * py);
    return v - float(int(v));
}

#ifndef RC_SLANG
RC_FN uint rcFloatBits(float v) { uint u; memcpy(&u, &v, 4); return u; }
RC_FN float rcBitsFloat(uint u) { float v; memcpy(&v, &u, 4); return v; }
#else
RC_FN uint rcFloatBits(float v) { return asuint(v); }
RC_FN float rcBitsFloat(uint u) { return asfloat(u); }
#endif

// ---- LOD band (chandra cache.rs iter_lods) -------------------------------
// Probes of LOD floor(level) cover a position; only in the last kRcLodBand
// (log2 units) before the next level are LOD+1 probes registered and blended
// in too, so each level owns its range and transitions are narrow and fed.
RC_CONST float kRcLodBand = 0.25f;
RC_CONST uint kRcMaxLod = 7u;

// x = lower LOD, y = weight of LOD x+1 (0 outside the band).
RC_FN float2 rcLodBlend(float level)
{
    float l = level < 0.0f ? 0.0f : level;
    float lower = float(int(l));
    if (lower >= float(kRcMaxLod)) return rcFloat2(float(kRcMaxLod), 0.0f);
    float t = (l - lower - (1.0f - kRcLodBand)) / kRcLodBand;
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return rcFloat2(lower, t);
}

RC_FN float rcShadowLuminance(float r, float g, float b)
{
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// ---- Probe history ---------------------------------------------------------
// Each octahedral direction cell of a probe keeps a moving average of the
// rays deposited into it (rcMergeProbes). `quality` is its sample count:
// decayed per frame, capped. Few rays land in one cell per frame, so a short
// history shows as crawling, blotchy bounce light even with a still camera.
RC_CONST float kRcMergeDecay = 0.97f;   // sparse cells average ~33 frames
RC_CONST float kRcMergeCap = 64.0f;     // samples kept at cascade 0 (longer average: less blotchy)
RC_CONST float kRcMergeCapMax = 128.0f;
// A frame whose mean differs from the history by this factor (either way) is
// a light change, not noise: the history is cut so the cell follows at once.
RC_CONST float kRcMergeReset = 6.0f;  // 4 let noise near bright lights reset cells
// rcPack bounds every channel by 16, so the merged record stores quality
// divided by this; readers weigh a cell by rcQualityWeight.
RC_CONST float kRcQualityScale = 8.0f;

// Higher cascades split a probe into more direction cells (rcSide), so each
// cell gets proportionally fewer rays and keeps proportionally more history.
RC_FN float rcMergeCap(uint c)
{
    float side = float(rcSide(c));
    float cap = kRcMergeCap * side * side / 16.0f;
    return cap > kRcMergeCapMax ? kRcMergeCapMax : cap;
}

// Weight of last frame's average before this frame's `count` rays are added.
RC_FN float rcMergeHistory(float previousQuality, float cap)
{
    float q = previousQuality * kRcMergeDecay;
    return q > cap ? cap : q;
}

// True when this frame's mean luminance (over `count` rays) and the history
// (worth `previous` samples) disagree by more than kRcMergeReset. Single rays
// and thin histories never trigger it; a dim floor keeps black noise out.
// Rays in one cell leave different pixels, so two of them disagreeing 4x is
// ordinary in a high-contrast room: demand 4 rays and a settled history.
RC_FN bool rcMergeChanged(float historyLum, float frameLum, float count, float previous)
{
    if (count < 4.0f || previous < 8.0f) return false;
    float lo = historyLum < frameLum ? historyLum : frameLum;
    float hi = historyLum < frameLum ? frameLum : historyLum;
    const float floorLum = 0.05f;
    return hi > kRcMergeReset * (lo > floorLum ? lo : floorLum);
}

// History kept on a light change: half, so one noisy trip cannot wipe a
// cell; a real switch trips every frame and converges within a few.
RC_FN float rcMergeChangedHistory(float previous, float count)
{
    float half = previous * 0.5f;
    return half > count ? half : count;
}

// ---- Convergence-adaptive ray budget ----------------------------------------
// A base probe whose direction cells hold a long history gains little from
// more rays, so it traces half of them; a new probe, or one whose light just
// changed, keeps the full budget. The class lives in slot word 6 (0: no
// irradiance gathered yet). Two thresholds, so a probe near one does not flip
// class every frame and pulse.
RC_CONST uint kRcProbeSettling = 1u;
RC_CONST uint kRcProbeSettled = 2u;
RC_CONST uint kRcProbeClassMask = 3u;
// Set by rcMergeProbes when this frame's rays disagree with the probe's
// history as a whole; consumed by rcGather.
RC_CONST uint kRcProbeChanged = 4u;
RC_CONST float kRcSettleQuality = 0.75f;   // of rcMergeCap(0): becomes settled
RC_CONST float kRcUnsettleQuality = 0.25f; // of rcMergeCap(0): settling again

// `quality`: mean sample count of the probe's fed direction cells.
// `disturbed`: the slot is new or its light changed this frame.
RC_FN uint rcProbeClass(uint previous, float quality, float cap, bool disturbed)
{
    if (disturbed || quality < kRcUnsettleQuality * cap) return kRcProbeSettling;
    if (quality >= kRcSettleQuality * cap) return kRcProbeSettled;
    return (previous & kRcProbeClassMask) == kRcProbeSettled ? kRcProbeSettled : kRcProbeSettling;
}

RC_FN uint rcAdaptiveBudget(uint budget, uint probeClass)
{
    if ((probeClass & kRcProbeClassMask) != kRcProbeSettled) return budget;
    uint half = budget / 2u;
    uint floorRays = budget < 2u ? budget : 2u;
    return half < floorRays ? floorRays : half;
}

// ---- Probe lifetime ---------------------------------------------------------
// Registration pixels jitter inside their stride cell (rcStrideJitter), so a
// probe only a few sub-pixels reach is revisited every ~stride^2 frames. It
// must outlive that gap, or it is deleted and rebuilt from empty -- patches of
// bounce light popping out and back.
RC_FN uint rcLifetime(uint stride)
{
    uint t = 4u * stride * stride;
    return t < 32u ? 32u : (t > 240u ? 240u : t);
}

// Interpolation weight of a probe last touched `age` frames ago: full until
// the last quarter of its lifetime, then fading out before deletion.
RC_FN float rcAgeWeight(float age, float lifetime)
{
    float w = 4.0f * (1.0f - age / lifetime);
    return w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
}

// Below this interpolation confidence a level blends towards the next
// coarser one instead of reading dark.
RC_CONST float kRcMinConfidence = 0.25f;

RC_FN float rcEncodeQuality(float quality) { return quality / kRcQualityScale; }
RC_FN float rcDecodeQuality(float stored) { return stored * kRcQualityScale; }
// 1 once a cell holds a full sample; what the old unscaled saturate(a) gave.
RC_FN float rcQualityWeight(float stored)
{
    float w = stored * kRcQualityScale;
    return w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
}

// 3-tap B-spline weights (1/4, 1/2, 1/4) of the 3x3 a-trous kernel.
RC_FN float rcAtrousTap3(int offset)
{
    return offset == 0 ? 0.5f : ((offset == 1 || offset == -1) ? 0.25f : 0.0f);
}

// Screen-space indirect diffuse denoise (RcFilter.cs.slang rcIndirect*):
// frames of temporal history, the factor the history may sit from this
// frame's value before it is pulled in (a light switched), and the a-trous
// passes (steps 1, 2, 4, ...) that smooth probe-sized blotches.
RC_CONST float kRcIndirectHistoryMax = 24.0f;
RC_CONST float kRcIndirectFollow = 2.0f;
RC_CONST uint kRcIndirectPasses = 4u;


// The screen-space passes work on the checkerboarded frame: two fields of
// `fieldWidth` pixels side by side. The indirect light is evaluated for 2x2
// blocks of each field, so the half-resolution images hold two half fields of
// this width side by side.
RC_FN uint rcHalfFieldWidth(uint fieldWidth) { return (fieldWidth + 1u) / 2u; }
RC_FN uint rcHalfWidth(uint fieldWidth) { return 2u * rcHalfFieldWidth(fieldWidth); }
RC_FN uint rcHalfHeight(uint height) { return (height + 1u) / 2u; }

// ---- Polygon lights (RcLights.h) ---------------------------------------------
// The light of a triangle at a point, exactly: Lambert's formula, over the part
// of the triangle above the surface's horizon.
RC_STRUCT(RcPolygonShape) {
    RC_FIELD float3 direction; // mean direction to the visible part
    RC_FIELD float size;       // its solid angle (nearly: that of its mean direction)
    RC_FIELD float cosine;     // integral of the cosine over the solid angle, 0..pi
};
RC_FN float rcDot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
RC_FN float3 rcMix3(float3 a, float3 b, float t)
{
    return rcFloat3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
RC_FN float3 rcUnit3(float3 a)
{
    float l = rcDot3(a, a);
    float s = l > 1.0e-30f ? 1.0f / rcSqrt(l) : 0.0f;
    return rcFloat3(a.x * s, a.y * s, a.z * s);
}
// What the edge from a to b (unit vectors) adds: half the angle between them
// along the normal of their plane.
RC_FN float3 rcEdgeVector(float3 a, float3 b)
{
    float3 c = rcFloat3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    // angle / sin(angle) / 2, by the rational fit of Heitz et al. (Real-time
    // polygonal-light shading with linearly transformed cosines), times pi.
    float d = rcDot3(a, b);
    float y = rcAbs(d);
    float k = (0.8543985f + (0.4965155f + 0.0145206f * y) * y) / (3.4175940f + (4.1616724f + y) * y);
    if (d < 0.0f) k = 0.5f / rcSqrt(1.0f - d * d > 1.0e-7f ? 1.0f - d * d : 1.0e-7f) - k;
    k *= kRcPi;
    return rcFloat3(c.x * k, c.y * k, c.z * k);
}
// From the sum of a polygon's edge vectors.
RC_FN RcPolygonShape rcPolygonFinish(float3 sum, float3 n)
{
    RcPolygonShape r;
    r.direction = n;
    r.size = 0.0f;
    r.cosine = 0.0f;
    float cosine = rcDot3(sum, n);
    // Either winding: the vector points away from the light for one of them.
    if (cosine < 0.0f) { sum = rcFloat3(-sum.x, -sum.y, -sum.z); cosine = -cosine; }
    r.size = rcSqrt(rcDot3(sum, sum));
    if (!(r.size > 1.0e-9f)) { r.size = 0.0f; return r; }
    r.direction = rcUnit3(sum);
    r.cosine = cosine < kRcPi ? cosine : kRcPi;
    return r;
}
// A triangle whose squared edges sum to less than this times its squared
// distance is treated as a point (tests/rc_types_test.c bounds the error).
RC_CONST float kRcPolygonFar = 0.2f;
// Triangle abc relative to the surface, whose normal is n.
RC_FN RcPolygonShape rcPolygonShape(float3 a, float3 b, float3 c, float3 n)
{
    RcPolygonShape r;
    r.direction = n;
    r.size = 0.0f;
    r.cosine = 0.0f;
    float da = rcDot3(a, n), db = rcDot3(b, n), dc = rcDot3(c, n);
    if (da > 0.0f && db > 0.0f && dc > 0.0f)
    {
        // All of it above the horizon, as nearly every light is.
        float3 middle = rcFloat3((a.x + b.x + c.x) / 3.0f, (a.y + b.y + c.y) / 3.0f, (a.z + b.z + c.z) / 3.0f);
        float3 ab = rcFloat3(b.x - a.x, b.y - a.y, b.z - a.z), ac = rcFloat3(c.x - a.x, c.y - a.y, c.z - a.z);
        float3 bc = rcFloat3(c.x - b.x, c.y - b.y, c.z - b.z);
        float distance2 = rcDot3(middle, middle);
        if (rcDot3(ab, ab) + rcDot3(ac, ac) + rcDot3(bc, bc) < kRcPolygonFar * distance2)
        {
            // Far away for its size: a point with an area.
            float distance = rcSqrt(distance2);
            r.direction = rcFloat3(middle.x / distance, middle.y / distance, middle.z / distance);
            float3 area = rcFloat3(ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x);
            r.size = 0.5f * rcAbs(rcDot3(area, r.direction)) / distance2;
            r.cosine = r.size * rcDot3(r.direction, n);
            return r;
        }
        float3 ua = rcUnit3(a), ub = rcUnit3(b), uc = rcUnit3(c);
        float3 e0 = rcEdgeVector(ua, ub), e1 = rcEdgeVector(ub, uc), e2 = rcEdgeVector(uc, ua);
        return rcPolygonFinish(rcFloat3(e0.x + e1.x + e2.x, e0.y + e1.y + e2.y, e0.z + e1.z + e2.z), n);
    }
    if (da <= 0.0f && db <= 0.0f && dc <= 0.0f) return r;
    float3 v[3];
    v[0] = a; v[1] = b; v[2] = c;
    float3 above[4];
    uint count = 0u;
    for (uint i = 0u; i < 3u; ++i)
    {
        float3 p = v[i], q = v[i == 2u ? 0u : i + 1u];
        float dp = rcDot3(p, n), dq = rcDot3(q, n);
        if (dp > 0.0f && count < 4u) above[count++] = rcUnit3(p);
        if ((dp > 0.0f) != (dq > 0.0f) && count < 4u) above[count++] = rcUnit3(rcMix3(p, q, dp / (dp - dq)));
    }
    if (count < 3u) return r;
    float3 sum = rcFloat3(0.0f, 0.0f, 0.0f);
    for (uint j = 0u; j < count; ++j)
    {
        float3 e = rcEdgeVector(above[j], above[j + 1u == count ? 0u : j + 1u]);
        sum = rcFloat3(sum.x + e.x, sum.y + e.y, sum.z + e.z);
    }
    return rcPolygonFinish(sum, n);
}

// ---- Per-pixel direct light (RcDirect.cs.slang) ------------------------------
// The kRcDirectLights strongest lights of a pixel and the sun get a shadow ray
// of their own, aimed at a point of the emitter, averaged over frames and
// smoothed per light. Every other light shares one ray: each frame it goes to
// one of them, picked in proportion to its unshadowed light. Its answers
// average to sum(light * visibility) / sum(light), the factor by which their
// summed light is dimmed.
//
// A cluster's polygon lights are sorted by the most they can give there
// (bsp_mesh.c collect_cluster_lights). A pixel shades the first
// kRcDirectNearLights that reach it exactly, looking through no more than
// kRcDirectNearSearch; of the others it takes every n-th, a different
// set for each pixel and frame, about kRcDirectFarLights of them. What those
// add is part of the shared ray's answer, which is then
// (rest + n * far lights) * visibility / rest, and is filtered like the others.
//
// One word per pixel names the two lights (13 bits each) and holds this
// frame's answers: bits 0..3 for light 0, light 1, the sun and the rest; the
// last two bits tell whether the sun and the rest were asked at all.
RC_CONST uint kRcDirectLights = 2u;
RC_CONST uint kRcDirectNearLights = 12u;
RC_CONST uint kRcDirectNearSearch = 32u;
RC_CONST uint kRcDirectFarLights = 8u;
RC_CONST float kRcDirectRestMax = 4.0f; // bound of the shared answer
RC_CONST uint kRcDirectIdBits = 13u;
RC_CONST uint kRcDirectNone = 0x1fffu;
RC_CONST uint kRcDirectBitMask = 63u;
RC_CONST uint kRcDirectSunValid = 16u;
RC_CONST uint kRcDirectRestValid = 32u;
RC_CONST float kRcDirectHistoryMax = 16.0f;
RC_CONST float kRcDirectRestHistoryMax = 32.0f;
// Lights that give less than this share of the pixel's light get no ray: their
// shadow could change it by no more.
RC_CONST float kRcDirectMinShare = 0.03f;
// History may sit this far from the mean of this frame's rays around the
// pixel: a moved shadow is followed, a penumbra's average is kept.
RC_CONST float kRcDirectFollow = 0.35f;
// Bounce hits evaluate the first kRcBounceNearLights polygon lights of their
// cluster and every n-th of the others, about kRcBounceFarLights of them.
RC_CONST uint kRcBounceNearLights = 16u;
RC_CONST uint kRcBounceFarLights = 6u;
RC_CONST uint kRcDirectPasses = 2u; // a-trous, steps 1 and 2

RC_FN uint rcDirectPack(uint id0, uint id1, uint bits)
{
    uint a = id0 < kRcDirectNone ? id0 : kRcDirectNone;
    uint b = id1 < kRcDirectNone ? id1 : kRcDirectNone;
    return a | (b << kRcDirectIdBits) | ((bits & kRcDirectBitMask) << (2u * kRcDirectIdBits));
}
RC_FN uint rcDirectId(uint word, uint k) { return (word >> (kRcDirectIdBits * k)) & kRcDirectNone; }
RC_FN uint rcDirectBits(uint word) { return word >> (2u * kRcDirectIdBits); }
RC_FN float rcDirectBit(uint word, uint k) { return float((rcDirectBits(word) >> k) & 1u); }
// Slot holding light `id` in `word`; kRcDirectLights when it is not there.
RC_FN uint rcDirectSlot(uint word, uint id)
{
    if (id >= kRcDirectNone) return kRcDirectLights;
    for (uint k = 0u; k < kRcDirectLights; ++k)
        if (rcDirectId(word, k) == id) return k;
    return kRcDirectLights;
}
// A strong light about to lose its slot hands over gradually, or its shadow
// would jump where the ranking changes: this share of it keeps the slot's
// answer, the remainder joins the rest. `next`: the strongest light without a
// slot; from twice that on, a light is all its own.
RC_FN float rcDirectShare(float weight, float next)
{
    if (!(next > 0.0f)) return 1.0f;
    float t = weight / next - 1.0f;
    return t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
}
// One-entry weighted reservoir over a stream of lights, from one random
// number. `sum`: the weights so far, this light's `w` included. True: this
// light replaces the held one. Each light ends up held with probability
// w / (final sum).
RC_FN bool rcReservoirTake(float sum, float u, float w) { return w > 0.0f && u * sum < w; }
// The random number for the next light: `u` rescaled within the side the test
// fell on, so it stays uniform and independent of the test.
RC_FN float rcReservoirNext(float sum, float u, float w)
{
    if (!(w > 0.0f)) return u;
    float x = u * sum;
    float others = sum - w > 1e-20f ? sum - w : 1e-20f;
    float next = x < w ? x / w : (x - w) / others;
    return next < 0.0f ? 0.0f : (next > 0.99999994f ? 0.99999994f : next);
}

// ---- Debug views (rc_debug) ---------------------------------------------------
// 1 direct diffuse, 2 direct specular, 3 indirect diffuse, 4 indirect specular,
// 5 probe confidence (white: the pixel's own level; red: rescued by coarser
// levels; black: nothing), 6 direct diffuse before the a-trous passes,
// 7 indirect diffuse read from the probes per pixel, without the screen filter.
RC_CONST uint kRcDebugMax = 7u;

#ifndef RC_SLANG
#undef float2
#undef float3
#undef float4
#undef uint2
#undef uint4
#undef float
#undef int
#undef uint
#endif
#endif // RC_TYPES_H_
