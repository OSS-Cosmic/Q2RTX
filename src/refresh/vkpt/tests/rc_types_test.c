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


/* The arithmetic that rc.c and the radiance-cascade shaders share
 * (slang/RC/RcTypes.h), compiled as C. A port of Soma's
 * tests/graphics/standard_radiance_cascades.cpp, with
 * cases for the polygon lights that Soma does not have. */

#include "../slang/RC/RcTypes.h"

#include <stdio.h>

static int failures;

#define EXPECT_TRUE(c) \
	do { if (!(c)) { printf("%s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)
#define EXPECT_FALSE(c) EXPECT_TRUE(!(c))
#define EXPECT_EQ(a, b) EXPECT_TRUE((a) == (b))
#define EXPECT_NE(a, b) EXPECT_TRUE((a) != (b))
#define EXPECT_LT(a, b) EXPECT_TRUE((a) < (b))
#define EXPECT_LE(a, b) EXPECT_TRUE((a) <= (b))
#define EXPECT_GT(a, b) EXPECT_TRUE((a) > (b))
#define EXPECT_GE(a, b) EXPECT_TRUE((a) >= (b))
#define EXPECT_NEAR(a, b, e) EXPECT_TRUE(fabs((double)(a) - (double)(b)) <= (double)(e))
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static void spatial_key_preserves_signed_coordinates_and_lod(void)
{
	static const int xs[] = { -262144, -1, 0, 262143 };
	static const int ys[] = { -262144, -8193, -1, 0, 8192, 262143 };
	for (size_t i = 0; i < COUNT(xs); i++)
	for (size_t j = 0; j < COUNT(ys); j++)
	for (size_t k = 0; k < COUNT(xs); k++)
	for (uint32_t lod = 0; lod < 8; lod++) {
		const int x = xs[i], y = ys[j], z = xs[k];
		const uint32_t lo = rcKeyLow((uint32_t)x, (uint32_t)y), hi = rcKeyHigh((uint32_t)y, (uint32_t)z, lod);
		EXPECT_EQ(lo & 0x7ffffu, (uint32_t)x & 0x7ffffu);
		EXPECT_EQ(((lo >> 19) | (hi << 13)) & 0x7ffffu, (uint32_t)y & 0x7ffffu);
		EXPECT_EQ((hi >> 6) & 0x7ffffu, (uint32_t)z & 0x7ffffu);
		EXPECT_EQ(hi >> 25, lod);
	}
}

static void probe_partitions_are_contiguous_and_bounded(void)
{
	static const uint32_t bases[] = { 16384u, 32768u };
	EXPECT_EQ(bases[0], kRcMinBaseSlots);
	EXPECT_EQ(bases[1], kRcMaxBaseSlots);
	for (size_t b = 0; b < COUNT(bases); b++) {
		const uint32_t base = bases[b];
		uint32_t probes = 0, directions = 0;
		for (uint32_t c = 0; c < kRcMaxCascades; c++) {
			EXPECT_EQ(rcSlotStart(c, base), probes);
			EXPECT_EQ(rcDirectionStart(c, base), directions);
			EXPECT_EQ(rcSlots(c, base) & (rcSlots(c, base) - 1u), 0u);
			EXPECT_TRUE(rcSide(c) == 4 || rcSide(c) == 8 || rcSide(c) == 16);
			probes += rcSlots(c, base);
			directions += rcSlots(c, base) * rcSide(c) * rcSide(c);
			/* 8 words per slot; a base probe adds 32 irradiance words, two
			 * 4-word hit records and an active-list entry; 4 statistics words. */
			EXPECT_EQ(rcCacheWords(probes, base), probes * 8u + base * (32u + 8u + 1u) + 4u);
		}
		EXPECT_EQ(rcDirectionStart(kRcMaxCascades, base), directions);
		/* Direction records stay within a 128 MiB storage range at the largest table. */
		EXPECT_TRUE((uint64_t)directions * 32u <= 128ull * 1024u * 1024u);
		/* rc.c sizes the cache with 32-bit arithmetic. */
		EXPECT_TRUE((uint64_t)rcCacheWords(probes, base) * 4u < (1ull << 32));
	}
	/* One workgroup per base probe: the dispatch must stay under 65535 groups. */
	EXPECT_TRUE(kRcMaxBaseSlots < 65535u);
	EXPECT_TRUE(kRcMaxRays * kRcMaxBaseSlots <= 524288u);
}

static void packed_fluence_cannot_overflow(void)
{
	const uint64_t max_sum = (uint64_t)65535 * 16 * 2048;
	EXPECT_TRUE(max_sum < (uint64_t)1 << 32);
	EXPECT_EQ(65535u * 65537u, 0xffffffffu);
}

static void merge_occludes_far_radiance(void)
{
	const RcFloat4 far_ = { 1.0f, 2.0f, 3.0f, 1.0f };
	const RcFloat4 blocked = rcMergeInterval((RcFloat4){ 0.1f, 0.1f, 0.1f, 0.0f }, far_);
	EXPECT_NEAR(blocked.x, 0.1f, 1e-6f);
	EXPECT_EQ(blocked.w, 0.0f);
	const RcFloat4 clear = rcMergeInterval((RcFloat4){ 0.0f, 0.0f, 0.0f, 1.0f }, far_);
	EXPECT_NEAR(clear.z, 3.0f, 1e-6f);
	EXPECT_EQ(clear.w, 1.0f);
}

static void filter_rejects_silhouettes(void)
{
	EXPECT_EQ(rcEdgeWeight(0.f, .01f), 1.f);
	EXPECT_EQ(rcEdgeWeight(.005f, .01f), .25f);
	EXPECT_EQ(rcEdgeWeight(-.02f, .01f), 0.f);
}

static void history_rejects_disocclusion_and_lighting_changes(void)
{
	EXPECT_EQ(rcHistoryConfidence(0.f, 3.f, 1.f, 0.f), 1.f);
	EXPECT_EQ(rcHistoryConfidence(.1f, 3.f, 1.f, 0.f), 0.f);
	EXPECT_EQ(rcHistoryConfidence(0.f, 3.f, .5f, 0.f), 0.f);
	EXPECT_EQ(rcHistoryConfidence(0.f, 3.f, 1.f, .5f), 0.f);
	EXPECT_NEAR(rcHistoryConfidence(0.f, 3.f, 1.f, .225f), .25f, 1e-6f);
}

static void split_hit_belongs_to_one_interval(void)
{
	for (uint32_t count = 1; count <= kRcMaxCascades; count++) {
		EXPECT_EQ(rcHitLevel(0.f, .05f, count), 0u);
		for (uint32_t c = 0; c < count; c++) {
			float end = rcIntervalEnd(c, .05f);
			EXPECT_EQ(rcHitLevel(end, .05f, count), c);
			EXPECT_EQ(rcHitLevel(end + .001f, .05f, count), c + 1 < count ? c + 1 : c);
		}
	}
	/* The same in world units (rc_base_interval's default). */
	for (uint32_t c = 0; c + 1 < kRcMaxCascades; c++) {
		float end = rcIntervalEnd(c, 3.15f);
		EXPECT_EQ(rcHitLevel(end * 0.999f, 3.15f, kRcMaxCascades), c);
		EXPECT_EQ(rcHitLevel(end * 1.001f, 3.15f, kRcMaxCascades), c + 1);
	}
}

static void representative_request_round_trips(void)
{
	const uint32_t indices[] = { 0u, 1u, 123456u, kRcRequestIndexMask - 1u };
	const uint32_t hashes[] = { 0u, 0x7fffffffu, 0x80000000u, 0xfff00000u, 0x12345678u };
	for (size_t i = 0; i < COUNT(indices); i++)
	for (size_t h = 0; h < COUNT(hashes); h++) {
		const uint32_t r = rcPackRequest(indices[i], hashes[h]);
		EXPECT_EQ(rcRequestIndex(r), indices[i]);
		EXPECT_EQ(r & ~kRcRequestIndexMask, hashes[h] & ~kRcRequestIndexMask);
		EXPECT_NE(r, 0xffffffffu); /* reserved as "no request" */
	}
}

static void stride_fits_request_index_field(void)
{
	const uint32_t bases[] = { kRcMinBaseSlots, kRcMaxBaseSlots };
	const uint32_t widths[] = { 1280u, 1920u, 2560u, 3840u, 7680u };
	for (size_t b = 0; b < COUNT(bases); b++)
	for (size_t i = 0; i < COUNT(widths); i++) {
		const uint32_t w = widths[i], h = w * 9u / 16u, base = bases[b];
		const uint32_t s = rcFitStride(w, h, 2u, base);
		EXPECT_GE(s, 2u);
		EXPECT_LT(rcRequestCount(w, h, s) + base, kRcRequestIndexMask);
		if (s > 2u) /* and it is the smallest such stride */
			EXPECT_GE(rcRequestCount(w, h, s - 1u) + base, kRcRequestIndexMask);
	}
	EXPECT_EQ(rcFitStride(1920u, 1080u, 4u, kRcMaxBaseSlots), 4u);
}

static void stride_jitter_covers_the_cell(void)
{
	for (uint32_t stride = 2; stride <= 8; stride *= 2) {
		bool seen[8][8];
		memset(seen, 0, sizeof(seen));
		for (uint32_t tick = 0; tick < 256u; tick++) {
			const RcUint2 j = rcStrideJitter(tick, stride);
			EXPECT_LT(j.x, stride);
			EXPECT_LT(j.y, stride);
			if (j.x < 8 && j.y < 8)
				seen[j.y][j.x] = true;
		}
		uint32_t covered = 0;
		for (uint32_t y = 0; y < stride; y++)
			for (uint32_t x = 0; x < stride; x++)
				covered += seen[y][x];
		EXPECT_EQ(covered, stride * stride);
	}
}

static void env_brdf_is_bounded_and_fresnel_like(void)
{
	const float alphas[] = { 0.0f, 0.05f, 0.3f, 1.0f }, nvs[] = { 0.0f, 0.1f, 0.5f, 1.0f };
	const float f0s[] = { 0.0f, 0.04f, 1.0f };
	for (size_t a = 0; a < COUNT(alphas); a++)
	for (size_t n = 0; n < COUNT(nvs); n++)
	for (size_t f = 0; f < COUNT(f0s); f++) {
		const float v = rcEnvBrdf(f0s[f], nvs[n], alphas[a]);
		EXPECT_GE(v, 0.0f);
		EXPECT_LE(v, 1.0f);
	}
	/* Smooth dielectric: ~F0 head-on, rising toward 1 at grazing incidence. */
	EXPECT_NEAR(rcEnvBrdf(0.04f, 1.0f, 0.0f), 0.04f, 0.02f);
	EXPECT_GT(rcEnvBrdf(0.04f, 0.0f, 0.0f), 0.9f);
	/* A perfect mirror reflects everything at every angle. */
	EXPECT_NEAR(rcEnvBrdf(1.0f, 0.7f, 0.0f), 1.0f, 0.05f);
	/* Rough surfaces lose the grazing peak. */
	EXPECT_LT(rcEnvBrdf(0.04f, 0.0f, 1.0f), rcEnvBrdf(0.04f, 0.0f, 0.0f));
	/* RcCompose applies it per channel through the scale and bias. */
	const RcFloat2 sb = rcEnvBrdfScaleBias(0.5f, 0.3f);
	EXPECT_NEAR(rcEnvBrdf(0.04f, 0.5f, 0.3f), 0.04f * sb.x + sb.y, 1e-5f);
}

static void specular_cascade_follows_roughness(void)
{
	uint32_t prev = rcSpecularCascade(0.0f, kRcMaxCascades);
	EXPECT_EQ(prev, 1u); /* capped: coarser cascades span walls */
	for (int i = 0; i <= 100; i++) {
		const uint32_t c = rcSpecularCascade(i * 0.01f, kRcMaxCascades);
		EXPECT_LE(c, prev); /* rougher never picks a finer angular cascade */
		prev = c;
	}
	EXPECT_EQ(rcSpecularCascade(1.0f, kRcMaxCascades), 0u);
	EXPECT_EQ(rcSpecularCascade(0.0f, 2u), 1u); /* clamped to the last cascade */
	EXPECT_EQ(rcSpecularCascade(0.0f, 1u), 0u);
}

static void voxel_cache_freshness(void)
{
	/* Too few samples: always reshade, however recent. */
	EXPECT_FALSE(rcVoxelFresh(kRcVoxelMinCount - 1u, 0u, 0u));
	EXPECT_TRUE(rcVoxelFresh(kRcVoxelMinCount, 0u, 0u));
	/* Every entry refreshes within [kRcVoxelRefresh, 2 * kRcVoxelRefresh) frames,
	 * staggered by entry so a filled region does not reshade all at once. */
	for (uint32_t entry = 0; entry < 16u; entry++) {
		EXPECT_TRUE(rcVoxelFresh(kRcVoxelMaxCount, kRcVoxelRefresh - 1u, entry));
		EXPECT_FALSE(rcVoxelFresh(kRcVoxelMaxCount, 2u * kRcVoxelRefresh, entry));
	}
	EXPECT_NE(rcVoxelFresh(kRcVoxelMaxCount, kRcVoxelRefresh, 0u),
	          rcVoxelFresh(kRcVoxelMaxCount, kRcVoxelRefresh, kRcVoxelRefresh - 1u));
	/* Entry index arithmetic masks with kRcVoxelEntries - 1. */
	EXPECT_EQ(kRcVoxelEntries & (kRcVoxelEntries - 1u), 0u);
	EXPECT_EQ(kRcVoxelRefresh & (kRcVoxelRefresh - 1u), 0u);
	/* rc.c dispatches rcVoxelAge in groups of 128. */
	EXPECT_EQ(kRcVoxelEntries % 128u, 0u);
}

static void disk_samples_stay_on_the_emitter(void)
{
	double sx = 0.0, sy = 0.0, inner = 0.0;
	const int n = 64;
	for (int j = 0; j < n; j++)
	for (int i = 0; i < n; i++) {
		const RcFloat2 d = rcDiskSample((i + 0.5f) / n, (j + 0.5f) / n);
		const float r2 = d.x * d.x + d.y * d.y;
		EXPECT_LE(r2, 1.0f + 1e-5f);
		sx += d.x;
		sy += d.y;
		inner += r2 < 0.25f; /* inside radius 1/2: a quarter of the area */
	}
	EXPECT_NEAR(sx / (n * n), 0.0, 1e-3);
	EXPECT_NEAR(sy / (n * n), 0.0, 1e-3);
	EXPECT_NEAR(inner / (n * n), 0.25, 0.02); /* area preserving */
}

static void reservoir_pick_is_proportional_to_weight(void)
{
	const float weights[4] = { 1.0f, 3.0f, 0.0f, 6.0f };
	int hits[4] = { 0 };
	const int trials = 20000;
	for (int t = 0; t < trials; t++) {
		float u = (t + 0.5f) / trials, sum = 0.0f;
		int chosen = -1;
		for (int i = 0; i < 4; i++) {
			sum += weights[i];
			if (rcReservoirTake(sum, u, weights[i]))
				chosen = i;
			u = rcReservoirNext(sum, u, weights[i]);
		}
		EXPECT_GE(chosen, 0);
		if (chosen >= 0)
			hits[chosen]++;
	}
	EXPECT_EQ(hits[2], 0);
	for (int i = 0; i < 4; i++)
		EXPECT_NEAR(hits[i] / (float)trials, weights[i] / 10.0f, 0.01f);
}

static void lod_band_only_blends_near_the_next_level(void)
{
	EXPECT_EQ(rcLodBlend(2.0f).x, 2.0f);
	EXPECT_EQ(rcLodBlend(2.0f).y, 0.0f);
	EXPECT_EQ(rcLodBlend(2.5f).y, 0.0f);
	EXPECT_EQ(rcLodBlend(2.75f).y, 0.0f);
	EXPECT_NEAR(rcLodBlend(2.875f).y, 0.5f, 1e-5f);
	EXPECT_NEAR(rcLodBlend(2.9999f).y, 1.0f, 1e-3f);
	EXPECT_EQ(rcLodBlend(-1.0f).x, 0.0f);
	EXPECT_EQ(rcLodBlend(7.0f).x, 7.0f);
	EXPECT_EQ(rcLodBlend(7.0f).y, 0.0f);
	/* Continuous across the boundary: the weight of level 3 just below 3.0
	 * matches level 3 alone just above it. */
	for (int i = 0; i < 690; i++) {
		const float level = i * 0.01f;
		RcFloat2 a = rcLodBlend(level), b = rcLodBlend(level + 0.001f);
		EXPECT_LT(fabsf((b.x + b.y) - (a.x + a.y)), 0.02f);
	}
}

static void three_tap_kernel_is_normalized(void)
{
	float sum = 0.0f;
	for (int y = -1; y <= 1; y++)
		for (int x = -1; x <= 1; x++)
			sum += rcAtrousTap3(x) * rcAtrousTap3(y);
	EXPECT_NEAR(sum, 1.0f, 1e-6f);
	EXPECT_EQ(rcAtrousTap3(2), 0.0f);
}

static void probe_history_converges_to_cascade_cap(void)
{
	EXPECT_NEAR(rcMergeCap(0), kRcMergeCap, 1e-5f);
	EXPECT_NEAR(rcMergeCap(1), kRcMergeCapMax, 1e-5f); /* side 8: 4x cells */
	EXPECT_NEAR(rcMergeCap(4), kRcMergeCapMax, 1e-5f);
	/* Steady rays: quality saturates at the cap, never above. */
	float q = 0.0f;
	for (int f = 0; f < 400; f++)
		q = rcMergeHistory(q, rcMergeCap(0)) + 2.0f;
	EXPECT_LE(q, rcMergeCap(0) + 2.0f + 1e-4f);
	EXPECT_GE(q, rcMergeCap(0));
	/* A sparse cell (one ray every 4th frame) keeps ~1/(1-decay)/4 samples. */
	q = 0.0f;
	for (int f = 0; f < 2000; f++)
		q = rcMergeHistory(q, rcMergeCap(0)) + ((f & 3) == 0 ? 1.0f : 0.0f);
	EXPECT_GT(q, 6.0f);
}

static void probe_history_resets_on_light_change_only(void)
{
	EXPECT_TRUE(rcMergeChanged(1.0f, 7.0f, 4.0f, 30.0f));   /* light on */
	EXPECT_FALSE(rcMergeChanged(1.0f, 5.0f, 4.0f, 30.0f));  /* noise near a bright light */
	EXPECT_TRUE(rcMergeChanged(1.0f, 0.1f, 4.0f, 30.0f));   /* light off */
	EXPECT_FALSE(rcMergeChanged(1.0f, 2.0f, 4.0f, 30.0f));  /* noise */
	EXPECT_FALSE(rcMergeChanged(1.0f, 9.0f, 1.0f, 30.0f));  /* one ray */
	EXPECT_FALSE(rcMergeChanged(1.0f, 9.0f, 4.0f, 2.0f));   /* thin history */
	EXPECT_FALSE(rcMergeChanged(0.0f, 0.03f, 4.0f, 30.0f)); /* dim floor */

	EXPECT_FALSE(rcMergeChanged(1.0f, 9.0f, 2.0f, 30.0f));  /* two rays disagree */
	EXPECT_FALSE(rcMergeChanged(1.0f, 9.0f, 4.0f, 6.0f));   /* unsettled history */
	EXPECT_FALSE(rcMergeChanged(0.0f, 0.15f, 4.0f, 30.0f)); /* under the floor */
	EXPECT_TRUE(rcMergeChanged(0.0f, 1.0f, 4.0f, 30.0f));   /* light switched on */
	/* A trip keeps half the history (never less than this frame's rays). */
	EXPECT_NEAR(rcMergeChangedHistory(30.0f, 4.0f), 15.0f, 1e-6f);
	EXPECT_NEAR(rcMergeChangedHistory(6.0f, 4.0f), 4.0f, 1e-6f);
}

static void probe_quality_encoding_fits_pack_range(void)
{
	/* rcPack clamps channels at 16. */
	EXPECT_LE(rcEncodeQuality(kRcMergeCapMax), 16.0f);
	EXPECT_NEAR(rcDecodeQuality(rcEncodeQuality(37.0f)), 37.0f, 1e-4f);
	EXPECT_NEAR(rcQualityWeight(rcEncodeQuality(0.5f)), 0.5f, 1e-5f);
	EXPECT_NEAR(rcQualityWeight(rcEncodeQuality(20.0f)), 1.0f, 1e-5f);
	EXPECT_NEAR(rcQualityWeight(0.0f), 0.0f, 1e-6f);
}

static void probe_lifetime_outlives_jitter_cycle(void)
{
	/* A probe reached by one sub-pixel of its stride cell is revisited about
	 * every stride^2 frames; it must not expire in between. */
	for (uint32_t stride = 2u; stride <= 7u; stride++)
		EXPECT_GE(rcLifetime(stride), 2u * stride * stride);
	EXPECT_LE(rcLifetime(16u), 240u);
	/* Full weight until the last quarter, then fading to 0 at expiry. */
	const float life = (float)rcLifetime(4u);
	EXPECT_NEAR(rcAgeWeight(0.0f, life), 1.0f, 1e-6f);
	EXPECT_NEAR(rcAgeWeight(0.75f * life, life), 1.0f, 1e-5f);
	EXPECT_LT(rcAgeWeight(0.9f * life, life), 1.0f);
	EXPECT_NEAR(rcAgeWeight(life, life), 0.0f, 1e-6f);
}

static void settled_probes_trace_half_with_hysteresis(void)
{
	const float cap = rcMergeCap(0u);
	/* Unseen and settling probes keep the whole budget. */
	EXPECT_EQ(rcAdaptiveBudget(16u, 0u), 16u);
	EXPECT_EQ(rcAdaptiveBudget(16u, kRcProbeSettling), 16u);
	EXPECT_EQ(rcAdaptiveBudget(16u, kRcProbeSettled), 8u);
	EXPECT_EQ(rcAdaptiveBudget(16u, kRcProbeSettled | kRcProbeChanged), 8u);
	EXPECT_EQ(rcAdaptiveBudget(3u, kRcProbeSettled), 2u);
	EXPECT_EQ(rcAdaptiveBudget(1u, kRcProbeSettled), 1u);

	EXPECT_EQ(rcProbeClass(0u, 0.0f, cap, true), kRcProbeSettling);
	EXPECT_EQ(rcProbeClass(kRcProbeSettling, 0.8f * cap, cap, false), kRcProbeSettled);
	/* Between the thresholds a probe keeps its class. */
	EXPECT_EQ(rcProbeClass(kRcProbeSettling, 0.5f * cap, cap, false), kRcProbeSettling);
	EXPECT_EQ(rcProbeClass(kRcProbeSettled, 0.5f * cap, cap, false), kRcProbeSettled);
	EXPECT_EQ(rcProbeClass(0u, 0.5f * cap, cap, false), kRcProbeSettling);
	EXPECT_EQ(rcProbeClass(kRcProbeSettled, 0.2f * cap, cap, false), kRcProbeSettling);
	/* A new slot or a light change returns it to the full budget at once. */
	EXPECT_EQ(rcProbeClass(kRcProbeSettled, cap, cap, true), kRcProbeSettling);
	/* The class never reads as "no irradiance" (0) and never keeps the flag. */
	const uint32_t previous[] = { 0u, 1u, 2u, 5u, 6u };
	const float qualities[] = { 0.0f, 0.5f * cap, cap };
	for (size_t p = 0; p < COUNT(previous); p++)
	for (size_t q = 0; q < COUNT(qualities); q++) {
		const uint32_t k = rcProbeClass(previous[p], qualities[q], cap, false);
		EXPECT_TRUE(k == kRcProbeSettling || k == kRcProbeSettled);
	}
}

/* The checkerboarded frame: two fields side by side, each with its own
 * half-resolution blocks (RcFilter.cs.slang). */
static float noise(uint32_t *state)
{
	*state = *state * 1664525u + 1013904223u;
	return (float)(*state >> 8) / 16777216.0f;
}

/* Lambert's formula, its fit and the point shortcut against a brute-force sum
 * over the triangle, for triangles near and far, above and across the horizon. */
static void polygon_light_matches_a_brute_force_sum(void)
{
	uint32_t rng = 1;
	const RcFloat3 n = { 0, 0, 1 };
	int crossing = 0, points = 0;
	for (int run = 0; run < 400; run++) {
		const float reach = run % 2 ? 1.0f : 6.0f; /* near, or small for its distance */
		RcFloat3 middle = { (noise(&rng) - 0.5f) * 2 * reach, (noise(&rng) - 0.5f) * 2 * reach, (noise(&rng) * 0.9f + 0.1f) * reach };
		RcFloat3 v[3];
		for (int i = 0; i < 3; i++) {
			v[i].x = middle.x + (noise(&rng) - 0.5f) * 1.5f;
			v[i].y = middle.y + (noise(&rng) - 0.5f) * 1.5f;
			v[i].z = middle.z + (noise(&rng) - 0.5f) * 1.5f;
		}
		const RcFloat3 e = { v[1].x - v[0].x, v[1].y - v[0].y, v[1].z - v[0].z };
		const RcFloat3 f = { v[2].x - v[0].x, v[2].y - v[0].y, v[2].z - v[0].z };
		const double cx = (double)e.y * f.z - (double)e.z * f.y, cy = (double)e.z * f.x - (double)e.x * f.z, cz = (double)e.x * f.y - (double)e.y * f.x;
		const double plane = fabs(cx * v[0].x + cy * v[0].y + cz * v[0].z);
		const double area = sqrt(cx * cx + cy * cy + cz * cz);
		if (plane < 0.15 * area)
			continue; /* the surface is all but in the light: the sum does not converge */
		double sum = 0;
		const int steps = 300;
		for (int i = 0; i < steps; i++)
		for (int j = 0; j < steps; j++) {
			double a = (i + 0.5) / steps, b = (j + 0.5) / steps;
			if (a + b > 1) { a = 1 - a; b = 1 - b; }
			const double x = v[0].x + a * e.x + b * f.x, y = v[0].y + a * e.y + b * f.y, z = v[0].z + a * e.z + b * f.z;
			if (z <= 0)
				continue;
			const double d2 = x * x + y * y + z * z;
			sum += plane / (d2 * sqrt(d2)) * z / sqrt(d2);
		}
		sum *= 0.5 / (steps * (double)steps);
		const RcPolygonShape s = rcPolygonShape(v[0], v[1], v[2], n);
		const RcPolygonShape turned = rcPolygonShape(v[0], v[2], v[1], n);
		EXPECT_NEAR(s.cosine, sum, 0.04 * sum + 0.002);
		EXPECT_NEAR(s.cosine, turned.cosine, 1e-4 + 1e-3 * sum);
		EXPECT_LE(s.cosine, s.size * 1.001f + 1e-6f);
		EXPECT_NEAR(rcDot3(s.direction, s.direction), 1.0f, 1e-3f);
		crossing += (v[0].z > 0) != (v[1].z > 0) || (v[1].z > 0) != (v[2].z > 0);
		points += reach > 1.0f;
	}
	EXPECT_GT(crossing, 20);
	EXPECT_GT(points, 100);
	const RcFloat3 below[3] = { { 0, 0, -1 }, { 1, 0, -1 }, { 0, 1, -2 } };
	EXPECT_EQ(rcPolygonShape(below[0], below[1], below[2], n).cosine, 0.0f);
}

static void direct_word_round_trips(void)
{
	const uint32_t word = rcDirectPack(4095u, 17u, kRcDirectSunValid | 5u);
	EXPECT_EQ(rcDirectId(word, 0), 4095u);
	EXPECT_EQ(rcDirectId(word, 1), 17u);
	EXPECT_EQ(rcDirectBit(word, 0), 1.0f);
	EXPECT_EQ(rcDirectBit(word, 1), 0.0f);
	EXPECT_EQ(rcDirectBit(word, 2), 1.0f);
	EXPECT_TRUE(rcDirectBits(word) & kRcDirectSunValid);
	EXPECT_FALSE(rcDirectBits(word) & kRcDirectRestValid);
	EXPECT_EQ(rcDirectSlot(word, 17u), 1u);
	EXPECT_EQ(rcDirectSlot(word, 18u), kRcDirectLights);
	/* An empty slot matches nothing, not even another empty slot. */
	const uint32_t empty = rcDirectPack(kRcDirectNone, 99999u, 0u);
	EXPECT_EQ(rcDirectId(empty, 1), kRcDirectNone);
	EXPECT_EQ(rcDirectSlot(empty, kRcDirectNone), kRcDirectLights);
	/* The last dynamic light's id (RcLights.h) still fits. */
	EXPECT_LT(4096u + 32u, kRcDirectNone);
}

static void strong_light_hands_over_gradually(void)
{
	EXPECT_EQ(rcDirectShare(1.0f, 0.0f), 1.0f);
	EXPECT_EQ(rcDirectShare(1.0f, 1.0f), 0.0f);
	EXPECT_NEAR(rcDirectShare(1.5f, 1.0f), 0.5f, 1e-6f);
	EXPECT_EQ(rcDirectShare(3.0f, 1.0f), 1.0f);
}

/* The far lights' estimate: every n-th light, scaled by n, from each start in
 * turn, picked by weight, averages to the lights' exact shadowed sum. */
static void sampled_lights_average_to_their_sum(void)
{
	enum { LIGHTS = 37, STRIDE = 5, RUNS = 200000 };
	float weight[LIGHTS];
	int lit[LIGHTS];
	uint32_t rng = 7;
	double exact = 0, sum = 0;
	for (int i = 0; i < LIGHTS; i++) {
		weight[i] = noise(&rng);
		lit[i] = noise(&rng) < 0.6f;
		exact += weight[i] * lit[i];
	}
	for (int run = 0; run < RUNS; run++) {
		float total = 0, u = noise(&rng);
		int held = -1;
		for (int i = run % STRIDE; i < LIGHTS; i += STRIDE) {
			const float w = weight[i] * STRIDE;
			total += w;
			if (rcReservoirTake(total, u, w))
				held = i;
			u = rcReservoirNext(total, u, w);
		}
		sum += held >= 0 && lit[held] ? total : 0;
	}
	EXPECT_NEAR(sum / RUNS, exact, 0.01 * exact);
}

static void half_resolution_blocks_cover_both_fields(void)
{
	for (uint32_t field = 1; field <= 1921; field += 7) {
		EXPECT_EQ(rcHalfWidth(field), 2u * rcHalfFieldWidth(field));
		EXPECT_GE(2u * rcHalfFieldWidth(field), field);
		EXPECT_LT(2u * (rcHalfFieldWidth(field) - 1u), field);
	}
	EXPECT_EQ(rcHalfHeight(1080u), 540u);
	EXPECT_EQ(rcHalfHeight(1081u), 541u);
	EXPECT_EQ(sizeof(RcConstants), (size_t)112);
}

int main(void)
{
	spatial_key_preserves_signed_coordinates_and_lod();
	probe_partitions_are_contiguous_and_bounded();
	packed_fluence_cannot_overflow();
	merge_occludes_far_radiance();
	filter_rejects_silhouettes();
	history_rejects_disocclusion_and_lighting_changes();
	split_hit_belongs_to_one_interval();
	representative_request_round_trips();
	stride_fits_request_index_field();
	stride_jitter_covers_the_cell();
	env_brdf_is_bounded_and_fresnel_like();
	specular_cascade_follows_roughness();
	voxel_cache_freshness();
	disk_samples_stay_on_the_emitter();
	reservoir_pick_is_proportional_to_weight();
	lod_band_only_blends_near_the_next_level();
	three_tap_kernel_is_normalized();
	probe_history_converges_to_cascade_cap();
	probe_history_resets_on_light_change_only();
	probe_quality_encoding_fits_pack_range();
	probe_lifetime_outlives_jitter_cycle();
	settled_probes_trace_half_with_hysteresis();
	half_resolution_blocks_cover_both_fields();
	polygon_light_matches_a_brute_force_sum();
	direct_word_round_trips();
	strong_light_hands_over_gradually();
	sampled_lights_average_to_their_sum();
	if (failures) {
		printf("rc_types: %d check(s) failed\n", failures);
		return 1;
	}
	printf("rc_types: ok\n");
	return 0;
}
