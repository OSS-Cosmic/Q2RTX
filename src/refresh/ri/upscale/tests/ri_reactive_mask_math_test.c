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

/* A port of Soma's tests/graphics/temporal_reactive_mask.cpp: the reference
 * reactive / composition mask arithmetic of ri_reactive_mask_math.c. No
 * device.
 *
 * Soma's default-constructed TemporalReactiveMaskParams is
 * ri_reactive_mask_base_params() here, and its default `params` argument is
 * a NULL pointer. */

#include "ri_reactive_mask_math.h"

#include "ri_upscale_test.h"

#include <stddef.h>

/* Soma's kSceneRadianceUnit (soma/slang/Constants.h): the exposure its
 * standard renderer divides unlit colour by. Only used as a sample exposure. */
static const float kSceneRadianceUnit = 2.5f;

static bool is_finite_unit(float value)
{
	return isfinite(value) && value >= 0.0f && value <= 1.0f;
}

static void check_identical_image(const float color[3], const char *name)
{
	const struct RIReactiveMaskSample sample = ri_reactive_mask_evaluate(color, color, NULL);
	/* Identical images must be exactly unchanged, including black where a
	 * naive relative metric would divide zero by zero. */
	EXPECT_EQ_MSG(sample.reactive, 0.0f, name);
	EXPECT_EQ_MSG(sample.composition, 0.0f, name);
}

static void check_uv(uint32_t x, uint32_t y, struct RIUpscalerExtent extent, const float jitter[2],
                     const float expected[2], const char *name)
{
	float actual[2] = { 0.0f, 0.0f };
	ri_reactive_mask_unjittered_sample_uv(x, y, extent, jitter, actual);
	EXPECT_NEAR_MSG(actual[0], expected[0], 2.0e-5f, name);
	EXPECT_NEAR_MSG(actual[1], expected[1], 2.0e-5f, name);
}

static void standard_halo_preserves_detail_protection(void)
{
	const struct RIReactiveMaskParams params =
	    ri_reactive_mask_default_params(RI_UPSCALER_PROVIDER_METALFX, true, kSceneRadianceUnit);
	const float darkWall[3] = { 0.001f, 0.001f, 0.001f };
	const float faintHalo[3] = { 0.003f, 0.002f, 0.001f };
	const struct RIReactiveMaskSample sample =
	    ri_reactive_mask_evaluate(darkWall, faintHalo, &params);
	const struct RIReactiveMaskSample previous =
	    ri_reactive_mask_evaluate(darkWall, faintHalo, NULL);
	EXPECT_GT(sample.reactive, 0.0f);
	EXPECT_LT(sample.reactive, previous.reactive);
	EXPECT_GT(previous.composition, 0.0f);
	EXPECT_EQ(sample.composition, 0.0f);
	const struct RIReactiveMaskSample unchanged =
	    ri_reactive_mask_evaluate(darkWall, darkWall, &params);
	EXPECT_EQ(unchanged.reactive, 0.0f);
	EXPECT_EQ(unchanged.composition, 0.0f);
}

static void standard_flame_remains_reactive(void)
{
	const struct RIReactiveMaskParams params =
	    ri_reactive_mask_default_params(RI_UPSCALER_PROVIDER_METALFX, true, kSceneRadianceUnit);
	const float black[3] = { 0.0f, 0.0f, 0.0f };
	const float flame[3] = { 2.0f, 1.0f, 0.1f };
	const struct RIReactiveMaskSample sample = ri_reactive_mask_evaluate(black, flame, &params);
	EXPECT_GT(sample.reactive, 0.49f);
	EXPECT_LE(sample.reactive, 0.5f);
	EXPECT_EQ(sample.composition, 0.0f);
}

static void standard_exposure_scaling(void)
{
	/* Scaling the color buffers and exposure together must preserve the mask. */
	const float exposures[] = { 1.0f, kSceneRadianceUnit, 10.0f };
	const float opaque[3] = { 0.01f, 0.02f, 0.03f };
	const float finalColor[3] = { 0.04f, 0.03f, 0.03f };
	const struct RIReactiveMaskParams referenceParams =
	    ri_reactive_mask_default_params(RI_UPSCALER_PROVIDER_METALFX, true, 1.0f);
	const struct RIReactiveMaskSample reference =
	    ri_reactive_mask_evaluate(opaque, finalColor, &referenceParams);
	for (size_t i = 0; i < sizeof(exposures) / sizeof(exposures[0]); ++i) {
		const float exposure = exposures[i];
		float scaledOpaque[3], scaledFinal[3];
		for (int channel = 0; channel < 3; ++channel) {
			scaledOpaque[channel] = opaque[channel] / exposure;
			scaledFinal[channel] = finalColor[channel] / exposure;
		}
		const struct RIReactiveMaskParams params =
		    ri_reactive_mask_default_params(RI_UPSCALER_PROVIDER_METALFX, true, exposure);
		const struct RIReactiveMaskSample sample =
		    ri_reactive_mask_evaluate(scaledOpaque, scaledFinal, &params);
		EXPECT_NEAR(sample.reactive, reference.reactive, 1.0e-6f);
		EXPECT_EQ(sample.composition, 0.0f);
	}
}

static void other_providers_and_renderers_keep_defaults(void)
{
	const enum RIUpscalerProvider_e providers[] = { RI_UPSCALER_PROVIDER_OFF,
		                                            RI_UPSCALER_PROVIDER_METALFX };
	const struct RIReactiveMaskParams defaults = ri_reactive_mask_base_params();
	for (size_t i = 0; i < sizeof(providers) / sizeof(providers[0]); ++i) {
		const enum RIUpscalerProvider_e provider = providers[i];
		for (int standard = 0; standard <= 1; ++standard) {
			if (standard && provider == RI_UPSCALER_PROVIDER_METALFX)
				continue;
			const struct RIReactiveMaskParams params =
			    ri_reactive_mask_default_params(provider, standard != 0, kSceneRadianceUnit);
			EXPECT_EQ(params.luminanceFloor, defaults.luminanceFloor);
			EXPECT_EQ(params.reactiveScale, defaults.reactiveScale);
			EXPECT_EQ(params.compositionScale, defaults.compositionScale);
			EXPECT_EQ(params.compositionKnee, defaults.compositionKnee);
			EXPECT_EQ(params.changeEpsilon, defaults.changeEpsilon);
		}
	}
}

static void invalid_policy_exposure_has_finite_floor(void)
{
	/* The last entry is the smallest positive subnormal float. */
	const float exposures[] = { 0.0f, -1.0f, NAN, INFINITY, 0x1p-149f };
	for (size_t i = 0; i < sizeof(exposures) / sizeof(exposures[0]); ++i) {
		const struct RIReactiveMaskParams params =
		    ri_reactive_mask_default_params(RI_UPSCALER_PROVIDER_METALFX, true, exposures[i]);
		EXPECT_EQ(params.luminanceFloor, 0.05f);
	}
}

static void identical_images(void)
{
	const float midGrey[3] = { 0.5f, 0.5f, 0.5f };
	const float veryBright[3] = { 1.0e4f, 1.0e4f, 1.0e4f };
	const float black[3] = { 0.0f, 0.0f, 0.0f };
	check_identical_image(midGrey, "identical mid-grey images are zero");
	check_identical_image(veryBright, "identical very bright images are zero");
	check_identical_image(black, "identical black images are exactly zero");
}

static void additive_change(void)
{
	const float black[3] = { 0.0f, 0.0f, 0.0f };
	const float additive[3] = { 2.0f, 0.0f, 0.0f };
	const struct RIReactiveMaskSample sample = ri_reactive_mask_evaluate(black, additive, NULL);
	/* Additive emission over black must remain strongly reactive without
	 * producing an invalid ratio or an out-of-range mask. */
	EXPECT_GT_MSG(sample.reactive, 0.9f, "black plus bright additive color is strongly reactive");
	EXPECT_TRUE_MSG(is_finite_unit(sample.reactive),
	                "additive reactive output is finite and in [0,1]");
	EXPECT_TRUE_MSG(is_finite_unit(sample.composition),
	                "additive composition output is finite and in [0,1]");
}

static void multiplicative_tint(void)
{
	const float black[3] = { 0.0f, 0.0f, 0.0f };
	const float additive[3] = { 2.0f, 0.0f, 0.0f };
	const float additiveReactive = ri_reactive_mask_evaluate(black, additive, NULL).reactive;
	const float opaque[3] = { 1.0f, 1.0f, 1.0f };
	const float tinted[3] = { 1.0f, 0.5f, 0.5f };
	const struct RIReactiveMaskSample sample = ri_reactive_mask_evaluate(opaque, tinted, NULL);
	/* A tint is a real color change, but is less reactive than the additive
	 * emission above; a luminance-only threshold would also lose this signal. */
	EXPECT_GT_MSG(sample.reactive, 0.0f, "multiplicative tint responds below additive response");
	EXPECT_LT_MSG(sample.reactive, additiveReactive,
	              "multiplicative tint responds below additive response");
	EXPECT_TRUE_MSG(is_finite_unit(sample.reactive),
	                "multiplicative tint reactive output is finite and in [0,1]");
	EXPECT_TRUE_MSG(is_finite_unit(sample.composition),
	                "multiplicative tint composition output is finite and in [0,1]");
}

static void equal_luminance_chromatic_change(void)
{
	const float opaque[3] = { 1.0f, 1.0f, 1.0f };
	const float chromatic[3] = { 1.2f, 1.0f, 0.8f };
	const struct RIReactiveMaskSample sample = ri_reactive_mask_evaluate(opaque, chromatic, NULL);
	/* The channel sum, and therefore simple equal-weight luminance, is equal;
	 * this L1 color metric must still respond to the chromatic change. */
	EXPECT_GT_MSG(sample.reactive, 0.0f, "equal-luminance chromatic change is reactive");
	EXPECT_TRUE_MSG(is_finite_unit(sample.reactive),
	                "chromatic reactive output is finite and in [0,1]");
	EXPECT_TRUE_MSG(is_finite_unit(sample.composition),
	                "chromatic composition output is finite and in [0,1]");
}

static void bright_hdr_values(void)
{
	const float opaque[3] = { 1.0e4f, 1.0e4f, 1.0e4f };
	const float changed[3] = { 1.5e4f, 1.5e4f, 1.5e4f };
	const struct RIReactiveMaskSample changedSample =
	    ri_reactive_mask_evaluate(opaque, changed, NULL);
	const struct RIReactiveMaskSample unchangedSample =
	    ri_reactive_mask_evaluate(opaque, opaque, NULL);
	/* HDR values must not overflow the intermediate ratio or escape mask range. */
	EXPECT_TRUE_MSG(is_finite_unit(changedSample.reactive),
	                "bright HDR change reactive stays finite and in [0,1]");
	EXPECT_TRUE_MSG(is_finite_unit(changedSample.composition),
	                "bright HDR change composition stays finite and in [0,1]");
	EXPECT_TRUE_MSG(is_finite_unit(unchangedSample.reactive),
	                "bright HDR identity reactive stays finite and in [0,1]");
	EXPECT_TRUE_MSG(is_finite_unit(unchangedSample.composition),
	                "bright HDR identity composition stays finite and in [0,1]");
}

static void non_finite_inputs(void)
{
	const float nan = NAN;
	const float infinity = INFINITY;
	const float opaque[3] = { nan, 1.0f, infinity };
	const float final[3] = { 0.0f, infinity, nan };
	const struct RIReactiveMaskSample sample = ri_reactive_mask_evaluate(opaque, final, NULL);
	/* NaN and Inf components are sanitized as zero rather than reaching masks. */
	EXPECT_TRUE_MSG(is_finite_unit(sample.reactive) && is_finite_unit(sample.composition),
	                "non-finite components are sanitized to finite unit outputs");
}

static void composition_contract(void)
{
	const float black[3] = { 0.0f, 0.0f, 0.0f };
	const float additive[3] = { 2.0f, 0.0f, 0.0f };
	const struct RIReactiveMaskSample strong = ri_reactive_mask_evaluate(black, additive, NULL);
	const struct RIReactiveMaskParams params = ri_reactive_mask_base_params();
	const float unchanged[3] = { 1.0f, 1.0f, 1.0f };
	const float justBelow[3] = { 1.0f + params.changeEpsilon * 0.5f, 1.0f, 1.0f };
	const struct RIReactiveMaskSample unchangedSample =
	    ri_reactive_mask_evaluate(unchanged, unchanged, NULL);
	const struct RIReactiveMaskSample belowEpsilon =
	    ri_reactive_mask_evaluate(unchanged, justBelow, &params);
	/* Composition is deliberately conservative and independently scaled: a
	 * strong change reaches compositionScale, not full history rejection. */
	EXPECT_NEAR_MSG(strong.reactive, 1.0f, 1.0e-3f, "strong change reaches reactive one");
	EXPECT_NEAR_MSG(strong.composition, params.compositionScale, 2.0e-5f,
	                "strong change reaches compositionScale");
	EXPECT_LT_MSG(strong.composition, 1.0f, "strong change composition remains below one");
	EXPECT_EQ_MSG(unchangedSample.composition, 0.0f,
	              "unchanged pixel composition is exactly zero");

	/* The epsilon boundary suppresses composition for changes that are just
	 * below the documented threshold. */
	EXPECT_EQ_MSG(belowEpsilon.composition, 0.0f,
	              "change below changeEpsilon has zero composition");
}

static void unjittered_sample_uv(void)
{
	const float zeroJitter[2] = { 0.0f, 0.0f };
	const struct RIUpscalerExtent oneByOne = { 1, 1 };
	const float oneByOneCenter[2] = { 0.5f, 0.5f };
	check_uv(0, 0, oneByOne, zeroJitter, oneByOneCenter, "1x1 zero jitter maps to pixel center");
	const struct RIUpscalerExtent oddExtent = { 1279, 721 };
	const float oddCenter[2] = { 1278.5f / 1279.0f, 720.5f / 721.0f };
	check_uv(1278, 720, oddExtent, zeroJitter, oddCenter,
	         "odd extent zero jitter maps to pixel center");
	const uint32_t x = 17;
	const uint32_t y = 23;
	const float center[2] = { ((float)x + 0.5f) / 1279.0f, ((float)y + 0.5f) / 721.0f };
	const float positiveXNegativeY[2] = { 0.25f, -0.4f };
	const float expectedPositiveNegative[2] = { center[0] - positiveXNegativeY[0] / 1279.0f,
		                                        center[1] - positiveXNegativeY[1] / 721.0f };
	float actualPositiveNegative[2] = { 0.0f, 0.0f };
	ri_reactive_mask_unjittered_sample_uv(x, y, oddExtent, positiveXNegativeY,
	                                      actualPositiveNegative);
	/* A positive x jitter moves the sample left, while a negative y jitter
	 * moves it down; these signs protect a responsive-mask lookup. */
	EXPECT_NEAR_MSG(actualPositiveNegative[0], expectedPositiveNegative[0], 2.0e-5f,
	                "positive and negative jitter translate by negative extent");
	EXPECT_NEAR_MSG(actualPositiveNegative[1], expectedPositiveNegative[1], 2.0e-5f,
	                "positive and negative jitter translate by negative extent");
	EXPECT_LT_MSG(actualPositiveNegative[0], center[0], "positive x jitter has explicit sign");
	EXPECT_GT_MSG(actualPositiveNegative[1], center[1], "negative y jitter has explicit sign");

	const float negativeXPositiveY[2] = { -0.25f, 0.4f };
	const float expectedNegativePositive[2] = { center[0] - negativeXPositiveY[0] / 1279.0f,
		                                        center[1] - negativeXPositiveY[1] / 721.0f };
	float actualNegativePositive[2] = { 0.0f, 0.0f };
	ri_reactive_mask_unjittered_sample_uv(x, y, oddExtent, negativeXPositiveY,
	                                      actualNegativePositive);
	/* Reversing both jitter components must reverse both UV translations. */
	EXPECT_NEAR_MSG(actualNegativePositive[0], expectedNegativePositive[0], 2.0e-5f,
	                "negative and positive jitter translate by negative extent");
	EXPECT_NEAR_MSG(actualNegativePositive[1], expectedNegativePositive[1], 2.0e-5f,
	                "negative and positive jitter translate by negative extent");
	EXPECT_GT_MSG(actualNegativePositive[0], center[0], "negative x jitter has explicit sign");
	EXPECT_LT_MSG(actualNegativePositive[1], center[1], "positive y jitter has explicit sign");

	const struct RIUpscalerExtent zeroExtent = { 0, 0 };
	float zeroUV[2] = { 1.0f, 1.0f };
	ri_reactive_mask_unjittered_sample_uv(0, 0, zeroExtent, zeroJitter, zeroUV);
	/* A zero extent is a safe disabled/sentinel state and must never divide. */
	EXPECT_EQ_MSG(zeroUV[0], 0.0f, "zero extent returns zero x UV without division");
	EXPECT_EQ_MSG(zeroUV[1], 0.0f, "zero extent returns zero y UV without division");
}

int main(void)
{
	RUN(standard_halo_preserves_detail_protection);
	RUN(standard_flame_remains_reactive);
	RUN(standard_exposure_scaling);
	RUN(other_providers_and_renderers_keep_defaults);
	RUN(invalid_policy_exposure_has_finite_floor);
	RUN(identical_images);
	RUN(additive_change);
	RUN(multiplicative_tint);
	RUN(equal_luminance_chromatic_change);
	RUN(bright_hdr_values);
	RUN(non_finite_inputs);
	RUN(composition_contract);
	RUN(unjittered_sample_uv);
	return test_summary("ri_reactive_mask_math");
}
