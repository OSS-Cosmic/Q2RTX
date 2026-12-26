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

/* A port of Soma's tests/graphics/temporal_upscaler_policy.cpp: render-extent
 * ownership, the provider failure latch and the history-reset contract of
 * ri_upscaler_policy.c, driven by a stub provider. No device. */

#include "ri_upscaler_policy.h"

#include "ri_upscale_test.h"

#include <string.h>

static const struct RIUpscalerExtent kNoExtent = { 0, 0 };

static bool same_extent(struct RIUpscalerExtent left, struct RIUpscalerExtent right)
{
	return left.width == right.width && left.height == right.height;
}

/* A test double for a provider. It does not go through ri_upscaler.h because
 * that interface takes RI command and texture handles, which would pull the
 * device headers into this dependency-free test. */
struct StubUpscaler {
	bool supports;
	bool prepareSucceeds;
	bool resolveSucceeds;
	struct RIUpscalerExtent recommended;
	uint32_t phaseCount;
	uint32_t prepareCalls;
	uint32_t resolveCalls;
};

static struct StubUpscaler stub_upscaler(void)
{
	struct StubUpscaler stub;
	memset(&stub, 0, sizeof(stub));
	stub.supports = true;
	stub.prepareSucceeds = true;
	stub.resolveSucceeds = true;
	stub.recommended = (struct RIUpscalerExtent){ 1280, 720 };
	stub.phaseCount = 8;
	return stub;
}

static bool stub_prepare_context(struct StubUpscaler *stub)
{
	++stub->prepareCalls;
	return stub->prepareSucceeds;
}

static bool stub_record_resolve(struct StubUpscaler *stub)
{
	++stub->resolveCalls;
	return stub->resolveSucceeds;
}

struct DrivenViewport {
	struct RIRenderExtentState extent;
	struct RIProviderFailureState failure;
	bool providerPrepared;
	struct RIUpscalerSettings preparedSettings;
	struct RIUpscalerExtent preparedRenderExtent;
	struct RIUpscalerExtent preparedDisplayExtent;
	uint32_t jitterPhaseCount;
};

static struct DrivenViewport driven_viewport(void)
{
	struct DrivenViewport viewport;
	memset(&viewport, 0, sizeof(viewport));
	return viewport;
}

struct PrepareResult {
	bool attempted;
	bool prepared;
	bool historyReset;
};

static struct PrepareResult fail_preparation(struct DrivenViewport *viewport,
                                             const struct RIProviderFailureKey *key)
{
	ri_upscaler_latch_failure(&viewport->failure, key);
	viewport->providerPrepared = false;
	const struct RIRenderExtentDecision released =
	    ri_upscaler_release_provider_render_extent(&viewport->extent);
	viewport->extent = released.state;
	bool reset = released.historyReset;
	struct RIHistoryResetTriggers failureReset;
	memset(&failureReset, 0, sizeof(failureReset));
	failureReset.providerFailure = true;
	reset = reset || ri_upscaler_history_reset_required(&failureReset);
	return (struct PrepareResult){ true, false, reset };
}

static struct PrepareResult prepare(struct DrivenViewport *viewport, struct StubUpscaler *adapter,
                                    struct RIUpscalerSettings settings,
                                    struct RIUpscalerExtent displayExtent)
{
	const struct RIProviderFailureKey key = { settings.provider, settings.quality, displayExtent };
	if (viewport->failure.latched &&
	    !ri_upscaler_failure_key_matches(&viewport->failure.key, &key)) {
		ri_upscaler_clear_failure(&viewport->failure);
	}

	if (settings.provider == RI_UPSCALER_PROVIDER_OFF ||
	    ri_upscaler_failure_suppressed(&viewport->failure, &key)) {
		viewport->providerPrepared = false;
		const struct RIRenderExtentDecision released =
		    ri_upscaler_release_provider_render_extent(&viewport->extent);
		viewport->extent = released.state;
		return (struct PrepareResult){ false, false, released.historyReset };
	}

	if (!adapter->supports)
		return fail_preparation(viewport, &key);

	const struct RIUpscalerExtent renderExtent =
	    settings.quality == RI_UPSCALER_QUALITY_NATIVE_AA ? displayExtent : adapter->recommended;
	if (!ri_upscaler_negotiated_extent_valid(renderExtent, displayExtent, settings.quality))
		return fail_preparation(viewport, &key);

	if (!stub_prepare_context(adapter))
		return fail_preparation(viewport, &key);

	const bool hadPreparedProvider = viewport->providerPrepared;
	const struct RIUpscalerSettings previousSettings = viewport->preparedSettings;
	const struct RIUpscalerExtent previousDisplayExtent = viewport->preparedDisplayExtent;
	const bool settingChanged =
	    hadPreparedProvider && (previousSettings.provider != settings.provider ||
	                            previousSettings.quality != settings.quality ||
	                            !same_extent(previousDisplayExtent, displayExtent));
	ri_upscaler_clear_failure(&viewport->failure);
	viewport->providerPrepared = true;
	viewport->preparedSettings = settings;
	viewport->preparedRenderExtent = renderExtent;
	viewport->preparedDisplayExtent = displayExtent;
	viewport->jitterPhaseCount = adapter->phaseCount;
	const struct RIRenderExtentDecision claimed =
	    ri_upscaler_claim_provider_render_extent(&viewport->extent, renderExtent);
	viewport->extent = claimed.state;
	bool reset = claimed.historyReset;

	if (settingChanged) {
		struct RIHistoryResetTriggers triggers;
		memset(&triggers, 0, sizeof(triggers));
		triggers.providerChanged = previousSettings.provider != settings.provider;
		triggers.qualityChanged = previousSettings.quality != settings.quality;
		triggers.outputExtentChanged = !same_extent(previousDisplayExtent, displayExtent);
		reset = reset || ri_upscaler_history_reset_required(&triggers);
	}
	return (struct PrepareResult){ true, true, reset };
}

static struct RIRenderExtentDecision resolve(struct DrivenViewport *viewport, float devRenderScale,
                                             struct RIUpscalerExtent displayExtent)
{
	const struct RIRenderExtentResolution input = { viewport->providerPrepared,
		                                            viewport->preparedRenderExtent, devRenderScale,
		                                            displayExtent, viewport->extent };
	const struct RIRenderExtentDecision decision = ri_upscaler_resolve_render_extent(&input);
	viewport->extent = decision.state;
	return decision;
}

static void extent_validation(void)
{
	const struct RIUpscalerExtent display = { 1920, 1080 };
	EXPECT_TRUE_MSG(ri_upscaler_negotiated_extent_valid((struct RIUpscalerExtent){ 1280, 720 },
	                                                    display, RI_UPSCALER_QUALITY_QUALITY),
	                "valid negotiated extent");
	EXPECT_TRUE_MSG(!ri_upscaler_negotiated_extent_valid((struct RIUpscalerExtent){ 0, 720 },
	                                                     display, RI_UPSCALER_QUALITY_QUALITY),
	                "zero width is rejected");
	EXPECT_TRUE_MSG(!ri_upscaler_negotiated_extent_valid((struct RIUpscalerExtent){ 1921, 1080 },
	                                                     display, RI_UPSCALER_QUALITY_QUALITY),
	                "extent larger than display is rejected");
	EXPECT_TRUE_MSG(!ri_upscaler_negotiated_extent_valid((struct RIUpscalerExtent){ 1280, 720 },
	                                                     display, RI_UPSCALER_QUALITY_NATIVE_AA),
	                "NativeAA must use display extent");
	EXPECT_TRUE_MSG(ri_upscaler_negotiated_extent_valid(display, display,
	                                                    RI_UPSCALER_QUALITY_NATIVE_AA),
	                "NativeAA at display extent is valid");
}

static float mip_bias(uint32_t width, uint32_t height, struct RIUpscalerExtent display,
                      bool providerPrepared)
{
	return ri_upscaler_material_mip_bias((struct RIUpscalerExtent){ width, height }, display,
	                                     providerPrepared);
}

static void material_mip_bias(void)
{
	const struct RIUpscalerExtent display = { 2560, 1440 };
	const struct RIUpscalerExtent qualityRender = { 1706, 960 };
	EXPECT_NEAR_MSG(mip_bias(1280, 720, display, false), 0.0f, 0.0f,
	                "development render-scale half extent has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(1920, 1080, display, false), 0.0f, 0.0f,
	                "development render-scale three-quarter extent has no material mip bias");
	/* Literal expectation, not a restatement of the implementation:
	 * log2(1920 / 2560) - 1 = -1.4150375. */
	EXPECT_NEAR_MSG(mip_bias(1920, 1080, display, true), -1.41504f, 1e-4f,
	                "provider at the same extent as the development override is biased");
	EXPECT_NEAR_MSG(ri_upscaler_material_mip_bias(display, display, true), 0.0f, 0.0f,
	                "NativeAA at display extent has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(3840, 2160, display, true), 0.0f, 0.0f,
	                "larger-than-display extent has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(0, 720, display, true), 0.0f, 0.0f,
	                "zero render width has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(1280, 0, display, true), 0.0f, 0.0f,
	                "zero render height has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(1280, 720, (struct RIUpscalerExtent){ 0, 1440 }, true), 0.0f, 0.0f,
	                "zero display width has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(1280, 720, (struct RIUpscalerExtent){ 2560, 0 }, true), 0.0f, 0.0f,
	                "zero display height has no material mip bias");
	EXPECT_NEAR_MSG(mip_bias(1280, 720, display, true), -2.0f, 0.0f,
	                "half-width render extent has minus-two mip bias");
	/* Literal expectation, not a restatement of the implementation:
	 * log2(1706 / 2560) - 1 = -1.5855262. */
	EXPECT_NEAR_MSG(ri_upscaler_material_mip_bias(qualityRender, display, true), -1.58553f, 1e-4f,
	                "quality render extent has two-thirds mip bias");
}

static void preparation_and_steady_state(void)
{
	const struct RIUpscalerExtent display = { 1920, 1080 };
	const struct RIUpscalerSettings settings = { RI_UPSCALER_PROVIDER_METALFX,
		                                         RI_UPSCALER_QUALITY_QUALITY };
	struct StubUpscaler adapter = stub_upscaler();
	struct DrivenViewport viewport = driven_viewport();

	const struct PrepareResult first = prepare(&viewport, &adapter, settings, display);
	ASSERT_TRUE_MSG(first.attempted && first.prepared && first.historyReset,
	                "first provider preparation claims and resets");
	EXPECT_TRUE_MSG(viewport.extent.owner == RI_RENDER_EXTENT_OWNER_PROVIDER &&
	                    same_extent(viewport.extent.extent, adapter.recommended),
	                "prepared provider owns negotiated extent");
	EXPECT_TRUE_MSG(viewport.jitterPhaseCount == adapter.phaseCount,
	                "prepared provider supplies jitter phase count");

	const struct RIRenderExtentDecision resolved = resolve(&viewport, 0.5f, display);
	EXPECT_TRUE_MSG(resolved.state.owner == RI_RENDER_EXTENT_OWNER_PROVIDER &&
	                    resolved.devRenderScaleIgnored,
	                "provider wins over development scale");
	EXPECT_TRUE_MSG(!resolved.historyReset, "unchanged provider claim does not reset history");

	const uint32_t prepareCalls = adapter.prepareCalls;
	const struct PrepareResult steady = prepare(&viewport, &adapter, settings, display);
	const struct RIRenderExtentDecision steadyResolution = resolve(&viewport, 0.5f, display);
	const bool resolveOutput = stub_record_resolve(&adapter);
	EXPECT_TRUE_MSG(steady.attempted && steady.prepared,
	                "steady provider preparation remains successful");
	EXPECT_TRUE_MSG(adapter.prepareCalls == prepareCalls + 1,
	                "steady adapter call is isolated per frame");
	EXPECT_TRUE_MSG(!steadyResolution.historyReset, "repeated unchanged claim keeps history");
	EXPECT_TRUE_MSG(resolveOutput && adapter.resolveCalls == 1, "stub resolve success is consumed");
	/* Soma queries the stub's GetJitterPhaseCount(preparedRenderExtent,
	 * display) here; the stub ignores its arguments. */
	EXPECT_TRUE_MSG(adapter.phaseCount == viewport.jitterPhaseCount,
	                "stub phase query uses prepared extents");
}

static void preparation_failure_and_retry_key(void)
{
	const struct RIUpscalerExtent display = { 1920, 1080 };
	struct RIUpscalerSettings settings = { RI_UPSCALER_PROVIDER_METALFX, RI_UPSCALER_QUALITY_QUALITY };
	struct StubUpscaler adapter = stub_upscaler();
	struct DrivenViewport viewport = driven_viewport();

	const struct PrepareResult initial = prepare(&viewport, &adapter, settings, display);
	ASSERT_TRUE_MSG(initial.attempted && initial.prepared,
	                "preparation-failure setup starts prepared");
	adapter.prepareSucceeds = false;
	const struct PrepareResult failed = prepare(&viewport, &adapter, settings, display);
	const uint32_t callsAfterFailure = adapter.prepareCalls;
	const struct PrepareResult suppressed = prepare(&viewport, &adapter, settings, display);
	EXPECT_TRUE_MSG(failed.attempted && !failed.prepared && failed.historyReset,
	                "preparation failure resets history");
	EXPECT_TRUE_MSG(viewport.extent.owner == RI_RENDER_EXTENT_OWNER_NATIVE &&
	                    same_extent(viewport.extent.extent, kNoExtent),
	                "failed preparation releases stale provider claim");
	const struct RIProviderFailureKey latchedKey = { settings.provider, settings.quality, display };
	EXPECT_TRUE_MSG(ri_upscaler_failure_suppressed(&viewport.failure, &latchedKey),
	                "failure key is latched");
	EXPECT_TRUE_MSG(!suppressed.attempted && adapter.prepareCalls == callsAfterFailure,
	                "unchanged failure key suppresses retry");

	adapter.prepareSucceeds = true;
	settings.quality = RI_UPSCALER_QUALITY_BALANCED;
	const struct PrepareResult qualityChanged = prepare(&viewport, &adapter, settings, display);
	EXPECT_TRUE_MSG(qualityChanged.attempted && qualityChanged.prepared &&
	                    qualityChanged.historyReset,
	                "quality change retries and resets");

	adapter.prepareSucceeds = false;
	const struct PrepareResult failedAgain = prepare(&viewport, &adapter, settings, display);
	EXPECT_TRUE_MSG(failedAgain.attempted && !failedAgain.prepared,
	                "changed-quality failure is independently latched");

	adapter.prepareSucceeds = true;
	/* The policy compares keys only, so any other value stands for a second provider. */
	settings.provider = RI_UPSCALER_PROVIDER_COUNT;
	const struct PrepareResult providerChanged = prepare(&viewport, &adapter, settings, display);
	EXPECT_TRUE_MSG(providerChanged.attempted && providerChanged.prepared &&
	                    providerChanged.historyReset,
	                "provider change retries and resets");

	adapter.prepareSucceeds = false;
	const struct PrepareResult failedAtNewProvider =
	    prepare(&viewport, &adapter, settings, display);
	adapter.prepareSucceeds = true;
	const struct RIUpscalerExtent resizedDisplay = { 2560, 1440 };
	const struct PrepareResult displayChanged =
	    prepare(&viewport, &adapter, settings, resizedDisplay);
	EXPECT_TRUE_MSG(failedAtNewProvider.attempted && !failedAtNewProvider.prepared,
	                "new provider failure is latched");
	EXPECT_TRUE_MSG(displayChanged.attempted && displayChanged.prepared &&
	                    displayChanged.historyReset,
	                "display extent change retries and resets");
}

static void resolve_failure_and_ownership_transitions(void)
{
	const struct RIUpscalerExtent display = { 1920, 1080 };
	const struct RIUpscalerSettings settings = { RI_UPSCALER_PROVIDER_METALFX,
		                                         RI_UPSCALER_QUALITY_QUALITY };
	struct StubUpscaler adapter = stub_upscaler();
	struct DrivenViewport viewport = driven_viewport();
	ASSERT_TRUE_MSG(prepare(&viewport, &adapter, settings, display).prepared,
	                "resolve-failure setup prepares");

	adapter.resolveSucceeds = false;
	const bool failedResolve = stub_record_resolve(&adapter);
	const struct RIRenderExtentDecision consumed =
	    ri_upscaler_consume_provider_failure(&viewport.extent);
	viewport.extent = consumed.state;
	viewport.providerPrepared = false;
	const struct RIRenderExtentDecision overrideDecision = resolve(&viewport, 0.5f, display);
	EXPECT_TRUE_MSG(!failedResolve && adapter.resolveCalls == 1, "stub resolve failure is observed");
	EXPECT_TRUE_MSG(consumed.state.owner == RI_RENDER_EXTENT_OWNER_NATIVE &&
	                    same_extent(consumed.state.extent, kNoExtent) && consumed.historyReset,
	                "resolve failure clears ownership to native with reset");
	EXPECT_TRUE_MSG(overrideDecision.state.owner == RI_RENDER_EXTENT_OWNER_DEV_RENDER_SCALE &&
	                    same_extent(overrideDecision.state.extent,
	                                (struct RIUpscalerExtent){ 960, 540 }),
	                "development scale reclaims after resolve failure");
	EXPECT_TRUE_MSG(overrideDecision.historyReset,
	                "same-evaluation override carries the temporal reset");

	struct DrivenViewport nativeAaViewport = driven_viewport();
	adapter.resolveSucceeds = true;
	const struct RIUpscalerSettings nativeAa = { RI_UPSCALER_PROVIDER_METALFX,
		                                         RI_UPSCALER_QUALITY_NATIVE_AA };
	ASSERT_TRUE_MSG(prepare(&nativeAaViewport, &adapter, nativeAa, display).prepared,
	                "NativeAA preparation succeeds");
	const struct RIRenderExtentDecision nativeAaDecision =
	    resolve(&nativeAaViewport, 0.5f, display);
	EXPECT_TRUE_MSG(nativeAaDecision.state.owner == RI_RENDER_EXTENT_OWNER_PROVIDER &&
	                    same_extent(nativeAaDecision.state.extent, display),
	                "NativeAA provider owns display extent");
	EXPECT_TRUE_MSG(nativeAaDecision.devRenderScaleIgnored,
	                "NativeAA still wins over development scale");

	const struct RIUpscalerSettings off = { RI_UPSCALER_PROVIDER_OFF, RI_UPSCALER_QUALITY_QUALITY };
	const struct PrepareResult released = prepare(&nativeAaViewport, &adapter, off, display);
	const bool releasedToNative = nativeAaViewport.extent.owner == RI_RENDER_EXTENT_OWNER_NATIVE &&
	                              same_extent(nativeAaViewport.extent.extent, kNoExtent);
	const struct RIRenderExtentDecision offDecision = resolve(&nativeAaViewport, 0.5f, display);
	EXPECT_TRUE_MSG(!released.attempted && !released.prepared && releasedToNative,
	                "Off teardown restores native sentinel");
	EXPECT_TRUE_MSG(offDecision.state.owner == RI_RENDER_EXTENT_OWNER_DEV_RENDER_SCALE,
	                "development scale takes over after provider release");
}

static void history_reset_triggers(void)
{
	struct RIHistoryResetTriggers triggers;
	memset(&triggers, 0, sizeof(triggers));
	EXPECT_TRUE_MSG(!ri_upscaler_history_reset_required(&triggers), "ordinary frame keeps history");
	struct RIHistoryResetTriggers firstFrame;
	memset(&firstFrame, 0, sizeof(firstFrame));
	firstFrame.firstFrame = true;
	EXPECT_TRUE_MSG(ri_upscaler_history_reset_required(&firstFrame), "first frame resets history");

	bool *resetCauses[] = { &triggers.inputExtentChanged,   &triggers.outputExtentChanged,
		                    &triggers.providerChanged,      &triggers.qualityChanged,
		                    &triggers.worldReplaced,        &triggers.cameraReplaced,
		                    &triggers.missedRenderedFrames, &triggers.cameraCut,
		                    &triggers.providerFailure };
	const char *names[] = { "input extent change resets history",
		                    "output extent change resets history",
		                    "provider change resets history",
		                    "quality change resets history",
		                    "world replacement resets history",
		                    "camera replacement resets history",
		                    "missed rendered frames reset history",
		                    "camera cut resets history",
		                    "provider failure resets history" };
	for (uint32_t i = 0; i < sizeof(resetCauses) / sizeof(resetCauses[0]); ++i) {
		*resetCauses[i] = true;
		EXPECT_TRUE_MSG(ri_upscaler_history_reset_required(&triggers), names[i]);
		*resetCauses[i] = false;
	}
	triggers.ordinaryCameraMovement = true;
	EXPECT_TRUE_MSG(!ri_upscaler_history_reset_required(&triggers),
	                "ordinary camera movement does not reset history");
	triggers.ordinaryCameraMovement = false;
	triggers.haltonSampleChanged = true;
	EXPECT_TRUE_MSG(!ri_upscaler_history_reset_required(&triggers),
	                "changing Halton sample does not reset history");
}

static void independent_viewports(void)
{
	const struct RIUpscalerExtent display = { 1920, 1080 };
	const struct RIUpscalerSettings settings = { RI_UPSCALER_PROVIDER_METALFX,
		                                         RI_UPSCALER_QUALITY_QUALITY };
	struct StubUpscaler firstAdapter = stub_upscaler();
	struct StubUpscaler secondAdapter = stub_upscaler();
	struct DrivenViewport first = driven_viewport();
	struct DrivenViewport second = driven_viewport();
	firstAdapter.prepareSucceeds = false;

	const struct PrepareResult firstFailure = prepare(&first, &firstAdapter, settings, display);
	const struct PrepareResult secondSuccess = prepare(&second, &secondAdapter, settings, display);
	EXPECT_TRUE_MSG(firstFailure.attempted && !firstFailure.prepared,
	                "first viewport failure is isolated");
	EXPECT_TRUE_MSG(secondSuccess.prepared &&
	                    second.extent.owner == RI_RENDER_EXTENT_OWNER_PROVIDER,
	                "second viewport retains provider ownership");

	const uint32_t firstCalls = firstAdapter.prepareCalls;
	struct RIUpscalerSettings secondSettings = settings;
	secondSettings.quality = RI_UPSCALER_QUALITY_PERFORMANCE;
	const struct PrepareResult secondChanged =
	    prepare(&second, &secondAdapter, secondSettings, display);
	const struct PrepareResult firstStillSuppressed =
	    prepare(&first, &firstAdapter, settings, display);
	EXPECT_TRUE_MSG(secondChanged.attempted && secondChanged.prepared &&
	                    secondChanged.historyReset,
	                "second viewport settings change resets independently");
	EXPECT_TRUE_MSG(!firstStillSuppressed.attempted && firstAdapter.prepareCalls == firstCalls,
	                "first viewport failure latch is unaffected");
}

int main(void)
{
	RUN(extent_validation);
	RUN(material_mip_bias);
	RUN(preparation_and_steady_state);
	RUN(preparation_failure_and_retry_key);
	RUN(resolve_failure_and_ownership_transitions);
	RUN(history_reset_triggers);
	RUN(independent_viewports);
	return test_summary("ri_upscaler_policy");
}
