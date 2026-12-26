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

/* A port of Soma's tests/graphics/temporal_camera.cpp: the jitter, projection
 * and history bookkeeping of ri_temporal_camera.c. No device. */

#include "ri_temporal_camera.h"

#include "ri_upscale_test.h"

#include <string.h>

static bool near_eps(float a, float b, float epsilon)
{
	return fabsf(a - b) <= epsilon;
}

static bool near(float a, float b)
{
	return near_eps(a, b, 2.0e-5f);
}

static bool near_matrix_eps(const float a[16], const float b[16], float epsilon)
{
	for (int i = 0; i < 16; ++i) {
		if (!near_eps(a[i], b[i], epsilon))
			return false;
	}
	return true;
}

static bool near_matrix(const float a[16], const float b[16])
{
	return near_matrix_eps(a, b, 3.0e-4f);
}

static void identity(float matrix[16])
{
	for (int i = 0; i < 16; ++i)
		matrix[i] = 0.0f;
	matrix[0] = 1.0f;
	matrix[5] = 1.0f;
	matrix[10] = 1.0f;
	matrix[15] = 1.0f;
}

static void perspective(float matrix[16])
{
	for (int i = 0; i < 16; ++i)
		matrix[i] = 0.0f;
	const float f = 1.0f / tanf(0.5f * 1.0471975512f);
	const float aspect = 16.0f / 9.0f;
	const float nearPlane = 0.1f;
	const float farPlane = 100.0f;
	matrix[0] = f / aspect;
	matrix[5] = f;
	matrix[10] = (farPlane + nearPlane) / (nearPlane - farPlane);
	matrix[11] = -1.0f;
	matrix[14] = (2.0f * farPlane * nearPlane) / (nearPlane - farPlane);
}

static void multiply(const float a[16], const float b[16], float out[16])
{
	for (int col = 0; col < 4; ++col) {
		for (int row = 0; row < 4; ++row) {
			out[col * 4 + row] = 0.0f;
			for (int k = 0; k < 4; ++k)
				out[col * 4 + row] += a[k * 4 + row] * b[col * 4 + k];
		}
	}
}

static void transform(const float matrix[16], const float point[4], float out[4])
{
	for (int row = 0; row < 4; ++row) {
		out[row] = matrix[row] * point[0] + matrix[4 + row] * point[1] +
		           matrix[8 + row] * point[2] + matrix[12 + row] * point[3];
	}
}

static void clip_to_uv(const float clip[4], float uv[2])
{
	const float inverseW = 1.0f / clip[3];
	const float ndcX = clip[0] * inverseW;
	const float ndcY = clip[1] * inverseW;
	uv[0] = 0.5f * (ndcX + 1.0f);
	uv[1] = 0.5f * (1.0f - ndcY);
}

static void project_with_view(const float projection[16], const float view[16],
                              const float point[4], float uv[2])
{
	float viewPoint[4];
	float clip[4];
	transform(view, point, viewPoint);
	transform(projection, viewPoint, clip);
	clip_to_uv(clip, uv);
}

static void point_at_uv(const float projection[16], float uvX, float uvY, float z, float point[4])
{
	const float w = -z;
	const float ndcX = 2.0f * uvX - 1.0f;
	const float ndcY = 1.0f - 2.0f * uvY;
	point[0] = ndcX * w / projection[0];
	point[1] = ndcY * w / projection[5];
	point[2] = z;
	point[3] = 1.0f;
}

static struct RITemporalFrameDesc make_desc(const float view[16], const float projection[16],
                                            uint32_t width, uint32_t height, float jitterX,
                                            float jitterY)
{
	struct RITemporalFrameDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.viewMat = view;
	desc.unjitteredProjMat = projection;
	desc.renderWidth = width;
	desc.renderHeight = height;
	desc.jitterPixels[0] = jitterX;
	desc.jitterPixels[1] = jitterY;
	return desc;
}

static struct RITemporalFrameSnapshot begin(struct RITemporalViewportState *state,
                                            struct RITemporalFrameDesc desc)
{
	return ri_temporal_begin_frame(state, &desc);
}

static bool identity_product(const float matrix[16], const float inverse[16])
{
	float product[16];
	float ident[16];
	multiply(matrix, inverse, product);
	identity(ident);
	return near_matrix_eps(product, ident, 5.0e-4f);
}

static void zero_jitter_and_inverse(void)
{
	float projection[16];
	float view[16];
	perspective(projection);
	identity(view);
	const float zeroUV[2] = { 0.0f, 0.0f };
	float copied[16];
	ri_temporal_apply_jitter_to_projection(projection, zeroUV, copied);
	ASSERT_TRUE_MSG(memcmp(projection, copied, sizeof(copied)) == 0,
	                "zero jitter is bit-identical");

	float inverse[16];
	ASSERT_TRUE_MSG(ri_temporal_invert_matrix4x4(projection, inverse),
	                "unjittered projection is invertible");
	ASSERT_TRUE_MSG(identity_product(projection, inverse), "unjittered projection inverse");

	const float nonzeroJitterUV[2] = { 0.37f / 1920.0f, -0.29f / 1080.0f };
	float jitteredProjection[16];
	float jitteredInverse[16];
	ri_temporal_apply_jitter_to_projection(projection, nonzeroJitterUV, jitteredProjection);
	ASSERT_TRUE_MSG(ri_temporal_invert_matrix4x4(jitteredProjection, jitteredInverse),
	                "jittered projection is invertible");
	ASSERT_TRUE_MSG(identity_product(jitteredProjection, jitteredInverse),
	                "jittered projection inverse");

	struct RITemporalViewportState state;
	ri_temporal_viewport_state_reset(&state);
	const struct RITemporalFrameDesc desc = make_desc(view, projection, 1920, 1080, 0.0f, 0.0f);
	const struct RITemporalFrameSnapshot snapshot = ri_temporal_begin_frame(&state, &desc);
	ASSERT_TRUE_MSG(memcmp(snapshot.projMat, projection, sizeof(snapshot.projMat)) == 0,
	                "zero-jitter snapshot projection");
	ASSERT_TRUE_MSG(identity_product(snapshot.projMat, snapshot.invProjMat),
	                "jittered snapshot inverse");
}

static void raster_and_pinhole(void)
{
	float projection[16];
	perspective(projection);
	const float sampleLocations[5][2] = { { 0.5f, 0.5f }, { 0.02f, 0.02f }, { 0.98f, 0.02f },
		                                  { 0.02f, 0.98f }, { 0.98f, 0.98f } };
	const struct RITemporalJitter jitters[] = { { 0.41f, 0.0f }, { -0.41f, 0.0f },
		                                        { 0.0f, 0.43f }, { 0.0f, -0.43f },
		                                        { 0.37f, -0.31f }, { -0.37f, 0.31f } };
	float inverse[16];
	ASSERT_TRUE_MSG(ri_temporal_invert_matrix4x4(projection, inverse),
	                "pinhole projection inverse");
	for (size_t j = 0; j < sizeof(jitters) / sizeof(jitters[0]); ++j) {
		const struct RITemporalJitter jitter = jitters[j];
		const float jitterUV[2] = { jitter.x / 1920.0f, jitter.y / 1080.0f };
		float jitteredProjection[16];
		ri_temporal_apply_jitter_to_projection(projection, jitterUV, jitteredProjection);
		for (int location = 0; location < 5; ++location) {
			float world[4];
			point_at_uv(projection, sampleLocations[location][0], sampleLocations[location][1],
			            -2.0f, world);
			float unjitteredClip[4];
			float jitteredClip[4];
			transform(projection, world, unjitteredClip);
			transform(jitteredProjection, world, jitteredClip);
			float unjitteredUV[2];
			float rasterUV[2];
			clip_to_uv(unjitteredClip, unjitteredUV);
			clip_to_uv(jitteredClip, rasterUV);
			ASSERT_TRUE_MSG(near_eps(rasterUV[0], unjitteredUV[0] - jitterUV[0], 2.0e-5f) &&
			                    near_eps(rasterUV[1], unjitteredUV[1] - jitterUV[1], 2.0e-5f),
			                "flipped raster agrees with pinhole sample");
			/* Add the sample offset back before unjittered pinhole reconstruction. */
			const float sampleUV[2] = { rasterUV[0] + jitterUV[0], rasterUV[1] + jitterUV[1] };
			float reconstructedClip[4] = { 2.0f * sampleUV[0] - 1.0f, 1.0f - 2.0f * sampleUV[1],
				                           unjitteredClip[2] / unjitteredClip[3], 1.0f };
			float reconstructed[4];
			transform(inverse, reconstructedClip, reconstructed);
			const float inverseW = 1.0f / reconstructed[3];
			ASSERT_TRUE_MSG(near_eps(reconstructed[0] * inverseW, world[0], 4.0e-5f) &&
			                    near_eps(reconstructed[1] * inverseW, world[1], 4.0e-5f) &&
			                    near_eps(reconstructed[2] * inverseW, world[2], 4.0e-5f),
			                "pinhole reconstruction lands on world point");
		}
	}
}

static void history_lookup(void)
{
	float projection[16];
	float view[16];
	perspective(projection);
	identity(view);
	struct RITemporalViewportState state;
	ri_temporal_viewport_state_reset(&state);
	const struct RITemporalFrameDesc first = make_desc(view, projection, 1920, 1080, 0.35f, -0.27f);
	const struct RITemporalFrameDesc second = make_desc(view, projection, 1920, 1080, -0.31f, 0.22f);
	const struct RITemporalFrameSnapshot firstSnapshot = ri_temporal_begin_frame(&state, &first);
	const struct RITemporalFrameSnapshot secondSnapshot = ri_temporal_begin_frame(&state, &second);
	const float world[4] = { 0.4f, -0.25f, -3.0f, 1.0f };
	float firstClip[4], secondClip[4];
	transform(firstSnapshot.projMat, world, firstClip);
	transform(secondSnapshot.projMat, world, secondClip);
	float firstPixelUV[2], currentPixelUV[2];
	clip_to_uv(firstClip, firstPixelUV);
	clip_to_uv(secondClip, currentPixelUV);
	float previousUnjitteredClip[4], currentUnjitteredClip[4];
	transform(firstSnapshot.unjitteredProjMat, world, previousUnjitteredClip);
	transform(secondSnapshot.unjitteredProjMat, world, currentUnjitteredClip);
	float previousUV[2], currentUV[2];
	clip_to_uv(previousUnjitteredClip, previousUV);
	clip_to_uv(currentUnjitteredClip, currentUV);
	const float velocity[2] = { currentUV[0] - previousUV[0], currentUV[1] - previousUV[1] };
	const float historyUV[2] = {
		currentPixelUV[0] - velocity[0] + secondSnapshot.jitterUV[0] - secondSnapshot.prevJitterUV[0],
		currentPixelUV[1] - velocity[1] + secondSnapshot.jitterUV[1] - secondSnapshot.prevJitterUV[1]
	};
	ASSERT_TRUE_MSG(firstSnapshot.historyReset && !secondSnapshot.historyReset,
	                "jitter alternation does not reset history");
	ASSERT_TRUE_MSG(near(firstSnapshot.prevJitterPixels[0], first.jitterPixels[0]) &&
	                    near(firstSnapshot.prevJitterPixels[1], first.jitterPixels[1]),
	                "history stores previous jitter");
	ASSERT_TRUE_MSG(near_eps(historyUV[0], firstPixelUV[0], 3.0e-5f) &&
	                    near_eps(historyUV[1], firstPixelUV[1], 3.0e-5f),
	                "history lookup recovers previous raster pixel");
}

static void projection_discontinuity(void)
{
	float projection[16];
	float view[16];
	perspective(projection);
	identity(view);
	float changedProjection[16];
	memcpy(changedProjection, projection, sizeof(changedProjection));
	changedProjection[0] *= 1.15f;
	changedProjection[5] *= 1.15f;
	float movedView[16];
	memcpy(movedView, view, sizeof(movedView));
	movedView[12] = -0.2f;
	movedView[13] = 0.1f;
	struct RITemporalViewportState state;
	ri_temporal_viewport_state_reset(&state);
	const struct RITemporalFrameSnapshot first =
	    begin(&state, make_desc(view, projection, 1920, 1080, 0.0f, 0.0f));
	const struct RITemporalFrameSnapshot projectionChange =
	    begin(&state, make_desc(movedView, changedProjection, 1920, 1080, 0.0f, 0.0f));
	const float world[4] = { 0.4f, -0.25f, -3.0f, 1.0f };
	float previousUV[2], currentUV[2];
	project_with_view(projectionChange.prevUnjitteredProjMat, projectionChange.prevViewMat, world,
	                  previousUV);
	project_with_view(projectionChange.unjitteredProjMat, projectionChange.viewMat, world,
	                  currentUV);
	const float velocity[2] = { currentUV[0] - previousUV[0], currentUV[1] - previousUV[1] };
	ASSERT_TRUE_MSG(!projectionChange.historyReset, "projection change does not reset history");
	ASSERT_TRUE_MSG(projectionChange.projectionDiscontinuity,
	                "projection change reports discontinuity");
	ASSERT_TRUE_MSG(near_matrix(projectionChange.prevViewMat, first.viewMat),
	                "projection change keeps true previous view");
	ASSERT_TRUE_MSG(near_matrix(projectionChange.prevUnjitteredProjMat, first.unjitteredProjMat),
	                "projection change keeps true previous projection");
	ASSERT_TRUE_MSG(!near(velocity[0], 0.0f) || !near(velocity[1], 0.0f),
	                "projection change retains camera velocity");
	const struct RITemporalFrameSnapshot jitterChange =
	    begin(&state, make_desc(movedView, changedProjection, 1920, 1080, 0.31f, -0.23f));
	ASSERT_TRUE_MSG(!jitterChange.historyReset, "jitter-only change does not reset history");
	ASSERT_TRUE_MSG(!jitterChange.projectionDiscontinuity,
	                "jitter-only change has no projection discontinuity");
	ASSERT_TRUE_MSG(near_matrix(jitterChange.prevViewMat, projectionChange.viewMat) &&
	                    near_matrix(jitterChange.prevUnjitteredProjMat,
	                                projectionChange.unjitteredProjMat),
	                "jitter-only change keeps previous camera");
}

static void moving_camera_jitter_independence(void)
{
	float projection[16];
	perspective(projection);
	float previousView[16], currentView[16];
	identity(previousView);
	identity(currentView);
	currentView[12] = -0.2f;
	currentView[13] = 0.1f;
	struct RITemporalViewportState stateA, stateB;
	ri_temporal_viewport_state_reset(&stateA);
	ri_temporal_viewport_state_reset(&stateB);
	begin(&stateA, make_desc(previousView, projection, 1920, 1080, 0.4f, -0.3f));
	begin(&stateB, make_desc(previousView, projection, 1920, 1080, -0.4f, 0.3f));
	const struct RITemporalFrameSnapshot a =
	    begin(&stateA, make_desc(currentView, projection, 1920, 1080, -0.2f, 0.25f));
	const struct RITemporalFrameSnapshot b =
	    begin(&stateB, make_desc(currentView, projection, 1920, 1080, 0.2f, -0.25f));
	const float world[4] = { -0.3f, 0.2f, -3.0f, 1.0f };
	float aPreviousUV[2], aCurrentUV[2], bPreviousUV[2], bCurrentUV[2];
	project_with_view(a.prevUnjitteredProjMat, a.prevViewMat, world, aPreviousUV);
	project_with_view(a.unjitteredProjMat, a.viewMat, world, aCurrentUV);
	project_with_view(b.prevUnjitteredProjMat, b.prevViewMat, world, bPreviousUV);
	project_with_view(b.unjitteredProjMat, b.viewMat, world, bCurrentUV);
	const float velocityA[2] = { aCurrentUV[0] - aPreviousUV[0], aCurrentUV[1] - aPreviousUV[1] };
	const float velocityB[2] = { bCurrentUV[0] - bPreviousUV[0], bCurrentUV[1] - bPreviousUV[1] };
	ASSERT_TRUE_MSG(near_eps(velocityA[0], velocityB[0], 2.0e-6f) &&
	                    near_eps(velocityA[1], velocityB[1], 2.0e-6f),
	                "moving-camera velocity ignores jitter");
	ASSERT_TRUE_MSG(!near(velocityA[0], 0.0f) || !near(velocityA[1], 0.0f),
	                "moving-camera case is non-stationary");
}

static void independent_states(void)
{
	float projection[16];
	float view[16];
	perspective(projection);
	identity(view);
	struct RITemporalViewportState first, second;
	ri_temporal_viewport_state_reset(&first);
	ri_temporal_viewport_state_reset(&second);
	const struct RITemporalFrameDesc initial = make_desc(view, projection, 640, 360, 0.0f, 0.0f);
	const struct RITemporalFrameSnapshot firstInitial = ri_temporal_begin_frame(&first, &initial);
	const struct RITemporalFrameSnapshot secondInitial = ri_temporal_begin_frame(&second, &initial);
	ASSERT_TRUE_MSG(firstInitial.historyReset && secondInitial.historyReset,
	                "both states reset on first frame");
	ASSERT_TRUE_MSG(firstInitial.sequenceIndex == 0 && secondInitial.sequenceIndex == 0,
	                "both states begin at sequence zero");
	const uint32_t skippedSequence = second.sequenceIndex;
	const struct RITemporalFrameSnapshot firstJitter =
	    begin(&first, make_desc(view, projection, 640, 360, 0.45f, -0.45f));
	ASSERT_TRUE_MSG(!firstJitter.historyReset && firstJitter.sequenceIndex == 1,
	                "jitter change alone does not reset");
	ASSERT_TRUE_MSG(second.sequenceIndex == skippedSequence, "skipped viewport does not advance");
	ASSERT_TRUE_MSG(ri_temporal_pending_jitter(&second, 8).x ==
	                    ri_temporal_halton_jitter(skippedSequence, 8).x,
	                "pending jitter has no side effects");
	const struct RITemporalFrameSnapshot extentReset =
	    begin(&first, make_desc(view, projection, 800, 360, 0.0f, 0.0f));
	struct RITemporalFrameDesc forcedDesc = make_desc(view, projection, 640, 360, 0.1f, 0.1f);
	forcedDesc.forceHistoryReset = true;
	const struct RITemporalFrameSnapshot forcedReset = ri_temporal_begin_frame(&second, &forcedDesc);
	ASSERT_TRUE_MSG(extentReset.historyReset, "render extent change resets history");
	ASSERT_TRUE_MSG(forcedReset.historyReset, "forced reset sets history reset");
	ASSERT_TRUE_MSG(first.sequenceIndex == 3 && second.sequenceIndex == 2,
	                "state sequence indices advance independently");
}

int main(void)
{
	RUN(zero_jitter_and_inverse);
	RUN(raster_and_pinhole);
	RUN(history_lookup);
	RUN(projection_discontinuity);
	RUN(moving_camera_jitter_independence);
	RUN(independent_states);
	return test_summary("ri_temporal_camera");
}
