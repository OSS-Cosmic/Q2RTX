// The cascades' result, handed to the renderer's compositing
// (shader/compositing.comp, composite_color in brdf.glsl): per pixel of the
// checkerboarded frame, direct diffuse to PT_COLOR_HF, indirect diffuse to
// PT_COLOR_LF_SH (as plain irradiance over pi: the denoiser is off in this
// mode, and compositing then reads rgb) and specular to PT_COLOR_SPEC.
import RC.RcCommon;
import RC.RcSample; // rcIndirectAndSpecular, where no half-resolution block fits
#include "RcBindings.h"
#include "RcScreen.h"
#include "RcLights.h"
#include "../../shader/constants.h"

// Direct light (RcDirect.cs.slang): visibility after the a-trous passes and
// before them (debug view 6), the lights it is for, and the sum of the others.
[[vk::binding(61, RC_SET)]] Texture2DArray<float4> gRcDirectIn;
[[vk::binding(60, RC_SET)]] Texture2DArray<float4> gRcDirectPrev;
[[vk::binding(65, RC_SET)]] Texture2DArray<uint> gRcDirectIds;
[[vk::binding(67, RC_SET)]] Texture2DArray<float4> gRcDirectRest;
// Indirect light, half resolution (RcFilter.cs.slang).
[[vk::binding(71, RC_SET)]] Texture2DArray<float4> gRcIndirectIn;

// Indirect diffuse and specular of a pixel from the half-resolution image:
// the four blocks around it, weighted by how well each one's surface matches.
bool rcUpsampleIndirect(uint2 pixel, RcSurface s, float distance, out float3 diffuse, out float3 specular)
{
    diffuse = float3(0);
    specular = float3(0);
    int half = int(rcHalfFieldWidth(gRc.fieldWidth));
    int field = int(rcFieldOf(pixel));
    int height = int(rcHalfSize().y);
    float2 at = (float2(pixel.x - uint(field) * gRc.fieldWidth, pixel.y) + 0.5f) * 0.5f - 0.5f;
    int2 base = int2(floor(at));
    float2 f = at - float2(base);
    float tolerance = rcMetres(0.02f) + distance * 0.008f;
    float total = 0;
    for (uint i = 0; i < 4; ++i)
    {
        int2 c = int2(i & 1u, i >> 1u);
        int2 q = base + c;
        if (q.x < 0 || q.x >= half || q.y < 0 || q.y >= height) continue;
        q.x += field * half;
        float4 v = gRcIndirectIn.Load(int4(q, 0, 0));
        if (v.a <= 0) continue;
        float3 n = gRcIndirectIn.Load(int4(q, 1, 0)).xyz;
        float4 spec = gRcIndirectIn.Load(int4(q, 2, 0));
        float3 p = TEX_PT_SHADING_POSITION.Load(int3(rcBlockPixel(uint2(q), uint(spec.a)), 0)).xyz;
        float2 b = lerp(1 - f, f, float2(c));
        float w = (b.x * b.y + 0.01f) * rcEdgeWeight(dot(p - s.position, s.normal), tolerance)
                * rcEdgeWeight(1 - dot(n, s.normal), 0.25f);
        if (!(w > 0)) continue;
        diffuse += w * v.rgb;
        specular += w * spec.rgb;
        total += w;
    }
    if (!(total > 1e-4f)) return false;
    diffuse /= total;
    specular /= total;
    return true;
}

[shader("compute")]
[numthreads(kRcGroupSize,kRcGroupSize,1)]
void rcCompose(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= rcFrameSize())) return;
    int3 at = int3(id.xy, 0);
    float3 directDiffuse = float3(0), directSpecular = float3(0);
    float3 indirectDiffuse = float3(0), indirectSpecular = float3(0);
    float3 debug = float3(0);

    RcSurface s = rcLoadSurface(id.xy);
    if (s.valid)
    {
        if (gRc.directEnabled != 0u)
        {
            // Not a choice between the two textures: Metal has no such value.
            int4 pixel = int4(id.xy, 0, 0);
            float4 visibility = gRc.debugView != 6u ? gRcDirectIn.Load(pixel) : gRcDirectPrev.Load(pixel);
            float4 restDiffuse = gRcDirectRest.Load(pixel), restSpecular = gRcDirectRest.Load(int4(id.xy, 1, 0));
            uint word = gRcDirectIds.Load(pixel);
            float2 share = float2(restDiffuse.a, restSpecular.a);
            RcDirectSurface lit = rcLoadDirectSurface(id.xy);
            directDiffuse = restDiffuse.rgb * visibility.w;
            directSpecular = restSpecular.rgb * visibility.w;
            RcLit light;
            for (uint k = 0; k < kRcDirectLights; ++k)
            {
                uint which = rcDirectId(word, k);
                if (which == kRcDirectNone || !rcDirectLight(lit, which, light)) continue;
                float v = lerp(visibility.w, visibility[k], share[k]);
                directDiffuse += light.diffuse * v;
                directSpecular += light.specular * v;
            }
            if (rcDirectSun(lit, light))
            {
                directDiffuse += light.diffuse * visibility.z;
                directSpecular += light.specular * visibility.z;
            }
        }
        if (gRc.indirectEnabled != 0u)
        {
            float4 base = TEX_PT_BASE_COLOR_A.Load(at);
            float2 metalRough = TEX_PT_METALLIC_A.Load(at).xy;
            float3 albedo, f0;
            get_reflectivity(base.rgb, metalRough.x, albedo, f0);
            float3 N = rcSafeNormalize(decode_normal(TEX_PT_NORMAL_A.Load(at).x), s.normal);
            float3 V = rcSafeNormalize(TEX_PT_VIEW_DIRECTION.Load(at).xyz, -N);
            float alpha = clamp(metalRough.y * metalRough.y, 0.002f, 1.0f);

            float3 radiance;
            if (gRc.debugView == 7u ||
                !rcUpsampleIndirect(id.xy, s, max(rcViewDistance(id.xy), 1e-3f), indirectDiffuse, radiance))
            {
                rcIndirectAndSpecular(s.position, s.normal, reflect(V, N), alpha, indirectDiffuse, radiance);
                indirectDiffuse /= gRc.radianceScale;
                radiance /= gRc.radianceScale;
            }
            // Radiance along the reflection vector to reflected light: the
            // split-sum environment BRDF, and the material's specular scale.
            float2 scaleBias = rcEnvBrdfScaleBias(saturate(-dot(N, V)), alpha);
            indirectSpecular = radiance * saturate(f0 * scaleBias.x + scaleBias.y) * base.a;
            if (gRc.debugView == 5u) debug = rcConfidenceView(s.position, s.normal);
        }
    }

    switch (gRc.debugView)
    {
    case 1u: case 6u: directSpecular = indirectDiffuse = indirectSpecular = float3(0); break;
    case 2u: directDiffuse = indirectDiffuse = indirectSpecular = float3(0); break;
    case 3u: case 7u: directDiffuse = directSpecular = indirectSpecular = float3(0); break;
    case 4u: directDiffuse = directSpecular = indirectDiffuse = float3(0); break;
    // Shown through the specular channel, which compositing adds unchanged.
    case 5u: directDiffuse = indirectDiffuse = indirectSpecular = float3(0); directSpecular = debug * 0.05f; break;
    default: break;
    }

    float3 diffuse = select(isfinite(directDiffuse), max(directDiffuse, 0.0f), float3(0));
    float3 indirect = select(isfinite(indirectDiffuse), max(indirectDiffuse, 0.0f), float3(0));
    float3 specular = directSpecular + indirectSpecular;
    // With the denoised frame's conventions compositing multiplies specular
    // by the base reflectivity (brdf.glsl modulate_specular): divide it out.
    if (global_ubo.flt_enable != 0 && s.valid && gRc.debugView != 5u)
    {
        float3 albedo, f0;
        get_reflectivity(TEX_PT_BASE_COLOR_A.Load(at).rgb, TEX_PT_METALLIC_A.Load(at).x, albedo, f0);
        specular /= max(float3(0.01f), f0);
    }
    specular = select(isfinite(specular), max(specular, 0.0f), float3(0));

    IMG_PT_COLOR_HF.Store(id.xy, packRGBE(diffuse * float(STORAGE_SCALE_HF)));
    IMG_PT_COLOR_SPEC.Store(id.xy, packRGBE(specular * float(STORAGE_SCALE_SPEC)));
    IMG_PT_COLOR_LF_SH.Store(id.xy, float4(min(indirect * float(STORAGE_SCALE_LF), 65504.0f), 0.0f));
    IMG_PT_COLOR_LF_COCG.Store(id.xy, float2(0.0f));
}
