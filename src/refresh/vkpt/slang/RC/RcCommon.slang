// Shared bindings and helpers of the radiance cascades.
// Layout and math: RC/RcTypes.h. The scene (G-buffer, geometry, materials,
// lights): Q2Scene.slang, which owns descriptor sets 0 to 2; the cascades'
// own resources are set 2 (RC_SET in RcBindings.h), bound by name from rc.c.
//
__exported import Q2Scene;
__exported import RC.RcTypes;
#include "RcBindings.h"

[[vk::binding(48, RC_SET)]] public ConstantBuffer<RcConstants> gRc;

public float3 rcSafeNormalize(float3 v, float3 fallback)
{
    float l = dot(v, v);
    return isfinite(l) && l > 1.0e-12f ? v * rsqrt(l) : fallback;
}

// A length given in metres, in world units.
public float rcMetres(float m) { return m * gRc.unitScale; }

public float3 rcCameraPosition() { return global_ubo.cam_pos.xyz; }

// A surface sample of the G-buffer: world position and geometric world normal.
// The G-buffer is the checkerboarded frame, and holds the surface seen through
// a mirror or glass where there is one (reflect_refract.rgen), so that is the
// surface the cascades light.
public struct RcSurface
{
    public float3 position;
    public float3 normal;
    public bool valid;
};

public RcSurface rcLoadSurface(uint2 pixel)
{
    RcSurface s;
    float4 p = TEX_PT_SHADING_POSITION.Load(int3(pixel, 0));
    uint material = asuint(p.w);
    s.position = p.xyz;
    s.normal = decode_normal(TEX_PT_GEO_NORMAL_A.Load(int3(pixel, 0)).x);
    // Material 0: nothing was hit. The sky is not lit.
    s.valid = material != 0u && !is_sky(material) && all(isfinite(p.xyz));
    return s;
}

// Uniform numbers in [0,1) from a counter (PCG).
public uint rcPcg(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
public float rcRandom(inout uint state) { return float(rcPcg(state) >> 8u) * (1.0f / 16777216.0f); }
