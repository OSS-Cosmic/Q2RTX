// Compute shader for the ri_smoke test: fills a storage buffer and a storage image
// from the dispatch index, scaled by push constants.

struct Params
{
    uint mul;
    uint add;
};

// The Metal backend finds the push-constant block by this name (as Soma's does).
[[vk::push_constant]]
ConstantBuffer<Params> gPushConstants;

RWStructuredBuffer<uint> gOut;
RWTexture2D<float4> gImage;

[shader("compute")]
[numthreads(8, 8, 1)]
void csMain(uint3 id : SV_DispatchThreadID)
{
    uint index = id.y * 8 + id.x;
    gOut[index] = index * gPushConstants.mul + gPushConstants.add;
    gImage[id.xy] = float4(float(id.x) / 7.0, float(id.y) / 7.0, 0.0, 1.0);
}
