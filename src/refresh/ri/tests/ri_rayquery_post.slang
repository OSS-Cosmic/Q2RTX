// Second compute program of the ri_rayquery test, dispatched after the ray query
// in the same command buffer. On Metal its two buffers land on the buffer
// indices the ray-query program used for its two acceleration structures, which
// is what a denoiser pass after the path tracer looks like to the backend.

struct Params
{
    uint count;
    uint add;
};

[[vk::push_constant]]
ConstantBuffer<Params> gPushConstants;

RWStructuredBuffer<uint> gPostOut;
StructuredBuffer<uint> gPostIn;

[shader("compute")]
[numthreads(16, 1, 1)]
void csMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x < gPushConstants.count)
        gPostOut[id.x] = gPostIn[id.x] + gPushConstants.add;
}
