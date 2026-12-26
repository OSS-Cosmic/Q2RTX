// Shaders for ri_raster_test: every entry point of the rasterization test, in one
// file. Vulkan compiles each entry to its own SPIR-V module
// (ri_raster_test.<entry>.spv); Metal compiles the whole file to one .metal.
//
// All positions follow RI's convention (ri_command.h, RIViewport): the host sets
// a negative-height viewport and shaders emit clip y = +1 at the top of the
// target, so a "uv" rectangle with (0,0) at the top-left maps through
// ndc = uv * float2(2, -2) + float2(-1, 1).

struct Params
{
    float4 rect;  // x, y, w, h in uv units (0..1, origin top-left)
    float4 color;
    float4 misc;  // x: clip-space depth, zw: target size in pixels
};

// The Metal backend finds the push-constant block by this name.
[[vk::push_constant]]
ConstantBuffer<Params> gPushConstants;

struct Instance
{
    float4 rect;
    float4 color;
};

StructuredBuffer<Instance> gInstances;
Texture2DArray<float> gDepth;
RWStructuredBuffer<float> gDepthOut;

struct VSOut
{
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 rectToClip(float4 rect, uint vertexId, float depth)
{
    // Triangle strip: (0,0) (1,0) (0,1) (1,1).
    float2 corner = float2(float(vertexId & 1), float((vertexId >> 1) & 1));
    float2 uv = rect.xy + corner * rect.zw;
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), depth, 1.0);
}

// (a) Instanced strip; the per-instance rectangle and colour come from a storage
// buffer, no vertex buffer is bound.
[shader("vertex")]
VSOut vsInstanced(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    Instance inst = gInstances[instanceId];
    VSOut o;
    o.pos = rectToClip(inst.rect, vertexId, 0.0);
    o.color = inst.color;
    return o;
}

// (b, f, g) Vertex-buffer input, positions already in clip space.
[shader("vertex")]
VSOut vsVertex(float2 position : POSITION, float4 color : COLOR)
{
    VSOut o;
    o.pos = float4(position, 0.0, 1.0);
    o.color = color;
    return o;
}

// (d, e) One rectangle from push constants.
[shader("vertex")]
VSOut vsRect(uint vertexId : SV_VertexID)
{
    VSOut o;
    o.pos = rectToClip(gPushConstants.rect, vertexId, gPushConstants.misc.x);
    o.color = gPushConstants.color;
    return o;
}

// (c) Depth-only: the pipeline has no fragment stage.
[shader("vertex")]
float4 vsDepth(uint vertexId : SV_VertexID) : SV_Position
{
    return rectToClip(gPushConstants.rect, vertexId, gPushConstants.misc.x);
}

[shader("fragment")]
float4 psColor(VSOut input) : SV_Target
{
    return input.color;
}

// Writes the fragment's window position, normalized by the target size.
[shader("fragment")]
float4 psFragCoord(VSOut input) : SV_Target
{
    return float4(input.pos.xy / gPushConstants.misc.zw, 0.0, 1.0);
}

// (c) Reads both layers of the 16x16 depth array back through a sampled view.
[shader("compute")]
[numthreads(8, 8, 1)]
void csReadDepth(uint3 id : SV_DispatchThreadID)
{
    for (uint layer = 0; layer < 2; layer++)
        gDepthOut[layer * 256 + id.y * 16 + id.x] = gDepth.Load(int4(int2(id.xy), int(layer), 0));
}
