// Compute shader for ri_sampler_bindless_test: a game-sized bindless block (8192
// textures, 4 samplers, 64 structured buffers) indexed non-uniformly from a query
// buffer, plus one discretely bound texture / sampler pair.
//
// `gBindless` is the one name RI's Metal backend accepts for the set-0 argument
// buffer. The struct holds resources only (no plain data) and fixed-size arrays,
// in ascending binding order: the host lays the Metal argument buffer out from
// exactly that (8 bytes per element), and Vulkan numbers the members 0, 1, 2.

#define TEXTURE_COUNT 8192
#define SAMPLER_COUNT 4
#define BUFFER_COUNT 64
#define QUERY_COUNT 32

struct BindlessBlock
{
    Texture2D textures[TEXTURE_COUNT];           // binding 0
    SamplerState samplers[SAMPLER_COUNT];        // binding 1
    StructuredBuffer<uint> buffers[BUFFER_COUNT]; // binding 2
};
ParameterBlock<BindlessBlock> gBindless;

struct Query
{
    uint texture;  // index into gBindless.textures
    uint sampler;  // index into gBindless.samplers, or kDiscrete
    uint buffer;   // index into gBindless.buffers
    uint element;  // element of that buffer
    float2 uv;
    float lod;
    uint pad;
};

struct Result
{
    float4 color;
    uint value;
    uint3 pad;
};

static const uint kDiscrete = 0xffffffffu;

// Discrete (named) bindings next to the bindless block. The explicit set index
// is what keeps `gBindless` at set 0 on Vulkan: with unannotated globals Slang
// gives them set 0 and moves the block to set 1. Metal ignores the attribute.
[vk::binding(0, 1)] StructuredBuffer<Query> gQueries;
[vk::binding(1, 1)] RWStructuredBuffer<Result> gResults;
[vk::binding(2, 1)] Texture2D gDiscreteTexture;
[vk::binding(3, 1)] SamplerState gDiscreteSampler;

[shader("compute")]
[numthreads(QUERY_COUNT, 1, 1)]
void csMain(uint3 id : SV_DispatchThreadID)
{
    Query q = gQueries[id.x];
    Result r;
    r.pad = uint3(0, 0, 0);
    if (q.sampler == kDiscrete)
    {
        r.color = gDiscreteTexture.SampleLevel(gDiscreteSampler, q.uv, q.lod);
    }
    else
    {
        r.color = gBindless.textures[NonUniformResourceIndex(q.texture)].SampleLevel(
            gBindless.samplers[NonUniformResourceIndex(q.sampler)], q.uv, q.lod);
    }
    r.value = gBindless.buffers[NonUniformResourceIndex(q.buffer)][q.element];
    gResults[id.x] = r;
}
