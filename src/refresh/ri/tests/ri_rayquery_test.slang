// Compute shader for the ri_rayquery test: one inline ray query per input ray
// against one of two top-level acceleration structures.
//
// This is the portable shape for the path tracer (Vulkan SPIR-V and Metal MSL
// from the same source):
//   * each TLAS is its own named global `RaytracingAccelerationStructure`;
//   * the per-instance class comes from a side buffer indexed by the instance's
//     position in the TLAS build (`CandidateInstanceIndex()` /
//     `CommittedInstanceIndex()`), because Metal has no shader-binding-table
//     offset / instance contribution to the hit group index;
//   * candidates are resolved in the `Proceed()` loop: an alpha-test rule for
//     non-opaque triangles, a shader-side intersection for procedural AABBs.

struct Params
{
    uint rayCount;
    uint effectsClassBase; // first gInstanceClass entry of the effects TLAS
};

// The Metal backend finds the push-constant block by this name.
[[vk::push_constant]]
ConstantBuffer<Params> gPushConstants;

struct RayIn
{
    float4 originTMin;
    float4 dirTMax;
    uint mask;
    uint tlas;  // 0 = gSceneTlas, 1 = gEffectsTlas
    uint flags; // RAY_FLAG_* for the query
    uint pad;
};

struct HitOut
{
    float t;
    uint kind;          // 0 miss, 1 triangle, 2 procedural
    uint instanceIndex; // position in the TLAS build
    uint instanceId;    // instance custom index
    uint primitive;
    float baryU;
    float baryV;
    uint cls;            // gInstanceClass[CommittedInstanceIndex()]
    uint candidates;     // candidates the Proceed() loop saw
    uint rejected;       // candidates the loop saw and did not commit
    uint candidateTrace; // (instanceIndex << 8 | class) of the last candidate, + 1
    uint geometry;       // CommittedGeometryIndex()
};

static const uint CLASS_OPAQUE = 0;
static const uint CLASS_MASKED = 1;
static const uint CLASS_PARTICLE = 2;
static const uint CLASS_SPHERE = 3;

RaytracingAccelerationStructure gSceneTlas;
RaytracingAccelerationStructure gEffectsTlas;
StructuredBuffer<uint> gInstanceClass;
StructuredBuffer<float4> gSpheres; // xyz centre (object space), w radius; one per AABB
StructuredBuffer<RayIn> gRays;
RWStructuredBuffer<HitOut> gHits;

// Stand-in for an alpha test: what a texture lookup at the barycentrics would
// decide. Primitive 0 is cut along u = 0.5, primitive 1 is fully transparent.
bool alphaTestPasses(uint primitive, float2 bary)
{
    return primitive == 0 && bary.x < 0.5;
}

// Nearest intersection of the object-space ray with a sphere, or -1.
float intersectSphere(float3 origin, float3 dir, float4 sphere, float tMin, float tMax)
{
    float3 oc = origin - sphere.xyz;
    float a = dot(dir, dir);
    float b = dot(oc, dir);
    float c = dot(oc, oc) - sphere.w * sphere.w;
    float disc = b * b - a * c;
    if (disc < 0.0)
        return -1.0;
    float s = sqrt(disc);
    float t = (-b - s) / a;
    if (t < tMin || t > tMax)
        t = (-b + s) / a;
    return (t < tMin || t > tMax) ? -1.0 : t;
}

HitOut trace(RaytracingAccelerationStructure tlas, uint classBase, RayIn ray)
{
    RayDesc desc;
    desc.Origin = ray.originTMin.xyz;
    desc.TMin = ray.originTMin.w;
    desc.Direction = ray.dirTMax.xyz;
    desc.TMax = ray.dirTMax.w;

    HitOut hit;
    hit.t = -1.0;
    hit.kind = 0;
    hit.instanceIndex = 0xffffffffu;
    hit.instanceId = 0xffffffffu;
    hit.primitive = 0xffffffffu;
    hit.baryU = 0.0;
    hit.baryV = 0.0;
    hit.cls = 0xffffffffu;
    hit.candidates = 0;
    hit.rejected = 0;
    hit.candidateTrace = 0;
    hit.geometry = 0xffffffffu;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, ray.flags, ray.mask, desc);
    while (q.Proceed())
    {
        const uint instance = q.CandidateInstanceIndex();
        const uint cls = gInstanceClass[classBase + instance];
        hit.candidates++;
        hit.candidateTrace = ((instance << 8) | cls) + 1;
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (cls != CLASS_MASKED ||
                alphaTestPasses(q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
                q.CommitNonOpaqueTriangleHit();
            else
                hit.rejected++;
        }
        else
        {
            // Procedural AABB: the box only says "maybe"; the shape is ours.
            // CommittedRayT() is only defined once something is committed.
            const float tLimit =
                q.CommittedStatus() == COMMITTED_NOTHING ? desc.TMax : q.CommittedRayT();
            const float t = intersectSphere(q.CandidateObjectRayOrigin(),
                                            q.CandidateObjectRayDirection(),
                                            gSpheres[q.CandidatePrimitiveIndex()],
                                            desc.TMin, tLimit);
            if (cls == CLASS_SPHERE && t >= 0.0)
                q.CommitProceduralPrimitiveHit(t);
            else
                hit.rejected++;
        }
    }

    const uint status = q.CommittedStatus();
    if (status != COMMITTED_NOTHING)
    {
        hit.t = q.CommittedRayT();
        hit.kind = status == COMMITTED_TRIANGLE_HIT ? 1 : 2;
        hit.instanceIndex = q.CommittedInstanceIndex();
        hit.instanceId = q.CommittedInstanceID();
        hit.primitive = q.CommittedPrimitiveIndex();
        hit.geometry = q.CommittedGeometryIndex();
        hit.cls = gInstanceClass[classBase + hit.instanceIndex];
        if (status == COMMITTED_TRIANGLE_HIT)
        {
            const float2 bary = q.CommittedTriangleBarycentrics();
            hit.baryU = bary.x;
            hit.baryV = bary.y;
        }
    }
    return hit;
}

[shader("compute")]
[numthreads(16, 1, 1)]
void csMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= gPushConstants.rayCount)
        return;
    const RayIn ray = gRays[id.x];
    // Each TLAS is traced through its own binding; a query cannot take a
    // run-time-selected structure on every backend.
    HitOut hit;
    if (ray.tlas == 0)
        hit = trace(gSceneTlas, 0, ray);
    else
        hit = trace(gEffectsTlas, gPushConstants.effectsClassBase, ray);
    gHits[id.x] = hit;
}
