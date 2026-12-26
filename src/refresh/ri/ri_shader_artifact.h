#ifndef RI_SHADER_ARTIFACT_H
#define RI_SHADER_ARTIFACT_H

/* Container format of a compiled shader blob. */
enum RIShaderArtifactFormat_e {
  RI_SHADER_ARTIFACT_UNKNOWN = 0,
  RI_SHADER_ARTIFACT_SPIRV = 1,
  RI_SHADER_ARTIFACT_DXIL = 2,
  RI_SHADER_ARTIFACT_MSL = 3, /* Metal Shading Language source (slangc -target metal) */
};

/* Metadata is a text sidecar (`<artifact>.meta`) rather than an extension
 * convention, so an artifact copied or renamed incorrectly fails at the loading
 * boundary instead of reaching a backend with the wrong bytecode. It is a
 * line-oriented `key=value` envelope:
 *
 *   HPL2_SHADER_ARTIFACT
 *   version=1
 *   format=dxil                        (spirv | dxil | msl)
 *   source=ri_smoke.slang
 *   stage=compute                      (or "library" for a multi-entry DXIL library)
 *   entry=csMain                       (or "miss:ptMiss,raygeneration:rayGen")
 *   reflection=ri_smoke.dxil.reflection-v1.json
 *
 * The magic keeps Soma's spelling so artifacts are interchangeable. Parsing lives
 * in ri_shader_reflection.h. */
#define RI_SHADER_ARTIFACT_MAGIC "HPL2_SHADER_ARTIFACT"
#define RI_SHADER_ARTIFACT_VERSION 1

/* Envelope keys, shared by producers and consumers. */
#define RI_SHADER_ARTIFACT_SOURCE_KEY "source"
#define RI_SHADER_ARTIFACT_STAGE_KEY "stage"
#define RI_SHADER_ARTIFACT_ENTRY_KEY "entry"
#define RI_SHADER_ARTIFACT_FORMAT_KEY "format"
/* The sidecar is only an envelope; the Slang reflection document it points at is
 * authoritative for resources, registers, spaces, layouts and semantics. */
#define RI_SHADER_ARTIFACT_REFLECTION_KEY "reflection"

/* Slang reflection-v1 names consumed by the D3D12 path. These are schema names,
 * not backend handles. */
#define RI_SHADER_REFLECTION_ENTRY_POINTS_KEY "entryPoints"
#define RI_SHADER_REFLECTION_BINDINGS_KEY "bindings"
#define RI_SHADER_REFLECTION_PUSH_CONSTANTS_KEY "pushConstants"
#define RI_SHADER_REFLECTION_UNBOUNDED "unbounded"

/* Sidecar `stage=` value marking a multi-entry DXIL library rather than a
 * single-stage artifact. Slang compiles any source with more than one
 * [shader("...")] entry as lib_6_8, and its reflection document omits "stage" on
 * ray-tracing entry points -- so for those the sidecar's entry map is the only
 * stage record. */
#define RI_SHADER_ARTIFACT_STAGE_LIBRARY "library"

#endif
