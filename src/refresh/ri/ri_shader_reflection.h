#ifndef RI_SHADER_REFLECTION_H
#define RI_SHADER_REFLECTION_H

/* Shader artifact sidecars and Slang reflection (port of Soma's RIShaderArtifact.h
 * and of the reflection half of RIProgram.h / RIProgram.cpp).
 *
 * A DXIL (or MSL) artifact `<file>` travels with two text files:
 *   `<file>.meta`   the line-oriented envelope described in ri_shader_artifact.h;
 *   the file its `reflection=` line names: Slang's reflection JSON (-reflection-json),
 *   which is authoritative for resources, registers, spaces, layouts and semantics.
 * SPIR-V needs neither: the Vulkan backend reflects the bytecode itself. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ri_shader_artifact.h"

/* ------------------------------------------------------------------ */
/* `.meta` sidecar                                                      */
/* ------------------------------------------------------------------ */

#define RI_SHADER_ARTIFACT_ENTRY_LEN 64
#define RI_SHADER_ARTIFACT_STAGE_LEN 32

/* One `entry=` element: the stage a given entry point was declared with. */
struct RIShaderArtifactEntry {
  const char *stage; /* normalized (ri_normalizeShaderStageName); static storage */
  char entry[RI_SHADER_ARTIFACT_ENTRY_LEN];
};

/* Parsed form of the sidecar's stage/entry envelope. A zeroed struct is empty;
 * release with ri_shader_artifact_meta_free. */
struct RIShaderArtifactMeta {
  char stage[RI_SHADER_ARTIFACT_STAGE_LEN]; /* verbatim sidecar value ("compute", "library", ...) */
  struct RIShaderArtifactEntry *entries;    /* stb_ds array */
};

bool ri_shader_artifact_meta_is_library(const struct RIShaderArtifactMeta *meta);
/* The stage declared for `entryName`, or NULL when absent. */
const char *ri_shader_artifact_meta_stage_for_entry(const struct RIShaderArtifactMeta *meta,
                                                    const char *entryName);
void ri_shader_artifact_meta_free(struct RIShaderArtifactMeta *meta);

/* Maps a producer-side stage spelling onto RI's stage names (the alphabet of
 * ri_stageName). `stage` need not be NUL terminated. Returns NULL for an
 * unrecognized stage so callers can fail loudly. */
const char *ri_normalizeShaderStageName(const char *stage, size_t length);

/* Parses the sidecar's `entry=` field into `out->entries` (replacing them) and
 * copies `stageField` into `out->stage`. Two spellings are accepted:
 *   "miss:ptMiss,raygeneration:rayGen"  one stage:entry pair per entry
 *   "csMain"                            the stage comes from `stageField`
 * Returns false when a token is malformed, names an unknown stage or is too long,
 * or when there is no entry at all. */
bool ri_parseShaderArtifactEntries(const char *entryField, size_t entryLength,
                                   const char *stageField, size_t stageLength,
                                   struct RIShaderArtifactMeta *out);

/* ------------------------------------------------------------------ */
/* Reflection                                                           */
/* ------------------------------------------------------------------ */

enum RIShaderRegisterClass_e {
  RI_SHADER_REGISTER_UNKNOWN,
  RI_SHADER_REGISTER_CBV,
  RI_SHADER_REGISTER_SRV,
  RI_SHADER_REGISTER_UAV,
  RI_SHADER_REGISTER_SAMPLER
};

/* Strings are owned by the RIShaderReflection the resource belongs to; "" when
 * the document does not state them (never NULL). */
struct RIShaderResourceReflection {
  const char *name;
  const char *stage;
  uint8_t registerClass; /* RIShaderRegisterClass_e */
  uint32_t registerIndex;
  uint32_t registerSpace;
  uint32_t arrayCount;
  /* Slang emits either a numeric count or the string "unbounded". Keep that
   * distinction instead of silently turning the latter into one. */
  bool unbounded;
  uint32_t stride;
  uint32_t size;
  const char *type;
  const char *format;
  bool used;
};

struct RIShaderVertexInputReflection {
  const char *semanticName; /* owned by the reflection */
  uint32_t semanticIndex;
  uint32_t location;
};

struct RIShaderPushConstantReflection {
  uint32_t offset;
  uint32_t size;
  uint32_t registerIndex;
  uint32_t registerSpace;
  bool present;
};

/* Reference counted (Soma holds it in a std::shared_ptr). Either a bare holder of
 * the whole reflection document (`json` set, nothing parsed: what a loaded
 * artifact carries, since one document may describe several entry points), or
 * the parsed view of one entry point (ri_parseShaderReflection; `json` is NULL). */
struct RIShaderReflection {
  long references;
  char *entryPoint; /* "" when unparsed */
  char *stage;      /* "" when unparsed */
  struct RIShaderResourceReflection *resources;      /* stb_ds array */
  struct RIShaderVertexInputReflection *vertexInputs; /* stb_ds array */
  struct RIShaderPushConstantReflection pushConstants;
  char *json; /* NUL terminated copy of the document, or NULL */
  size_t jsonSize;
  char **strings; /* stb_ds array: every string the members above point into */
};

/* A holder for an unparsed document; copies `json`. One reference. */
struct RIShaderReflection *ri_shader_reflection_create(const char *json, size_t jsonSize);
struct RIShaderReflection *ri_shader_reflection_retain(struct RIShaderReflection *reflection);
/* Drops one reference; frees at zero. NULL is ignored. */
void ri_shader_reflection_release(struct RIShaderReflection *reflection);

/* Selects one entry point of a Slang reflection document and extracts its
 * resources, vertex inputs and push-constant block. `requestedEntry` and
 * `requestedStage` may be NULL (no constraint). An entry that does not state a
 * stage (Slang omits it on ray-tracing entry points) is matched by name alone and
 * adopts `requestedStage`. Fatal (RI_Fatal, then NULL) when the JSON is invalid or
 * the entry is absent, ambiguous or unstaged. One reference is returned. */
struct RIShaderReflection *ri_parseShaderReflection(const char *json, size_t jsonSize,
                                                    const char *requestedEntry,
                                                    const char *requestedStage);

/* RI's name for an RIProgramStage_e value ("vertex", "fragment", "compute",
 * "raygen", "miss", "closesthit", "anyhit", "intersection", "callable"), or NULL. */
const char *ri_stageName(uint8_t stage);

/* Reads a file by logical name; returns a malloc'd buffer and its size, or NULL
 * when the file does not exist. */
typedef void *(*RIShaderReadFileFn)(void *user, const char *name, size_t *outSize);

/* Reads and validates `<artifactName>.meta`. Returns the declared format
 * (RIShaderArtifactFormat_e); RI_SHADER_ARTIFACT_SPIRV when there is no sidecar
 * (raw SPIR-V is a deployed format of its own). For DXIL and MSL it also loads the
 * reflection document named by `reflection=`, looked up beside the artifact, checks
 * that it describes the declared entries, and hands it back in `*reflectionJson`
 * (malloc'd, NUL terminated; the caller frees) and the parsed envelope in
 * `*outMeta`. Either out pointer may be NULL. Any defect is fatal. */
uint8_t ri_readShaderMetadata(RIShaderReadFileFn read, void *user, const char *artifactName,
                              size_t artifactSize, char **reflectionJson,
                              size_t *reflectionJsonSize, struct RIShaderArtifactMeta *outMeta);

#endif
