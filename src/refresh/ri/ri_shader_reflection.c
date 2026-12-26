#include "ri_shader_reflection.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ri_json.h"
#include "ri_platform.h"
#include "ri_stb_ds.h"

#if defined(_MSC_VER)
#include <intrin.h>
static long ri_reflection_ref_inc(long *v) { return _InterlockedIncrement((volatile long *)v); }
static long ri_reflection_ref_dec(long *v) { return _InterlockedDecrement((volatile long *)v); }
#else
static long ri_reflection_ref_inc(long *v) { return __atomic_add_fetch(v, 1, __ATOMIC_RELAXED); }
static long ri_reflection_ref_dec(long *v) { return __atomic_sub_fetch(v, 1, __ATOMIC_ACQ_REL); }
#endif

/* ------------------------------------------------------------------ */
/* `.meta` sidecar                                                      */
/* ------------------------------------------------------------------ */

bool ri_shader_artifact_meta_is_library(const struct RIShaderArtifactMeta *meta) {
  return meta && strcmp(meta->stage, RI_SHADER_ARTIFACT_STAGE_LIBRARY) == 0;
}

const char *ri_shader_artifact_meta_stage_for_entry(const struct RIShaderArtifactMeta *meta,
                                                    const char *entryName) {
  if (!meta || !entryName)
    return NULL;
  for (ptrdiff_t i = 0; i < arrlen(meta->entries); i++)
    if (strcmp(meta->entries[i].entry, entryName) == 0)
      return meta->entries[i].stage;
  return NULL;
}

void ri_shader_artifact_meta_free(struct RIShaderArtifactMeta *meta) {
  if (!meta)
    return;
  arrfree(meta->entries);
  meta->entries = NULL;
  meta->stage[0] = '\0';
}

static bool ri_span_equals(const char *text, size_t length, const char *literal) {
  return strlen(literal) == length && memcmp(text, literal, length) == 0;
}

const char *ri_normalizeShaderStageName(const char *stage, size_t length) {
  static const char *const known[] = {"vertex", "fragment",   "compute", "raygen",   "miss",
                                      "closesthit", "anyhit", "intersection", "callable"};
  if (!stage)
    return NULL;
  /* Slang spells these differently from RI's stage names. */
  if (ri_span_equals(stage, length, "raygeneration"))
    return "raygen";
  if (ri_span_equals(stage, length, "pixel"))
    return "fragment";
  for (size_t i = 0; i < ARRAY_COUNT(known); i++)
    if (ri_span_equals(stage, length, known[i]))
      return known[i];
  return NULL;
}

bool ri_parseShaderArtifactEntries(const char *entryField, size_t entryLength,
                                   const char *stageField, size_t stageLength,
                                   struct RIShaderArtifactMeta *out) {
  if (stageLength >= sizeof(out->stage))
    return false;
  if (stageLength)
    memcpy(out->stage, stageField, stageLength);
  out->stage[stageLength] = '\0';
  arrsetlen(out->entries, 0);
  size_t pos = 0;
  while (pos <= entryLength) {
    const char *token = entryField + pos;
    const char *commaPtr = (const char *)memchr(token, ',', entryLength - pos);
    const size_t tokenLength = commaPtr ? (size_t)(commaPtr - token) : entryLength - pos;
    /* A token carries its own stage only in the "stage:entry" form; otherwise
     * the artifact is single-stage and `stage=` applies. */
    const char *colonPtr = tokenLength ? (const char *)memchr(token, ':', tokenLength) : NULL;
    const char *stage = colonPtr ? token : stageField;
    const size_t stageLen = colonPtr ? (size_t)(colonPtr - token) : stageLength;
    const char *name = colonPtr ? colonPtr + 1 : token;
    const size_t nameLength = colonPtr ? tokenLength - (size_t)(colonPtr + 1 - token) : tokenLength;
    if (nameLength) {
      const char *normalized = ri_normalizeShaderStageName(stage, stageLen);
      if (!normalized || nameLength >= RI_SHADER_ARTIFACT_ENTRY_LEN)
        return false;
      struct RIShaderArtifactEntry entry;
      entry.stage = normalized;
      memcpy(entry.entry, name, nameLength);
      entry.entry[nameLength] = '\0';
      arrput(out->entries, entry);
    }
    if (!commaPtr)
      break;
    pos += tokenLength + 1;
  }
  return arrlen(out->entries) != 0;
}

/* ------------------------------------------------------------------ */
/* Reflection objects                                                   */
/* ------------------------------------------------------------------ */

static struct RIShaderReflection *ri_reflection_alloc(void) {
  struct RIShaderReflection *r = (struct RIShaderReflection *)calloc(1, sizeof(*r));
  if (!r) {
    RI_Fatal("Graphics", "RIProgram: out of memory allocating shader reflection");
    return NULL;
  }
  r->references = 1;
  r->entryPoint = (char *)"";
  r->stage = (char *)"";
  return r;
}

/* A copy of `text` owned by the reflection; never NULL. */
static char *ri_reflection_strdup(struct RIShaderReflection *r, const char *text) {
  const size_t n = text ? strlen(text) : 0;
  char *copy = (char *)malloc(n + 1);
  if (!copy) {
    RI_Fatal("Graphics", "RIProgram: out of memory copying shader reflection");
    return (char *)"";
  }
  if (n)
    memcpy(copy, text, n);
  copy[n] = '\0';
  arrput(r->strings, copy);
  return copy;
}

struct RIShaderReflection *ri_shader_reflection_create(const char *json, size_t jsonSize) {
  struct RIShaderReflection *r = ri_reflection_alloc();
  if (!r)
    return NULL;
  r->json = (char *)malloc(jsonSize + 1);
  if (!r->json) {
    free(r);
    RI_Fatal("Graphics", "RIProgram: out of memory copying shader reflection");
    return NULL;
  }
  if (jsonSize)
    memcpy(r->json, json, jsonSize);
  r->json[jsonSize] = '\0';
  r->jsonSize = jsonSize;
  return r;
}

struct RIShaderReflection *ri_shader_reflection_retain(struct RIShaderReflection *reflection) {
  if (reflection)
    ri_reflection_ref_inc(&reflection->references);
  return reflection;
}

void ri_shader_reflection_release(struct RIShaderReflection *reflection) {
  if (!reflection || ri_reflection_ref_dec(&reflection->references) > 0)
    return;
  for (ptrdiff_t i = 0; i < arrlen(reflection->strings); i++)
    free(reflection->strings[i]);
  arrfree(reflection->strings);
  arrfree(reflection->resources);
  arrfree(reflection->vertexInputs);
  free(reflection->json);
  free(reflection);
}

const char *ri_stageName(uint8_t stage) {
  static const char *const names[] = {"vertex",     "fragment", "compute",      "raygen",  "miss",
                                      "closesthit", "anyhit",   "intersection", "callable"};
  return stage < ARRAY_COUNT(names) ? names[stage] : NULL;
}

/* ------------------------------------------------------------------ */
/* Sidecar reading                                                      */
/* ------------------------------------------------------------------ */

/* First occurrence of `needle` in text[0..length), or NULL. */
static const char *ri_find(const char *text, size_t length, const char *needle) {
  const size_t n = strlen(needle);
  if (n == 0)
    return text;
  if (length < n)
    return NULL;
  for (size_t i = 0; i + n <= length; i++)
    if (text[i] == needle[0] && memcmp(text + i, needle, n) == 0)
      return text + i;
  return NULL;
}

/* Value of a `key=` line in the sidecar envelope, or an empty span when the key is
 * absent or the line is not terminated. */
static const char *ri_metadataValue(const char *text, size_t length, const char *key,
                                    size_t *outLength) {
  *outLength = 0;
  const char *pos = ri_find(text, length, key);
  if (!pos)
    return text;
  const char *start = pos + strlen(key);
  const char *end = (const char *)memchr(start, '\n', (size_t)(text + length - start));
  if (!end)
    return text;
  *outLength = (size_t)(end - start);
  return start;
}

uint8_t ri_readShaderMetadata(RIShaderReadFileFn read, void *user, const char *artifactName,
                              size_t artifactSize, char **reflectionJson,
                              size_t *reflectionJsonSize, struct RIShaderArtifactMeta *outMeta) {
  if (reflectionJson)
    *reflectionJson = NULL;
  if (reflectionJsonSize)
    *reflectionJsonSize = 0;

  char metadataName[600];
  snprintf(metadataName, sizeof(metadataName), "%s.meta", artifactName);
  size_t metadataSize = 0;
  char *text = (char *)read(user, metadataName, &metadataSize);
  /* Raw SPIR-V is an existing deployed resource format. Its sidecar is
   * optional; generated Slang artifacts get the stronger envelope below. */
  if (!text)
    return RI_SHADER_ARTIFACT_SPIRV;
  if (metadataSize == 0) {
    free(text);
    RI_Fatal("Graphics", "RIProgram: unable to read shader metadata '%s'", metadataName);
    return RI_SHADER_ARTIFACT_UNKNOWN;
  }

  /* cmd.exe's `echo` writes CRLF sidecars. Treat the artifact envelope as a
   * line-oriented format rather than requiring Unix newlines from every
   * producer. */
  size_t length = 0;
  for (size_t i = 0; i < metadataSize; i++)
    if (text[i] != '\r')
      text[length++] = text[i];

  static const char header[] = RI_SHADER_ARTIFACT_MAGIC "\n";
  char version[32];
  snprintf(version, sizeof(version), "version=%d\n", RI_SHADER_ARTIFACT_VERSION);
  const size_t headerLength = sizeof(header) - 1;
  const size_t versionLength = strlen(version);
  if (length < headerLength + versionLength || memcmp(text, header, headerLength) != 0 ||
      memcmp(text + headerLength, version, versionLength) != 0) {
    free(text);
    RI_Fatal("Graphics", "RIProgram: invalid shader metadata magic/version for '%s'",
             artifactName);
    return RI_SHADER_ARTIFACT_UNKNOWN;
  }

  uint8_t format = RI_SHADER_ARTIFACT_UNKNOWN;
  if (ri_find(text, length, "format=spirv\n"))
    format = RI_SHADER_ARTIFACT_SPIRV;
  else if (ri_find(text, length, "format=dxil\n"))
    format = RI_SHADER_ARTIFACT_DXIL;
  else if (ri_find(text, length, "format=msl\n"))
    format = RI_SHADER_ARTIFACT_MSL;
  else {
    free(text);
    RI_Fatal("Graphics", "RIProgram: shader metadata has no supported format for '%s'",
             artifactName);
    return RI_SHADER_ARTIFACT_UNKNOWN;
  }

  if (format == RI_SHADER_ARTIFACT_SPIRV && artifactSize < 4)
    RI_Fatal("Graphics", "RIProgram: truncated SPIR-V artifact '%s'", artifactName);

  /* MSL sidecars carry the same envelope and reflection-v1 linkage as DXIL, so
   * they share the validation. */
  if (format == RI_SHADER_ARTIFACT_DXIL || format == RI_SHADER_ARTIFACT_MSL) {
    static const char *const required[] = {"source=", "stage=", "entry=", "reflection="};
    for (size_t i = 0; i < ARRAY_COUNT(required); i++) {
      if (!ri_find(text, length, required[i])) {
        RI_Fatal("Graphics", "RIProgram: DXIL metadata missing '%s' for '%s'", required[i],
                 artifactName);
        free(text);
        return RI_SHADER_ARTIFACT_UNKNOWN;
      }
    }
    /* The sidecar's stage/entry map is authoritative. Slang omits "stage" from
     * its reflection document for ray-tracing entry points, so for a DXIL
     * library this map is the only record of which stage each entry declared. */
    struct RIShaderArtifactMeta meta;
    memset(&meta, 0, sizeof(meta));
    size_t entryLength = 0, stageLength = 0;
    const char *entryField = ri_metadataValue(text, length, "entry=", &entryLength);
    const char *stageField = ri_metadataValue(text, length, "stage=", &stageLength);
    if (!ri_parseShaderArtifactEntries(entryField, entryLength, stageField, stageLength, &meta)) {
      RI_Fatal("Graphics", "RIProgram: DXIL metadata has an unusable stage/entry map for '%s'",
               artifactName);
      ri_shader_artifact_meta_free(&meta);
      free(text);
      return RI_SHADER_ARTIFACT_UNKNOWN;
    }

    size_t reflectionNameLength = 0;
    const char *reflectionField =
        ri_metadataValue(text, length, "reflection=", &reflectionNameLength);
    if (reflectionNameLength == 0) {
      RI_Fatal("Graphics", "RIProgram: DXIL metadata has no reflection linkage for '%s'",
               artifactName);
      ri_shader_artifact_meta_free(&meta);
      free(text);
      return RI_SHADER_ARTIFACT_UNKNOWN;
    }
    /* The sidecar names the document by file name alone; it sits beside the
     * artifact, so it is looked up in the artifact's directory. */
    char reflectionName[600];
    {
      const char *slash = strrchr(artifactName, '/');
      const char *backslash = strrchr(artifactName, '\\');
      if (backslash && (!slash || backslash > slash))
        slash = backslash;
      const int directoryLength = slash ? (int)(slash + 1 - artifactName) : 0;
      snprintf(reflectionName, sizeof(reflectionName), "%.*s%.*s", directoryLength, artifactName,
               (int)reflectionNameLength, reflectionField);
    }
    size_t reflectionSize = 0;
    char *reflection = (char *)read(user, reflectionName, &reflectionSize);
    if (!reflection) {
      RI_Fatal("Graphics", "RIProgram: missing DXIL reflection '%s' for '%s'", reflectionName,
               artifactName);
      ri_shader_artifact_meta_free(&meta);
      free(text);
      return RI_SHADER_ARTIFACT_UNKNOWN;
    }
    if (reflectionSize == 0) {
      RI_Fatal("Graphics", "RIProgram: empty DXIL reflection '%s'", reflectionName);
      free(reflection);
      ri_shader_artifact_meta_free(&meta);
      free(text);
      return RI_SHADER_ARTIFACT_UNKNOWN;
    }
    /* Slang's reflection-v1 document is the source of truth for the D3D12
     * binding contract. Resource/register/space/layout and semantic fields are
     * present only when that artifact declares them, so validate the required
     * entry-point envelope here rather than rejecting resource-free shaders. */
    static const char *const envelope[] = {"\"entryPoints\"", "\"name\""};
    for (size_t i = 0; i < ARRAY_COUNT(envelope); i++) {
      if (!ri_find(reflection, reflectionSize, envelope[i]))
        RI_Fatal("Graphics", "RIProgram: DXIL reflection '%s' missing '%s'", reflectionName,
                 envelope[i]);
    }
    if (!ri_shader_artifact_meta_is_library(&meta)) {
      /* Single-stage artifacts must still carry a reflected stage; only the
       * ray-tracing entry points in a library are allowed to omit it. */
      if (!ri_find(reflection, reflectionSize, "\"stage\""))
        RI_Fatal("Graphics", "RIProgram: DXIL reflection '%s' missing '\"stage\"'",
                 reflectionName);
    } else {
      /* A library's reflection may legitimately omit "stage", so instead
       * require that it actually describes every entry the sidecar declares.
       * This catches a sidecar and reflection that have drifted apart. */
      struct RIJsonDocument document;
      const bool parsed = ri_json_parse(&document, reflection, reflectionSize);
      const struct RIJsonValue *entries =
          parsed && ri_json_is_object(document.root)
              ? ri_json_member(document.root, RI_SHADER_REFLECTION_ENTRY_POINTS_KEY)
              : NULL;
      if (!ri_json_is_array(entries)) {
        RI_Fatal("Graphics", "RIProgram: DXIL reflection '%s' has no entryPoints array",
                 reflectionName);
      } else {
        for (ptrdiff_t d = 0; d < arrlen(meta.entries); d++) {
          bool present = false;
          for (const struct RIJsonValue *e = entries->firstChild; e && !present; e = e->next)
            present = ri_json_string_equals(ri_json_member(e, "name"), meta.entries[d].entry);
          if (!present)
            RI_Fatal("Graphics",
                     "RIProgram: DXIL reflection '%s' does not describe entry "
                     "'%s' declared by '%s'",
                     reflectionName, meta.entries[d].entry, metadataName);
        }
      }
      if (parsed)
        ri_json_free(&document);
    }
    if (reflectionJson) {
      /* NUL terminate for the caller. */
      char *terminated = (char *)realloc(reflection, reflectionSize + 1);
      if (terminated) {
        terminated[reflectionSize] = '\0';
        *reflectionJson = terminated;
        if (reflectionJsonSize)
          *reflectionJsonSize = reflectionSize;
      } else {
        free(reflection);
        RI_Fatal("Graphics", "RIProgram: out of memory reading '%s'", reflectionName);
      }
    } else {
      free(reflection);
    }
    if (outMeta) {
      ri_shader_artifact_meta_free(outMeta);
      *outMeta = meta;
    } else {
      ri_shader_artifact_meta_free(&meta);
    }
  }
  free(text);
  return format;
}

/* ------------------------------------------------------------------ */
/* Slang reflection JSON                                                */
/* ------------------------------------------------------------------ */

static uint32_t ri_uint(const struct RIJsonValue *v, uint32_t fallback) {
  return ri_json_is_uint(v) ? v->uintValue : fallback;
}

static bool ri_is_container(const struct RIJsonValue *v) {
  return v->type == RI_JSON_OBJECT || v->type == RI_JSON_ARRAY;
}

static bool ri_isArrayCount(const struct RIJsonValue *v, uint32_t *count) {
  if (!v) {
    *count = 1;
    return false;
  }
  if (ri_json_is_uint(v)) {
    *count = v->uintValue;
    return false;
  }
  if (ri_json_string_equals(v, RI_SHADER_REFLECTION_UNBOUNDED)) {
    *count = 0;
    return true;
  }
  *count = 1;
  return false;
}

static void ri_find_layout(const struct RIJsonValue *v, uint32_t *stride, uint32_t *size) {
  if (v->type == RI_JSON_ARRAY) {
    for (const struct RIJsonValue *item = v->firstChild; item; item = item->next)
      ri_find_layout(item, stride, size);
    return;
  }
  if (v->type != RI_JSON_OBJECT)
    return;
  const struct RIJsonValue *binding = ri_json_member(v, "binding");
  if (binding) {
    *size = RI_MAX(*size, ri_uint(ri_json_member(binding, "size"), 0));
    *stride = RI_MAX(*stride, ri_uint(ri_json_member(binding, "elementStride"), 0));
  }
  const struct RIJsonValue *sizes = ri_json_member(v, "sizes");
  if (ri_json_is_array(sizes))
    for (const struct RIJsonValue *s = sizes->firstChild; s; s = s->next) {
      const struct RIJsonValue *kind = ri_json_member(s, "kind");
      const struct RIJsonValue *value = ri_json_member(s, "value");
      if (ri_json_is_uint(value) && (ri_json_string_equals(kind, "structuredBuffer") ||
                                     ri_json_string_equals(kind, "uniform")))
        *stride = RI_MAX(*stride, value->uintValue);
    }
  for (const struct RIJsonValue *member = v->firstChild; member; member = member->next)
    if (ri_is_container(member))
      ri_find_layout(member, stride, size);
}

/* The first "baseShape" string under `v`, or NULL. */
static const char *ri_find_resource_shape(const struct RIJsonValue *v) {
  if (v->type == RI_JSON_ARRAY) {
    for (const struct RIJsonValue *item = v->firstChild; item; item = item->next) {
      const char *shape = ri_find_resource_shape(item);
      if (shape)
        return shape;
    }
    return NULL;
  }
  if (v->type != RI_JSON_OBJECT)
    return NULL;
  const struct RIJsonValue *baseShape = ri_json_member(v, "baseShape");
  if (ri_json_is_string(baseShape))
    return baseShape->string;
  for (const struct RIJsonValue *member = v->firstChild; member; member = member->next)
    if (ri_is_container(member)) {
      const char *shape = ri_find_resource_shape(member);
      if (shape)
        return shape;
    }
  return NULL;
}

static const struct RIJsonValue *ri_find_named_parameter(const struct RIJsonValue *parameters,
                                                         const char *name) {
  if (!ri_json_is_array(parameters))
    return NULL;
  for (const struct RIJsonValue *parameter = parameters->firstChild; parameter;
       parameter = parameter->next)
    if (ri_json_string_equals(ri_json_member(parameter, "name"), name))
      return parameter;
  return NULL;
}

static void ri_find_push_constant(const struct RIJsonValue *v,
                                  struct RIShaderPushConstantReflection *out) {
  if (v->type == RI_JSON_ARRAY) {
    for (const struct RIJsonValue *item = v->firstChild; item; item = item->next)
      ri_find_push_constant(item, out);
    return;
  }
  if (v->type != RI_JSON_OBJECT)
    return;
  const struct RIJsonValue *kind = ri_json_member(v, "kind");
  const struct RIJsonValue *name = ri_json_member(v, "name");
  const struct RIJsonValue *binding = ri_json_member(v, "binding");
  const struct RIJsonValue *bindingKind = binding ? ri_json_member(binding, "kind") : NULL;
  const bool explicitPush = ri_json_string_equals(kind, "pushConstant") ||
                            ri_json_string_equals(bindingKind, "pushConstant");
  const bool productionPush = ri_json_string_equals(name, "gPushConstants") &&
                              ri_json_string_equals(bindingKind, "constantBuffer");
  if (explicitPush || productionPush) {
    out->present = true;
    if (binding) {
      out->offset = ri_uint(ri_json_member(binding, "offset"), out->offset);
      out->size = ri_uint(ri_json_member(binding, "size"), out->size);
      /* Slang's reflection JSON names the register "index" (as it does for
       * every other resource); without it a block at b1+ would be placed at
       * b0 and overlap a real constant buffer there. */
      out->registerIndex = ri_uint(ri_json_member(binding, "index"), out->registerIndex);
      out->registerIndex = ri_uint(ri_json_member(binding, "register"), out->registerIndex);
      out->registerIndex = ri_uint(ri_json_member(binding, "registerIndex"), out->registerIndex);
      out->registerSpace = ri_uint(ri_json_member(binding, "space"), out->registerSpace);
    }
    uint32_t ignoredStride = 0;
    ri_find_layout(v, &ignoredStride, &out->size);
  }
  for (const struct RIJsonValue *member = v->firstChild; member; member = member->next)
    if (ri_is_container(member)) {
      if (member->type == RI_JSON_ARRAY) {
        for (const struct RIJsonValue *item = member->firstChild; item; item = item->next)
          ri_find_push_constant(item, out);
      } else {
        ri_find_push_constant(member, out);
      }
    }
}

static void ri_find_vertex_inputs(const struct RIJsonValue *v, struct RIShaderReflection *out) {
  if (v->type == RI_JSON_ARRAY) {
    for (const struct RIJsonValue *item = v->firstChild; item; item = item->next)
      ri_find_vertex_inputs(item, out);
    return;
  }
  if (v->type != RI_JSON_OBJECT)
    return;
  const struct RIJsonValue *semantic = ri_json_member(v, "semanticName");
  const struct RIJsonValue *binding = ri_json_member(v, "binding");
  const struct RIJsonValue *kind = binding ? ri_json_member(binding, "kind") : NULL;
  const struct RIJsonValue *index = binding ? ri_json_member(binding, "index") : NULL;
  if (ri_json_is_string(semantic) && ri_json_string_equals(kind, "varyingInput") &&
      ri_json_is_uint(index)) {
    bool duplicate = false;
    for (ptrdiff_t i = 0; i < arrlen(out->vertexInputs); i++)
      duplicate = duplicate || out->vertexInputs[i].location == index->uintValue;
    if (!duplicate) {
      struct RIShaderVertexInputReflection input;
      input.semanticName = ri_reflection_strdup(out, semantic->string);
      input.semanticIndex = ri_uint(ri_json_member(v, "semanticIndex"), 0);
      input.location = index->uintValue;
      arrput(out->vertexInputs, input);
    }
  }
  for (const struct RIJsonValue *member = v->firstChild; member; member = member->next)
    if (ri_is_container(member))
      ri_find_vertex_inputs(member, out);
}

static bool ri_push_incomplete(const struct RIShaderReflection *r) {
  return !r->pushConstants.present || r->pushConstants.size == 0;
}

struct RIShaderReflection *ri_parseShaderReflection(const char *json, size_t jsonSize,
                                                    const char *requestedEntry,
                                                    const char *requestedStage) {
  struct RIJsonDocument document;
  if (!ri_json_parse(&document, json, jsonSize) || !ri_json_is_object(document.root)) {
    ri_json_free(&document);
    RI_Fatal("Graphics", "RIProgram: invalid reflection-v1 JSON");
    return NULL;
  }
  const struct RIJsonValue *root = document.root;
  const struct RIJsonValue *entries = ri_json_member(root, RI_SHADER_REFLECTION_ENTRY_POINTS_KEY);
  if (!ri_json_is_array(entries)) {
    ri_json_free(&document);
    RI_Fatal("Graphics", "RIProgram: reflection has no entryPoints");
    return NULL;
  }
  const struct RIJsonValue *entry = NULL;
  for (const struct RIJsonValue *candidate = entries->firstChild; candidate;
       candidate = candidate->next) {
    const struct RIJsonValue *name = ri_json_member(candidate, "name");
    const struct RIJsonValue *stage = ri_json_member(candidate, "stage");
    /* Slang omits "stage" on ray-tracing entry points, so an entry that does
     * not state one is matched on name alone -- names are unique within a
     * document, so this stays unambiguous. An entry that *does* state a stage
     * must still match the requested one exactly. */
    const bool stageStated = ri_json_is_string(stage);
    if (!ri_json_is_string(name) || (requestedEntry && strcmp(name->string, requestedEntry) != 0) ||
        (requestedStage && stageStated && strcmp(stage->string, requestedStage) != 0))
      continue;
    if (entry) {
      ri_json_free(&document);
      RI_Fatal("Graphics", "RIProgram: requested entry point is ambiguous in reflection");
      return NULL;
    }
    entry = candidate;
  }
  if (!entry) {
    ri_json_free(&document);
    RI_Fatal("Graphics", "RIProgram: requested entry point is absent from reflection");
    return NULL;
  }

  struct RIShaderReflection *result = ri_reflection_alloc();
  if (!result) {
    ri_json_free(&document);
    return NULL;
  }
  /* Soma's parsed reflection also carries a copy of the whole document; nothing
   * reads it once the entry has been extracted, so it is not duplicated here. */
  const struct RIJsonValue *entryName = ri_json_member(entry, "name");
  const struct RIJsonValue *entryStage = ri_json_member(entry, "stage");
  result->entryPoint =
      ri_reflection_strdup(result, ri_json_is_string(entryName) ? entryName->string : "");
  result->stage =
      ri_reflection_strdup(result, ri_json_is_string(entryStage) ? entryStage->string : "");
  /* An entry the reflection left unstaged adopts the caller's stage, which
   * initialize() has already cross-checked against the artifact's sidecar. */
  if (!result->stage[0] && requestedStage)
    result->stage = ri_reflection_strdup(result, requestedStage);
  if (!result->stage[0]) {
    ri_json_free(&document);
    ri_shader_reflection_release(result);
    RI_Fatal("Graphics", "RIProgram: reflection entry point has no stage");
    return NULL;
  }
  ri_find_push_constant(entry, &result->pushConstants);
  const struct RIJsonValue *globalScope = ri_json_member(root, "globalScope");
  if (!result->pushConstants.present && globalScope)
    ri_find_push_constant(globalScope, &result->pushConstants);
  const struct RIJsonValue *scope = ri_json_member(entry, "scope");
  const struct RIJsonValue *bindings = ri_json_member(entry, RI_SHADER_REFLECTION_BINDINGS_KEY);
  if (!ri_json_is_array(bindings) && scope)
    bindings = ri_json_member(scope, RI_SHADER_REFLECTION_BINDINGS_KEY);
  const struct RIJsonValue *parameters = ri_json_member(entry, "parameters");
  if (!ri_json_is_array(parameters) && scope)
    parameters = ri_json_member(scope, "parameters");
  if (!ri_json_is_array(parameters))
    parameters = ri_json_member(root, "parameters");
  if (strcmp(result->stage, "vertex") == 0)
    ri_find_vertex_inputs(entry, result);
  /* Slang reports entry-point usage under entryPoints[].bindings, while the
   * byte range for a global gPushConstants block remains in top-level
   * parameters. Merge that layout even when the entry binding already marked
   * the block present but carried no size. */
  if (ri_json_is_array(parameters) && ri_push_incomplete(result))
    ri_find_push_constant(parameters, &result->pushConstants);
  if (ri_push_incomplete(result)) {
    const struct RIJsonValue *globalParameters = ri_json_member(root, "parameters");
    if (ri_json_is_array(globalParameters))
      ri_find_push_constant(globalParameters, &result->pushConstants);
  }
  if (ri_push_incomplete(result) && globalScope) {
    const struct RIJsonValue *globalParameters = ri_json_member(globalScope, "parameters");
    if (ri_json_is_array(globalParameters))
      ri_find_push_constant(globalParameters, &result->pushConstants);
  }
  if (ri_json_is_array(bindings))
    for (const struct RIJsonValue *binding = bindings->firstChild; binding;
         binding = binding->next) {
      const struct RIJsonValue *name = ri_json_member(binding, "name");
      if (!ri_json_is_string(name))
        continue;
      /* The production Slang convention lowers this block as b0 in DXIL, but
       * RI exposes it through root constants. It must not also occupy the CBV
       * descriptor table or the generated root signature contains overlapping
       * bindings. */
      if (strcmp(name->string, "gPushConstants") == 0 && result->pushConstants.present)
        continue;
      struct RIShaderResourceReflection resource;
      memset(&resource, 0, sizeof(resource));
      resource.name = ri_reflection_strdup(result, name->string);
      resource.stage = result->stage;
      resource.registerClass = RI_SHADER_REGISTER_UNKNOWN;
      resource.arrayCount = 1;
      resource.type = "";
      resource.format = "";
      resource.used = true;
      const struct RIJsonValue *b = ri_json_member(binding, "binding");
      const struct RIJsonValue *kind = b ? ri_json_member(b, "kind") : NULL;
      if (ri_json_string_equals(kind, "constantBuffer"))
        resource.registerClass = RI_SHADER_REGISTER_CBV;
      else if (ri_json_string_equals(kind, "shaderResource"))
        resource.registerClass = RI_SHADER_REGISTER_SRV;
      else if (ri_json_string_equals(kind, "unorderedAccess"))
        resource.registerClass = RI_SHADER_REGISTER_UAV;
      else if (ri_json_string_equals(kind, "samplerState"))
        resource.registerClass = RI_SHADER_REGISTER_SAMPLER;
      resource.registerIndex = ri_uint(b ? ri_json_member(b, "index") : NULL, 0);
      {
        const struct RIJsonValue *space = b ? ri_json_member(b, "space") : NULL;
        if (b && !space)
          space = ri_json_member(b, "registerSpace");
        resource.registerSpace = ri_uint(space, 0);
      }
      resource.unbounded =
          ri_isArrayCount(b ? ri_json_member(b, "count") : NULL, &resource.arrayCount);
      resource.used = ri_uint(b ? ri_json_member(b, "used") : NULL, 1) != 0;
      const struct RIJsonValue *format = ri_json_member(binding, "format");
      if (ri_json_is_string(format))
        resource.format = ri_reflection_strdup(result, format->string);
      const struct RIJsonValue *parameter = ri_find_named_parameter(parameters, resource.name);
      if (!parameter)
        parameter = ri_find_named_parameter(ri_json_member(root, "parameters"), resource.name);
      if (!parameter && globalScope)
        parameter =
            ri_find_named_parameter(ri_json_member(globalScope, "parameters"), resource.name);
      if (parameter) {
        const struct RIJsonValue *type = ri_json_member(parameter, "type");
        if (ri_json_is_object(type)) {
          const char *shape = ri_find_resource_shape(type);
          if (!shape || !shape[0]) {
            static const char *const keys[] = {"kind", "scalarType"};
            shape = NULL;
            for (size_t k = 0; k < ARRAY_COUNT(keys) && !shape; k++) {
              const struct RIJsonValue *value = ri_json_member(type, keys[k]);
              if (ri_json_is_string(value))
                shape = value->string;
            }
          }
          if (shape)
            resource.type = ri_reflection_strdup(result, shape);
          const struct RIJsonValue *typeFormat = ri_json_member(type, "format");
          if (ri_json_is_string(typeFormat))
            resource.format = ri_reflection_strdup(result, typeFormat->string);
          ri_find_layout(type, &resource.stride, &resource.size);
        }
      }
      arrput(result->resources, resource);
    }
  ri_json_free(&document);
  return result;
}
