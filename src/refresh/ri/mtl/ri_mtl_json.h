#ifndef RI_MTL_JSON_H
#define RI_MTL_JSON_H

// A small read-only JSON document tree, enough to walk a slang reflection-v1
// document. Stands in for the rapidjson DOM Soma's RIMTLProgram.cpp uses.
//
// Values point into the source text, which must outlive the document. Strings
// are compared raw (escape sequences are skipped over but not decoded), which
// is exact for the identifiers and keywords the reflection contains.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum RIMTLJsonType_e {
  RI_MTL_JSON_NULL,
  RI_MTL_JSON_BOOL,
  RI_MTL_JSON_NUMBER,
  RI_MTL_JSON_STRING,
  RI_MTL_JSON_ARRAY,
  RI_MTL_JSON_OBJECT,
};

struct RIMTLJsonValue {
  uint8_t type;   // RIMTLJsonType_e
  bool isUint;    // NUMBER: a non-negative integer that fits 32 bits
  bool boolean;   // BOOL
  uint32_t u32;   // NUMBER when isUint
  uint32_t count; // ARRAY / OBJECT: number of children
  const char *str; // STRING: text between the quotes (not NUL-terminated)
  size_t strLen;
  const char *key; // member name when the parent is an OBJECT
  size_t keyLen;
  struct RIMTLJsonValue *first; // ARRAY / OBJECT: first child
  struct RIMTLJsonValue *next;  // next sibling
};

struct RIMTLJsonChunk {
  struct RIMTLJsonChunk *next;
  size_t used;
  struct RIMTLJsonValue values[256];
};

struct RIMTLJsonDoc {
  struct RIMTLJsonChunk *chunks;
  const char *cur;
  const char *end;
  uint32_t depth;
  bool failed;
};

static struct RIMTLJsonValue *ri_mtl_json__value(struct RIMTLJsonDoc *doc);

static struct RIMTLJsonValue *ri_mtl_json__alloc(struct RIMTLJsonDoc *doc) {
  if (!doc->chunks || doc->chunks->used == sizeof(doc->chunks->values) / sizeof(doc->chunks->values[0])) {
    struct RIMTLJsonChunk *chunk = (struct RIMTLJsonChunk *)malloc(sizeof(*chunk));
    if (!chunk) {
      doc->failed = true;
      return NULL;
    }
    chunk->next = doc->chunks;
    chunk->used = 0;
    doc->chunks = chunk;
  }
  struct RIMTLJsonValue *v = &doc->chunks->values[doc->chunks->used++];
  memset(v, 0, sizeof(*v));
  return v;
}

static void ri_mtl_json__skip_ws(struct RIMTLJsonDoc *doc) {
  while (doc->cur < doc->end &&
         (*doc->cur == ' ' || *doc->cur == '\t' || *doc->cur == '\n' || *doc->cur == '\r'))
    ++doc->cur;
}

// Consumes a quoted string; on success the span excludes the quotes.
static bool ri_mtl_json__string(struct RIMTLJsonDoc *doc, const char **outStr, size_t *outLen) {
  if (doc->cur >= doc->end || *doc->cur != '"')
    return false;
  const char *start = ++doc->cur;
  while (doc->cur < doc->end && *doc->cur != '"') {
    if (*doc->cur == '\\')
      ++doc->cur; // skip the escaped character
    ++doc->cur;
  }
  if (doc->cur >= doc->end)
    return false;
  *outStr = start;
  *outLen = (size_t)(doc->cur - start);
  ++doc->cur; // closing quote
  return true;
}

static bool ri_mtl_json__literal(struct RIMTLJsonDoc *doc, const char *word) {
  const size_t len = strlen(word);
  if ((size_t)(doc->end - doc->cur) < len || memcmp(doc->cur, word, len) != 0)
    return false;
  doc->cur += len;
  return true;
}

static struct RIMTLJsonValue *ri_mtl_json__container(struct RIMTLJsonDoc *doc, bool object) {
  struct RIMTLJsonValue *v = ri_mtl_json__alloc(doc);
  if (!v)
    return NULL;
  v->type = object ? RI_MTL_JSON_OBJECT : RI_MTL_JSON_ARRAY;
  const char close = object ? '}' : ']';
  ++doc->cur; // opening bracket
  if (++doc->depth > 256) {
    doc->failed = true;
    return NULL;
  }
  struct RIMTLJsonValue *last = NULL;
  ri_mtl_json__skip_ws(doc);
  if (doc->cur < doc->end && *doc->cur == close) {
    ++doc->cur;
    --doc->depth;
    return v;
  }
  for (;;) {
    const char *key = NULL;
    size_t keyLen = 0;
    ri_mtl_json__skip_ws(doc);
    if (object) {
      if (!ri_mtl_json__string(doc, &key, &keyLen))
        break;
      ri_mtl_json__skip_ws(doc);
      if (doc->cur >= doc->end || *doc->cur != ':')
        break;
      ++doc->cur;
    }
    struct RIMTLJsonValue *child = ri_mtl_json__value(doc);
    if (!child)
      break;
    child->key = key;
    child->keyLen = keyLen;
    if (last)
      last->next = child;
    else
      v->first = child;
    last = child;
    ++v->count;
    ri_mtl_json__skip_ws(doc);
    if (doc->cur >= doc->end)
      break;
    if (*doc->cur == ',') {
      ++doc->cur;
      continue;
    }
    if (*doc->cur == close) {
      ++doc->cur;
      --doc->depth;
      return v;
    }
    break;
  }
  doc->failed = true;
  return NULL;
}

static struct RIMTLJsonValue *ri_mtl_json__value(struct RIMTLJsonDoc *doc) {
  ri_mtl_json__skip_ws(doc);
  if (doc->failed || doc->cur >= doc->end) {
    doc->failed = true;
    return NULL;
  }
  const char c = *doc->cur;
  if (c == '{' || c == '[')
    return ri_mtl_json__container(doc, c == '{');
  struct RIMTLJsonValue *v = ri_mtl_json__alloc(doc);
  if (!v)
    return NULL;
  if (c == '"') {
    v->type = RI_MTL_JSON_STRING;
    if (!ri_mtl_json__string(doc, &v->str, &v->strLen)) {
      doc->failed = true;
      return NULL;
    }
    return v;
  }
  if (c == 't' || c == 'f') {
    v->type = RI_MTL_JSON_BOOL;
    v->boolean = c == 't';
    if (!ri_mtl_json__literal(doc, v->boolean ? "true" : "false")) {
      doc->failed = true;
      return NULL;
    }
    return v;
  }
  if (c == 'n') {
    v->type = RI_MTL_JSON_NULL;
    if (!ri_mtl_json__literal(doc, "null")) {
      doc->failed = true;
      return NULL;
    }
    return v;
  }
  if (c == '-' || (c >= '0' && c <= '9')) {
    v->type = RI_MTL_JSON_NUMBER;
    const char *start = doc->cur;
    bool integral = c != '-';
    uint64_t u = 0;
    bool overflow = false;
    if (c == '-')
      ++doc->cur;
    while (doc->cur < doc->end) {
      const char d = *doc->cur;
      if (d >= '0' && d <= '9') {
        if (integral && !overflow) {
          u = u * 10u + (uint64_t)(d - '0');
          overflow = u > UINT32_MAX;
        }
      } else if (d == '.' || d == 'e' || d == 'E' || d == '+' || d == '-') {
        integral = false;
      } else {
        break;
      }
      ++doc->cur;
    }
    if (doc->cur == start + (c == '-' ? 1 : 0)) {
      doc->failed = true;
      return NULL;
    }
    v->isUint = integral && !overflow;
    v->u32 = v->isUint ? (uint32_t)u : 0;
    return v;
  }
  doc->failed = true;
  return NULL;
}

// Parses `text`; returns the root value, or NULL on malformed input. The
// document owns every value; release with ri_mtl_json_free either way.
static struct RIMTLJsonValue *ri_mtl_json_parse(struct RIMTLJsonDoc *doc, const char *text,
                                                size_t size) {
  memset(doc, 0, sizeof(*doc));
  doc->cur = text;
  doc->end = text + size;
  struct RIMTLJsonValue *root = ri_mtl_json__value(doc);
  if (!root || doc->failed)
    return NULL;
  ri_mtl_json__skip_ws(doc);
  if (doc->cur != doc->end)
    return NULL; // trailing garbage
  return root;
}

static void ri_mtl_json_free(struct RIMTLJsonDoc *doc) {
  while (doc->chunks) {
    struct RIMTLJsonChunk *next = doc->chunks->next;
    free(doc->chunks);
    doc->chunks = next;
  }
}

// The member `name` of object `v`, or NULL (also when `v` is not an object).
static const struct RIMTLJsonValue *ri_mtl_json_member(const struct RIMTLJsonValue *v,
                                                       const char *name) {
  if (!v || v->type != RI_MTL_JSON_OBJECT)
    return NULL;
  const size_t len = strlen(name);
  for (const struct RIMTLJsonValue *c = v->first; c; c = c->next)
    if (c->keyLen == len && memcmp(c->key, name, len) == 0)
      return c;
  return NULL;
}

static inline bool ri_mtl_json_is_string(const struct RIMTLJsonValue *v) {
  return v && v->type == RI_MTL_JSON_STRING;
}
static inline bool ri_mtl_json_is_array(const struct RIMTLJsonValue *v) {
  return v && v->type == RI_MTL_JSON_ARRAY;
}
static inline bool ri_mtl_json_is_uint(const struct RIMTLJsonValue *v) {
  return v && v->type == RI_MTL_JSON_NUMBER && v->isUint;
}
// True when `v` is a string equal to `text`.
static inline bool ri_mtl_json_str_eq(const struct RIMTLJsonValue *v, const char *text) {
  const size_t len = strlen(text);
  return ri_mtl_json_is_string(v) && v->strLen == len && memcmp(v->str, text, len) == 0;
}

#endif // RI_MTL_JSON_H
