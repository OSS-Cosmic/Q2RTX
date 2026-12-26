#ifndef RI_JSON_H
#define RI_JSON_H

/* A small read-only JSON document reader (stands in for rapidjson, which Soma's RI
 * uses to read Slang's reflection JSON). ri_json_parse builds a tree whose nodes
 * and strings live in one arena owned by the document; ri_json_free releases it.
 * Strings are unescaped and NUL terminated. Not a validator: it accepts what RFC
 * 8259 allows and rejects malformed input, nothing more. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum RIJsonType_e {
  RI_JSON_NULL,
  RI_JSON_BOOL,
  RI_JSON_NUMBER,
  RI_JSON_STRING,
  RI_JSON_ARRAY,
  RI_JSON_OBJECT
};

struct RIJsonValue {
  uint8_t type;   /* RIJsonType_e */
  bool boolean;   /* RI_JSON_BOOL */
  /* RI_JSON_NUMBER: written without fraction or exponent, not negative, and it
   * fits in 32 bits (rapidjson's IsUint). `uintValue` is valid only then. */
  bool isUint;
  uint32_t uintValue;
  double number;            /* RI_JSON_NUMBER */
  const char *string;       /* RI_JSON_STRING; never NULL for a string */
  size_t stringLength;
  const char *key;          /* member name when the parent is an object, else NULL */
  struct RIJsonValue *firstChild; /* RI_JSON_ARRAY / RI_JSON_OBJECT, in document order */
  struct RIJsonValue *next;       /* next sibling */
  uint32_t childCount;
};

struct RIJsonDocument {
  struct RIJsonValue *root; /* NULL after a parse error */
  void *arena;              /* internal */
};

/* Parses `size` bytes of UTF-8 text. Returns false (and an empty document) on a
 * syntax error, on trailing non-whitespace, or when nesting exceeds 256 levels. */
bool ri_json_parse(struct RIJsonDocument *doc, const char *text, size_t size);
void ri_json_free(struct RIJsonDocument *doc);

static inline bool ri_json_is_object(const struct RIJsonValue *v) {
  return v && v->type == RI_JSON_OBJECT;
}
static inline bool ri_json_is_array(const struct RIJsonValue *v) {
  return v && v->type == RI_JSON_ARRAY;
}
static inline bool ri_json_is_string(const struct RIJsonValue *v) {
  return v && v->type == RI_JSON_STRING;
}
static inline bool ri_json_is_uint(const struct RIJsonValue *v) {
  return v && v->type == RI_JSON_NUMBER && v->isUint;
}
/* The member `name` of an object (first match), or NULL. NULL for a non-object. */
const struct RIJsonValue *ri_json_member(const struct RIJsonValue *object, const char *name);
/* True when `v` is a string equal to `text`. */
bool ri_json_string_equals(const struct RIJsonValue *v, const char *text);

#ifdef __cplusplus
}
#endif

#endif
