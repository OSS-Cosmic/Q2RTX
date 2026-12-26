#include "ri_json.h"

#include <stdlib.h>
#include <string.h>

/* Arena: a chain of blocks; nothing is freed individually. */
struct RIJsonBlock {
  struct RIJsonBlock *next;
  size_t used;
  size_t capacity;
  /* payload follows */
};

struct RIJsonParser {
  const char *cur;
  const char *end;
  struct RIJsonBlock *blocks;
  bool failed;
};

#define RI_JSON_BLOCK_SIZE (16u * 1024u)
#define RI_JSON_MAX_DEPTH 256

static void *ri_json_alloc(struct RIJsonParser *p, size_t size) {
  size = (size + 7u) & ~(size_t)7u;
  struct RIJsonBlock *block = p->blocks;
  if (!block || block->capacity - block->used < size) {
    size_t capacity = size > RI_JSON_BLOCK_SIZE ? size : RI_JSON_BLOCK_SIZE;
    block = (struct RIJsonBlock *)malloc(sizeof(struct RIJsonBlock) + capacity);
    if (!block) {
      p->failed = true;
      return NULL;
    }
    block->next = p->blocks;
    block->used = 0;
    block->capacity = capacity;
    p->blocks = block;
  }
  void *out = (char *)(block + 1) + block->used;
  block->used += size;
  return out;
}

static void ri_json_free_blocks(struct RIJsonBlock *block) {
  while (block) {
    struct RIJsonBlock *next = block->next;
    free(block);
    block = next;
  }
}

static void ri_json_skip_ws(struct RIJsonParser *p) {
  while (p->cur < p->end &&
         (*p->cur == ' ' || *p->cur == '\t' || *p->cur == '\n' || *p->cur == '\r'))
    p->cur++;
}

static int ri_json_hex(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool ri_json_hex4(struct RIJsonParser *p, uint32_t *out) {
  if (p->end - p->cur < 4)
    return false;
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    const int h = ri_json_hex(p->cur[i]);
    if (h < 0)
      return false;
    v = (v << 4) | (uint32_t)h;
  }
  p->cur += 4;
  *out = v;
  return true;
}

static char *ri_json_put_utf8(char *dst, uint32_t cp) {
  if (cp < 0x80) {
    *dst++ = (char)cp;
  } else if (cp < 0x800) {
    *dst++ = (char)(0xC0 | (cp >> 6));
    *dst++ = (char)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    *dst++ = (char)(0xE0 | (cp >> 12));
    *dst++ = (char)(0x80 | ((cp >> 6) & 0x3F));
    *dst++ = (char)(0x80 | (cp & 0x3F));
  } else {
    *dst++ = (char)(0xF0 | (cp >> 18));
    *dst++ = (char)(0x80 | ((cp >> 12) & 0x3F));
    *dst++ = (char)(0x80 | ((cp >> 6) & 0x3F));
    *dst++ = (char)(0x80 | (cp & 0x3F));
  }
  return dst;
}

/* Parses a string token (cursor on the opening quote) into the arena. */
static const char *ri_json_parse_string(struct RIJsonParser *p, size_t *outLength) {
  if (p->cur >= p->end || *p->cur != '"')
    return NULL;
  p->cur++;
  /* The unescaped form is never longer than the raw one. */
  const char *scan = p->cur;
  while (scan < p->end && *scan != '"') {
    if (*scan == '\\') {
      scan++;
      if (scan >= p->end)
        return NULL;
    }
    scan++;
  }
  if (scan >= p->end)
    return NULL;
  char *out = (char *)ri_json_alloc(p, (size_t)(scan - p->cur) + 1);
  if (!out)
    return NULL;
  char *dst = out;
  while (p->cur < p->end && *p->cur != '"') {
    const unsigned char c = (unsigned char)*p->cur++;
    if (c < 0x20)
      return NULL;
    if (c != '\\') {
      *dst++ = (char)c;
      continue;
    }
    if (p->cur >= p->end)
      return NULL;
    const char e = *p->cur++;
    switch (e) {
    case '"': *dst++ = '"'; break;
    case '\\': *dst++ = '\\'; break;
    case '/': *dst++ = '/'; break;
    case 'b': *dst++ = '\b'; break;
    case 'f': *dst++ = '\f'; break;
    case 'n': *dst++ = '\n'; break;
    case 'r': *dst++ = '\r'; break;
    case 't': *dst++ = '\t'; break;
    case 'u': {
      uint32_t cp = 0;
      if (!ri_json_hex4(p, &cp))
        return NULL;
      if (cp >= 0xD800 && cp <= 0xDBFF) {
        uint32_t low = 0;
        if (p->end - p->cur < 2 || p->cur[0] != '\\' || p->cur[1] != 'u')
          return NULL;
        p->cur += 2;
        if (!ri_json_hex4(p, &low) || low < 0xDC00 || low > 0xDFFF)
          return NULL;
        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
      } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
        return NULL;
      }
      dst = ri_json_put_utf8(dst, cp);
      break;
    }
    default:
      return NULL;
    }
  }
  if (p->cur >= p->end)
    return NULL;
  p->cur++; /* closing quote */
  *dst = '\0';
  *outLength = (size_t)(dst - out);
  return out;
}

static bool ri_json_parse_number(struct RIJsonParser *p, struct RIJsonValue *v) {
  const char *start = p->cur;
  bool negative = false, integer = true;
  if (p->cur < p->end && *p->cur == '-') {
    negative = true;
    p->cur++;
  }
  if (p->cur >= p->end || *p->cur < '0' || *p->cur > '9')
    return false;
  uint64_t magnitude = 0;
  bool overflow = false;
  if (*p->cur == '0') {
    p->cur++;
  } else {
    while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9') {
      if (magnitude > (UINT64_MAX - 9) / 10)
        overflow = true;
      else
        magnitude = magnitude * 10 + (uint64_t)(*p->cur - '0');
      p->cur++;
    }
  }
  if (p->cur < p->end && *p->cur == '.') {
    integer = false;
    p->cur++;
    if (p->cur >= p->end || *p->cur < '0' || *p->cur > '9')
      return false;
    while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9')
      p->cur++;
  }
  if (p->cur < p->end && (*p->cur == 'e' || *p->cur == 'E')) {
    integer = false;
    p->cur++;
    if (p->cur < p->end && (*p->cur == '+' || *p->cur == '-'))
      p->cur++;
    if (p->cur >= p->end || *p->cur < '0' || *p->cur > '9')
      return false;
    while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9')
      p->cur++;
  }
  char buffer[64];
  const size_t length = (size_t)(p->cur - start);
  v->type = RI_JSON_NUMBER;
  if (length < sizeof(buffer)) {
    memcpy(buffer, start, length);
    buffer[length] = '\0';
    v->number = strtod(buffer, NULL);
  } else {
    v->number = negative ? -(double)magnitude : (double)magnitude;
  }
  v->isUint = integer && !negative && !overflow && magnitude <= UINT32_MAX;
  v->uintValue = v->isUint ? (uint32_t)magnitude : 0;
  return true;
}

static bool ri_json_literal(struct RIJsonParser *p, const char *word) {
  const size_t n = strlen(word);
  if ((size_t)(p->end - p->cur) < n || memcmp(p->cur, word, n) != 0)
    return false;
  p->cur += n;
  return true;
}

static struct RIJsonValue *ri_json_parse_value(struct RIJsonParser *p, int depth) {
  if (depth > RI_JSON_MAX_DEPTH)
    return NULL;
  ri_json_skip_ws(p);
  if (p->cur >= p->end)
    return NULL;
  struct RIJsonValue *v = (struct RIJsonValue *)ri_json_alloc(p, sizeof(*v));
  if (!v)
    return NULL;
  memset(v, 0, sizeof(*v));
  const char c = *p->cur;
  if (c == '{' || c == '[') {
    const bool object = c == '{';
    const char close = object ? '}' : ']';
    v->type = object ? RI_JSON_OBJECT : RI_JSON_ARRAY;
    p->cur++;
    ri_json_skip_ws(p);
    if (p->cur < p->end && *p->cur == close) {
      p->cur++;
      return v;
    }
    struct RIJsonValue *last = NULL;
    for (;;) {
      const char *key = NULL;
      if (object) {
        size_t keyLength = 0;
        ri_json_skip_ws(p);
        key = ri_json_parse_string(p, &keyLength);
        if (!key)
          return NULL;
        ri_json_skip_ws(p);
        if (p->cur >= p->end || *p->cur != ':')
          return NULL;
        p->cur++;
      }
      struct RIJsonValue *child = ri_json_parse_value(p, depth + 1);
      if (!child)
        return NULL;
      child->key = key;
      if (last)
        last->next = child;
      else
        v->firstChild = child;
      last = child;
      v->childCount++;
      ri_json_skip_ws(p);
      if (p->cur >= p->end)
        return NULL;
      if (*p->cur == ',') {
        p->cur++;
        continue;
      }
      if (*p->cur == close) {
        p->cur++;
        return v;
      }
      return NULL;
    }
  }
  if (c == '"') {
    v->type = RI_JSON_STRING;
    v->string = ri_json_parse_string(p, &v->stringLength);
    return v->string ? v : NULL;
  }
  if (c == 't') {
    v->type = RI_JSON_BOOL;
    v->boolean = true;
    return ri_json_literal(p, "true") ? v : NULL;
  }
  if (c == 'f') {
    v->type = RI_JSON_BOOL;
    return ri_json_literal(p, "false") ? v : NULL;
  }
  if (c == 'n') {
    v->type = RI_JSON_NULL;
    return ri_json_literal(p, "null") ? v : NULL;
  }
  return ri_json_parse_number(p, v) ? v : NULL;
}

bool ri_json_parse(struct RIJsonDocument *doc, const char *text, size_t size) {
  doc->root = NULL;
  doc->arena = NULL;
  if (!text)
    return false;
  struct RIJsonParser p;
  p.cur = text;
  p.end = text + size;
  p.blocks = NULL;
  p.failed = false;
  /* UTF-8 byte order mark */
  if (size >= 3 && (unsigned char)text[0] == 0xEF && (unsigned char)text[1] == 0xBB &&
      (unsigned char)text[2] == 0xBF)
    p.cur += 3;
  struct RIJsonValue *root = ri_json_parse_value(&p, 0);
  if (root)
    ri_json_skip_ws(&p);
  if (!root || p.failed || p.cur != p.end) {
    ri_json_free_blocks(p.blocks);
    return false;
  }
  doc->root = root;
  doc->arena = p.blocks;
  return true;
}

void ri_json_free(struct RIJsonDocument *doc) {
  if (!doc)
    return;
  ri_json_free_blocks((struct RIJsonBlock *)doc->arena);
  doc->arena = NULL;
  doc->root = NULL;
}

const struct RIJsonValue *ri_json_member(const struct RIJsonValue *object, const char *name) {
  if (!object || object->type != RI_JSON_OBJECT)
    return NULL;
  for (const struct RIJsonValue *child = object->firstChild; child; child = child->next)
    if (child->key && strcmp(child->key, name) == 0)
      return child;
  return NULL;
}

bool ri_json_string_equals(const struct RIJsonValue *v, const char *text) {
  return v && v->type == RI_JSON_STRING && strcmp(v->string, text) == 0;
}
