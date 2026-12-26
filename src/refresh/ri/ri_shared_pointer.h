#ifndef RI_SHARED_POINTER_H
#define RI_SHARED_POINTER_H

/* Reference-counted RI resources.
 *
 * RI_SHARED_DEFINE(Name, T, is_empty_fn, dispose_fn) declares `struct Name`, a
 * pointer-sized handle to a heap block holding the device, a reference count and
 * one T. A zeroed handle is null. Copying a handle by value does NOT take a
 * reference: use Name_retain for a second owner and Name_release when an owner is
 * done. The value is disposed on the device when the last owner releases it. The
 * count is atomic; the value itself is not synchronised. */

#include <stdbool.h>
#include <stdlib.h>

#include "ri_platform.h"
#include "ri_preamble.h"

struct RIDevice;

#if defined(_MSC_VER)
#include <intrin.h>
typedef volatile long ri_refcount_t;
static inline long ri_refcount_inc(ri_refcount_t *v) { return _InterlockedIncrement(v); }
static inline long ri_refcount_dec(ri_refcount_t *v) { return _InterlockedDecrement(v); }
#else
typedef long ri_refcount_t;
static inline long ri_refcount_inc(ri_refcount_t *v) {
  return __atomic_add_fetch(v, 1, __ATOMIC_RELAXED);
}
static inline long ri_refcount_dec(ri_refcount_t *v) {
  return __atomic_sub_fetch(v, 1, __ATOMIC_ACQ_REL);
}
#endif

#define RI_SHARED_DEFINE(Name, T, is_empty_fn, dispose_fn)                               \
  struct Name##Internal {                                                               \
    struct RIDevice *device;                                                            \
    ri_refcount_t references;                                                           \
    T value;                                                                            \
  };                                                                                    \
  struct Name {                                                                         \
    struct Name##Internal *internal;                                                    \
  };                                                                                    \
  /* Takes ownership of `value`; the returned handle holds the only reference. */       \
  static inline struct Name Name##_make(struct RIDevice *device, T value) {             \
    struct Name p = {(struct Name##Internal *)malloc(sizeof(struct Name##Internal))};   \
    RI_Assert(p.internal);                                                              \
    p.internal->device = device;                                                        \
    p.internal->references = 1;                                                         \
    p.internal->value = value;                                                          \
    return p;                                                                           \
  }                                                                                     \
  static inline struct Name Name##_retain(struct Name p) {                              \
    if (p.internal)                                                                     \
      ri_refcount_inc(&p.internal->references);                                         \
    return p;                                                                           \
  }                                                                                     \
  /* Drops this owner's reference and nulls the handle. */                              \
  static inline void Name##_release(struct Name *p) {                                   \
    if (p->internal && ri_refcount_dec(&p->internal->references) == 0) {                \
      dispose_fn(&p->internal->value, p->internal->device);                             \
      free(p->internal);                                                                \
    }                                                                                   \
    p->internal = NULL;                                                                 \
  }                                                                                     \
  static inline T *Name##_get(struct Name p) {                                          \
    return p.internal ? &p.internal->value : NULL;                                      \
  }                                                                                     \
  static inline bool Name##_is_valid(struct Name p) { return p.internal != NULL; }      \
  static inline bool Name##_is_empty(struct Name p) {                                   \
    return !p.internal || is_empty_fn(&p.internal->value);                              \
  }

#endif // RI_SHARED_POINTER_H
