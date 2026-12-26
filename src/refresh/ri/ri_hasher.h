/* FNV-style hashing helpers. Derived from Granite (Copyright (c) 2021 Hans-Kristian
 * Arntzen, MIT licence). */
#ifndef RI_HASHER_H
#define RI_HASHER_H

#include <stddef.h>
#include <stdint.h>

typedef uint64_t hash_t;
#define HASH_INITIAL_VALUE 0xcbf29ce484222325ull

static inline hash_t hash_u32(hash_t hash, uint32_t value)
{
	return (hash * 0x100000001b3ull) ^ value;
}

static inline hash_t hash_s32(hash_t hash, int32_t value)
{
	return hash_u32(hash, (uint32_t)value);
}

static inline hash_t hash_u64(hash_t hash, uint64_t value)
{
	hash = hash_u32(hash, (uint32_t)(value & 0xffffffffu));
	hash = hash_u32(hash, (uint32_t)(value >> 32));
	return hash;
}

static inline hash_t hash_f32(hash_t hash, float value)
{
	union {
		float f32;
		uint32_t u32;
	} u;
	u.f32 = value;
	return hash_u32(hash, u.u32);
}

static inline hash_t hash_data(hash_t hash, const void *data, size_t size)
{
	for (size_t i = 0; i < size; i++)
		hash = (hash * 0x100000001b3ull) ^ ((const uint8_t *)data)[i];
	return hash;
}

static inline hash_t hash_string(hash_t hash, const char *str)
{
	for (; *str; str++)
		hash = (hash * 0x100000001b3ull) ^ (uint8_t)*str;
	return hash;
}

/* A unique, never-zero 64-bit value; each call yields a different one. Used as the
 * identity ("cookie") of GPU resources in descriptor caches. Thread safe. */
hash_t hash_random(void);

#endif
