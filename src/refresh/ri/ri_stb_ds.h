#ifndef RI_STB_DS_H
#define RI_STB_DS_H
/* stb_ds with its implementation functions renamed (stbds_* -> ri_stbds_*), so RI
 * can be linked into a program that carries its own copy. Include this, never
 * stb_ds.h directly. */
#define stbds_arrgrowf ri_stbds_arrgrowf
#define stbds_arrfreef ri_stbds_arrfreef
#define stbds_hmfree_func ri_stbds_hmfree_func
#define stbds_hmget_key ri_stbds_hmget_key
#define stbds_hmget_key_ts ri_stbds_hmget_key_ts
#define stbds_hmput_default ri_stbds_hmput_default
#define stbds_hmput_key ri_stbds_hmput_key
#define stbds_hmdel_key ri_stbds_hmdel_key
#define stbds_shmode_func ri_stbds_shmode_func
#define stbds_rand_seed ri_stbds_rand_seed
#define stbds_hash_string ri_stbds_hash_string
#define stbds_hash_bytes ri_stbds_hash_bytes
#define stbds_stralloc ri_stbds_stralloc
#define stbds_strreset ri_stbds_strreset
#define stbds_unit_tests ri_stbds_unit_tests
#include "stb_ds.h"
#endif
