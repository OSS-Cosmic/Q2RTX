#include "ri_platform.h"
#include "ri_hasher.h"

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static RILogSink g_logSink;
static void *g_logSinkUser;

void ri_set_log_sink(RILogSink sink, void *user)
{
	g_logSink = sink;
	g_logSinkUser = user;
}

void ri_log(enum RILogLevel_e level, const char *fmt, ...)
{
	char message[2048];
	va_list args;
	va_start(args, fmt);
	vsnprintf(message, sizeof(message), fmt, args);
	va_end(args);

	if (g_logSink) {
		g_logSink(level, message, g_logSinkUser);
		return;
	}
	static const char *const prefix[] = { "info", "warning", "error", "fatal" };
	fprintf(stderr, "[RI %s] %s\n", prefix[level], message);
	if (level == RI_LOG_FATAL)
		abort();
}

/* splitmix64 over an atomic counter: unique per call, and seeded from the clock so
 * cookies differ between runs. */
hash_t hash_random(void)
{
	static atomic_uint_fast64_t state;
	uint64_t z = atomic_fetch_add(&state, 0x9e3779b97f4a7c15ull);
	if (z == 0) {
		uint64_t seed = (uint64_t)time(NULL) * 0x2545f4914f6cdd1dull;
		atomic_fetch_add(&state, seed | 1);
		z = atomic_fetch_add(&state, 0x9e3779b97f4a7c15ull);
	}
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
	z = z ^ (z >> 31);
	return z ? z : 1;
}
