/* Host services RI needs: logging, assertions, small utility macros. RI does not
 * depend on the rest of Q2RTX; the host installs a log sink with ri_set_log_sink. */
#ifndef RI_PLATFORM_H
#define RI_PLATFORM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KB_TO_BYTE (1024)
#define MB_TO_BYTE (1024 * KB_TO_BYTE)

#ifndef ARRAY_COUNT
#define ARRAY_COUNT(array) (sizeof(array) / (sizeof((array)[0])))
#endif
#define RI_ALIGN_TO(size, alignment) (((size) + (alignment) - 1) & ~((alignment) - 1))
#define RI_MIN(a, b) ((a) < (b) ? (a) : (b))
#define RI_MAX(a, b) ((a) > (b) ? (a) : (b))

#define ri_container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))

#if defined(__GNUC__) || defined(__clang__)
#define RI_PRINTF_FORMAT(fmtIndex, argIndex) __attribute__((format(printf, fmtIndex, argIndex)))
#else
#define RI_PRINTF_FORMAT(fmtIndex, argIndex)
#endif

enum RILogLevel_e {
	RI_LOG_INFO,
	RI_LOG_WARNING,
	RI_LOG_ERROR,
	RI_LOG_FATAL /* the sink must not return control to rendering after this */
};

typedef void (*RILogSink)(enum RILogLevel_e level, const char *message, void *user);

/* Without a sink, messages go to stderr and RI_LOG_FATAL aborts. */
void ri_set_log_sink(RILogSink sink, void *user);
void ri_log(enum RILogLevel_e level, const char *fmt, ...) RI_PRINTF_FORMAT(2, 3);

/* Returns true the first time it is called for a given flag. */
static inline bool ri__once(bool *flag)
{
	if (*flag)
		return false;
	*flag = true;
	return true;
}

/* The leading `window` argument is a log category kept for parity with Soma's
 * call sites; it is not used. The `expression` forms log when it is false. */
#define RI_Info(window, ...) ri_log(RI_LOG_INFO, __VA_ARGS__)
#define RI_Fatal(window, ...) ri_log(RI_LOG_FATAL, __VA_ARGS__)
#define RI_Error(window, expression, ...)                                      \
	do {                                                                       \
		if (!(expression))                                                     \
			ri_log(RI_LOG_ERROR, __VA_ARGS__);                                 \
	} while (0)
#define RI_Warning(window, expression, ...)                                    \
	do {                                                                       \
		if (!(expression))                                                     \
			ri_log(RI_LOG_WARNING, __VA_ARGS__);                               \
	} while (0)
#define RI_WarningOnce(window, expression, ...)                                \
	do {                                                                       \
		static bool ri__warned;                                                \
		if (!(expression) && ri__once(&ri__warned))                            \
			ri_log(RI_LOG_WARNING, __VA_ARGS__);                               \
	} while (0)
#define RI_ErrorOnce(window, expression, ...)                                  \
	do {                                                                       \
		static bool ri__errored;                                               \
		if (!(expression) && ri__once(&ri__errored))                           \
			ri_log(RI_LOG_ERROR, __VA_ARGS__);                                 \
	} while (0)

/* Extra arguments (Soma's explanatory message) are accepted and dropped. */
#if defined(NDEBUG)
#define RI_Assert(expression, ...) ((void)0)
#else
#define RI_Assert(expression, ...)                                             \
	do {                                                                       \
		if (!(expression))                                                     \
			ri_log(RI_LOG_FATAL, "RI assertion failed: %s (%s:%d)",            \
				   #expression, __FILE__, __LINE__);                           \
	} while (0)
#endif
#define RI_Verify(expression, ...) RI_Assert(0 != (expression))

#ifdef __cplusplus
}
#endif

#endif
