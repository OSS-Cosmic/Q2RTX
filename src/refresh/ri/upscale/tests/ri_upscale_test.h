/*
Copyright (C) 2026

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/

#ifndef RI_UPSCALE_TEST_H
#define RI_UPSCALE_TEST_H

/* The checks shared by the ri_upscale logic tests, in the style of
 * src/refresh/vkpt/tests/rc_types_test.c. EXPECT_* records a failure and
 * carries on; ASSERT_* also leaves the case, as Soma's utest ASSERT_* does.
 * The message argument is the one the Soma original carried. */

#include <math.h>
#include <stdio.h>

static int failures;
static int checks;
static int cases;

#define EXPECT_TRUE_MSG(c, msg) \
	do { \
		checks++; \
		if (!(c)) { printf("%s:%d: %s (%s)\n", __FILE__, __LINE__, #c, msg); failures++; } \
	} while (0)
#define ASSERT_TRUE_MSG(c, msg) \
	do { \
		checks++; \
		if (!(c)) { printf("%s:%d: %s (%s)\n", __FILE__, __LINE__, #c, msg); failures++; return; } \
	} while (0)

#define EXPECT_TRUE(c) EXPECT_TRUE_MSG(c, "")
#define EXPECT_EQ_MSG(a, b, msg) EXPECT_TRUE_MSG((a) == (b), msg)
#define EXPECT_LT_MSG(a, b, msg) EXPECT_TRUE_MSG((a) < (b), msg)
#define EXPECT_GT_MSG(a, b, msg) EXPECT_TRUE_MSG((a) > (b), msg)
#define EXPECT_NEAR_MSG(a, b, e, msg) \
	EXPECT_TRUE_MSG(fabs((double)(a) - (double)(b)) <= (double)(e), msg)
#define EXPECT_EQ(a, b) EXPECT_EQ_MSG(a, b, "")
#define EXPECT_LT(a, b) EXPECT_LT_MSG(a, b, "")
#define EXPECT_LE(a, b) EXPECT_TRUE_MSG((a) <= (b), "")
#define EXPECT_GT(a, b) EXPECT_GT_MSG(a, b, "")
#define EXPECT_NEAR(a, b, e) EXPECT_NEAR_MSG(a, b, e, "")

#define RUN(test_case) do { cases++; test_case(); } while (0)

static int test_summary(const char *name)
{
	if (failures) {
		printf("%s: %d of %d check(s) failed in %d case(s)\n", name, failures, checks, cases);
		return 1;
	}
	printf("%s: ok (%d cases, %d checks)\n", name, cases, checks);
	return 0;
}

#endif /* RI_UPSCALE_TEST_H */
