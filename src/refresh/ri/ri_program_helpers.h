#ifndef RI_PROGRAM_HELPERS_H
#define RI_PROGRAM_HELPERS_H

/* One-call program setup for Slang shaders: load the artifact(s) through the
 * shader loader (ri_set_shader_loader) and initialize `prog`, which must be
 * zeroed. `externalLayouts` may be NULL with a count of 0. A missing shader is
 * fatal. */

#include <stddef.h>

#include "ri_program.h"
#include "ri_types.h"

void ri_load_slang_compute(struct RIDevice *device, struct RIProgram *prog, const char *name,
                           const char *entryPoint,
                           const struct RIBindlessLayout *externalLayouts,
                           size_t externalLayoutCount);

/* NULL entry points default to "vsMain" / "psMain". */
void ri_load_slang_graphics(struct RIDevice *device, struct RIProgram *prog, const char *vertName,
                            const char *fragName, const char *vertEntryPoint,
                            const char *fragEntryPoint,
                            const struct RIBindlessLayout *externalLayouts,
                            size_t externalLayoutCount);

#endif
