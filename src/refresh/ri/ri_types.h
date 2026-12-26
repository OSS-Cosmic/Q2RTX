#ifndef RI_TYPES_H
#define RI_TYPES_H

/* Umbrella header for wholesale consumers. Layering, leaf to top:
 * prelude -> resources -> pipeline -> descriptor -> command -> device -> command ring. */

#include "ri_preamble.h"

#include "ri_format.h"
#include "ri_barrier.h"
#include "ri_buffer.h"
#include "ri_texture.h"
#include "ri_texture_view.h"

#include "ri_pipeline.h"
#include "ri_pipeline_desc.h"

#include "ri_descriptor.h"
#include "ri_command.h"
#include "ri_device.h"
#include "ri_command_ring_buffer.h"

#include "ri_hasher.h"

#endif
