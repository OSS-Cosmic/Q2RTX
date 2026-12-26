/* The one translation unit that instantiates stb_ds for RI. The symbols are
 * prefixed so a host that also uses stb_ds does not collide with them. */
#define STB_DS_IMPLEMENTATION
#include "ri_stb_ds.h"
