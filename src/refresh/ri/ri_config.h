#ifndef RI_CONFIG_H
#define RI_CONFIG_H

/* Host pacing constants, passed to the swapchain, command ring and segment
 * allocators at init. Q2RTX keeps two frames in flight (MAX_FRAMES_IN_FLIGHT). */
#define RI_NUMBER_FRAMES_FLIGHT 2
#define RI_NUMBER_SUB_COMMANDS 16
#define RI_NUMBER_FRAME_SEGMENTS 6

#endif
