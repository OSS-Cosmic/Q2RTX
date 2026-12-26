# ri_upscale: temporal upscalers behind one interface (C port of Soma's
# TemporalUpscaler layer). Added from ../CMakeLists.txt, so it is part of both
# the game build and the standalone RI build.
#
# Each provider lives in its own fragment, which declares an option and, when
# the option is on, adds its sources and the public RI_UPSCALE_<NAME>
# definition to the ri_upscale target:
#   metalfx.cmake  RI_UPSCALE_METALFX  Apple MetalFX (macOS, Metal backend)

add_library(ri_upscale STATIC
    ri_upscaler.c
    ri_upscaler_policy.c
    ri_temporal_camera.c
    ri_reactive_mask_math.c)

set_target_properties(ri_upscale PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)

target_include_directories(ri_upscale PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ri_upscale PUBLIC ri)
if(NOT MSVC)
    target_compile_options(ri_upscale PRIVATE -fno-strict-aliasing)
    if(NOT WIN32)
        target_link_libraries(ri_upscale PUBLIC m ${CMAKE_DL_LIBS})
    endif()
endif()

foreach(_ri_upscale_provider metalfx)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_ri_upscale_provider}.cmake")
        include("${CMAKE_CURRENT_SOURCE_DIR}/${_ri_upscale_provider}.cmake")
    endif()
endforeach()

if(RI_BUILD_TESTS)
    add_subdirectory(tests)
endif()
