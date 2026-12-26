# MetalFX provider of ri_upscale (Apple MetalFX temporal scaler, macOS 13+, RI
# Metal backend only). Included from CMakeLists.txt after add_library(ri_upscale).
#
# Soma links MetalFX.framework unconditionally on macOS and defines
# HPL2_METALFX_AVAILABLE=1 there, relying on its workspace-wide deployment floor
# of macOS 13.0 (premake5.lua MACOS_DEPLOYMENT_TARGET), the release that
# introduced MetalFX. This build does not own the deployment target, so the
# provider is only on by default when the target is unset (the SDK's own
# version) or at least 13.0, and asking for it below that floor is an error.

set(_ri_metalfx_min_macos "13.0")
set(_ri_metalfx_default OFF)
if(APPLE AND RI_SUPPORT_METAL)
    set(_ri_metalfx_default ON)
    if(CMAKE_OSX_DEPLOYMENT_TARGET AND
       CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS _ri_metalfx_min_macos)
        set(_ri_metalfx_default OFF)
        message(STATUS "ri_upscale: MetalFX off by default: CMAKE_OSX_DEPLOYMENT_TARGET "
                       "${CMAKE_OSX_DEPLOYMENT_TARGET} is below ${_ri_metalfx_min_macos}")
    endif()
    if(_ri_metalfx_default)
        find_library(RI_METALFX_FRAMEWORK MetalFX)
        mark_as_advanced(RI_METALFX_FRAMEWORK)
        if(NOT RI_METALFX_FRAMEWORK)
            set(_ri_metalfx_default OFF)
            message(STATUS "ri_upscale: MetalFX off by default: MetalFX.framework "
                           "is not in the SDK")
        endif()
    endif()
endif()

option(RI_UPSCALE_METALFX "Build the MetalFX temporal upscaler provider" ${_ri_metalfx_default})

if(RI_UPSCALE_METALFX)
    if(NOT APPLE)
        message(FATAL_ERROR "RI_UPSCALE_METALFX requires an Apple platform")
    endif()
    if(NOT RI_SUPPORT_METAL)
        message(FATAL_ERROR "RI_UPSCALE_METALFX requires the RI Metal backend (RI_SUPPORT_METAL)")
    endif()
    if(CMAKE_OSX_DEPLOYMENT_TARGET AND
       CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS _ri_metalfx_min_macos)
        message(FATAL_ERROR "RI_UPSCALE_METALFX requires CMAKE_OSX_DEPLOYMENT_TARGET >= "
                            "${_ri_metalfx_min_macos} (it is ${CMAKE_OSX_DEPLOYMENT_TARGET})")
    endif()

    # The provider is Objective-C (manual retain/release, as Soma builds its .mm).
    # It is handed to the C compiler with -x objective-c rather than through
    # enable_language(OBJC): this directory is a subdirectory of the game build,
    # and a language enabled here is not set up for the directories above it
    # (generation fails with "CMAKE_OBJC_COMPILE_OBJECT not set").
    target_sources(ri_upscale PRIVATE ri_upscaler_metalfx.m)
    set_source_files_properties(ri_upscaler_metalfx.m PROPERTIES
        LANGUAGE C
        COMPILE_OPTIONS "-x;objective-c;-fno-objc-arc")
    target_link_libraries(ri_upscale PUBLIC
        "-framework MetalFX" "-framework Metal" "-framework Foundation")
    target_compile_definitions(ri_upscale PUBLIC RI_UPSCALE_METALFX)

    # Drives a real Metal device; exit code 77 (skipped) when there is none or
    # the GPU has no MetalFX temporal scaler.
    if(RI_BUILD_TESTS)
        add_executable(ri_upscale_metalfx_test tests/ri_upscale_metalfx_test.c)
        set_target_properties(ri_upscale_metalfx_test PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF)
        target_link_libraries(ri_upscale_metalfx_test PRIVATE ri_upscale ri)
        add_test(NAME ri_upscale_metalfx COMMAND ri_upscale_metalfx_test)
        set_tests_properties(ri_upscale_metalfx PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

unset(_ri_metalfx_default)
unset(_ri_metalfx_min_macos)
