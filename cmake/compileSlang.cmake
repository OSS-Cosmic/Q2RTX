# Slang shaders (src/refresh/vkpt/slang): the radiance-cascade passes.
#
# slangc comes from, in this order:
#   1. SLANG_COMPILER, when set;
#   2. the pinned prebuilt release, downloaded once into the build tree
#      (turn this off with -DCONFIG_FETCH_SLANG=OFF);
#   3. a slangc on the PATH or in the Vulkan SDK.
# Without one the shaders are not built, and the RTX renderer needs them.

# Which kinds of shader to write: RI_SUPPORT_VULKAN, RI_SUPPORT_METAL.
include("${CMAKE_SOURCE_DIR}/src/refresh/ri/backends.cmake")

set(SLANG_VERSION "2026.24.2" CACHE STRING "Slang release the shaders are written against")
set(SLANG_COMPILER "" CACHE FILEPATH "slangc to build the Slang shaders with; empty picks one")
option(CONFIG_FETCH_SLANG "Download the pinned slangc release when SLANG_COMPILER is not set" ON)

function(q2rtx_fetch_slangc out_var)
    set(${out_var} "" PARENT_SCOPE)

    if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        set(slang_os "windows")
        set(slangc_name "slangc.exe")
    elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin")
        set(slang_os "macos")
        set(slangc_name "slangc")
    elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
        set(slang_os "linux")
        set(slangc_name "slangc")
    else()
        return()
    endif()

    if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        set(slang_arch "aarch64")
    else()
        set(slang_arch "x86_64")
    endif()

    set(root "${CMAKE_BINARY_DIR}/_deps/slang-prebuilt/slang-${SLANG_VERSION}")
    # Both archive layouts occur: bin/slangc directly, or wrapped in a directory.
    file(GLOB_RECURSE found "${root}/${slangc_name}")
    if(NOT found)
        set(asset "slang-${SLANG_VERSION}-${slang_os}-${slang_arch}.zip")
        set(archive "${CMAKE_BINARY_DIR}/_deps/slang-prebuilt/${asset}")
        set(url "https://github.com/shader-slang/slang/releases/download/v${SLANG_VERSION}/${asset}")
        message(STATUS "Downloading ${url}")
        file(DOWNLOAD "${url}" "${archive}" STATUS status TLS_VERIFY ON)
        list(GET status 0 code)
        if(NOT code EQUAL 0)
            list(GET status 1 reason)
            message(STATUS "Could not download slangc: ${reason}")
            file(REMOVE "${archive}")
            return()
        endif()
        file(MAKE_DIRECTORY "${root}")
        execute_process(COMMAND ${CMAKE_COMMAND} -E tar xf "${archive}"
                        WORKING_DIRECTORY "${root}" RESULT_VARIABLE result)
        if(NOT result EQUAL 0)
            message(STATUS "Could not extract ${archive}")
            file(REMOVE_RECURSE "${root}")
            return()
        endif()
        file(GLOB_RECURSE found "${root}/${slangc_name}")
    endif()

    foreach(candidate ${found})
        get_filename_component(dir "${candidate}" DIRECTORY)
        get_filename_component(dir_name "${dir}" NAME)
        if(dir_name STREQUAL "bin")
            set(${out_var} "${candidate}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

if(NOT SLANG_COMPILER)
    set(slangc_found "")
    if(CONFIG_FETCH_SLANG)
        q2rtx_fetch_slangc(slangc_found)
    endif()
    if(NOT slangc_found)
        find_program(SLANG_COMPILER_ON_PATH NAMES slangc
            HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
        if(SLANG_COMPILER_ON_PATH)
            set(slangc_found "${SLANG_COMPILER_ON_PATH}")
            message(STATUS "Using the slangc found at ${slangc_found}; "
                "the shaders are written against ${SLANG_VERSION}")
        endif()
    endif()
    if(slangc_found)
        set(SLANG_COMPILER "${slangc_found}" CACHE FILEPATH
            "slangc to build the Slang shaders with; empty picks one" FORCE)
    endif()
endif()

if(SLANG_COMPILER)
    message(STATUS "Using this slangc: ${SLANG_COMPILER}")
else()
    message(WARNING "slangc not found: the shaders will not be built and "
        "the RTX renderer will not start. Set SLANG_COMPILER to a slangc executable.")
endif()

set(SLANG_SOURCE_DIR "${CMAKE_SOURCE_DIR}/src/refresh/vkpt/slang")

# Everything a Slang shader can reach: the modules and headers next to it, and
# the headers shared with GLSL and C.
file(GLOB_RECURSE SLANG_SOURCE_DEPENDENCIES CONFIGURE_DEPENDS
    "${SLANG_SOURCE_DIR}/*.slang"
    "${SLANG_SOURCE_DIR}/*.h")
list(APPEND SLANG_SOURCE_DEPENDENCIES
    ${CMAKE_SOURCE_DIR}/src/refresh/vkpt/shader/constants.h
    ${CMAKE_SOURCE_DIR}/src/refresh/vkpt/shader/global_textures.h
    ${CMAKE_SOURCE_DIR}/src/refresh/vkpt/shader/global_ubo.h
    ${CMAKE_SOURCE_DIR}/src/refresh/vkpt/shader/shader_structs.h
    ${CMAKE_SOURCE_DIR}/src/refresh/vkpt/shader/vertex_buffer.h)

# The flags of the project the shaders came from. Scalar layout makes the
# structures shared with C lay out as C does; 15400 is the warning about
# global shader parameters that are not marked uniform.
set(SLANG_ARGS
    -I "${SLANG_SOURCE_DIR}"
    -target spirv
    -profile sm_6_6
    -emit-spirv-directly
    -fvk-use-entrypoint-name
    -matrix-layout-column-major
    -fvk-use-scalar-layout
    -warnings-disable 15400)
if(CONFIG_BUILD_SHADER_DEBUG_INFO)
    list(APPEND SLANG_ARGS -g)
endif()

# Metal (the RI Metal backend, src/refresh/ri/mtl) does not consume SPIR-V: per
# shader it loads MSL text, a `.meta` envelope and Slang's reflection JSON
# (ri_shader_artifact.h, ri_readShaderMetadata).
#
# -DMETAL is the define the shaders and the RI test rule key Metal variants on.
# The Vulkan-only flags (-fvk-*, -profile, -emit-spirv-directly) have no Metal
# counterpart.
set(SLANG_METAL_ARGS
    -I "${SLANG_SOURCE_DIR}"
    -target metal
    -DMETAL
    -matrix-layout-column-major
    -warnings-disable 15400)

# Suffix of the reflection document, the longest of the three Metal file names.
set(SLANG_METAL_REFLECTION_SUFFIX ".metal.reflection-v1.json")

# The names go through the game's filesystem as "shader_vkpt/<file>", and a
# pak cannot hold a name of MAX_QPATH (64) characters or more.
set(SLANG_MAX_QPATH 64)

# compile_slang(SOURCE_FILE <file> ENTRY <entry point> OUTPUT_FILE_LIST <var>
#               [STAGE compute|vertex|fragment] [NO_METAL])
#
# One artifact set per entry point, named after the entry point, which is the
# logical name the renderer asks RI for (rc.c) on every backend:
#   baseq2/shader_vkpt/<entry>.spv                         SPIR-V, with RI_SUPPORT_VULKAN
#   baseq2/shader_vkpt/<entry>.metal                       MSL holding that entry alone
#   baseq2/shader_vkpt/<entry>.metal.meta                  envelope naming stage, entry, reflection
#   baseq2/shader_vkpt/<entry>.metal.reflection-v1.json    Slang reflection of that entry
# The Metal three are written with RI_SUPPORT_METAL, unless
# NO_METAL is given or <entry> is in SLANG_METAL_SKIP_ENTRIES (shaders that do
# not compile for Metal yet). Entry point names must therefore be unique across
# all Slang sources. STAGE defaults to compute.
function(compile_slang)
    set(options NO_METAL)
    set(oneValueArgs SOURCE_FILE ENTRY OUTPUT_FILE_LIST STAGE)
    cmake_parse_arguments(params "${options}" "${oneValueArgs}" "" ${ARGN})

    if(NOT params_SOURCE_FILE OR NOT params_ENTRY OR NOT params_OUTPUT_FILE_LIST)
        message(FATAL_ERROR "compile_slang: SOURCE_FILE, ENTRY and OUTPUT_FILE_LIST are required")
    endif()
    if(NOT params_STAGE)
        set(params_STAGE compute)
    endif()
    if(NOT params_STAGE MATCHES "^(compute|vertex|fragment)$")
        message(FATAL_ERROR "compile_slang: STAGE of ${params_ENTRY} is '${params_STAGE}'; "
            "it must be compute, vertex or fragment")
    endif()

    set(src_file "${CMAKE_CURRENT_SOURCE_DIR}/${params_SOURCE_FILE}")
    set(out_dir "${CMAKE_SOURCE_DIR}/baseq2/shader_vkpt")
    set(out_file "${out_dir}/${params_ENTRY}.spv")
    set(outputs)

    set_source_files_properties(${src_file} PROPERTIES VS_TOOL_OVERRIDE "None")

    if(RI_SUPPORT_VULKAN)
        add_custom_command(OUTPUT ${out_file}
                           DEPENDS ${src_file} ${SLANG_SOURCE_DEPENDENCIES}
                           COMMAND ${CMAKE_COMMAND} -E make_directory ${out_dir}
                           COMMAND ${SLANG_COMPILER} "${src_file}" ${SLANG_ARGS}
                                   -entry ${params_ENTRY} -stage ${params_STAGE} -o "${out_file}"
                           COMMENT "slangc ${params_ENTRY}"
                           VERBATIM)
        list(APPEND outputs ${out_file})
    endif()

    if(RI_SUPPORT_METAL)
        set(metal_skipped OFF)
        if(params_NO_METAL OR "${params_ENTRY}" IN_LIST SLANG_METAL_SKIP_ENTRIES)
            set(metal_skipped ON)
        endif()
        set(metal_file "${out_dir}/${params_ENTRY}.metal")
        set(metal_meta "${metal_file}.meta")
        set(reflection_name "${params_ENTRY}${SLANG_METAL_REFLECTION_SUFFIX}")
        set(metal_reflection "${out_dir}/${reflection_name}")

        string(LENGTH "shader_vkpt/${reflection_name}" path_length)
        if(NOT path_length LESS SLANG_MAX_QPATH)
            message(FATAL_ERROR "compile_slang: 'shader_vkpt/${reflection_name}' is "
                "${path_length} characters; the game's filesystem needs fewer than "
                "${SLANG_MAX_QPATH}. Shorten the entry point name.")
        endif()

        if(metal_skipped)
            # A stale set from before the entry was skipped must not be loaded.
            file(REMOVE "${metal_file}" "${metal_meta}" "${metal_reflection}")
            set_property(GLOBAL APPEND PROPERTY SLANG_METAL_SKIPPED ${params_ENTRY})
        else()
            # The envelope is fixed at configure time; the rule copies it next
            # to the MSL so that the three files appear and disappear together.
            get_filename_component(src_name "${src_file}" NAME)
            set(meta_template "${CMAKE_BINARY_DIR}/slang_metal_meta/${params_ENTRY}.metal.meta")
            file(CONFIGURE OUTPUT "${meta_template}" @ONLY NEWLINE_STYLE UNIX CONTENT
"HPL2_SHADER_ARTIFACT
version=1
format=msl
source=${src_name}
stage=${params_STAGE}
entry=${params_STAGE}:${params_ENTRY}
reflection=${reflection_name}
")
            add_custom_command(OUTPUT ${metal_file} ${metal_meta} ${metal_reflection}
                               DEPENDS ${src_file} ${SLANG_SOURCE_DEPENDENCIES} ${meta_template}
                               COMMAND ${CMAKE_COMMAND} -E make_directory ${out_dir}
                               COMMAND ${SLANG_COMPILER} "${src_file}" ${SLANG_METAL_ARGS}
                                       -entry ${params_ENTRY} -stage ${params_STAGE}
                                       -o "${metal_file}"
                                       -reflection-json "${metal_reflection}"
                               # slangc leaves an MSL file alone when its text
                               # would not change, which would leave it older
                               # than its dependencies for ever.
                               COMMAND ${CMAKE_COMMAND} -E touch "${metal_file}"
                               COMMAND ${CMAKE_COMMAND} -E copy "${meta_template}" "${metal_meta}"
                               COMMENT "slangc ${params_ENTRY} (metal)"
                               VERBATIM)
            list(APPEND outputs ${metal_file} ${metal_meta} ${metal_reflection})
            set_property(GLOBAL APPEND PROPERTY SLANG_METAL_BUILT ${params_ENTRY})
        endif()
    endif()

    set(${params_OUTPUT_FILE_LIST} ${${params_OUTPUT_FILE_LIST}} ${outputs} PARENT_SCOPE)
endfunction()

# Call once after the last compile_slang: says which entries get Metal
# artifacts and which are skipped, so that the skip list can be emptied.
function(slang_report_metal)
    if(NOT RI_SUPPORT_METAL)
        return()
    endif()
    get_property(built GLOBAL PROPERTY SLANG_METAL_BUILT)
    get_property(skipped GLOBAL PROPERTY SLANG_METAL_SKIPPED)
    list(LENGTH built num_built)
    list(LENGTH skipped num_skipped)
    message(STATUS "Slang Metal shaders: ${num_built} entries built, ${num_skipped} skipped")
    if(skipped)
        list(JOIN skipped " " skipped_text)
        message(STATUS "Slang Metal shaders SKIPPED (no .metal; unavailable on the Metal "
            "backend until removed from SLANG_METAL_SKIP_ENTRIES): ${skipped_text}")
    endif()
    foreach(entry ${SLANG_METAL_SKIP_ENTRIES})
        if(NOT "${entry}" IN_LIST skipped)
            message(WARNING "SLANG_METAL_SKIP_ENTRIES names '${entry}', which is not a Slang entry")
        endif()
    endforeach()
endfunction()
