# RI: render-interface layer (C port of Soma's RI). Builds the static library `ri`.
#
# Normally added from src/CMakeLists.txt. It can also be configured on its own
# (cmake -S src/refresh/ri -B build-ri) to build and test RI without the game.

cmake_minimum_required(VERSION 3.15)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ri C CXX)
    set(RI_STANDALONE ON)
    set(RI_EXTERN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../extern")
    enable_testing()
else()
    set(RI_STANDALONE OFF)
    set(RI_EXTERN_DIR "${CMAKE_SOURCE_DIR}/extern")
endif()

option(RI_BUILD_TESTS "Build the RI tests" ${RI_STANDALONE})

set(RI_SOURCES
    ri_accel_structure.c
    ri_buffer.c
    ri_command_ring_buffer.c
    ri_deferred_free.c
    ri_descriptor_set_allocator.c
    ri_format.c
    ri_gpu_profiler.c
    ri_objects.c
    ri_pipeline_desc.c
    ri_platform.c
    ri_pogo_buffer.c
    ri_program.c
    ri_program_helpers.c
    ri_query.c
    ri_renderer.c
    ri_resource_uploader.c
    ri_scratch_alloc.c
    ri_segment_alloc.c
    ri_stb_impl.c
    ri_swapchain.c
    ri_timeline.c
    ri_window.c
)

include(backends.cmake)

if(RI_SUPPORT_VULKAN)
    list(APPEND RI_SOURCES ri_vk.c ri_vk_funcs.c ri_vma_impl.cpp spirv_reflect.c)
endif()

add_library(ri STATIC ${RI_SOURCES})

set_target_properties(ri PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)

target_include_directories(ri PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${RI_EXTERN_DIR}/Vulkan-Headers/include # its enums and structs are plain data on every backend
    ${RI_EXTERN_DIR}/stb)

if(RI_SUPPORT_VULKAN)
    target_include_directories(ri PUBLIC ${RI_EXTERN_DIR}/VulkanMemoryAllocator/include)
    target_compile_definitions(ri PUBLIC DEVICE_SUPPORT_VULKAN)
    if(WIN32)
        target_compile_definitions(ri PUBLIC VK_USE_PLATFORM_WIN32_KHR)
    endif()
else()
    target_compile_definitions(ri PUBLIC RI_NO_VULKAN)
endif()
if(WIN32)
    target_compile_definitions(ri PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# RI reinterprets backend unions and hashes structs as bytes; Soma builds it the
# same way.
if(NOT MSVC)
    target_compile_options(ri PRIVATE -fno-strict-aliasing)
endif()
if(RI_SUPPORT_VULKAN AND NOT MSVC)
    set_source_files_properties(ri_vma_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

# D3D12 backend (Windows only). C11 over the C COM interface of the Windows SDK;
# D3D12 Memory Allocator is C++ and is reached through d3d12/ri_d3d12ma_shim.cpp,
# which also compiles the library itself.
if(RI_SUPPORT_D3D12)
    if(NOT EXISTS "${RI_EXTERN_DIR}/D3D12MemoryAllocator/src/D3D12MemAlloc.cpp")
        message(FATAL_ERROR "extern/D3D12MemoryAllocator is missing: git submodule update --init extern/D3D12MemoryAllocator")
    endif()
    target_sources(ri PRIVATE
        d3d12/ri_d3d12.c
        d3d12/ri_d3d12_accel_structure.c
        d3d12/ri_d3d12_barrier.c
        d3d12/ri_d3d12_bindless.c
        d3d12/ri_d3d12_buffer.c
        d3d12/ri_d3d12_command.c
        d3d12/ri_d3d12_descriptor_arena.c
        d3d12/ri_d3d12_mip_generation.c
        d3d12/ri_d3d12_program.c
        d3d12/ri_d3d12_program_common.c
        d3d12/ri_d3d12_program_descriptors.c
        d3d12/ri_d3d12_program_init.c
        d3d12/ri_d3d12_renderer.c
        d3d12/ri_d3d12_swapchain.c
        d3d12/ri_d3d12_texture.c
        d3d12/ri_d3d12ma_shim.cpp
        # The `.meta` sidecar and Slang reflection-document loader (DXIL artifacts).
        ri_json.c
        ri_shader_reflection.c)
    target_compile_definitions(ri PUBLIC DEVICE_SUPPORT_D3D12)

    # Mip generation runs two compute shaders that are compiled to DXIL at build
    # time and embedded as a header (Soma does the same with tools/ri_shader_embed).
    # Without slangc the backend still builds; ri_d3d12_mip_generation_init then
    # fails and RI_ResourceGenerateMips is unavailable on D3D12.
    find_program(RI_SLANGC NAMES slangc)
    if(RI_SLANGC)
        set(RI_D3D12_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/ri_d3d12_generated")
        file(MAKE_DIRECTORY "${RI_D3D12_GEN_DIR}")
        set(RI_D3D12_MIPS_SLANG "${CMAKE_CURRENT_SOURCE_DIR}/d3d12/ri_d3d12_mips.slang")
        add_custom_command(
            OUTPUT "${RI_D3D12_GEN_DIR}/ri_d3d12_mips.h"
            COMMAND ${RI_SLANGC} ${RI_D3D12_MIPS_SLANG} -target dxil -profile cs_6_6
                    -entry mip2DArray -stage compute
                    -o ${RI_D3D12_GEN_DIR}/ri_d3d12_mips_2d_array.dxil
            COMMAND ${RI_SLANGC} ${RI_D3D12_MIPS_SLANG} -target dxil -profile cs_6_6
                    -entry mip3D -stage compute
                    -o ${RI_D3D12_GEN_DIR}/ri_d3d12_mips_3d.dxil
            COMMAND ${CMAKE_COMMAND}
                    -DOUTPUT=${RI_D3D12_GEN_DIR}/ri_d3d12_mips.h
                    "-DINPUTS=${RI_D3D12_GEN_DIR}/ri_d3d12_mips_2d_array.dxil$<SEMICOLON>${RI_D3D12_GEN_DIR}/ri_d3d12_mips_3d.dxil"
                    "-DNAMES=ri_d3d12_mips_2d_array_dxil$<SEMICOLON>ri_d3d12_mips_3d_dxil"
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/d3d12/ri_d3d12_embed.cmake
            DEPENDS ${RI_D3D12_MIPS_SLANG} ${CMAKE_CURRENT_SOURCE_DIR}/d3d12/ri_d3d12_embed.cmake
            COMMENT "slangc ri_d3d12_mips.slang (dxil, embedded)"
            VERBATIM)
        target_sources(ri PRIVATE "${RI_D3D12_GEN_DIR}/ri_d3d12_mips.h")
        target_include_directories(ri PRIVATE "${RI_D3D12_GEN_DIR}")
        target_compile_definitions(ri PRIVATE RI_D3D12_EMBEDDED_MIP_SHADERS)
    else()
        message(WARNING "slangc not found: the RI D3D12 backend is built without its "
                        "mip-generation shaders (RI_ResourceGenerateMips will fail on D3D12)")
    endif()
    # The shim includes the library's D3D12MemAlloc.cpp, hence the src directory.
    set_source_files_properties(d3d12/ri_d3d12ma_shim.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${RI_EXTERN_DIR}/D3D12MemoryAllocator/include;${RI_EXTERN_DIR}/D3D12MemoryAllocator/src")
    # d3dcompiler: D3DGetBlobPart (Soma pulls it in with #pragma comment(lib)).
    target_link_libraries(ri PUBLIC d3d12 dxgi dxguid d3dcompiler)
endif()

# Metal backend, the only one on Apple platforms. C11 over metal-c, a plain-C wrapper of the
# Objective-C Metal API (extern/metal-c), so no Objective-C is compiled here.
if(RI_SUPPORT_METAL)
    if(NOT EXISTS "${RI_EXTERN_DIR}/metal-c/src/metal.c")
        message(FATAL_ERROR "extern/metal-c is missing")
    endif()
    set(RI_METAL_C_DIR "${RI_EXTERN_DIR}/metal-c")
    add_library(ri_metal_c STATIC
        ${RI_METAL_C_DIR}/src/foundation.c
        ${RI_METAL_C_DIR}/src/internal.c
        ${RI_METAL_C_DIR}/src/metal.c
        ${RI_METAL_C_DIR}/src/metal_counters.c
        ${RI_METAL_C_DIR}/src/metal_ext.c
        ${RI_METAL_C_DIR}/src/metal_residency.c
        ${RI_METAL_C_DIR}/src/quartzcore.c)
    # gnu11, as Soma builds it.
    set_target_properties(ri_metal_c PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(ri_metal_c
        PUBLIC ${RI_METAL_C_DIR}/include
        PRIVATE ${RI_METAL_C_DIR}/src)
    target_link_libraries(ri_metal_c PUBLIC
        "-framework Metal" "-framework QuartzCore" "-framework Foundation"
        "-framework CoreFoundation")

    target_sources(ri PRIVATE
        mtl/ri_mtl.c
        mtl/ri_mtl_accel_structure.c
        mtl/ri_mtl_commands.c
        mtl/ri_mtl_program.c)
    # The `.meta` sidecar and reflection-document loader Metal shares with D3D12.
    get_target_property(RI_CURRENT_SOURCES ri SOURCES)
    foreach(RI_SHARED_SOURCE ri_json.c ri_shader_reflection.c)
        if(NOT RI_SHARED_SOURCE IN_LIST RI_CURRENT_SOURCES)
            target_sources(ri PRIVATE ${RI_SHARED_SOURCE})
        endif()
    endforeach()
    target_compile_definitions(ri PUBLIC DEVICE_SUPPORT_MTL)
    target_link_libraries(ri PUBLIC ri_metal_c)
endif()

# The Vulkan loader. Only Vulkan 1.0 entry points are linked; see ri_vk_funcs.h.
# Inside a larger build the program that uses RI links the loader itself.
if(RI_STANDALONE AND RI_SUPPORT_VULKAN)
    if(WIN32)
        target_link_libraries(ri PUBLIC vulkan-1)
    else()
        find_library(RI_VULKAN_LIBRARY NAMES vulkan vulkan.1)
        if(RI_VULKAN_LIBRARY)
            target_link_libraries(ri PUBLIC ${RI_VULKAN_LIBRARY})
        else()
            target_link_libraries(ri PUBLIC vulkan)
        endif()
    endif()
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(ri PUBLIC m)
endif()

# Temporal upscaling (MetalFX) on top of RI.
add_subdirectory(upscale)

if(RI_BUILD_TESTS)
    add_subdirectory(tests)
endif()
