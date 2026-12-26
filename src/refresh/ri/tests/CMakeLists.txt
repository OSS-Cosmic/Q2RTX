# RI tests. ri_segment_alloc needs no GPU. ri_smoke drives a real device and
# reports "skipped" (exit code 77) when the machine has no usable adapter. The Vulkan
# cases are only added with RI_SUPPORT_VULKAN, the Metal ones with RI_SUPPORT_METAL.

add_executable(ri_segment_alloc_test ri_segment_alloc_test.c)
target_link_libraries(ri_segment_alloc_test PRIVATE ri)
add_test(NAME ri_segment_alloc COMMAND ri_segment_alloc_test)

# The surface format behind RISwapchainDesc::srgb.
add_executable(ri_surface_format_test ri_surface_format_test.c)
target_link_libraries(ri_surface_format_test PRIVATE ri)
add_test(NAME ri_surface_format COMMAND ri_surface_format_test)

find_program(RI_SLANGC NAMES slangc)
if(RI_SLANGC)
    set(RI_SMOKE_SPV)
    if(RI_SUPPORT_VULKAN)
        set(RI_SMOKE_SPV "${CMAKE_CURRENT_BINARY_DIR}/ri_smoke.spv")
        add_custom_command(
            OUTPUT ${RI_SMOKE_SPV}
            COMMAND ${RI_SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
                    -target spirv -profile sm_6_6 -emit-spirv-directly
                    -fvk-use-entrypoint-name -matrix-layout-column-major -fvk-use-scalar-layout
                    -entry csMain -stage compute -o ${RI_SMOKE_SPV}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
            COMMENT "slangc ri_smoke.slang"
            VERBATIM)
    endif()
    add_executable(ri_smoke ri_smoke.c ${RI_SMOKE_SPV})
    target_link_libraries(ri_smoke PRIVATE ri)
    target_compile_definitions(ri_smoke PRIVATE RI_SMOKE_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    if(RI_SUPPORT_VULKAN)
        add_test(NAME ri_smoke COMMAND ri_smoke)
        set_tests_properties(ri_smoke PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # The same test on the Metal backend (`ri_smoke metal`). Metal consumes MSL
    # text plus Slang's reflection JSON and the `.meta` envelope that names it
    # (ri_shader_artifact.h), which is what Soma's Metal shader rule emits.
    if(RI_SUPPORT_METAL)
        set(RI_SMOKE_METAL "${CMAKE_CURRENT_BINARY_DIR}/ri_smoke.metal")
        set(RI_SMOKE_METAL_REFLECTION "ri_smoke.metal.reflection-v1.json")
        # -reflection-json postdates the Metal target; an old slangc has neither.
        execute_process(
            COMMAND ${RI_SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
                    -target metal -DMETAL -matrix-layout-column-major
                    -o ${CMAKE_CURRENT_BINARY_DIR}/ri_smoke_probe.metal
                    -reflection-json ${CMAKE_CURRENT_BINARY_DIR}/ri_smoke_probe.json
            RESULT_VARIABLE RI_SLANGC_METAL_RESULT
            OUTPUT_QUIET ERROR_QUIET)
        if(RI_SLANGC_METAL_RESULT EQUAL 0)
            add_custom_command(
                OUTPUT ${RI_SMOKE_METAL} ${CMAKE_CURRENT_BINARY_DIR}/${RI_SMOKE_METAL_REFLECTION}
                COMMAND ${RI_SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
                        -target metal -DMETAL -matrix-layout-column-major
                        -o ${RI_SMOKE_METAL}
                        -reflection-json ${CMAKE_CURRENT_BINARY_DIR}/${RI_SMOKE_METAL_REFLECTION}
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
                COMMENT "slangc ri_smoke.slang (metal)"
                VERBATIM)
            file(WRITE "${RI_SMOKE_METAL}.meta"
                "HPL2_SHADER_ARTIFACT\nversion=1\nformat=msl\nsource=ri_smoke.slang\nstage=compute\nentry=compute:csMain\nreflection=${RI_SMOKE_METAL_REFLECTION}\n")
            add_custom_target(ri_smoke_metal_shaders DEPENDS ${RI_SMOKE_METAL})
            add_dependencies(ri_smoke ri_smoke_metal_shaders)
            add_test(NAME ri_smoke_metal COMMAND ri_smoke metal)
            set_tests_properties(ri_smoke_metal PROPERTIES SKIP_RETURN_CODE 77)
        else()
            message(STATUS "${RI_SLANGC} cannot emit Metal with -reflection-json: "
                           "ri_smoke_metal test disabled (pass -DRI_SLANGC=<newer slangc>)")
        endif()
    endif()

    # ri_rayquery_test: acceleration structures and inline ray queries in compute.
    # Skips (77) on an adapter without ray query.
    set(RI_RAYQUERY_SPV)
    set(RI_RAYQUERY_METAL)
    foreach(RI_RAYQUERY_SHADER ri_rayquery_test ri_rayquery_post)
        set(RI_RAYQUERY_SLANG "${CMAKE_CURRENT_SOURCE_DIR}/${RI_RAYQUERY_SHADER}.slang")
        set(RI_RAYQUERY_OUT "${CMAKE_CURRENT_BINARY_DIR}/${RI_RAYQUERY_SHADER}")
        if(RI_SUPPORT_VULKAN)
            add_custom_command(
                OUTPUT ${RI_RAYQUERY_OUT}.spv
                COMMAND ${RI_SLANGC} ${RI_RAYQUERY_SLANG}
                        -target spirv -profile sm_6_6 -emit-spirv-directly
                        -fvk-use-entrypoint-name -matrix-layout-column-major -fvk-use-scalar-layout
                        -entry csMain -stage compute -o ${RI_RAYQUERY_OUT}.spv
                DEPENDS ${RI_RAYQUERY_SLANG}
                COMMENT "slangc ${RI_RAYQUERY_SHADER}.slang"
                VERBATIM)
            list(APPEND RI_RAYQUERY_SPV ${RI_RAYQUERY_OUT}.spv)
        endif()
        if(RI_SUPPORT_METAL AND RI_SLANGC_METAL_RESULT EQUAL 0)
            set(RI_RAYQUERY_REFLECTION "${RI_RAYQUERY_SHADER}.metal.reflection-v1.json")
            add_custom_command(
                OUTPUT ${RI_RAYQUERY_OUT}.metal
                       ${CMAKE_CURRENT_BINARY_DIR}/${RI_RAYQUERY_REFLECTION}
                COMMAND ${RI_SLANGC} ${RI_RAYQUERY_SLANG}
                        -target metal -DMETAL -matrix-layout-column-major
                        -o ${RI_RAYQUERY_OUT}.metal
                        -reflection-json ${CMAKE_CURRENT_BINARY_DIR}/${RI_RAYQUERY_REFLECTION}
                DEPENDS ${RI_RAYQUERY_SLANG}
                COMMENT "slangc ${RI_RAYQUERY_SHADER}.slang (metal)"
                VERBATIM)
            file(WRITE "${RI_RAYQUERY_OUT}.metal.meta"
                "HPL2_SHADER_ARTIFACT\nversion=1\nformat=msl\nsource=${RI_RAYQUERY_SHADER}.slang\nstage=compute\nentry=compute:csMain\nreflection=${RI_RAYQUERY_REFLECTION}\n")
            list(APPEND RI_RAYQUERY_METAL ${RI_RAYQUERY_OUT}.metal)
        endif()
    endforeach()
    add_executable(ri_rayquery_test ri_rayquery_test.c ${RI_RAYQUERY_SPV})
    target_link_libraries(ri_rayquery_test PRIVATE ri)
    target_compile_definitions(ri_rayquery_test PRIVATE
        RI_TEST_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    if(RI_SUPPORT_VULKAN)
        add_test(NAME ri_rayquery COMMAND ri_rayquery_test)
        set_tests_properties(ri_rayquery PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(RI_RAYQUERY_METAL)
        add_custom_target(ri_rayquery_metal_shaders DEPENDS ${RI_RAYQUERY_METAL})
        add_dependencies(ri_rayquery_test ri_rayquery_metal_shaders)
        add_test(NAME ri_rayquery_metal COMMAND ri_rayquery_test metal)
        set_tests_properties(ri_rayquery_metal PROPERTIES SKIP_RETURN_CODE 77)
    endif()
else()
    message(STATUS "slangc not found: ri_smoke test disabled")
endif()

# ri_smoke_d3d12: the same sequence on the D3D12 backend (Windows). D3D12 consumes a
# DXIL container plus Slang's reflection JSON and the `.meta` envelope that names it
# (ri_shader_artifact.h); the command line and the three file names are those of
# Soma's DXIL shader rule (premake/slang.lua). slangc needs dxcompiler.dll + dxil.dll
# next to it (or on PATH) to emit signed DXIL.
if(RI_SUPPORT_D3D12)
    if(RI_SLANGC)
        set(RI_SMOKE_DXIL_DIR "${CMAKE_CURRENT_BINARY_DIR}/d3d12")
        file(MAKE_DIRECTORY "${RI_SMOKE_DXIL_DIR}")
        set(RI_SMOKE_DXIL "${RI_SMOKE_DXIL_DIR}/ri_smoke.dxil")
        set(RI_SMOKE_DXIL_REFLECTION "ri_smoke.dxil.reflection-v1.json")
        add_custom_command(
            OUTPUT ${RI_SMOKE_DXIL} ${RI_SMOKE_DXIL_DIR}/${RI_SMOKE_DXIL_REFLECTION}
            COMMAND ${RI_SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
                    -target dxil -profile sm_6_6 -matrix-layout-column-major -DDXIL
                    -entry csMain -stage compute -o ${RI_SMOKE_DXIL}
                    -reflection-json ${RI_SMOKE_DXIL_DIR}/${RI_SMOKE_DXIL_REFLECTION}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/ri_smoke.slang
            COMMENT "slangc ri_smoke.slang (dxil)"
            VERBATIM)
        file(WRITE "${RI_SMOKE_DXIL}.meta"
            "HPL2_SHADER_ARTIFACT\nversion=1\nformat=dxil\nsource=ri_smoke.slang\nstage=compute\nentry=csMain\nreflection=${RI_SMOKE_DXIL_REFLECTION}\n")
        add_executable(ri_smoke_d3d12 ri_smoke_d3d12.c ${RI_SMOKE_DXIL})
        target_link_libraries(ri_smoke_d3d12 PRIVATE ri)
        target_compile_definitions(ri_smoke_d3d12 PRIVATE RI_SMOKE_SHADER_DIR="${RI_SMOKE_DXIL_DIR}")
        add_test(NAME ri_smoke_d3d12 COMMAND ri_smoke_d3d12)
        set_tests_properties(ri_smoke_d3d12 PROPERTIES SKIP_RETURN_CODE 77)
    else()
        message(STATUS "slangc not found: ri_smoke_d3d12 test disabled")
    endif()
endif()

# ri_sampler_create + game-sized bindless block, per backend.
include(ri_sampler_bindless_test.cmake)

# Rasterization and the non-draw commands (blit / fill / clear / timestamps), per backend.
include(ri_raster_commands_test.cmake)
