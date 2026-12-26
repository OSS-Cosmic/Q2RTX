# ri_raster_test: rasterization (render scopes, draws, depth, viewport convention,
# swapchain) and ri_commands_test: blit / fill / clear / timestamps. Each runs once
# per backend: `<test>` on Vulkan, `<test> metal` on Metal.
#
# ri_raster_test.slang holds several entry points. Vulkan gets one SPIR-V module per
# entry (<name>.<entry>.spv); Metal gets one .metal for the file plus its reflection
# JSON and the `.meta` envelope that lists every stage:entry pair.

if(NOT RI_SLANGC)
    message(STATUS "slangc not found: ri_raster_test / ri_commands_test disabled")
    return()
endif()

set(RI_RASTER_SLANG "${CMAKE_CURRENT_SOURCE_DIR}/ri_raster_test.slang")
set(RI_RASTER_ENTRIES
    vertex:vsInstanced vertex:vsVertex vertex:vsRect vertex:vsDepth
    fragment:psColor fragment:psFragCoord compute:csReadDepth)

if(RI_SUPPORT_VULKAN)
    set(RI_RASTER_SPV)
    foreach(RI_RASTER_ENTRY ${RI_RASTER_ENTRIES})
        string(REPLACE ":" ";" RI_RASTER_PAIR ${RI_RASTER_ENTRY})
        list(GET RI_RASTER_PAIR 0 RI_RASTER_STAGE)
        list(GET RI_RASTER_PAIR 1 RI_RASTER_NAME)
        set(RI_RASTER_OUT "${CMAKE_CURRENT_BINARY_DIR}/ri_raster_test.${RI_RASTER_NAME}.spv")
        add_custom_command(
            OUTPUT ${RI_RASTER_OUT}
            COMMAND ${RI_SLANGC} ${RI_RASTER_SLANG}
                    -target spirv -profile sm_6_6 -emit-spirv-directly
                    -fvk-use-entrypoint-name -matrix-layout-column-major -fvk-use-scalar-layout
                    -entry ${RI_RASTER_NAME} -stage ${RI_RASTER_STAGE} -o ${RI_RASTER_OUT}
            DEPENDS ${RI_RASTER_SLANG}
            COMMENT "slangc ri_raster_test.slang (${RI_RASTER_NAME})"
            VERBATIM)
        list(APPEND RI_RASTER_SPV ${RI_RASTER_OUT})
    endforeach()
endif()

add_executable(ri_raster_test ri_raster_test.c ri_test_common.h ${RI_RASTER_SPV})
target_link_libraries(ri_raster_test PRIVATE ri)
target_compile_definitions(ri_raster_test PRIVATE RI_TEST_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
if(RI_SUPPORT_VULKAN)
    add_test(NAME ri_raster COMMAND ri_raster_test)
    set_tests_properties(ri_raster PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(ri_commands_test ri_commands_test.c ri_test_common.h)
target_link_libraries(ri_commands_test PRIVATE ri)
target_compile_definitions(ri_commands_test PRIVATE RI_TEST_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
if(RI_SUPPORT_VULKAN)
    add_test(NAME ri_commands COMMAND ri_commands_test)
    set_tests_properties(ri_commands PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(RI_SUPPORT_METAL)
    add_test(NAME ri_commands_metal COMMAND ri_commands_test metal)
    set_tests_properties(ri_commands_metal PROPERTIES SKIP_RETURN_CODE 77)

    # RI_SLANGC_METAL_RESULT: the probe in CMakeLists.txt (slangc can emit Metal with
    # -reflection-json).
    if(DEFINED RI_SLANGC_METAL_RESULT AND RI_SLANGC_METAL_RESULT EQUAL 0)
        set(RI_RASTER_METAL "${CMAKE_CURRENT_BINARY_DIR}/ri_raster_test.metal")
        set(RI_RASTER_METAL_REFLECTION "ri_raster_test.metal.reflection-v1.json")
        add_custom_command(
            OUTPUT ${RI_RASTER_METAL} ${CMAKE_CURRENT_BINARY_DIR}/${RI_RASTER_METAL_REFLECTION}
            COMMAND ${RI_SLANGC} ${RI_RASTER_SLANG}
                    -target metal -DMETAL -matrix-layout-column-major
                    -o ${RI_RASTER_METAL}
                    -reflection-json ${CMAKE_CURRENT_BINARY_DIR}/${RI_RASTER_METAL_REFLECTION}
            DEPENDS ${RI_RASTER_SLANG}
            COMMENT "slangc ri_raster_test.slang (metal)"
            VERBATIM)
        string(REPLACE ";" "," RI_RASTER_META_ENTRIES "${RI_RASTER_ENTRIES}")
        file(WRITE "${RI_RASTER_METAL}.meta"
            "HPL2_SHADER_ARTIFACT\nversion=1\nformat=msl\nsource=ri_raster_test.slang\nstage=library\nentry=${RI_RASTER_META_ENTRIES}\nreflection=${RI_RASTER_METAL_REFLECTION}\n")
        add_custom_target(ri_raster_metal_shaders DEPENDS ${RI_RASTER_METAL})
        add_dependencies(ri_raster_test ri_raster_metal_shaders)
        add_test(NAME ri_raster_metal COMMAND ri_raster_test metal)
        set_tests_properties(ri_raster_metal PROPERTIES SKIP_RETURN_CODE 77)
    else()
        message(STATUS "${RI_SLANGC} cannot emit Metal with -reflection-json: "
                       "ri_raster_metal test disabled")
    endif()
endif()
