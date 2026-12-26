# ri_sampler_bindless_test: ri_sampler_create plus a game-sized `gBindless` block
# (8192 textures, 4 samplers, 64 structured buffers), once per backend. Included
# from tests/CMakeLists.txt; the shader rules are those of ri_smoke.
if(RI_SLANGC)
    set(RI_SBT_SLANG "${CMAKE_CURRENT_SOURCE_DIR}/ri_sampler_bindless_test.slang")
    if(RI_SUPPORT_VULKAN)
        set(RI_SBT_SPV "${CMAKE_CURRENT_BINARY_DIR}/ri_sampler_bindless_test.spv")
        add_custom_command(
            OUTPUT ${RI_SBT_SPV}
            COMMAND ${RI_SLANGC} ${RI_SBT_SLANG}
                    -target spirv -profile sm_6_6 -emit-spirv-directly
                    -fvk-use-entrypoint-name -matrix-layout-column-major -fvk-use-scalar-layout
                    -entry csMain -stage compute -o ${RI_SBT_SPV}
            DEPENDS ${RI_SBT_SLANG}
            COMMENT "slangc ri_sampler_bindless_test.slang"
            VERBATIM)
    endif()
    add_executable(ri_sampler_bindless_test ri_sampler_bindless_test.c ${RI_SBT_SPV})
    target_link_libraries(ri_sampler_bindless_test PRIVATE ri)
    target_compile_definitions(ri_sampler_bindless_test PRIVATE
        RI_TEST_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    if(RI_SUPPORT_VULKAN)
        add_test(NAME ri_sampler_bindless COMMAND ri_sampler_bindless_test)
        set_tests_properties(ri_sampler_bindless PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    if(RI_SUPPORT_METAL)
        set(RI_SBT_METAL "${CMAKE_CURRENT_BINARY_DIR}/ri_sampler_bindless_test.metal")
        set(RI_SBT_METAL_REFLECTION "ri_sampler_bindless_test.metal.reflection-v1.json")
        # -reflection-json postdates the Metal target; an old slangc has neither.
        execute_process(
            COMMAND ${RI_SLANGC} ${RI_SBT_SLANG}
                    -target metal -DMETAL -matrix-layout-column-major
                    -o ${CMAKE_CURRENT_BINARY_DIR}/ri_sampler_bindless_test_probe.metal
                    -reflection-json ${CMAKE_CURRENT_BINARY_DIR}/ri_sampler_bindless_test_probe.json
            RESULT_VARIABLE RI_SBT_METAL_RESULT
            OUTPUT_QUIET ERROR_QUIET)
        if(RI_SBT_METAL_RESULT EQUAL 0)
            add_custom_command(
                OUTPUT ${RI_SBT_METAL} ${CMAKE_CURRENT_BINARY_DIR}/${RI_SBT_METAL_REFLECTION}
                COMMAND ${RI_SLANGC} ${RI_SBT_SLANG}
                        -target metal -DMETAL -matrix-layout-column-major
                        -o ${RI_SBT_METAL}
                        -reflection-json ${CMAKE_CURRENT_BINARY_DIR}/${RI_SBT_METAL_REFLECTION}
                DEPENDS ${RI_SBT_SLANG}
                COMMENT "slangc ri_sampler_bindless_test.slang (metal)"
                VERBATIM)
            file(WRITE "${RI_SBT_METAL}.meta"
                "HPL2_SHADER_ARTIFACT\nversion=1\nformat=msl\nsource=ri_sampler_bindless_test.slang\nstage=compute\nentry=compute:csMain\nreflection=${RI_SBT_METAL_REFLECTION}\n")
            add_custom_target(ri_sampler_bindless_test_metal_shaders DEPENDS ${RI_SBT_METAL})
            add_dependencies(ri_sampler_bindless_test ri_sampler_bindless_test_metal_shaders)
            add_test(NAME ri_sampler_bindless_metal COMMAND ri_sampler_bindless_test metal)
            set_tests_properties(ri_sampler_bindless_metal PROPERTIES SKIP_RETURN_CODE 77)
        else()
            message(STATUS "${RI_SLANGC} cannot emit Metal with -reflection-json: "
                           "ri_sampler_bindless_metal test disabled")
        endif()
    endif()
else()
    message(STATUS "slangc not found: ri_sampler_bindless test disabled")
endif()
