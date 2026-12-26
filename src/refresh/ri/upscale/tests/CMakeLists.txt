# ri_upscale tests: the pure-logic half of the temporal upscaler layer (ports
# of Soma's tests/graphics/temporal_*.cpp). None of them creates a device.

foreach(_ri_upscale_test ri_temporal_camera ri_upscaler_policy ri_reactive_mask_math)
    add_executable(${_ri_upscale_test}_test ${_ri_upscale_test}_test.c)
    set_target_properties(${_ri_upscale_test}_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON)
    target_link_libraries(${_ri_upscale_test}_test PRIVATE ri_upscale)
    add_test(NAME ${_ri_upscale_test} COMMAND ${_ri_upscale_test}_test)
endforeach()
