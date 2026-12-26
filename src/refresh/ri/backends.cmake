# The backends RI is built with. Included by the RI library and, before it, by the
# game's shader rules (cmake/compileSlang.cmake), which write what these consume.
#
# macOS has Metal alone; Vulkan is for the other platforms.

if(APPLE)
    set(RI_SUPPORT_VULKAN OFF)
    set(RI_SUPPORT_D3D12 OFF)
    set(RI_SUPPORT_METAL ON)
else()
    option(RI_SUPPORT_VULKAN "Build the RI Vulkan backend" ON)
    set(RI_SUPPORT_METAL OFF)
    if(WIN32)
        option(RI_SUPPORT_D3D12 "Build the RI D3D12 backend" ON)
    else()
        set(RI_SUPPORT_D3D12 OFF)
    endif()
endif()

if(NOT RI_SUPPORT_VULKAN AND NOT RI_SUPPORT_METAL AND NOT RI_SUPPORT_D3D12)
    message(FATAL_ERROR "RI needs a backend: turn on RI_SUPPORT_VULKAN or RI_SUPPORT_D3D12")
endif()
