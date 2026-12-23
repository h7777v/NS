cmake_minimum_required(VERSION 3.24)

project(NS VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED COMPONENTS glslc)
find_package(SDL3 REQUIRED CONFIG)
find_package(Python3 REQUIRED COMPONENTS Development.Embed)

option(NS_FP64 "Use double precision" OFF)
option(NS_VIEWER "Build SDL3/Vulkan viewer" OFF)
option(NS_SERVER "Build full server pipeline" OFF)

add_executable(ns
    src/cpu/main.cpp
    src/gpu/vulkan_backend.cpp
)

if(NS_VIEWER)
    target_sources(ns PRIVATE src/cpu/viewer.cpp)
    target_compile_definitions(ns PRIVATE NS_VIEWER)
    target_link_libraries(ns PRIVATE SDL3::SDL3)
    add_custom_command(TARGET ns POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SDL3::SDL3>" "$<TARGET_FILE_DIR:ns>"
        VERBATIM
    )
endif()

target_include_directories(ns PRIVATE
    src
)

target_link_libraries(ns PRIVATE
    Vulkan::Vulkan
)

set(NS_SHADER_DEFS)
if(NS_FP64)
    list(APPEND NS_SHADER_DEFS -DNS_FP64)
    target_compile_definitions(ns PRIVATE NS_FP64)
endif()

set(NS_PYTHON
    src/cpu/voxelizer.py
)

set(NS_SHADERS
    src/shaders/res.comp
    src/shaders/solve.comp
    src/shaders/area.comp
)

if(NS_VIEWER)
    list(APPEND NS_SHADERS
        src/shaders/snapshot.comp
        src/shaders/range.comp
        src/shaders/streamline.comp
        src/shaders/render.vert
        src/shaders/render.frag
        src/shaders/line.vert
        src/shaders/line.frag
        src/shaders/particle.vert
        src/shaders/particle.frag
        src/shaders/domain.vert
        src/shaders/badmark.vert
        src/shaders/colorbar.vert
        src/shaders/colorbar.frag
        src/shaders/background.vert
        src/shaders/background.frag
        src/shaders/triad.vert
        src/shaders/surface.vert
        src/shaders/surface.frag
        src/shaders/slice.frag
        src/shaders/overlay.vert
        src/shaders/overlay.frag
    )
endif()

set(NS_SHADER_OUTPUTS)

foreach(SHADER IN LISTS NS_SHADERS)
    get_filename_component(NAME "${SHADER}" NAME)

    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/${NAME}.spv"
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND Vulkan::glslc
            --target-env=vulkan1.3
            ${NS_SHADER_DEFS}
            "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER}"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/${NAME}.spv"
        DEPENDS "${SHADER}"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/types.glsl"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/grid.glsl"
        VERBATIM
    )

    list(APPEND NS_SHADER_OUTPUTS
        "${CMAKE_CURRENT_BINARY_DIR}/shaders/${NAME}.spv"
    )
endforeach()

add_custom_target(ns_shaders DEPENDS ${NS_SHADER_OUTPUTS})
add_dependencies(ns ns_shaders)

target_compile_definitions(ns PRIVATE
    NS_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}/shaders"
)

set(NS_PYTHON_OUTPUTS)

foreach(PYTHON IN LISTS NS_PYTHON)
    get_filename_component(NAME "${PYTHON}" NAME)

    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/python/${NAME}"
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/python"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/${PYTHON}"
            "${CMAKE_CURRENT_BINARY_DIR}/python/${NAME}"
        DEPENDS "${PYTHON}"
        VERBATIM
    )

    list(APPEND NS_PYTHON_OUTPUTS
        "${CMAKE_CURRENT_BINARY_DIR}/python/${NAME}"
    )
endforeach()

add_custom_target(ns_python DEPENDS ${NS_PYTHON_OUTPUTS})
add_dependencies(ns ns_python)

add_library(ray SHARED
    src/cpu/ray.c
)

add_library(voxelizer STATIC
    src/cpu/voxelizer.c
)

target_compile_definitions(voxelizer PRIVATE
    NS_PYTHON_DIR="${CMAKE_CURRENT_BINARY_DIR}/python"
    NS_VOXELIZER_BIN="$<TARGET_FILE:ray>"
)

target_link_libraries(voxelizer PRIVATE Python3::Python)

target_link_libraries(ns PRIVATE voxelizer)
add_dependencies(ns ray ns_python)