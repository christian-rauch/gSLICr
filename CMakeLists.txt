cmake_minimum_required(VERSION 3.10)

project(gSLICr LANGUAGES CXX)

find_package(Vulkan REQUIRED)
find_program(GLSLC_EXECUTABLE glslc HINTS $ENV{VULKAN_SDK}/bin)
if(NOT GLSLC_EXECUTABLE)
  message(FATAL_ERROR "The shader compiler glslc is required to build the Vulkan shaders")
endif()

IF(MSVC_IDE)
  set(OpenCV_STATIC OFF)
  add_definitions(-D_CRT_SECURE_NO_WARNINGS)
  add_definitions(-DUSING_CMAKE=1)
ELSE(MSVC_IDE)
  set(CFLAGS_WARN "-Wall -Wextra -Wno-unused-parameter -Wno-strict-aliasing")
  set(CMAKE_CXX_FLAGS "-fPIC -O3 -march=native ${CFLAGS_WARN} ${CMAKE_CXX_FLAGS}")
ENDIF(MSVC_IDE)

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})
add_subdirectory(ORUtils)

set(GSLICR_LIB
gSLICr_Lib/engines/gSLICr_core_engine.h
gSLICr_Lib/engines/gSLICr_seg_engine.h
gSLICr_Lib/engines/gSLICr_seg_engine_shared.h
gSLICr_Lib/engines/gSLICr_seg_engine_Vulkan.h
gSLICr_Lib/engines/gSLICr_core_engine.cpp
gSLICr_Lib/engines/gSLICr_seg_engine.cpp
gSLICr_Lib/engines/gSLICr_seg_engine_Vulkan.cpp
gSLICr_Lib/objects/gSLICr_settings.h
gSLICr_Lib/objects/gSLICr_spixel_info.h
gSLICr_Lib/gSLICr_defines.h
gSLICr_Lib/gSLICr.h
ORUtils/VulkanBuffer.h
ORUtils/VulkanContext.h
ORUtils/VulkanContext.cpp
)

# compile the shaders to SPIR-V, which is embedded into the library
set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/gSLICr_Lib/shaders)
set(SPIRV_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SPIRV_DIR})
foreach(SHADER
    cvt_img_space
    init_cluster_centers
    assign_pixels
    update_cluster_centers
    enforce_connectivity
    draw_segmentation_result)
  add_custom_command(
    OUTPUT ${SPIRV_DIR}/${SHADER}.comp.inc
    COMMAND ${GLSLC_EXECUTABLE} --target-env=vulkan1.1 -O -Werror -mfmt=num
            -o ${SPIRV_DIR}/${SHADER}.comp.inc ${SHADER_DIR}/${SHADER}.comp
    DEPENDS ${SHADER_DIR}/${SHADER}.comp ${SHADER_DIR}/common.glsl ${SHADER_DIR}/pixels.glsl ${SHADER_DIR}/clusters.glsl
    COMMENT "Compiling shader ${SHADER}.comp"
    VERBATIM
  )
  list(APPEND GSLICR_LIB ${SPIRV_DIR}/${SHADER}.comp.inc)
endforeach()

SOURCE_GROUP(engines FILES ${GSLICR_LIB})

add_library(gSLICr_lib ${GSLICR_LIB})
target_compile_features(gSLICr_lib PUBLIC cxx_std_11)
set_target_properties(gSLICr_lib
  PROPERTIES POSITION_INDEPENDENT_CODE ON
)
target_include_directories(gSLICr_lib PRIVATE ${SPIRV_DIR})
target_link_libraries(gSLICr_lib PRIVATE Vulkan::Vulkan)

add_executable(demo demo.cpp)
target_link_libraries(demo gSLICr_lib ${OpenCV_LIBS})

# unit tests
include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  if(TARGET GTest::gtest_main)
    set(GTEST_TARGETS GTest::gtest_main)
  else()
    set(GTEST_TARGETS GTest::GTest GTest::Main)
  endif()

  foreach(TEST_NAME orutils shared cpu gpu)
    add_executable(test_${TEST_NAME} test/test_${TEST_NAME}.cpp)
    target_link_libraries(test_${TEST_NAME} gSLICr_lib ${OpenCV_LIBS} ${GTEST_TARGETS})
    target_compile_definitions(test_${TEST_NAME} PRIVATE
      GSLICR_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data"
      GSLICR_SAMPLE_IMAGE="${CMAKE_CURRENT_SOURCE_DIR}/sample.bmp"
    )
    add_test(NAME test_${TEST_NAME} COMMAND test_${TEST_NAME})
  endforeach()

  # run time of the segmentation, not part of the tests
  add_executable(benchmark_gpu test/benchmark_gpu.cpp)
  target_link_libraries(benchmark_gpu gSLICr_lib ${OpenCV_LIBS})
  target_compile_definitions(benchmark_gpu PRIVATE
    GSLICR_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data"
    GSLICR_SAMPLE_IMAGE="${CMAKE_CURRENT_SOURCE_DIR}/sample.bmp"
  )

  # the shaders do not fuse multiplications and additions, so the CPU implementation must not do it either
  if(NOT MSVC)
    target_compile_options(test_gpu PRIVATE -ffp-contract=off)
    target_compile_options(benchmark_gpu PRIVATE -ffp-contract=off)
  endif()
endif()

include(GNUInstallDirs)

# install library
install(TARGETS gSLICr_lib EXPORT ${PROJECT_NAME}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

# install header file hierarchy
file(GLOB_RECURSE HEADER_FILES RELATIVE ${CMAKE_SOURCE_DIR} *.h)
list(FILTER HEADER_FILES EXCLUDE REGEX "^test/")
list(FILTER HEADER_FILES EXCLUDE REGEX "VulkanContext.h$")
foreach(HEADER ${HEADER_FILES})
    string(REGEX MATCH "(.*)[/\\]" DIR ${HEADER})
    install(FILES ${HEADER} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}/${DIR})
endforeach()

target_include_directories(gSLICr_lib PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/>"
    "$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}>/${PROJECT_NAME}/gSLICr_Lib/")

# export library
install(EXPORT ${PROJECT_NAME}
    DESTINATION share/${PROJECT_NAME}/cmake
    FILE ${PROJECT_NAME}Targets.cmake
)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
"include(CMakeFindDependencyMacro)
find_dependency(Vulkan)
include(\${CMAKE_CURRENT_LIST_DIR}/${PROJECT_NAME}Targets.cmake)
")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  DESTINATION share/${PROJECT_NAME}/cmake
)

# package manifest, used by ROS tools to find the package
install(FILES package.xml LICENCE DESTINATION share/gslicr)
