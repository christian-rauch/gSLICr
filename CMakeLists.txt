cmake_minimum_required(VERSION 3.10)

# use the default architecture of the CUDA compiler unless CMAKE_CUDA_ARCHITECTURES is set
if(POLICY CMP0104)
  cmake_policy(SET CMP0104 NEW)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES OFF)
endif()

project(gSLICr LANGUAGES CXX)

# Setting the CUDA compiler selects the CUDA implementation
if(CMAKE_CUDA_COMPILER)
  set(GSLICR_DEFAULT_BACKEND CUDA)
else()
  set(GSLICR_DEFAULT_BACKEND VULKAN)
endif()
set(GSLICR_BACKEND ${GSLICR_DEFAULT_BACKEND} CACHE STRING "GPU implementation (VULKAN or CUDA)")
set_property(CACHE GSLICR_BACKEND PROPERTY STRINGS VULKAN CUDA)

if(GSLICR_BACKEND STREQUAL "CUDA")
  enable_language(CUDA)
elseif(GSLICR_BACKEND STREQUAL "VULKAN")
  find_package(Vulkan REQUIRED)
  find_program(GLSLC_EXECUTABLE glslc HINTS $ENV{VULKAN_SDK}/bin)
  if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "The shader compiler glslc is required to build the Vulkan shaders")
  endif()
else()
  message(FATAL_ERROR "Unknown GSLICR_BACKEND '${GSLICR_BACKEND}', use VULKAN or CUDA")
endif()

IF(MSVC_IDE)
  set(OpenCV_STATIC OFF)
  add_definitions(-D_CRT_SECURE_NO_WARNINGS)
  add_definitions(-DUSING_CMAKE=1)
ELSE(MSVC_IDE)
  set(CFLAGS_WARN "-Wall -Wextra -Wno-unused-parameter -Wno-strict-aliasing")
  set(CMAKE_CXX_FLAGS "-fPIC -O3 -march=native ${CFLAGS_WARN} ${CMAKE_CXX_FLAGS}")
ENDIF(MSVC_IDE)

if(APPLE)
  set(CUDA_HOST_COMPILER /usr/bin/clang)
endif(APPLE)

find_package(OpenCV REQUIRED)

if(GSLICR_BACKEND STREQUAL "CUDA")
  include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()
include_directories(${OpenCV_INCLUDE_DIRS})
add_subdirectory(ORUtils)

set(GSLICR_LIB
gSLICr_Lib/engines/gSLICr_core_engine.h
gSLICr_Lib/engines/gSLICr_seg_engine.h
gSLICr_Lib/engines/gSLICr_seg_engine_shared.h
gSLICr_Lib/engines/gSLICr_core_engine.cpp
gSLICr_Lib/engines/gSLICr_seg_engine.cpp
gSLICr_Lib/objects/gSLICr_settings.h
gSLICr_Lib/objects/gSLICr_spixel_info.h
gSLICr_Lib/gSLICr_defines.h
gSLICr_Lib/gSLICr.h
)

if(GSLICR_BACKEND STREQUAL "CUDA")
  list(APPEND GSLICR_LIB
    gSLICr_Lib/engines/gSLICr_seg_engine_GPU.h
    gSLICr_Lib/engines/gSLICr_seg_engine_GPU.cu
  )
else()
  list(APPEND GSLICR_LIB
    gSLICr_Lib/engines/gSLICr_seg_engine_Vulkan.h
    gSLICr_Lib/engines/gSLICr_seg_engine_Vulkan.cpp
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
      find_center_association
      update_cluster_center
      finalize_reduction_result
      enforce_connectivity
      draw_segmentation_result)
    add_custom_command(
      OUTPUT ${SPIRV_DIR}/${SHADER}.comp.inc
      COMMAND ${GLSLC_EXECUTABLE} --target-env=vulkan1.1 -O -Werror -mfmt=num
              -o ${SPIRV_DIR}/${SHADER}.comp.inc ${SHADER_DIR}/${SHADER}.comp
      DEPENDS ${SHADER_DIR}/${SHADER}.comp ${SHADER_DIR}/common.glsl
      COMMENT "Compiling shader ${SHADER}.comp"
      VERBATIM
    )
    list(APPEND GSLICR_LIB ${SPIRV_DIR}/${SHADER}.comp.inc)
  endforeach()
endif()

SOURCE_GROUP(engines FILES ${GSLICR_LIB})

add_library(gSLICr_lib ${GSLICR_LIB})
target_compile_features(gSLICr_lib PUBLIC cxx_std_11)
set_target_properties(gSLICr_lib
  PROPERTIES POSITION_INDEPENDENT_CODE ON
)
if(GSLICR_BACKEND STREQUAL "CUDA")
  set_target_properties(gSLICr_lib PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
else()
  target_compile_definitions(gSLICr_lib PUBLIC COMPILE_WITHOUT_CUDA COMPILE_WITH_VULKAN)
  target_include_directories(gSLICr_lib PRIVATE ${SPIRV_DIR})
  target_link_libraries(gSLICr_lib PRIVATE Vulkan::Vulkan)
endif()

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
  if(GSLICR_BACKEND STREQUAL "VULKAN" AND NOT MSVC)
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
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake "include(CMakeFindDependencyMacro)\n")
if(GSLICR_BACKEND STREQUAL "VULKAN")
  file(APPEND ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake "find_dependency(Vulkan)\n")
endif()
file(APPEND ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  "include(\${CMAKE_CURRENT_LIST_DIR}/${PROJECT_NAME}Targets.cmake)\n")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  DESTINATION share/${PROJECT_NAME}/cmake
)

# package manifest, used by ROS tools to find the package
install(FILES package.xml LICENCE DESTINATION share/gslicr)
