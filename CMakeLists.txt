cmake_minimum_required(VERSION 3.10)

# use the default architecture of the CUDA compiler unless CMAKE_CUDA_ARCHITECTURES is set
if(POLICY CMP0104)
  cmake_policy(SET CMP0104 NEW)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES OFF)
endif()

project(gSLICr LANGUAGES CXX CUDA)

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

include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
include_directories(${OpenCV_INCLUDE_DIRS})
add_subdirectory(ORUtils)

set(GSLICR_LIB
gSLICr_Lib/engines/gSLICr_core_engine.h
gSLICr_Lib/engines/gSLICr_seg_engine.h
gSLICr_Lib/engines/gSLICr_seg_engine_GPU.h
gSLICr_Lib/engines/gSLICr_seg_engine_shared.h
gSLICr_Lib/engines/gSLICr_core_engine.cpp
gSLICr_Lib/engines/gSLICr_seg_engine.cpp
gSLICr_Lib/engines/gSLICr_seg_engine_GPU.cu
gSLICr_Lib/objects/gSLICr_settings.h
gSLICr_Lib/objects/gSLICr_spixel_info.h
gSLICr_Lib/gSLICr_defines.h
gSLICr_Lib/gSLICr.h
)

list(APPEND "-ftree-vectorize")
SOURCE_GROUP(engines FILES ${GSLICR_LIB})

add_library(gSLICr_lib ${GSLICR_LIB} NVTimer.h)
target_link_libraries(gSLICr_lib ${CUDA_LIBRARY})
target_compile_features(gSLICr_lib PUBLIC cxx_std_11)
set_target_properties(gSLICr_lib
  PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON
)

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
    FILE ${PROJECT_NAME}Config.cmake
)

# package manifest, used by ROS tools to find the package
install(FILES package.xml LICENCE DESTINATION share/gslicr)
