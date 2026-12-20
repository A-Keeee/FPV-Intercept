cmake_minimum_required(VERSION 3.16)
project(uav_ard_mav)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(default_deps_root "/usr/local/opt/uav-ard-mav")
if(NOT EXISTS "${default_deps_root}/opencv-cuda/lib/cmake/opencv4/OpenCVConfig.cmake")
  set(default_deps_root "$ENV{HOME}/.local/opt/uav-ard-mav")
endif()
set(ARD_MAV_DEPS_ROOT "${default_deps_root}" CACHE PATH "Machine-local Jetson dependencies")
set(jetson_default OFF)
if(EXISTS "${ARD_MAV_DEPS_ROOT}/opencv-cuda/lib/cmake/opencv4/OpenCVConfig.cmake")
  set(jetson_default ON)
endif()
# Match the desktop FP16/FP32 engines when the original SDK pair is present.
# Keep Jetson defaults independent of the desktop OpenCV installation.
set(tensorrt_default ${jetson_default})
set(default_tensorrt_root "${ARD_MAV_DEPS_ROOT}/sdk")
set(default_cuda_root "/usr/local/cuda")
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64" AND NOT jetson_default
    AND EXISTS "/usr/local/tensorrt-10.3.0/include/NvInfer.h"
    AND EXISTS "/usr/local/tensorrt-10.3.0/lib/libnvinfer.so"
    AND EXISTS "/usr/local/cuda-12.6/include/cuda_runtime_api.h"
    AND EXISTS "/usr/local/cuda-12.6/lib64/libcudart.so")
  set(tensorrt_default ON)
  set(default_tensorrt_root "/usr/local/tensorrt-10.3.0")
  set(default_cuda_root "/usr/local/cuda-12.6")
endif()
option(ARD_MAV_BUILD_ROS "Build and install the ROS 2 package" ON)
option(ARD_MAV_TENSORRT "Enable TensorRT detection in the ROS node and video player" ${tensorrt_default})
option(ARD_MAV_OPENCV_CUDA "Enable CUDA preprocessing and optical flow for camera and video input" ${jetson_default})

find_package(Threads REQUIRED)
set(ONNXRUNTIME_ROOT "/usr/local" CACHE PATH "ONNX Runtime C++ installation prefix")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}/include" "${ARD_MAV_DEPS_ROOT}/onnxruntime/include"
  PATH_SUFFIXES onnxruntime onnxruntime/core/session REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  HINTS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/lib64" "${ARD_MAV_DEPS_ROOT}/onnxruntime/lib" REQUIRED)
get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)

set(machine_sdk "${ARD_MAV_DEPS_ROOT}/sdk")
if(IS_DIRECTORY "${machine_sdk}/usr/local/cuda-12.6/include")
  set(default_cuda_root "${machine_sdk}/usr/local/cuda-12.6")
endif()
set(CUDA_RUNTIME_ROOT "${default_cuda_root}" CACHE PATH "CUDA toolkit and runtime installation root")

if(ARD_MAV_TENSORRT)
  set(TENSORRT_ROOT "${default_tensorrt_root}" CACHE PATH "TensorRT installation or extracted package root")
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS "${TENSORRT_ROOT}/include" "${TENSORRT_ROOT}/usr/include/${CMAKE_LIBRARY_ARCHITECTURE}")
  find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.10
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
  find_path(CUDA_RUNTIME_INCLUDE_DIR cuda_runtime_api.h HINTS "${CUDA_RUNTIME_ROOT}/include")
  find_library(CUDA_RUNTIME_LIBRARY cudart HINTS "${CUDA_RUNTIME_ROOT}/lib64")
  if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY OR NOT CUDA_RUNTIME_INCLUDE_DIR OR NOT CUDA_RUNTIME_LIBRARY)
    message(FATAL_ERROR "TensorRT and CUDA runtime headers and libraries are required for ARD_MAV_TENSORRT")
  endif()

  function(ard_mav_enable_tensorrt target)
    target_sources(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src/tensorrt_model.cpp")
    target_compile_definitions(${target} PRIVATE ARD_MAV_TENSORRT)
    target_include_directories(${target} SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${CUDA_RUNTIME_INCLUDE_DIR})
    target_link_libraries(${target} PRIVATE ${TENSORRT_LIBRARY} ${CUDA_RUNTIME_LIBRARY})
  endfunction()
endif()

if(ARD_MAV_BUILD_ROS)
  find_package(ament_cmake REQUIRED)
  find_package(ament_index_cpp REQUIRED)
  find_package(rclcpp REQUIRED)
  if(ARD_MAV_OPENCV_CUDA)
    find_package(SDL2 QUIET)
  endif()
endif()

# Isolate CUDA OpenCV from the system OpenCV used by the exported library.
if(ARD_MAV_TENSORRT OR ARD_MAV_OPENCV_CUDA)
  add_subdirectory(cmake/video)
endif()

if(ARD_MAV_BUILD_ROS OR NOT TARGET ard_mav_video)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d dnn videoio highgui)
  add_library(ard_mav_inference STATIC src/onnx_models.cpp)
  target_include_directories(ard_mav_inference PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include> ${OpenCV_INCLUDE_DIRS})
  target_include_directories(ard_mav_inference SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(ard_mav_inference PUBLIC ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY})
  if(ARD_MAV_TENSORRT)
    ard_mav_enable_tensorrt(ard_mav_inference)
  endif()

  add_library(ard_mav_core STATIC src/motion.cpp src/tracker.cpp)
  target_link_libraries(ard_mav_core PUBLIC ard_mav_inference)
endif()

if(NOT TARGET ard_mav_video)
  add_executable(ard_mav_video src/video.cpp)
  target_link_libraries(ard_mav_video PRIVATE ard_mav_core Threads::Threads)
  set_target_properties(ard_mav_video PROPERTIES
    INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}" INSTALL_RPATH_USE_LINK_PATH TRUE)
endif()

if(NOT ARD_MAV_BUILD_ROS)
  return()
endif()

find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(uav_common_msg REQUIRED HINTS "${ARD_MAV_DEPS_ROOT}/uav-common-msg")
if(uav_common_msg_DIR STREQUAL "${ARD_MAV_DEPS_ROOT}/uav-common-msg/share/uav_common_msg/cmake")
  set(common_msg_prefix "${ARD_MAV_DEPS_ROOT}/uav-common-msg")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/uav_common_msg_prefix.dsv"
    "prepend-non-duplicate;AMENT_PREFIX_PATH;${common_msg_prefix}\n"
    "prepend-non-duplicate;LD_LIBRARY_PATH;${common_msg_prefix}/lib\n")
  ament_environment_hooks("${CMAKE_CURRENT_BINARY_DIR}/uav_common_msg_prefix.dsv")
endif()
set(gst_plugins "${ARD_MAV_DEPS_ROOT}/sdk/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/gstreamer-1.0")
if(EXISTS "${gst_plugins}/libgstvideoparsersbad.so")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/uav_ard_mav_gstreamer.dsv"
    "prepend-non-duplicate;GST_PLUGIN_PATH;${gst_plugins}\n")
  ament_environment_hooks("${CMAKE_CURRENT_BINARY_DIR}/uav_ard_mav_gstreamer.dsv")
endif()
if(TARGET ard_mav_video_test)
  install(TARGETS ard_mav_video_test DESTINATION lib/${PROJECT_NAME})
endif()
add_executable(uav_ard_mav src/node.cpp src/video_test.cpp)
if(TARGET ard_mav_video_test)
  target_compile_definitions(uav_ard_mav PRIVATE ARD_MAV_SDL_PREVIEW)
  target_link_libraries(uav_ard_mav ard_mav_video_core SDL2::SDL2)
else()
  target_link_libraries(uav_ard_mav ard_mav_core Threads::Threads)
endif()
ament_target_dependencies(uav_ard_mav ament_index_cpp rclcpp sensor_msgs std_msgs uav_common_msg)
set_target_properties(uav_ard_mav PROPERTIES
  INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}" INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS uav_ard_mav ard_mav_video DESTINATION lib/${PROJECT_NAME})
install(TARGETS ard_mav_inference EXPORT ard_mav_inference_targets ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
if(ARD_MAV_TENSORRT)
  install(DIRECTORY models DESTINATION share/${PROJECT_NAME})
else()
  install(DIRECTORY models DESTINATION share/${PROJECT_NAME} PATTERN "*.engine" EXCLUDE)
endif()
install(FILES phantom12.mp4 DESTINATION share/${PROJECT_NAME} OPTIONAL PERMISSIONS OWNER_READ OWNER_WRITE)
install(FILES README.md DESTINATION share/${PROJECT_NAME} OPTIONAL)



ament_export_targets(ard_mav_inference_targets)
ament_export_dependencies(OpenCV)
ament_package()
