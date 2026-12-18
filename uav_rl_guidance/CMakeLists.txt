cmake_minimum_required(VERSION 3.8)
project(uav_rl_guidance)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

option(V6_ENABLE_CUDA_EP "Compile explicit ONNX Runtime CUDA Execution Provider support" ON)
set(ONNXRUNTIME_ROOT "/usr/local" CACHE PATH "ONNX Runtime C++ installation prefix")

list(APPEND CMAKE_MODULE_PATH "/usr/share/cmake/geographiclib")
find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(uav_common_msg REQUIRED)
find_package(GeographicLib REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS
    "${ONNXRUNTIME_ROOT}/include"
    "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
    "${ONNXRUNTIME_ROOT}/include/onnxruntime"
    "/usr/include/onnxruntime/core/session"
  REQUIRED)
find_library(ONNXRUNTIME_LIB onnxruntime
  HINTS
    "${ONNXRUNTIME_ROOT}/lib"
    "${ONNXRUNTIME_ROOT}/lib64"
    "${ONNXRUNTIME_ROOT}/lib/aarch64-linux-gnu"
    "${ONNXRUNTIME_ROOT}/lib/x86_64-linux-gnu"
  REQUIRED)

add_executable(uav_rl_guidance src/rl_guidance_v6_node.cpp)
target_include_directories(uav_rl_guidance PUBLIC
  include ${ONNXRUNTIME_INCLUDE_DIR} ${GeographicLib_INCLUDE_DIRS})
target_link_libraries(uav_rl_guidance
  Eigen3::Eigen ${GeographicLib_LIBRARIES} ${ONNXRUNTIME_LIB} Threads::Threads)
target_compile_definitions(uav_rl_guidance PRIVATE
  V6_ENABLE_CUDA_EP=$<BOOL:${V6_ENABLE_CUDA_EP}>)
ament_target_dependencies(uav_rl_guidance
  ament_index_cpp rclcpp builtin_interfaces std_msgs sensor_msgs px4_msgs uav_common_msg)

# Standalone native benchmark for the exact GRU tensor contract.
add_executable(v6_onnx_benchmark src/onnx_gru_benchmark.cpp)
target_include_directories(v6_onnx_benchmark PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(v6_onnx_benchmark PRIVATE ${ONNXRUNTIME_LIB} Threads::Threads)
target_compile_definitions(v6_onnx_benchmark PRIVATE
  V6_ENABLE_CUDA_EP=$<BOOL:${V6_ENABLE_CUDA_EP}>)

install(TARGETS uav_rl_guidance v6_onnx_benchmark
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch)
install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY models/ DESTINATION share/${PROJECT_NAME}/models)
install(DIRECTORY scripts/ DESTINATION share/${PROJECT_NAME}/scripts)
install(FILES README.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_svpn_ttc_controller test/test_svpn_ttc_accel.cpp)
  if(TARGET test_svpn_ttc_controller)
    target_include_directories(test_svpn_ttc_controller PRIVATE include)
    target_link_libraries(test_svpn_ttc_controller Eigen3::Eigen)
  endif()
endif()

ament_package()
