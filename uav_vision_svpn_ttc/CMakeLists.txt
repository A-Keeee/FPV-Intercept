cmake_minimum_required(VERSION 3.8)
project(uav_vision_svpn_ttc)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()

list(APPEND CMAKE_MODULE_PATH "/usr/share/cmake/geographiclib")
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(uav_common_msg REQUIRED)
find_package(GeographicLib REQUIRED)
find_package(Eigen3 REQUIRED)

add_executable(uav_vision_svpn_ttc_accel src/uav_vision_svpn_ttc_accel.cpp)
target_include_directories(uav_vision_svpn_ttc_accel PUBLIC
  include
  ${GeographicLib_INCLUDE_DIRS}
)
target_link_libraries(uav_vision_svpn_ttc_accel Eigen3::Eigen ${GeographicLib_LIBRARIES})
ament_target_dependencies(uav_vision_svpn_ttc_accel
  rclcpp builtin_interfaces std_msgs sensor_msgs px4_msgs uav_common_msg
)

install(TARGETS uav_vision_svpn_ttc_accel DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch)
install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY docs/ DESTINATION share/${PROJECT_NAME}/docs)
install(PROGRAMS scripts/check_px4_accel_interface.sh DESTINATION lib/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_svpn_ttc_accel test/test_svpn_ttc_accel.cpp)
  if(TARGET test_svpn_ttc_accel)
    target_include_directories(test_svpn_ttc_accel PRIVATE include)
    target_link_libraries(test_svpn_ttc_accel Eigen3::Eigen)
  endif()
endif()

ament_package()
