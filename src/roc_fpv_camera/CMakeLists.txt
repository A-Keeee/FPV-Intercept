cmake_minimum_required(VERSION 3.8)
project(roc_fpv_camera)

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(rotate_sitl_camera src/rotate_sitl_camera.cpp)
target_compile_features(rotate_sitl_camera PRIVATE cxx_std_17)
target_link_libraries(rotate_sitl_camera ${OpenCV_LIBRARIES})
ament_target_dependencies(rotate_sitl_camera cv_bridge rclcpp sensor_msgs)
install(TARGETS rotate_sitl_camera DESTINATION lib/${PROJECT_NAME})

ament_package()
