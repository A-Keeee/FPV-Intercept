set(opencv_components core imgproc video calib3d dnn videoio)
if(ARD_MAV_OPENCV_CUDA)
  set(ARD_MAV_CUDA_OPENCV_DIR "${ARD_MAV_DEPS_ROOT}/opencv-cuda/lib/cmake/opencv4"
    CACHE PATH "OpenCV CUDA CMake package")
  if(EXISTS "${ARD_MAV_CUDA_OPENCV_DIR}/OpenCVConfig.cmake")
    set(OpenCV_DIR "${ARD_MAV_CUDA_OPENCV_DIR}")
  endif()
  set(CUDA_TOOLKIT_ROOT_DIR "${CUDA_RUNTIME_ROOT}" CACHE PATH "CUDA toolkit used by OpenCV")
  list(APPEND opencv_components cudaarithm cudawarping cudaoptflow)
endif()
find_package(OpenCV REQUIRED COMPONENTS ${opencv_components})

set(source_dir "${PROJECT_SOURCE_DIR}/src")
add_library(ard_mav_video_core STATIC
  "${source_dir}/tracker.cpp"
  "${source_dir}/motion.cpp"
  "${source_dir}/onnx_models.cpp")
target_include_directories(ard_mav_video_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_include_directories(ard_mav_video_core SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(ard_mav_video_core PUBLIC ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY} Threads::Threads)
add_executable(ard_mav_video "${source_dir}/video.cpp")
target_link_libraries(ard_mav_video PRIVATE ard_mav_video_core)
set_target_properties(ard_mav_video PROPERTIES
  INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}" INSTALL_RPATH_USE_LINK_PATH TRUE)

if(ARD_MAV_TENSORRT)
  ard_mav_enable_tensorrt(ard_mav_video_core)
endif()

if(ARD_MAV_OPENCV_CUDA)
  target_compile_definitions(ard_mav_video_core PUBLIC ARD_MAV_OPENCV_CUDA)
endif()

if(ARD_MAV_BUILD_ROS AND ARD_MAV_OPENCV_CUDA)
  if(TARGET SDL2::SDL2)
    add_executable(ard_mav_video_test "${source_dir}/video_test.cpp")
    target_compile_definitions(ard_mav_video_test PRIVATE ARD_MAV_SDL_PREVIEW ARD_MAV_VIDEO_TEST_MAIN)
    target_link_libraries(ard_mav_video_test PRIVATE ard_mav_video_core SDL2::SDL2
      ament_index_cpp::ament_index_cpp rclcpp::rclcpp)
    set_target_properties(ard_mav_video_test PROPERTIES
      INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}" INSTALL_RPATH_USE_LINK_PATH TRUE)
  else()
    message(STATUS "SDL2 unavailable: using system OpenCV for ROS camera and video preview")
  endif()
endif()
