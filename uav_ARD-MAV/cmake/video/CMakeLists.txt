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
add_executable(ard_mav_video
  "${source_dir}/video.cpp"
  "${source_dir}/tracker.cpp"
  "${source_dir}/motion.cpp"
  "${source_dir}/onnx_models.cpp")
target_include_directories(ard_mav_video PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_include_directories(ard_mav_video SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(ard_mav_video PRIVATE ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY} Threads::Threads)
set_target_properties(ard_mav_video PROPERTIES
  INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}" INSTALL_RPATH_USE_LINK_PATH TRUE)

if(ARD_MAV_TENSORRT)
  ard_mav_enable_tensorrt(ard_mav_video)
endif()

if(ARD_MAV_OPENCV_CUDA)
  target_compile_definitions(ard_mav_video PRIVATE ARD_MAV_OPENCV_CUDA)
endif()
