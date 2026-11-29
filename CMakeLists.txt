cmake_minimum_required(VERSION 3.18)
project(ese327_fnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(ml_common STATIC src/dataset.cpp src/encode.cpp src/eval.cpp src/fnn_common.cpp src/runner.cpp src/util.cpp)
target_include_directories(ml_common PUBLIC include)

add_executable(dataset_info src/dataset_info.cpp)
target_link_libraries(dataset_info PRIVATE ml_common)

add_library(ml_fnn_cpu STATIC src/fnn_cpu.cpp)
target_link_libraries(ml_fnn_cpu PUBLIC ml_common)

add_executable(fnn_cpu src/fnn_main.cpp)
target_link_libraries(fnn_cpu PRIVATE ml_fnn_cpu)

option(FNN_ENABLE_CUDA "Build the native CUDA classifier and parity check" OFF)
if(FNN_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(ml_fnn_gpu STATIC src/fnn_gpu.cpp src/fnn_gpu_batch.cu)
  set_target_properties(ml_fnn_gpu PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared)
  target_link_libraries(ml_fnn_gpu PUBLIC ml_common PRIVATE CUDA::cudart CUDA::cublas)

  add_executable(fnn_gpu src/fnn_main.cpp)
  target_compile_definitions(fnn_gpu PRIVATE FNN_USE_CUDA)
  target_link_libraries(fnn_gpu PRIVATE ml_fnn_gpu)
  add_executable(fnn_sweep src/fnn_sweep.cpp)
  target_link_libraries(fnn_sweep PRIVATE ml_fnn_gpu)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(test_data_pipeline tests/data_pipeline.cpp)
  target_link_libraries(test_data_pipeline PRIVATE ml_common)
  add_test(NAME data_pipeline COMMAND test_data_pipeline "${CMAKE_CURRENT_SOURCE_DIR}/data/examples/encoder.csv")

  add_executable(test_fnn_cpu tests/fnn_checks.cpp tests/fnn_math.cpp tests/fnn_training.cpp)
  target_link_libraries(test_fnn_cpu PRIVATE ml_fnn_cpu)
  add_test(NAME fnn_cpu_validation COMMAND test_fnn_cpu "${CMAKE_CURRENT_SOURCE_DIR}/data/examples/xor.csv")

  add_executable(test_fnn_gpu_emu tests/fnn_cuda_checks.cpp src/fnn_gpu.cpp src/fnn_gpu_batch_emu.cpp)
  target_link_libraries(test_fnn_gpu_emu PRIVATE ml_fnn_cpu)
  add_test(NAME fnn_gpu_emulation COMMAND test_fnn_gpu_emu)

  if(FNN_ENABLE_CUDA)
    add_executable(test_fnn_gpu tests/fnn_cuda_checks.cpp)
    target_compile_definitions(test_fnn_gpu PRIVATE FNN_NATIVE_CUDA_TEST)
    target_link_libraries(test_fnn_gpu PRIVATE ml_fnn_gpu ml_fnn_cpu CUDA::cudart)
    add_test(NAME fnn_gpu_native COMMAND test_fnn_gpu)
    set_tests_properties(fnn_gpu_native PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
