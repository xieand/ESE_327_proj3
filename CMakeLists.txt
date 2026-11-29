cmake_minimum_required(VERSION 3.18)
project(ese327_fnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(ml_common STATIC src/dataset.cpp src/encode.cpp src/eval.cpp src/runner.cpp src/util.cpp)
target_include_directories(ml_common PUBLIC include)

add_executable(dataset_info src/dataset_info.cpp)
target_link_libraries(dataset_info PRIVATE ml_common)

add_library(ml_fnn_cpu STATIC src/fnn_cpu.cpp)
target_link_libraries(ml_fnn_cpu PUBLIC ml_common)

add_executable(fnn_cpu src/fnn_main.cpp)
target_link_libraries(fnn_cpu PRIVATE ml_fnn_cpu)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_data_pipeline tests/data_pipeline.cpp)
  target_link_libraries(test_data_pipeline PRIVATE ml_common)
  add_test(NAME data_pipeline COMMAND test_data_pipeline "${CMAKE_CURRENT_SOURCE_DIR}/data/examples/encoder.csv")

  add_executable(test_fnn_cpu tests/fnn_checks.cpp tests/fnn_math.cpp tests/fnn_training.cpp)
  target_link_libraries(test_fnn_cpu PRIVATE ml_fnn_cpu)
  add_test(NAME fnn_cpu_validation COMMAND test_fnn_cpu "${CMAKE_CURRENT_SOURCE_DIR}/data/examples/xor.csv")
endif()
