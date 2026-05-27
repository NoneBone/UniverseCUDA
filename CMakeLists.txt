cmake_minimum_required(VERSION 3.20.0)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda-12.8/bin/nvcc")

project(universe_cuda_best_practice VERSION 0.1.0 LANGUAGES CUDA CXX C)
# set(CUDA_GDB_PATH "/usr/local/cuda-12.8/bin/cuda-gdb" CACHE STRING "Path to cuda-gdb")

set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    string(APPEND CMAKE_CUDA_FLAGS " -G -O0 -g")
endif()

find_package(CUDAToolkit)
add_subdirectory(1_cuda_reduce_study)
add_subdirectory(2_cuda_sgemm_study)
add_subdirectory(3_kernel_profiling_guide)
add_subdirectory(4_tensor_core_wmma)
add_subdirectory(5_mma_and_swizzle)
add_subdirectory(6_cutlass_study)