cmake_minimum_required(VERSION 3.20)

# CUDA 11.8 predates the installed MSVC 19.40 toolset.  The existing bridge was
# built with the same compatibility override; it must be visible during CMake's
# compiler-identification step, before target-level options exist.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --allow-unsupported-compiler")

project(ihada_argon2_gpu_prototype LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

set(
    UPSTREAM_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../argon2-gpu-upstream"
    CACHE PATH
    "Path to an omos/argon2-gpu source checkout"
)
set(
    BRIDGE_OUTPUT_NAME
    "ihada_argon2_gpu_bridge"
    CACHE STRING
    "Output name for the benchmark bridge DLL"
)

find_package(CUDAToolkit REQUIRED)

add_library(argon2_gpu_common STATIC
    "${UPSTREAM_DIR}/lib/argon2-gpu-common/argon2params.cpp"
    "${UPSTREAM_DIR}/lib/argon2-gpu-common/blake2b.cpp"
)
target_include_directories(argon2_gpu_common PUBLIC
    "${UPSTREAM_DIR}/include"
    "${UPSTREAM_DIR}/include/argon2-gpu-common"
    "${UPSTREAM_DIR}/lib/argon2-gpu-common"
)

set(ARGON2_CUDA_SOURCES
    "${UPSTREAM_DIR}/lib/argon2-cuda/device.cpp"
    "${UPSTREAM_DIR}/lib/argon2-cuda/globalcontext.cpp"
    "${UPSTREAM_DIR}/lib/argon2-cuda/programcontext.cpp"
    "${UPSTREAM_DIR}/lib/argon2-cuda/processingunit.cpp"
)
if(EXISTS "${UPSTREAM_DIR}/lib/argon2-cuda/kernels.cu")
    list(APPEND ARGON2_CUDA_SOURCES "${UPSTREAM_DIR}/lib/argon2-cuda/kernels.cu")
else()
    list(APPEND ARGON2_CUDA_SOURCES "${UPSTREAM_DIR}/lib/argon2-cuda/kernelrunner.cu")
    list(APPEND ARGON2_CUDA_SOURCES "${UPSTREAM_DIR}/lib/argon2-cuda/cudaexception.cpp")
endif()
add_library(argon2_cuda_backend STATIC ${ARGON2_CUDA_SOURCES})
target_compile_definitions(argon2_cuda_backend PUBLIC HAVE_CUDA=1)
target_include_directories(argon2_cuda_backend PUBLIC
    "${UPSTREAM_DIR}/include"
    "${UPSTREAM_DIR}/include/argon2-cuda"
    "${UPSTREAM_DIR}/lib/argon2-cuda"
)
target_compile_options(argon2_cuda_backend PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--allow-unsupported-compiler;--ptxas-options=-v;-lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:/O2>
)
target_link_libraries(argon2_cuda_backend PUBLIC
    argon2_gpu_common
    CUDA::cudart
)

add_library(ihada_argon2_gpu_bridge SHARED argon2_gpu_bridge.cpp)
target_compile_definitions(ihada_argon2_gpu_bridge PRIVATE
    HAVE_CUDA=1
    IHADA_ARGON2_GPU_BRIDGE_EXPORTS=1
)
target_compile_options(ihada_argon2_gpu_bridge PRIVATE /O2)
target_include_directories(ihada_argon2_gpu_bridge PRIVATE
    "${UPSTREAM_DIR}/include"
    "${UPSTREAM_DIR}/include/argon2-cuda"
)
target_link_libraries(ihada_argon2_gpu_bridge PRIVATE
    argon2_cuda_backend
    argon2_gpu_common
    CUDA::cudart
)

set_target_properties(ihada_argon2_gpu_bridge PROPERTIES
    OUTPUT_NAME "${BRIDGE_OUTPUT_NAME}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
