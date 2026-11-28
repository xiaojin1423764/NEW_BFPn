cmake_minimum_required(VERSION 3.18)
project(full_metric_angle LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(full_metric_angle STATIC angle_diffusion.cu)
target_include_directories(full_metric_angle PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(full_metric_angle PUBLIC CUDA::cudart CUDA::cublas)
set_target_properties(full_metric_angle PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(test_full_metric_angle test_full_metric_angle.cu)
target_link_libraries(test_full_metric_angle PRIVATE full_metric_angle)

enable_testing()
add_test(NAME full_metric_angle_host COMMAND test_full_metric_angle --host-only)

add_executable(test_projected_source test_projected_source.cu)
target_link_libraries(test_projected_source PRIVATE CUDA::cudart)
add_executable(test_projected_source_energy test_projected_source_energy.cpp)
add_test(NAME projected_source_energy_host COMMAND test_projected_source_energy)
# This is a GPU regression test; run explicitly on CUDA-capable hosts.

option(BUILD_INTEGRATED_BFP_SOLVER
       "Build the complete paper solver with the full-metric angle replacement" OFF)
set(PAPER_SOLVER_ROOT "/home/xj/BFPn_GPU_Solver" CACHE PATH
    "Read-only path to the existing paper CUDA implementation")

if(BUILD_INTEGRATED_BFP_SOLVER)
  find_package(OpenMP REQUIRED)
  set(GENERATED_PROJECT ${CMAKE_CURRENT_BINARY_DIR}/generated_bfp_solver)
  file(REMOVE_RECURSE ${GENERATED_PROJECT})
  file(MAKE_DIRECTORY ${GENERATED_PROJECT})
  file(COPY ${PAPER_SOLVER_ROOT}/src DESTINATION ${GENERATED_PROJECT})
  file(COPY ${PAPER_SOLVER_ROOT}/include DESTINATION ${GENERATED_PROJECT})
  file(COPY ${PAPER_SOLVER_ROOT}/data DESTINATION ${GENERATED_PROJECT})
  configure_file(angle_diffusion.cu
                 ${GENERATED_PROJECT}/src/angle_diffusion.cu COPYONLY)
  configure_file(angle_diffusion.cuh
                 ${GENERATED_PROJECT}/src/angle_diffusion.cuh COPYONLY)
  configure_file(projected_weights.cuh
                 ${GENERATED_PROJECT}/src/projected_weights.cuh COPYONLY)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -DGENERATED_PROJECT=${GENERATED_PROJECT}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/patch_integrated_sources.cmake
    RESULT_VARIABLE PATCH_RESULT)
  if(NOT PATCH_RESULT EQUAL 0)
    message(FATAL_ERROR "Could not patch the integrated projected solver")
  endif()

  add_executable(bfp_full_metric_solver
    ${GENERATED_PROJECT}/src/main.cu
    ${GENERATED_PROJECT}/src/bfpm_solver.cu
    ${GENERATED_PROJECT}/src/energy_solver.cu
    ${GENERATED_PROJECT}/src/collision_integral.cu
    ${GENERATED_PROJECT}/src/spatial_transport.cu
    ${GENERATED_PROJECT}/src/angle_diffusion.cu
  )
  target_include_directories(bfp_full_metric_solver PRIVATE
    ${GENERATED_PROJECT}/include
    ${GENERATED_PROJECT}/src
  )
  target_link_libraries(bfp_full_metric_solver PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cusparse
    OpenMP::OpenMP_CXX
  )
  set_target_properties(bfp_full_metric_solver PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
  )
endif()
