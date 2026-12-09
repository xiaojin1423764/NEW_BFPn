cmake_minimum_required(VERSION 3.24)
project(figure9_verification LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 120)
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED)
set(NVIDIA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/venv/lib/python3.12/site-packages/nvidia" CACHE PATH "Local NVIDIA Python wheel root")
foreach(package cublas cusparse cufft)
  file(GLOB libraries "${NVIDIA_ROOT}/${package}/lib/lib${package}.so.*")
  list(SORT libraries)
  list(GET libraries 0 library)
  add_library(local_${package} SHARED IMPORTED)
  set_target_properties(local_${package} PROPERTIES IMPORTED_LOCATION "${library}")
  include_directories("${NVIDIA_ROOT}/${package}/include")
endforeach()
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(SOURCE "${ROOT}/docs/projected_boltzmann/solver/cuda/build-integrated/generated_bfp_solver" CACHE PATH "Solver source to compile")
add_executable(bfp_full_metric_solver
  "${SOURCE}/src/main.cu" "${SOURCE}/src/bfpm_solver.cu"
  "${SOURCE}/src/energy_solver.cu" "${SOURCE}/src/collision_integral.cu"
  "${SOURCE}/src/spatial_transport.cu" "${SOURCE}/src/angle_diffusion.cu")
target_include_directories(bfp_full_metric_solver PRIVATE "${SOURCE}/src" "${SOURCE}/include")
target_link_libraries(bfp_full_metric_solver PRIVATE CUDA::cudart local_cublas local_cusparse OpenMP::OpenMP_CXX)
set_target_properties(bfp_full_metric_solver PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
add_executable(test_full_metric_angle
  "${ROOT}/docs/projected_boltzmann/solver/cuda/test_full_metric_angle.cu"
  "${SOURCE}/src/angle_diffusion.cu")
target_include_directories(test_full_metric_angle PRIVATE "${SOURCE}/src")
target_link_libraries(test_full_metric_angle PRIVATE CUDA::cudart local_cublas)
add_executable(test_projected_source
  "${ROOT}/docs/projected_boltzmann/solver/cuda/test_projected_source.cu")
target_link_libraries(test_projected_source PRIVATE CUDA::cudart)
add_executable(test_projected_source_energy
  "${ROOT}/docs/projected_boltzmann/solver/cuda/test_projected_source_energy.cpp")

add_executable(test_full_metric_sine_gpu EXCLUDE_FROM_ALL
  "${CMAKE_CURRENT_SOURCE_DIR}/test_full_metric_sine_gpu.cu"
  "${SOURCE}/src/angle_diffusion.cu")
target_include_directories(test_full_metric_sine_gpu PRIVATE "${SOURCE}/src")
target_link_libraries(test_full_metric_sine_gpu PRIVATE CUDA::cudart local_cublas)
