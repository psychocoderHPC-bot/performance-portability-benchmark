cmake_minimum_required(VERSION 3.22)
project(performance_portability_benchmark VERSION 1.0 LANGUAGES CXX)

include(CheckLanguage)

check_language(CUDA)
if (CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit QUIET)
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "" FORCE)
    if (CUDAToolkit_FOUND)
        message(STATUS "CUDA language enabled and CUDAToolkit found")
    else ()
        message(WARNING "CUDA compiler available but CUDAToolkit not found")
    endif ()
else ()
    message(STATUS "CUDA language not available with current toolchain")
endif ()
message(STATUS "Set default value of PPB_ENABLE_CUDA to ${CUDAToolkit_FOUND}")

check_language(HIP)
if (CMAKE_HIP_COMPILER)
    enable_language(HIP)
    find_package(HIP QUIET)
    set(CMAKE_HIP_ARCHITECTURES "native" CACHE STRING "" FORCE)
    if (HIP_FOUND)
        message(STATUS "HIP language enabled and HIP package found")
    else ()
        message(WARNING "HIP compiler available but HIP package not found")
    endif ()
else ()
    message(STATUS "HIP language not available with current toolchain")
endif ()
message(STATUS "Set default value of PPB_ENABLE_HIP to ${HIP_FOUND}")

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

#######################################################
# Overall Options
#######################################################
include(CMakeDependentOption)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build (Debug or Release)" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(PPB_LOGGING_LEVEL_LIST "TRACE" "DEBUG" "INFO" "WARN" "ERROR" "CRITICAL" "OFF")
set(PPB_LOGGING_LEVEL "INFO" CACHE STRING "Set the Logging level, default (INFO), available options: TRACE, DEBUG, INFO, WARN, ERROR, CRITICAL, OFF")
set_property(CACHE PPB_LOGGING_LEVEL PROPERTY STRINGS ${PPB_LOGGING_LEVEL_LIST})
# Convert the logging level string to its corresponding number
list(FIND PPB_LOGGING_LEVEL_LIST ${PPB_LOGGING_LEVEL} PPB_LOGGING_LEVEL_INDEX)
if (${PPB_LOGGING_LEVEL_INDEX} EQUAL -1)
    message(FATAL_ERROR "Invalid logging level: ${PPB_LOGGING_LEVEL}")
endif ()
add_compile_definitions(SPDLOG_ACTIVE_LEVEL=${PPB_LOGGING_LEVEL_INDEX})

option(PPB_ENABLE_OnlyKernelRuntime "Only measures the actual GPU Kernel runtime, but not memory transfers, etc." OFF)
option(PPB_PROFILING "Build for kernel profiling (ncu): every executable runs a single input exactly once" OFF)
option(PPB_ENABLE_LIKWID "Instrument the main kernels with the LIKWID marker API (see src/common/Marker.h)" OFF)
cmake_dependent_option(PPB_ENABLE_NVTX
        "Name the marked kernel regions for Nsight Compute/Systems with NVTX (see src/common/Marker.h)"
        ON "PPB_PROFILING" OFF)
set(PPB_PROFILING_MATMUL_SIZE 4096 CACHE STRING
        "Matrix size the matrix multiplication runs in profiling mode. 4096 keeps every profiler at a few tens of milliseconds per kernel; larger sizes show the memory hierarchy the kernels run into")
option(PPB_PROFILING_DEVICE_DEBUG
        "Add -G to the profiling build. Off on purpose: -G turns off every device optimization, so the profiled program is no longer the program under study" OFF)

option(PPB_ENABLE_OpenACC "Enable OpenACC Target" OFF)
option(PPB_ENABLE_OpenMP "Enable OpenMP Target" OFF)
option(PPB_ENABLE_Stdpar "Enable ISO C++ Standard Parallelism (stdpar) Target" OFF)
option(PPB_ENABLE_AdaptiveCpp "Enable AdaptiveCPP Target" OFF)
option(PPB_ENABLE_Vulkan "Enable Vulkan-Kompute Target" OFF)
option(PPB_ENABLE_Slang_Vulkan "Enable Slang-Vulkan Target" OFF)
option(PPB_ENABLE_Slang_Cuda "Enable Slang-Cuda Target" OFF)
option(PPB_ENABLE_OpenCL "Enable OpenCL Targets" OFF)
option(PPB_ENABLE_Boost "Enable Boost::Compute Target (requires OpenCL)" OFF)
option(PPB_ENABLE_Kokkos "Enable Kokkos Target" OFF)
option(PPB_ENABLE_Raja "Enable RAJA Target" OFF)
option(PPB_ENABLE_CUDA "Enable Cuda and Thrust Targets" ${CUDAToolkit_FOUND})
option(PPB_ENABLE_HIP "Enable Hip Targets" ${HIP_FOUND})
option(PPB_ENABLE_Metal "Enable MetalCpp (Only on macOS!)" OFF)
option(PPB_ENABLE_Alpaka "Enable Alpaka" OFF)
option(PPB_ENABLE_Alpaka3 "Enable Alpaka v3" OFF)

option(PPB_ENABLE_VectorAddition "Enable VectorAddition Benchmarks" ON)
option(PPB_ENABLE_MatrixMultiplication "Enable MatrixMultiplication Benchmarks" ON)
option(PPB_ENABLE_NBodySimulation "Enable NBodySimulation Benchmarks" OFF)
option(PPB_ENABLE_PolyhedralGravity "Enable PolyhedralGravity Benchmarks" OFF)
option(PPB_ENABLE_Testing "Enable Testing" ON)

cmake_dependent_option(PPB_ENABLE_NBodySimulation_naive  "Enable naive nBodySimulation"  OFF "PPB_ENABLE_NBodySimulation" OFF)
cmake_dependent_option(PPB_ENABLE_NBodySimulation_cells  "Enable cells nBodySimulation"  OFF "PPB_ENABLE_NBodySimulation" OFF)
cmake_dependent_option(PPB_ENABLE_NBodySimulation_verlet  "Enable verlet nBodySimulation"  OFF "PPB_ENABLE_NBodySimulation" OFF)


set(PPB_FloatType "32" CACHE STRING "Choose the floating point precision (32 or 64 bits)")
set_property(CACHE PPB_FloatType PROPERTY STRINGS "32" "64")

message(STATUS "####################################################")
message(STATUS "Build Type                      ${CMAKE_BUILD_TYPE}")
message(STATUS "Logging Level                   ${PPB_LOGGING_LEVEL}")
message(STATUS "Float Type                      ${PPB_FloatType}")
message(STATUS "Only Kernel Runtime             ${PPB_ENABLE_OnlyKernelRuntime}")
message(STATUS "Profiling Mode (ncu)            ${PPB_PROFILING}")
message(STATUS "Profiling MatMul Size           ${PPB_PROFILING_MATMUL_SIZE}")
message(STATUS "LIKWID Markers                  ${PPB_ENABLE_LIKWID}")
message(STATUS "NVTX Region Names               ${PPB_ENABLE_NVTX}")
message(STATUS "Device Debug Info (-G)          ${PPB_PROFILING_DEVICE_DEBUG}")
message(STATUS "####################################################")
message(STATUS "Kokkos                          ${PPB_ENABLE_Kokkos}")
message(STATUS "RAJA                            ${PPB_ENABLE_Raja}")
message(STATUS "AdaptiveCpp (needs Boost)       ${PPB_ENABLE_AdaptiveCpp}")
message(STATUS "Vulkan-Kompute                  ${PPB_ENABLE_Vulkan}")
message(STATUS "Slang-Vulkan                    ${PPB_ENABLE_Slang_Vulkan}")
message(STATUS "Slang-CUDA                      ${PPB_ENABLE_Slang_Cuda}")
message(STATUS "OpenACC                         ${PPB_ENABLE_OpenACC}")
message(STATUS "OpenMP                          ${PPB_ENABLE_OpenMP}")
message(STATUS "Stdpar (ISO C++)                ${PPB_ENABLE_Stdpar}")
message(STATUS "OpenCL                          ${PPB_ENABLE_OpenCL}")
message(STATUS "Boost::Compute (needs OpenCL)   ${PPB_ENABLE_Boost}")
message(STATUS "CUDA                            ${PPB_ENABLE_CUDA}")
message(STATUS "HIP                             ${PPB_ENABLE_HIP}")
message(STATUS "Alpaka                          ${PPB_ENABLE_Alpaka}")
message(STATUS "Alpaka3                         ${PPB_ENABLE_Alpaka3}")
message(STATUS "Metal (Apple)                   ${PPB_ENABLE_Metal}")
message(STATUS "####################################################")
message(STATUS "VectorAddition                  ${PPB_ENABLE_VectorAddition}")
message(STATUS "MatrixMultiplication            ${PPB_ENABLE_MatrixMultiplication}")
message(STATUS "PolyhedralGravity               ${PPB_ENABLE_PolyhedralGravity}")
message(STATUS "NBodySimulation                 ${PPB_ENABLE_NBodySimulation}")
message(STATUS " ⮑ Naive                       ${PPB_ENABLE_NBodySimulation_naive}")
message(STATUS " ⮑ LinkedCells                 ${PPB_ENABLE_NBodySimulation_cells}")
message(STATUS " ⮑ VerletLists                 ${PPB_ENABLE_NBodySimulation_verlet}")
message(STATUS "####################################################")
message(STATUS "Testing                         ${PPB_ENABLE_Testing}")
message(STATUS "####################################################")

#######################################################
# Including dependencies needed across multiple targets
#######################################################

if (${PPB_ENABLE_OnlyKernelRuntime})
    add_compile_definitions(PPB_MEASURE_ONLY_KERNEL)
endif ()

# Profiling mode: a kernel profiler replays every launch it sees, so the executables
# are reduced to the single largest input and a single, un-repeated iteration.
# See src/common/Profiling.h for the details.
if (${PPB_PROFILING})
    add_compile_definitions(PPB_PROFILING PPB_PROFILING_MATMUL_SIZE=${PPB_PROFILING_MATMUL_SIZE})
endif ()

# LIKWID marker instrumentation. Only the package is located here; the flags are
# applied in src/CMakeLists.txt so that they reach this project's targets alone.
# Applying them globally would also hit the FetchContent subprojects, and RAJA
# then exports targets that depend on an imported LIKWID target it cannot export.
if (${PPB_ENABLE_LIKWID})
    find_package(LIKWID REQUIRED)
endif ()

# NVTX names every marked region so a profiler can attribute a kernel launch to
# it. The v3 API is header-only and resolves its implementation through dlopen,
# so all that is needed is the header search path; it ships with the CUDA
# toolkit but is a standalone, CUDA-independent library, which is what lets it
# name an OpenCL or Vulkan region as well. As with LIKWID, the flags themselves
# are applied in src/CMakeLists.txt to keep them off the FetchContent
# subprojects.
if (${PPB_ENABLE_NVTX})
    find_path(PPB_NVTX_INCLUDE_DIR
            NAMES nvtx3/nvToolsExt.h
            HINTS ${CUDAToolkit_INCLUDE_DIRS} ${CUDAToolkit_TARGET_DIR}/include
            PATHS /usr/local/cuda/include /usr/include
    )
    if (PPB_NVTX_INCLUDE_DIR)
        message(STATUS "Found NVTX headers at: ${PPB_NVTX_INCLUDE_DIR}")
    else ()
        message(WARNING "nvtx3/nvToolsExt.h not found; disabling PPB_ENABLE_NVTX. "
                "The profiled kernels then carry no region names.")
        set(PPB_ENABLE_NVTX OFF)
    endif ()
endif ()

# Appends the the module path to contain additional CMake modules for this project
# and include everything necessary
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

# We always requires Google Benchmark
include(gbench)
# Definitions for Shading-Based Languages (OpenCL, OpenGL, Slang) to switch between
# single and double precision during compilation
include(float_type)

if (${PPB_ENABLE_Boost} OR ${PPB_ENABLE_AdaptiveCpp})
    # std::random_shuffle was removed in C++17 and deprecated in C++14 - Boost uses it if we don't enable
    # this macro for C++11 usage. Then, Boost uses the modern approach rom the header <random> (compliant with C++17)
    add_compile_definitions(BOOST_COMPUTE_USE_CPP11)
    include(boost)
endif ()

if (${PPB_ENABLE_OpenCL})
    find_package(OpenCL REQUIRED)
    if (APPLE AND TARGET OpenCL::OpenCL)
        # Inject the Homebrew C++ headers into the OpenCL target
        find_path(OpenCL_CXX_INCLUDE_DIR
                NAMES CL/opencl.hpp
                HINTS
                /opt/homebrew/opt/opencl-clhpp-headers/include
                /opt/homebrew/include
                /usr/local/include
                /opt/local/include
        )
        if (OpenCL_CXX_INCLUDE_DIR)
            message(STATUS "Found OpenCL C++ bindings at: ${OpenCL_CXX_INCLUDE_DIR}")
            target_include_directories(OpenCL::OpenCL INTERFACE "${OpenCL_CXX_INCLUDE_DIR}")
        else()
            message(WARNING "Could not find CL/opencl.hpp. Please install opencl-clhpp-headers.")
        endif()
    endif()
    include(compile_opencl)
endif()

if (${PPB_ENABLE_OpenMP})
    find_package(OpenMP REQUIRED)
    include(openmp_offload)
endif ()

if (${PPB_ENABLE_Stdpar})
    include(stdpar_offload)
endif ()

if (${PPB_ENABLE_OpenACC})
    if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
        find_package(OpenACC REQUIRED)
    else ()
        message(FATAL_ERROR "Unsupported Compiler! OpenACC is only supported through the NVIDIA HPC SDK!")
    endif ()
endif ()

if (${PPB_ENABLE_Kokkos})
    include(kokkos)
endif()

if (${PPB_ENABLE_Raja})
    include(raja)
endif()

if (${PPB_ENABLE_AdaptiveCpp})
    if (CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        # icpx compiles the SYCL (acpp) sources natively; provide the configurable
        # ppb_sycl_offload target the acpp CMakeLists link against.
        include(sycl_offload)
    else ()
        include(adaptive_cpp)
    endif ()
endif ()

if (${PPB_ENABLE_Metal})
    include(metal)
endif ()

if (${PPB_ENABLE_Alpaka})
    include(alpaka)
endif ()

if (${PPB_ENABLE_Alpaka3})
    include(alpaka3)
endif ()

# Vulkan Inclusion
if (${PPB_ENABLE_Vulkan})
    include(glm)
    include(compile_vulkan_opengl)
    include(vulkan)
endif ()

if (${PPB_ENABLE_Slang_Cuda} OR ${PPB_ENABLE_Slang_Vulkan})
    include(compile_slang)
endif ()

#######################################################
# Including source subdirectories
#######################################################

add_subdirectory(src)

if (${PPB_ENABLE_Testing})
    enable_testing()
    add_subdirectory(test)
endif ()

