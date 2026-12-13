message(STATUS "Setting up Alpaka v3")

# Keep the benchmark's Alpaka build limited to the library target.
set(alpaka_TESTS OFF CACHE BOOL "" FORCE)
set(alpaka_DOCS OFF CACHE BOOL "" FORCE)
set(alpaka_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(alpaka_EXAMPLES OFF CACHE BOOL "" FORCE)
set(alpaka_HEADERCHECKS OFF CACHE BOOL "" FORCE)
set(alpaka_CLANG_TIDY OFF CACHE BOOL "" FORCE)
set(alpaka_DEP_HWLOC OFF CACHE STRING "" FORCE)
set(alpaka_DEP_TBB OFF CACHE BOOL "" FORCE)
set(alpaka_DEP_ONEAPI OFF CACHE BOOL "" FORCE)
set(alpaka_DEP_CUDA OFF CACHE BOOL "" FORCE)
set(alpaka_DEP_HIP OFF CACHE BOOL "" FORCE)
set(alpaka_DEP_OMP OFF CACHE BOOL "" FORCE)

# Start with every Alpaka device specification and executor disabled. The
# selected PPB backend below enables exactly one family, which makes the first
# entry of allBackends(enabledDeviceSpecs, enabledExecutors) the desired one.
set(alpaka_HOST_Cpu OFF CACHE BOOL "" FORCE)
set(alpaka_HOST_NumaCpu OFF CACHE BOOL "" FORCE)
set(alpaka_CUDA_NvidiaGpu OFF CACHE BOOL "" FORCE)
set(alpaka_HIP_AmdGpu OFF CACHE BOOL "" FORCE)
set(alpaka_ONEAPI_Cpu OFF CACHE BOOL "" FORCE)
set(alpaka_ONEAPI_IntelGpu OFF CACHE BOOL "" FORCE)
set(alpaka_ONEAPI_NvidiaGpu OFF CACHE BOOL "" FORCE)
set(alpaka_ONEAPI_AmdGpu OFF CACHE BOOL "" FORCE)
set(alpaka_EXEC_CpuSerial OFF CACHE BOOL "" FORCE)
set(alpaka_EXEC_CpuOmpBlocks OFF CACHE BOOL "" FORCE)
set(alpaka_EXEC_CpuTbbBlocks OFF CACHE BOOL "" FORCE)
set(alpaka_EXEC_GpuCuda OFF CACHE BOOL "" FORCE)
set(alpaka_EXEC_GpuHip OFF CACHE BOOL "" FORCE)
set(alpaka_EXEC_OneApi OFF CACHE BOOL "" FORCE)

set(PPB_SYCL_Offload_Target "" CACHE STRING
    "Alpaka oneAPI device target: intel, nvidia, amd, or cpu. Empty disables oneAPI.")

if(PPB_ENABLE_CUDA)
    set(alpaka_DEP_CUDA ON CACHE BOOL "" FORCE)
    set(alpaka_CUDA_NvidiaGpu ON CACHE BOOL "" FORCE)
    set(alpaka_EXEC_GpuCuda ON CACHE BOOL "" FORCE)
elseif(PPB_ENABLE_HIP)
    set(alpaka_DEP_HIP ON CACHE BOOL "" FORCE)
    set(alpaka_HIP_AmdGpu ON CACHE BOOL "" FORCE)
    set(alpaka_EXEC_GpuHip ON CACHE BOOL "" FORCE)
elseif(PPB_SYCL_Offload_Target)
    set(alpaka_DEP_ONEAPI ON CACHE BOOL "" FORCE)
    set(alpaka_EXEC_OneApi ON CACHE BOOL "" FORCE)
    string(TOLOWER "${PPB_SYCL_Offload_Target}" _ppb_oneapi_target)
    if(_ppb_oneapi_target STREQUAL "intel")
        set(alpaka_ONEAPI_IntelGpu ON CACHE BOOL "" FORCE)
    elseif(_ppb_oneapi_target STREQUAL "nvidia")
        set(alpaka_ONEAPI_NvidiaGpu ON CACHE BOOL "" FORCE)
    elseif(_ppb_oneapi_target STREQUAL "amd")
        set(alpaka_ONEAPI_AmdGpu ON CACHE BOOL "" FORCE)
    elseif(_ppb_oneapi_target STREQUAL "cpu")
        set(alpaka_ONEAPI_Cpu ON CACHE BOOL "" FORCE)
    else()
        message(FATAL_ERROR "Unknown PPB_SYCL_Offload_Target=${PPB_SYCL_Offload_Target}; use intel, nvidia, amd, or cpu")
    endif()
else()
    set(alpaka_HOST_Cpu ON CACHE BOOL "" FORCE)
    # CPU builds use the OpenMP block executor, matching the existing CPU
    # benchmark configuration. The serial executor is enabled as well because the
    # O(N) kernels of the n-body benchmark are faster without an OpenMP team for
    # small particle counts.
    set(alpaka_DEP_OMP ON CACHE BOOL "" FORCE)
    set(alpaka_EXEC_CpuOmpBlocks ON CACHE BOOL "" FORCE)
    set(alpaka_EXEC_CpuSerial ON CACHE BOOL "" FORCE)
endif()

set(PPB_ALPAKA_SOURCE_DIR "" CACHE PATH
    "Existing Alpaka v3 source tree. If empty, the pinned Alpaka buffer-reuse commit is fetched.")

if(PPB_ALPAKA_SOURCE_DIR)
    add_subdirectory("${PPB_ALPAKA_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/alpaka")
else()
    include(FetchContent)
    # Alpaka PR #29 (branch rb-reuse-buffer) provides onHost::allocOrReuse and
    # onHost::ReuseBuffer. Pinned to the latest head of that PR.
    FetchContent_Declare(
        alpaka
        GIT_REPOSITORY https://github.com/psychocoderHPC-bot/alpaka.git
        GIT_TAG 9ec33b31b2867caf68a8a3e76e49ad31e9626869
    )
    FetchContent_MakeAvailable(alpaka)
endif()

if(TARGET alpaka AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(alpaka INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
        $<$<COMPILE_LANGUAGE:CXX>:-mtune=native>
    )
endif()
