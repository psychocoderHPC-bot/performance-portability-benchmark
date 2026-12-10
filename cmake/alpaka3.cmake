message(STATUS "Setting up Alpaka v3")

# Alpaka's own option name. OFF leaves the host default executor at cpuSerial
# because CpuOmpBlocks is only supported when OpenMP is available.
# Accept the descriptive spelling as an alias for the Alpaka option.
if (DEFINED alpaka_DEP_OpenMP)
    set(alpaka_DEP_OMP "${alpaka_DEP_OpenMP}" CACHE BOOL
        "Enable the OpenMP dependency for the Alpaka v3 host executor" FORCE)
endif ()
option(alpaka_DEP_OMP "Enable the OpenMP dependency for the Alpaka v3 host executor" ON)

# Alpaka v3 is header-only.  Its CMake package creates the target
# alpaka::alpaka, which collides with the Alpaka v2 target used by the
# existing backend.  Populate the source tree without running its CMake and
# expose it under a distinct target, so both versions can live in one build.
set(PPB_ALPAKA3_SOURCE_DIR "" CACHE PATH
    "Existing Alpaka v3 (dev_v3.x) source tree. If empty, the pinned commit is fetched.")

if (PPB_ALPAKA3_SOURCE_DIR)
    set(alpaka3_SOURCE_DIR "${PPB_ALPAKA3_SOURCE_DIR}")
    message(STATUS "Alpaka v3 source: ${alpaka3_SOURCE_DIR}")
else ()
    include(FetchContent)
    FetchContent_Declare(
        alpaka3
        GIT_REPOSITORY https://github.com/alpaka-group/alpaka.git
        GIT_TAG f008697fe6c9efc0e7ecad546cf25c93754e8fa9
    )
    FetchContent_GetProperties(alpaka3)
    if (NOT alpaka3_POPULATED)
        FetchContent_Populate(alpaka3)
    endif ()
    set(alpaka3_SOURCE_DIR "${alpaka3_SOURCE_DIR}")
    message(STATUS "Alpaka v3 source: ${alpaka3_SOURCE_DIR} (pinned dev_v3.x)")
endif ()

add_library(alpaka3 INTERFACE)
add_library(alpaka3::alpaka ALIAS alpaka3)
target_include_directories(alpaka3 SYSTEM INTERFACE "${alpaka3_SOURCE_DIR}/include")
target_compile_features(alpaka3 INTERFACE cxx_std_20)
target_compile_definitions(alpaka3 INTERFACE
    ALPAKA_CMAKE_TARGET_ALPAKA
    ALPAKA_CMAKE_TARGET_ALPAKA_FINALIZE_CALLED
    ALPAKA_CMAKE_TARGET_HOST
    ALPAKA_CMAKE_TARGET_HOST_FINALIZE_CALLED
    ALPAKA_DISABLE_HWLOC
)

# Select the Alpaka v3 backend from the requested PPB targets.  CMake may
# enable the CUDA language for other backends even when PPB_ENABLE_CUDA is off.
set(PPB_ALPAKA3_WITH_CUDA OFF)
set(PPB_ALPAKA3_WITH_HIP OFF)
if (PPB_ENABLE_CUDA)
    set(PPB_ALPAKA3_WITH_CUDA ON)
elseif (PPB_ENABLE_HIP)
    set(PPB_ALPAKA3_WITH_HIP ON)
endif ()

if (PPB_ALPAKA3_WITH_HIP)
    target_compile_definitions(alpaka3 INTERFACE
        ALPAKA_CMAKE_TARGET_HIP
        ALPAKA_CMAKE_TARGET_HIP_FINALIZE_CALLED
    )
    target_compile_features(alpaka3 INTERFACE cxx_std_20)
endif ()

if (PPB_ALPAKA3_WITH_CUDA)
    target_compile_definitions(alpaka3 INTERFACE
        ALPAKA_CMAKE_TARGET_CUDA
        ALPAKA_CMAKE_TARGET_CUDA_FINALIZE_CALLED
    )
    target_compile_features(alpaka3 INTERFACE cuda_std_20)
    target_compile_options(alpaka3 INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>
    )
    # The Alpaka3 libraries are compiled with nvcc, so every consumer needs the
    # CUDA runtime at link time.  This matters for host-only targets, such as the
    # polyhedral test, that link an Alpaka3 static library but are not compiled
    # as CUDA themselves.
    if (TARGET CUDA::cudart)
        target_link_libraries(alpaka3 INTERFACE CUDA::cudart)
    else ()
        find_package(CUDAToolkit REQUIRED COMPONENTS cudart)
        target_link_libraries(alpaka3 INTERFACE CUDA::cudart)
    endif ()
endif ()

# Alpaka v3 expects every target that includes its headers to be finalized.
# The upstream helper copies sources to compile them with CUDA.  The ppb
# targets contain only their own backend sources, so the source file can be
# compiled with CUDA in place instead of being copied.
function(ppb_alpaka3_finalize target)
    target_link_libraries(${target} PUBLIC alpaka3::alpaka)
    if (PPB_ALPAKA3_WITH_CUDA)
        get_target_property(_ppb_sources ${target} SOURCES)
        foreach (_ppb_source IN LISTS _ppb_sources)
            if (_ppb_source MATCHES "\\.(cpp|cxx|cc)$")
                set_source_files_properties("${_ppb_source}" PROPERTIES LANGUAGE CUDA)
            endif ()
        endforeach ()
        set_target_properties(${target} PROPERTIES
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
        )
    elseif (PPB_ALPAKA3_WITH_HIP)
        get_target_property(_ppb_sources ${target} SOURCES)
        foreach (_ppb_source IN LISTS _ppb_sources)
            if (_ppb_source MATCHES "\\.(cpp|cxx|cc)$")
                set_source_files_properties("${_ppb_source}" PROPERTIES LANGUAGE HIP)
            endif ()
        endforeach ()
        set_target_properties(${target} PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
        )
    else ()
        # Match the Kokkos CPU configuration, which is built with native
        # vectorization enabled.  Without this the scalar and Simd loops are
        # compiled for the generic x86-64 baseline.
        if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target} PRIVATE -march=native -mtune=native)
        endif ()
        # The manual header-only target does not link oneTBB. Disable the TBB
        # executor so Alpaka's default executor cannot select it.
        target_compile_definitions(${target} PRIVATE
            ALPAKA_DISABLE_TBB
            ALPAKA_DISABLE_EXEC_CpuTbbBlocks)
        if (alpaka_DEP_OMP)
            find_package(OpenMP REQUIRED COMPONENTS CXX)
            target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
        else ()
            target_compile_definitions(${target} PRIVATE ALPAKA_DISABLE_EXEC_CpuOmpBlocks)
        endif ()
    endif ()
endfunction()
