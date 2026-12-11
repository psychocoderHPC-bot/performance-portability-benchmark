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
option(alpaka_DEP_OMP "Enable the OpenMP dependency for Alpaka" ON)

if(PPB_ENABLE_CUDA)
    set(alpaka_DEP_CUDA ON CACHE BOOL "" FORCE)
else()
    set(alpaka_DEP_CUDA OFF CACHE BOOL "" FORCE)
endif()

if(PPB_ENABLE_HIP)
    set(alpaka_DEP_HIP ON CACHE BOOL "" FORCE)
else()
    set(alpaka_DEP_HIP OFF CACHE BOOL "" FORCE)
endif()

set(PPB_ALPAKA_SOURCE_DIR "" CACHE PATH
    "Existing Alpaka v3 source tree. If empty, the pinned dev_v3.x commit is fetched.")

if(PPB_ALPAKA_SOURCE_DIR)
    add_subdirectory("${PPB_ALPAKA_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/alpaka")
else()
    include(FetchContent)
    FetchContent_Declare(
        alpaka
        GIT_REPOSITORY https://github.com/alpaka-group/alpaka.git
        GIT_TAG f008697fe6c9efc0e7ecad546cf25c93754e8fa9
    )
    FetchContent_MakeAvailable(alpaka)
endif()

if(TARGET alpaka AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(alpaka INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
        $<$<COMPILE_LANGUAGE:CXX>:-mtune=native>
    )
endif()
