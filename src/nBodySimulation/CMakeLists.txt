set(NBODY_SIMULATION_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(NBODY_SIMULATION_FILES
    NBodySimulation.h
    Particle.h
    CSVFileHandler.h
)

add_library(nbody_lib INTERFACE ${NBODY_SIMULATION_FILES})
target_include_directories(nbody_lib INTERFACE ${PPB_SRC_SOURCE_DIRECTORY} ${NBODY_SIMULATION_ROOT_DIR}/vulkan)
target_link_libraries(nbody_lib INTERFACE benchmark::benchmark common_lib)

if (${PPB_ENABLE_Kokkos})
    add_subdirectory(kokkos)
endif ()

if (${PPB_ENABLE_Raja})
    add_subdirectory(raja)
endif ()

if (${PPB_ENABLE_OpenCL})
    add_subdirectory(opencl)
endif()

if (${PPB_ENABLE_Boost})
    add_subdirectory(boost)
endif()

if (${PPB_ENABLE_AdaptiveCpp})
    add_subdirectory(acpp)
endif()

if (CMAKE_CUDA_COMPILER AND PPB_ENABLE_CUDA)
    add_subdirectory(cuda)
endif ()

if (${PPB_ENABLE_Alpaka})
    add_subdirectory(alpaka)
endif ()

if (${PPB_ENABLE_Alpaka3})
    add_subdirectory(alpaka3)
endif ()

if (${PPB_ENABLE_OpenMP})
    add_subdirectory(openmp)
endif ()

if (${PPB_ENABLE_Stdpar})
    add_subdirectory(stdpar)
endif ()

if (${PPB_ENABLE_Vulkan})
    if (${PPB_ENABLE_NBodySimulation_naive})
        add_subdirectory(vulkan/naive)
    endif ()
    if (${PPB_ENABLE_NBodySimulation_cells})
        add_subdirectory(vulkan/cell_lists)
    endif ()
    if (${PPB_ENABLE_NBodySimulation_verlet})
        add_subdirectory(vulkan/verlet_lists)
    endif ()
endif ()

if (${PPB_ENABLE_Slang_Vulkan} OR ${PPB_ENABLE_Slang_Cuda})
    if (${PPB_ENABLE_NBodySimulation_naive})
        add_subdirectory(slang/naive)
    endif ()
    if (${PPB_ENABLE_NBodySimulation_cells})
        add_subdirectory(slang/cell_lists)
    endif ()
    if (${PPB_ENABLE_NBodySimulation_verlet})
        add_subdirectory(slang/verlet_lists)
    endif ()
endif ()

if (${PPB_ENABLE_OpenACC})
    add_subdirectory(openacc)
endif ()

if (${PPB_ENABLE_HIP})
    add_subdirectory(hip)
endif ()

add_subdirectory(cpp)
