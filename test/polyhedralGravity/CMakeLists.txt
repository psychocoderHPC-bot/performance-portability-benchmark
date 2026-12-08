# Copies the test resources into a directory next to the test executable
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/../resources" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")

function(create_polyhedral_test NAME)
    add_executable(polyhedral_${NAME}_test GravityModelTest.cpp TestMain.cpp)

    target_link_libraries(polyhedral_${NAME}_test
            PRIVATE
            GTest::gtest
            GTest::gmock
            polyhedral_${NAME}_lib
    )
    if (PPB_ENABLE_Alpaka3 AND NAME STREQUAL "alpaka3")
        # The test sources contain no Alpaka code; do not compile gtest with nvcc.
        # polyhedral_alpaka3_lib links alpaka3::alpaka PUBLIC, so the include path and
        # C++20 requirement reach the test target through the library.
        # The variant shares the test suite names with the other backends; a prefix keeps
        # the CTest entries distinct and lets `ctest -R alpaka3` select them.
        gtest_discover_tests(polyhedral_${NAME}_test DISCOVERY_MODE POST_BUILD TEST_PREFIX "alpaka3.")
    else ()
        gtest_discover_tests(polyhedral_${NAME}_test DISCOVERY_MODE POST_BUILD)
    endif ()
endfunction()


create_polyhedral_test(cpp)

if (${PPB_ENABLE_CUDA})
    create_polyhedral_test(cuda)
endif ()

if (${PPB_ENABLE_HIP})
    create_polyhedral_test(hip)
endif ()

if (PPB_ENABLE_OpenMP)
    create_polyhedral_test(omp)
endif ()

if (PPB_ENABLE_Stdpar)
    create_polyhedral_test(stdpar)
endif ()

if (${PPB_ENABLE_AdaptiveCpp})
    create_polyhedral_test(acpp)
endif()

if (${PPB_ENABLE_Vulkan})
    create_polyhedral_test(vulkan)
endif ()

if (${PPB_ENABLE_Boost})
    create_polyhedral_test(boost)
endif()

if (${PPB_ENABLE_OpenCL})
    create_polyhedral_test(ocl)
endif()

if (${PPB_ENABLE_Alpaka})
    create_polyhedral_test(alpaka)
endif ()

if (${PPB_ENABLE_Alpaka3})
    create_polyhedral_test(alpaka3)
endif ()

if (${PPB_ENABLE_Kokkos})
    create_polyhedral_test(kokkos)
endif ()

if (${PPB_ENABLE_Raja})
    create_polyhedral_test(raja)
endif ()

if (${PPB_ENABLE_OpenACC})
    create_polyhedral_test(acc)
endif ()

if (${PPB_ENABLE_Slang_Vulkan})
    create_polyhedral_test(slang_vulkan)
endif ()

if (${PPB_ENABLE_Slang_Cuda})
    create_polyhedral_test(slang_cuda)
endif ()