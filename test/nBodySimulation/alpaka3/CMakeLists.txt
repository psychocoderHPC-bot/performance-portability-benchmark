add_executable(nbody_alpaka3_test Alpaka3NBodyTest.cpp)
target_link_libraries(nbody_alpaka3_test
    PRIVATE
        nbody_test_lib
        nbody_alpaka3_lib
        GTest::gtest_main
)
ppb_alpaka3_finalize(nbody_alpaka3_test)
gtest_discover_tests(nbody_alpaka3_test TEST_PREFIX "alpaka3.")
