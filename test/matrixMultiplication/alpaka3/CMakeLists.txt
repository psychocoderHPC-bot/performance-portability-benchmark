add_executable(matMul_alpaka3_test Alpaka3MatrixMultiplicationTest.cpp)
target_link_libraries(matMul_alpaka3_test
    PRIVATE
        matMul_test_lib
        matMul_alpaka3_lib
        GTest::gtest_main
)
ppb_alpaka3_finalize(matMul_alpaka3_test)
gtest_discover_tests(matMul_alpaka3_test TEST_PREFIX "alpaka3.")
