add_executable(matMul_alpaka_test AlpakaMatrixMultiplicationTest.cpp)
target_link_libraries(matMul_alpaka_test
    PRIVATE
        matMul_test_lib
        matMul_alpaka_lib
        GTest::gtest_main
        alpaka::alpaka
)
alpaka_finalize(matMul_alpaka_test)
gtest_discover_tests(matMul_alpaka_test TEST_PREFIX "alpaka.")
