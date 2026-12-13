add_executable(vectorAdd_alpaka_test AlpakaVectorAddTest.cpp)
target_link_libraries(vectorAdd_alpaka_test
    PRIVATE
        vec_lib
        GTest::gtest_main
        alpaka::alpaka
)
alpaka_finalize(vectorAdd_alpaka_test)
gtest_discover_tests(vectorAdd_alpaka_test TEST_PREFIX "alpaka.")
