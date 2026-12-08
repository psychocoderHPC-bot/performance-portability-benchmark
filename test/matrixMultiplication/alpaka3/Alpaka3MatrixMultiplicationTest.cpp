#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "MatrixMultiplicationTest.h"
#include "matrixMultiplication/alpaka3/Impl_Alpaka3.h"

TEST_P(MatrixMultiplicationTest, ImplAlpaka3_Implementation)
{
    const int size = GetParam();
    this->runTest<ppb::ImplAlpaka3<float>>(size);
}

INSTANTIATE_TEST_SUITE_P(BySize, MatrixMultiplicationTest, ::testing::Values(2, 10, 32, 50, 64, 512));
