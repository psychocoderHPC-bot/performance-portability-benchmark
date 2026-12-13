#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "MatrixMultiplicationTest.h"
#include "matrixMultiplication/alpaka/Impl_Alpaka.h"

#include <numeric>
#include <vector>

TEST_P(MatrixMultiplicationTest, ImplAlpaka_Implementation)
{
    const int size = GetParam();
    this->runTest<ppb::ImplAlpaka<float>>(size);
}

INSTANTIATE_TEST_SUITE_P(BySize, MatrixMultiplicationTest, ::testing::Values(2, 10, 32, 50, 64, 512));

TEST(AlpakaMatrixMultiplication, NonSquare)
{
    constexpr int m = 2;
    constexpr int n = 3;
    constexpr int k = 4;
    std::vector<float> a(static_cast<std::size_t>(m) * k);
    std::vector<float> b(static_cast<std::size_t>(k) * n);
    std::iota(a.begin(), a.end(), 1.0f);
    std::iota(b.begin(), b.end(), 1.0f);

    ppb::MatrixMultiplicationConfig config{m, n, k};
    ppb::ImplCpp<float> reference;
    ppb::ImplAlpaka<float> implementation;
    auto const [expected, referenceTime] = reference(a, b, config);
    auto const [actual, implementationTime] = implementation(a, b, config);
    EXPECT_THAT(actual, ::testing::Pointwise(::testing::FloatNear(1e-4), expected));
}
