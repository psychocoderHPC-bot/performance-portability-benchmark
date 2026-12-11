#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <vector>

#include "vectorAdditon/alpaka/Impl_Alpaka.h"

namespace {
    template <typename FloatType>
    class AlpakaVectorAddTest : public ::testing::Test {};

    using FloatTypes = ::testing::Types<float, double>;
    TYPED_TEST_SUITE(AlpakaVectorAddTest, FloatTypes);

    TYPED_TEST(AlpakaVectorAddTest, AddsEveryElementExactly) {
        using FloatType = TypeParam;
        constexpr std::array<std::size_t, 5> sizes{1, 7, 1023, 1024, 1025};

        for (std::size_t const size : sizes) {
            std::vector<FloatType> a(size);
            std::vector<FloatType> b(size);
            for (std::size_t i = 0; i < size; ++i) {
                a[i] = static_cast<FloatType>(i);
                b[i] = static_cast<FloatType>(i + 1);
            }

            ppb::AlpakaImpl<FloatType> impl;
            auto const [result, elapsed] = impl(a, b);
            (void) elapsed;

            ASSERT_EQ(result.size(), size);
            for (std::size_t i = 0; i < size; ++i)
                EXPECT_EQ(result[i], static_cast<FloatType>(2 * i + 1)) << "size=" << size << " index=" << i;
        }
    }
} // namespace
