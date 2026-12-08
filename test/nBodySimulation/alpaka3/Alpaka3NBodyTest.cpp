#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "NBodyTest.h"
#include "nBodySimulation/alpaka3/Impl_Alpaka3.h"
#include "nBodySimulation/alpaka3/Impl_Alpaka3Simd.h"

TEST_P(NBodyTest, ImplAlpaka3_Implementation)
{
    const int size = GetParam();
    this->runTest<ppb::ImplAlpaka3<float>>(size);
}

TEST_P(NBodyTest, ImplAlpaka3Simd_Implementation)
{
    const int size = GetParam();
    this->runTest<ppb::ImplAlpaka3Simd<float>>(size);
}

TEST_F(NBodyEnergyTest, ImplAlpaka3_EnergyConservation)
{
    this->runEnergyConservationTest<ppb::ImplAlpaka3<float>>();
}

TEST_F(NBodyEnergyTest, ImplAlpaka3Simd_EnergyConservation)
{
    this->runEnergyConservationTest<ppb::ImplAlpaka3Simd<float>>();
}

INSTANTIATE_TEST_SUITE_P(BySize, NBodyTest, ::testing::Values(10, 100, 1000));
