#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "NBodyTest.h"
#include "nBodySimulation/alpaka/Impl_Alpaka.h"
#include "nBodySimulation/alpaka/Impl_AlpakaSimd.h"

TEST_P(NBodyTest, ImplAlpaka_Implementation)
{
    const int size = GetParam();
    this->runTest<ppb::ImplAlpaka<float>>(size);
}

TEST_P(NBodyTest, ImplAlpakaSimd_Implementation)
{
    const int size = GetParam();
    this->runTest<ppb::ImplAlpakaSimd<float>>(size);
}

TEST_F(NBodyEnergyTest, ImplAlpaka_EnergyConservation)
{
    this->runEnergyConservationTest<ppb::ImplAlpaka<float>>();
}

TEST_F(NBodyEnergyTest, ImplAlpakaSimd_EnergyConservation)
{
    this->runEnergyConservationTest<ppb::ImplAlpakaSimd<float>>();
}

INSTANTIATE_TEST_SUITE_P(BySize, NBodyTest, ::testing::Values(10, 100, 1000));
