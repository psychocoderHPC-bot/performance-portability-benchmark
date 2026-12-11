#include "common/Profiling.h"

#include <benchmark/benchmark.h>

#include "Impl_Alpaka3.h"
#include "Impl_Alpaka3Simd.h"
#include "nBodySimulation/NBodySimulation.h"

BENCHMARK(ppb::NBodySimulation<ppb::ImplAlpaka3<ppb::NBodyBenchmarkConf::float_type>>::benchmark)
    ->Name("NBody-Native")
    ->RangeMultiplier(10)
    ->Range(ppb::NBodyBenchmarkConf::MIN_SIZE, ppb::NBodyBenchmarkConf::MAX_SIZE)
    ->Complexity();

BENCHMARK(ppb::NBodySimulation<ppb::ImplAlpaka3Simd<ppb::NBodyBenchmarkConf::float_type>>::benchmark)
    ->Name("NBody-SimdAlgo")
    ->RangeMultiplier(10)
    ->Range(ppb::NBodyBenchmarkConf::MIN_SIZE, ppb::NBodyBenchmarkConf::MAX_SIZE)
    ->Complexity();

int main(int argc, char** argv)
{
    ppb::NBodyBenchmarkConf::addContext("Alpaka3");
    benchmark::MaybeReenterWithoutASLR(argc, argv);
    ppb::profiling::initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
}
