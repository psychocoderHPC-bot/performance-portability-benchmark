#include "common/Profiling.h"

#include <benchmark/benchmark.h>

#include "nBodySimulation/alpaka/Impl_Alpaka.h"
#include "nBodySimulation/alpaka/Impl_AlpakaSimd.h"
#include "nBodySimulation/NBodySimulation.h"

BENCHMARK(ppb::NBodySimulation<ppb::ImplAlpaka<ppb::NBodyBenchmarkConf::float_type>>::benchmark)
    ->Name("NBody-Native")
    ->RangeMultiplier(10)
    ->Range(ppb::NBodyBenchmarkConf::MIN_SIZE, ppb::NBodyBenchmarkConf::MAX_SIZE)
    ->Complexity();

BENCHMARK(ppb::NBodySimulation<ppb::ImplAlpakaSimd<ppb::NBodyBenchmarkConf::float_type>>::benchmark)
    ->Name("NBody-SimdAlgo")
    ->RangeMultiplier(10)
    ->Range(ppb::NBodyBenchmarkConf::MIN_SIZE, ppb::NBodyBenchmarkConf::MAX_SIZE)
    ->Complexity();

int main(int argc, char** argv)
{
    ppb::NBodyBenchmarkConf::addContext("Alpaka");
    benchmark::MaybeReenterWithoutASLR(argc, argv);
    ppb::profiling::initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
}
