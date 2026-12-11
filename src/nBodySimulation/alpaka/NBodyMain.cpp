#include "common/Profiling.h"

#include <benchmark/benchmark.h>

#include "nBodySimulation/NBodySimulation.h"
#include "nBodySimulation/alpaka/Impl_AlpakaSimd.h"

BENCHMARK(ppb::NBodySimulation<ppb::ImplAlpaka<ppb::NBodyBenchmarkConf::float_type>>::benchmark)
    ->Name("NBody")
    ->RangeMultiplier(10)
    ->Range(ppb::NBodyBenchmarkConf::MIN_SIZE, ppb::NBodyBenchmarkConf::MAX_SIZE)
    ->Complexity();

int main(int argc, char **argv) {
    ppb::NBodyBenchmarkConf::addContext("Alpaka");
    benchmark::MaybeReenterWithoutASLR(argc, argv);
    ppb::profiling::initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
}
