#include "common/Profiling.h"

#include <benchmark/benchmark.h>

#include <alpaka/alpaka.hpp>

#include <chrono>
#include <utility>
#include <vector>

#include "common/alpaka/Runtime.h"
#include "vectorAdditon/VectorAddition.h"

namespace ppb {
    /** Alpaka v3 vector addition.
     *
     * The inputs use getMirror: a host view on the host, an allocated device buffer otherwise.
     * The result uses getResultMirror and is copied back only for non-host queues. The addition
     * runs through alpaka's onHost::transform algorithm.
     */
    /** SIMD element-wise addition used by onHost::transform.
     *
     * nvcc 12.5 cannot use a generic __host__ __device__ lambda as a kernel argument,
     * so the equivalent named functor is used instead.
     */
    struct VAdd {
        ALPAKA_FN_ACC auto operator()(alpaka::concepts::Simd auto const &a,
                                      alpaka::concepts::Simd auto const &b) const {
            return a + b;
        }
    };

    template <typename FloatType>
    struct AlpakaImpl {
        /** Float type of the implementation, required by the benchmark. */
        using float_type = FloatType;

        AlpakaImpl() : device(alpakaBackend::makeDevice()), queue(alpakaBackend::makeQueue(device)) {}

        std::pair<std::vector<float_type>, double> operator()(const std::vector<float_type> &a,
                                                              const std::vector<float_type> &b) {
            using IdxVec = alpaka::Vec<std::size_t, 1u>;
            const std::size_t size = a.size();
            IdxVec const extent{size};

            auto mirrorA = ppb::alpakaBackend::getMirror(a, queue);
            auto mirrorB = ppb::alpakaBackend::getMirror(b, queue);

            std::vector<float_type> result(size);
            auto resultMirror = ppb::alpakaBackend::getResultMirror(result, queue, extent);

            const auto start = std::chrono::high_resolution_clock::now();
            alpaka::onHost::transform(queue, alpakaBackend::computeExec, resultMirror, VAdd{}, mirrorA, mirrorB);
            alpaka::onHost::wait(queue);
            const auto end = std::chrono::high_resolution_clock::now();
            const double elapsed_nanoseconds =
                static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

            using QueueApi = ALPAKA_TYPEOF(queue.getApi());
            if constexpr (!(alpaka::api::host == QueueApi{})) {
                auto resultView = alpaka::makeView(alpaka::api::host, result.data(), extent);
                alpaka::onHost::memcpy(queue, resultView, resultMirror);
                alpaka::onHost::wait(queue);
            }
            return std::make_pair(std::move(result), elapsed_nanoseconds);
        }

    private:
        alpakaBackend::Device device;
        alpakaBackend::Queue queue;
    };

    template class AlpakaImpl<float>;
    template class AlpakaImpl<double>;
} // namespace ppb

BENCHMARK(ppb::VectorAddition<ppb::AlpakaImpl<ppb::VectorAdditionBenchmarkConf::float_type>>::benchmark)
    ->Name("VecAdd")
    ->RangeMultiplier(10)
    ->Range(ppb::VectorAdditionBenchmarkConf::MIN_SIZE, ppb::VectorAdditionBenchmarkConf::MAX_SIZE)
#ifdef PPB_MEASURE_ONLY_KERNEL
    ->UseManualTime()
#endif
    ->Complexity();

int main(int argc, char **argv) {
    ppb::VectorAdditionBenchmarkConf::addContext("Alpaka");
    benchmark::MaybeReenterWithoutASLR(argc, argv);
    ppb::profiling::initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
}
