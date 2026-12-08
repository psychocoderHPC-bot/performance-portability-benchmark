#include "common/Profiling.h"

#include <benchmark/benchmark.h>

#include <alpaka/alpaka.hpp>

#include <chrono>
#include <utility>
#include <vector>

#include "alpaka3/Runtime.h"
#include "vectorAdditon/VectorAddition.h"

namespace ppb
{
    /** Alpaka v3 vector addition.
     *
     * The host vectors are wrapped in zero-copy views, the inputs are copied to the device and the
     * addition runs through alpaka's onHost::transform algorithm. Only the kernel launch and its
     * completion are timed; the surrounding copies are excluded.
     */
    /** SIMD element-wise addition used by onHost::transform.
     *
     * nvcc 12.5 cannot use a generic __host__ __device__ lambda as a kernel argument,
     * so the equivalent named functor is used instead.
     */
    struct VAdd
    {
        ALPAKA_FN_ACC auto operator()(
            alpaka::concepts::Simd auto const& a,
            alpaka::concepts::Simd auto const& b) const
        {
            return a + b;
        }
    };

    template<typename FloatType>
    struct Alpaka3Impl
    {
        /** Float type of the implementation, required by the benchmark. */
        using float_type = FloatType;

        Alpaka3Impl()
            : device(alpaka3::makeDevice())
            , queue(alpaka3::makeQueue(device))
        {
        }

        std::pair<std::vector<float_type>, double> operator()(
            const std::vector<float_type>& a,
            const std::vector<float_type>& b)
        {
            using IdxVec = alpaka::Vec<std::size_t, 1u>;
            const std::size_t size = a.size();
            IdxVec const extent{size};

            // Zero-copy host views over the std::vector data.
            auto hostA = alpaka::makeView(alpaka::api::host, a.data(), extent);
            auto hostB = alpaka::makeView(alpaka::api::host, b.data(), extent);

            auto devA = alpaka::onHost::alloc<FloatType>(device, extent);
            auto devB = alpaka::onHost::alloc<FloatType>(device, extent);
            auto devC = alpaka::onHost::alloc<FloatType>(device, extent);

            alpaka::onHost::memcpy(queue, devA, hostA);
            alpaka::onHost::memcpy(queue, devB, hostB);
            alpaka::onHost::wait(queue);

            const auto start = std::chrono::high_resolution_clock::now();
            alpaka::onHost::transform(queue, alpaka3::computeExec, devC, VAdd{}, devA, devB);
            alpaka::onHost::wait(queue);
            const auto end = std::chrono::high_resolution_clock::now();
            const double elapsed_nanoseconds = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

            std::vector<float_type> result(size);
            auto resultView = alpaka::makeView(alpaka::api::host, result.data(), extent);
            alpaka::onHost::memcpy(queue, resultView, devC);
            alpaka::onHost::wait(queue);

            return std::make_pair(std::move(result), elapsed_nanoseconds);
        }

    private:
        alpaka3::Device device;
        alpaka3::Queue queue;
    };

    template class Alpaka3Impl<float>;
    template class Alpaka3Impl<double>;
} // namespace ppb

BENCHMARK(ppb::VectorAddition<ppb::Alpaka3Impl<ppb::VectorAdditionBenchmarkConf::float_type>>::benchmark)
    ->Name("VecAdd")
    ->RangeMultiplier(10)
    ->Range(ppb::VectorAdditionBenchmarkConf::MIN_SIZE, ppb::VectorAdditionBenchmarkConf::MAX_SIZE)
#ifdef PPB_MEASURE_ONLY_KERNEL
    ->UseManualTime()
#endif
    ->Complexity();

int main(int argc, char** argv)
{
    ppb::VectorAdditionBenchmarkConf::addContext("Alpaka3");
    benchmark::MaybeReenterWithoutASLR(argc, argv);
    ppb::profiling::initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
}
