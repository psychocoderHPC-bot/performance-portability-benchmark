#include "common/Marker.h"

#include "Impl_Alpaka3.h"

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ppb
{
    namespace
    {
        using IdxVec = alpaka::Vec<std::size_t, 1u>;

        /** Column-major C = A * B, A is MxK, B is KxN, C is MxN. */
        template<typename FloatType>
        struct MatMulKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                alpaka::concepts::IMdSpan auto const A,
                alpaka::concepts::IMdSpan auto const B,
                alpaka::concepts::IMdSpan auto C,
                std::size_t M,
                std::size_t N,
                std::size_t K) const
            {
                // nvcc 12.5 ICEs on a structured binding over makeIdxMap; use a named range variable.
                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{IdxVec{M * N}}))
                {
                    const std::size_t flat = idx.x();
                    const std::size_t row = flat % M;
                    const std::size_t col = flat / M;

                    if (row < M && col < N)
                    {
                        FloatType sum = FloatType{0};
                        for (std::size_t k = 0; k < K; ++k)
                            sum += A[row + k * M] * B[k + col * K];
                        C[row + col * M] = sum;
                    }
                }
            }
        };
    } // namespace

    template<typename FloatType>
    ImplAlpaka3<FloatType>::ImplAlpaka3()
        : device(alpaka3::makeDevice())
        , queue(device.makeQueue())
    {
    }

    template<typename FloatType>
    std::pair<std::vector<FloatType>, double> ImplAlpaka3<FloatType>::operator()(
        const std::vector<FloatType>& a,
        const std::vector<FloatType>& b,
        const MatrixMultiplicationConfig& config)
    {
        const std::size_t resultSize = config.m * config.n;
        std::vector<FloatType> result(resultSize, FloatType{0});

        const IdxVec extentA(config.m * config.k);
        const IdxVec extentB(config.k * config.n);
        const IdxVec extentC(config.m * config.n);

        auto hostA = alpaka::makeView(alpaka::api::host, a.data(), extentA);
        auto hostB = alpaka::makeView(alpaka::api::host, b.data(), extentB);

        auto devA = alpaka::onHost::alloc<FloatType>(device, extentA);
        auto devB = alpaka::onHost::alloc<FloatType>(device, extentB);
        auto devC = alpaka::onHost::alloc<FloatType>(device, extentC);

        alpaka::onHost::memcpy(queue, devA, hostA);
        alpaka::onHost::memcpy(queue, devB, hostB);
        alpaka::onHost::wait(queue);

        MatMulKernel<FloatType> kernel;
        const IdxVec chunkSize{256};
        const uint32_t elementsPerThread = alpaka3::elementsPerThread<FloatType>(queue);
        auto frameSpec = alpaka::onHost::FrameSpec{
            alpaka::divCeil(IdxVec{config.m * config.n}, chunkSize * elementsPerThread),
            chunkSize,
            alpaka3::computeExec};

        auto const taskKernel = alpaka::KernelBundle{
            kernel,
            devA,
            devB,
            devC,
            std::size_t(config.m),
            std::size_t(config.n),
            std::size_t(config.k)};

        PPB_MARKER_GPU_START("matmul");
        const auto start = std::chrono::high_resolution_clock::now();
        queue.enqueue(frameSpec, taskKernel);
        alpaka::onHost::wait(queue);
        const auto end = std::chrono::high_resolution_clock::now();
        PPB_MARKER_GPU_STOP("matmul");

        const double elapsed_nanoseconds = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

        auto resultView = alpaka::makeView(alpaka::api::host, result.data(), extentC);
        alpaka::onHost::memcpy(queue, resultView, devC);
        alpaka::onHost::wait(queue);

        return std::make_pair(std::move(result), elapsed_nanoseconds);
    }

    template class ImplAlpaka3<float>;
    template class ImplAlpaka3<double>;
} // namespace ppb
