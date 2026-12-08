#include "common/Marker.h"

#include "Impl_Alpaka3.h"

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ppb
{
    namespace
    {
        using IdxVec = alpaka::Vec<std::size_t, 2u>;
        using FlatIdxVec = alpaka::Vec<std::size_t, 1u>;

        /** Column-major C = A * B, A is MxK, B is KxN, C is MxN.
         *
         * The views carry the two-dimensional extents, so makeIdxMap walks exactly the
         * MxN output elements and no bounds check is required.
         */
        template<typename FloatType, typename T_View>
        struct MatMulKernel
        {
            ALPAKA_FN_ACC void operator()(auto const& acc, T_View const A, T_View const B, T_View C) const
            {
                auto const extents = C.getExtents();
                std::size_t const K = A.getExtents().x();

                // Alpaka views keep the last index dimension contiguous, so the
                // column-major matrix is represented with x = column and y = row.
                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{extents}))
                {
                    auto const col = idx.x();
                    auto const row = idx.y();

                    FloatType sum = FloatType{0};
                    for (std::size_t k = 0; k < K; ++k)
                        sum += A[alpaka::Vec{k, row}] * B[alpaka::Vec{col, k}];
                    C[alpaka::Vec{col, row}] = sum;
                }
            }
        };
    } // namespace

    template<typename FloatType>
    ImplAlpaka3<FloatType>::ImplAlpaka3()
        : device(alpaka3::makeDevice())
        , queue(alpaka3::makeQueue(device))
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

        const IdxVec extentA(config.k, config.m);
        const IdxVec extentB(config.n, config.k);
        const IdxVec extentC(config.n, config.m);

        // The shared benchmark stores matrices column-major. Alpaka keeps the last
        // index dimension contiguous, so the strided dimension is x and the
        // contiguous dimension is y.
        const IdxVec pitchA{config.m * sizeof(FloatType), sizeof(FloatType)};
        const IdxVec pitchB{config.k * sizeof(FloatType), sizeof(FloatType)};
        const IdxVec pitchC{config.m * sizeof(FloatType), sizeof(FloatType)};

        auto hostA = alpaka::makeView(alpaka::api::host, a.data(), extentA, pitchA);
        auto hostB = alpaka::makeView(alpaka::api::host, b.data(), extentB, pitchB);

        auto devAFlat = alpaka::onHost::alloc<FloatType>(device, FlatIdxVec{config.m * config.k});
        auto devBFlat = alpaka::onHost::alloc<FloatType>(device, FlatIdxVec{config.k * config.n});
        auto devCFlat = alpaka::onHost::alloc<FloatType>(device, FlatIdxVec{config.m * config.n});
        auto devA = alpaka::makeView(ALPAKA_TYPEOF(devAFlat)::getApi(), devAFlat.data(), extentA, pitchA);
        auto devB = alpaka::makeView(ALPAKA_TYPEOF(devBFlat)::getApi(), devBFlat.data(), extentB, pitchB);
        auto devC = alpaka::makeView(ALPAKA_TYPEOF(devCFlat)::getApi(), devCFlat.data(), extentC, pitchC);

        alpaka::onHost::memcpy(queue, devA, hostA);
        alpaka::onHost::memcpy(queue, devB, hostB);
        alpaka::onHost::wait(queue);

        using View = decltype(devA);
        MatMulKernel<FloatType, View> kernel;
        auto frameSpec = alpaka::onHost::getFrameSpec(device, alpaka3::computeExec, extentC);

        auto const taskKernel = alpaka::KernelBundle{
            kernel,
            devA,
            devB,
            devC};

        PPB_MARKER_GPU_START("matmul");
        const auto start = std::chrono::high_resolution_clock::now();
        queue.enqueue(frameSpec, taskKernel);
        alpaka::onHost::wait(queue);
        const auto end = std::chrono::high_resolution_clock::now();
        PPB_MARKER_GPU_STOP("matmul");

        const double elapsed_nanoseconds = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

        auto resultView = alpaka::makeView(alpaka::api::host, result.data(), extentC, pitchC);
        alpaka::onHost::memcpy(queue, resultView, devC);
        alpaka::onHost::wait(queue);

        return std::make_pair(std::move(result), elapsed_nanoseconds);
    }

    template class ImplAlpaka3<float>;
    template class ImplAlpaka3<double>;
} // namespace ppb
