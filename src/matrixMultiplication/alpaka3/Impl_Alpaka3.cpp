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

        constexpr std::size_t tileSize = 16u;

        /** Column-major C = A * B, A is MxK, B is KxN, C is MxN.
         *
         * The kernel follows the Alpaka SGEMM shared-memory example. The tile load is
         * distributed with makeIdxMap over the actual block threads, so the same kernel
         * also works when a block has a single worker. Each thread keeps its output
         * values in registers while iterating over the k tiles.
         *
         * The views use x = column and y = row because Alpaka keeps the last index
         * dimension contiguous, which is the row for the column-major data.
         */
        template<typename FloatType, typename T_View>
        struct MatMulKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                T_View const A,
                T_View const B,
                T_View C) const
            {
                using namespace alpaka;

                // The pinned Alpaka v3 version does not expose acc[frame::extent].
                // The frame extent is the compile-time tile size used by the host.
                constexpr auto frameExtentMD = CVec<std::size_t, tileSize, tileSize>{};

                using IndexType = typename ALPAKA_TYPEOF(C.getExtents())::index_type;
                std::size_t const K = A.getExtents()[0];

                for(auto tileOffsetMD : onAcc::makeIdxMap(
                        acc,
                        onAcc::worker::blocksInGrid,
                        IdxRange{
                            ALPAKA_TYPEOF(C.getExtents())::fill(0),
                            C.getExtents(),
                            frameExtentMD}))
                {
                    auto sharedATile = onAcc::declareSharedMdArray<FloatType, uniqueId()>(acc, frameExtentMD);
                    auto sharedBTile = onAcc::declareSharedMdArray<FloatType, uniqueId()>(acc, frameExtentMD);
                    auto sharedCTile = onAcc::declareSharedMdArray<FloatType, uniqueId()>(acc, frameExtentMD);

                    for(auto outIdx : onAcc::makeIdxMap(
                            acc,
                            onAcc::worker::threadsInBlock,
                            IdxRange{frameExtentMD}))
                        sharedCTile[outIdx] = FloatType{0};

                    for(IndexType chunkOffset = 0; chunkOffset < K; chunkOffset += frameExtentMD[0])
                    {
                        for(auto tileElem : onAcc::makeIdxMap(
                                acc,
                                onAcc::worker::threadsInBlock,
                                IdxRange{frameExtentMD}))
                        {
                            std::size_t const aK = chunkOffset + tileElem[0];
                            std::size_t const aRow = tileOffsetMD[1] + tileElem[1];
                            std::size_t const bCol = tileOffsetMD[0] + tileElem[0];
                            std::size_t const bK = chunkOffset + tileElem[1];

                            sharedATile[tileElem] = (aK < K && aRow < C.getExtents()[1])
                                                        ? A[Vec{aK, aRow}]
                                                        : FloatType{0};
                            sharedBTile[tileElem] = (bK < K && bCol < C.getExtents()[0])
                                                        ? B[Vec{bCol, bK}]
                                                        : FloatType{0};
                        }

                        onAcc::syncBlockThreads(acc);

                        for(auto outIdx : onAcc::makeIdxMap(
                                acc,
                                onAcc::worker::threadsInBlock,
                                IdxRange{frameExtentMD}))
                        {
                            FloatType sum = FloatType{0};
                            for(IndexType k = 0; k < frameExtentMD[0]; ++k)
                                sum += sharedATile[Vec{k, outIdx[1]}]
                                       * sharedBTile[Vec{outIdx[0], k}];
                            sharedCTile[outIdx] += sum;
                        }

                        onAcc::syncBlockThreads(acc);
                    }

                    for(auto outIdx : onAcc::makeIdxMap(
                            acc,
                            onAcc::worker::threadsInBlock,
                            IdxRange{frameExtentMD}))
                    {
                        std::size_t const outCol = tileOffsetMD[0] + outIdx[0];
                        std::size_t const outRow = tileOffsetMD[1] + outIdx[1];
                        if(outCol < C.getExtents()[0] && outRow < C.getExtents()[1])
                            C[Vec{outCol, outRow}] = sharedCTile[outIdx];
                    }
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

        // Allocate the device matrices with their native two-dimensional extents.
        // The implicit pitch makes the last index contiguous, which is the row for
        // the column-major matrices used by the benchmark.
        auto devA = alpaka::onHost::alloc<FloatType>(device, extentA);
        auto devB = alpaka::onHost::alloc<FloatType>(device, extentB);
        auto devC = alpaka::onHost::alloc<FloatType>(device, extentC);

        auto hostA = alpaka::makeView(alpaka::api::host, a.data(), extentA);
        auto hostB = alpaka::makeView(alpaka::api::host, b.data(), extentB);

        alpaka::onHost::memcpy(queue, devA, hostA);
        alpaka::onHost::memcpy(queue, devB, hostB);
        alpaka::onHost::wait(queue);

        using View = decltype(devA.getView());
        MatMulKernel<FloatType, View> kernel;
        IdxVec const frameExtent{tileSize, tileSize};
        IdxVec const frameCount = alpaka::divCeil(extentC, frameExtent);
        auto frameSpec = alpaka::onHost::FrameSpec{frameCount, frameExtent, alpaka3::computeExec};

        auto const taskKernel = alpaka::KernelBundle{kernel, devA, devB, devC};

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
