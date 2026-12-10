#include "common/Marker.h"

#include "Impl_Alpaka3.h"

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ppb
{
    namespace
    {
        using IdxVec = alpaka::Vec<std::size_t, 2u>;

        constexpr auto tileExtent = alpaka::CVec<std::uint32_t, 16u, 16u>{};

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
        template<typename FloatType, typename T_AView, typename T_BView, typename T_CView>
        struct MatMulKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                T_AView const A,
                T_BView const B,
                T_CView C) const
            {
                using namespace alpaka;

                // The pinned Alpaka v3 version does not expose acc[frame::extent].
                // The frame extent is the compile-time tile size used by the host.
                constexpr auto frameExtentMD = tileExtent;

                using IndexType = typename ALPAKA_TYPEOF(C.getExtents())::index_type;
                std::size_t const K = A.getExtents()[0];

                for(auto tileOffsetMD : onAcc::makeIdxMap(
                        acc,
                        onAcc::worker::blocksInGrid,
                        IdxRange{
                            ALPAKA_TYPEOF(C.getExtents())::fill(0),
                            C.getExtents(),
                            alpaka::pCast<std::size_t>(frameExtentMD)}))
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
                            for(std::uint32_t k = 0; k < frameExtentMD[0]; ++k)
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
                        auto const globalIdx = tileOffsetMD + alpaka::pCast<std::size_t>(outIdx);
                        if(globalIdx[0] < C.getExtents()[0] && globalIdx[1] < C.getExtents()[1])
                            C[globalIdx] = sharedCTile[outIdx];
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
        std::vector<FloatType> result(resultSize);

        const IdxVec extentA(config.k, config.m);
        const IdxVec extentB(config.n, config.k);
        const IdxVec extentC(config.n, config.m);

        // On the host these are views into the input vectors. On a GPU they are
        // owning buffers with the same extents.
        auto mirrorA = ppb::alpaka3::getMirror(a, queue, extentA);
        auto mirrorB = ppb::alpaka3::getMirror(b, queue, extentB);
        auto resultMirror = ppb::alpaka3::getResultMirror(result, queue, extentC);

        auto launch = [&](auto const& A, auto const& B, auto C) -> double
        {
            using AView = std::remove_cvref_t<decltype(alpaka::makeView(A))>;
            using BView = std::remove_cvref_t<decltype(alpaka::makeView(B))>;
            using CView = std::remove_cvref_t<decltype(alpaka::makeView(C))>;
            MatMulKernel<FloatType, AView, BView, CView> kernel;

            alpaka::Vec<std::size_t, 2u> const frameExtent{
                static_cast<std::size_t>(tileExtent[0]),
                static_cast<std::size_t>(tileExtent[1])};
            alpaka::Vec<std::size_t, 2u> const frameCount{
                (extentC[0] + frameExtent[0] - 1u) / frameExtent[0],
                (extentC[1] + frameExtent[1] - 1u) / frameExtent[1]};
            auto frameSpec = alpaka::onHost::FrameSpec{frameCount, frameExtent, alpaka3::computeExec};

            PPB_MARKER_GPU_START("matmul");
            const auto start = std::chrono::high_resolution_clock::now();
            queue.enqueue(frameSpec, alpaka::KernelBundle{kernel, A, B, C});
            alpaka::onHost::wait(queue);
            const auto end = std::chrono::high_resolution_clock::now();
            PPB_MARKER_GPU_STOP("matmul");
            return static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
        };

        double const elapsed_nanoseconds = launch(mirrorA, mirrorB, resultMirror);
        ppb::alpaka3::copyMirrorBack(result, resultMirror, queue, extentC);

        return std::make_pair(std::move(result), elapsed_nanoseconds);
    }

    template class ImplAlpaka3<float>;
    template class ImplAlpaka3<double>;
} // namespace ppb
