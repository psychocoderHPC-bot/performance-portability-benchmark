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
         * The views carry the two-dimensional extents and the thread block computes a
         * 16x16 output tile from shared-memory A and B tiles. The column-major layout is
         * represented with x = column and y = row because Alpaka keeps the last index
         * dimension contiguous.
         */
#if defined(ALPAKA_CMAKE_TARGET_CUDA)
        template<typename FloatType, typename T_View>
        struct MatMulKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                T_View const A,
                T_View const B,
                T_View C,
                IdxVec const numTiles) const
            {
                using SharedExtent = alpaka::CVec<std::size_t, tileSize, tileSize>;
                auto tileA = alpaka::onAcc::declareSharedMdArray<FloatType, alpaka::uniqueId()>(acc, SharedExtent{});
                auto tileB = alpaka::onAcc::declareSharedMdArray<FloatType, alpaka::uniqueId()>(acc, SharedExtent{});

                auto const extentsC = C.getExtents();
                // extents are {columns, rows}; x() is the last component.
                std::size_t const M = extentsC.x();
                std::size_t const N = extentsC.y();
                std::size_t const K = A.getExtents().y();

                for (auto tile : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::blocksInGrid,
                         alpaka::IdxRange{numTiles}))
                {
                    // Vec::x() is the last (contiguous) component. numTiles is
                    // {columns, rows}, so x is the row tile and y the column tile.
                    std::size_t const colBase = tile.y() * tileSize;
                    std::size_t const rowBase = tile.x() * tileSize;

                    for (auto local : alpaka::onAcc::makeIdxMap(
                             acc,
                             alpaka::onAcc::worker::threadsInBlock,
                             alpaka::IdxRange{SharedExtent{}}))
                    {
                        // Vec::x() is the last (contiguous) component. The local index
                        // is {column, row}, so x is the row and y the column.
                        std::size_t const col = local.y();
                        std::size_t const row = local.x();

                        FloatType sum = FloatType{0};
                        for (std::size_t k0 = 0; k0 < K; k0 += tileSize)
                        {
                            // Load A and B with the layout of their contiguous dimension:
                            // A(k,row) and B(col,k). Both global reads are coalesced along
                            // the row, respectively k, direction.
                            std::size_t const aK = k0 + col;
                            std::size_t const aRow = rowBase + row;
                            tileA[alpaka::Vec{col, row}]
                                = (aK < K && aRow < M) ? A[alpaka::Vec{aK, aRow}] : FloatType{0};

                            std::size_t const bK = k0 + row;
                            std::size_t const bCol = colBase + col;
                            tileB[alpaka::Vec{col, row}]
                                = (bK < K && bCol < N) ? B[alpaka::Vec{bCol, bK}] : FloatType{0};

                            alpaka::onAcc::syncBlockThreads(acc);

                            for (std::size_t kk = 0; kk < tileSize; ++kk)
                                sum += tileA[alpaka::Vec{kk, row}] * tileB[alpaka::Vec{col, kk}];

                            alpaka::onAcc::syncBlockThreads(acc);
                        }

                        std::size_t const outRow = rowBase + row;
                        std::size_t const outCol = colBase + col;
                        if (outRow < M && outCol < N)
                            C[alpaka::Vec{outCol, outRow}] = sum;
                    }
                }
            }
        };
#else
        /** Scalar host fallback: one output element per thread and no shared tile. */
        template<typename FloatType, typename T_View>
        struct MatMulKernel
        {
            ALPAKA_FN_ACC void operator()(auto const& acc, T_View const A, T_View const B, T_View C) const
            {
                auto const extentsC = C.getExtents();
                // A is {k, rows}; x() is the last component (rows), y() is k.
                std::size_t const K = A.getExtents().y();
                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{extentsC}))
                {
                    // Vec::x() is the last (contiguous) component. The range is
                    // {columns, rows}, so x is the row and y the column.
                    auto const col = idx.y();
                    auto const row = idx.x();
                    FloatType sum = FloatType{0};
                    for (std::size_t k = 0; k < K; ++k)
                        sum += A[alpaka::Vec{k, row}] * B[alpaka::Vec{col, k}];
                    C[alpaka::Vec{col, row}] = sum;
                }
            }
        };
#endif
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
#if defined(ALPAKA_CMAKE_TARGET_CUDA)
        IdxVec const tileExtent{tileSize, tileSize};
        IdxVec const numTiles = alpaka::divCeil(extentC, tileExtent);
        auto frameSpec = alpaka::onHost::FrameSpec{numTiles, tileExtent, alpaka3::computeExec};
        auto const taskKernel = alpaka::KernelBundle{kernel, devA, devB, devC, numTiles};
#else
        auto frameSpec = alpaka::onHost::getFrameSpec(device, alpaka3::computeExec, extentC);
        auto const taskKernel = alpaka::KernelBundle{kernel, devA, devB, devC};
#endif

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
