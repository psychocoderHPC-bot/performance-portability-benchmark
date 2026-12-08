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
                std::size_t const M = extentsC.y();
                std::size_t const N = extentsC.x();
                std::size_t const K = A.getExtents().x();

                for (auto tile : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::blocksInGrid,
                         alpaka::IdxRange{numTiles}))
                {
                    std::size_t const colBase = tile.x() * tileSize;
                    std::size_t const rowBase = tile.y() * tileSize;

                    for (auto local : alpaka::onAcc::makeIdxMap(
                             acc,
                             alpaka::onAcc::worker::threadsInBlock,
                             alpaka::IdxRange{SharedExtent{}}))
                    {
                        // local.x() is the block column (threadIdx.y), local.y() is the
                        // block row (threadIdx.x), because CUDA x is the fastest index.
                        std::size_t const col = local.x();
                        std::size_t const row = local.y();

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
                std::size_t const K = A.getExtents().x();
                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{extentsC}))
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

        auto resultView = alpaka::makeView(alpaka::api::host, result.data(), extentC, pitchC);
        alpaka::onHost::memcpy(queue, resultView, devC);
        alpaka::onHost::wait(queue);

        return std::make_pair(std::move(result), elapsed_nanoseconds);
    }

    template class ImplAlpaka3<float>;
    template class ImplAlpaka3<double>;
} // namespace ppb
