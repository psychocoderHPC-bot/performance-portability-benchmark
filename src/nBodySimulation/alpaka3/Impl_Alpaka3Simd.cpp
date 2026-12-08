#include "Impl_Alpaka3Simd.h"

#include "common/Marker.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <functional>

namespace ppb
{
    namespace
    {
        using IdxVec = Alpaka3IdxVec;

        template<typename FloatType>
        inline auto makeFrameSpec(std::size_t n, alpaka3::Device& device)
        {
            // HACCmk frame heuristic: at least eight frames per multiprocessor, a
            // power-of-two chunk size, and at least one warp per frame.
            auto devProps = device.getDeviceProperties();
            uint32_t suggestedNumFrames = devProps.multiProcessorCount * 8u;
            int numeFrames = std::min(static_cast<int>(n), static_cast<int>(suggestedNumFrames));
            int const numParticles = static_cast<int>(n);
            uint32_t possibleChunkSize
                = std::bit_floor(static_cast<uint32_t>(alpaka::divExZero(numParticles, numeFrames)));
            uint32_t numElementsPerThread = alpaka::getNumElemPerThread<FloatType>(device);
            uint32_t frameExtent = alpaka::divExZero(possibleChunkSize, numElementsPerThread);
            frameExtent = std::bit_floor(frameExtent);
            frameExtent = frameExtent < devProps.warpSize ? devProps.warpSize : frameExtent;
            return alpaka::onHost::FrameSpec{numeFrames, static_cast<int>(frameExtent), alpaka3::computeExec};
        }

        template<typename FloatType>
        struct SimdForceKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                alpaka::concepts::IMdSpan auto posX,
                alpaka::concepts::IMdSpan auto posY,
                alpaka::concepts::IMdSpan auto posZ,
                alpaka::concepts::IMdSpan auto forceX,
                alpaka::concepts::IMdSpan auto forceY,
                alpaka::concepts::IMdSpan auto forceZ,
                alpaka::concepts::IMdSpan auto mass,
                std::size_t numParticles) const
            {
                constexpr FloatType sigmaSrc = FloatType{1};
                constexpr FloatType epsilonSrc = FloatType{1};
                const FloatType epsilon24 = alpaka::math::sqrt(epsilonSrc * epsilonSrc) * FloatType{24};

                // nvcc 12.5 ICEs on a structured binding over makeIdxMap; use a named range variable.
                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{IdxVec{numParticles}}))
                {
                    auto const i = idx.x();
                    const FloatType xi = posX[i];
                    const FloatType yi = posY[i];
                    const FloatType zi = posZ[i];

                    Force3<FloatType> move{FloatType{0}, FloatType{0}, FloatType{0}};
                    auto simdGrid = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::allThreads};

                    move = simdGrid.transformReduce(
                        acc,
                        IdxVec{numParticles},
                        move,
                        std::plus{},
                        [xi, yi, zi, epsilon24](
                            auto const&,
                            alpaka::concepts::Simd auto const& simdX,
                            alpaka::concepts::Simd auto const& simdY,
                            alpaka::concepts::Simd auto const& simdZ,
                            alpaka::concepts::Simd auto const& simdMass) constexpr
                        {
                            using SimdType = ALPAKA_TYPEOF(simdMass);
                            constexpr FloatType sigma = (sigmaSrc + sigmaSrc) * FloatType{0.5};
                            constexpr FloatType sigmaSquared = sigma * sigma;

                            alpaka::concepts::Simd auto drX = xi - simdX;
                            alpaka::concepts::Simd auto drY = yi - simdY;
                            alpaka::concepts::Simd auto drZ = zi - simdZ;
                            alpaka::concepts::Simd auto r2 = drX * drX + drY * drY + drZ * drZ;

                            alpaka::concepts::Simd auto invdr2 = FloatType{1} / r2;
                            alpaka::concepts::Simd auto lj6 = sigmaSquared * invdr2;
                            lj6 = lj6 * lj6 * lj6;
                            alpaka::concepts::Simd auto lj12 = lj6 * lj6;

                            // The self-interaction (j == i) has r2 == 0; mask its force contribution out.
                            alpaka::concepts::Simd auto fac = SimdType::fill(FloatType{0});
                            alpaka::where(r2 > FloatType{0}, fac)
                                = epsilon24 * (lj12 + (lj12 - lj6)) * invdr2;

                            using SimdizedType = decltype(makeSimdized<SimdType::width()>(
                                Force3<FloatType>{FloatType{0}, FloatType{0}, FloatType{0}}));
                            return SimdizedType{fac * drX, fac * drY, fac * drZ};
                        },
                        posX,
                        posY,
                        posZ,
                        mass);

                    forceX[i] += move.x;
                    forceY[i] += move.y;
                    forceZ[i] += move.z;
                }
            }
        };
    } // namespace

    template<typename FloatType>
    void ImplAlpaka3Simd<FloatType>::computeForces()
    {
        PPB_MARKER_GPU_SCOPE(this->_forcesTag);
        const std::size_t n = this->_particles->size;

        auto frameSpec = makeFrameSpec<FloatType>(n, this->_device);

        SimdForceKernel<FloatType> kernel;
        auto task = alpaka::KernelBundle{
            kernel,
            this->_particles->posX,
            this->_particles->posY,
            this->_particles->posZ,
            this->_particles->forceX,
            this->_particles->forceY,
            this->_particles->forceZ,
            this->_particles->mass,
            n};

        const auto start = std::chrono::high_resolution_clock::now();
        this->_queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(this->_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        this->_timings.forceUpdateTime += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template class ImplAlpaka3Simd<float>;
    template class ImplAlpaka3Simd<double>;
} // namespace ppb
