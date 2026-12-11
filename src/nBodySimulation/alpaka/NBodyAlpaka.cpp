#include "nBodySimulation/alpaka/Impl_Alpaka.h"

#include "common/Marker.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ppb
{
    namespace
    {
        using IdxVec = AlpakaIdxVec;

        template<typename FloatType>
        inline auto makeFrameSpec(std::size_t n, alpakaBackend::Device& device)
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
            return alpaka::onHost::FrameSpec{numeFrames, static_cast<int>(frameExtent), alpakaBackend::computeExec};
        }

        template<typename T_View>
        struct ParticleViews
        {
            T_View posX;
            T_View posY;
            T_View posZ;
            T_View velX;
            T_View velY;
            T_View velZ;
            T_View forceX;
            T_View forceY;
            T_View forceZ;
            T_View oldForceX;
            T_View oldForceY;
            T_View oldForceZ;
        };

        struct PositionResetKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                auto p,
                std::size_t numParticles,
                auto dt,
                auto globalForceX,
                auto globalForceY,
                auto globalForceZ) const
            {
                using FloatType = alpaka::GetValueType_t<ALPAKA_TYPEOF(p.forceX)>;
                constexpr FloatType mass = FloatType{1};
                const FloatType tt2m = dt * dt / (FloatType{2} * mass);

                for (auto range : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::linearThreadsInGrid,
                         alpaka::IdxRange{numParticles}))
                {
                    static_assert(alpaka::concepts::Dim<ALPAKA_TYPEOF(range), 1u>);
                    auto const i = range.x();
                    FloatType const fX = p.forceX[i];
                    FloatType const fY = p.forceY[i];
                    FloatType const fZ = p.forceZ[i];
                    p.oldForceX[i] = fX;
                    p.oldForceY[i] = fY;
                    p.oldForceZ[i] = fZ;
                    p.forceX[i] = globalForceX;
                    p.forceY[i] = globalForceY;
                    p.forceZ[i] = globalForceZ;
                    p.posX[i] += p.velX[i] * dt + fX * tt2m;
                    p.posY[i] += p.velY[i] * dt + fY * tt2m;
                    p.posZ[i] += p.velZ[i] * dt + fZ * tt2m;
                }
            }
        };

        struct VelocityKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                auto p,
                std::size_t numParticles,
                auto dt) const
            {
                using FloatType = alpaka::GetValueType_t<ALPAKA_TYPEOF(p.forceX)>;
                constexpr FloatType mass = FloatType{1};
                const FloatType t2m = dt / (FloatType{2} * mass);

                for (auto range : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::linearThreadsInGrid,
                         alpaka::IdxRange{numParticles}))
                {
                    static_assert(alpaka::concepts::Dim<ALPAKA_TYPEOF(range), 1u>);
                    auto const i = range.x();
                    p.velX[i] += (p.forceX[i] + p.oldForceX[i]) * t2m;
                    p.velY[i] += (p.forceY[i] + p.oldForceY[i]) * t2m;
                    p.velZ[i] += (p.forceZ[i] + p.oldForceZ[i]) * t2m;
                }
            }
        };

        struct NativeForceKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                auto p,
                std::size_t numParticles) const
            {
                using FloatType = alpaka::GetValueType_t<ALPAKA_TYPEOF(p.forceX)>;
                constexpr FloatType sigmaSrc = FloatType{1};
                constexpr FloatType epsilonSrc = FloatType{1};
                constexpr FloatType sigma = (sigmaSrc + sigmaSrc) * FloatType{0.5};
                constexpr FloatType sigmaSquared = sigma * sigma;
                const FloatType epsilon24 = alpaka::math::sqrt(epsilonSrc * epsilonSrc) * FloatType{24};

                for (auto range : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::linearThreadsInGrid,
                         alpaka::IdxRange{numParticles}))
                {
                    static_assert(alpaka::concepts::Dim<ALPAKA_TYPEOF(range), 1u>);
                    auto const i = range.x();
                    FloatType accX = FloatType{0};
                    FloatType accY = FloatType{0};
                    FloatType accZ = FloatType{0};
                    for (std::size_t j = 0; j < numParticles; ++j)
                    {
                        if (i == j)
                            continue;

                        FloatType const drX = p.posX[i] - p.posX[j];
                        FloatType const drY = p.posY[i] - p.posY[j];
                        FloatType const drZ = p.posZ[i] - p.posZ[j];
                        FloatType const dr2 = drX * drX + drY * drY + drZ * drZ;

                        const FloatType invdr2 = FloatType{1} / dr2;
                        FloatType lj6 = sigmaSquared * invdr2;
                        lj6 = lj6 * lj6 * lj6;
                        const FloatType lj12 = lj6 * lj6;
                        const FloatType lj12m6 = lj12 - lj6;
                        const FloatType fac = epsilon24 * (lj12 + lj12m6) * invdr2;

                        accX += drX * fac;
                        accY += drY * fac;
                        accZ += drZ * fac;
                    }

                    p.forceX[i] += accX;
                    p.forceY[i] += accY;
                    p.forceZ[i] += accZ;
                }
            }
        };
    } // namespace

    template<typename FloatType>
    AlpakaParticleSoA<FloatType>::AlpakaParticleSoA(
        const std::vector<Particle<FloatType>>& particles,
        alpakaBackend::Device const& device,
        alpakaBackend::Queue const& queue)
        : _ref{particles}
        , size{particles.size()}
        , posX{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , posY{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , posZ{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , velX{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , velY{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , velZ{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , forceX{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , forceY{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , forceZ{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , oldForceX{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , oldForceY{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , oldForceZ{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
        , mass{alpaka::onHost::alloc<FloatType>(device, IdxVec{size})}
    {
        std::vector<FloatType> hPosX(size), hPosY(size), hPosZ(size);
        std::vector<FloatType> hVelX(size), hVelY(size), hVelZ(size);
        std::vector<FloatType> hForceX(size), hForceY(size), hForceZ(size);
        std::vector<FloatType> hMass(size, FloatType{1});
        for (std::size_t i = 0; i < size; ++i)
        {
            const auto position = particles[i].getPosition();
            const auto velocity = particles[i].getVelocity();
            const auto force = particles[i].getForce();
            hPosX[i] = position[0];
            hPosY[i] = position[1];
            hPosZ[i] = position[2];
            hVelX[i] = velocity[0];
            hVelY[i] = velocity[1];
            hVelZ[i] = velocity[2];
            hForceX[i] = force[0];
            hForceY[i] = force[1];
            hForceZ[i] = force[2];
        }

        IdxVec const extent{size};
        auto copyToDevice = [&](auto& deviceBuffer, auto const& hostVector)
        {
            auto hostView = alpaka::makeView(alpaka::api::host, hostVector.data(), extent);
            alpaka::onHost::memcpy(queue, deviceBuffer, hostView);
        };
        copyToDevice(posX, hPosX);
        copyToDevice(posY, hPosY);
        copyToDevice(posZ, hPosZ);
        copyToDevice(velX, hVelX);
        copyToDevice(velY, hVelY);
        copyToDevice(velZ, hVelZ);
        copyToDevice(forceX, hForceX);
        copyToDevice(forceY, hForceY);
        copyToDevice(forceZ, hForceZ);
        copyToDevice(mass, hMass);
        alpaka::onHost::memset(queue, oldForceX, uint8_t{0});
        alpaka::onHost::memset(queue, oldForceY, uint8_t{0});
        alpaka::onHost::memset(queue, oldForceZ, uint8_t{0});
        alpaka::onHost::wait(queue);
    }

    template<typename FloatType>
    std::vector<Particle<FloatType>> AlpakaParticleSoA<FloatType>::toParticles(
        alpakaBackend::Queue const& queue) const
    {
        std::vector<Particle<FloatType>> out{_ref};

        std::vector<FloatType> hPosX(size), hPosY(size), hPosZ(size);
        std::vector<FloatType> hVelX(size), hVelY(size), hVelZ(size);
        std::vector<FloatType> hForceX(size), hForceY(size), hForceZ(size);
        IdxVec const extent{size};
        auto copyToHost = [&](auto const& deviceBuffer, auto& hostVector)
        {
            auto hostView = alpaka::makeView(alpaka::api::host, hostVector.data(), extent);
            alpaka::onHost::memcpy(queue, hostView, deviceBuffer);
        };
        copyToHost(posX, hPosX);
        copyToHost(posY, hPosY);
        copyToHost(posZ, hPosZ);
        copyToHost(velX, hVelX);
        copyToHost(velY, hVelY);
        copyToHost(velZ, hVelZ);
        copyToHost(forceX, hForceX);
        copyToHost(forceY, hForceY);
        copyToHost(forceZ, hForceZ);
        alpaka::onHost::wait(queue);

        for (std::size_t i = 0; i < size; ++i)
        {
            out[i].setPosition({hPosX[i], hPosY[i], hPosZ[i]});
            out[i].setVelocity({hVelX[i], hVelY[i], hVelZ[i]});
            out[i].setForce({hForceX[i], hForceY[i], hForceZ[i]});
        }
        return out;
    }

    template<typename FloatType>
    ImplAlpaka<FloatType>::ImplAlpaka(const ParticleSimulationConfig<FloatType>& config)
        : _device(alpakaBackend::makeDevice())
        , _queue(alpakaBackend::makeQueue(_device))
        , _config{config}
        , _timings{}
    {
    }

    template<typename FloatType>
    std::pair<std::vector<Particle<FloatType>>, ParticleSimulationTimings> ImplAlpaka<FloatType>::simulate(
        const std::vector<Particle<FloatType>>& particles)
    {
        _timings.reset();
        _particles.emplace(particles, _device, _queue);

        for (int i = 0; i < _config.numberTimeSteps; ++i)
        {
            updatePositionsAndResetForce();
            computeForces();
            updateVelocities();
        }

        return std::make_pair(_particles->toParticles(_queue), _timings);
    }

    template<typename FloatType>
    void ImplAlpaka<FloatType>::updatePositionsAndResetForce()
    {
        PPB_MARKER_GPU_SCOPE(_positionsTag);
        const std::size_t n = _particles->size;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        using View = decltype(alpaka::makeView(_particles->posX));
        auto views = ParticleViews<View>{
            alpaka::makeView(_particles->posX),
            alpaka::makeView(_particles->posY),
            alpaka::makeView(_particles->posZ),
            alpaka::makeView(_particles->velX),
            alpaka::makeView(_particles->velY),
            alpaka::makeView(_particles->velZ),
            alpaka::makeView(_particles->forceX),
            alpaka::makeView(_particles->forceY),
            alpaka::makeView(_particles->forceZ),
            alpaka::makeView(_particles->oldForceX),
            alpaka::makeView(_particles->oldForceY),
            alpaka::makeView(_particles->oldForceZ)};
        PositionResetKernel kernel;
        auto frameSpec = makeFrameSpec<FloatType>(n, _device);
        auto task = alpaka::KernelBundle{
            kernel,
            views,
            n,
            dt,
            static_cast<FloatType>(_config.globalForce[0]),
            static_cast<FloatType>(_config.globalForce[1]),
            static_cast<FloatType>(_config.globalForce[2])};

        const auto start = std::chrono::high_resolution_clock::now();
        _queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.positionUpdateForceResetTime += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template<typename FloatType>
    void ImplAlpaka<FloatType>::updateVelocities()
    {
        PPB_MARKER_GPU_SCOPE(_velocitiesTag);
        const std::size_t n = _particles->size;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        using View = decltype(alpaka::makeView(_particles->velX));
        auto views = ParticleViews<View>{
            alpaka::makeView(_particles->posX),
            alpaka::makeView(_particles->posY),
            alpaka::makeView(_particles->posZ),
            alpaka::makeView(_particles->velX),
            alpaka::makeView(_particles->velY),
            alpaka::makeView(_particles->velZ),
            alpaka::makeView(_particles->forceX),
            alpaka::makeView(_particles->forceY),
            alpaka::makeView(_particles->forceZ),
            alpaka::makeView(_particles->oldForceX),
            alpaka::makeView(_particles->oldForceY),
            alpaka::makeView(_particles->oldForceZ)};
        VelocityKernel kernel;
        auto frameSpec = makeFrameSpec<FloatType>(n, _device);
        auto task = alpaka::KernelBundle{
            kernel,
            views,
            n,
            dt};

        const auto start = std::chrono::high_resolution_clock::now();
        _queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.velocityUpdateTime += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template<typename FloatType>
    void ImplAlpaka<FloatType>::computeForces()
    {
        PPB_MARKER_GPU_SCOPE(_forcesTag);
        const std::size_t n = _particles->size;

        using View = decltype(alpaka::makeView(_particles->posX));
        auto views = ParticleViews<View>{
            alpaka::makeView(_particles->posX),
            alpaka::makeView(_particles->posY),
            alpaka::makeView(_particles->posZ),
            alpaka::makeView(_particles->velX),
            alpaka::makeView(_particles->velY),
            alpaka::makeView(_particles->velZ),
            alpaka::makeView(_particles->forceX),
            alpaka::makeView(_particles->forceY),
            alpaka::makeView(_particles->forceZ),
            alpaka::makeView(_particles->oldForceX),
            alpaka::makeView(_particles->oldForceY),
            alpaka::makeView(_particles->oldForceZ)};
        NativeForceKernel kernel;
        auto frameSpec = makeFrameSpec<FloatType>(n, _device);
        auto task = alpaka::KernelBundle{
            kernel,
            views,
            n};

        const auto start = std::chrono::high_resolution_clock::now();
        _queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.forceUpdateTime += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template class AlpakaParticleSoA<float>;
    template class AlpakaParticleSoA<double>;
    template class ImplAlpaka<float>;
    template class ImplAlpaka<double>;
} // namespace ppb
