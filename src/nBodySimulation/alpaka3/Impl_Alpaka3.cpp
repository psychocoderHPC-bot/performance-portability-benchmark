#include "Impl_Alpaka3.h"

#include "common/Marker.h"

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ppb
{
    namespace
    {
        using IdxVec = Alpaka3IdxVec;

        template<typename FloatType>
        inline auto makeFrameSpec(std::size_t n, alpaka3::Queue const& queue)
        {
            IdxVec const extent{n};
            IdxVec chunkSize = 256;
            uint32_t const elementsPerThread = alpaka3::elementsPerThread<FloatType>(queue);
            return alpaka::onHost::FrameSpec{
                alpaka::divCeil(extent, chunkSize * std::size_t(elementsPerThread)),
                chunkSize,
                alpaka3::computeExec};
        }

        template<typename FloatType>
        struct PositionResetKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                alpaka::concepts::IMdSpan auto posX,
                alpaka::concepts::IMdSpan auto posY,
                alpaka::concepts::IMdSpan auto posZ,
                alpaka::concepts::IMdSpan auto velX,
                alpaka::concepts::IMdSpan auto velY,
                alpaka::concepts::IMdSpan auto velZ,
                alpaka::concepts::IMdSpan auto forceX,
                alpaka::concepts::IMdSpan auto forceY,
                alpaka::concepts::IMdSpan auto forceZ,
                alpaka::concepts::IMdSpan auto oldForceX,
                alpaka::concepts::IMdSpan auto oldForceY,
                alpaka::concepts::IMdSpan auto oldForceZ,
                std::size_t numParticles,
                FloatType dt,
                FloatType globalForceX,
                FloatType globalForceY,
                FloatType globalForceZ) const
            {
                constexpr FloatType mass = FloatType{1};
                const FloatType tt2m = dt * dt / (FloatType{2} * mass);
                const FloatType globalForce[3] = {globalForceX, globalForceY, globalForceZ};

                // nvcc 12.5 ICEs on a structured binding over makeIdxMap; use a named range variable.
                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{IdxVec{numParticles}}))
                {
                    auto const i = idx.x();
                    FloatType position[3] = {posX[i], posY[i], posZ[i]};
                    FloatType velocity[3] = {velX[i], velY[i], velZ[i]};
                    FloatType force[3] = {forceX[i], forceY[i], forceZ[i]};
                    FloatType oldForce[3];
                    for (int d = 0; d < 3; ++d)
                    {
                        oldForce[d] = force[d];
                        force[d] = globalForce[d];
                        position[d] += velocity[d] * dt + oldForce[d] * tt2m;
                    }
                    posX[i] = position[0];
                    posY[i] = position[1];
                    posZ[i] = position[2];
                    forceX[i] = force[0];
                    forceY[i] = force[1];
                    forceZ[i] = force[2];
                    oldForceX[i] = oldForce[0];
                    oldForceY[i] = oldForce[1];
                    oldForceZ[i] = oldForce[2];
                }
            }
        };

        template<typename FloatType>
        struct VelocityKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                alpaka::concepts::IMdSpan auto velX,
                alpaka::concepts::IMdSpan auto velY,
                alpaka::concepts::IMdSpan auto velZ,
                alpaka::concepts::IMdSpan auto forceX,
                alpaka::concepts::IMdSpan auto forceY,
                alpaka::concepts::IMdSpan auto forceZ,
                alpaka::concepts::IMdSpan auto oldForceX,
                alpaka::concepts::IMdSpan auto oldForceY,
                alpaka::concepts::IMdSpan auto oldForceZ,
                std::size_t numParticles,
                FloatType dt) const
            {
                constexpr FloatType mass = FloatType{1};
                const FloatType t2m = dt / (FloatType{2} * mass);

                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{IdxVec{numParticles}}))
                {
                    auto const i = idx.x();
                    FloatType velocity[3] = {velX[i], velY[i], velZ[i]};
                    const FloatType force[3] = {forceX[i], forceY[i], forceZ[i]};
                    const FloatType oldForce[3] = {oldForceX[i], oldForceY[i], oldForceZ[i]};
                    for (int d = 0; d < 3; ++d)
                        velocity[d] += (force[d] + oldForce[d]) * t2m;
                    velX[i] = velocity[0];
                    velY[i] = velocity[1];
                    velZ[i] = velocity[2];
                }
            }
        };

        template<typename FloatType>
        struct NativeForceKernel
        {
            ALPAKA_FN_ACC void operator()(
                auto const& acc,
                alpaka::concepts::IMdSpan auto posX,
                alpaka::concepts::IMdSpan auto posY,
                alpaka::concepts::IMdSpan auto posZ,
                alpaka::concepts::IMdSpan auto forceX,
                alpaka::concepts::IMdSpan auto forceY,
                alpaka::concepts::IMdSpan auto forceZ,
                std::size_t numParticles) const
            {
                constexpr FloatType sigmaSrc = FloatType{1};
                constexpr FloatType epsilonSrc = FloatType{1};
                constexpr FloatType sigma = (sigmaSrc + sigmaSrc) * FloatType{0.5};
                constexpr FloatType sigmaSquared = sigma * sigma;
                const FloatType epsilon24 = alpaka::math::sqrt(epsilonSrc * epsilonSrc) * FloatType{24};

                for (auto idx : alpaka::onAcc::makeIdxMap(
                         acc,
                         alpaka::onAcc::worker::threadsInGrid,
                         alpaka::IdxRange{IdxVec{numParticles}}))
                {
                    auto const i = idx.x();
                    FloatType accumulator[3] = {FloatType{0}, FloatType{0}, FloatType{0}};
                    for (std::size_t j = 0; j < numParticles; ++j)
                    {
                        if (i == j)
                            continue;

                        FloatType dr[3] = {posX[i] - posX[j], posY[i] - posY[j], posZ[i] - posZ[j]};
                        FloatType dr2 = FloatType{0};
                        for (int d = 0; d < 3; ++d)
                            dr2 += dr[d] * dr[d];

                        const FloatType invdr2 = FloatType{1} / dr2;
                        FloatType lj6 = sigmaSquared * invdr2;
                        lj6 = lj6 * lj6 * lj6;
                        const FloatType lj12 = lj6 * lj6;
                        const FloatType lj12m6 = lj12 - lj6;
                        const FloatType fac = epsilon24 * (lj12 + lj12m6) * invdr2;

                        for (int d = 0; d < 3; ++d)
                            accumulator[d] += dr[d] * fac;
                    }

                    forceX[i] += accumulator[0];
                    forceY[i] += accumulator[1];
                    forceZ[i] += accumulator[2];
                }
            }
        };
    } // namespace

    template<typename FloatType>
    Alpaka3ParticleSoA<FloatType>::Alpaka3ParticleSoA(
        const std::vector<Particle<FloatType>>& particles,
        alpaka3::Device const& device,
        alpaka3::Queue const& queue)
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
    std::vector<Particle<FloatType>> Alpaka3ParticleSoA<FloatType>::toParticles(
        alpaka3::Queue const& queue) const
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
    ImplAlpaka3<FloatType>::ImplAlpaka3(const ParticleSimulationConfig<FloatType>& config)
        : _device(alpaka3::makeDevice())
        , _queue(_device.makeQueue())
        , _config{config}
        , _timings{}
    {
    }

    template<typename FloatType>
    std::pair<std::vector<Particle<FloatType>>, ParticleSimulationTimings> ImplAlpaka3<FloatType>::simulate(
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
    void ImplAlpaka3<FloatType>::updatePositionsAndResetForce()
    {
        PPB_MARKER_GPU_SCOPE(_positionsTag);
        const std::size_t n = _particles->size;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        PositionResetKernel<FloatType> kernel;
        auto frameSpec = makeFrameSpec<FloatType>(n, _queue);
        auto task = alpaka::KernelBundle{
            kernel,
            _particles->posX,
            _particles->posY,
            _particles->posZ,
            _particles->velX,
            _particles->velY,
            _particles->velZ,
            _particles->forceX,
            _particles->forceY,
            _particles->forceZ,
            _particles->oldForceX,
            _particles->oldForceY,
            _particles->oldForceZ,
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
    void ImplAlpaka3<FloatType>::updateVelocities()
    {
        PPB_MARKER_GPU_SCOPE(_velocitiesTag);
        const std::size_t n = _particles->size;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        VelocityKernel<FloatType> kernel;
        auto frameSpec = makeFrameSpec<FloatType>(n, _queue);
        auto task = alpaka::KernelBundle{
            kernel,
            _particles->velX,
            _particles->velY,
            _particles->velZ,
            _particles->forceX,
            _particles->forceY,
            _particles->forceZ,
            _particles->oldForceX,
            _particles->oldForceY,
            _particles->oldForceZ,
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
    void ImplAlpaka3<FloatType>::computeForces()
    {
        PPB_MARKER_GPU_SCOPE(_forcesTag);
        const std::size_t n = _particles->size;

        NativeForceKernel<FloatType> kernel;
        auto frameSpec = makeFrameSpec<FloatType>(n, _queue);
        auto task = alpaka::KernelBundle{
            kernel,
            _particles->posX,
            _particles->posY,
            _particles->posZ,
            _particles->forceX,
            _particles->forceY,
            _particles->forceZ,
            n};

        const auto start = std::chrono::high_resolution_clock::now();
        _queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.forceUpdateTime += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template class Alpaka3ParticleSoA<float>;
    template class Alpaka3ParticleSoA<double>;
    template class ImplAlpaka3<float>;
    template class ImplAlpaka3<double>;
} // namespace ppb
