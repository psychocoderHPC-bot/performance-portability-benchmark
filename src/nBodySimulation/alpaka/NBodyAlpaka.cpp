#include "nBodySimulation/alpaka/Impl_Alpaka.h"

#include "common/Marker.h"

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

namespace ppb {
    namespace {
        using IdxVec = AlpakaIdxVec;

        inline auto makeFrameSpec(std::size_t n, alpakaBackend::Device &device) {
            // One warp reduces all j contributions for one particle. Four warps
            // share a block so the frame stays a multiple of the warp size.
            auto devProps = device.getDeviceProperties();
            uint32_t const warpsPerBlock = devProps.warpSize == 1u ? 1u : 4u;
            uint32_t const frameExtent = warpsPerBlock * devProps.warpSize;
            uint32_t const numeFrames =
                static_cast<uint32_t>(alpaka::divExZero(n, static_cast<std::size_t>(warpsPerBlock)));
            return alpaka::onHost::FrameSpec{IdxVec{static_cast<std::size_t>(numeFrames)},
                                             IdxVec{static_cast<std::size_t>(frameExtent)}, alpakaBackend::computeExec};
        }

        /** Frame specification for the O(N) position and velocity updates.
         *
         * A host OpenMP team costs more than the update itself for the small and
         * medium particle counts in this benchmark. Run the linear updates with the
         * serial executor on the host; the O(N^2) force kernel keeps the parallel
         * frame specification.
         */
        inline auto makeLinearFrameSpec(std::size_t n, alpakaBackend::Device &device) {
            using Exec = ALPAKA_TYPEOF(alpakaBackend::computeExec);
            if constexpr (std::same_as<Exec, alpaka::exec::CpuOmpBlocks>)
                return alpaka::onHost::FrameSpec{IdxVec{1}, IdxVec{1}, alpaka::exec::cpuSerial};
            else
                return makeFrameSpec(n, device);
        }

        template <typename T_View>
        struct ParticleViews {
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

        inline auto makeParticleViews(auto &&particles) {
            using View = decltype(particles.property(ParticleProperty::posX));
            return ParticleViews<View>{
                particles.property(ParticleProperty::posX),      particles.property(ParticleProperty::posY),
                particles.property(ParticleProperty::posZ),      particles.property(ParticleProperty::velX),
                particles.property(ParticleProperty::velY),      particles.property(ParticleProperty::velZ),
                particles.property(ParticleProperty::forceX),    particles.property(ParticleProperty::forceY),
                particles.property(ParticleProperty::forceZ),    particles.property(ParticleProperty::oldForceX),
                particles.property(ParticleProperty::oldForceY), particles.property(ParticleProperty::oldForceZ)};
        }


        struct PositionResetKernel {
            ALPAKA_FN_ACC void operator()(auto const &acc, auto p, std::size_t numParticles, auto dt, auto globalForceX,
                                          auto globalForceY, auto globalForceZ) const {
                using FloatType = alpaka::GetValueType_t<ALPAKA_TYPEOF(p.forceX)>;
                constexpr FloatType mass = FloatType{1};
                const FloatType tt2m = dt * dt / (FloatType{2} * mass);

                for (auto range : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearThreadsInGrid,
                                                            alpaka::IdxRange{numParticles})) {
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

        struct VelocityKernel {
            ALPAKA_FN_ACC void operator()(auto const &acc, auto p, std::size_t numParticles, auto dt) const {
                using FloatType = alpaka::GetValueType_t<ALPAKA_TYPEOF(p.forceX)>;
                constexpr FloatType mass = FloatType{1};
                const FloatType t2m = dt / (FloatType{2} * mass);

                for (auto range : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearThreadsInGrid,
                                                            alpaka::IdxRange{numParticles})) {
                    static_assert(alpaka::concepts::Dim<ALPAKA_TYPEOF(range), 1u>);
                    auto const i = range.x();
                    p.velX[i] += (p.forceX[i] + p.oldForceX[i]) * t2m;
                    p.velY[i] += (p.forceY[i] + p.oldForceY[i]) * t2m;
                    p.velZ[i] += (p.forceZ[i] + p.oldForceZ[i]) * t2m;
                }
            }
        };

        /** Three-component vector returned by the SIMD force transform-reduce.
         *
         * It mirrors HACCmk's DeltaMove: the type is simdized member-wise so that
         * onAcc::SimdAlgo::transformReduce can reduce it with std::plus.
         */
        template <typename T>
        struct Force3 {
            T x;
            T y;
            T z;

            constexpr Force3 operator+(Force3 const &other) const {
                return Force3{x + other.x, y + other.y, z + other.z};
            }
        };

        /** Invoke f once per component (x, y, z) of every Force3 argument. */
        constexpr void alpakaSimdizedInvoke(auto &&f, alpaka::concepts::SpecializationOf<Force3> auto &&...args) {
            alpakaSimdizedInvoke(f, args.x...);
            alpakaSimdizedInvoke(f, args.y...);
            alpakaSimdizedInvoke(f, args.z...);
        }

        /** Turn a scalar Force3 into a Force3 of SIMD packs (HACCmk pattern). */
        template <uint32_t T_width, typename T>
        constexpr auto makeSimdized(Force3<T> const &value) {
            using SimdMemberType = ALPAKA_TYPEOF(alpaka::makeSimdized<T_width>(std::declval<T>()));
            Force3<SimdMemberType> result;
            alpakaSimdizedInvoke([](alpaka::concepts::Simd auto &lhs, auto const &rhs) { lhs = rhs; }, result, value);
            return result;
        }

        struct SimdForceKernel {
            ALPAKA_FN_ACC void operator()(auto const &acc, alpaka::concepts::IMdSpan auto posX,
                                          alpaka::concepts::IMdSpan auto posY, alpaka::concepts::IMdSpan auto posZ,
                                          alpaka::concepts::IMdSpan auto forceX, alpaka::concepts::IMdSpan auto forceY,
                                          alpaka::concepts::IMdSpan auto forceZ, alpaka::concepts::IMdSpan auto mass,
                                          std::size_t numParticles) const {
                using FloatType = alpaka::GetValueType_t<ALPAKA_TYPEOF(forceX)>;
                constexpr FloatType sigmaSrc = FloatType{1};
                constexpr FloatType epsilonSrc = FloatType{1};
                const FloatType epsilon24 = alpaka::math::sqrt(epsilonSrc * epsilonSrc) * FloatType{24};

                // nvcc 12.5 ICEs on a structured binding over makeIdxMap; use a named range variable.
                // One warp handles one particle i; all lanes of the warp share i.
                for (auto idx : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearWarpsInGrid,
                                                          alpaka::IdxRange{IdxVec{numParticles}})) {
                    auto const i = idx.x();
                    const FloatType xi = posX[i];
                    const FloatType yi = posY[i];
                    const FloatType zi = posZ[i];

                    Force3<FloatType> move{FloatType{0}, FloatType{0}, FloatType{0}};
                    auto simdGrid = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::linearThreadsInWarp};

                    move = simdGrid.transformReduce(
                        acc, IdxVec{numParticles}, move, std::plus{},
                        [xi, yi, zi, epsilon24](auto const &, alpaka::concepts::Simd auto const &simdX,
                                                alpaka::concepts::Simd auto const &simdY,
                                                alpaka::concepts::Simd auto const &simdZ,
                                                alpaka::concepts::Simd auto const &simdMass) constexpr {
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
                            alpaka::where(r2 > FloatType{0}, fac) = epsilon24 * (lj12 + (lj12 - lj6)) * invdr2;

                            using SimdizedType = decltype(makeSimdized<SimdType::width()>(
                                Force3<FloatType>{FloatType{0}, FloatType{0}, FloatType{0}}));
                            return SimdizedType{fac * drX, fac * drY, fac * drZ};
                        },
                        posX, posY, posZ, mass);

                    // transformReduce returns one partial per lane; combine the
                    // warp with a shflDown tree. Only lane zero updates the particle.
                    uint32_t const lane = alpaka::onAcc::warp::getLaneIdx(acc);
                    uint32_t const warpSize = alpaka::onAcc::warp::getSize(acc);
                    for (uint32_t offset = warpSize / 2u; offset > 0u; offset >>= 1u) {
                        move.x += alpaka::onAcc::warp::shflDown(acc, move.x, offset);
                        move.y += alpaka::onAcc::warp::shflDown(acc, move.y, offset);
                        move.z += alpaka::onAcc::warp::shflDown(acc, move.z, offset);
                    }
                    if (lane == 0u) {
                        forceX[i] += move.x;
                        forceY[i] += move.y;
                        forceZ[i] += move.z;
                    }
                }
            }
        };
    } // namespace

    template <typename FloatType>
    AlpakaParticleSoA<FloatType>::AlpakaParticleSoA(const std::vector<Particle<FloatType>> &particles,
                                                    alpakaBackend::Device const &device,
                                                    alpakaBackend::Queue const &queue) :
        _ref{particles}, size{particles.size()},
        _data(alpaka::onHost::alloc<FloatType>(device, alpaka::Vec<std::size_t, 2u>{propertyCount, size})) {
        auto host = alpaka::onHost::allocHost<FloatType>(alpaka::Vec<std::size_t, 2u>{propertyCount, size});
        std::size_t const hostPitch = alpaka::onHost::getPitches(host)[0] / sizeof(FloatType);
        auto *hostData = alpaka::onHost::data(host);
        for (std::size_t i = 0; i < size; ++i) {
            const auto position = particles[i].getPosition();
            const auto velocity = particles[i].getVelocity();
            const auto force = particles[i].getForce();
            hostData[static_cast<std::size_t>(ParticleProperty::posX) * hostPitch + i] = position[0];
            hostData[static_cast<std::size_t>(ParticleProperty::posY) * hostPitch + i] = position[1];
            hostData[static_cast<std::size_t>(ParticleProperty::posZ) * hostPitch + i] = position[2];
            hostData[static_cast<std::size_t>(ParticleProperty::velX) * hostPitch + i] = velocity[0];
            hostData[static_cast<std::size_t>(ParticleProperty::velY) * hostPitch + i] = velocity[1];
            hostData[static_cast<std::size_t>(ParticleProperty::velZ) * hostPitch + i] = velocity[2];
            hostData[static_cast<std::size_t>(ParticleProperty::forceX) * hostPitch + i] = force[0];
            hostData[static_cast<std::size_t>(ParticleProperty::forceY) * hostPitch + i] = force[1];
            hostData[static_cast<std::size_t>(ParticleProperty::forceZ) * hostPitch + i] = force[2];
            hostData[static_cast<std::size_t>(ParticleProperty::mass) * hostPitch + i] = FloatType{1};
        }
        alpaka::onHost::memcpy(queue, _data, host);
        alpaka::onHost::wait(queue);
    }

    template <typename FloatType>
    std::vector<Particle<FloatType>>
    AlpakaParticleSoA<FloatType>::toParticles(alpakaBackend::Queue const &queue) const {
        std::vector<Particle<FloatType>> out{_ref};
        auto host = alpaka::onHost::allocHost<FloatType>(alpaka::Vec<std::size_t, 2u>{propertyCount, size});
        std::size_t const hostPitch = alpaka::onHost::getPitches(host)[0] / sizeof(FloatType);
        alpaka::onHost::memcpy(queue, host, _data);
        alpaka::onHost::wait(queue);
        auto const *hostData = alpaka::onHost::data(host);
        for (std::size_t i = 0; i < size; ++i) {
            out[i].setPosition({hostData[static_cast<std::size_t>(ParticleProperty::posX) * hostPitch + i],
                                hostData[static_cast<std::size_t>(ParticleProperty::posY) * hostPitch + i],
                                hostData[static_cast<std::size_t>(ParticleProperty::posZ) * hostPitch + i]});
            out[i].setVelocity({hostData[static_cast<std::size_t>(ParticleProperty::velX) * hostPitch + i],
                                hostData[static_cast<std::size_t>(ParticleProperty::velY) * hostPitch + i],
                                hostData[static_cast<std::size_t>(ParticleProperty::velZ) * hostPitch + i]});
            out[i].setForce({hostData[static_cast<std::size_t>(ParticleProperty::forceX) * hostPitch + i],
                             hostData[static_cast<std::size_t>(ParticleProperty::forceY) * hostPitch + i],
                             hostData[static_cast<std::size_t>(ParticleProperty::forceZ) * hostPitch + i]});
        }
        return out;
    }

    template <typename FloatType>
    ImplAlpaka<FloatType>::ImplAlpaka(const ParticleSimulationConfig<FloatType> &config) :
        _device(alpakaBackend::makeDevice()), _queue(alpakaBackend::makeQueue(_device)), _config{config}, _timings{} {}

    template <typename FloatType>
    std::pair<std::vector<Particle<FloatType>>, ParticleSimulationTimings>
    ImplAlpaka<FloatType>::simulate(const std::vector<Particle<FloatType>> &particles) {
        _timings.reset();
        _particles.emplace(particles, _device, _queue);

        for (int i = 0; i < _config.numberTimeSteps; ++i) {
            updatePositionsAndResetForce();
            computeForces();
            updateVelocities();
        }

        return std::make_pair(_particles->toParticles(_queue), _timings);
    }

    template <typename FloatType>
    void ImplAlpaka<FloatType>::updatePositionsAndResetForce() {
        PPB_MARKER_GPU_SCOPE(_positionsTag);
        const std::size_t n = _particles->size;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        auto views = makeParticleViews(*_particles);
        PositionResetKernel kernel;
        auto frameSpec = makeLinearFrameSpec(n, _device);
        auto task = alpaka::KernelBundle{kernel,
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
        _timings.positionUpdateForceResetTime +=
            static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template <typename FloatType>
    void ImplAlpaka<FloatType>::updateVelocities() {
        PPB_MARKER_GPU_SCOPE(_velocitiesTag);
        const std::size_t n = _particles->size;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        auto views = makeParticleViews(*_particles);
        VelocityKernel kernel;
        auto frameSpec = makeLinearFrameSpec(n, _device);
        auto task = alpaka::KernelBundle{kernel, views, n, dt};

        const auto start = std::chrono::high_resolution_clock::now();
        _queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.velocityUpdateTime +=
            static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template <typename FloatType>
    void ImplAlpaka<FloatType>::computeForces() {
        PPB_MARKER_GPU_SCOPE(_forcesTag);
        const std::size_t n = _particles->size;

        auto frameSpec = makeFrameSpec(n, _device);

        SimdForceKernel kernel;
        auto task = alpaka::KernelBundle{kernel,
                                         _particles->property(ParticleProperty::posX),
                                         _particles->property(ParticleProperty::posY),
                                         _particles->property(ParticleProperty::posZ),
                                         _particles->property(ParticleProperty::forceX),
                                         _particles->property(ParticleProperty::forceY),
                                         _particles->property(ParticleProperty::forceZ),
                                         _particles->property(ParticleProperty::mass),
                                         n};

        const auto start = std::chrono::high_resolution_clock::now();
        _queue.enqueue(frameSpec, task);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.forceUpdateTime +=
            static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template class AlpakaParticleSoA<float>;
    template class AlpakaParticleSoA<double>;
    template class ImplAlpaka<float>;
    template class ImplAlpaka<double>;
} // namespace ppb
