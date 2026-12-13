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

        /** Executor for the O(N) position and velocity updates.
         *
         * A host OpenMP team costs more than the update itself for the small and
         * medium particle counts in this benchmark. Run the linear updates with the
         * serial executor on the host; the O(N^2) force kernel keeps the parallel
         * frame specification.
         */
        inline auto makeLinearExecutor() {
            using Exec = ALPAKA_TYPEOF(alpakaBackend::computeExec);
            if constexpr (std::same_as<Exec, alpaka::exec::CpuOmpBlocks>)
                return alpaka::exec::cpuSerial;
            else
                return alpakaBackend::computeExec;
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
            using View = decltype(particles.property(Attribute::posX));
            return ParticleViews<View>{
                particles.property(Attribute::posX),      particles.property(Attribute::posY),
                particles.property(Attribute::posZ),      particles.property(Attribute::velX),
                particles.property(Attribute::velY),      particles.property(Attribute::velZ),
                particles.property(Attribute::forceX),    particles.property(Attribute::forceY),
                particles.property(Attribute::forceZ),    particles.property(Attribute::oldForceX),
                particles.property(Attribute::oldForceY), particles.property(Attribute::oldForceZ)};
        }


        /** Reset the per-particle force and integrate the positions with SIMD.
         *
         * The functor parameters are spelled out as an explicit template parameter
         * list: nvcc 12.5 crashes (check_name_hiding_by_template_parameters) on an
         * abbreviated SimdPtr parameter list inside a class template.
         */
        template <typename T_FloatType>
        struct PositionResetKernel {
            T_FloatType dt;
            T_FloatType globalForceX;
            T_FloatType globalForceY;
            T_FloatType globalForceZ;

            template <typename T_PosX, typename T_PosY, typename T_PosZ, typename T_VelX, typename T_VelY,
                      typename T_VelZ, typename T_ForceX, typename T_ForceY, typename T_ForceZ, typename T_OldForceX,
                      typename T_OldForceY, typename T_OldForceZ>
            ALPAKA_FN_ACC void operator()(T_PosX posX, T_PosY posY, T_PosZ posZ, T_VelX velX, T_VelY velY,
                                          T_VelZ velZ, T_ForceX forceX, T_ForceY forceY, T_ForceZ forceZ,
                                          T_OldForceX oldForceX, T_OldForceY oldForceY,
                                          T_OldForceZ oldForceZ) const {
                using SimdType = ALPAKA_TYPEOF(forceX.load());
                constexpr T_FloatType mass = T_FloatType{1};
                const T_FloatType tt2m = dt * dt / (T_FloatType{2} * mass);

                auto const fX = forceX.load();
                auto const fY = forceY.load();
                auto const fZ = forceZ.load();
                oldForceX = fX;
                oldForceY = fY;
                oldForceZ = fZ;
                forceX = SimdType::fill(globalForceX);
                forceY = SimdType::fill(globalForceY);
                forceZ = SimdType::fill(globalForceZ);
                posX = posX.load() + (velX.load() * dt + fX * tt2m);
                posY = posY.load() + (velY.load() * dt + fY * tt2m);
                posZ = posZ.load() + (velZ.load() * dt + fZ * tt2m);
            }
        };

        /** Integrate the per-particle velocities with SIMD.
         *
         * The explicit parameter list mirrors PositionResetKernel's nvcc workaround.
         */
        template <typename T_FloatType>
        struct VelocityKernel {
            T_FloatType dt;

            template <typename T_VelX, typename T_VelY, typename T_VelZ, typename T_ForceX, typename T_ForceY,
                      typename T_ForceZ, typename T_OldForceX, typename T_OldForceY, typename T_OldForceZ>
            ALPAKA_FN_ACC void operator()(T_VelX velX, T_VelY velY, T_VelZ velZ, T_ForceX forceX, T_ForceY forceY,
                                          T_ForceZ forceZ, T_OldForceX oldForceX, T_OldForceY oldForceY,
                                          T_OldForceZ oldForceZ) const {
                constexpr T_FloatType mass = T_FloatType{1};
                const T_FloatType t2m = dt / (T_FloatType{2} * mass);

                velX = velX.load() + (forceX.load() + oldForceX.load()) * t2m;
                velY = velY.load() + (forceY.load() + oldForceY.load()) * t2m;
                velZ = velZ.load() + (forceZ.load() + oldForceZ.load()) * t2m;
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
        for (std::size_t i = 0; i < size; ++i) {
            const auto position = particles[i].getPosition();
            const auto velocity = particles[i].getVelocity();
            const auto force = particles[i].getForce();
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::posX), i}] = position[0];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::posY), i}] = position[1];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::posZ), i}] = position[2];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::velX), i}] = velocity[0];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::velY), i}] = velocity[1];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::velZ), i}] = velocity[2];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::forceX), i}] = force[0];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::forceY), i}] = force[1];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::forceZ), i}] = force[2];
            host[alpaka::Vec{static_cast<std::size_t>(Attribute::mass), i}] = FloatType{1};
        }
        alpaka::onHost::memcpy(queue, _data, host);
        alpaka::onHost::wait(queue);
    }

    template <typename FloatType>
    std::vector<Particle<FloatType>>
    AlpakaParticleSoA<FloatType>::toParticles(alpakaBackend::Queue const &queue) const {
        std::vector<Particle<FloatType>> out{_ref};
        auto host = alpaka::onHost::allocHost<FloatType>(alpaka::Vec<std::size_t, 2u>{propertyCount, size});
        alpaka::onHost::memcpy(queue, host, _data);
        alpaka::onHost::wait(queue);
        for (std::size_t i = 0; i < size; ++i) {
            out[i].setPosition({host[alpaka::Vec{static_cast<std::size_t>(Attribute::posX), i}],
                                host[alpaka::Vec{static_cast<std::size_t>(Attribute::posY), i}],
                                host[alpaka::Vec{static_cast<std::size_t>(Attribute::posZ), i}]});
            out[i].setVelocity({host[alpaka::Vec{static_cast<std::size_t>(Attribute::velX), i}],
                                host[alpaka::Vec{static_cast<std::size_t>(Attribute::velY), i}],
                                host[alpaka::Vec{static_cast<std::size_t>(Attribute::velZ), i}]});
            out[i].setForce({host[alpaka::Vec{static_cast<std::size_t>(Attribute::forceX), i}],
                             host[alpaka::Vec{static_cast<std::size_t>(Attribute::forceY), i}],
                             host[alpaka::Vec{static_cast<std::size_t>(Attribute::forceZ), i}]});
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
        if (n == 0)
            return;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        auto views = makeParticleViews(*_particles);
        PositionResetKernel<FloatType> kernel{dt,
                                              static_cast<FloatType>(_config.globalForce[0]),
                                              static_cast<FloatType>(_config.globalForce[1]),
                                              static_cast<FloatType>(_config.globalForce[2])};
        auto const extents = alpaka::Vec<std::size_t, 1u>{n};
        auto const exec = makeLinearExecutor();

        const auto start = std::chrono::high_resolution_clock::now();
        alpaka::onHost::concurrent<FloatType>(_queue,
                                              exec,
                                              extents,
                                              kernel,
                                              views.posX,
                                              views.posY,
                                              views.posZ,
                                              views.velX,
                                              views.velY,
                                              views.velZ,
                                              views.forceX,
                                              views.forceY,
                                              views.forceZ,
                                              views.oldForceX,
                                              views.oldForceY,
                                              views.oldForceZ);
        alpaka::onHost::wait(_queue);
        const auto end = std::chrono::high_resolution_clock::now();
        _timings.positionUpdateForceResetTime +=
            static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    }

    template <typename FloatType>
    void ImplAlpaka<FloatType>::updateVelocities() {
        PPB_MARKER_GPU_SCOPE(_velocitiesTag);
        const std::size_t n = _particles->size;
        if (n == 0)
            return;
        const auto dt = static_cast<FloatType>(_config.deltaT);

        auto views = makeParticleViews(*_particles);
        VelocityKernel<FloatType> kernel{dt};
        auto const extents = alpaka::Vec<std::size_t, 1u>{n};
        auto const exec = makeLinearExecutor();

        const auto start = std::chrono::high_resolution_clock::now();
        alpaka::onHost::concurrent<FloatType>(_queue,
                                              exec,
                                              extents,
                                              kernel,
                                              views.velX,
                                              views.velY,
                                              views.velZ,
                                              views.forceX,
                                              views.forceY,
                                              views.forceZ,
                                              views.oldForceX,
                                              views.oldForceY,
                                              views.oldForceZ);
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
                                         _particles->property(Attribute::posX),
                                         _particles->property(Attribute::posY),
                                         _particles->property(Attribute::posZ),
                                         _particles->property(Attribute::forceX),
                                         _particles->property(Attribute::forceY),
                                         _particles->property(Attribute::forceZ),
                                         _particles->property(Attribute::mass),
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
