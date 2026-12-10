#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "common/alpaka3/Runtime.h"
#include "nBodySimulation/NBodySimulation.h"
#include "nBodySimulation/Particle.h"

namespace ppb
{
    /** Three-component vector returned by the SIMD force transform-reduce.
     *
     * It mirrors HACCmk's DeltaMove: the type is simdized member-wise so that
     * onAcc::SimdAlgo::transformReduce can reduce it with std::plus.
     */
    template<typename T>
    struct Force3
    {
        T x;
        T y;
        T z;

        constexpr Force3 operator+(Force3 const& other) const
        {
            return Force3{x + other.x, y + other.y, z + other.z};
        }
    };

    /** Invoke f once per component (x, y, z) of every Force3 argument. */
    constexpr void alpakaSimdizedInvoke(auto&& f, alpaka::concepts::SpecializationOf<Force3> auto&&... args)
    {
        alpakaSimdizedInvoke(f, args.x...);
        alpakaSimdizedInvoke(f, args.y...);
        alpakaSimdizedInvoke(f, args.z...);
    }

    /** Turn a scalar Force3 into a Force3 of SIMD packs (HACCmk pattern). */
    template<uint32_t T_width, typename T>
    constexpr auto makeSimdized(Force3<T> const& value)
    {
        using SimdMemberType = ALPAKA_TYPEOF(alpaka::makeSimdized<T_width>(std::declval<T>()));
        Force3<SimdMemberType> result;
        alpakaSimdizedInvoke([](alpaka::concepts::Simd auto& lhs, auto const& rhs) { lhs = rhs; }, result, value);
        return result;
    }

    using Alpaka3IdxVec = alpaka::Vec<std::size_t, 1u>;

    /** Structure-of-arrays storage for the particles on host and device. */
    template<typename FloatType>
    struct Alpaka3ParticleSoA
    {
        using float_type = FloatType;
        using Buffer = decltype(alpaka::onHost::alloc<FloatType>(
            std::declval<alpaka3::Device const&>(),
            std::declval<Alpaka3IdxVec const&>()));

        const std::vector<Particle<FloatType>>& _ref;
        std::size_t size;

        Buffer posX;
        Buffer posY;
        Buffer posZ;
        Buffer velX;
        Buffer velY;
        Buffer velZ;
        Buffer forceX;
        Buffer forceY;
        Buffer forceZ;
        Buffer oldForceX;
        Buffer oldForceY;
        Buffer oldForceZ;
        Buffer mass;

        Alpaka3ParticleSoA(
            const std::vector<Particle<FloatType>>& particles,
            alpaka3::Device const& device,
            alpaka3::Queue const& queue);

        std::vector<Particle<FloatType>> toParticles(alpaka3::Queue const& queue) const;
    };

    /** Alpaka v3 n-body implementation using velocity Verlet and a Lennard-Jones force. */
    template<typename FloatType>
    class ImplAlpaka3
    {
    protected:
        alpaka3::Device _device;
        alpaka3::Queue _queue;

        ParticleSimulationConfig<FloatType> _config;
        ParticleSimulationTimings _timings;
        std::optional<Alpaka3ParticleSoA<FloatType>> _particles{std::nullopt};

        /** Marker tags have to be unique within one executable, which also runs the SIMD variant. */
        const char* _positionsTag{"positions"};
        const char* _velocitiesTag{"velocities"};
        const char* _forcesTag{"forces"};

    public:
        using float_type = FloatType;

        explicit ImplAlpaka3(const ParticleSimulationConfig<FloatType>& config);

        virtual ~ImplAlpaka3() = default;

        std::pair<std::vector<Particle<FloatType>>, ParticleSimulationTimings> simulate(
            const std::vector<Particle<FloatType>>& particles);

        void updatePositionsAndResetForce();

        void updateVelocities();

        virtual void computeForces();
    };
} // namespace ppb
