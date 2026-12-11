#pragma once

#include "nBodySimulation/alpaka/Impl_Alpaka.h"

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

    /** SIMD variant of the Alpaka v3 n-body implementation.
     *
     * Only the force computation differs: it uses onAcc::SimdAlgo with the allThreads worker group
     * to reduce the Lennard-Jones contributions of all particles for each particle i. The position
     * and velocity kernels are inherited unchanged.
     */
    template<typename FloatType>
    class ImplAlpakaSimd : public ImplAlpaka<FloatType>
    {
    public:
        using float_type = FloatType;

        explicit ImplAlpakaSimd(const ParticleSimulationConfig<FloatType>& config)
            : ImplAlpaka<FloatType>(config)
        {
            this->_positionsTag = "positions-simd";
            this->_velocitiesTag = "velocities-simd";
            this->_forcesTag = "forces-simd";
        }

        void computeForces() final;
    };
} // namespace ppb
