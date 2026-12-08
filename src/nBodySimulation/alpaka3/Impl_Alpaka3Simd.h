#pragma once

#include "Impl_Alpaka3.h"

namespace ppb
{
    /** SIMD variant of the Alpaka v3 n-body implementation.
     *
     * Only the force computation differs: it uses onAcc::SimdAlgo with the allThreads worker group
     * to reduce the Lennard-Jones contributions of all particles for each particle i. The position
     * and velocity kernels are inherited unchanged.
     */
    template<typename FloatType>
    class ImplAlpaka3Simd : public ImplAlpaka3<FloatType>
    {
    public:
        using float_type = FloatType;

        explicit ImplAlpaka3Simd(const ParticleSimulationConfig<FloatType>& config)
            : ImplAlpaka3<FloatType>(config)
        {
            this->_positionsTag = "positions-simd";
            this->_velocitiesTag = "velocities-simd";
            this->_forcesTag = "forces-simd";
        }

        void computeForces() final;
    };
} // namespace ppb
