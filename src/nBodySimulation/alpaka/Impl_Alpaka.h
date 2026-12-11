#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "common/alpaka/Runtime.h"
#include "nBodySimulation/NBodySimulation.h"
#include "nBodySimulation/Particle.h"

namespace ppb {
    using AlpakaIdxVec = alpaka::Vec<std::size_t, 1u>;

    /** Structure-of-arrays storage for the particles on host and device. */
    template <typename FloatType>
    struct AlpakaParticleSoA {
        using float_type = FloatType;
        using Buffer = decltype(alpaka::onHost::alloc<FloatType>(std::declval<alpakaBackend::Device const &>(),
                                                                 std::declval<AlpakaIdxVec const &>()));

        const std::vector<Particle<FloatType>> &_ref;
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

        AlpakaParticleSoA(const std::vector<Particle<FloatType>> &particles, alpakaBackend::Device const &device,
                          alpakaBackend::Queue const &queue);

        std::vector<Particle<FloatType>> toParticles(alpakaBackend::Queue const &queue) const;
    };

    /** Alpaka v3 n-body implementation using velocity Verlet and a Lennard-Jones force. */
    template <typename FloatType>
    class ImplAlpakaBase {
    protected:
        alpakaBackend::Device _device;
        alpakaBackend::Queue _queue;

        ParticleSimulationConfig<FloatType> _config;
        ParticleSimulationTimings _timings;
        std::optional<AlpakaParticleSoA<FloatType>> _particles{std::nullopt};

        /** Marker tags have to be unique within one executable, which also runs the SIMD variant. */
        const char *_positionsTag{"positions"};
        const char *_velocitiesTag{"velocities"};
        const char *_forcesTag{"forces"};

    public:
        using float_type = FloatType;

        explicit ImplAlpakaBase(const ParticleSimulationConfig<FloatType> &config);

        virtual ~ImplAlpakaBase() = default;

        std::pair<std::vector<Particle<FloatType>>, ParticleSimulationTimings>
        simulate(const std::vector<Particle<FloatType>> &particles);

        void updatePositionsAndResetForce();

        void updateVelocities();

        virtual void computeForces() = 0;
    };
} // namespace ppb
