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

    enum class ParticleProperty : std::size_t {
        posX,
        posY,
        posZ,
        velX,
        velY,
        velZ,
        forceX,
        forceY,
        forceZ,
        oldForceX,
        oldForceY,
        oldForceZ,
        mass,
        count
    };

    /** Structure-of-arrays storage for the particles on host and device. */
    template <typename FloatType>
    struct AlpakaParticleSoA {
        using float_type = FloatType;
        using Buffer2D = decltype(alpaka::onHost::alloc<FloatType>(
            std::declval<alpakaBackend::Device const &>(), std::declval<alpaka::Vec<std::size_t, 2u> const &>()));
        static constexpr std::size_t propertyCount = static_cast<std::size_t>(ParticleProperty::count);

        const std::vector<Particle<FloatType>> &_ref;
        std::size_t size;
        Buffer2D _data;

        auto property(ParticleProperty property) {
            std::size_t const pitch = alpaka::onHost::getPitches(_data)[0] / sizeof(FloatType);
            auto *ptr = alpaka::onHost::data(_data) + static_cast<std::size_t>(property) * pitch;
            return alpaka::makeView(alpaka::getApi(_data), ptr, AlpakaIdxVec{size}, alpaka::getAlignment(_data));
        }

        AlpakaParticleSoA(const std::vector<Particle<FloatType>> &particles, alpakaBackend::Device const &device,
                          alpakaBackend::Queue const &queue);

        std::vector<Particle<FloatType>> toParticles(alpakaBackend::Queue const &queue) const;
    };

    /** Alpaka v3 n-body implementation using velocity Verlet and a Lennard-Jones force.
     *
     * The force loop is the SIMD transform-reduce implementation. There is no
     * separate scalar n-body backend.
     */
    template <typename FloatType>
    class ImplAlpaka {
    protected:
        alpakaBackend::Device _device;
        alpakaBackend::Queue _queue;

        ParticleSimulationConfig<FloatType> _config;
        ParticleSimulationTimings _timings;
        std::optional<AlpakaParticleSoA<FloatType>> _particles{std::nullopt};

        const char *_positionsTag{"positions"};
        const char *_velocitiesTag{"velocities"};
        const char *_forcesTag{"forces"};

    public:
        using float_type = FloatType;

        explicit ImplAlpaka(const ParticleSimulationConfig<FloatType> &config);

        std::pair<std::vector<Particle<FloatType>>, ParticleSimulationTimings>
        simulate(const std::vector<Particle<FloatType>> &particles);

        void updatePositionsAndResetForce();

        void updateVelocities();

        void computeForces();
    };
} // namespace ppb
