#pragma once

/**
 * @file Runtime.h
 *
 * Shared Alpaka v3 bootstrap for all ppb Alpaka v3 backends.
 *
 * The device specification and executor are selected at compile time from
 * Alpaka's enabled backend list. CMake enables exactly one backend family
 * (host CPU, oneAPI, CUDA, or HIP), so the first entry is the selected backend.
 * Keeping this in one place keeps the four backends from carrying four copies
 * of the same selection code.
 */

#include <alpaka/alpaka.hpp>

#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ppb::alpakaBackend {
    /** All backend combinations enabled by the build. */
    inline constexpr auto backends =
        alpaka::onHost::allBackends(alpaka::onHost::enabledDeviceSpecs, alpaka::exec::enabledExecutors);

    /** First backend enabled by the build. CMake enables exactly one backend family. */
    inline constexpr auto backend = std::get<0>(backends);

    /** Device specification and executor selected at compile time from the backend list. */
    inline constexpr auto deviceSpec = alpaka::onHost::DeviceSpec{backend};
    inline constexpr auto computeExec = alpaka::getExecutor(backend);

    /** Create the first device matching the compile-time selected specification. */
    inline auto makeDevice() { return alpaka::onHost::makeDeviceSelector(deviceSpec).makeDevice(0); }

    /** Concrete device type produced by the compile-time selected backend. */
    using Device = decltype(makeDevice());

    /** Create a blocking queue, matching the queue behaviour used by the Alpaka v2 backends. */
    inline auto makeQueue(Device &device) { return device.makeQueue(alpaka::queueKind::blocking); }

    /** Concrete blocking queue type produced by the compile-time selected backend. */
    using Queue = decltype(makeQueue(std::declval<Device &>()));

} // namespace ppb::alpakaBackend
