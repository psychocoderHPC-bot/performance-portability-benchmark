#pragma once

/**
 * @file Runtime.h
 *
 * Shared Alpaka v3 bootstrap for all ppb Alpaka v3 backends.
 *
 * The device specification and executor are selected once at compile time:
 * the CUDA target uses the CUDA API/executor, every other build falls back to
 * the host CPU with the serial executor. Having this in one place keeps the
 * four backends from carrying four copies of the same selection code.
 */

#include <alpaka/alpaka.hpp>

#include <cstdint>
#include <utility>

namespace ppb::alpaka3
{
#if defined(ALPAKA_CMAKE_TARGET_CUDA)
    inline constexpr auto deviceSpec
        = alpaka::onHost::DeviceSpec{alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu};
    inline constexpr auto computeExec = alpaka::exec::gpuCuda;
#elif defined(ALPAKA_CMAKE_TARGET_HIP)
    inline constexpr auto deviceSpec
        = alpaka::onHost::DeviceSpec{alpaka::api::hip, alpaka::deviceKind::amdGpu};
    inline constexpr auto computeExec = alpaka::exec::gpuHip;
#else
    inline constexpr auto deviceSpec
        = alpaka::onHost::DeviceSpec{alpaka::api::host, alpaka::deviceKind::cpu};
    inline constexpr auto computeExec = alpaka::exec::cpuOmpBlocks;
#endif

    /** Create the first device matching the compile-time selected specification. */
    inline auto makeDevice()
    {
        return alpaka::onHost::makeDeviceSelector(deviceSpec).makeDevice(0);
    }

    /** Concrete device type produced by the compile-time selected backend. */
    using Device = decltype(makeDevice());

    /** Create a blocking queue, matching the queue behaviour used by the Alpaka v2 backends. */
    inline auto makeQueue(Device& device)
    {
        return device.makeQueue(alpaka::queueKind::blocking);
    }

    /** Concrete blocking queue type produced by the compile-time selected backend. */
    using Queue = decltype(makeQueue(std::declval<Device&>()));
} // namespace ppb::alpaka3
