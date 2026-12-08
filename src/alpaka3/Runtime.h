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
#else
    inline constexpr auto deviceSpec
        = alpaka::onHost::DeviceSpec{alpaka::api::host, alpaka::deviceKind::cpu};
    inline constexpr auto computeExec = alpaka::exec::cpuSerial;
#endif

    /** Create the first device matching the compile-time selected specification. */
    inline auto makeDevice()
    {
        return alpaka::onHost::makeDeviceSelector(deviceSpec).makeDevice(0);
    }

    /** Concrete device and queue types produced by the compile-time selected backend. */
    using Device = decltype(makeDevice());
    using Queue = decltype(std::declval<Device&>().makeQueue());

    /** Number of elements one worker should process for the selected device. */
    template<typename T>
    inline uint32_t elementsPerThread(auto const& handle)
    {
        return alpaka::getNumElemPerThread<T>(handle);
    }
} // namespace ppb::alpaka3
