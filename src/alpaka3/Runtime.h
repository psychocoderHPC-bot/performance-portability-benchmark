#pragma once

/**
 * @file Runtime.h
 *
 * Shared Alpaka v3 bootstrap for all ppb Alpaka v3 backends.
 *
 * The device specification and executor are selected once at compile time:
 * the CUDA target uses the CUDA API/executor, every other build falls back to
 * the host CPU with the OpenMP block executor. Having this in one place keeps the
 * four backends from carrying four copies of the same selection code.
 */

#include <alpaka/alpaka.hpp>

#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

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

    /** @brief Get a multidimensional mirror of a flat host vector for the queue device.
     *
     * For a host API the result is a non-owning view over @p in with the given
     * multidimensional @p extents. For a different API it is an owning Alpaka
     * buffer with those extents, filled from @p in.
     *
     * This is the general implementation for 1D and n-dimensional data. The
     * 2-argument overload supplies a 1D extent.
     *
     * @param in Flat host vector. It must outlive the returned view when the
     *           queue uses the host API.
     * @param queue Queue whose API and device decide whether a copy is needed.
     * @param extents Logical multidimensional extents of the data in @p in.
     * @return A view into @p in for host queues, otherwise an Alpaka buffer.
     */
    template<typename DataType>
    auto getMirror(
        std::vector<DataType> const& in,
        auto const& queue,
        alpaka::concepts::Vector auto const& extents)
    {
        using QueueApi = ALPAKA_TYPEOF(queue.getApi());
        assert(extents.product() <= in.size());
        auto hostView = alpaka::makeView(alpaka::api::host, in.data(), extents);

        if constexpr(alpaka::api::host == QueueApi{})
        {
            return hostView;
        }
        else
        {
            auto mirror = alpaka::onHost::alloc<DataType>(queue.getDevice(), extents);
            alpaka::onHost::memcpy(queue, mirror, hostView);
            return mirror;
        }
    }

    /** @brief Get a 1D mirror of a host vector for the queue device.
     *
     * This is the 1D convenience overload of the general n-dimensional
     * `getMirror(in, queue, extents)`.
     *
     * @param in Host vector. It must outlive the returned view when the queue
     *           uses the host API.
     * @param queue Queue whose API and device decide whether a copy is needed.
     * @return A view into @p in for host queues, otherwise an Alpaka buffer.
     */
    template<typename DataType>
    auto getMirror(std::vector<DataType> const& in, auto const& queue)
    {
        return getMirror(in, queue, alpaka::Vec<std::size_t, 1u>{in.size()});
    }

} // namespace ppb::alpaka3
