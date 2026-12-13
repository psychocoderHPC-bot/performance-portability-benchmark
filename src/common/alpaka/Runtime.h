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

#include <cassert>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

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
    template <typename DataType>
    auto getMirror(std::vector<DataType> const &in, auto const &queue, alpaka::concepts::Vector auto const &extents) {
        using QueueApi = ALPAKA_TYPEOF(queue.getApi());
        assert(extents.product() <= in.size());
        auto hostView = alpaka::makeView(alpaka::api::host, in.data(), extents);

        if constexpr (alpaka::api::host == QueueApi{}) {
            return hostView;
        }
        else {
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
    template <typename DataType>
    auto getMirror(std::vector<DataType> const &in, auto const &queue) {
        return ppb::alpakaBackend::getMirror(in, queue, alpaka::Vec<std::size_t, 1u>{in.size()});
    }


    /** @brief Get an uninitialized result mirror for a flat host vector.
     *
     * For a host API this is a mutable view over @p out. For a different API
     * it is an owning, uninitialized Alpaka buffer with @p extents. The caller
     * the caller must copy it back after the kernel when needed.
     *
     * @param out Host result vector. It must outlive the returned view when
     *            the queue uses the host API.
     * @param queue Queue whose API and device decide whether a copy is needed.
     * @param extents Logical multidimensional extents of the result.
     * @return A view into @p out for host queues, otherwise an Alpaka buffer.
     */
    template <typename DataType>
    auto getResultMirror(std::vector<DataType> &out, auto const &queue, alpaka::concepts::Vector auto const &extents) {
        using QueueApi = ALPAKA_TYPEOF(queue.getApi());
        assert(extents.product() <= out.size());

        if constexpr (alpaka::api::host == QueueApi{}) {
            return alpaka::makeView(alpaka::api::host, out.data(), extents);
        }
        else {
            return alpaka::onHost::alloc<DataType>(queue.getDevice(), extents);
        }
    }

} // namespace ppb::alpakaBackend
