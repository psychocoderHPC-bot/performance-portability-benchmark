#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "common/alpaka/Runtime.h"

namespace ppb {
    /** Alpaka v3 vector addition.
     *
     * The inputs use getMirror: a host view on the host, an allocated device buffer otherwise.
     * The result uses getResultMirror and is copied back only for non-host queues. The addition
     * runs through alpaka's onHost::transform algorithm.
     */
    template <typename FloatType>
    struct AlpakaImpl {
        /** Float type of the implementation, required by the benchmark. */
        using float_type = FloatType;

        AlpakaImpl() : device(alpakaBackend::makeDevice()), queue(alpakaBackend::makeQueue(device)) {}

        std::pair<std::vector<float_type>, double> operator()(const std::vector<float_type> &a,
                                                              const std::vector<float_type> &b) {
            using IdxVec = alpaka::Vec<std::size_t, 1u>;
            const std::size_t size = a.size();
            IdxVec const extent{size};

            auto mirrorA = ppb::alpakaBackend::getMirror(a, queue);
            auto mirrorB = ppb::alpakaBackend::getMirror(b, queue);

            std::vector<float_type> result(size);
            auto resultMirror = ppb::alpakaBackend::getResultMirror(result, queue, extent);

            const auto start = std::chrono::high_resolution_clock::now();
            alpaka::onHost::transform(queue, alpakaBackend::computeExec, resultMirror, std::plus{}, mirrorA,
                                      mirrorB);
            alpaka::onHost::wait(queue);
            const auto end = std::chrono::high_resolution_clock::now();
            const double elapsed_nanoseconds =
                static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

            using QueueApi = ALPAKA_TYPEOF(queue.getApi());
            if constexpr (!(alpaka::api::host == QueueApi{})) {
                auto resultView = alpaka::makeView(alpaka::api::host, result.data(), extent);
                alpaka::onHost::memcpy(queue, resultView, resultMirror);
                alpaka::onHost::wait(queue);
            }
            return std::make_pair(std::move(result), elapsed_nanoseconds);
        }

    private:
        alpakaBackend::Device device;
        alpakaBackend::Queue queue;
    };
} // namespace ppb
