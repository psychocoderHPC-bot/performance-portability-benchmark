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
     * The inputs and the result use onHost::allocOrReuse, which borrows the
     * host vector on the host and allocates device storage otherwise. The
     * addition runs through alpaka's onHost::transform algorithm.
     */
    template <typename FloatType>
    struct AlpakaImpl {
        /** Float type of the implementation, required by the benchmark. */
        using float_type = FloatType;

        AlpakaImpl() : device(alpakaBackend::makeDevice()), queue(alpakaBackend::makeQueue(device)) {}

        std::pair<std::vector<float_type>, double> operator()(const std::vector<float_type> &a,
                                                              const std::vector<float_type> &b) {
            const std::size_t size = a.size();

            auto mirrorA = alpaka::onHost::allocOrReuse(device, a, alpaka::access::read);
            auto mirrorB = alpaka::onHost::allocOrReuse(device, b, alpaka::access::read);

            std::vector<float_type> result(size);
            auto resultMirror = alpaka::onHost::allocOrReuse(device, result, alpaka::access::write);

            mirrorA.copyIn(queue);
            mirrorB.copyIn(queue);

            const auto start = std::chrono::high_resolution_clock::now();
            alpaka::onHost::transform(queue, alpakaBackend::computeExec, resultMirror.getView(), std::plus{},
                                      mirrorA.getView(), mirrorB.getView());
            alpaka::onHost::wait(queue);
            const auto end = std::chrono::high_resolution_clock::now();
            const double elapsed_nanoseconds =
                static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

            resultMirror.copyBack(queue);
            alpaka::onHost::wait(queue);
            return std::make_pair(std::move(result), elapsed_nanoseconds);
        }

    private:
        alpakaBackend::Device device;
        alpakaBackend::Queue queue;
    };
} // namespace ppb
