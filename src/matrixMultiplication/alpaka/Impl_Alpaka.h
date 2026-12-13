#pragma once

#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "common/alpaka/Runtime.h"
#include "matrixMultiplication/MatrixMultiplication.h"

namespace ppb
{
    /** Alpaka v3 matrix multiplication.
     *
     * Inputs and output are column-major, matching the shared benchmark. The kernel walks the
     * two-dimensional MxN index range with onAcc::makeIdxMap; the views carry the extents and
     * pitch, so the kernel needs no bounds check.
     */
    template<typename FloatType>
    class ImplAlpaka
    {
    public:
        using float_type = FloatType;
        using row_major = std::false_type;

        ImplAlpaka();

        std::pair<std::vector<FloatType>, double> operator()(
            const std::vector<FloatType>& a,
            const std::vector<FloatType>& b,
            const MatrixMultiplicationConfig& config);

    private:
        alpakaBackend::Device device;
        alpakaBackend::Queue queue;
    };
} // namespace ppb
