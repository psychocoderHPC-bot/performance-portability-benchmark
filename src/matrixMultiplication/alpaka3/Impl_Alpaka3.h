#pragma once

#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "alpaka3/Runtime.h"
#include "matrixMultiplication/MatrixMultiplication.h"

namespace ppb
{
    /** Alpaka v3 matrix multiplication.
     *
     * Inputs and output are column-major, matching the shared benchmark. The kernel walks a flat
     * one-dimensional index range with onAcc::makeIdxMap and reconstructs the column-major indices
     * from it.
     */
    template<typename FloatType>
    class ImplAlpaka3
    {
    public:
        using float_type = FloatType;
        using row_major = std::false_type;

        ImplAlpaka3();

        std::pair<std::vector<FloatType>, double> operator()(
            const std::vector<FloatType>& a,
            const std::vector<FloatType>& b,
            const MatrixMultiplicationConfig& config);

    private:
        alpaka3::Device device;
        alpaka3::Queue queue;
    };
} // namespace ppb
