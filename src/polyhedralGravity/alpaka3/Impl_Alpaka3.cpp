#include "common/Marker.h"
#include "polyhedralGravity/PolyhedralGravityDefinitions.h"

#include <alpaka/alpaka.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "alpaka3/Runtime.h"

namespace
{
    using Idx = std::size_t;
    using IdxVec = alpaka::Vec<Idx, 1u>;

    template<typename T>
    using DeviceBuffer = decltype(alpaka::onHost::alloc<T>(
        std::declval<ppb::alpaka3::Device const&>(),
        std::declval<IdxVec const&>()));

    template<typename T>
    using HostBuffer = decltype(alpaka::onHost::allocHost<T>(std::declval<IdxVec const&>()));

    inline IdxVec extentOf(const Idx n)
    {
        return IdxVec{n};
    }

    inline auto makeFrameSpec(const Idx n, ppb::alpaka3::Queue const& queue)
    {
        IdxVec const extent{n};
        IdxVec chunkSize = 256;
        uint32_t const elementsPerThread = ppb::alpaka3::elementsPerThread<FloatType>(queue);
        return alpaka::onHost::FrameSpec{
            alpaka::divCeil(extent, chunkSize * std::size_t(elementsPerThread)),
            chunkSize,
            ppb::alpaka3::computeExec};
    }

    /**
     * Precomputes the plane unit normals, the only per-face geometry that is cached
     * rather than recomputed for every evaluation point.
     */
    struct InitKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            alpaka::concepts::IMdSpan auto const vertices,
            alpaka::concepts::IMdSpan auto const faces,
            alpaka::concepts::IMdSpan auto normals,
            const Idx num_faces) const
        {
            // nvcc 12.5 ICEs on a structured binding over makeIdxMap; use a named range variable.
            for (auto idx : alpaka::onAcc::makeIdxMap(
                     acc,
                     alpaka::onAcc::worker::threadsInGrid,
                     alpaka::IdxRange{IdxVec{num_faces}}))
            {
                auto const i = idx.x();
                const Array3Triplet face = {
                    vertices[faces[i][0]],
                    vertices[faces[i][1]],
                    vertices[faces[i][2]]};

                normals[i] = normal(face[1] - face[0], face[2] - face[1]);
            }
        }
    };

    /**
     * Evaluates the polyhedral gravity model for a single face with respect to the
     * computation point and stores the (not yet reduced) per-face contribution.
     */
    struct EvalKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            alpaka::concepts::IMdSpan auto const vertices,
            alpaka::concepts::IMdSpan auto const faces,
            alpaka::concepts::IMdSpan auto const normals,
            alpaka::concepts::IMdSpan auto results,
            const Idx num_faces,
            const FloatType p1,
            const FloatType p2,
            const FloatType p3) const
        {
            for (auto idx : alpaka::onAcc::makeIdxMap(
                     acc,
                     alpaka::onAcc::worker::threadsInGrid,
                     alpaka::IdxRange{IdxVec{num_faces}}))
            {
                auto const i = idx.x();
                const Array3 point{p1, p2, p3};

                const Array3Triplet face = {
                    vertices[faces[i][0]] - point,
                    vertices[faces[i][1]] - point,
                    vertices[faces[i][2]] - point};
                const Array3 planeUnitNormal = normals[i];

                //region 1-01 Step: Compute the segment vectors G_pq (recomputed rather than read from a cache)
                const Array3Triplet segmentVectors = {face[1] - face[0], face[2] - face[1], face[0] - face[2]};
                //endregion

                //region 1-04 to 1-07 Step: Compute sigma_p, h_p and P' from the projection of the face onto N_p
                const FloatType planeProjection = dot(planeUnitNormal, face[0]);
                const FloatType planeNormalOrientation = sgn(planeProjection);
                const FloatType planeDistance = std::abs(planeProjection);
                const Array3 orthogonalProjectionPointOnPlane = planeUnitNormal * planeProjection;
                //endregion

                //region 1-08 to 1-12 Step: Compute sigma_pq, h_pq, l1, l2, s1, s2 and the norms of P' - v_q without forming P''
                const Array3 vertexNorms = {euclideanNorm(face[0]), euclideanNorm(face[1]), euclideanNorm(face[2])};
                Array3Triplet segmentUnitNormals{};
                Array3 segmentNormalOrientations{};
                Array3 segmentDistances{};
                Array3 projectionPointVertexNorms{};
                Distance distances[3];
                for (unsigned int index = 0; index < 3; ++index)
                {
                    const Array3 relativeProjectionPoint = orthogonalProjectionPointOnPlane - face[index];
                    projectionPointVertexNorms[index] = euclideanNorm(relativeProjectionPoint);

                    // n_pq is normalized by |G_pq|, which is |G_pq x N_p| since N_p is a unit vector perpendicular to G_pq
                    const FloatType squaredSegmentNorm = dot(segmentVectors[index], segmentVectors[index]);
                    const FloatType inverseSegmentNorm = 1 / std::sqrt(squaredSegmentNorm);
                    const FloatType segmentNorm = squaredSegmentNorm * inverseSegmentNorm;
                    segmentUnitNormals[index] = cross(segmentVectors[index], planeUnitNormal) * inverseSegmentNorm;

                    const FloatType normalProjection = dot(segmentUnitNormals[index], relativeProjectionPoint);
                    segmentNormalOrientations[index] = -sgn(normalProjection);
                    segmentDistances[index] = std::abs(normalProjection);

                    const FloatType alongSegment = dot(relativeProjectionPoint, segmentVectors[index]) * inverseSegmentNorm;
                    Distance &distance = distances[index];
                    distance.l1 = vertexNorms[index];
                    distance.l2 = vertexNorms[(index + 1) % 3];
                    distance.s1 = std::abs(alongSegment);
                    distance.s2 = std::abs(alongSegment - segmentNorm);

                    // The 1., 2. and 3. Option of Tsoulis (2021) all amount to s1 = -u and s2 = |G_pq| - u
                    if (std::abs(distance.s1 - distance.l1) >= EPSILON_ZERO
                        || std::abs(distance.s2 - distance.l2) >= EPSILON_ZERO)
                    {
                        distance.s1 = -alongSegment;
                        distance.s2 = segmentNorm - alongSegment;
                    }
                    else if (distance.s2 < distance.s1)
                    {
                        distance.s1 = -distance.s1;
                        distance.s2 = -distance.s2;
                        distance.l1 = -distance.l1;
                        distance.l2 = -distance.l2;
                    }
                    else if (std::abs(distance.s2 - distance.s1) < EPSILON_ZERO)
                    {
                        distance.s1 = -distance.s1;
                        distance.l1 = -distance.l1;
                    }
                }
                //endregion

                //region 1-13 Step: Compute the transcendental expressions LN_pq and AN_pq, evaluated unconditionally and selected
                TranscendentalExpression transcendentalExpressions[3];
                for (unsigned int index = 0; index < 3; ++index)
                {
                    const Distance &distance = distances[index];
                    const FloatType r1Norm = projectionPointVertexNorms[(index + 1) % 3];
                    const FloatType r2Norm = projectionPointVertexNorms[index];

                    const bool logarithmVanishes
                        = (segmentNormalOrientations[index] == 0 && (r1Norm < EPSILON_ZERO || r2Norm < EPSILON_ZERO))
                          || (std::abs(distance.s1 + distance.s2) < EPSILON_ZERO
                              && std::abs(distance.l1 + distance.l2) < EPSILON_ZERO);
                    const FloatType logarithm = std::log((distance.s2 + distance.l2) / (distance.s1 + distance.l1));
                    transcendentalExpressions[index].ln = logarithmVanishes ? 0 : logarithm;

                    // atan(x) - atan(y) = atan((x - y) / (1 + xy)), which misses a whole PI (with the sign of x) if 1 + xy < 0
                    const bool arcTangentVanishes = planeDistance < EPSILON_ZERO || segmentDistances[index] < EPSILON_ZERO;
                    const FloatType upper = (planeDistance * distance.s2) / (segmentDistances[index] * distance.l2);
                    const FloatType lower = (planeDistance * distance.s1) / (segmentDistances[index] * distance.l1);
                    const FloatType denominator = 1 + upper * lower;
                    const FloatType branchOffset = denominator < 0 ? (upper < 0 ? -PI : PI) : 0;
                    const FloatType arcTangent = std::atan((upper - lower) / denominator) + branchOffset;
                    transcendentalExpressions[index].an = arcTangentVanishes ? 0 : arcTangent;
                }
                //endregion

                //region 1-14 Step: Compute the singularities sing A = factor * h_p and sing B = factor * sigma_p * N_p
                const bool allInside = segmentNormalOrientations[0] == 1 && segmentNormalOrientations[1] == 1
                                       && segmentNormalOrientations[2] == 1;
                bool anyOnLine = false;
                bool anyAtVertex = false;
                unsigned int vertexSegment = 0;
                bool vertexIsSegmentEnd = false;
                for (unsigned int index = 0; index < 3; ++index)
                {
                    if (segmentNormalOrientations[index] != 0)
                        continue;
                    const FloatType r1Norm = projectionPointVertexNorms[(index + 1) % 3];
                    const FloatType r2Norm = projectionPointVertexNorms[index];
                    const FloatType squaredSegmentNorm = dot(segmentVectors[index], segmentVectors[index]);
                    const bool atVertex = r1Norm < EPSILON_ZERO || r2Norm < EPSILON_ZERO;
                    anyOnLine |= !atVertex && r1Norm * r1Norm < squaredSegmentNorm
                                 && r2Norm * r2Norm < squaredSegmentNorm;
                    vertexSegment = anyAtVertex ? vertexSegment : index;
                    vertexIsSegmentEnd = anyAtVertex ? vertexIsSegmentEnd : r1Norm < EPSILON_ZERO;
                    anyAtVertex |= atVertex;
                }
                FloatType vertexAngle = 0;
                if (anyAtVertex)
                {
                    const Array3 &g1 = vertexIsSegmentEnd ? segmentVectors[vertexSegment]
                                                          : segmentVectors[(vertexSegment + 2) % 3];
                    const Array3 &g2 = vertexIsSegmentEnd ? segmentVectors[(vertexSegment + 1) % 3]
                                                          : segmentVectors[vertexSegment];
                    const FloatType gdot = -dot(g1, g2);
                    vertexAngle = gdot == 0 ? PI_2 : std::acos(gdot / (euclideanNorm(g1) * euclideanNorm(g2)));
                }
                const FloatType singularityFactor = allInside ? -PI2 : anyOnLine ? -PI : -vertexAngle;
                const Singularity singularities{
                    singularityFactor * planeDistance,
                    planeUnitNormal * (singularityFactor * planeNormalOrientation)};
                //endregion

                //region 2. Step: Sum 1 for potential and acceleration
                FloatType sum1PotentialAcceleration = 0;
                for (unsigned int index = 0; index < 3; ++index)
                    sum1PotentialAcceleration += segmentNormalOrientations[index] * segmentDistances[index]
                                                 * transcendentalExpressions[index].ln;
                //endregion

                //region 3. Step: Sum 1 for the gradiometric tensor
                Array3 sum1Tensor{};
                for (unsigned int index = 0; index < 3; ++index)
                    sum1Tensor = sum1Tensor + segmentUnitNormals[index] * transcendentalExpressions[index].ln;
                //endregion

                //region 4. Step: Sum 2 (shared by all result parameters)
                FloatType sum2 = 0;
                for (unsigned int index = 0; index < 3; ++index)
                    sum2 += segmentNormalOrientations[index] * transcendentalExpressions[index].an;
                //endregion

                //region 5. Step: Sum for potential and acceleration
                const FloatType planeSumPotentialAcceleration
                    = sum1PotentialAcceleration + planeDistance * sum2 + singularities.a;
                //endregion

                //region 6. Step: Sum for tensor
                const Array3 subSum = (sum1Tensor + (planeUnitNormal * (planeNormalOrientation * sum2))) + singularities.b;
                const Array3 first = planeUnitNormal * subSum;
                const Array3 reorderedNp = {planeUnitNormal[0], planeUnitNormal[0], planeUnitNormal[1]};
                const Array3 reorderedSubSum = {subSum[1], subSum[2], subSum[2]};
                const Array3 second = reorderedNp * reorderedSubSum;
                //endregion

                //region 7. Step: Store the per-face contribution (prefix applied on the host)
                results[i] = GravityModelResult{
                    planeNormalOrientation * planeDistance * planeSumPotentialAcceleration,
                    planeUnitNormal * planeSumPotentialAcceleration,
                    concat(first, second)};
                //endregion
            }
        }
    };

    class GravityEvaluable : public GravityEvaluableBase
    {
    public:
        GravityEvaluable(
            const std::vector<Array3> &Vertices,
            const std::vector<IndexArray3> &Faces,
            const double density)
            : GravityEvaluableBase(Vertices, Faces, density)
            , _device(ppb::alpaka3::makeDevice())
            , _queue(_device.makeQueue())
            , _vertices_d(alpaka::onHost::alloc<Array3>(_device, extentOf(Vertices.size())))
            , _faces_d(alpaka::onHost::alloc<IndexArray3>(_device, extentOf(Faces.size())))
            , _normals_d(alpaka::onHost::alloc<Array3>(_device, extentOf(Faces.size())))
            , _results_d(alpaka::onHost::alloc<GravityModelResult>(_device, extentOf(Faces.size())))
            , _results_h(alpaka::onHost::allocHost<GravityModelResult>(extentOf(Faces.size())))
        {
        }

        GravityModelResult evaluate(const Array3 &Point) override
        {
            if (!_initialized)
                init();
            PPB_MARKER_GPU_SCOPE("evaluate");

            const Idx num_faces = _faces.size();
            auto frameSpec = makeFrameSpec(num_faces, _queue);

            EvalKernel evalKernel;
            auto taskKernel = alpaka::KernelBundle{
                evalKernel,
                _vertices_d,
                _faces_d,
                _normals_d,
                _results_d,
                num_faces,
                Point[0],
                Point[1],
                Point[2]};
            _queue.enqueue(frameSpec, taskKernel);

            // Copy the per-face contributions back into the preallocated host buffer and reduce them on the host.
            alpaka::onHost::memcpy(_queue, _results_h, _results_d);
            alpaka::onHost::wait(_queue);

            GravityModelResult result{};
            for (Idx i = 0; i < num_faces; ++i)
                result += _results_h[i];

            const double prefix = GRAVITATIONAL_CONSTANT * _density;
            result.potential = (result.potential * prefix) / 2.0;
            result.acceleration = result.acceleration * (-1.0 * prefix);
            result.gradiometricTensor = result.gradiometricTensor * prefix;
            return result;
        }

    private:
        void init()
        {
            PPB_MARKER_GPU_SCOPE("init");
            const Idx num_vertices = _vertices.size();
            const Idx num_faces = _faces.size();

            auto verticesView
                = alpaka::makeView(alpaka::api::host, const_cast<Array3 *>(_vertices.data()), extentOf(num_vertices));
            auto facesView = alpaka::makeView(
                alpaka::api::host,
                const_cast<IndexArray3 *>(_faces.data()),
                extentOf(num_faces));
            alpaka::onHost::memcpy(_queue, _vertices_d, verticesView);
            alpaka::onHost::memcpy(_queue, _faces_d, facesView);

            auto frameSpec = makeFrameSpec(num_faces, _queue);
            InitKernel initKernel;
            auto taskKernel = alpaka::KernelBundle{
                initKernel,
                _vertices_d,
                _faces_d,
                _normals_d,
                num_faces};
            _queue.enqueue(frameSpec, taskKernel);
            alpaka::onHost::wait(_queue);

            _initialized = true;
        }

        ppb::alpaka3::Device _device;
        ppb::alpaka3::Queue _queue;

        DeviceBuffer<Array3> _vertices_d;
        DeviceBuffer<IndexArray3> _faces_d;
        DeviceBuffer<Array3> _normals_d;
        DeviceBuffer<GravityModelResult> _results_d;
        HostBuffer<GravityModelResult> _results_h;
    };
} // namespace

GlobalResources::GlobalResources(int &argc, char *argv[]) {}
GlobalResources::~GlobalResources() = default;

std::unique_ptr<GravityEvaluableBase> create_gravity_evaluable(
    const std::vector<Array3> &Vertices,
    const std::vector<IndexArray3> &Faces,
    double density)
{
    return std::make_unique<GravityEvaluable>(Vertices, Faces, density);
}
