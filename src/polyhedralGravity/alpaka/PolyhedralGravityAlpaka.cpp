#include "common/Marker.h"
#include "polyhedralGravity/PolyhedralGravityDefinitions.h"

#include <alpaka/alpaka.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/alpaka/Runtime.h"

namespace {
    using Idx = std::size_t;
    using IdxVec = alpaka::Vec<Idx, 1u>;

    template <typename T>
    using DeviceBuffer =
        decltype(alpaka::onHost::alloc<T>(std::declval<ppb::alpakaBackend::Device const &>(), std::declval<Idx>()));

    template <typename T>
    using HostBuffer = decltype(alpaka::onHost::allocHost<T>(std::declval<Idx>()));

    using VertexMirror = decltype(ppb::alpakaBackend::getMirror(std::declval<std::vector<Array3> const &>(),
                                                                std::declval<ppb::alpakaBackend::Queue const &>()));
    using FaceMirror = decltype(ppb::alpakaBackend::getMirror(std::declval<std::vector<IndexArray3> const &>(),
                                                              std::declval<ppb::alpakaBackend::Queue const &>()));

    /** Euclidean norm using the Alpaka device math implementation. */
    ALPAKA_FN_ACC inline FloatType euclideanNormAlpaka(const Array3 &a) { return alpaka::math::sqrt(dot(a, a)); }

    /** Face normal using the Alpaka device math implementation. */
    ALPAKA_FN_ACC inline Array3 normalAlpaka(const Array3 &first, const Array3 &second) {
        const Array3 crossProduct = cross(first, second);
        return crossProduct / euclideanNormAlpaka(crossProduct);
    }

    /**
     * Precomputes the plane unit normals, the only per-face geometry that is cached
     * rather than recomputed for every evaluation point.
     */
    ALPAKA_FN_ACC inline Array3 faceNormal(auto const &vertices, auto const &faces, Idx i) {
        const Array3Triplet face = {vertices[faces[i][0]], vertices[faces[i][1]], vertices[faces[i][2]]};
        return normalAlpaka(face[1] - face[0], face[2] - face[1]);
    }

    /** Compute one plane normal per face without an index buffer. */
    struct NormalKernel {
        ALPAKA_FN_ACC void operator()(auto const &acc, auto vertices, auto faces, auto normals, Idx numFaces) const {
            using namespace alpaka;
            for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::linearThreadsInGrid, IdxRange{numFaces}))
                normals[idx.x()] = faceNormal(vertices, faces, idx.x());
        }
    };

    /**
     * Evaluates the polyhedral gravity model for a single face with respect to the
     * computation point and returns the (not yet reduced) per-face contribution.
     */
    template <typename T_VertexView, typename T_FaceView, typename T_NormalView>
    struct EvalFunctor {
        T_VertexView vertices;
        T_FaceView faces;
        T_NormalView normals;
        FloatType p1;
        FloatType p2;
        FloatType p3;

        ALPAKA_FN_ACC GravityModelResult operator()(const Idx i) const {
            const Array3 point{p1, p2, p3};

            const Array3Triplet face = {vertices[faces[i][0]] - point, vertices[faces[i][1]] - point,
                                        vertices[faces[i][2]] - point};
            const Array3 planeUnitNormal = normals[i];

            // region 1-01 Step: Compute the segment vectors G_pq (recomputed rather than read from a cache)
            const Array3Triplet segmentVectors = {face[1] - face[0], face[2] - face[1], face[0] - face[2]};
            // endregion

            // region 1-04 to 1-07 Step: Compute sigma_p, h_p and P' from the projection of the face onto N_p
            const FloatType planeProjection = dot(planeUnitNormal, face[0]);
            const FloatType planeNormalOrientation = sgn(planeProjection);
            const FloatType planeDistance = alpaka::math::abs(planeProjection);
            const Array3 orthogonalProjectionPointOnPlane = planeUnitNormal * planeProjection;
            // endregion

            // region 1-08 to 1-12 Step: Compute sigma_pq, h_pq, l1, l2, s1, s2 and the norms of P' - v_q without
            // forming P''
            const Array3 vertexNorms = {euclideanNormAlpaka(face[0]), euclideanNormAlpaka(face[1]),
                                        euclideanNormAlpaka(face[2])};
            Array3Triplet segmentUnitNormals{};
            Array3 segmentNormalOrientations{};
            Array3 segmentDistances{};
            Array3 projectionPointVertexNorms{};
            Distance distances[3];
            for (unsigned int index = 0; index < 3; ++index) {
                const Array3 relativeProjectionPoint = orthogonalProjectionPointOnPlane - face[index];
                projectionPointVertexNorms[index] = euclideanNormAlpaka(relativeProjectionPoint);

                // n_pq is normalized by |G_pq|, which is |G_pq x N_p| since N_p is a unit vector perpendicular to G_pq
                const FloatType squaredSegmentNorm = dot(segmentVectors[index], segmentVectors[index]);
                const FloatType inverseSegmentNorm = 1 / alpaka::math::sqrt(squaredSegmentNorm);
                const FloatType segmentNorm = squaredSegmentNorm * inverseSegmentNorm;
                segmentUnitNormals[index] = cross(segmentVectors[index], planeUnitNormal) * inverseSegmentNorm;

                const FloatType normalProjection = dot(segmentUnitNormals[index], relativeProjectionPoint);
                segmentNormalOrientations[index] = -sgn(normalProjection);
                segmentDistances[index] = alpaka::math::abs(normalProjection);

                const FloatType alongSegment = dot(relativeProjectionPoint, segmentVectors[index]) * inverseSegmentNorm;
                Distance &distance = distances[index];
                distance.l1 = vertexNorms[index];
                distance.l2 = vertexNorms[(index + 1) % 3];
                distance.s1 = alpaka::math::abs(alongSegment);
                distance.s2 = alpaka::math::abs(alongSegment - segmentNorm);

                // The 1., 2. and 3. Option of Tsoulis (2021) all amount to s1 = -u and s2 = |G_pq| - u
                if (alpaka::math::abs(distance.s1 - distance.l1) >= EPSILON_ZERO ||
                    alpaka::math::abs(distance.s2 - distance.l2) >= EPSILON_ZERO) {
                    distance.s1 = -alongSegment;
                    distance.s2 = segmentNorm - alongSegment;
                }
                else if (distance.s2 < distance.s1) {
                    distance.s1 = -distance.s1;
                    distance.s2 = -distance.s2;
                    distance.l1 = -distance.l1;
                    distance.l2 = -distance.l2;
                }
                else if (alpaka::math::abs(distance.s2 - distance.s1) < EPSILON_ZERO) {
                    distance.s1 = -distance.s1;
                    distance.l1 = -distance.l1;
                }
            }
            // endregion

            // region 1-13 Step: Compute the transcendental expressions LN_pq and AN_pq, evaluated unconditionally and
            // selected
            TranscendentalExpression transcendentalExpressions[3];
            for (unsigned int index = 0; index < 3; ++index) {
                const Distance &distance = distances[index];
                const FloatType r1Norm = projectionPointVertexNorms[(index + 1) % 3];
                const FloatType r2Norm = projectionPointVertexNorms[index];

                const bool logarithmVanishes =
                    (segmentNormalOrientations[index] == 0 && (r1Norm < EPSILON_ZERO || r2Norm < EPSILON_ZERO)) ||
                    (alpaka::math::abs(distance.s1 + distance.s2) < EPSILON_ZERO &&
                     alpaka::math::abs(distance.l1 + distance.l2) < EPSILON_ZERO);
                const FloatType logarithm =
                    alpaka::math::log((distance.s2 + distance.l2) / (distance.s1 + distance.l1));
                transcendentalExpressions[index].ln = logarithmVanishes ? 0 : logarithm;

                // atan(x) - atan(y) = atan((x - y) / (1 + xy)), which misses a whole PI (with the sign of x) if 1 + xy
                // < 0
                const bool arcTangentVanishes = planeDistance < EPSILON_ZERO || segmentDistances[index] < EPSILON_ZERO;
                const FloatType upper = (planeDistance * distance.s2) / (segmentDistances[index] * distance.l2);
                const FloatType lower = (planeDistance * distance.s1) / (segmentDistances[index] * distance.l1);
                const FloatType denominator = 1 + upper * lower;
                const FloatType branchOffset = denominator < 0 ? (upper < 0 ? -PI : PI) : 0;
                const FloatType arcTangent = alpaka::math::atan((upper - lower) / denominator) + branchOffset;
                transcendentalExpressions[index].an = arcTangentVanishes ? 0 : arcTangent;
            }
            // endregion

            // region 1-14 Step: Compute the singularities sing A = factor * h_p and sing B = factor * sigma_p * N_p
            const bool allInside = segmentNormalOrientations[0] == 1 && segmentNormalOrientations[1] == 1 &&
                segmentNormalOrientations[2] == 1;
            bool anyOnLine = false;
            bool anyAtVertex = false;
            unsigned int vertexSegment = 0;
            bool vertexIsSegmentEnd = false;
            for (unsigned int index = 0; index < 3; ++index) {
                if (segmentNormalOrientations[index] != 0)
                    continue;
                const FloatType r1Norm = projectionPointVertexNorms[(index + 1) % 3];
                const FloatType r2Norm = projectionPointVertexNorms[index];
                const FloatType squaredSegmentNorm = dot(segmentVectors[index], segmentVectors[index]);
                const bool atVertex = r1Norm < EPSILON_ZERO || r2Norm < EPSILON_ZERO;
                anyOnLine |= !atVertex && r1Norm * r1Norm < squaredSegmentNorm && r2Norm * r2Norm < squaredSegmentNorm;
                vertexSegment = anyAtVertex ? vertexSegment : index;
                vertexIsSegmentEnd = anyAtVertex ? vertexIsSegmentEnd : r1Norm < EPSILON_ZERO;
                anyAtVertex |= atVertex;
            }
            FloatType vertexAngle = 0;
            if (anyAtVertex) {
                const Array3 &g1 =
                    vertexIsSegmentEnd ? segmentVectors[vertexSegment] : segmentVectors[(vertexSegment + 2) % 3];
                const Array3 &g2 =
                    vertexIsSegmentEnd ? segmentVectors[(vertexSegment + 1) % 3] : segmentVectors[vertexSegment];
                const FloatType gdot = -dot(g1, g2);
                vertexAngle =
                    gdot == 0 ? PI_2 : alpaka::math::acos(gdot / (euclideanNormAlpaka(g1) * euclideanNormAlpaka(g2)));
            }
            const FloatType singularityFactor = allInside ? -PI2 : anyOnLine ? -PI : -vertexAngle;
            const Singularity singularities{singularityFactor * planeDistance,
                                            planeUnitNormal * (singularityFactor * planeNormalOrientation)};
            // endregion

            // region 2. Step: Sum 1 for potential and acceleration
            FloatType sum1PotentialAcceleration = 0;
            for (unsigned int index = 0; index < 3; ++index)
                sum1PotentialAcceleration +=
                    segmentNormalOrientations[index] * segmentDistances[index] * transcendentalExpressions[index].ln;
            // endregion

            // region 3. Step: Sum 1 for the gradiometric tensor
            Array3 sum1Tensor{};
            for (unsigned int index = 0; index < 3; ++index)
                sum1Tensor = sum1Tensor + segmentUnitNormals[index] * transcendentalExpressions[index].ln;
            // endregion

            // region 4. Step: Sum 2 (shared by all result parameters)
            FloatType sum2 = 0;
            for (unsigned int index = 0; index < 3; ++index)
                sum2 += segmentNormalOrientations[index] * transcendentalExpressions[index].an;
            // endregion

            // region 5. Step: Sum for potential and acceleration
            const FloatType planeSumPotentialAcceleration =
                sum1PotentialAcceleration + planeDistance * sum2 + singularities.a;
            // endregion

            // region 6. Step: Sum for tensor
            const Array3 subSum = (sum1Tensor + (planeUnitNormal * (planeNormalOrientation * sum2))) + singularities.b;
            const Array3 first = planeUnitNormal * subSum;
            const Array3 reorderedNp = {planeUnitNormal[0], planeUnitNormal[0], planeUnitNormal[1]};
            const Array3 reorderedSubSum = {subSum[1], subSum[2], subSum[2]};
            const Array3 second = reorderedNp * reorderedSubSum;
            // endregion

            // region 7. Step: Store the per-face contribution (prefix applied on the host)
            return GravityModelResult{planeNormalOrientation * planeDistance * planeSumPotentialAcceleration,
                                      planeUnitNormal * planeSumPotentialAcceleration, concat(first, second)};
            // endregion
        }
    };

    template <typename T_VertexView, typename T_FaceView, typename T_NormalView, typename... T_Args>
    auto makeEvalFunctor(T_VertexView &&vertices, T_FaceView &&faces, T_NormalView &&normals, T_Args &&...args) {
        return EvalFunctor<std::remove_cvref_t<T_VertexView>, std::remove_cvref_t<T_FaceView>,
                           std::remove_cvref_t<T_NormalView>>{
            std::forward<T_VertexView>(vertices), std::forward<T_FaceView>(faces), std::forward<T_NormalView>(normals),
            std::forward<T_Args>(args)...};
    }

    /** Frame specification used by the fused evaluation/reduction kernel. */
    inline auto evaluationFrameSpec(ppb::alpakaBackend::Device const &device, Idx numFaces) {
        return alpaka::onHost::getFrameSpec(device, ppb::alpakaBackend::computeExec, IdxVec{numFaces});
    }

    /** Evaluate all faces and reduce each block to one partial result. */
    template <typename T_VertexView, typename T_FaceView, typename T_NormalView>
    struct EvalReduceKernel {
        T_VertexView vertices;
        T_FaceView faces;
        T_NormalView normals;
        FloatType p1;
        FloatType p2;
        FloatType p3;
        uint32_t dynSharedMemBytes = 0u;

        ALPAKA_FN_ACC void operator()(auto const &acc, alpaka::concepts::IMdSpan auto partials, Idx numFaces) const {
            using namespace alpaka;
            auto const threadCount = acc[layer::thread].count().product();
            auto const threadIdx = linearize(acc[layer::thread].count(), acc[layer::thread].idx());
            auto const blockIdx = linearize(acc[layer::block].count(), acc[layer::block].idx());

            auto eval = makeEvalFunctor(vertices, faces, normals, p1, p2, p3);
            GravityModelResult local{};
            for (auto idx : onAcc::makeIdxMap(acc, onAcc::worker::linearThreadsInGrid, IdxRange{numFaces}))
                local = std::plus{}(local, eval(idx.x()));

            auto *shared = onAcc::getDynSharedMem<GravityModelResult>(acc);
            auto const linearThreadIdx = static_cast<uint32_t>(threadIdx);
            shared[linearThreadIdx] = local;
            onAcc::syncBlockThreads(acc);

            for (uint32_t offset = static_cast<uint32_t>(threadCount) / 2u; offset > 0u; offset /= 2u) {
                if (linearThreadIdx < offset)
                    shared[linearThreadIdx] = std::plus{}(shared[linearThreadIdx], shared[linearThreadIdx + offset]);
                onAcc::syncBlockThreads(acc);
            }

            if (linearThreadIdx == 0u)
                partials[Vec<uint32_t, 1u>{static_cast<uint32_t>(blockIdx)}] = shared[0];
        }
    };

    template <typename T_VertexView, typename T_FaceView, typename T_NormalView, typename... T_Args>
    auto makeEvalReduceKernel(T_VertexView &&vertices, T_FaceView &&faces, T_NormalView &&normals, T_Args &&...args) {
        return EvalReduceKernel<std::remove_cvref_t<T_VertexView>, std::remove_cvref_t<T_FaceView>,
                                std::remove_cvref_t<T_NormalView>>{
            std::forward<T_VertexView>(vertices), std::forward<T_FaceView>(faces), std::forward<T_NormalView>(normals),
            std::forward<T_Args>(args)...};
    }

    class GravityEvaluable : public GravityEvaluableBase {
    public:
        GravityEvaluable(const std::vector<Array3> &Vertices, const std::vector<IndexArray3> &Faces,
                         const double density) :
            GravityEvaluableBase(Vertices, Faces, density), _device(ppb::alpakaBackend::makeDevice()),
            _queue(ppb::alpakaBackend::makeQueue(_device)), _verticesM(ppb::alpakaBackend::getMirror(Vertices, _queue)),
            _facesM(ppb::alpakaBackend::getMirror(Faces, _queue)),
            _normals_d(alpaka::onHost::alloc<Array3>(_device, static_cast<Idx>(Faces.size()))),
            _evaluationBlockCount(static_cast<Idx>(
                evaluationFrameSpec(_device, static_cast<Idx>(Faces.size())).getNumFrames().product())),
            _evaluationDynSharedMemBytes(static_cast<uint32_t>(
                evaluationFrameSpec(_device, static_cast<Idx>(Faces.size())).getFrameExtents().product() *
                sizeof(GravityModelResult))),
            _partials_d(alpaka::onHost::alloc<GravityModelResult>(_device, _evaluationBlockCount)),
            _partials_h(alpaka::onHost::allocHost<GravityModelResult>(_evaluationBlockCount)) {}

        GravityModelResult evaluate(const Array3 &Point) override {
            if (!_initialized)
                init();
            PPB_MARKER_GPU_SCOPE("evaluate");

            const Idx num_faces = _faces.size();
            auto evalReduceKernel = makeEvalReduceKernel(alpaka::makeView(_verticesM), alpaka::makeView(_facesM),
                                                         alpaka::makeView(_normals_d), Point[0], Point[1], Point[2],
                                                         _evaluationDynSharedMemBytes);

            auto reduceFrameSpec = evaluationFrameSpec(_device, num_faces);
            // The serial executor materializes only one block; zero the unused
            // partials so the host sum does not read uninitialized memory.
            alpaka::onHost::memset(_queue, _partials_d, std::uint8_t{0});
            _queue.enqueue(reduceFrameSpec, alpaka::KernelBundle{evalReduceKernel, _partials_d, num_faces});
            alpaka::onHost::wait(_queue);
            alpaka::onHost::memcpy(_queue, _partials_h, _partials_d);
            alpaka::onHost::wait(_queue);

            GravityModelResult result{};
            for (Idx i = 0; i < _evaluationBlockCount; ++i)
                result += _partials_h[i];

            const double prefix = GRAVITATIONAL_CONSTANT * _density;
            result.potential = (result.potential * prefix) / 2.0;
            result.acceleration = result.acceleration * (-1.0 * prefix);
            result.gradiometricTensor = result.gradiometricTensor * prefix;
            return result;
        }

    private:
        void init() {
            PPB_MARKER_GPU_SCOPE("init");
            const Idx num_faces = _faces.size();

            NormalKernel normalKernel;
            IdxVec const extent{num_faces};
            auto frameSpec = alpaka::onHost::getFrameSpec(_device, ppb::alpakaBackend::computeExec, extent);
            _queue.enqueue(frameSpec,
                           alpaka::KernelBundle{normalKernel, alpaka::makeView(_verticesM), alpaka::makeView(_facesM),
                                                _normals_d, num_faces});
            alpaka::onHost::wait(_queue);

            _initialized = true;
        }

        ppb::alpakaBackend::Device _device;
        ppb::alpakaBackend::Queue _queue;

        VertexMirror _verticesM;
        FaceMirror _facesM;
        DeviceBuffer<Array3> _normals_d;
        Idx _evaluationBlockCount;
        uint32_t _evaluationDynSharedMemBytes;
        DeviceBuffer<GravityModelResult> _partials_d;
        HostBuffer<GravityModelResult> _partials_h;
    };
} // namespace

GlobalResources::GlobalResources(int &argc, char *argv[]) {}
GlobalResources::~GlobalResources() = default;

std::unique_ptr<GravityEvaluableBase> create_gravity_evaluable(const std::vector<Array3> &Vertices,
                                                               const std::vector<IndexArray3> &Faces, double density) {
    return std::make_unique<GravityEvaluable>(Vertices, Faces, density);
}
