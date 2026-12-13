#include "common/Marker.h"
#include "polyhedralGravity/PolyhedralGravityDefinitions.h"

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/alpaka/Runtime.h"

namespace {
    using Idx = std::size_t;
    using IdxVec = alpaka::Vec<Idx, 1u>;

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

    /** Linear index of the calling thread across the whole grid. */
    ALPAKA_FN_ACC inline Idx globalThreadIdx(auto const &acc) {
        using namespace alpaka;
        auto const threadCount = static_cast<Idx>(acc[layer::thread].count().product());
        auto const blockIdx = static_cast<Idx>(linearize(acc[layer::block].count(), acc[layer::block].idx()));
        auto const threadIdx = static_cast<Idx>(linearize(acc[layer::thread].count(), acc[layer::thread].idx()));
        return blockIdx * threadCount + threadIdx;
    }

    /** Number of threads in the whole grid. */
    ALPAKA_FN_ACC inline Idx globalThreadCount(auto const &acc) {
        using namespace alpaka;
        return static_cast<Idx>(acc[layer::block].count().product()) *
            static_cast<Idx>(acc[layer::thread].count().product());
    }

    /** Compute one plane normal per face without an index buffer. */
    struct NormalKernel {
        ALPAKA_FN_ACC void operator()(auto const &acc, auto vertices, auto faces, auto normals, Idx numFaces) const {
            Idx const globalThread = globalThreadIdx(acc);
            Idx const gridThreadCount = globalThreadCount(acc);
            for (Idx i = globalThread; i < numFaces; i += gridThreadCount)
                normals[i] = faceNormal(vertices, faces, i);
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

        ALPAKA_FN_ACC void accumulate(GravityModelResult &result, const Idx i) const {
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
                const FloatType inverseSegmentNorm = alpaka::math::rsqrt(squaredSegmentNorm);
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

            // region 7. Step: Accumulate the per-face contribution (prefix applied on the host)
            result.potential += planeNormalOrientation * planeDistance * planeSumPotentialAcceleration;
            result.acceleration = result.acceleration + planeUnitNormal * planeSumPotentialAcceleration;
            result.gradiometricTensor = result.gradiometricTensor + concat(first, second);
            // endregion
        }
    };

    /**
     * Frame specification for the face range.
     *
     * Alpaka translates a frame specification into the backend thread specification:
     * host executors map one frame to one hardware thread, device executors map the
     * frame extent to the threads per block. Sizing the frame explicitly avoids the
     * generic element-wise heuristic, which leaves reduction kernels with too few
     * blocks to fill the device.
     */
    inline auto evaluationFrameSpec(ppb::alpakaBackend::Device const &device, Idx numFaces) {
        auto const props = device.getDeviceProperties();
        Idx threadsPerBlock = 1;
        Idx numFrames = 1;
        if (props.warpSize == 1u) {
            // Host executors map one block to one hardware thread.
            Idx const workers = std::max<Idx>(1, props.multiProcessorCount);
            numFrames = std::min(numFaces, workers);
        }
        else {
            // One face per thread, 256 threads per block.
            threadsPerBlock = 256;
            numFrames = alpaka::divExZero(numFaces, threadsPerBlock);
        }
        return alpaka::onHost::FrameSpec{IdxVec{numFrames}, IdxVec{threadsPerBlock}, ppb::alpakaBackend::computeExec};
    }

    inline auto cachedFrameSpec(Idx numFrames, Idx frameExtent) {
        return alpaka::onHost::FrameSpec{IdxVec{numFrames}, IdxVec{frameExtent}, ppb::alpakaBackend::computeExec};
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
        uint32_t dynSharedMemBytes;

        ALPAKA_FN_ACC void operator()(auto const &acc, alpaka::concepts::IMdSpan auto partials, Idx numFaces) const {
            using namespace alpaka;
            auto const threadCount = acc[layer::thread].count().product();
            auto const blockIdx = linearize(acc[layer::block].count(), acc[layer::block].idx());
            auto const threadIdx = linearize(acc[layer::thread].count(), acc[layer::thread].idx());

            EvalFunctor functor{vertices, faces, normals, p1, p2, p3};
            GravityModelResult local{};
            Idx const globalThread = globalThreadIdx(acc);
            Idx const gridThreadCount = globalThreadCount(acc);
            for (Idx i = globalThread; i < numFaces; i += gridThreadCount)
                functor.accumulate(local, i);

            auto *shared = onAcc::getDynSharedMem<GravityModelResult>(acc);
            auto const linearThreadIdx = static_cast<uint32_t>(threadIdx);
            shared[linearThreadIdx] = local;
            onAcc::syncBlockThreads(acc);

            for (uint32_t offset = static_cast<uint32_t>(threadCount) / 2u; offset > 0u; offset /= 2u) {
                if (linearThreadIdx < offset)
                    shared[linearThreadIdx] += shared[linearThreadIdx + offset];
                onAcc::syncBlockThreads(acc);
            }

            if (linearThreadIdx == 0u)
                partials[Vec<uint32_t, 1u>{static_cast<uint32_t>(blockIdx)}] = shared[0];
        }
    };

    template <typename T_VertexMirror, typename T_FaceMirror, typename T_Normals, typename T_Partials>
    struct GravityStorage {
        T_VertexMirror verticesM;
        T_FaceMirror facesM;
        T_Normals normals;
        T_Partials partials;
        Idx evaluationBlockCount;
        Idx evaluationFrameExtent;
        uint32_t evaluationDynSharedMemBytes;
    };

    // Spell the storage type out explicitly. nvcc 12.5 mis-parses the
    // GravityEvaluable<decltype(storage)> instantiation when the storage is an
    // aggregate holding move-only ReuseBuffer members.
    using GravityDevice = ppb::alpakaBackend::Device;
    using GravityVertexMirror = decltype(alpaka::onHost::allocOrReuse(
        std::declval<GravityDevice const &>(), std::declval<std::vector<Array3> const &>(), alpaka::access::read));
    using GravityFaceMirror = decltype(alpaka::onHost::allocOrReuse(
        std::declval<GravityDevice const &>(), std::declval<std::vector<IndexArray3> const &>(),
        alpaka::access::read));
    using GravityNormalsBuffer = decltype(alpaka::onHost::alloc<Array3>(
        std::declval<GravityDevice const &>(), std::declval<alpaka::Vec<std::size_t, 1u> const &>()));
    using GravityPartialsBuffer = decltype(alpaka::onHost::allocMapped<GravityModelResult>(
        std::declval<GravityDevice const &>(), std::declval<alpaka::Vec<std::size_t, 1u> const &>()));
    using GravityStorageT =
        GravityStorage<GravityVertexMirror, GravityFaceMirror, GravityNormalsBuffer, GravityPartialsBuffer>;

    inline GravityStorageT makeGravityStorage(std::vector<Array3> const &Vertices, std::vector<IndexArray3> const &Faces,
                                   ppb::alpakaBackend::Device const &device, ppb::alpakaBackend::Queue const &queue) {
        auto verticesM = alpaka::onHost::allocOrReuse(device, Vertices, alpaka::access::read);
        auto facesM = alpaka::onHost::allocOrReuse(device, Faces, alpaka::access::read);
        verticesM.copyIn(queue);
        facesM.copyIn(queue);
        auto normals = alpaka::onHost::alloc<Array3>(device, static_cast<Idx>(Faces.size()));
        auto frameSpec = evaluationFrameSpec(device, static_cast<Idx>(Faces.size()));
        auto evaluationBlockCount = static_cast<Idx>(frameSpec.getNumFrames().product());
        auto evaluationFrameExtent = static_cast<Idx>(frameSpec.getFrameExtents().product());
        auto evaluationDynSharedMemBytes = static_cast<uint32_t>(evaluationFrameExtent * sizeof(GravityModelResult));
        // Pinned and mapped: the kernel writes the per-block partials straight into
        // this host buffer, so no device-to-host copy is needed per evaluation.
        auto partials = alpaka::onHost::allocMapped<GravityModelResult>(device, evaluationBlockCount);
        return GravityStorageT{std::move(verticesM),  std::move(facesM),    std::move(normals),
                              std::move(partials),        evaluationBlockCount, evaluationFrameExtent,
                              evaluationDynSharedMemBytes};
    }

    class GravityEvaluable : public GravityEvaluableBase {
    public:
        GravityEvaluable(const std::vector<Array3> &Vertices, const std::vector<IndexArray3> &Faces,
                         const double density, ppb::alpakaBackend::Device device, ppb::alpakaBackend::Queue queue,
                         GravityStorageT storage) :
            GravityEvaluableBase(Vertices, Faces, density), _device(std::move(device)), _queue(std::move(queue)),
            _storage(std::move(storage)) {
            init();
        }

        GravityModelResult evaluate(const Array3 &Point) override {
            PPB_MARKER_GPU_SCOPE("evaluate");

            const Idx num_faces = _faces.size();
            EvalReduceKernel evalReduceKernel{_storage.verticesM.getView(),
                                              _storage.facesM.getView(),
                                              alpaka::makeView(_storage.normals),
                                              Point[0],
                                              Point[1],
                                              Point[2],
                                              _storage.evaluationDynSharedMemBytes};
            auto frameSpec = cachedFrameSpec(_storage.evaluationBlockCount, _storage.evaluationFrameExtent);
            _queue.enqueue(frameSpec, alpaka::KernelBundle{evalReduceKernel, _storage.partials, num_faces});
            alpaka::onHost::wait(_queue);

            GravityModelResult result{};
            for (Idx i = 0; i < _storage.evaluationBlockCount; ++i)
                result += _storage.partials[i];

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
            auto frameSpec = cachedFrameSpec(_storage.evaluationBlockCount, _storage.evaluationFrameExtent);
            _queue.enqueue(frameSpec,
                           alpaka::KernelBundle{normalKernel, _storage.verticesM.getView(),
                                                _storage.facesM.getView(), _storage.normals, num_faces});
            alpaka::onHost::wait(_queue);
        }

        ppb::alpakaBackend::Device _device;
        ppb::alpakaBackend::Queue _queue;
        GravityStorageT _storage;
    };
} // namespace

GlobalResources::GlobalResources(int &argc, char *argv[]) {}
GlobalResources::~GlobalResources() = default;

std::unique_ptr<GravityEvaluableBase> create_gravity_evaluable(const std::vector<Array3> &Vertices,
                                                               const std::vector<IndexArray3> &Faces, double density) {
    auto device = ppb::alpakaBackend::makeDevice();
    auto queue = ppb::alpakaBackend::makeQueue(device);
    auto storage = makeGravityStorage(Vertices, Faces, device, queue);
    return std::make_unique<GravityEvaluable>(Vertices, Faces, density, std::move(device), std::move(queue),
                                              std::move(storage));
}
