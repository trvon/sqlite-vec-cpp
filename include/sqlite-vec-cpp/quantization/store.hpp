#pragma once

/// QuantizedStore: flat, dense_id-indexed quantized code storage
///
/// Replaces the unordered_map<node_id, Code> pattern with a contiguous
/// vector<Code> indexed by dense_id. This gives:
///   - O(1) lookup (vs O(1) amortized with hash overhead)
///   - Cache-friendly sequential access during beam search
///   - Zero allocation per-query
///
/// The store is built once after index construction, then used for
/// all subsequent searches.

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <variant>
#include <vector>

#include "../index/quantization_snapshot.hpp"
#include "../simd/avx.hpp"
#include "../simd/neon.hpp"
#include "../simd/x86_dispatch.hpp"
#include "lvq.hpp"
#include "rabitq.hpp"

#ifdef SQLITE_VEC_ENABLE_AVX2
#include <immintrin.h>
#endif

namespace sqlite_vec_cpp::quantization {

namespace detail {

// Largest IEEE-754 binary32 scale such that 127.0f * kMaxValidScale <= FLT_MAX
// (1 ULP below FLT_MAX / 127.0f, which rounds up and would overflow on decode).
inline constexpr float kMaxValidScale = std::bit_cast<float>(0x7c010203u);
static_assert(127.0f * kMaxValidScale <= std::numeric_limits<float>::max(),
              "127.0f * kMaxValidScale must stay finite in binary32");

inline bool is_valid_sym_scale(float scale) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(scale);
    if (bits == 0u) {
        return true; // canonical +0.0f
    }
    return std::isnormal(scale) && scale > 0.0f && scale <= kMaxValidScale;
}

// Portable deterministic round-half-to-even for |q| <= 128, independent of ambient FE_ROUND.
inline int8_t quantize_ties_to_even(float q) noexcept {
    if (!std::isfinite(q)) {
        return 0;
    }
    if (q >= 127.0f) {
        return 127;
    }
    if (q <= -127.0f) {
        return -127;
    }
    const float f = std::floor(q);
    const float frac = q - f;
    int n = static_cast<int>(f);
    if (frac > 0.5f) {
        ++n;
    } else if (frac == 0.5f) {
        if ((n & 1) != 0) {
            ++n;
        }
    }
    return static_cast<int8_t>(std::clamp(n, -127, 127));
}

// Quantize a centered float vector into symmetric int8_t[-127, 127], scale, and ||x||^2.
inline void encode_symmetric_i8(const float* centered, size_t dim, int8_t* codes_out,
                                float& scale_out, float& norm_sq_out) noexcept {
    double norm_sq_d = 0.0;
    float absmax = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float x = centered[i];
        if (!std::isfinite(x)) {
            scale_out = std::numeric_limits<float>::infinity();
            norm_sq_out = std::numeric_limits<float>::infinity();
            std::memset(codes_out, 0, dim);
            return;
        }
        const float ax = std::fabs(x);
        if (ax > absmax) {
            absmax = ax;
        }
        norm_sq_d += static_cast<double>(x) * static_cast<double>(x);
    }

    if (!std::isfinite(norm_sq_d) ||
        norm_sq_d > static_cast<double>(std::numeric_limits<float>::max())) {
        norm_sq_out = std::numeric_limits<float>::infinity();
    } else {
        norm_sq_out = static_cast<float>(norm_sq_d);
    }

    float scale = absmax / 127.0f;
    if (scale > kMaxValidScale) {
        scale = kMaxValidScale;
    }
    if (scale == 0.0f || !is_valid_sym_scale(scale)) {
        scale_out = 0.0f;
        std::memset(codes_out, 0, dim);
    } else {
        scale_out = scale;
        for (size_t i = 0; i < dim; ++i) {
            codes_out[i] = quantize_ties_to_even(centered[i] / scale);
        }
    }
}

inline float finalize_lvq8_dist_sq(float q_norm_sq, float x_norm_sq, float q_scale, float x_scale,
                                   int64_t dot) noexcept {
    if (!std::isfinite(q_scale) || !std::isfinite(x_scale) || !std::isfinite(q_norm_sq) ||
        !std::isfinite(x_norm_sq)) {
        return std::numeric_limits<float>::infinity();
    }
    const double dist_sq =
        static_cast<double>(q_norm_sq) + static_cast<double>(x_norm_sq) -
        2.0 * (static_cast<double>(q_scale) * static_cast<double>(x_scale)) *
            static_cast<double>(dot);
    if (!std::isfinite(dist_sq) ||
        dist_sq > static_cast<double>(std::numeric_limits<float>::max())) {
        return std::numeric_limits<float>::infinity();
    }
    return dist_sq > 0.0 ? static_cast<float>(dist_sq) : 0.0f;
}

} // namespace detail

/// Flat storage for symmetric INT8 LVQ-8 codes indexed by dense_id.
/// Stores per-vector symmetric int8_t codes in [-127, 127], scale = absmax / 127.0f,
/// and precomputed ||x_c||^2 (norm_sq), enabling hardware INT8×INT8 SDOT / AVX2 scoring:
///   ||q_c - x_c||^2 ~= ||q_c||^2 + ||x_c||^2 - 2 * (q_scale * x_scale) * dot_i8(q_codes, x_codes)
struct LVQ8Store {
    /// Contiguous symmetric int8_t code storage: codes[dense_id * dim .. (dense_id+1) * dim]
    std::vector<int8_t> codes;
    /// Per-vector symmetric scale factors: scales[dense_id] = absmax / 127.0f
    std::vector<float> scales;
    /// Per-vector precomputed squared L2 norm of centered vector: norm_sq[dense_id] = ||x_c||^2
    std::vector<float> norm_sq;
    /// Optional dataset centroid for mean-centered LVQ (empty when uncentered)
    std::vector<float> centroid_;
    /// Dimensionality
    size_t dim = 0;
    /// Number of vectors stored
    size_t count = 0;

    /// Precomputed query state (centers & quantizes query once per search)
    struct QueryState {
        std::vector<int8_t> q_codes;
        float q_scale = 0.0f;
        float q_norm_sq = 0.0f;
    };
    using PreparedQuery = QueryState;

    /// Whether dataset mean-centering is active
    [[nodiscard]] bool is_centered() const noexcept { return !centroid_.empty(); }

    /// Access the fitted dataset centroid (empty if uncentered)
    [[nodiscard]] const std::vector<float>& centroid() const noexcept { return centroid_; }

    /// Compute and store dataset mean centroid from a snapshot
    void fit_centroid(const index::QuantizationSnapshot& snap) {
        if (snap.entries.empty() || snap.dim == 0) {
            centroid_.clear();
            return;
        }
        dim = snap.dim;
        std::vector<double> acc(dim, 0.0);
        std::vector<size_t> counts(dim, 0);
        for (const auto& e : snap.entries) {
            for (size_t i = 0; i < dim; ++i) {
                if (std::isfinite(e.vector[i])) {
                    acc[i] += static_cast<double>(e.vector[i]);
                    ++counts[i];
                }
            }
        }
        centroid_.assign(dim, 0.0f);
        for (size_t i = 0; i < dim; ++i) {
            if (counts[i] > 0) {
                const double mean = acc[i] / static_cast<double>(counts[i]);
                centroid_[i] = std::isfinite(mean) ? static_cast<float>(mean) : 0.0f;
            }
        }
    }

    /// Set an explicit dataset centroid for mean-centered LVQ
    void set_centroid(std::span<const float> c) {
        centroid_.assign(c.begin(), c.end());
        if (!centroid_.empty()) {
            dim = centroid_.size();
        }
    }

    /// Disable mean-centering
    void clear_centroid() { centroid_.clear(); }

    /// Add or overwrite a single vector at dense_id (works centered or uncentered)
    void add(size_t dense_id, std::span<const float> vec) {
        assert(!vec.empty());
        if (dim == 0) {
            dim = vec.size();
        }
        assert(vec.size() == dim);
        if (dense_id >= count) {
            count = dense_id + 1;
            codes.resize(count * dim, 0);
            scales.resize(count, 0.0f);
            norm_sq.resize(count, 0.0f);
        }
        int8_t* dst = codes.data() + dense_id * dim;
        if (is_centered()) {
            alignas(32) float stack_buf[1536];
            thread_local std::vector<float> tls_buf;
            float* centered = stack_buf;
            if (dim > 1536) {
                tls_buf.resize(dim);
                centered = tls_buf.data();
            }
            for (size_t i = 0; i < dim; ++i) {
                centered[i] = vec[i] - centroid_[i];
            }
            detail::encode_symmetric_i8(centered, dim, dst, scales[dense_id], norm_sq[dense_id]);
        } else {
            detail::encode_symmetric_i8(vec.data(), dim, dst, scales[dense_id], norm_sq[dense_id]);
        }
    }

    /// Build from a locked quantization snapshot (preferred — no live graph iteration).
    /// Set center_mean=true (or call fit_centroid() beforehand) to enable mean-centered LVQ.
    void build(const index::QuantizationSnapshot& snap, bool center_mean = false) {
        if (snap.entries.empty())
            return;

        dim = snap.dim;
        if (center_mean) {
            fit_centroid(snap);
        } else if (centroid_.size() != dim) {
            centroid_.clear();
        }

        size_t max_dense_id = 0;
        for (const auto& e : snap.entries)
            max_dense_id = std::max(max_dense_id, e.dense_id);

        count = max_dense_id + 1;
        codes.assign(count * dim, 0);
        scales.assign(count, 0.0f);
        norm_sq.assign(count, 0.0f);

        const bool centered = is_centered();
        std::vector<float> residual;
        if (centered) {
            residual.resize(dim);
        }
        for (const auto& e : snap.entries) {
            int8_t* dst = codes.data() + e.dense_id * dim;
            if (centered) {
                for (size_t i = 0; i < dim; ++i) {
                    residual[i] = e.vector[i] - centroid_[i];
                }
                detail::encode_symmetric_i8(residual.data(), dim, dst, scales[e.dense_id],
                                            norm_sq[e.dense_id]);
            } else {
                detail::encode_symmetric_i8(e.vector.data(), dim, dst, scales[e.dense_id],
                                            norm_sq[e.dense_id]);
            }
        }
    }

    /// Prepare query into a caller-supplied PreparedQuery (zero heap alloc when capacity >= dim)
    void prepare_query(std::span<const float> query, PreparedQuery& pq) const {
        assert(query.size() == dim);
        pq.q_codes.resize(dim);
        if (is_centered()) {
            alignas(32) float stack_buf[1536];
            thread_local std::vector<float> tls_buf;
            float* centered = stack_buf;
            if (dim > 1536) {
                tls_buf.resize(dim);
                centered = tls_buf.data();
            }
            for (size_t i = 0; i < dim; ++i) {
                centered[i] = query[i] - centroid_[i];
            }
            detail::encode_symmetric_i8(centered, dim, pq.q_codes.data(), pq.q_scale, pq.q_norm_sq);
        } else {
            detail::encode_symmetric_i8(query.data(), dim, pq.q_codes.data(), pq.q_scale,
                                        pq.q_norm_sq);
        }
    }

    /// Prepare query once per search (centers if needed and quantizes to int8[-127, 127])
    [[nodiscard]] PreparedQuery prepare_query(std::span<const float> query) const {
        PreparedQuery pq;
        prepare_query(query, pq);
        return pq;
    }

    /// Estimate squared L2 distance using precomputed PreparedQuery via INT8×INT8 SDOT
    [[nodiscard]] float distance(const PreparedQuery& pq, size_t dense_id) const noexcept {
        if (dense_id >= count || pq.q_codes.size() != dim) {
            return std::numeric_limits<float>::infinity();
        }

        const int8_t* code_ptr = codes.data() + dense_id * dim;
        const int64_t dot = sqlite_vec_cpp::simd::dot_i8(pq.q_codes.data(), code_ptr, dim);
        return detail::finalize_lvq8_dist_sq(pq.q_norm_sq, norm_sq[dense_id], pq.q_scale,
                                             scales[dense_id], dot);
    }

    /// Batch-4 squared L2 distance estimation using SIMD dot4_i8 (matches distance() bit-for-bit)
    void distance_batch4(const PreparedQuery& pq, size_t id0, size_t id1, size_t id2, size_t id3,
                         float out[4]) const noexcept {
        if (pq.q_codes.size() != dim) {
            out[0] = out[1] = out[2] = out[3] = std::numeric_limits<float>::infinity();
            return;
        }
        if (id0 >= count || id1 >= count || id2 >= count || id3 >= count) {
            out[0] = distance(pq, id0);
            out[1] = distance(pq, id1);
            out[2] = distance(pq, id2);
            out[3] = distance(pq, id3);
            return;
        }

        const int8_t* base = codes.data();
        const int8_t* p0 = base + id0 * dim;
        const int8_t* p1 = base + id1 * dim;
        const int8_t* p2 = base + id2 * dim;
        const int8_t* p3 = base + id3 * dim;

        int64_t dots[4];
        sqlite_vec_cpp::simd::dot4_i8(pq.q_codes.data(), p0, p1, p2, p3, dim, dots);

        const float qn = pq.q_norm_sq;
        const float qs = pq.q_scale;
        out[0] = detail::finalize_lvq8_dist_sq(qn, norm_sq[id0], qs, scales[id0], dots[0]);
        out[1] = detail::finalize_lvq8_dist_sq(qn, norm_sq[id1], qs, scales[id1], dots[1]);
        out[2] = detail::finalize_lvq8_dist_sq(qn, norm_sq[id2], qs, scales[id2], dots[2]);
        out[3] = detail::finalize_lvq8_dist_sq(qn, norm_sq[id3], qs, scales[id3], dots[3]);
    }

    /// Estimate squared L2 distance using precomputed QueryState (alias for distance())
    [[nodiscard]] float l2_distance_squared(const QueryState& qs, size_t dense_id) const noexcept {
        return distance(qs, dense_id);
    }

    /// Estimate squared L2 distance between float query and quantized vector at dense_id
    [[nodiscard]] float l2_distance_squared(std::span<const float> query, size_t dense_id) const {
        assert(dense_id < count);
        assert(query.size() == dim);
        thread_local PreparedQuery tls_pq;
        prepare_query(query, tls_pq);
        return distance(tls_pq, dense_id);
    }

    /// Scalar reference squared L2 distance (for SIMD-vs-scalar parity testing)
    [[nodiscard]] float l2_distance_squared_scalar(std::span<const float> query,
                                                   size_t dense_id) const {
        assert(dense_id < count);
        assert(query.size() == dim);
        thread_local PreparedQuery tls_pq;
        prepare_query(query, tls_pq);
        const int8_t* code_ptr = codes.data() + dense_id * dim;
        int64_t dot = 0;
        for (size_t i = 0; i < dim; ++i) {
            dot += static_cast<int64_t>(tls_pq.q_codes[i]) * static_cast<int64_t>(code_ptr[i]);
        }
        return detail::finalize_lvq8_dist_sq(tls_pq.q_norm_sq, norm_sq[dense_id], tls_pq.q_scale,
                                             scales[dense_id], dot);
    }

    /// Estimate L2 distance using precomputed QueryState
    [[nodiscard]] float l2_distance(const QueryState& qs, size_t dense_id) const {
        return std::sqrt(l2_distance_squared(qs, dense_id));
    }

    /// Estimate L2 distance between float query and quantized vector at dense_id
    [[nodiscard]] float l2_distance(std::span<const float> query, size_t dense_id) const {
        return std::sqrt(l2_distance_squared(query, dense_id));
    }

    /// Prefetch the quantized code for a given dense_id into L1 cache
    void prefetch(size_t dense_id) const {
        if (dense_id < count) {
            const void* addr = codes.data() + dense_id * dim;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(addr, 0, 3);
#endif
        }
    }

    /// Memory usage in bytes
    [[nodiscard]] size_t memory_bytes() const {
        return codes.size() * sizeof(int8_t) + scales.size() * sizeof(float) +
               norm_sq.size() * sizeof(float) + centroid_.size() * sizeof(float);
    }
};

/// Flat storage for LVQ-4 codes indexed by dense_id
/// Each vector is packed: 2 nibbles per byte, so bytes_per_vec = (dim + 1) / 2.
/// Supports optional Aguerrebere et al. (2023) dataset mean-centering (centroid_)
/// and fused 3-op FMA inner loops ((q - offset) - c * scale)^2.
struct LVQ4Store {
    /// Contiguous packed code storage: codes[dense_id * bytes_per_vec .. ]
    std::vector<uint8_t> codes;
    /// Per-vector scale factors
    std::vector<float> scales;
    /// Per-vector offsets
    std::vector<float> offsets;
    /// Optional dataset centroid for mean-centered LVQ (empty when uncentered)
    std::vector<float> centroid_;
    /// Dimensionality
    size_t dim = 0;
    /// Packed bytes per vector
    size_t bytes_per_vec = 0;
    /// Number of vectors stored
    size_t count = 0;

    /// Precomputed query state (centers query once per search when mean-centered)
    struct QueryState {
        std::vector<float> query;
    };
    using PreparedQuery = QueryState;

    /// Whether dataset mean-centering is active
    [[nodiscard]] bool is_centered() const noexcept { return !centroid_.empty(); }

    /// Access the fitted dataset centroid (empty if uncentered)
    [[nodiscard]] const std::vector<float>& centroid() const noexcept { return centroid_; }

    /// Compute and store dataset mean centroid from a snapshot
    void fit_centroid(const index::QuantizationSnapshot& snap) {
        if (snap.entries.empty() || snap.dim == 0) {
            centroid_.clear();
            return;
        }
        dim = snap.dim;
        bytes_per_vec = (dim + 1) / 2;
        std::vector<double> acc(dim, 0.0);
        std::vector<size_t> counts(dim, 0);
        for (const auto& e : snap.entries) {
            for (size_t i = 0; i < dim; ++i) {
                if (std::isfinite(e.vector[i])) {
                    acc[i] += static_cast<double>(e.vector[i]);
                    ++counts[i];
                }
            }
        }
        centroid_.assign(dim, 0.0f);
        for (size_t i = 0; i < dim; ++i) {
            if (counts[i] > 0) {
                const double mean = acc[i] / static_cast<double>(counts[i]);
                centroid_[i] = std::isfinite(mean) ? static_cast<float>(mean) : 0.0f;
            }
        }
    }

    /// Set an explicit dataset centroid for mean-centered LVQ
    void set_centroid(std::span<const float> c) {
        centroid_.assign(c.begin(), c.end());
        if (!centroid_.empty()) {
            dim = centroid_.size();
            bytes_per_vec = (dim + 1) / 2;
        }
    }

    /// Disable mean-centering
    void clear_centroid() { centroid_.clear(); }

    /// Add or overwrite a single vector at dense_id (works centered or uncentered)
    void add(size_t dense_id, std::span<const float> vec) {
        assert(!vec.empty());
        if (dim == 0) {
            dim = vec.size();
            bytes_per_vec = (dim + 1) / 2;
        }
        assert(vec.size() == dim);
        if (dense_id >= count) {
            count = dense_id + 1;
            codes.resize(count * bytes_per_vec, 0);
            scales.resize(count, 0.0f);
            offsets.resize(count, 0.0f);
        }
        auto code = is_centered() ? LVQ4::encode_centered(vec, std::span<const float>(centroid_))
                                  : LVQ4::encode(vec);
        const size_t base = dense_id * bytes_per_vec;
        std::copy(code.codes.begin(), code.codes.end(), codes.begin() + base);
        scales[dense_id] = code.scale;
        offsets[dense_id] = code.offset;
    }

    /// Build from a locked quantization snapshot (preferred — no live graph iteration).
    /// Set center_mean=true (or call fit_centroid() beforehand) to enable mean-centered LVQ.
    void build(const index::QuantizationSnapshot& snap, bool center_mean = false) {
        if (snap.entries.empty())
            return;

        dim = snap.dim;
        bytes_per_vec = (dim + 1) / 2;
        if (center_mean) {
            fit_centroid(snap);
        } else if (centroid_.size() != dim) {
            centroid_.clear();
        }

        size_t max_dense_id = 0;
        for (const auto& e : snap.entries)
            max_dense_id = std::max(max_dense_id, e.dense_id);

        count = max_dense_id + 1;
        codes.resize(count * bytes_per_vec, 0);
        scales.resize(count, 0.0f);
        offsets.resize(count, 0.0f);

        const bool centered = is_centered();
        for (const auto& e : snap.entries) {
            auto code =
                centered ? LVQ4::encode_centered(std::span<const float>(e.vector),
                                                 std::span<const float>(centroid_))
                         : LVQ4::encode(std::span<const float>(e.vector));
            size_t offset = e.dense_id * bytes_per_vec;
            std::copy(code.codes.begin(), code.codes.end(), codes.begin() + offset);
            scales[e.dense_id] = code.scale;
            offsets[e.dense_id] = code.offset;
        }
    }

    /// Prepare query into a caller-supplied PreparedQuery (zero alloc when capacity >= dim)
    void prepare_query(std::span<const float> query, PreparedQuery& qs) const {
        assert(query.size() == dim);
        qs.query.resize(dim);
        if (is_centered()) {
            for (size_t i = 0; i < dim; ++i) {
                qs.query[i] = query[i] - centroid_[i];
            }
        } else {
            std::copy(query.begin(), query.end(), qs.query.begin());
        }
    }

    /// Prepare query once per search (subtracts centroid_ if centered)
    [[nodiscard]] PreparedQuery prepare_query(std::span<const float> query) const {
        PreparedQuery qs;
        prepare_query(query, qs);
        return qs;
    }

    /// Estimate squared L2 distance using precomputed PreparedQuery
    [[nodiscard]] float distance(const PreparedQuery& pq, size_t dense_id) const {
        return l2_distance_squared(pq, dense_id);
    }

    /// Batch-4 squared L2 distance estimation (matches distance() bit-for-bit)
    void distance_batch4(const PreparedQuery& pq, size_t id0, size_t id1, size_t id2, size_t id3,
                         float out[4]) const {
        out[0] = l2_distance_squared(pq, id0);
        out[1] = l2_distance_squared(pq, id1);
        out[2] = l2_distance_squared(pq, id2);
        out[3] = l2_distance_squared(pq, id3);
    }

    /// Estimate squared L2 distance using precomputed QueryState (fastest path)
    [[nodiscard]] float l2_distance_squared(const QueryState& qs, size_t dense_id) const {
        if (dense_id >= count || qs.query.size() != dim) {
            return std::numeric_limits<float>::infinity();
        }

        const float scale = scales[dense_id];
        const float offset = offsets[dense_id];
        const uint8_t* code_ptr = codes.data() + dense_id * bytes_per_vec;
        return l2_sq_fused_impl(qs.query.data(), code_ptr, dim, scale, offset);
    }

    /// Estimate squared L2 distance between float query and quantized vector at dense_id
    [[nodiscard]] float l2_distance_squared(std::span<const float> query, size_t dense_id) const {
        if (dense_id >= count || query.size() != dim) {
            return std::numeric_limits<float>::infinity();
        }

        const float scale = scales[dense_id];
        const float offset = offsets[dense_id];
        const uint8_t* code_ptr = codes.data() + dense_id * bytes_per_vec;

        if (!is_centered()) {
            return l2_sq_fused_impl(query.data(), code_ptr, dim, scale, offset);
        }

        alignas(32) float stack_buf[1536];
        std::vector<float> heap_buf;
        float* q_centered = stack_buf;
        if (dim > 1536) {
            heap_buf.resize(dim);
            q_centered = heap_buf.data();
        }
        for (size_t i = 0; i < dim; ++i) {
            q_centered[i] = query[i] - centroid_[i];
        }
        return l2_sq_fused_impl(q_centered, code_ptr, dim, scale, offset);
    }

    /// Scalar reference squared L2 distance (for SIMD-vs-scalar parity testing)
    [[nodiscard]] float l2_distance_squared_scalar(std::span<const float> query,
                                                   size_t dense_id) const {
        assert(dense_id < count);
        assert(query.size() == dim);

        const float scale = scales[dense_id];
        const float offset = offsets[dense_id];
        const uint8_t* code_ptr = codes.data() + dense_id * bytes_per_vec;

        if (!is_centered()) {
            return l2_sq_fused_scalar(query.data(), code_ptr, dim, scale, offset);
        }
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            const uint8_t c = (i % 2 == 0) ? (code_ptr[i / 2] & 0x0F)
                                           : ((code_ptr[i / 2] >> 4) & 0x0F);
            const float diff =
                ((query[i] - centroid_[i]) - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
        }
        return sum;
    }

    /// Estimate L2 distance using precomputed QueryState
    [[nodiscard]] float l2_distance(const QueryState& qs, size_t dense_id) const {
        return std::sqrt(l2_distance_squared(qs, dense_id));
    }

    /// Estimate L2 distance between float query and quantized vector at dense_id
    [[nodiscard]] float l2_distance(std::span<const float> query, size_t dense_id) const {
        return std::sqrt(l2_distance_squared(query, dense_id));
    }

    /// Prefetch the quantized code for a given dense_id into L1 cache
    void prefetch(size_t dense_id) const {
        if (dense_id < count) {
            const void* addr = codes.data() + dense_id * bytes_per_vec;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(addr, 0, 3);
#endif
        }
    }

    /// Memory usage in bytes
    [[nodiscard]] size_t memory_bytes() const {
        return codes.size() + scales.size() * sizeof(float) + offsets.size() * sizeof(float) +
               centroid_.size() * sizeof(float);
    }

private:
    static float l2_sq_fused_impl(const float* query, const uint8_t* codes, size_t dim, float scale,
                                  float offset) {
#ifdef SQLITE_VEC_ENABLE_AVX2
        if (dim >= 16) {
            return l2_sq_fused_avx2(query, codes, dim, scale, offset);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_NEON
        if (dim >= 32) {
            return l2_sq_fused_neon(query, codes, dim, scale, offset);
        }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
        if (dim >= 16 && distances::x86::cpu_has_avx2_fma()) {
            return distances::x86::lvq4_l2_sq_fused_avx2(query, codes, dim, scale, offset);
        }
#endif
        return l2_sq_fused_scalar(query, codes, dim, scale, offset);
    }

#ifdef SQLITE_VEC_ENABLE_AVX2
    static float hsum256(__m256 v) noexcept {
        __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        lo = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(lo);
        __m128 sums = _mm_add_ps(lo, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    }

    static float l2_sq_fused_avx2(const float* query, const uint8_t* codes, size_t dim, float scale,
                                  float offset) {
        const __m256 voffset = _mm256_set1_ps(offset);
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();

        size_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i / 2));
            const __m128i lo = _mm_and_si128(packed, mask_0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
            const __m128i unpacked = _mm_unpacklo_epi8(lo, hi);

            const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(unpacked));
            const __m256 c1 =
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(unpacked, 8)));

            const __m256 q0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), voffset);
            const __m256 q1 = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), voffset);

#ifdef SQLITE_VEC_ENABLE_FMA
            const __m256 d0 = _mm256_fnmadd_ps(c0, vscale, q0);
            const __m256 d1 = _mm256_fnmadd_ps(c1, vscale, q1);
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);
#else
            const __m256 d0 = _mm256_sub_ps(q0, _mm256_mul_ps(c0, vscale));
            const __m256 d1 = _mm256_sub_ps(q1, _mm256_mul_ps(c1, vscale));
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, d0));
            sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, d1));
#endif
        }

        float sum = hsum256(_mm256_add_ps(sum0, sum1));
        for (; i < dim; ++i) {
            const uint8_t c = (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
            const float diff = (query[i] - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
        }
        return sum;
    }
#endif

    static float l2_sq_fused_scalar(const float* query, const uint8_t* codes, size_t dim,
                                    float scale, float offset) {
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            const uint8_t c = (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
            const float diff = (query[i] - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
        }
        return sum;
    }

#ifdef SQLITE_VEC_ENABLE_NEON
    static float l2_sq_fused_neon(const float* query, const uint8_t* codes, size_t dim, float scale,
                                  float offset) {
        const size_t end32 = (dim / 32) * 32;

        float32x4_t voffset = vdupq_n_f32(offset);
        float32x4_t vscale = vdupq_n_f32(scale);
        uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        float32x4_t sum0 = vdupq_n_f32(0.0f);
        float32x4_t sum1 = vdupq_n_f32(0.0f);
        float32x4_t sum2 = vdupq_n_f32(0.0f);
        float32x4_t sum3 = vdupq_n_f32(0.0f);

        size_t i = 0;
        while (i < end32) {
            uint8x16_t packed = vld1q_u8(codes + i / 2);

            uint8x16_t lo_nibbles = vandq_u8(packed, mask_lo);
            uint8x16_t hi_nibbles = vshrq_n_u8(packed, 4);

            uint8x16_t unpacked_0_15 = vzip1q_u8(lo_nibbles, hi_nibbles);
            uint8x16_t unpacked_16_31 = vzip2q_u8(lo_nibbles, hi_nibbles);

            // Dims i..i+15
            uint16x8_t a_lo16 = vmovl_u8(vget_low_u8(unpacked_0_15));
            uint16x8_t a_hi16 = vmovl_u8(vget_high_u8(unpacked_0_15));

            float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(a_lo16)));
            float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(a_lo16)));
            float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(a_hi16)));
            float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(a_hi16)));

            float32x4_t q0 = vsubq_f32(vld1q_f32(query + i), voffset);
            float32x4_t q1 = vsubq_f32(vld1q_f32(query + i + 4), voffset);
            float32x4_t q2 = vsubq_f32(vld1q_f32(query + i + 8), voffset);
            float32x4_t q3 = vsubq_f32(vld1q_f32(query + i + 12), voffset);

            float32x4_t d0 = vfmsq_f32(q0, c0, vscale);
            float32x4_t d1 = vfmsq_f32(q1, c1, vscale);
            float32x4_t d2 = vfmsq_f32(q2, c2, vscale);
            float32x4_t d3 = vfmsq_f32(q3, c3, vscale);

            sum0 = vfmaq_f32(sum0, d0, d0);
            sum1 = vfmaq_f32(sum1, d1, d1);
            sum2 = vfmaq_f32(sum2, d2, d2);
            sum3 = vfmaq_f32(sum3, d3, d3);

            // Dims i+16..i+31
            uint16x8_t b_lo16 = vmovl_u8(vget_low_u8(unpacked_16_31));
            uint16x8_t b_hi16 = vmovl_u8(vget_high_u8(unpacked_16_31));

            c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_lo16)));
            c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_lo16)));
            c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_hi16)));
            c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_hi16)));

            q0 = vsubq_f32(vld1q_f32(query + i + 16), voffset);
            q1 = vsubq_f32(vld1q_f32(query + i + 20), voffset);
            q2 = vsubq_f32(vld1q_f32(query + i + 24), voffset);
            q3 = vsubq_f32(vld1q_f32(query + i + 28), voffset);

            d0 = vfmsq_f32(q0, c0, vscale);
            d1 = vfmsq_f32(q1, c1, vscale);
            d2 = vfmsq_f32(q2, c2, vscale);
            d3 = vfmsq_f32(q3, c3, vscale);

            sum0 = vfmaq_f32(sum0, d0, d0);
            sum1 = vfmaq_f32(sum1, d1, d1);
            sum2 = vfmaq_f32(sum2, d2, d2);
            sum3 = vfmaq_f32(sum3, d3, d3);

            i += 32;
        }

        float32x4_t total = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
        float sum = vaddvq_f32(total);

        while (i < dim) {
            const uint8_t c = (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
            const float diff = (query[i] - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
            ++i;
        }

        return sum;
    }
#endif
};

/// Flat storage for RaBitQ codes indexed by dense_id.
/// Implements true RaBitQ (arXiv:2405.12497): rotated unit residuals are
/// binarized; per-vector residual norms and correction factors drive an
/// unbiased inner-product estimator. Query-side uses 4-bit scalar
/// quantization of the rotated query so estimation is pure popcounts.
struct RaBitQStore {
    /// Packed binary codes: bits[dense_id * bytes_per_vec .. ]
    std::vector<uint8_t> bits;
    /// Per-vector distance to centroid: ||v - c||
    std::vector<float> dist_to_centroid;
    /// Per-vector correction factor <x_bar, o_rot>
    std::vector<float> ip_quant;
    /// Precomputed popcount of each packed binary code
    std::vector<uint32_t> code_popcount;
    /// Dataset centroid
    std::vector<float> centroid;
    /// Bytes per vector (padded_dim / 8)
    size_t bytes_per_vec = 0;
    /// Dimensionality (unpadded)
    size_t dim = 0;
    /// Number of vectors stored
    size_t count = 0;

    /// Build from a locked quantization snapshot (preferred — no live graph iteration)
    void build(const index::QuantizationSnapshot& snap) {
        if (snap.entries.empty())
            return;

        dim = snap.dim;
        rotation_ = std::make_shared<FastRotation>(dim, kRaBitQDefaultSeed);
        const size_t padded = rotation_->padded_dim();
        bytes_per_vec = padded / 8;

        size_t max_dense_id = 0;
        for (const auto& e : snap.entries)
            max_dense_id = std::max(max_dense_id, e.dense_id);

        std::vector<double> acc(dim, 0.0);
        std::vector<size_t> counts(dim, 0);
        for (const auto& e : snap.entries) {
            for (size_t i = 0; i < dim; ++i) {
                if (std::isfinite(e.vector[i])) {
                    acc[i] += static_cast<double>(e.vector[i]);
                    ++counts[i];
                }
            }
        }
        centroid.assign(dim, 0.0f);
        for (size_t i = 0; i < dim; ++i) {
            if (counts[i] > 0) {
                const double mean = acc[i] / static_cast<double>(counts[i]);
                centroid[i] = std::isfinite(mean) ? static_cast<float>(mean) : 0.0f;
            }
        }

        count = max_dense_id + 1;
        bits.assign(count * bytes_per_vec, 0);
        dist_to_centroid.assign(count, 0.0f);
        ip_quant.assign(count, 1.0f);
        code_popcount.assign(count, 0);

        std::vector<double> residual_d(dim);
        std::vector<float> residual(dim);
        std::vector<float> rotated(padded);
        for (const auto& e : snap.entries) {
            double dist_sq = 0.0;
            bool has_non_finite = false;
            for (size_t i = 0; i < dim; ++i) {
                if (!std::isfinite(e.vector[i]) || !std::isfinite(centroid[i])) {
                    has_non_finite = true;
                    break;
                }
                const double r =
                    static_cast<double>(e.vector[i]) - static_cast<double>(centroid[i]);
                residual_d[i] = r;
                dist_sq += r * r;
            }
            if (has_non_finite || !std::isfinite(dist_sq)) {
                dist_to_centroid[e.dense_id] = 0.0f;
                continue;
            }
            const double dist_d = std::sqrt(dist_sq);
            if (!std::isfinite(dist_d) || dist_d <= static_cast<double>(kRaBitQEpsilon) ||
                dist_d > static_cast<double>(std::numeric_limits<float>::max())) {
                dist_to_centroid[e.dense_id] = 0.0f;
                continue;
            }
            dist_to_centroid[e.dense_id] = static_cast<float>(dist_d);

            const double inv_dist = 1.0 / dist_d;
            for (size_t i = 0; i < dim; ++i)
                residual[i] = static_cast<float>(residual_d[i] * inv_dist);

            rotation_->apply(std::span<const float>(residual), std::span<float>(rotated));

            uint8_t* code_ptr = bits.data() + e.dense_id * bytes_per_vec;
            float abs_sum = 0.0f;
            uint32_t pc = 0;
            for (size_t i = 0; i < padded; ++i) {
                if (!std::isfinite(rotated[i])) {
                    continue;
                }
                abs_sum += std::abs(rotated[i]);
                if (rotated[i] >= 0.0f) {
                    code_ptr[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
                    ++pc;
                }
            }
            code_popcount[e.dense_id] = pc;
            const float ip_q = abs_sum * rotation_->inv_sqrt_padded();
            ip_quant[e.dense_id] =
                (std::isfinite(ip_q) && ip_q > kRaBitQEpsilon) ? ip_q : 1.0f;
        }
    }

    /// Precomputed query state for fast distance estimation
    struct QueryState {
        std::vector<uint8_t> planes; ///< 4 bit-planes of the quantized rotated query
        size_t plane_bytes = 0;
        float dist_to_centroid = 0.0f;
        float vl = 0.0f;
        float delta = 0.0f;
        float sum_q = 0.0f;
    };
    using PreparedQuery = QueryState;

    /// Prepare query into a caller-supplied PreparedQuery using thread_local scratch buffers
    /// (zero per-query heap allocation once scratch & state.planes are sized).
    void prepare_query(std::span<const float> query, PreparedQuery& state) const {
        state.plane_bytes = 0;
        state.dist_to_centroid = 0.0f;
        state.vl = 0.0f;
        state.delta = 0.0f;
        state.sum_q = 0.0f;
        if (!rotation_) {
            state.planes.clear();
            return;
        }
        const size_t padded = rotation_->padded_dim();
        state.plane_bytes = padded / 8;
        state.planes.assign(4 * state.plane_bytes, 0);

        struct Scratch {
            std::vector<double> residual_d;
            std::vector<float> residual;
            std::vector<float> rotated;
        };
        thread_local Scratch scratch;
        scratch.residual_d.resize(dim);
        scratch.residual.resize(dim);
        scratch.rotated.resize(padded);

        double dist_sq = 0.0;
        bool has_non_finite = false;
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(query[i]) || !std::isfinite(centroid[i])) {
                has_non_finite = true;
                break;
            }
            const double r = static_cast<double>(query[i]) - static_cast<double>(centroid[i]);
            scratch.residual_d[i] = r;
            dist_sq += r * r;
        }
        if (has_non_finite || !std::isfinite(dist_sq)) {
            state.dist_to_centroid = 0.0f;
            return;
        }
        const double dist_d = std::sqrt(dist_sq);
        if (!std::isfinite(dist_d) || dist_d <= static_cast<double>(kRaBitQEpsilon) ||
            dist_d > static_cast<double>(std::numeric_limits<float>::max())) {
            state.dist_to_centroid = 0.0f;
            return;
        }
        state.dist_to_centroid = static_cast<float>(dist_d);

        const double inv_dist = 1.0 / dist_d;
        for (size_t i = 0; i < dim; ++i)
            scratch.residual[i] = static_cast<float>(scratch.residual_d[i] * inv_dist);

        rotation_->apply(std::span<const float>(scratch.residual.data(), dim),
                         std::span<float>(scratch.rotated.data(), padded));

        bool has_finite_rot = false;
        float vl = 0.0f;
        float vr = 0.0f;
        for (size_t i = 0; i < padded; ++i) {
            if (!std::isfinite(scratch.rotated[i])) {
                continue;
            }
            if (!has_finite_rot) {
                vl = scratch.rotated[i];
                vr = scratch.rotated[i];
                has_finite_rot = true;
            } else {
                vl = std::min(vl, scratch.rotated[i]);
                vr = std::max(vr, scratch.rotated[i]);
            }
        }
        if (!has_finite_rot) {
            state.dist_to_centroid = 0.0f;
            return;
        }

        const double range = static_cast<double>(vr) - static_cast<double>(vl);
        state.vl = vl;
        state.delta =
            (std::isfinite(range) && range > 0.0) ? static_cast<float>(range / 15.0) : 0.0f;

        const double inv_delta = (std::isfinite(range) && range > 0.0) ? (15.0 / range) : 0.0;
        uint64_t sum_u = 0;
        for (size_t i = 0; i < padded; ++i) {
            double scaled = 0.0;
            if (std::isfinite(scratch.rotated[i])) {
                scaled = (static_cast<double>(scratch.rotated[i]) - static_cast<double>(vl)) *
                         inv_delta;
                if (!std::isfinite(scaled)) {
                    scaled = 0.0;
                }
            }
            const int u = static_cast<int>(std::clamp(std::floor(scaled + 0.5), 0.0, 15.0));
            sum_u += static_cast<uint64_t>(u);
            for (size_t j = 0; j < 4; ++j) {
                if ((u >> j) & 1) {
                    state.planes[j * state.plane_bytes + i / 8] |=
                        static_cast<uint8_t>(1u << (i % 8));
                }
            }
        }
        state.sum_q =
            static_cast<float>(padded) * vl + state.delta * static_cast<float>(sum_u);
    }

    /// Prepare query for fast estimation
    [[nodiscard]] PreparedQuery prepare_query(std::span<const float> query) const {
        PreparedQuery state;
        prepare_query(query, state);
        return state;
    }

    /// Estimate squared L2 distance using precomputed PreparedQuery
    [[nodiscard]] float distance(const PreparedQuery& pq, size_t dense_id) const {
        return l2_distance_squared(pq, dense_id);
    }

    /// Batch-4 squared L2 distance estimation using fused 4-vector × 4-plane popcount
    /// (matches distance() bit-for-bit across all 4 lanes).
    void distance_batch4(const PreparedQuery& pq, size_t id0, size_t id1, size_t id2, size_t id3,
                         float out[4]) const {
        if (!rotation_) {
            out[0] = out[1] = out[2] = out[3] = std::numeric_limits<float>::infinity();
            return;
        }
        if (id0 >= count || id1 >= count || id2 >= count || id3 >= count) {
            out[0] = distance(pq, id0);
            out[1] = distance(pq, id1);
            out[2] = distance(pq, id2);
            out[3] = distance(pq, id3);
            return;
        }

        const size_t ids[4] = {id0, id1, id2, id3};
        const float qd = pq.dist_to_centroid;
        const size_t nb = pq.plane_bytes;
        const uint8_t* base = bits.data();
        const uint8_t* c0 = base + id0 * bytes_per_vec;
        const uint8_t* c1 = base + id1 * bytes_per_vec;
        const uint8_t* c2 = base + id2 * bytes_per_vec;
        const uint8_t* c3 = base + id3 * bytes_per_vec;

        uint64_t su[4] = {0, 0, 0, 0};
        if (std::isfinite(qd) && qd > 0.0f) {
            detail::and_popcount_4planes_batch4(c0, c1, c2, c3, pq.planes.data(), nb, su);
        }

        const float inv_sqrt_p = rotation_->inv_sqrt_padded();
        const uint8_t* ptrs[4] = {c0, c1, c2, c3};
        for (int k = 0; k < 4; ++k) {
            const size_t id = ids[k];
            const float cd = dist_to_centroid[id];
            if (!std::isfinite(qd) || !std::isfinite(cd)) {
                out[k] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            if (qd <= 0.0f || cd <= 0.0f) {
                out[k] = std::max(0.0f, qd * qd + cd * cd);
                continue;
            }
            const uint32_t pc =
                (id < code_popcount.size()) ? code_popcount[id] : detail::popcount_bytes(ptrs[k], nb);
            const float sum_selected =
                pq.vl * static_cast<float>(pc) + pq.delta * static_cast<float>(su[k]);
            const float ip_xq = (2.0f * sum_selected - pq.sum_q) * inv_sqrt_p;
            const float ip_q = (std::isfinite(ip_quant[id]) && ip_quant[id] > kRaBitQEpsilon)
                                   ? ip_quant[id]
                                   : 1.0f;
            const float est = std::clamp(ip_xq / ip_q, -1.0f, 1.0f);
            const float dist_sq = qd * qd + cd * cd - 2.0f * qd * cd * est;
            out[k] = std::max(0.0f, dist_sq);
        }
    }

    /// Estimate squared L2 distance using precomputed query state
    [[nodiscard]] float l2_distance_squared(const QueryState& qs, size_t dense_id) const {
        if (dense_id >= count || !rotation_) {
            return std::numeric_limits<float>::infinity();
        }

        const float qd = qs.dist_to_centroid;
        const float cd = dist_to_centroid[dense_id];
        if (!std::isfinite(qd) || !std::isfinite(cd)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        if (qd <= 0.0f || cd <= 0.0f) {
            return std::max(0.0f, qd * qd + cd * cd);
        }

        const uint8_t* code_ptr = bits.data() + dense_id * bytes_per_vec;
        const size_t nb = qs.plane_bytes;

        const uint32_t pc = (dense_id < code_popcount.size())
                                ? code_popcount[dense_id]
                                : detail::popcount_bytes(code_ptr, nb);
        const uint64_t su = detail::and_popcount_4planes(code_ptr, qs.planes.data(), nb);

        const float sum_selected =
            qs.vl * static_cast<float>(pc) + qs.delta * static_cast<float>(su);
        const float ip_xq =
            (2.0f * sum_selected - qs.sum_q) * rotation_->inv_sqrt_padded();
        const float ip_q = (std::isfinite(ip_quant[dense_id]) && ip_quant[dense_id] > kRaBitQEpsilon)
                               ? ip_quant[dense_id]
                               : 1.0f;
        const float est = std::clamp(ip_xq / ip_q, -1.0f, 1.0f);

        const float dist_sq = qd * qd + cd * cd - 2.0f * qd * cd * est;
        return std::max(0.0f, dist_sq);
    }

    /// Estimate L2 distance using precomputed query state
    [[nodiscard]] float l2_distance(const QueryState& qs, size_t dense_id) const {
        return std::sqrt(l2_distance_squared(qs, dense_id));
    }

    /// Prefetch bits for a given dense_id
    void prefetch(size_t dense_id) const {
        if (dense_id < count) {
            const void* addr = bits.data() + dense_id * bytes_per_vec;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(addr, 0, 3);
#endif
        }
    }

    /// Memory usage in bytes
    [[nodiscard]] size_t memory_bytes() const {
        return bits.size() + dist_to_centroid.size() * sizeof(float) +
               ip_quant.size() * sizeof(float) + code_popcount.size() * sizeof(uint32_t) +
               centroid.size() * sizeof(float) +
               (rotation_ ? rotation_->memory_bytes() : 0);
    }

private:
    std::shared_ptr<FastRotation> rotation_;
};

} // namespace sqlite_vec_cpp::quantization
