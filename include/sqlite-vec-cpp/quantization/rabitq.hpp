#pragma once

/// RaBitQ: Randomized Binary Quantization
///
/// Based on "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical
/// Error Bound for Approximate Nearest Neighbor Search" (Gao & Long, 2024,
/// arXiv:2405.12497).
///
/// Pipeline (per the paper, structured-rotation variant):
///   1. Center each vector on the dataset centroid and normalize the residual.
///   2. Apply a seeded random orthogonal rotation (sign flips + fast
///      Walsh-Hadamard transform, two rounds).
///   3. Binarize the rotated unit residual: bit i = sign(rot_i).
///      The quantized vector is x_bar = (2b - 1) / sqrt(D_pad).
///   4. Store per vector: packed bits, the residual norm ||v - c||, and the
///      correction factor <x_bar, o_rot> (computable exactly at encode time).
///
/// Distance estimation:
///   <o, q>      ~= <x_bar, q_rot> / <x_bar, o_rot>     (unbiased estimator)
///   ||v - q||^2  = ||v - c||^2 + ||q - c||^2
///                  - 2 ||v - c|| ||q - c|| <o, q>
///
/// The query-side inner product <x_bar, q_rot> is computed with bitwise ops:
/// the rotated query is scalar-quantized to 4 bits and the inner product
/// reduces to five popcounts over the packed code (one plain + four ANDed
/// bit-planes), exactly as in the reference implementation.
///
/// Key properties:
/// - ~32x compression vs FP32 (D dims -> D_pad/8 bytes + 8 bytes corrections)
/// - Sharp theoretical error bounds (unlike PQ)
/// - SIMD-friendly: popcount on NEON is a single instruction (vcnt)
/// - Pairs naturally with HNSW: binary distance for graph traversal,
///   FP32 rerank for final top-K

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#ifdef SQLITE_VEC_ENABLE_NEON
#include <arm_neon.h>
#endif

namespace sqlite_vec_cpp::quantization {

inline constexpr uint32_t kRaBitQDefaultSeed = 0x5EEDB175u;
inline constexpr float kRaBitQEpsilon = 1e-12f;

namespace detail {

inline uint32_t popcount_u64(const uint8_t* a, size_t num_bytes) noexcept {
    uint32_t count = 0;
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= num_bytes; i += sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, a + i, sizeof(word));
        count += static_cast<uint32_t>(std::popcount(word));
    }
    for (; i < num_bytes; ++i) {
        count += static_cast<uint32_t>(std::popcount(static_cast<unsigned int>(a[i])));
    }
    return count;
}

inline uint32_t and_popcount_u64(const uint8_t* a, const uint8_t* b, size_t num_bytes) noexcept {
    uint32_t count = 0;
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= num_bytes; i += sizeof(uint64_t)) {
        uint64_t wa = 0;
        uint64_t wb = 0;
        std::memcpy(&wa, a + i, sizeof(wa));
        std::memcpy(&wb, b + i, sizeof(wb));
        count += static_cast<uint32_t>(std::popcount(wa & wb));
    }
    for (; i < num_bytes; ++i) {
        count += static_cast<uint32_t>(std::popcount(static_cast<unsigned int>(a[i] & b[i])));
    }
    return count;
}

inline uint32_t xor_popcount_u64(const uint8_t* a, const uint8_t* b, size_t num_bytes) noexcept {
    uint32_t count = 0;
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= num_bytes; i += sizeof(uint64_t)) {
        uint64_t wa = 0;
        uint64_t wb = 0;
        std::memcpy(&wa, a + i, sizeof(wa));
        std::memcpy(&wb, b + i, sizeof(wb));
        count += static_cast<uint32_t>(std::popcount(wa ^ wb));
    }
    for (; i < num_bytes; ++i) {
        count += static_cast<uint32_t>(std::popcount(static_cast<unsigned int>(a[i] ^ b[i])));
    }
    return count;
}

/// Fused single-pass weighted 4-plane AND-popcount:
///   sum_{j=0..3} (1 << j) * popcount(code & plane[j])
/// Loads each code word once instead of scanning `code` 4 separate times.
inline uint64_t and_popcount_4planes_u64(const uint8_t* code, const uint8_t* p0, const uint8_t* p1,
                                         const uint8_t* p2, const uint8_t* p3,
                                         size_t num_bytes) noexcept {
    uint64_t s0 = 0;
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    uint64_t s3 = 0;
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= num_bytes; i += sizeof(uint64_t)) {
        uint64_t c = 0;
        uint64_t q0 = 0;
        uint64_t q1 = 0;
        uint64_t q2 = 0;
        uint64_t q3 = 0;
        std::memcpy(&c, code + i, sizeof(c));
        std::memcpy(&q0, p0 + i, sizeof(q0));
        std::memcpy(&q1, p1 + i, sizeof(q1));
        std::memcpy(&q2, p2 + i, sizeof(q2));
        std::memcpy(&q3, p3 + i, sizeof(q3));
        s0 += static_cast<uint64_t>(std::popcount(c & q0));
        s1 += static_cast<uint64_t>(std::popcount(c & q1));
        s2 += static_cast<uint64_t>(std::popcount(c & q2));
        s3 += static_cast<uint64_t>(std::popcount(c & q3));
    }
    for (; i < num_bytes; ++i) {
        const unsigned int c = code[i];
        s0 += static_cast<uint64_t>(std::popcount(c & static_cast<unsigned int>(p0[i])));
        s1 += static_cast<uint64_t>(std::popcount(c & static_cast<unsigned int>(p1[i])));
        s2 += static_cast<uint64_t>(std::popcount(c & static_cast<unsigned int>(p2[i])));
        s3 += static_cast<uint64_t>(std::popcount(c & static_cast<unsigned int>(p3[i])));
    }
    return s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
}

#ifdef SQLITE_VEC_ENABLE_NEON
inline uint32_t reduce_u8x16(uint8x16_t acc) {
    uint16x8_t sum16 = vpaddlq_u8(acc);
    uint32x4_t sum32 = vpaddlq_u16(sum16);
    uint64x2_t sum64 = vpaddlq_u32(sum32);
    return static_cast<uint32_t>(vgetq_lane_u64(sum64, 0) + vgetq_lane_u64(sum64, 1));
}

inline uint32_t popcount_neon(const uint8_t* a, size_t num_bytes) {
    uint32_t total = 0;
    size_t i = 0;
    const size_t end16 = (num_bytes / 16) * 16;
    uint8x16_t acc = vdupq_n_u8(0);
    size_t iters = 0;
    while (i < end16) {
        acc = vaddq_u8(acc, vcntq_u8(vld1q_u8(a + i)));
        i += 16;
        if (++iters == 31) {
            total += reduce_u8x16(acc);
            acc = vdupq_n_u8(0);
            iters = 0;
        }
    }
    total += reduce_u8x16(acc);
    if (i < num_bytes) {
        total += popcount_u64(a + i, num_bytes - i);
    }
    return total;
}

inline uint32_t and_popcount_neon(const uint8_t* a, const uint8_t* b, size_t num_bytes) {
    uint32_t total = 0;
    size_t i = 0;
    const size_t end16 = (num_bytes / 16) * 16;
    uint8x16_t acc = vdupq_n_u8(0);
    size_t iters = 0;
    while (i < end16) {
        acc = vaddq_u8(acc, vcntq_u8(vandq_u8(vld1q_u8(a + i), vld1q_u8(b + i))));
        i += 16;
        if (++iters == 31) {
            total += reduce_u8x16(acc);
            acc = vdupq_n_u8(0);
            iters = 0;
        }
    }
    total += reduce_u8x16(acc);
    if (i < num_bytes) {
        total += and_popcount_u64(a + i, b + i, num_bytes - i);
    }
    return total;
}

inline uint32_t xor_popcount_neon(const uint8_t* a, const uint8_t* b, size_t num_bytes) {
    uint32_t total = 0;
    size_t i = 0;
    const size_t end16 = (num_bytes / 16) * 16;
    uint8x16_t acc = vdupq_n_u8(0);
    size_t iters = 0;
    while (i < end16) {
        acc = vaddq_u8(acc, vcntq_u8(veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i))));
        i += 16;
        if (++iters == 31) {
            total += reduce_u8x16(acc);
            acc = vdupq_n_u8(0);
            iters = 0;
        }
    }
    total += reduce_u8x16(acc);
    if (i < num_bytes) {
        total += xor_popcount_u64(a + i, b + i, num_bytes - i);
    }
    return total;
}

inline uint64_t and_popcount_4planes_neon(const uint8_t* code, const uint8_t* p0, const uint8_t* p1,
                                          const uint8_t* p2, const uint8_t* p3,
                                          size_t num_bytes) noexcept {
    uint64_t s0 = 0;
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    uint64_t s3 = 0;
    size_t i = 0;
    const size_t end16 = (num_bytes / 16) * 16;
    uint8x16_t acc0 = vdupq_n_u8(0);
    uint8x16_t acc1 = vdupq_n_u8(0);
    uint8x16_t acc2 = vdupq_n_u8(0);
    uint8x16_t acc3 = vdupq_n_u8(0);
    size_t iters = 0;
    while (i < end16) {
        const uint8x16_t c = vld1q_u8(code + i);
        acc0 = vaddq_u8(acc0, vcntq_u8(vandq_u8(c, vld1q_u8(p0 + i))));
        acc1 = vaddq_u8(acc1, vcntq_u8(vandq_u8(c, vld1q_u8(p1 + i))));
        acc2 = vaddq_u8(acc2, vcntq_u8(vandq_u8(c, vld1q_u8(p2 + i))));
        acc3 = vaddq_u8(acc3, vcntq_u8(vandq_u8(c, vld1q_u8(p3 + i))));
        i += 16;
        if (++iters == 31) {
            s0 += reduce_u8x16(acc0);
            s1 += reduce_u8x16(acc1);
            s2 += reduce_u8x16(acc2);
            s3 += reduce_u8x16(acc3);
            acc0 = vdupq_n_u8(0);
            acc1 = vdupq_n_u8(0);
            acc2 = vdupq_n_u8(0);
            acc3 = vdupq_n_u8(0);
            iters = 0;
        }
    }
    s0 += reduce_u8x16(acc0);
    s1 += reduce_u8x16(acc1);
    s2 += reduce_u8x16(acc2);
    s3 += reduce_u8x16(acc3);
    uint64_t total = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
    if (i < num_bytes) {
        total += and_popcount_4planes_u64(code + i, p0 + i, p1 + i, p2 + i, p3 + i, num_bytes - i);
    }
    return total;
}
#endif

inline uint32_t popcount_bytes(const uint8_t* a, size_t num_bytes) noexcept {
#ifdef SQLITE_VEC_ENABLE_NEON
    if (num_bytes >= 16) {
        return popcount_neon(a, num_bytes);
    }
#endif
    return popcount_u64(a, num_bytes);
}

inline uint32_t and_popcount_bytes(const uint8_t* a, const uint8_t* b, size_t num_bytes) noexcept {
#ifdef SQLITE_VEC_ENABLE_NEON
    if (num_bytes >= 16) {
        return and_popcount_neon(a, b, num_bytes);
    }
#endif
    return and_popcount_u64(a, b, num_bytes);
}

inline uint32_t xor_popcount_bytes(const uint8_t* a, const uint8_t* b, size_t num_bytes) noexcept {
#ifdef SQLITE_VEC_ENABLE_NEON
    if (num_bytes >= 16) {
        return xor_popcount_neon(a, b, num_bytes);
    }
#endif
    return xor_popcount_u64(a, b, num_bytes);
}

inline uint64_t and_popcount_4planes(const uint8_t* code, const uint8_t* planes,
                                     size_t plane_bytes) noexcept {
    const uint8_t* p0 = planes;
    const uint8_t* p1 = planes + plane_bytes;
    const uint8_t* p2 = planes + 2 * plane_bytes;
    const uint8_t* p3 = planes + 3 * plane_bytes;
#ifdef SQLITE_VEC_ENABLE_NEON
    if (plane_bytes >= 16) {
        return and_popcount_4planes_neon(code, p0, p1, p2, p3, plane_bytes);
    }
#endif
    return and_popcount_4planes_u64(code, p0, p1, p2, p3, plane_bytes);
}

} // namespace detail

/// Seeded random orthogonal rotation: rounds of {random sign flips, FWHT}.
/// Each round is orthogonal (norm-preserving after 1/sqrt(D) scaling), so the
/// composition is a structured random rotation a la the fast Johnson-
/// Lindenstrauss transform. Deterministic for a given (dim, seed).
class FastRotation {
public:
    explicit FastRotation(size_t dim, uint32_t seed = kRaBitQDefaultSeed) : dim_(dim) {
        padded_dim_ = 8;
        while (padded_dim_ < dim_) {
            padded_dim_ <<= 1;
        }
        inv_sqrt_padded_ = 1.0f / std::sqrt(static_cast<float>(padded_dim_));

        std::mt19937 rng(seed);
        const size_t sign_bytes = kRounds * (padded_dim_ / 8);
        sign_bits_.resize(sign_bytes);
        std::uniform_int_distribution<uint32_t> byte_dist(0, 255);
        for (auto& b : sign_bits_) {
            b = static_cast<uint8_t>(byte_dist(rng));
        }
    }

    [[nodiscard]] size_t dim() const { return dim_; }
    [[nodiscard]] size_t padded_dim() const { return padded_dim_; }
    [[nodiscard]] float inv_sqrt_padded() const { return inv_sqrt_padded_; }

    /// Rotate `in` (dim elements) into `out` (padded_dim elements, zero-padded).
    void apply(std::span<const float> in, std::span<float> out) const {
        assert(in.size() == dim_);
        assert(out.size() == padded_dim_);

        std::fill(out.begin(), out.end(), 0.0f);
        std::copy(in.begin(), in.end(), out.begin());

        for (size_t r = 0; r < kRounds; ++r) {
            const uint8_t* signs = sign_bits_.data() + r * (padded_dim_ / 8);
            for (size_t i = 0; i < padded_dim_; ++i) {
                if ((signs[i / 8] >> (i % 8)) & 1u) {
                    out[i] = -out[i];
                }
            }
            fwht(out);
            for (size_t i = 0; i < padded_dim_; ++i) {
                out[i] *= inv_sqrt_padded_;
            }
        }
    }

    [[nodiscard]] size_t memory_bytes() const { return sign_bits_.size(); }

private:
    static constexpr size_t kRounds = 2;

    static void fwht(std::span<float> data) {
        const size_t n = data.size();
        for (size_t len = 1; len < n; len <<= 1) {
            for (size_t i = 0; i < n; i += (len << 1)) {
                for (size_t j = i; j < i + len; ++j) {
                    const float a = data[j];
                    const float b = data[j + len];
                    data[j] = a + b;
                    data[j + len] = a - b;
                }
            }
        }
    }

    size_t dim_;
    size_t padded_dim_;
    float inv_sqrt_padded_;
    std::vector<uint8_t> sign_bits_;
};

/// Binary code produced by RaBitQ encoding
struct RaBitQCode {
    std::vector<uint8_t> bits;     ///< Packed binary code (padded_dim/8 bytes)
    float norm = 0.0f;             ///< L2 norm of the original vector
    float dist_to_centroid = 0.0f; ///< ||v - c||, used in the distance identity
    float ip_quant = 1.0f;         ///< <x_bar, o_rot>, the per-vector correction factor
    uint32_t code_popcount = 0;    ///< Precomputed popcount(bits)

    /// Number of packed bytes
    [[nodiscard]] size_t byte_size() const { return bits.size(); }

    /// Number of dimensions encoded (padded)
    [[nodiscard]] size_t dimensions() const { return bits.size() * 8; }
};

/// RaBitQ encoder/distance estimator
class RaBitQ {
public:
    /// Initialize RaBitQ with dataset statistics
    /// @param centroid The mean vector of the dataset (D dimensions)
    explicit RaBitQ(std::vector<float> centroid, uint32_t seed = kRaBitQDefaultSeed)
        : centroid_(std::move(centroid)), rotation_(centroid_.size(), seed) {}

    /// Compute centroid from a set of vectors
    static std::vector<float> compute_centroid(std::span<const std::span<const float>> vectors) {
        if (vectors.empty())
            return {};

        size_t dim = vectors[0].size();
        std::vector<double> acc(dim, 0.0);
        std::vector<size_t> counts(dim, 0);

        for (const auto& vec : vectors) {
            assert(vec.size() == dim);
            for (size_t i = 0; i < dim; ++i) {
                if (std::isfinite(vec[i])) {
                    acc[i] += static_cast<double>(vec[i]);
                    ++counts[i];
                }
            }
        }

        std::vector<float> centroid(dim, 0.0f);
        for (size_t i = 0; i < dim; ++i) {
            if (counts[i] > 0) {
                const double mean = acc[i] / static_cast<double>(counts[i]);
                centroid[i] = std::isfinite(mean) ? static_cast<float>(mean) : 0.0f;
            }
        }

        return centroid;
    }

    /// Encode a vector to binary code: rotate the normalized centered residual
    /// and binarize each dimension; store the exact correction factor.
    [[nodiscard]] RaBitQCode encode(std::span<const float> vec) const {
        assert(vec.size() == centroid_.size());
        const size_t dim = vec.size();
        const size_t padded = rotation_.padded_dim();

        RaBitQCode code;
        code.bits.assign(padded / 8, 0);

        double norm_sq = 0.0;
        double dist_sq = 0.0;
        bool has_non_finite = false;
        std::vector<double> residual_d(dim);
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(vec[i]) || !std::isfinite(centroid_[i])) {
                has_non_finite = true;
                break;
            }
            const double v = static_cast<double>(vec[i]);
            const double r = v - static_cast<double>(centroid_[i]);
            norm_sq += v * v;
            residual_d[i] = r;
            dist_sq += r * r;
        }
        if (has_non_finite || !std::isfinite(dist_sq)) {
            code.norm = 0.0f;
            code.dist_to_centroid = 0.0f;
            code.ip_quant = 1.0f;
            return code;
        }

        const double norm_d = std::sqrt(norm_sq);
        const double dist_d = std::sqrt(dist_sq);
        code.norm = std::isfinite(norm_d) ? static_cast<float>(norm_d) : 0.0f;
        code.dist_to_centroid =
            (std::isfinite(dist_d) && dist_d <= static_cast<double>(std::numeric_limits<float>::max()))
                ? static_cast<float>(dist_d)
                : 0.0f;

        if (dist_d <= static_cast<double>(kRaBitQEpsilon) || code.dist_to_centroid <= 0.0f) {
            code.dist_to_centroid = 0.0f;
            code.ip_quant = 1.0f;
            return code;
        }

        const double inv_dist = 1.0 / dist_d;
        std::vector<float> residual(dim);
        for (size_t i = 0; i < dim; ++i) {
            residual[i] = static_cast<float>(residual_d[i] * inv_dist);
        }

        std::vector<float> rotated(padded);
        rotation_.apply(std::span<const float>(residual), std::span<float>(rotated));

        float abs_sum = 0.0f;
        uint32_t pc = 0;
        for (size_t i = 0; i < padded; ++i) {
            if (!std::isfinite(rotated[i])) {
                continue;
            }
            abs_sum += std::abs(rotated[i]);
            if (rotated[i] >= 0.0f) {
                code.bits[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
                ++pc;
            }
        }
        code.code_popcount = pc;
        const float ip_q = abs_sum * rotation_.inv_sqrt_padded();
        code.ip_quant = (std::isfinite(ip_q) && ip_q > kRaBitQEpsilon) ? ip_q : 1.0f;

        return code;
    }

    /// Batch encode all vectors
    [[nodiscard]] std::vector<RaBitQCode>
    encode_all(std::span<const std::span<const float>> vectors) const {
        std::vector<RaBitQCode> codes;
        codes.reserve(vectors.size());
        for (const auto& vec : vectors) {
            codes.push_back(encode(vec));
        }
        return codes;
    }

    /// Precomputed query-side data for fast distance estimation.
    /// The rotated unit residual of the query is scalar-quantized to 4 bits;
    /// inner products against binary codes then reduce to popcounts over the
    /// four bit-planes (plus one popcount of the code itself).
    struct QueryState {
        std::vector<uint8_t> planes; ///< 4 bit-planes, each padded_dim/8 bytes
        size_t plane_bytes = 0;      ///< Bytes per plane
        float dist_to_centroid = 0.0f; ///< ||q - c||
        float vl = 0.0f;             ///< Quantization grid lower bound
        float delta = 0.0f;          ///< Quantization grid step
        float sum_q = 0.0f;          ///< Sum of quantized rotated query values
    };

    /// Prepare query for distance estimation
    [[nodiscard]] QueryState prepare_query(std::span<const float> query) const {
        assert(query.size() == centroid_.size());
        const size_t dim = query.size();
        const size_t padded = rotation_.padded_dim();

        QueryState state;
        state.plane_bytes = padded / 8;
        state.planes.assign(4 * state.plane_bytes, 0);

        double dist_sq = 0.0;
        bool has_non_finite = false;
        std::vector<double> residual_d(dim);
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(query[i]) || !std::isfinite(centroid_[i])) {
                has_non_finite = true;
                break;
            }
            const double r = static_cast<double>(query[i]) - static_cast<double>(centroid_[i]);
            residual_d[i] = r;
            dist_sq += r * r;
        }
        if (has_non_finite || !std::isfinite(dist_sq)) {
            state.dist_to_centroid = 0.0f;
            return state;
        }
        const double dist_d = std::sqrt(dist_sq);
        if (!std::isfinite(dist_d) || dist_d <= static_cast<double>(kRaBitQEpsilon) ||
            dist_d > static_cast<double>(std::numeric_limits<float>::max())) {
            state.dist_to_centroid = 0.0f;
            return state;
        }
        state.dist_to_centroid = static_cast<float>(dist_d);

        const double inv_dist = 1.0 / dist_d;
        std::vector<float> residual(dim);
        for (size_t i = 0; i < dim; ++i) {
            residual[i] = static_cast<float>(residual_d[i] * inv_dist);
        }

        std::vector<float> rotated(padded);
        rotation_.apply(std::span<const float>(residual), std::span<float>(rotated));

        bool has_finite_rot = false;
        float vl = 0.0f;
        float vr = 0.0f;
        for (size_t i = 0; i < padded; ++i) {
            if (!std::isfinite(rotated[i])) {
                continue;
            }
            if (!has_finite_rot) {
                vl = rotated[i];
                vr = rotated[i];
                has_finite_rot = true;
            } else {
                vl = std::min(vl, rotated[i]);
                vr = std::max(vr, rotated[i]);
            }
        }
        if (!has_finite_rot) {
            state.dist_to_centroid = 0.0f;
            return state;
        }

        const double range = static_cast<double>(vr) - static_cast<double>(vl);
        state.vl = vl;
        state.delta =
            (std::isfinite(range) && range > 0.0) ? static_cast<float>(range / 15.0) : 0.0f;

        const double inv_delta = (std::isfinite(range) && range > 0.0) ? (15.0 / range) : 0.0;
        uint64_t sum_u = 0;
        for (size_t i = 0; i < padded; ++i) {
            double scaled = 0.0;
            if (std::isfinite(rotated[i])) {
                scaled = (static_cast<double>(rotated[i]) - static_cast<double>(vl)) * inv_delta;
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
        state.sum_q = static_cast<float>(padded) * vl + state.delta * static_cast<float>(sum_u);

        return state;
    }

    /// Estimate L2 distance between prepared query and encoded vector using
    /// the geometric identity over centered residuals with the unbiased
    /// inner-product estimator <x_bar, q_rot> / <x_bar, o_rot>.
    [[nodiscard]] float estimate_l2_distance(const QueryState& query,
                                             const RaBitQCode& code) const {
        const float qd = query.dist_to_centroid;
        const float cd = code.dist_to_centroid;
        if (!std::isfinite(qd) || !std::isfinite(cd)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        if (qd <= 0.0f || cd <= 0.0f) {
            return std::sqrt(std::max(0.0f, qd * qd + cd * cd));
        }

        const size_t nb = query.plane_bytes;
        const uint8_t* bits = code.bits.data();

        const uint32_t pc = code.code_popcount;
        const uint64_t su = detail::and_popcount_4planes(bits, query.planes.data(), nb);

        const float sum_selected =
            query.vl * static_cast<float>(pc) + query.delta * static_cast<float>(su);
        const float ip_xq =
            (2.0f * sum_selected - query.sum_q) * rotation_.inv_sqrt_padded();
        const float ip_q =
            (std::isfinite(code.ip_quant) && code.ip_quant > kRaBitQEpsilon) ? code.ip_quant : 1.0f;
        const float est = std::clamp(ip_xq / ip_q, -1.0f, 1.0f);

        const float dist_sq = qd * qd + cd * cd - 2.0f * qd * cd * est;
        return std::sqrt(std::max(0.0f, dist_sq));
    }

    /// Convenience: estimate L2 distance from raw query vector to encoded vector
    [[nodiscard]] float l2_distance(std::span<const float> query, const RaBitQCode& code) const {
        auto state = prepare_query(query);
        return estimate_l2_distance(state, code);
    }

    /// Get the centroid
    [[nodiscard]] std::span<const float> centroid() const { return centroid_; }

    /// Get dimensionality
    [[nodiscard]] size_t dimensions() const { return centroid_.size(); }

    /// Get the shared rotation
    [[nodiscard]] const FastRotation& rotation() const { return rotation_; }

private:
    std::vector<float> centroid_; ///< Dataset centroid (mean vector)
    FastRotation rotation_;       ///< Seeded structured random rotation
};

} // namespace sqlite_vec_cpp::quantization
