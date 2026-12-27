#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#if defined(SQLITE_VEC_ENABLE_AVX) || defined(SQLITE_VEC_ENABLE_AVX2)
#include <immintrin.h>
#endif

#ifdef SQLITE_VEC_ENABLE_AVX

namespace sqlite_vec_cpp::distances::simd {

inline float cosine_distance_float_rescaled_avx(std::span<const float> a,
                                                std::span<const float> b) {
    float max_a = 0.0f;
    float max_b = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        max_a = std::max(max_a, std::abs(a[i]));
        max_b = std::max(max_b, std::abs(b[i]));
    }
    if (!std::isfinite(max_a) || !std::isfinite(max_b)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    constexpr float kMinNormal = std::numeric_limits<float>::min();
    if (max_a < kMinNormal || max_b < kMinNormal) {
        return 1.0f;
    }
    const double inv_a = 1.0 / static_cast<double>(max_a);
    const double inv_b = 1.0 / static_cast<double>(max_b);
    double dot_d = 0.0;
    double a_mag_d = 0.0;
    double b_mag_d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double av = static_cast<double>(a[i]) * inv_a;
        const double bv = static_cast<double>(b[i]) * inv_b;
        dot_d += av * bv;
        a_mag_d += av * av;
        b_mag_d += bv * bv;
    }
    const double denom_d = std::sqrt(a_mag_d) * std::sqrt(b_mag_d);
    if (!std::isfinite(denom_d) || denom_d <= 0.0) {
        return 1.0f;
    }
    const double sim = std::clamp(dot_d / denom_d, -1.0, 1.0);
    return static_cast<float>(1.0 - sim);
}

inline __m256 avx_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#ifdef SQLITE_VEC_ENABLE_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline float avx_hsum256_ps(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 combined = _mm_add_ps(hi, lo);
    combined = _mm_hadd_ps(combined, combined);
    combined = _mm_hadd_ps(combined, combined);
    return _mm_cvtss_f32(combined);
}

inline float l2_squared_distance_float_avx(std::span<const float> a, std::span<const float> b) {
    const std::size_t size = a.size();

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t i = 0;

    for (; i + 32 <= size; i += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 16]), _mm256_loadu_ps(&b[i + 16]));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 24]), _mm256_loadu_ps(&b[i + 24]));
        sum0 = avx_fmadd_ps(d0, d0, sum0);
        sum1 = avx_fmadd_ps(d1, d1, sum1);
        sum2 = avx_fmadd_ps(d2, d2, sum2);
        sum3 = avx_fmadd_ps(d3, d3, sum3);
    }

    for (; i + 8 <= size; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
        sum0 = avx_fmadd_ps(d, d, sum0);
    }

    float scalar_sum = avx_hsum256_ps(_mm256_add_ps(_mm256_add_ps(sum0, sum1),
                                                    _mm256_add_ps(sum2, sum3)));

    // Handle remaining elements (if any)
    while (i < size) {
        const float diff = a[i] - b[i];
        scalar_sum += diff * diff;
        ++i;
    }

    return scalar_sum;
}

/// AVX-optimized L2 (Euclidean) distance for float vectors
/// Requires: AVX support, size >= 16 (handles arbitrary tail lengths)
inline float l2_distance_float_avx(std::span<const float> a, std::span<const float> b) {
    return std::sqrt(l2_squared_distance_float_avx(a, b));
}

/// AVX-optimized 4-vector L2 squared distance for float vectors
inline void l2_squared_distance_4x_float_avx(const float* q, const float* d0, const float* d1,
                                             const float* d2, const float* d3, std::size_t dim,
                                             float out[4]) noexcept {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 vq = _mm256_loadu_ps(q + i);
        const __m256 diff0 = _mm256_sub_ps(vq, _mm256_loadu_ps(d0 + i));
        const __m256 diff1 = _mm256_sub_ps(vq, _mm256_loadu_ps(d1 + i));
        const __m256 diff2 = _mm256_sub_ps(vq, _mm256_loadu_ps(d2 + i));
        const __m256 diff3 = _mm256_sub_ps(vq, _mm256_loadu_ps(d3 + i));
        sum0 = avx_fmadd_ps(diff0, diff0, sum0);
        sum1 = avx_fmadd_ps(diff1, diff1, sum1);
        sum2 = avx_fmadd_ps(diff2, diff2, sum2);
        sum3 = avx_fmadd_ps(diff3, diff3, sum3);
    }

    float s0 = avx_hsum256_ps(sum0);
    float s1 = avx_hsum256_ps(sum1);
    float s2 = avx_hsum256_ps(sum2);
    float s3 = avx_hsum256_ps(sum3);

    for (; i < dim; ++i) {
        const float qi = q[i];
        const float diff0 = qi - d0[i];
        const float diff1 = qi - d1[i];
        const float diff2 = qi - d2[i];
        const float diff3 = qi - d3[i];
        s0 += diff0 * diff0;
        s1 += diff1 * diff1;
        s2 += diff2 * diff2;
        s3 += diff3 * diff3;
    }

    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

/// AVX-optimized 4-vector inner product distance (1 - dot) for float vectors
inline void inner_product_4x_float_avx(const float* q, const float* d0, const float* d1,
                                       const float* d2, const float* d3, std::size_t dim,
                                       float out[4]) noexcept {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        const __m256 q1 = _mm256_loadu_ps(q + i + 8);
        c00 = avx_fmadd_ps(q0, _mm256_loadu_ps(d0 + i), c00);
        c01 = avx_fmadd_ps(q1, _mm256_loadu_ps(d0 + i + 8), c01);
        c10 = avx_fmadd_ps(q0, _mm256_loadu_ps(d1 + i), c10);
        c11 = avx_fmadd_ps(q1, _mm256_loadu_ps(d1 + i + 8), c11);
        c20 = avx_fmadd_ps(q0, _mm256_loadu_ps(d2 + i), c20);
        c21 = avx_fmadd_ps(q1, _mm256_loadu_ps(d2 + i + 8), c21);
        c30 = avx_fmadd_ps(q0, _mm256_loadu_ps(d3 + i), c30);
        c31 = avx_fmadd_ps(q1, _mm256_loadu_ps(d3 + i + 8), c31);
    }
    if (i + 8 <= dim) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        c00 = avx_fmadd_ps(q0, _mm256_loadu_ps(d0 + i), c00);
        c10 = avx_fmadd_ps(q0, _mm256_loadu_ps(d1 + i), c10);
        c20 = avx_fmadd_ps(q0, _mm256_loadu_ps(d2 + i), c20);
        c30 = avx_fmadd_ps(q0, _mm256_loadu_ps(d3 + i), c30);
        i += 8;
    }

    float s0 = avx_hsum256_ps(_mm256_add_ps(c00, c01));
    float s1 = avx_hsum256_ps(_mm256_add_ps(c10, c11));
    float s2 = avx_hsum256_ps(_mm256_add_ps(c20, c21));
    float s3 = avx_hsum256_ps(_mm256_add_ps(c30, c31));

    for (; i < dim; ++i) {
        const float qi = q[i];
        s0 += qi * d0[i];
        s1 += qi * d1[i];
        s2 += qi * d2[i];
        s3 += qi * d3[i];
    }

    out[0] = 1.0f - s0;
    out[1] = 1.0f - s1;
    out[2] = 1.0f - s2;
    out[3] = 1.0f - s3;
}

/// AVX-optimized L1 (Manhattan) distance for float vectors
/// Uses sign-bit masking for absolute value: abs(x) = andnot(sign_mask, x)
/// Requires: AVX support, size >= 8
inline float l1_distance_float_avx(std::span<const float> a, std::span<const float> b) {
    const std::size_t size = a.size();
    const std::size_t qty8 = size >> 3;
    const std::size_t end_idx = qty8 << 3;

    // Sign-bit mask: clearing the sign bit gives absolute value
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 sum = _mm256_setzero_ps();

    std::size_t i = 0;
    while (i < end_idx) {
        __m256 v1 = _mm256_loadu_ps(&a[i]);
        __m256 v2 = _mm256_loadu_ps(&b[i]);
        __m256 diff = _mm256_sub_ps(v1, v2);
        __m256 abs_diff = _mm256_andnot_ps(sign_mask, diff);
        sum = _mm256_add_ps(sum, abs_diff);
        i += 8;
    }

    // Horizontal sum
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 combined = _mm_add_ps(hi, lo);
    combined = _mm_hadd_ps(combined, combined);
    combined = _mm_hadd_ps(combined, combined);
    float result = _mm_cvtss_f32(combined);

    // Scalar tail
    while (i < size) {
        float diff = a[i] - b[i];
        result += diff < 0 ? -diff : diff;
        ++i;
    }

    return result;
}

/// AVX-optimized cosine distance for float vectors (4-way unrolled accumulators)
/// cosine_distance = 1 - (dot(a,b) / (||a|| * ||b||))
/// Requires: AVX support, size >= 8
inline float cosine_distance_float_avx(std::span<const float> a, std::span<const float> b) {
    const std::size_t size = a.size();

    __m256 dot0 = _mm256_setzero_ps(), dot1 = _mm256_setzero_ps();
    __m256 dot2 = _mm256_setzero_ps(), dot3 = _mm256_setzero_ps();
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 32 <= size; i += 32) {
        __m256 v1 = _mm256_loadu_ps(&a[i]);
        __m256 v2 = _mm256_loadu_ps(&b[i]);
        dot0 = avx_fmadd_ps(v1, v2, dot0);
        a0 = avx_fmadd_ps(v1, v1, a0);
        b0 = avx_fmadd_ps(v2, v2, b0);

        v1 = _mm256_loadu_ps(&a[i + 8]);
        v2 = _mm256_loadu_ps(&b[i + 8]);
        dot1 = avx_fmadd_ps(v1, v2, dot1);
        a1 = avx_fmadd_ps(v1, v1, a1);
        b1 = avx_fmadd_ps(v2, v2, b1);

        v1 = _mm256_loadu_ps(&a[i + 16]);
        v2 = _mm256_loadu_ps(&b[i + 16]);
        dot2 = avx_fmadd_ps(v1, v2, dot2);
        a2 = avx_fmadd_ps(v1, v1, a2);
        b2 = avx_fmadd_ps(v2, v2, b2);

        v1 = _mm256_loadu_ps(&a[i + 24]);
        v2 = _mm256_loadu_ps(&b[i + 24]);
        dot3 = avx_fmadd_ps(v1, v2, dot3);
        a3 = avx_fmadd_ps(v1, v1, a3);
        b3 = avx_fmadd_ps(v2, v2, b3);
    }

    for (; i + 8 <= size; i += 8) {
        const __m256 v1 = _mm256_loadu_ps(&a[i]);
        const __m256 v2 = _mm256_loadu_ps(&b[i]);
        dot0 = avx_fmadd_ps(v1, v2, dot0);
        a0 = avx_fmadd_ps(v1, v1, a0);
        b0 = avx_fmadd_ps(v2, v2, b0);
    }

    float dot = avx_hsum256_ps(_mm256_add_ps(_mm256_add_ps(dot0, dot1),
                                             _mm256_add_ps(dot2, dot3)));
    float a_mag = avx_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    float b_mag = avx_hsum256_ps(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));

    // Handle remaining elements (scalar)
    while (i < size) {
        dot += a[i] * b[i];
        a_mag += a[i] * a[i];
        b_mag += b[i] * b[i];
        ++i;
    }

    // Compute cosine distance
    if (!std::isfinite(dot) || !std::isfinite(a_mag) || !std::isfinite(b_mag) || a_mag < 1e-30f ||
        b_mag < 1e-30f) {
        return cosine_distance_float_rescaled_avx(a, b);
    }
    float denom = std::sqrt(a_mag) * std::sqrt(b_mag);
    if (denom < 1e-8f) {
        return 1.0f; // Avoid division by zero
    }
    return 1.0f - std::clamp(dot / denom, -1.0f, 1.0f);
}

} // namespace sqlite_vec_cpp::distances::simd

#endif // SQLITE_VEC_ENABLE_AVX

// =============================================================================
// AVX2 integer kernels (require AVX2 for _mm256_cvtepi8_epi16, _mm256_madd_epi16)
// =============================================================================
#ifdef SQLITE_VEC_ENABLE_AVX2

namespace sqlite_vec_cpp::distances::simd {

inline std::int32_t avx2_hsum256_epi32(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    __m128i shuf = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    s = _mm_add_epi32(s, shuf);
    shuf = _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1));
    s = _mm_add_epi32(s, shuf);
    return _mm_cvtsi128_si32(s);
}

/// AVX2-optimized exact int8 dot product (signed-safe int16 widening + madd_epi16)
inline std::int64_t dot_i8_avx2(const std::int8_t* a, const std::int8_t* b,
                                std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0) {
        return 0;
    }
    constexpr std::size_t kChunk = 65536; // 65536 * 128^2 = 1.073e9 < INT32_MAX
    std::int64_t sum = 0;
    std::size_t i = 0;
    while (i < n) {
        const std::size_t chunk_end = (n - i < kChunk) ? n : (i + kChunk);
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (; i + 32 <= chunk_end; i += 32) {
            const __m256i a0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
            const __m256i b0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            const __m256i a1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16)));
            const __m256i b1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
        }
        if (i + 16 <= chunk_end) {
            const __m256i a0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
            const __m256i b0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
            i += 16;
        }
        sum += static_cast<std::int64_t>(avx2_hsum256_epi32(_mm256_add_epi32(acc0, acc1)));
        if (chunk_end == n) {
            break;
        }
    }
    for (; i < n; ++i) {
        sum += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
    }
    return sum;
}

/// AVX2-optimized 4-vector exact int8 dot product
inline void dot4_i8_avx2(const std::int8_t* q, const std::int8_t* d0, const std::int8_t* d1,
                         const std::int8_t* d2, const std::int8_t* d3, std::size_t n,
                         std::int64_t out[4]) noexcept {
    if (out == nullptr) {
        return;
    }
    if (q == nullptr || d0 == nullptr || d1 == nullptr || d2 == nullptr || d3 == nullptr ||
        n == 0) {
        out[0] = 0;
        out[1] = 0;
        out[2] = 0;
        out[3] = 0;
        return;
    }
    constexpr std::size_t kChunk = 65536; // 65536 * 128^2 = 1.073e9 < INT32_MAX
    std::int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
    while (i < n) {
        const std::size_t chunk_end = (n - i < kChunk) ? n : (i + kChunk);
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        for (; i + 16 <= chunk_end; i += 16) {
            const __m256i vq =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + i)));
            acc0 = _mm256_add_epi32(
                acc0, _mm256_madd_epi16(vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                                reinterpret_cast<const __m128i*>(d0 + i)))));
            acc1 = _mm256_add_epi32(
                acc1, _mm256_madd_epi16(vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                                reinterpret_cast<const __m128i*>(d1 + i)))));
            acc2 = _mm256_add_epi32(
                acc2, _mm256_madd_epi16(vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                                reinterpret_cast<const __m128i*>(d2 + i)))));
            acc3 = _mm256_add_epi32(
                acc3, _mm256_madd_epi16(vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                                reinterpret_cast<const __m128i*>(d3 + i)))));
        }
        s0 += static_cast<std::int64_t>(avx2_hsum256_epi32(acc0));
        s1 += static_cast<std::int64_t>(avx2_hsum256_epi32(acc1));
        s2 += static_cast<std::int64_t>(avx2_hsum256_epi32(acc2));
        s3 += static_cast<std::int64_t>(avx2_hsum256_epi32(acc3));
        if (chunk_end == n) {
            break;
        }
    }
    for (; i < n; ++i) {
        const std::int64_t qi = static_cast<std::int64_t>(q[i]);
        s0 += qi * static_cast<std::int64_t>(d0[i]);
        s1 += qi * static_cast<std::int64_t>(d1[i]);
        s2 += qi * static_cast<std::int64_t>(d2[i]);
        s3 += qi * static_cast<std::int64_t>(d3[i]);
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

/// AVX2-optimized L2 squared distance for int8 vectors
/// Widens int8→int16, subtracts, squares via madd, accumulates int32 in bounded chunks.
inline float l2_squared_distance_int8_avx2(std::span<const std::int8_t> a,
                                            std::span<const std::int8_t> b) noexcept {
    constexpr std::size_t kChunk = 16384; // 16384 * 255^2 = 1.065e9 < INT32_MAX
    const std::size_t size = a.size();
    std::int64_t scalar_sum = 0;
    std::size_t i = 0;

    while (i < size) {
        const std::size_t chunk_end = (size - i < kChunk) ? size : (i + kChunk);
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();

        for (; i + 32 <= chunk_end; i += 32) {
            const __m256i a0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&a[i])));
            const __m256i b0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&b[i])));
            const __m256i d0 = _mm256_sub_epi16(a0, b0);
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(d0, d0));

            const __m256i a1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&a[i + 16])));
            const __m256i b1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&b[i + 16])));
            const __m256i d1 = _mm256_sub_epi16(a1, b1);
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(d1, d1));
        }
        if (i + 16 <= chunk_end) {
            const __m256i a0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&a[i])));
            const __m256i b0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&b[i])));
            const __m256i d0 = _mm256_sub_epi16(a0, b0);
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(d0, d0));
            i += 16;
        }

        scalar_sum += static_cast<std::int64_t>(avx2_hsum256_epi32(_mm256_add_epi32(sum0, sum1)));
        if (chunk_end == size) {
            break;
        }
    }

    while (i < size) {
        const std::int32_t diff = static_cast<std::int32_t>(a[i]) - static_cast<std::int32_t>(b[i]);
        scalar_sum += static_cast<std::int64_t>(diff) * diff;
        ++i;
    }

    return static_cast<float>(scalar_sum);
}

/// AVX2-optimized L2 distance for int8 vectors
/// Requires: AVX2, size >= 16
inline float l2_distance_int8_avx2(std::span<const std::int8_t> a,
                                    std::span<const std::int8_t> b) {
    return std::sqrt(l2_squared_distance_int8_avx2(a, b));
}

/// AVX2-optimized 4-vector L2 squared distance for int8 vectors
inline void l2_squared_distance_4x_int8_avx2(const std::int8_t* q, const std::int8_t* d0,
                                             const std::int8_t* d1, const std::int8_t* d2,
                                             const std::int8_t* d3, std::size_t dim,
                                             float out[4]) noexcept {
    constexpr std::size_t kChunk = 16384; // 16384 * 255^2 = 1.065e9 < INT32_MAX
    std::int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;

    while (i < dim) {
        const std::size_t chunk_end = (dim - i < kChunk) ? dim : (i + kChunk);
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        __m256i sum3 = _mm256_setzero_si256();

        for (; i + 16 <= chunk_end; i += 16) {
            const __m256i vq =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + i)));
            const __m256i diff0 = _mm256_sub_epi16(
                vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i))));
            const __m256i diff1 = _mm256_sub_epi16(
                vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i))));
            const __m256i diff2 = _mm256_sub_epi16(
                vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + i))));
            const __m256i diff3 = _mm256_sub_epi16(
                vq, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + i))));
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(diff0, diff0));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(diff1, diff1));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(diff2, diff2));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(diff3, diff3));
        }

        s0 += static_cast<std::int64_t>(avx2_hsum256_epi32(sum0));
        s1 += static_cast<std::int64_t>(avx2_hsum256_epi32(sum1));
        s2 += static_cast<std::int64_t>(avx2_hsum256_epi32(sum2));
        s3 += static_cast<std::int64_t>(avx2_hsum256_epi32(sum3));
        if (chunk_end == dim) {
            break;
        }
    }

    for (; i < dim; ++i) {
        const std::int32_t qi = static_cast<std::int32_t>(q[i]);
        const std::int32_t diff0 = qi - static_cast<std::int32_t>(d0[i]);
        const std::int32_t diff1 = qi - static_cast<std::int32_t>(d1[i]);
        const std::int32_t diff2 = qi - static_cast<std::int32_t>(d2[i]);
        const std::int32_t diff3 = qi - static_cast<std::int32_t>(d3[i]);
        s0 += static_cast<std::int64_t>(diff0) * diff0;
        s1 += static_cast<std::int64_t>(diff1) * diff1;
        s2 += static_cast<std::int64_t>(diff2) * diff2;
        s3 += static_cast<std::int64_t>(diff3) * diff3;
    }

    out[0] = static_cast<float>(s0);
    out[1] = static_cast<float>(s1);
    out[2] = static_cast<float>(s2);
    out[3] = static_cast<float>(s3);
}

/// AVX2-optimized cosine distance for int8 vectors
/// Three accumulator chains: dot(a,b), mag(a), mag(b)
/// Requires: AVX2, size >= 16
inline float cosine_distance_int8_avx2(std::span<const std::int8_t> a,
                                        std::span<const std::int8_t> b) {
    constexpr std::size_t kChunk = 65536; // 65536 * 128^2 = 1.073e9 < INT32_MAX
    const std::size_t size = a.size();
    std::int64_t dot_i64 = 0;
    std::int64_t a_mag_i64 = 0;
    std::int64_t b_mag_i64 = 0;
    std::size_t i = 0;

    while (i < size) {
        const std::size_t chunk_end = (size - i < kChunk) ? size : (i + kChunk);
        __m256i dot_sum = _mm256_setzero_si256();
        __m256i a_mag_sum = _mm256_setzero_si256();
        __m256i b_mag_sum = _mm256_setzero_si256();

        while (i + 16 <= chunk_end) {
            __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&a[i]));
            __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&b[i]));
            __m256i a16 = _mm256_cvtepi8_epi16(a8);
            __m256i b16 = _mm256_cvtepi8_epi16(b8);

            // madd: pairwise multiply-accumulate int16→int32
            dot_sum = _mm256_add_epi32(dot_sum, _mm256_madd_epi16(a16, b16));
            a_mag_sum = _mm256_add_epi32(a_mag_sum, _mm256_madd_epi16(a16, a16));
            b_mag_sum = _mm256_add_epi32(b_mag_sum, _mm256_madd_epi16(b16, b16));

            i += 16;
        }

        dot_i64 += static_cast<std::int64_t>(avx2_hsum256_epi32(dot_sum));
        a_mag_i64 += static_cast<std::int64_t>(avx2_hsum256_epi32(a_mag_sum));
        b_mag_i64 += static_cast<std::int64_t>(avx2_hsum256_epi32(b_mag_sum));
        if (chunk_end == size) {
            break;
        }
    }

    // Scalar tail
    while (i < size) {
        const std::int64_t av = static_cast<std::int64_t>(a[i]);
        const std::int64_t bv = static_cast<std::int64_t>(b[i]);
        dot_i64 += av * bv;
        a_mag_i64 += av * av;
        b_mag_i64 += bv * bv;
        ++i;
    }

    float denom = std::sqrt(static_cast<float>(a_mag_i64)) *
                  std::sqrt(static_cast<float>(b_mag_i64));
    if (denom < 1e-8f) {
        return 1.0f;
    }
    return 1.0f - std::clamp(static_cast<float>(dot_i64) / denom, -1.0f, 1.0f);
}

/// AVX2-optimized inner product distance for int8 vectors
/// Returns 1 - dot(a,b) (consistent with other IP distance functions)
/// Requires: AVX2, size >= 16
inline float inner_product_int8_avx2(std::span<const std::int8_t> a,
                                      std::span<const std::int8_t> b) {
    return 1.0f - static_cast<float>(dot_i8_avx2(a.data(), b.data(), a.size()));
}

} // namespace sqlite_vec_cpp::distances::simd

#endif // SQLITE_VEC_ENABLE_AVX2
