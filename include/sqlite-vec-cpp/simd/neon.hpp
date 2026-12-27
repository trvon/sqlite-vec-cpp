#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>

#ifdef SQLITE_VEC_ENABLE_NEON

#include <arm_neon.h>

namespace sqlite_vec_cpp::distances::simd {

inline float cosine_distance_float_rescaled_neon(std::span<const float> a,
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

inline float l2_squared_distance_float_neon(std::span<const float> a, std::span<const float> b) {
    const std::size_t size = a.size();
    const std::size_t qty16 = size >> 4;    // size / 16
    const std::size_t end_idx = qty16 << 4; // (size / 16) * 16

    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);

    std::size_t i = 0;
    while (i < end_idx) {
        // Process 4 sets of 4 floats = 16 floats per iteration
        float32x4_t v1 = vld1q_f32(&a[i]);
        float32x4_t v2 = vld1q_f32(&b[i]);
        float32x4_t diff = vsubq_f32(v1, v2);
        sum0 = vfmaq_f32(sum0, diff, diff); // fused multiply-add
        i += 4;

        v1 = vld1q_f32(&a[i]);
        v2 = vld1q_f32(&b[i]);
        diff = vsubq_f32(v1, v2);
        sum1 = vfmaq_f32(sum1, diff, diff);
        i += 4;

        v1 = vld1q_f32(&a[i]);
        v2 = vld1q_f32(&b[i]);
        diff = vsubq_f32(v1, v2);
        sum2 = vfmaq_f32(sum2, diff, diff);
        i += 4;

        v1 = vld1q_f32(&a[i]);
        v2 = vld1q_f32(&b[i]);
        diff = vsubq_f32(v1, v2);
        sum3 = vfmaq_f32(sum3, diff, diff);
        i += 4;
    }

    // Reduce sums
    float32x4_t sum_total = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
    float scalar_sum = vaddvq_f32(sum_total);

    // Handle remaining elements
    while (i < size) {
        float diff = a[i] - b[i];
        scalar_sum += diff * diff;
        ++i;
    }

    return scalar_sum;
}

/// NEON-optimized L2 distance for float vectors
/// Requires: NEON support, size > 16
inline float l2_distance_float_neon(std::span<const float> a, std::span<const float> b) {
    return std::sqrt(l2_squared_distance_float_neon(a, b));
}

/// NEON-optimized L2 squared distance for int8 vectors (baseline NEON, no DotProd required)
/// Processes 16 int8s at a time using widening subtract (s8 -> s16) and widening
/// multiply-accumulate (s16 * s16 -> s32) since |diff| <= 255 and diff^2 <= 65025
/// overflows signed int16.
inline float l2_squared_distance_int8_neon(std::span<const std::int8_t> a,
                                            std::span<const std::int8_t> b) noexcept {
    constexpr std::size_t kChunk = 16384; // 16384 * 255^2 = 1.065e9 < INT32_MAX
    const std::size_t size = a.size();
    std::int64_t sum_scalar = 0;
    std::size_t i = 0;

    while (i < size) {
        const std::size_t chunk_end = (size - i < kChunk) ? size : (i + kChunk);
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);

        while (i + 15 < chunk_end) {
            const int8x16_t v1 = vld1q_s8(&a[i]);
            const int8x16_t v2 = vld1q_s8(&b[i]);

            const int16x8_t diff_lo = vsubl_s8(vget_low_s8(v1), vget_low_s8(v2));
            const int16x8_t diff_hi = vsubl_s8(vget_high_s8(v1), vget_high_s8(v2));

            acc0 = vmlal_s16(acc0, vget_low_s16(diff_lo), vget_low_s16(diff_lo));
            acc0 = vmlal_s16(acc0, vget_high_s16(diff_lo), vget_high_s16(diff_lo));
            acc1 = vmlal_s16(acc1, vget_low_s16(diff_hi), vget_low_s16(diff_hi));
            acc1 = vmlal_s16(acc1, vget_high_s16(diff_hi), vget_high_s16(diff_hi));
            i += 16;
        }

        if (i + 7 < chunk_end) {
            const int8x8_t v1 = vld1_s8(&a[i]);
            const int8x8_t v2 = vld1_s8(&b[i]);
            const int16x8_t diff = vsubl_s8(v1, v2);
            acc0 = vmlal_s16(acc0, vget_low_s16(diff), vget_low_s16(diff));
            acc0 = vmlal_s16(acc0, vget_high_s16(diff), vget_high_s16(diff));
            i += 8;
        }

        sum_scalar += static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(acc0, acc1)));
        if (chunk_end == size) {
            break;
        }
    }

    while (i < size) {
        const std::int32_t diff = static_cast<std::int32_t>(a[i]) - static_cast<std::int32_t>(b[i]);
        sum_scalar += static_cast<std::int64_t>(diff) * diff;
        ++i;
    }

    return static_cast<float>(sum_scalar);
}

/// NEON-optimized L2 distance for int8 vectors
/// Requires: NEON support, size >= 8
inline float l2_distance_int8_neon(std::span<const std::int8_t> a, std::span<const std::int8_t> b) {
    return std::sqrt(l2_squared_distance_int8_neon(a, b));
}

/// NEON-optimized 4-vector L2 squared distance for float vectors
/// Loads query once per 4 floats and computes squared L2 against 4 candidates in parallel.
inline void l2_squared_distance_4x_float_neon(const float* q, const float* d0, const float* d1,
                                              const float* d2, const float* d3, std::size_t dim,
                                              float out[4]) noexcept {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);

    std::size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float32x4_t vq = vld1q_f32(q + i);
        const float32x4_t diff0 = vsubq_f32(vq, vld1q_f32(d0 + i));
        const float32x4_t diff1 = vsubq_f32(vq, vld1q_f32(d1 + i));
        const float32x4_t diff2 = vsubq_f32(vq, vld1q_f32(d2 + i));
        const float32x4_t diff3 = vsubq_f32(vq, vld1q_f32(d3 + i));
        sum0 = vfmaq_f32(sum0, diff0, diff0);
        sum1 = vfmaq_f32(sum1, diff1, diff1);
        sum2 = vfmaq_f32(sum2, diff2, diff2);
        sum3 = vfmaq_f32(sum3, diff3, diff3);
    }

    float s0 = vaddvq_f32(sum0);
    float s1 = vaddvq_f32(sum1);
    float s2 = vaddvq_f32(sum2);
    float s3 = vaddvq_f32(sum3);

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

/// NEON-optimized 4-vector inner product distance (1 - dot) for float vectors
/// Loads query once per 8 floats (2 accumulators per candidate) and computes 1 - dot(q, d_k).
inline void inner_product_4x_float_neon(const float* q, const float* d0, const float* d1,
                                        const float* d2, const float* d3, std::size_t dim,
                                        float out[4]) noexcept {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);

    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const float32x4_t q0 = vld1q_f32(q + i);
        const float32x4_t q1 = vld1q_f32(q + i + 4);
        c00 = vfmaq_f32(c00, q0, vld1q_f32(d0 + i));
        c01 = vfmaq_f32(c01, q1, vld1q_f32(d0 + i + 4));
        c10 = vfmaq_f32(c10, q0, vld1q_f32(d1 + i));
        c11 = vfmaq_f32(c11, q1, vld1q_f32(d1 + i + 4));
        c20 = vfmaq_f32(c20, q0, vld1q_f32(d2 + i));
        c21 = vfmaq_f32(c21, q1, vld1q_f32(d2 + i + 4));
        c30 = vfmaq_f32(c30, q0, vld1q_f32(d3 + i));
        c31 = vfmaq_f32(c31, q1, vld1q_f32(d3 + i + 4));
    }
    if (i + 4 <= dim) {
        const float32x4_t q0 = vld1q_f32(q + i);
        c00 = vfmaq_f32(c00, q0, vld1q_f32(d0 + i));
        c10 = vfmaq_f32(c10, q0, vld1q_f32(d1 + i));
        c20 = vfmaq_f32(c20, q0, vld1q_f32(d2 + i));
        c30 = vfmaq_f32(c30, q0, vld1q_f32(d3 + i));
        i += 4;
    }

    float s0 = vaddvq_f32(vaddq_f32(c00, c01));
    float s1 = vaddvq_f32(vaddq_f32(c10, c11));
    float s2 = vaddvq_f32(vaddq_f32(c20, c21));
    float s3 = vaddvq_f32(vaddq_f32(c30, c31));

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

/// NEON-optimized exact int8 dot product (SDOT when available, baseline vmull_s8/vpadalq_s16 otherwise)
inline std::int64_t dot_i8_neon(const std::int8_t* a, const std::int8_t* b,
                                std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0) {
        return 0;
    }
    constexpr std::size_t kChunk = 65536; // 65536 * 128^2 = 1.073e9 < INT32_MAX
    std::int64_t sum = 0;
    std::size_t i = 0;
    while (i < n) {
        const std::size_t chunk_end = (n - i < kChunk) ? n : (i + kChunk);
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD)
        for (; i + 32 <= chunk_end; i += 32) {
            acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
            acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
        }
        if (i + 16 <= chunk_end) {
            acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
            i += 16;
        }
#else
        for (; i + 16 <= chunk_end; i += 16) {
            const int8x16_t va = vld1q_s8(a + i);
            const int8x16_t vb = vld1q_s8(b + i);
            const int16x8_t prod_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
            const int16x8_t prod_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
            acc0 = vpadalq_s16(acc0, prod_lo);
            acc1 = vpadalq_s16(acc1, prod_hi);
        }
        if (i + 8 <= chunk_end) {
            const int16x8_t prod = vmull_s8(vld1_s8(a + i), vld1_s8(b + i));
            acc0 = vpadalq_s16(acc0, prod);
            i += 8;
        }
#endif
        sum += static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(acc0, acc1)));
        if (chunk_end == n) {
            break;
        }
    }
    for (; i < n; ++i) {
        sum += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
    }
    return sum;
}

/// NEON-optimized 4-vector exact int8 dot product (SDOT when available, baseline vmull_s8/vpadalq_s16 otherwise)
inline void dot4_i8_neon(const std::int8_t* q, const std::int8_t* d0, const std::int8_t* d1,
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
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        int32x4_t acc2 = vdupq_n_s32(0);
        int32x4_t acc3 = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD)
        for (; i + 16 <= chunk_end; i += 16) {
            const int8x16_t vq = vld1q_s8(q + i);
            acc0 = vdotq_s32(acc0, vq, vld1q_s8(d0 + i));
            acc1 = vdotq_s32(acc1, vq, vld1q_s8(d1 + i));
            acc2 = vdotq_s32(acc2, vq, vld1q_s8(d2 + i));
            acc3 = vdotq_s32(acc3, vq, vld1q_s8(d3 + i));
        }
#else
        for (; i + 16 <= chunk_end; i += 16) {
            const int8x16_t vq = vld1q_s8(q + i);
            const int8x8_t vq_lo = vget_low_s8(vq);
            const int8x8_t vq_hi = vget_high_s8(vq);
            {
                const int8x16_t vd = vld1q_s8(d0 + i);
                acc0 = vpadalq_s16(acc0, vmull_s8(vq_lo, vget_low_s8(vd)));
                acc0 = vpadalq_s16(acc0, vmull_s8(vq_hi, vget_high_s8(vd)));
            }
            {
                const int8x16_t vd = vld1q_s8(d1 + i);
                acc1 = vpadalq_s16(acc1, vmull_s8(vq_lo, vget_low_s8(vd)));
                acc1 = vpadalq_s16(acc1, vmull_s8(vq_hi, vget_high_s8(vd)));
            }
            {
                const int8x16_t vd = vld1q_s8(d2 + i);
                acc2 = vpadalq_s16(acc2, vmull_s8(vq_lo, vget_low_s8(vd)));
                acc2 = vpadalq_s16(acc2, vmull_s8(vq_hi, vget_high_s8(vd)));
            }
            {
                const int8x16_t vd = vld1q_s8(d3 + i);
                acc3 = vpadalq_s16(acc3, vmull_s8(vq_lo, vget_low_s8(vd)));
                acc3 = vpadalq_s16(acc3, vmull_s8(vq_hi, vget_high_s8(vd)));
            }
        }
        if (i + 8 <= chunk_end) {
            const int8x8_t vq = vld1_s8(q + i);
            acc0 = vpadalq_s16(acc0, vmull_s8(vq, vld1_s8(d0 + i)));
            acc1 = vpadalq_s16(acc1, vmull_s8(vq, vld1_s8(d1 + i)));
            acc2 = vpadalq_s16(acc2, vmull_s8(vq, vld1_s8(d2 + i)));
            acc3 = vpadalq_s16(acc3, vmull_s8(vq, vld1_s8(d3 + i)));
            i += 8;
        }
#endif
        s0 += static_cast<std::int64_t>(vaddvq_s32(acc0));
        s1 += static_cast<std::int64_t>(vaddvq_s32(acc1));
        s2 += static_cast<std::int64_t>(vaddvq_s32(acc2));
        s3 += static_cast<std::int64_t>(vaddvq_s32(acc3));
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

/// NEON-optimized 4-vector L2 squared distance for int8 vectors
inline void l2_squared_distance_4x_int8_neon(const std::int8_t* q, const std::int8_t* d0,
                                             const std::int8_t* d1, const std::int8_t* d2,
                                             const std::int8_t* d3, std::size_t dim,
                                             float out[4]) noexcept {
    constexpr std::size_t kChunk = 16384; // 16384 * 255^2 = 1.065e9 < INT32_MAX
    std::int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD)
    while (i < dim) {
        const std::size_t chunk_end = (dim - i < kChunk) ? dim : (i + kChunk);
        int32x4_t qq = vdupq_n_s32(0);
        int32x4_t dd0 = vdupq_n_s32(0), dd1 = vdupq_n_s32(0);
        int32x4_t dd2 = vdupq_n_s32(0), dd3 = vdupq_n_s32(0);
        int32x4_t qd0 = vdupq_n_s32(0), qd1 = vdupq_n_s32(0);
        int32x4_t qd2 = vdupq_n_s32(0), qd3 = vdupq_n_s32(0);

        for (; i + 16 <= chunk_end; i += 16) {
            const int8x16_t vq = vld1q_s8(q + i);
            const int8x16_t v0 = vld1q_s8(d0 + i);
            const int8x16_t v1 = vld1q_s8(d1 + i);
            const int8x16_t v2 = vld1q_s8(d2 + i);
            const int8x16_t v3 = vld1q_s8(d3 + i);
            qq = vdotq_s32(qq, vq, vq);
            dd0 = vdotq_s32(dd0, v0, v0);
            dd1 = vdotq_s32(dd1, v1, v1);
            dd2 = vdotq_s32(dd2, v2, v2);
            dd3 = vdotq_s32(dd3, v3, v3);
            qd0 = vdotq_s32(qd0, vq, v0);
            qd1 = vdotq_s32(qd1, vq, v1);
            qd2 = vdotq_s32(qd2, vq, v2);
            qd3 = vdotq_s32(qd3, vq, v3);
        }

        const std::int64_t qq_s = static_cast<std::int64_t>(vaddvq_s32(qq));
        s0 += qq_s + static_cast<std::int64_t>(vaddvq_s32(dd0)) -
              2 * static_cast<std::int64_t>(vaddvq_s32(qd0));
        s1 += qq_s + static_cast<std::int64_t>(vaddvq_s32(dd1)) -
              2 * static_cast<std::int64_t>(vaddvq_s32(qd1));
        s2 += qq_s + static_cast<std::int64_t>(vaddvq_s32(dd2)) -
              2 * static_cast<std::int64_t>(vaddvq_s32(qd2));
        s3 += qq_s + static_cast<std::int64_t>(vaddvq_s32(dd3)) -
              2 * static_cast<std::int64_t>(vaddvq_s32(qd3));
        if (chunk_end == dim) {
            break;
        }
    }
#else
    while (i < dim) {
        const std::size_t chunk_end = (dim - i < kChunk) ? dim : (i + kChunk);
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        int32x4_t acc2 = vdupq_n_s32(0);
        int32x4_t acc3 = vdupq_n_s32(0);

        for (; i + 16 <= chunk_end; i += 16) {
            const int8x16_t vq = vld1q_s8(q + i);
            const int8x8_t vq_lo = vget_low_s8(vq);
            const int8x8_t vq_hi = vget_high_s8(vq);
            {
                const int8x16_t vd = vld1q_s8(d0 + i);
                const int16x8_t d_lo = vsubl_s8(vq_lo, vget_low_s8(vd));
                const int16x8_t d_hi = vsubl_s8(vq_hi, vget_high_s8(vd));
                acc0 = vmlal_s16(acc0, vget_low_s16(d_lo), vget_low_s16(d_lo));
                acc0 = vmlal_s16(acc0, vget_high_s16(d_lo), vget_high_s16(d_lo));
                acc0 = vmlal_s16(acc0, vget_low_s16(d_hi), vget_low_s16(d_hi));
                acc0 = vmlal_s16(acc0, vget_high_s16(d_hi), vget_high_s16(d_hi));
            }
            {
                const int8x16_t vd = vld1q_s8(d1 + i);
                const int16x8_t d_lo = vsubl_s8(vq_lo, vget_low_s8(vd));
                const int16x8_t d_hi = vsubl_s8(vq_hi, vget_high_s8(vd));
                acc1 = vmlal_s16(acc1, vget_low_s16(d_lo), vget_low_s16(d_lo));
                acc1 = vmlal_s16(acc1, vget_high_s16(d_lo), vget_high_s16(d_lo));
                acc1 = vmlal_s16(acc1, vget_low_s16(d_hi), vget_low_s16(d_hi));
                acc1 = vmlal_s16(acc1, vget_high_s16(d_hi), vget_high_s16(d_hi));
            }
            {
                const int8x16_t vd = vld1q_s8(d2 + i);
                const int16x8_t d_lo = vsubl_s8(vq_lo, vget_low_s8(vd));
                const int16x8_t d_hi = vsubl_s8(vq_hi, vget_high_s8(vd));
                acc2 = vmlal_s16(acc2, vget_low_s16(d_lo), vget_low_s16(d_lo));
                acc2 = vmlal_s16(acc2, vget_high_s16(d_lo), vget_high_s16(d_lo));
                acc2 = vmlal_s16(acc2, vget_low_s16(d_hi), vget_low_s16(d_hi));
                acc2 = vmlal_s16(acc2, vget_high_s16(d_hi), vget_high_s16(d_hi));
            }
            {
                const int8x16_t vd = vld1q_s8(d3 + i);
                const int16x8_t d_lo = vsubl_s8(vq_lo, vget_low_s8(vd));
                const int16x8_t d_hi = vsubl_s8(vq_hi, vget_high_s8(vd));
                acc3 = vmlal_s16(acc3, vget_low_s16(d_lo), vget_low_s16(d_lo));
                acc3 = vmlal_s16(acc3, vget_high_s16(d_lo), vget_high_s16(d_lo));
                acc3 = vmlal_s16(acc3, vget_low_s16(d_hi), vget_low_s16(d_hi));
                acc3 = vmlal_s16(acc3, vget_high_s16(d_hi), vget_high_s16(d_hi));
            }
        }
        if (i + 8 <= chunk_end) {
            const int8x8_t vq = vld1_s8(q + i);
            const int16x8_t diff0 = vsubl_s8(vq, vld1_s8(d0 + i));
            const int16x8_t diff1 = vsubl_s8(vq, vld1_s8(d1 + i));
            const int16x8_t diff2 = vsubl_s8(vq, vld1_s8(d2 + i));
            const int16x8_t diff3 = vsubl_s8(vq, vld1_s8(d3 + i));
            acc0 = vmlal_s16(acc0, vget_low_s16(diff0), vget_low_s16(diff0));
            acc0 = vmlal_s16(acc0, vget_high_s16(diff0), vget_high_s16(diff0));
            acc1 = vmlal_s16(acc1, vget_low_s16(diff1), vget_low_s16(diff1));
            acc1 = vmlal_s16(acc1, vget_high_s16(diff1), vget_high_s16(diff1));
            acc2 = vmlal_s16(acc2, vget_low_s16(diff2), vget_low_s16(diff2));
            acc2 = vmlal_s16(acc2, vget_high_s16(diff2), vget_high_s16(diff2));
            acc3 = vmlal_s16(acc3, vget_low_s16(diff3), vget_low_s16(diff3));
            acc3 = vmlal_s16(acc3, vget_high_s16(diff3), vget_high_s16(diff3));
            i += 8;
        }

        s0 += static_cast<std::int64_t>(vaddvq_s32(acc0));
        s1 += static_cast<std::int64_t>(vaddvq_s32(acc1));
        s2 += static_cast<std::int64_t>(vaddvq_s32(acc2));
        s3 += static_cast<std::int64_t>(vaddvq_s32(acc3));
        if (chunk_end == dim) {
            break;
        }
    }
#endif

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

/// NEON-optimized L1 distance for int8 vectors
/// Requires: NEON support, size > 15
inline std::int32_t l1_distance_int8_neon(std::span<const std::int8_t> a,
                                          std::span<const std::int8_t> b) {
    const std::size_t size = a.size();

    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    int32x4_t acc4 = vdupq_n_s32(0);

    std::size_t i = 0;

    // Process 64 elements at a time (4 × 16)
    // Note: vabdq_s8 returns int8x16_t; reinterpret as uint8x16_t since abs diff is non-negative
    while (i + 63 < size) {
        int8x16_t v1 = vld1q_s8(&a[i]);
        int8x16_t v2 = vld1q_s8(&b[i]);
        uint8x16_t diff1 = vreinterpretq_u8_s8(vabdq_s8(v1, v2));
        acc1 = vaddq_s32(acc1, vreinterpretq_s32_u32(vpaddlq_u16(vpaddlq_u8(diff1))));

        v1 = vld1q_s8(&a[i + 16]);
        v2 = vld1q_s8(&b[i + 16]);
        uint8x16_t diff2 = vreinterpretq_u8_s8(vabdq_s8(v1, v2));
        acc2 = vaddq_s32(acc2, vreinterpretq_s32_u32(vpaddlq_u16(vpaddlq_u8(diff2))));

        v1 = vld1q_s8(&a[i + 32]);
        v2 = vld1q_s8(&b[i + 32]);
        uint8x16_t diff3 = vreinterpretq_u8_s8(vabdq_s8(v1, v2));
        acc3 = vaddq_s32(acc3, vreinterpretq_s32_u32(vpaddlq_u16(vpaddlq_u8(diff3))));

        v1 = vld1q_s8(&a[i + 48]);
        v2 = vld1q_s8(&b[i + 48]);
        uint8x16_t diff4 = vreinterpretq_u8_s8(vabdq_s8(v1, v2));
        acc4 = vaddq_s32(acc4, vreinterpretq_s32_u32(vpaddlq_u16(vpaddlq_u8(diff4))));

        i += 64;
    }

    // Process 16 elements at a time
    while (i + 15 < size) {
        int8x16_t v1 = vld1q_s8(&a[i]);
        int8x16_t v2 = vld1q_s8(&b[i]);
        uint8x16_t diff = vreinterpretq_u8_s8(vabdq_s8(v1, v2));
        acc1 = vaddq_s32(acc1, vreinterpretq_s32_u32(vpaddlq_u16(vpaddlq_u8(diff))));
        i += 16;
    }

    // Reduce accumulators
    int32x4_t acc = vaddq_s32(vaddq_s32(acc1, acc2), vaddq_s32(acc3, acc4));
    std::int32_t sum = vaddvq_s32(acc);

    // Handle remaining elements
    while (i < size) {
        sum += std::abs(static_cast<std::int32_t>(a[i]) - static_cast<std::int32_t>(b[i]));
        ++i;
    }

    return sum;
}

/// NEON-optimized L1 distance for float vectors
/// Requires: NEON support, size > 3
inline double l1_distance_float_neon(std::span<const float> a, std::span<const float> b) {
    const std::size_t size = a.size();
    float64x2_t acc = vdupq_n_f64(0.0);
    std::size_t i = 0;

    // Process 4 floats at a time
    while (i + 3 < size) {
        float32x4_t v1 = vld1q_f32(&a[i]);
        float32x4_t v2 = vld1q_f32(&b[i]);

        // Convert to f64 for better precision
        float64x2_t low_diff =
            vabdq_f64(vcvt_f64_f32(vget_low_f32(v1)), vcvt_f64_f32(vget_low_f32(v2)));
        float64x2_t high_diff =
            vabdq_f64(vcvt_f64_f32(vget_high_f32(v1)), vcvt_f64_f32(vget_high_f32(v2)));

        acc = vaddq_f64(acc, vaddq_f64(low_diff, high_diff));
        i += 4;
    }

    // Reduce accumulator
    double sum = vaddvq_f64(acc);

    // Handle remaining elements
    while (i < size) {
        sum += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        ++i;
    }

    return sum;
}

/// NEON-optimized cosine distance for float vectors
/// cosine_distance = 1 - (dot(a,b) / (||a|| * ||b||))
/// Uses 4×4 unrolled loop processing 16 floats per iteration with 3 accumulator chains.
/// Requires: NEON support, size >= 4
inline float cosine_distance_float_neon(std::span<const float> a, std::span<const float> b) {
    const std::size_t size = a.size();
    const std::size_t qty16 = size >> 4;    // size / 16
    const std::size_t end_idx = qty16 << 4; // (size / 16) * 16

    float32x4_t dot0 = vdupq_n_f32(0.0f);
    float32x4_t dot1 = vdupq_n_f32(0.0f);
    float32x4_t dot2 = vdupq_n_f32(0.0f);
    float32x4_t dot3 = vdupq_n_f32(0.0f);

    float32x4_t a_mag0 = vdupq_n_f32(0.0f);
    float32x4_t a_mag1 = vdupq_n_f32(0.0f);
    float32x4_t a_mag2 = vdupq_n_f32(0.0f);
    float32x4_t a_mag3 = vdupq_n_f32(0.0f);

    float32x4_t b_mag0 = vdupq_n_f32(0.0f);
    float32x4_t b_mag1 = vdupq_n_f32(0.0f);
    float32x4_t b_mag2 = vdupq_n_f32(0.0f);
    float32x4_t b_mag3 = vdupq_n_f32(0.0f);

    std::size_t i = 0;
    while (i < end_idx) {
        // Process 4 sets of 4 floats = 16 floats per iteration
        float32x4_t v1 = vld1q_f32(&a[i]);
        float32x4_t v2 = vld1q_f32(&b[i]);
        dot0 = vfmaq_f32(dot0, v1, v2);
        a_mag0 = vfmaq_f32(a_mag0, v1, v1);
        b_mag0 = vfmaq_f32(b_mag0, v2, v2);
        i += 4;

        v1 = vld1q_f32(&a[i]);
        v2 = vld1q_f32(&b[i]);
        dot1 = vfmaq_f32(dot1, v1, v2);
        a_mag1 = vfmaq_f32(a_mag1, v1, v1);
        b_mag1 = vfmaq_f32(b_mag1, v2, v2);
        i += 4;

        v1 = vld1q_f32(&a[i]);
        v2 = vld1q_f32(&b[i]);
        dot2 = vfmaq_f32(dot2, v1, v2);
        a_mag2 = vfmaq_f32(a_mag2, v1, v1);
        b_mag2 = vfmaq_f32(b_mag2, v2, v2);
        i += 4;

        v1 = vld1q_f32(&a[i]);
        v2 = vld1q_f32(&b[i]);
        dot3 = vfmaq_f32(dot3, v1, v2);
        a_mag3 = vfmaq_f32(a_mag3, v1, v1);
        b_mag3 = vfmaq_f32(b_mag3, v2, v2);
        i += 4;
    }

    // Reduce sums
    float32x4_t dot_total = vaddq_f32(vaddq_f32(dot0, dot1), vaddq_f32(dot2, dot3));
    float32x4_t a_mag_total = vaddq_f32(vaddq_f32(a_mag0, a_mag1), vaddq_f32(a_mag2, a_mag3));
    float32x4_t b_mag_total = vaddq_f32(vaddq_f32(b_mag0, b_mag1), vaddq_f32(b_mag2, b_mag3));

    float dot = vaddvq_f32(dot_total);
    float a_mag = vaddvq_f32(a_mag_total);
    float b_mag = vaddvq_f32(b_mag_total);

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
        return cosine_distance_float_rescaled_neon(a, b);
    }
    float denom = std::sqrt(a_mag) * std::sqrt(b_mag);
    if (denom < 1e-8f) {
        return 1.0f; // Avoid division by zero
    }
    return 1.0f - std::clamp(dot / denom, -1.0f, 1.0f);
}

/// NEON-optimized inner product distance for int8 vectors (widening, no DotProd required)
/// Uses int8→int16 widening + multiply + pairwise-add to int32.
/// Processes 8 int8 values per iteration.
inline float inner_product_int8_neon(std::span<const std::int8_t> a,
                                     std::span<const std::int8_t> b) {
    const std::size_t size = a.size();
    std::int64_t dot_scalar = 0;
    std::size_t i = 0;

    while (i + 7 < size) {
        int8x8_t v1 = vld1_s8(&a[i]);
        int8x8_t v2 = vld1_s8(&b[i]);

        int16x8_t v1_wide = vmovl_s8(v1);
        int16x8_t v2_wide = vmovl_s8(v2);

        int16x8_t prod = vmulq_s16(v1_wide, v2_wide);
        int32x4_t sum = vpaddlq_s16(prod);

        dot_scalar += static_cast<std::int64_t>(vaddvq_s32(sum));
        i += 8;
    }

    while (i < size) {
        dot_scalar += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
        ++i;
    }

    return 1.0f - static_cast<float>(dot_scalar);
}

/// NEON-optimized cosine distance for int8 vectors (widening, no DotProd required)
/// Computes dot(a,b), ||a||², ||b||² simultaneously using int8→int16→int32 widening.
/// Processes 8 int8 values per iteration.
inline float cosine_distance_int8_neon(std::span<const std::int8_t> a,
                                       std::span<const std::int8_t> b) {
    const std::size_t size = a.size();
    std::int64_t dot_scalar = 0;
    std::int64_t a_mag_scalar = 0;
    std::int64_t b_mag_scalar = 0;
    std::size_t i = 0;

    while (i + 7 < size) {
        int8x8_t v1 = vld1_s8(&a[i]);
        int8x8_t v2 = vld1_s8(&b[i]);

        int16x8_t v1_wide = vmovl_s8(v1);
        int16x8_t v2_wide = vmovl_s8(v2);

        int16x8_t dot_prod = vmulq_s16(v1_wide, v2_wide);
        int16x8_t a_sq = vmulq_s16(v1_wide, v1_wide);
        int16x8_t b_sq = vmulq_s16(v2_wide, v2_wide);

        int32x4_t dot_sum = vpaddlq_s16(dot_prod);
        int32x4_t a_sum = vpaddlq_s16(a_sq);
        int32x4_t b_sum = vpaddlq_s16(b_sq);

        dot_scalar += static_cast<std::int64_t>(vaddvq_s32(dot_sum));
        a_mag_scalar += static_cast<std::int64_t>(vaddvq_s32(a_sum));
        b_mag_scalar += static_cast<std::int64_t>(vaddvq_s32(b_sum));
        i += 8;
    }

    while (i < size) {
        const std::int64_t ai = static_cast<std::int64_t>(a[i]);
        const std::int64_t bi = static_cast<std::int64_t>(b[i]);
        dot_scalar += ai * bi;
        a_mag_scalar += ai * ai;
        b_mag_scalar += bi * bi;
        ++i;
    }

    float denom = std::sqrt(static_cast<float>(a_mag_scalar)) *
                  std::sqrt(static_cast<float>(b_mag_scalar));
    if (denom < 1e-8f) {
        return 1.0f;
    }
    return 1.0f - std::clamp(static_cast<float>(dot_scalar) / denom, -1.0f, 1.0f);
}

/// NEON-optimized dot product for int8 vectors using DotProd instruction
/// Available on ARMv8.2+ (Apple M1, Cortex-A75+, etc.)
/// Processes 16 int8 values per iteration with fused multiply-accumulate
/// @param a First int8 vector
/// @param b Second int8 vector
/// @return Dot product as int64
#if defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD)
/// NEON-optimized L2 squared distance for int8 vectors using DotProd (vdotq_s32)
/// Uses exact algebraic identity: sum (a - b)^2 = sum a^2 + sum b^2 - 2 * sum (a * b)
inline float l2_squared_distance_int8_neon_dotprod(std::span<const std::int8_t> a,
                                                    std::span<const std::int8_t> b) noexcept {
    constexpr std::size_t kChunk = 16384; // 16384 * 255^2 = 1.065e9 < INT32_MAX
    const std::size_t size = a.size();
    std::int64_t sum = 0;
    std::size_t i = 0;

    while (i < size) {
        const std::size_t chunk_end = (size - i < kChunk) ? size : (i + kChunk);
        int32x4_t aa0 = vdupq_n_s32(0), aa1 = vdupq_n_s32(0);
        int32x4_t bb0 = vdupq_n_s32(0), bb1 = vdupq_n_s32(0);
        int32x4_t ab0 = vdupq_n_s32(0), ab1 = vdupq_n_s32(0);

        for (; i + 32 <= chunk_end; i += 32) {
            const int8x16_t va0 = vld1q_s8(&a[i]);
            const int8x16_t vb0 = vld1q_s8(&b[i]);
            const int8x16_t va1 = vld1q_s8(&a[i + 16]);
            const int8x16_t vb1 = vld1q_s8(&b[i + 16]);
            aa0 = vdotq_s32(aa0, va0, va0);
            bb0 = vdotq_s32(bb0, vb0, vb0);
            ab0 = vdotq_s32(ab0, va0, vb0);
            aa1 = vdotq_s32(aa1, va1, va1);
            bb1 = vdotq_s32(bb1, vb1, vb1);
            ab1 = vdotq_s32(ab1, va1, vb1);
        }
        if (i + 16 <= chunk_end) {
            const int8x16_t va = vld1q_s8(&a[i]);
            const int8x16_t vb = vld1q_s8(&b[i]);
            aa0 = vdotq_s32(aa0, va, va);
            bb0 = vdotq_s32(bb0, vb, vb);
            ab0 = vdotq_s32(ab0, va, vb);
            i += 16;
        }

        const std::int64_t aa_s = static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(aa0, aa1)));
        const std::int64_t bb_s = static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(bb0, bb1)));
        const std::int64_t ab_s = static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(ab0, ab1)));
        sum += aa_s + bb_s - 2 * ab_s;
        if (chunk_end == size) {
            break;
        }
    }

    while (i < size) {
        const std::int32_t diff = static_cast<std::int32_t>(a[i]) - static_cast<std::int32_t>(b[i]);
        sum += static_cast<std::int64_t>(diff) * diff;
        ++i;
    }
    return static_cast<float>(sum);
}

inline std::int64_t dot_product_int8_neon_dotprod(std::span<const std::int8_t> a,
                                                  std::span<const std::int8_t> b) {
    constexpr std::size_t kChunk = 65536; // 65536 * 128^2 = 1.073e9 < INT32_MAX
    const std::size_t size = a.size();
    std::int64_t sum = 0;
    std::size_t i = 0;

    while (i < size) {
        const std::size_t chunk_end = (size - i < kChunk) ? size : (i + kChunk);
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        int32x4_t acc2 = vdupq_n_s32(0);
        int32x4_t acc3 = vdupq_n_s32(0);

        // Process 64 int8s per iteration (4 × 16)
        while (i + 64 <= chunk_end) {
            int8x16_t v1_0 = vld1q_s8(&a[i]);
            int8x16_t v2_0 = vld1q_s8(&b[i]);
            acc0 = vdotq_s32(acc0, v1_0, v2_0);

            int8x16_t v1_1 = vld1q_s8(&a[i + 16]);
            int8x16_t v2_1 = vld1q_s8(&b[i + 16]);
            acc1 = vdotq_s32(acc1, v1_1, v2_1);

            int8x16_t v1_2 = vld1q_s8(&a[i + 32]);
            int8x16_t v2_2 = vld1q_s8(&b[i + 32]);
            acc2 = vdotq_s32(acc2, v1_2, v2_2);

            int8x16_t v1_3 = vld1q_s8(&a[i + 48]);
            int8x16_t v2_3 = vld1q_s8(&b[i + 48]);
            acc3 = vdotq_s32(acc3, v1_3, v2_3);

            i += 64;
        }

        // Process remaining 16-element chunks
        while (i + 16 <= chunk_end) {
            int8x16_t v1 = vld1q_s8(&a[i]);
            int8x16_t v2 = vld1q_s8(&b[i]);
            acc0 = vdotq_s32(acc0, v1, v2);
            i += 16;
        }

        // Reduce accumulators
        int32x4_t acc_total = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
        sum += static_cast<std::int64_t>(vaddvq_s32(acc_total));
        if (chunk_end == size) {
            break;
        }
    }

    // Handle remaining elements (scalar)
    while (i < size) {
        sum += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
        ++i;
    }

    return sum;
}

/// NEON-optimized cosine distance for int8 vectors using DotProd instruction
/// Uses the fast dot product path for computing dot(a,b), ||a||², ||b||²
/// @param a First int8 vector
/// @param b Second int8 vector
/// @return Cosine distance (1 - cosine_similarity)
inline float cosine_distance_int8_neon_dotprod(std::span<const std::int8_t> a,
                                               std::span<const std::int8_t> b) {
    constexpr std::size_t kChunk = 65536; // 65536 * 128^2 = 1.073e9 < INT32_MAX
    const std::size_t size = a.size();
    std::int64_t dot = 0;
    std::int64_t a_mag = 0;
    std::int64_t b_mag = 0;
    std::size_t i = 0;

    while (i < size) {
        const std::size_t chunk_end = (size - i < kChunk) ? size : (i + kChunk);
        int32x4_t dot_acc = vdupq_n_s32(0);
        int32x4_t a_mag_acc = vdupq_n_s32(0);
        int32x4_t b_mag_acc = vdupq_n_s32(0);

        // Process 16 int8s per iteration
        while (i + 16 <= chunk_end) {
            int8x16_t v1 = vld1q_s8(&a[i]);
            int8x16_t v2 = vld1q_s8(&b[i]);

            // Compute dot products: a·b, a·a, b·b
            dot_acc = vdotq_s32(dot_acc, v1, v2);
            a_mag_acc = vdotq_s32(a_mag_acc, v1, v1);
            b_mag_acc = vdotq_s32(b_mag_acc, v2, v2);

            i += 16;
        }

        // Reduce accumulators
        dot += static_cast<std::int64_t>(vaddvq_s32(dot_acc));
        a_mag += static_cast<std::int64_t>(vaddvq_s32(a_mag_acc));
        b_mag += static_cast<std::int64_t>(vaddvq_s32(b_mag_acc));
        if (chunk_end == size) {
            break;
        }
    }

    // Handle remaining elements (scalar)
    while (i < size) {
        const std::int64_t ai = static_cast<std::int64_t>(a[i]);
        const std::int64_t bi = static_cast<std::int64_t>(b[i]);
        dot += ai * bi;
        a_mag += ai * ai;
        b_mag += bi * bi;
        ++i;
    }

    // Compute cosine distance
    float denom = std::sqrt(static_cast<float>(a_mag)) * std::sqrt(static_cast<float>(b_mag));
    if (denom < 1e-8f) {
        return 1.0f; // Avoid division by zero
    }
    return 1.0f - std::clamp(static_cast<float>(dot) / denom, -1.0f, 1.0f);
}
/// NEON-optimized inner product distance for int8 vectors using DotProd instruction
/// Reuses the fast dot product path and converts to distance.
inline float inner_product_int8_neon_dotprod(std::span<const std::int8_t> a,
                                             std::span<const std::int8_t> b) {
    return 1.0f - static_cast<float>(dot_product_int8_neon_dotprod(a, b));
}
#endif // __ARM_FEATURE_DOTPROD || SQLITE_VEC_ENABLE_DOTPROD

} // namespace sqlite_vec_cpp::distances::simd

#endif // SQLITE_VEC_ENABLE_NEON
