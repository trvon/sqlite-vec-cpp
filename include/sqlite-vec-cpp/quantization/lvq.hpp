#pragma once

/// Locally-adaptive Vector Quantization (LVQ)
///
/// Per-vector scalar quantization with per-vector scale and offset.
/// Based on "Similarity search in the blink of an eye with compressed indices"
/// (Aguerrebere et al., 2023).
///
/// Key insight: global quantization (one scale for all vectors) introduces large
/// errors. LVQ stores per-vector min/max and quantizes each vector independently,
/// yielding much better accuracy at the same compression ratio.
///
/// Supports LVQ-8 (8-bit, 4x compression) and LVQ-4 (4-bit, 8x compression).
/// Distance estimation is performed directly on quantized values with a fused
/// scale correction, avoiding decompression overhead.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#ifdef SQLITE_VEC_ENABLE_NEON
#include <arm_neon.h>
#endif

#ifdef SQLITE_VEC_ENABLE_AVX
#include <immintrin.h>
namespace sqlite_vec_cpp::quantization::detail {
/// FMA-safe fused multiply-add: uses hardware FMA when available, otherwise mul+add.
inline __m256 lvq_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#ifdef SQLITE_VEC_ENABLE_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

/// FMA-safe fused negative multiply-add: c - a * b.
inline __m256 lvq_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
#ifdef SQLITE_VEC_ENABLE_FMA
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}
} // namespace sqlite_vec_cpp::quantization::detail
#endif

namespace sqlite_vec_cpp::quantization {

/// Quantized vector with per-vector scale and offset
/// Stores: quantized_values[], scale, offset
/// Reconstruction: original[i] ~= quantized[i] * scale + offset
template <typename CodeT> struct LVQCode {
    std::vector<CodeT> codes; ///< Quantized values
    float scale;              ///< Per-vector scale factor
    float offset;             ///< Per-vector offset (min value)

    /// Number of dimensions
    [[nodiscard]] size_t dimensions() const { return codes.size(); }
};

/// LVQ-8: 8-bit quantization (4x compression vs FP32)
/// Each dimension mapped to [0, 255] based on per-vector min/max
struct LVQ8 {
    using code_type = uint8_t;
    static constexpr size_t bits = 8;
    static constexpr float max_code = 255.0f;

    /// Quantize a float vector to 8-bit codes with per-vector scaling
    static LVQCode<uint8_t> encode(std::span<const float> vec) {
        assert(!vec.empty());

        LVQCode<uint8_t> result;
        result.codes.assign(vec.size(), 0);
        result.scale = 0.0f;
        result.offset = 0.0f;
        if (vec.empty()) {
            return result;
        }

        bool has_finite = false;
        float vmin = 0.0f;
        float vmax = 0.0f;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (!std::isfinite(vec[i])) {
                continue;
            }
            if (!has_finite) {
                vmin = vec[i];
                vmax = vec[i];
                has_finite = true;
            } else {
                vmin = std::min(vmin, vec[i]);
                vmax = std::max(vmax, vec[i]);
            }
        }

        if (!has_finite) {
            return result;
        }

        // Compute range in double to avoid float overflow when vmax - vmin > FLT_MAX
        const double range = static_cast<double>(vmax) - static_cast<double>(vmin);
        const double scale_d =
            (std::isfinite(range) && range > 0.0) ? (range / static_cast<double>(max_code)) : 0.0;
        const double inv_scale_d =
            (std::isfinite(range) && range > 0.0) ? (static_cast<double>(max_code) / range) : 0.0;

        result.scale = static_cast<float>(scale_d);
        result.offset = vmin;

        for (size_t i = 0; i < vec.size(); ++i) {
            const float v = vec[i];
            if (!std::isfinite(v)) {
                result.codes[i] =
                    (std::isinf(v) && v > 0.0f) ? static_cast<uint8_t>(max_code) : uint8_t{0};
                continue;
            }
            double normalized =
                (static_cast<double>(v) - static_cast<double>(vmin)) * inv_scale_d;
            if (!std::isfinite(normalized)) {
                normalized = 0.0;
            }
            result.codes[i] = static_cast<uint8_t>(
                std::clamp(std::round(normalized), 0.0, static_cast<double>(max_code)));
        }

        return result;
    }

    /// Decode quantized vector back to float (for verification)
    static std::vector<float> decode(const LVQCode<uint8_t>& code) {
        std::vector<float> result(code.codes.size());
        for (size_t i = 0; i < code.codes.size(); ++i) {
            result[i] = static_cast<float>(code.codes[i]) * code.scale + code.offset;
        }
        return result;
    }

    /// Quantize a float vector after subtracting a dataset centroid (mean-centered LVQ)
    static LVQCode<uint8_t> encode_centered(std::span<const float> vec,
                                            std::span<const float> centroid) {
        assert(vec.size() == centroid.size());
        alignas(32) float stack_buf[1536];
        std::vector<float> heap_buf;
        float* residual = stack_buf;
        if (vec.size() > 1536) {
            heap_buf.resize(vec.size());
            residual = heap_buf.data();
        }
        for (size_t i = 0; i < vec.size(); ++i) {
            residual[i] = vec[i] - centroid[i];
        }
        return encode(std::span<const float>(residual, vec.size()));
    }

    /// Decode a mean-centered quantized vector back to original space
    static std::vector<float> decode_centered(const LVQCode<uint8_t>& code,
                                              std::span<const float> centroid) {
        assert(code.codes.size() == centroid.size());
        std::vector<float> result(code.codes.size());
        for (size_t i = 0; i < code.codes.size(); ++i) {
            result[i] = static_cast<float>(code.codes[i]) * code.scale + code.offset + centroid[i];
        }
        return result;
    }

    /// Estimate L2 distance between a float query and a quantized vector.
    ///
    /// Uses the fused identity:
    ///   ||q - x||^2 = sum(((q[i] - offset) - c[i] * scale)^2)
    ///
    /// Avoids 1/scale division so tiny scales (e.g., near-constant vectors) never
    /// overflow intermediate values.
    static float l2_distance(std::span<const float> query, const LVQCode<uint8_t>& code) {
        assert(query.size() == code.codes.size());

        const float scale = code.scale;
        const float offset = code.offset;
        if (!std::isfinite(scale) || !std::isfinite(offset)) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        const size_t dim = query.size();
        float sum_sq = 0.0f;

#ifdef SQLITE_VEC_ENABLE_NEON
        if (dim >= 16) {
            sum_sq = l2_distance_neon(query, code, scale, offset);
        } else
#endif
#ifdef SQLITE_VEC_ENABLE_AVX
            if (dim >= 16) {
            sum_sq = l2_distance_avx(query, code, scale, offset);
        } else
#endif
        {
            sum_sq = l2_distance_scalar(query, code, scale, offset);
        }

        return std::sqrt(std::max(0.0f, sum_sq));
    }

    /// Estimate inner product between float query and quantized vector
    /// ip(q, x) ~= scale * sum(q[i] * c[i]) + offset * sum(q[i])
    static float inner_product_distance(std::span<const float> query,
                                        const LVQCode<uint8_t>& code) {
        assert(query.size() == code.codes.size());

        float dot_qc = 0.0f;
        float sum_q = 0.0f;
        for (size_t i = 0; i < query.size(); ++i) {
            dot_qc += query[i] * static_cast<float>(code.codes[i]);
            sum_q += query[i];
        }

        return 1.0f - (code.scale * dot_qc + code.offset * sum_q);
    }

private:
    /// Scalar fallback for fused L2 distance computation: ((q - offset) - c * scale)^2
    static float l2_distance_scalar(std::span<const float> query, const LVQCode<uint8_t>& code,
                                    float scale, float offset) {
        float sum = 0.0f;
        for (size_t i = 0; i < query.size(); ++i) {
            float diff = (query[i] - offset) - static_cast<float>(code.codes[i]) * scale;
            sum += diff * diff;
        }
        return sum;
    }

#ifdef SQLITE_VEC_ENABLE_NEON
    /// NEON-optimized fused L2 distance: ((q - offset) - c * scale)^2
    static float l2_distance_neon(std::span<const float> query, const LVQCode<uint8_t>& code,
                                  float scale, float offset) {
        const size_t dim = query.size();
        const size_t end16 = (dim / 16) * 16;

        float32x4_t voffset = vdupq_n_f32(offset);
        float32x4_t vscale = vdupq_n_f32(scale);
        float32x4_t sum0 = vdupq_n_f32(0.0f);
        float32x4_t sum1 = vdupq_n_f32(0.0f);
        float32x4_t sum2 = vdupq_n_f32(0.0f);
        float32x4_t sum3 = vdupq_n_f32(0.0f);

        size_t i = 0;
        while (i < end16) {
            uint8x16_t codes_u8 = vld1q_u8(&code.codes[i]);

            uint16x8_t lo16 = vmovl_u8(vget_low_u8(codes_u8));
            uint16x8_t hi16 = vmovl_u8(vget_high_u8(codes_u8));

            float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
            float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
            float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
            float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));

            float32x4_t q0 = vsubq_f32(vld1q_f32(&query[i]), voffset);
            float32x4_t q1 = vsubq_f32(vld1q_f32(&query[i + 4]), voffset);
            float32x4_t q2 = vsubq_f32(vld1q_f32(&query[i + 8]), voffset);
            float32x4_t q3 = vsubq_f32(vld1q_f32(&query[i + 12]), voffset);

            float32x4_t d0 = vfmsq_f32(q0, c0, vscale);
            float32x4_t d1 = vfmsq_f32(q1, c1, vscale);
            float32x4_t d2 = vfmsq_f32(q2, c2, vscale);
            float32x4_t d3 = vfmsq_f32(q3, c3, vscale);

            sum0 = vfmaq_f32(sum0, d0, d0);
            sum1 = vfmaq_f32(sum1, d1, d1);
            sum2 = vfmaq_f32(sum2, d2, d2);
            sum3 = vfmaq_f32(sum3, d3, d3);

            i += 16;
        }

        float32x4_t total = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
        float sum = vaddvq_f32(total);

        while (i < dim) {
            float diff = (query[i] - offset) - static_cast<float>(code.codes[i]) * scale;
            sum += diff * diff;
            ++i;
        }

        return sum;
    }
#endif

#ifdef SQLITE_VEC_ENABLE_AVX
    /// AVX-optimized fused L2 distance: ((q - offset) - c * scale)^2
    static float l2_distance_avx(std::span<const float> query, const LVQCode<uint8_t>& code,
                                 float scale, float offset) {
        const size_t dim = query.size();
        const size_t end16 = (dim / 16) * 16;

        __m256 voffset = _mm256_set1_ps(offset);
        __m256 vscale = _mm256_set1_ps(scale);
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();

        size_t i = 0;
        while (i < end16) {
            __m128i codes8_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&code.codes[i]));
            __m256i codes32_lo = _mm256_cvtepu8_epi32(codes8_lo);
            __m256 cf_lo = _mm256_cvtepi32_ps(codes32_lo);

            __m256 q_lo = _mm256_sub_ps(_mm256_loadu_ps(&query[i]), voffset);
            __m256 d_lo = detail::lvq_fnmadd_ps(cf_lo, vscale, q_lo);
            sum0 = detail::lvq_fmadd_ps(d_lo, d_lo, sum0);

            __m128i codes8_hi =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&code.codes[i + 8]));
            __m256i codes32_hi = _mm256_cvtepu8_epi32(codes8_hi);
            __m256 cf_hi = _mm256_cvtepi32_ps(codes32_hi);

            __m256 q_hi = _mm256_sub_ps(_mm256_loadu_ps(&query[i + 8]), voffset);
            __m256 d_hi = detail::lvq_fnmadd_ps(cf_hi, vscale, q_hi);
            sum1 = detail::lvq_fmadd_ps(d_hi, d_hi, sum1);

            i += 16;
        }

        __m256 total = _mm256_add_ps(sum0, sum1);
        __m128 hi128 = _mm256_extractf128_ps(total, 1);
        __m128 lo128 = _mm256_castps256_ps128(total);
        __m128 sum128 = _mm_add_ps(lo128, hi128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        float sum = _mm_cvtss_f32(sum128);

        while (i < dim) {
            float diff = (query[i] - offset) - static_cast<float>(code.codes[i]) * scale;
            sum += diff * diff;
            ++i;
        }

        return sum;
    }
#endif
};

/// LVQ-4: 4-bit quantization (8x compression vs FP32)
/// Each dimension mapped to [0, 15]. Two dimensions packed into one byte.
struct LVQ4 {
    using code_type = uint8_t; // Two 4-bit codes packed per byte
    static constexpr size_t bits = 4;
    static constexpr float max_code = 15.0f;

    /// Quantize a float vector to 4-bit codes with per-vector scaling
    /// Codes are packed: byte[i] = (code[2i+1] << 4) | code[2i]
    static LVQCode<uint8_t> encode(std::span<const float> vec) {
        assert(!vec.empty());

        const size_t packed_size = (vec.size() + 1) / 2;
        LVQCode<uint8_t> result;
        result.codes.assign(packed_size, 0);
        result.scale = 0.0f;
        result.offset = 0.0f;
        if (vec.empty()) {
            return result;
        }

        bool has_finite = false;
        float vmin = 0.0f;
        float vmax = 0.0f;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (!std::isfinite(vec[i])) {
                continue;
            }
            if (!has_finite) {
                vmin = vec[i];
                vmax = vec[i];
                has_finite = true;
            } else {
                vmin = std::min(vmin, vec[i]);
                vmax = std::max(vmax, vec[i]);
            }
        }

        if (!has_finite) {
            return result;
        }

        const double range = static_cast<double>(vmax) - static_cast<double>(vmin);
        const double scale_d =
            (std::isfinite(range) && range > 0.0) ? (range / static_cast<double>(max_code)) : 0.0;
        const double inv_scale_d =
            (std::isfinite(range) && range > 0.0) ? (static_cast<double>(max_code) / range) : 0.0;

        result.scale = static_cast<float>(scale_d);
        result.offset = vmin;

        for (size_t i = 0; i < vec.size(); ++i) {
            uint8_t code = 0;
            const float v = vec[i];
            if (!std::isfinite(v)) {
                code = (std::isinf(v) && v > 0.0f) ? static_cast<uint8_t>(max_code) : uint8_t{0};
            } else {
                double normalized =
                    (static_cast<double>(v) - static_cast<double>(vmin)) * inv_scale_d;
                if (!std::isfinite(normalized)) {
                    normalized = 0.0;
                }
                code = static_cast<uint8_t>(
                    std::clamp(std::round(normalized), 0.0, static_cast<double>(max_code)));
            }
            if (i % 2 == 0) {
                result.codes[i / 2] = code;
            } else {
                result.codes[i / 2] |= static_cast<uint8_t>(code << 4);
            }
        }

        return result;
    }

    /// Decode 4-bit packed codes back to float
    static std::vector<float> decode(const LVQCode<uint8_t>& code, size_t original_dim) {
        std::vector<float> result(original_dim);
        for (size_t i = 0; i < original_dim; ++i) {
            uint8_t c;
            if (i % 2 == 0) {
                c = code.codes[i / 2] & 0x0F;
            } else {
                c = (code.codes[i / 2] >> 4) & 0x0F;
            }
            result[i] = static_cast<float>(c) * code.scale + code.offset;
        }
        return result;
    }

    /// Quantize a float vector to 4-bit codes after subtracting a dataset centroid
    static LVQCode<uint8_t> encode_centered(std::span<const float> vec,
                                            std::span<const float> centroid) {
        assert(vec.size() == centroid.size());
        alignas(32) float stack_buf[1536];
        std::vector<float> heap_buf;
        float* residual = stack_buf;
        if (vec.size() > 1536) {
            heap_buf.resize(vec.size());
            residual = heap_buf.data();
        }
        for (size_t i = 0; i < vec.size(); ++i) {
            residual[i] = vec[i] - centroid[i];
        }
        return encode(std::span<const float>(residual, vec.size()));
    }

    /// Decode a mean-centered 4-bit quantized vector back to original space
    static std::vector<float> decode_centered(const LVQCode<uint8_t>& code, size_t original_dim,
                                              std::span<const float> centroid) {
        assert(original_dim == centroid.size());
        std::vector<float> result(original_dim);
        for (size_t i = 0; i < original_dim; ++i) {
            uint8_t c =
                (i % 2 == 0) ? (code.codes[i / 2] & 0x0F) : ((code.codes[i / 2] >> 4) & 0x0F);
            result[i] = static_cast<float>(c) * code.scale + code.offset + centroid[i];
        }
        return result;
    }

    /// Estimate L2 distance between float query and 4-bit quantized vector
    /// Uses fused ((q - offset) - c * scale)^2 to avoid 1/scale overflow on tiny scales.
    static float l2_distance(std::span<const float> query, const LVQCode<uint8_t>& code,
                             size_t original_dim) {
        assert(query.size() == original_dim);

        const float scale = code.scale;
        const float offset = code.offset;
        if (!std::isfinite(scale) || !std::isfinite(offset)) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        float sum_sq = 0.0f;

#ifdef SQLITE_VEC_ENABLE_NEON
        if (original_dim >= 32) {
            sum_sq = l2_distance_neon(query.data(), code.codes.data(), original_dim, scale, offset);
        } else
#endif
#ifdef SQLITE_VEC_ENABLE_AVX2
        if (original_dim >= 32) {
            sum_sq = l2_distance_avx2(query.data(), code.codes.data(), original_dim, scale, offset);
        } else
#endif
        {
            sum_sq =
                l2_distance_scalar(query.data(), code.codes.data(), original_dim, scale, offset);
        }

        return std::sqrt(std::max(0.0f, sum_sq));
    }

private:
    static float l2_distance_scalar(const float* query, const uint8_t* codes, size_t dim,
                                    float scale, float offset) {
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            uint8_t c = (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
            float diff = (query[i] - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
        }
        return sum;
    }

#ifdef SQLITE_VEC_ENABLE_NEON
    /// NEON fused LVQ-4 L2 distance: process 32 dims (16 packed bytes) per iteration
    static float l2_distance_neon(const float* query, const uint8_t* codes, size_t dim,
                                  float scale, float offset) {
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
            uint8_t c = (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
            float diff = (query[i] - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
            ++i;
        }

        return sum;
    }
#endif

#ifdef SQLITE_VEC_ENABLE_AVX2
    /// AVX2 fused LVQ-4 L2 distance: process 32 dims (16 packed bytes) per iteration
    static float l2_distance_avx2(const float* query, const uint8_t* codes, size_t dim,
                                  float scale, float offset) {
        const size_t end32 = (dim / 32) * 32;

        __m256 voffset = _mm256_set1_ps(offset);
        __m256 vscale = _mm256_set1_ps(scale);
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();

        __m128i mask_lo = _mm_set1_epi8(0x0F);

        size_t i = 0;
        while (i < end32) {
            __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i / 2));

            __m128i lo_nibbles = _mm_and_si128(packed, mask_lo);
            __m128i hi_nibbles = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

            __m128i unpacked_0_15 = _mm_unpacklo_epi8(lo_nibbles, hi_nibbles);
            __m128i unpacked_16_31 = _mm_unpackhi_epi8(lo_nibbles, hi_nibbles);

            __m256i codes32_a = _mm256_cvtepu8_epi32(unpacked_0_15);
            __m256 cf_a = _mm256_cvtepi32_ps(codes32_a);
            __m256 q_a = _mm256_sub_ps(_mm256_loadu_ps(query + i), voffset);
            __m256 d_a = detail::lvq_fnmadd_ps(cf_a, vscale, q_a);
            sum0 = detail::lvq_fmadd_ps(d_a, d_a, sum0);

            __m128i upper_0_15 = _mm_srli_si128(unpacked_0_15, 8);
            __m256i codes32_b = _mm256_cvtepu8_epi32(upper_0_15);
            __m256 cf_b = _mm256_cvtepi32_ps(codes32_b);
            __m256 q_b = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), voffset);
            __m256 d_b = detail::lvq_fnmadd_ps(cf_b, vscale, q_b);
            sum1 = detail::lvq_fmadd_ps(d_b, d_b, sum1);

            __m256i codes32_c = _mm256_cvtepu8_epi32(unpacked_16_31);
            __m256 cf_c = _mm256_cvtepi32_ps(codes32_c);
            __m256 q_c = _mm256_sub_ps(_mm256_loadu_ps(query + i + 16), voffset);
            __m256 d_c = detail::lvq_fnmadd_ps(cf_c, vscale, q_c);
            sum0 = detail::lvq_fmadd_ps(d_c, d_c, sum0);

            __m128i upper_16_31 = _mm_srli_si128(unpacked_16_31, 8);
            __m256i codes32_d = _mm256_cvtepu8_epi32(upper_16_31);
            __m256 cf_d = _mm256_cvtepi32_ps(codes32_d);
            __m256 q_d = _mm256_sub_ps(_mm256_loadu_ps(query + i + 24), voffset);
            __m256 d_d = detail::lvq_fnmadd_ps(cf_d, vscale, q_d);
            sum1 = detail::lvq_fmadd_ps(d_d, d_d, sum1);

            i += 32;
        }

        __m256 total = _mm256_add_ps(sum0, sum1);
        __m128 hi128 = _mm256_extractf128_ps(total, 1);
        __m128 lo128 = _mm256_castps256_ps128(total);
        __m128 sum128 = _mm_add_ps(lo128, hi128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        float sum = _mm_cvtss_f32(sum128);

        while (i < dim) {
            uint8_t c = (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
            float diff = (query[i] - offset) - static_cast<float>(c) * scale;
            sum += diff * diff;
            ++i;
        }

        return sum;
    }
#endif
};

/// Batch quantizer: quantizes a collection of vectors
struct LVQBatchEncoder {
    /// Quantize all vectors in a corpus to LVQ-8
    static std::vector<LVQCode<uint8_t>>
    encode_all_lvq8(std::span<const std::span<const float>> vectors) {
        std::vector<LVQCode<uint8_t>> result;
        result.reserve(vectors.size());
        for (const auto& vec : vectors) {
            result.push_back(LVQ8::encode(vec));
        }
        return result;
    }

    /// Quantize all vectors in a corpus to LVQ-4
    static std::vector<LVQCode<uint8_t>>
    encode_all_lvq4(std::span<const std::span<const float>> vectors) {
        std::vector<LVQCode<uint8_t>> result;
        result.reserve(vectors.size());
        for (const auto& vec : vectors) {
            result.push_back(LVQ4::encode(vec));
        }
        return result;
    }
};

} // namespace sqlite_vec_cpp::quantization
