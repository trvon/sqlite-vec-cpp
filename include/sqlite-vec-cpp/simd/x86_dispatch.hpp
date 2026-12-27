#pragma once

// Runtime-dispatched AVX2+FMA float kernels for portable x86-64 builds.
//
// SQLITE_VEC_ENABLE_AVX compiles AVX kernels into every including TU, which
// requires building the whole consumer for an AVX-capable CPU. Distributed
// binaries instead target baseline x86-64 and previously fell back to scalar
// loops. These kernels carry their own target attribute, so they compile in a
// baseline TU and are only called after a one-time CPUID check confirms
// AVX2 and FMA. Define SQLITE_VEC_DISABLE_X86_DISPATCH to opt out.

#include <cstddef>
#include <cstdint>

#ifdef SQLITE_VEC_ENABLE_NEON
#include "neon.hpp"
#endif

#if defined(SQLITE_VEC_ENABLE_AVX) || defined(SQLITE_VEC_ENABLE_AVX2)
#include "avx.hpp"
#endif

#if !defined(SQLITE_VEC_ENABLE_AVX) && !defined(SQLITE_VEC_DISABLE_X86_DISPATCH) &&                \
    (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) &&           \
    (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define SQLITE_VEC_X86_RUNTIME_DISPATCH 1

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SQLITE_VEC_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER)
#define SQLITE_VEC_TARGET_AVX2_FMA __declspec(noinline)
#else
#define SQLITE_VEC_TARGET_AVX2_FMA
#endif

namespace sqlite_vec_cpp::distances::x86 {

inline bool cpu_has_avx2_fma() noexcept {
    static const bool supported = [] {
#if defined(_MSC_VER)
        int cpu_info[4] = {0, 0, 0, 0};
        __cpuid(cpu_info, 0);
        if (cpu_info[0] < 7) {
            return false;
        }
        __cpuidex(cpu_info, 1, 0);
        const bool has_osxsve = (cpu_info[2] & (1 << 27)) != 0;
        const bool has_avx = (cpu_info[2] & (1 << 28)) != 0;
        const bool has_fma = (cpu_info[2] & (1 << 12)) != 0;
        if (!has_osxsve || !has_avx || !has_fma) {
            return false;
        }
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ULL) != 0x6ULL) {
            return false;
        }
        __cpuidex(cpu_info, 7, 0);
        return (cpu_info[1] & (1 << 5)) != 0;
#else
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    }();
    return supported;
}

SQLITE_VEC_TARGET_AVX2_FMA inline std::int32_t hsum256_i32(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    __m128i shuf = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    s = _mm_add_epi32(s, shuf);
    shuf = _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1));
    s = _mm_add_epi32(s, shuf);
    return _mm_cvtsi128_si32(s);
}

SQLITE_VEC_TARGET_AVX2_FMA inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// Four independent accumulators keep the FMA pipes busy; the tail is scalar.
SQLITE_VEC_TARGET_AVX2_FMA inline float dot_avx2(const float* a, const float* b,
                                                 std::size_t n) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i)
        sum += a[i] * b[i];
    return sum;
}

SQLITE_VEC_TARGET_AVX2_FMA inline float l2_squared_avx2(const float* a, const float* b,
                                                        std::size_t n) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    float sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

// Accumulates dot(a,b), |a|^2 and |b|^2 in one pass for cosine distance.
SQLITE_VEC_TARGET_AVX2_FMA inline void cosine_terms_avx2(const float* a, const float* b,
                                                         std::size_t n, float& dot, float& aa,
                                                         float& bb) noexcept {
    __m256 sd0 = _mm256_setzero_ps();
    __m256 sd1 = _mm256_setzero_ps();
    __m256 sa0 = _mm256_setzero_ps();
    __m256 sa1 = _mm256_setzero_ps();
    __m256 sb0 = _mm256_setzero_ps();
    __m256 sb1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a0 = _mm256_loadu_ps(a + i);
        const __m256 b0 = _mm256_loadu_ps(b + i);
        const __m256 a1 = _mm256_loadu_ps(a + i + 8);
        const __m256 b1 = _mm256_loadu_ps(b + i + 8);
        sd0 = _mm256_fmadd_ps(a0, b0, sd0);
        sd1 = _mm256_fmadd_ps(a1, b1, sd1);
        sa0 = _mm256_fmadd_ps(a0, a0, sa0);
        sa1 = _mm256_fmadd_ps(a1, a1, sa1);
        sb0 = _mm256_fmadd_ps(b0, b0, sb0);
        sb1 = _mm256_fmadd_ps(b1, b1, sb1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 a0 = _mm256_loadu_ps(a + i);
        const __m256 b0 = _mm256_loadu_ps(b + i);
        sd0 = _mm256_fmadd_ps(a0, b0, sd0);
        sa0 = _mm256_fmadd_ps(a0, a0, sa0);
        sb0 = _mm256_fmadd_ps(b0, b0, sb0);
    }
    dot = hsum256(_mm256_add_ps(sd0, sd1));
    aa = hsum256(_mm256_add_ps(sa0, sa1));
    bb = hsum256(_mm256_add_ps(sb0, sb1));
    for (; i < n; ++i) {
        dot += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
}

// LVQ-8 squared L2 distance in quantized space: sum_i ((query[i] - offset) * inv_scale - codes[i])^2
SQLITE_VEC_TARGET_AVX2_FMA inline float lvq8_l2_sq_avx2(const float* query,
                                                        const std::uint8_t* codes, std::size_t dim,
                                                        float inv_scale, float offset) noexcept {
    const __m256 voffset = _mm256_set1_ps(offset);
    const __m256 vinv_scale = _mm256_set1_ps(inv_scale);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m128i bytes0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
        const __m128i bytes1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i + 8));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes0));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes1));

        const __m256 q0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(query + i), voffset),
                                        vinv_scale);
        const __m256 q1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(query + i + 8), voffset),
                                        vinv_scale);

        const __m256 d0 = _mm256_sub_ps(q0, c0);
        const __m256 d1 = _mm256_sub_ps(q1, c1);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }
    for (; i + 8 <= dim; i += 8) {
        const __m128i bytes0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes0));
        const __m256 q0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(query + i), voffset),
                                        vinv_scale);
        const __m256 d0 = _mm256_sub_ps(q0, c0);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
    }

    float sum = hsum256(_mm256_add_ps(sum0, sum1));
    for (; i < dim; ++i) {
        const float q_normalized = (query[i] - offset) * inv_scale;
        const float diff = q_normalized - static_cast<float>(codes[i]);
        sum += diff * diff;
    }
    return sum;
}

// LVQ-4 squared L2 distance in quantized space (2 nibbles packed per byte)
SQLITE_VEC_TARGET_AVX2_FMA inline float lvq4_l2_sq_avx2(const float* query,
                                                        const std::uint8_t* codes, std::size_t dim,
                                                        float inv_scale, float offset) noexcept {
    const __m256 voffset = _mm256_set1_ps(offset);
    const __m256 vinv_scale = _mm256_set1_ps(inv_scale);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i / 2));
        const __m128i lo = _mm_and_si128(packed, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
        const __m128i unpacked = _mm_unpacklo_epi8(lo, hi);

        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(unpacked));
        const __m256 c1 =
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(unpacked, 8)));

        const __m256 q0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(query + i), voffset),
                                        vinv_scale);
        const __m256 q1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(query + i + 8), voffset),
                                        vinv_scale);

        const __m256 d0 = _mm256_sub_ps(q0, c0);
        const __m256 d1 = _mm256_sub_ps(q1, c1);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }

    float sum = hsum256(_mm256_add_ps(sum0, sum1));
    for (; i < dim; ++i) {
        const std::uint8_t c =
            (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
        const float q_normalized = (query[i] - offset) * inv_scale;
        const float diff = q_normalized - static_cast<float>(c);
        sum += diff * diff;
    }
    return sum;
}

// Fused LVQ-8 squared L2 distance: sum_i ((query[i] - offset) - codes[i] * scale)^2
// Uses 3 FP ops per vector (sub, fnmadd, fmadd) instead of 4 and avoids inv_scale division.
SQLITE_VEC_TARGET_AVX2_FMA inline float lvq8_l2_sq_fused_avx2(const float* query,
                                                              const std::uint8_t* codes,
                                                              std::size_t dim, float scale,
                                                              float offset) noexcept {
    const __m256 voffset = _mm256_set1_ps(offset);
    const __m256 vscale = _mm256_set1_ps(scale);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m128i bytes0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
        const __m128i bytes1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i + 8));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes0));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes1));

        const __m256 q0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), voffset);
        const __m256 q1 = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), voffset);

        const __m256 d0 = _mm256_fnmadd_ps(c0, vscale, q0);
        const __m256 d1 = _mm256_fnmadd_ps(c1, vscale, q1);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }
    for (; i + 8 <= dim; i += 8) {
        const __m128i bytes0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes0));
        const __m256 q0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), voffset);
        const __m256 d0 = _mm256_fnmadd_ps(c0, vscale, q0);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
    }

    float sum = hsum256(_mm256_add_ps(sum0, sum1));
    for (; i < dim; ++i) {
        const float diff = (query[i] - offset) - static_cast<float>(codes[i]) * scale;
        sum += diff * diff;
    }
    return sum;
}

// Fused LVQ-4 squared L2 distance: sum_i ((query[i] - offset) - c[i] * scale)^2
SQLITE_VEC_TARGET_AVX2_FMA inline float lvq4_l2_sq_fused_avx2(const float* query,
                                                              const std::uint8_t* codes,
                                                              std::size_t dim, float scale,
                                                              float offset) noexcept {
    const __m256 voffset = _mm256_set1_ps(offset);
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    std::size_t i = 0;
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

        const __m256 d0 = _mm256_fnmadd_ps(c0, vscale, q0);
        const __m256 d1 = _mm256_fnmadd_ps(c1, vscale, q1);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }

    float sum = hsum256(_mm256_add_ps(sum0, sum1));
    for (; i < dim; ++i) {
        const std::uint8_t c =
            (i % 2 == 0) ? (codes[i / 2] & 0x0F) : ((codes[i / 2] >> 4) & 0x0F);
        const float diff = (query[i] - offset) - static_cast<float>(c) * scale;
        sum += diff * diff;
    }
    return sum;
}

// 4-vector L2 squared distance for float vectors (loads q once per 8 floats)
SQLITE_VEC_TARGET_AVX2_FMA inline void l2_squared_4x_float_avx2(
    const float* q, const float* d0, const float* d1, const float* d2, const float* d3,
    std::size_t dim, float out[4]) noexcept {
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
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
        sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
    }

    float s0 = hsum256(sum0);
    float s1 = hsum256(sum1);
    float s2 = hsum256(sum2);
    float s3 = hsum256(sum3);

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

// 4-vector inner product distance (1 - dot) for float vectors
SQLITE_VEC_TARGET_AVX2_FMA inline void inner_product_4x_float_avx2(
    const float* q, const float* d0, const float* d1, const float* d2, const float* d3,
    std::size_t dim, float out[4]) noexcept {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        const __m256 q1 = _mm256_loadu_ps(q + i + 8);
        c00 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d0 + i), c00);
        c01 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(d0 + i + 8), c01);
        c10 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d1 + i), c10);
        c11 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(d1 + i + 8), c11);
        c20 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d2 + i), c20);
        c21 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(d2 + i + 8), c21);
        c30 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d3 + i), c30);
        c31 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(d3 + i + 8), c31);
    }
    if (i + 8 <= dim) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        c00 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d0 + i), c00);
        c10 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d1 + i), c10);
        c20 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d2 + i), c20);
        c30 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(d3 + i), c30);
        i += 8;
    }

    float s0 = hsum256(_mm256_add_ps(c00, c01));
    float s1 = hsum256(_mm256_add_ps(c10, c11));
    float s2 = hsum256(_mm256_add_ps(c20, c21));
    float s3 = hsum256(_mm256_add_ps(c30, c31));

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

// Exact int8 dot product using unaligned loads and signed-safe int16 widening + madd_epi16
SQLITE_VEC_TARGET_AVX2_FMA inline std::int64_t dot_i8_avx2(const std::int8_t* a,
                                                           const std::int8_t* b,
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
        sum += static_cast<std::int64_t>(hsum256_i32(_mm256_add_epi32(acc0, acc1)));
        if (chunk_end == n) {
            break;
        }
    }
    for (; i < n; ++i) {
        sum += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
    }
    return sum;
}

// 4-vector exact int8 dot product
SQLITE_VEC_TARGET_AVX2_FMA inline void dot4_i8_avx2(const std::int8_t* q, const std::int8_t* d0,
                                                    const std::int8_t* d1, const std::int8_t* d2,
                                                    const std::int8_t* d3, std::size_t n,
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
        s0 += static_cast<std::int64_t>(hsum256_i32(acc0));
        s1 += static_cast<std::int64_t>(hsum256_i32(acc1));
        s2 += static_cast<std::int64_t>(hsum256_i32(acc2));
        s3 += static_cast<std::int64_t>(hsum256_i32(acc3));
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

// L2 squared distance for int8 vectors
SQLITE_VEC_TARGET_AVX2_FMA inline float l2_squared_int8_avx2(const std::int8_t* a,
                                                             const std::int8_t* b,
                                                             std::size_t n) noexcept {
    constexpr std::size_t kChunk = 16384; // 16384 * 255^2 = 1.065e9 < INT32_MAX
    std::int64_t sum = 0;
    std::size_t i = 0;
    while (i < n) {
        const std::size_t chunk_end = (n - i < kChunk) ? n : (i + kChunk);
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();
        for (; i + 32 <= chunk_end; i += 32) {
            const __m256i a0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
            const __m256i b0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            const __m256i d0 = _mm256_sub_epi16(a0, b0);
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(d0, d0));

            const __m256i a1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16)));
            const __m256i b1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
            const __m256i d1 = _mm256_sub_epi16(a1, b1);
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(d1, d1));
        }
        if (i + 16 <= chunk_end) {
            const __m256i a0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
            const __m256i b0 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            const __m256i d0 = _mm256_sub_epi16(a0, b0);
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(d0, d0));
            i += 16;
        }
        sum += static_cast<std::int64_t>(hsum256_i32(_mm256_add_epi32(sum0, sum1)));
        if (chunk_end == n) {
            break;
        }
    }
    for (; i < n; ++i) {
        const std::int32_t diff = static_cast<std::int32_t>(a[i]) - static_cast<std::int32_t>(b[i]);
        sum += static_cast<std::int64_t>(diff) * diff;
    }
    return static_cast<float>(sum);
}

// 4-vector L2 squared distance for int8 vectors
SQLITE_VEC_TARGET_AVX2_FMA inline void l2_squared_4x_int8_avx2(
    const std::int8_t* q, const std::int8_t* d0, const std::int8_t* d1, const std::int8_t* d2,
    const std::int8_t* d3, std::size_t dim, float out[4]) noexcept {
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

        s0 += static_cast<std::int64_t>(hsum256_i32(sum0));
        s1 += static_cast<std::int64_t>(hsum256_i32(sum1));
        s2 += static_cast<std::int64_t>(hsum256_i32(sum2));
        s3 += static_cast<std::int64_t>(hsum256_i32(sum3));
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

} // namespace sqlite_vec_cpp::distances::x86

#endif

// =============================================================================
// Cross-platform exact int8 dot product contracts (sqlite_vec_cpp::simd)
// =============================================================================
namespace sqlite_vec_cpp::simd {

inline std::int64_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0) {
        return 0;
    }
#ifdef SQLITE_VEC_ENABLE_NEON
    return distances::simd::dot_i8_neon(a, b, n);
#elif defined(SQLITE_VEC_ENABLE_AVX2)
    return distances::simd::dot_i8_avx2(a, b, n);
#else
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
    if (n >= 16 && distances::x86::cpu_has_avx2_fma()) {
        return distances::x86::dot_i8_avx2(a, b, n);
    }
#endif
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
    }
    return sum;
#endif
}

inline void dot4_i8(const std::int8_t* q, const std::int8_t* d0, const std::int8_t* d1,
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
#ifdef SQLITE_VEC_ENABLE_NEON
    distances::simd::dot4_i8_neon(q, d0, d1, d2, d3, n, out);
#elif defined(SQLITE_VEC_ENABLE_AVX2)
    distances::simd::dot4_i8_avx2(q, d0, d1, d2, d3, n, out);
#else
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
    if (n >= 16 && distances::x86::cpu_has_avx2_fma()) {
        distances::x86::dot4_i8_avx2(q, d0, d1, d2, d3, n, out);
        return;
    }
#endif
    std::int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (std::size_t i = 0; i < n; ++i) {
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
#endif
}

} // namespace sqlite_vec_cpp::simd
