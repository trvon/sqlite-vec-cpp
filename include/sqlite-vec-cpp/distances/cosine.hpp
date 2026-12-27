#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <span>
#include <type_traits>
#include "../concepts/distance_metric.hpp"
#include "../concepts/vector_element.hpp"

// Include SIMD implementations
#ifdef SQLITE_VEC_ENABLE_AVX
#include "../simd/avx.hpp"
#endif

#ifdef SQLITE_VEC_ENABLE_NEON
#include "../simd/neon.hpp"
#endif

#include "../simd/x86_dispatch.hpp"

namespace sqlite_vec_cpp::distances {

namespace detail {

inline float cosine_distance_float_rescaled(std::span<const float> a, std::span<const float> b) {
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

inline float finalize_cosine_distance(float dot, float a_mag, float b_mag) {
    const float denom = std::sqrt(a_mag) * std::sqrt(b_mag);
    if (denom < 1e-8f) {
        return 1.0f;
    }
    const float sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - sim;
}

} // namespace detail

/// Cosine distance = 1 - cosine_similarity
/// cosine_similarity = dot(a,b) / (||a|| * ||b||)
template <concepts::VectorElement T>
float cosine_distance_fallback(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size() && "Vector dimensions must match");

    float dot = 0.0f;
    float a_mag = 0.0f;
    float b_mag = 0.0f;

    for (std::size_t i = 0; i < a.size(); ++i) {
        const float a_val = static_cast<float>(a[i]);
        const float b_val = static_cast<float>(b[i]);
        dot += a_val * b_val;
        a_mag += a_val * a_val;
        b_mag += b_val * b_val;
    }

    if constexpr (std::is_same_v<T, float>) {
        if (!std::isfinite(dot) || !std::isfinite(a_mag) || !std::isfinite(b_mag) ||
            a_mag < 1e-30f || b_mag < 1e-30f) {
            return detail::cosine_distance_float_rescaled(a, b);
        }
    }

    return detail::finalize_cosine_distance(dot, a_mag, b_mag);
}

/// Specialized for floating-point (same as fallback, but explicit)
template <concepts::FloatingPointElement T>
float cosine_distance_float(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size());

    float dot = 0.0f;
    float a_mag = 0.0f;
    float b_mag = 0.0f;

    for (std::size_t i = 0; i < a.size(); ++i) {
        const float a_val = static_cast<float>(a[i]);
        const float b_val = static_cast<float>(b[i]);
        dot += a_val * b_val;
        a_mag += a_val * a_val;
        b_mag += b_val * b_val;
    }

    if constexpr (std::is_same_v<T, float>) {
        if (!std::isfinite(dot) || !std::isfinite(a_mag) || !std::isfinite(b_mag) ||
            a_mag < 1e-30f || b_mag < 1e-30f) {
            return detail::cosine_distance_float_rescaled(a, b);
        }
    }

    return detail::finalize_cosine_distance(dot, a_mag, b_mag);
}

/// Specialized for integer types
template <concepts::IntegerElement T>
float cosine_distance_int(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size());

    float dot = 0.0f;
    float a_mag = 0.0f;
    float b_mag = 0.0f;

    for (std::size_t i = 0; i < a.size(); ++i) {
        const float a_val = static_cast<float>(a[i]);
        const float b_val = static_cast<float>(b[i]);
        dot += a_val * b_val;
        a_mag += a_val * a_val;
        b_mag += b_val * b_val;
    }

    return detail::finalize_cosine_distance(dot, a_mag, b_mag);
}

// Forward declarations for SIMD implementations (if needed)
// Cosine is less commonly SIMD-optimized than L1/L2, but could be added

/// Main cosine distance function with SIMD dispatch
template <concepts::VectorElement T>
float cosine_distance(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size() && "Vector dimensions must match");

    // SIMD optimizations for float type
    if constexpr (std::is_same_v<T, float>) {
#ifdef SQLITE_VEC_ENABLE_AVX
        // AVX: require minimum 8 elements for worthwhile SIMD
        if (a.size() >= 8) {
            return simd::cosine_distance_float_avx(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_NEON
        // NEON: require minimum 16 elements for efficient unrolled loop
        if (a.size() >= 16) {
            return simd::cosine_distance_float_neon(a, b);
        }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
        if (a.size() >= 8 && x86::cpu_has_avx2_fma()) {
            float dot = 0.0f;
            float a_mag = 0.0f;
            float b_mag = 0.0f;
            x86::cosine_terms_avx2(a.data(), b.data(), a.size(), dot, a_mag, b_mag);
            if (!std::isfinite(dot) || !std::isfinite(a_mag) || !std::isfinite(b_mag) ||
                a_mag < 1e-30f || b_mag < 1e-30f) {
                return detail::cosine_distance_float_rescaled(a, b);
            }
            return detail::finalize_cosine_distance(dot, a_mag, b_mag);
        }
#endif
        return cosine_distance_float(a, b);
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
#if defined(SQLITE_VEC_ENABLE_NEON) &&                                                             \
    (defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD))
        if (a.size() >= 16) {
            return simd::cosine_distance_int8_neon_dotprod(a, b);
        }
#elif defined(SQLITE_VEC_ENABLE_NEON)
        if (a.size() >= 16) {
            return simd::cosine_distance_int8_neon(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_AVX2
        if (a.size() >= 16) {
            return simd::cosine_distance_int8_avx2(a, b);
        }
#endif
        return cosine_distance_int(a, b);
    } else if constexpr (concepts::IntegerElement<T>) {
        return cosine_distance_int(a, b);
    } else {
        return cosine_distance_fallback(a, b);
    }
}

/// CosineMetric functor (satisfies DistanceMetric concept)
template <concepts::VectorElement T> struct CosineMetric {
    using element_type = T;
    // Note: Cosine is a similarity metric converted to distance
    // It's symmetric but doesn't satisfy triangle inequality (not a true metric)

    [[nodiscard]] float operator()(std::span<const T> a, std::span<const T> b) const {
        return cosine_distance(a, b);
    }
};

} // namespace sqlite_vec_cpp::distances

// Trait specializations (must be in concepts::traits namespace)
namespace sqlite_vec_cpp::concepts::traits {
template <typename T>
struct is_symmetric<sqlite_vec_cpp::distances::CosineMetric<T>> : std::true_type {};

// Cosine distance does NOT satisfy triangle inequality
template <typename T>
struct is_metric_space<sqlite_vec_cpp::distances::CosineMetric<T>> : std::false_type {};

// It is fundamentally a similarity metric
template <typename T>
struct is_similarity<sqlite_vec_cpp::distances::CosineMetric<T>> : std::true_type {};
} // namespace sqlite_vec_cpp::concepts::traits

namespace sqlite_vec_cpp::distances {

// Verify concept satisfaction
static_assert(concepts::DistanceMetric<CosineMetric<float>, float>);
static_assert(concepts::DistanceMetric<CosineMetric<std::int8_t>, std::int8_t>);
static_assert(concepts::SymmetricDistanceMetric<CosineMetric<float>, float>);
// Note: NOT MetricSpace (doesn't satisfy triangle inequality)

} // namespace sqlite_vec_cpp::distances
