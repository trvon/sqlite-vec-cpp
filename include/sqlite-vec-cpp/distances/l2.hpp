#pragma once

#include <cassert>
#include <cmath>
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

/// L2 (Euclidean) distance metric - generic fallback implementation
template <concepts::VectorElement T>
float l2_squared_distance_fallback(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size() && "Vector dimensions must match");

    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

template <concepts::FloatingPointElement T>
float l2_squared_distance_float(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size());

    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = static_cast<float>(a[i] - b[i]);
        sum += diff * diff;
    }
    return sum;
}

template <concepts::IntegerElement T>
float l2_squared_distance_int(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size());

    if constexpr (std::is_same_v<T, std::int8_t>) {
        std::int64_t sum = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::int64_t diff =
                static_cast<std::int64_t>(a[i]) - static_cast<std::int64_t>(b[i]);
            sum += diff * diff;
        }
        return static_cast<float>(sum);
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

template <concepts::VectorElement T>
float l2_squared_distance(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size() && "Vector dimensions must match");

    if constexpr (std::is_same_v<T, float>) {
#ifdef SQLITE_VEC_ENABLE_AVX
        if (a.size() >= 16) {
            return simd::l2_squared_distance_float_avx(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_NEON
        if (a.size() >= 16) {
            return simd::l2_squared_distance_float_neon(a, b);
        }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
        if (a.size() >= 8 && x86::cpu_has_avx2_fma()) {
            return x86::l2_squared_avx2(a.data(), b.data(), a.size());
        }
#endif
        return l2_squared_distance_float(a, b);
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
#if defined(SQLITE_VEC_ENABLE_NEON) &&                                                             \
    (defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD))
        if (a.size() >= 16) {
            return simd::l2_squared_distance_int8_neon_dotprod(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_NEON
        if (a.size() >= 8) {
            return simd::l2_squared_distance_int8_neon(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_AVX2
        if (a.size() >= 16) {
            return simd::l2_squared_distance_int8_avx2(a, b);
        }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
        if (a.size() >= 16 && x86::cpu_has_avx2_fma()) {
            return x86::l2_squared_int8_avx2(a.data(), b.data(), a.size());
        }
#endif
        return l2_squared_distance_int(a, b);
    } else if constexpr (concepts::IntegerElement<T>) {
        return l2_squared_distance_int(a, b);
    } else {
        return l2_squared_distance_fallback(a, b);
    }
}

/// 4-vector L2 squared distance for float vectors (loads query once per SIMD register)
inline void l2_squared_distance_4x(const float* q, const float* d0, const float* d1,
                                   const float* d2, const float* d3, std::size_t dim,
                                   float out[4]) noexcept {
    if (out == nullptr) {
        return;
    }
    if (dim == 0 || q == nullptr || d0 == nullptr || d1 == nullptr || d2 == nullptr ||
        d3 == nullptr) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        out[2] = 0.0f;
        out[3] = 0.0f;
        return;
    }
#ifdef SQLITE_VEC_ENABLE_NEON
    if (dim >= 4) {
        simd::l2_squared_distance_4x_float_neon(q, d0, d1, d2, d3, dim, out);
        return;
    }
#endif
#ifdef SQLITE_VEC_ENABLE_AVX
    if (dim >= 8) {
        simd::l2_squared_distance_4x_float_avx(q, d0, d1, d2, d3, dim, out);
        return;
    }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
    if (dim >= 8 && x86::cpu_has_avx2_fma()) {
        x86::l2_squared_4x_float_avx2(q, d0, d1, d2, d3, dim, out);
        return;
    }
#endif
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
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

/// 4-vector L2 squared distance for int8 vectors
inline void l2_squared_distance_4x_i8(const std::int8_t* q, const std::int8_t* d0,
                                      const std::int8_t* d1, const std::int8_t* d2,
                                      const std::int8_t* d3, std::size_t dim,
                                      float out[4]) noexcept {
    if (out == nullptr) {
        return;
    }
    if (dim == 0 || q == nullptr || d0 == nullptr || d1 == nullptr || d2 == nullptr ||
        d3 == nullptr) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        out[2] = 0.0f;
        out[3] = 0.0f;
        return;
    }
#ifdef SQLITE_VEC_ENABLE_NEON
    if (dim >= 8) {
        simd::l2_squared_distance_4x_int8_neon(q, d0, d1, d2, d3, dim, out);
        return;
    }
#endif
#ifdef SQLITE_VEC_ENABLE_AVX2
    if (dim >= 16) {
        simd::l2_squared_distance_4x_int8_avx2(q, d0, d1, d2, d3, dim, out);
        return;
    }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
    if (dim >= 16 && x86::cpu_has_avx2_fma()) {
        x86::l2_squared_4x_int8_avx2(q, d0, d1, d2, d3, dim, out);
        return;
    }
#endif
    std::int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (std::size_t i = 0; i < dim; ++i) {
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

template <concepts::VectorElement T>
float l2_distance_fallback(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size() && "Vector dimensions must match");

    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

/// Specialized for floating-point types (more efficient)
template <concepts::FloatingPointElement T>
float l2_distance_float(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size());

    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = static_cast<float>(a[i] - b[i]);
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

/// Specialized for integer types
template <concepts::IntegerElement T>
float l2_distance_int(std::span<const T> a, std::span<const T> b) {
    return std::sqrt(l2_squared_distance_int(a, b));
}

// Forward declarations for SIMD implementations - now defined in simd/*.hpp
// (Declarations removed - directly included above)

/// Main L2 distance function with SIMD dispatch
template <concepts::VectorElement T> float l2_distance(std::span<const T> a, std::span<const T> b) {
    assert(a.size() == b.size() && "Vector dimensions must match");

    // SIMD optimizations for specific types and sizes
    if constexpr (std::is_same_v<T, float>) {
#ifdef SQLITE_VEC_ENABLE_AVX
        if (a.size() >= 16) {
            return simd::l2_distance_float_avx(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_NEON
        if (a.size() >= 16) {
            return simd::l2_distance_float_neon(a, b);
        }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
        if (a.size() >= 8 && x86::cpu_has_avx2_fma()) {
            return std::sqrt(x86::l2_squared_avx2(a.data(), b.data(), a.size()));
        }
#endif
        return l2_distance_float(a, b);
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
#if defined(SQLITE_VEC_ENABLE_NEON) &&                                                             \
    (defined(__ARM_FEATURE_DOTPROD) || defined(SQLITE_VEC_ENABLE_DOTPROD))
        if (a.size() >= 16) {
            return std::sqrt(simd::l2_squared_distance_int8_neon_dotprod(a, b));
        }
#endif
#ifdef SQLITE_VEC_ENABLE_NEON
        if (a.size() >= 8) {
            return simd::l2_distance_int8_neon(a, b);
        }
#endif
#ifdef SQLITE_VEC_ENABLE_AVX2
        if (a.size() >= 16) {
            return simd::l2_distance_int8_avx2(a, b);
        }
#endif
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
        if (a.size() >= 16 && x86::cpu_has_avx2_fma()) {
            return std::sqrt(x86::l2_squared_int8_avx2(a.data(), b.data(), a.size()));
        }
#endif
        return l2_distance_int(a, b);
    } else if constexpr (concepts::IntegerElement<T>) {
        return l2_distance_int(a, b);
    } else {
        return l2_distance_fallback(a, b);
    }
}

/// L2Metric functor (satisfies DistanceMetric concept)
template <concepts::VectorElement T> struct L2Metric {
    using element_type = T;
    using has_simd_impl = void; // Marker for SIMD support

    [[nodiscard]] float operator()(std::span<const T> a, std::span<const T> b) const {
        return l2_distance(a, b);
    }
};

} // namespace sqlite_vec_cpp::distances

// Trait specializations (must be in concepts::traits namespace)
namespace sqlite_vec_cpp::concepts::traits {
template <typename T>
struct is_symmetric<sqlite_vec_cpp::distances::L2Metric<T>> : std::true_type {};

template <typename T>
struct is_metric_space<sqlite_vec_cpp::distances::L2Metric<T>> : std::true_type {};

template <typename T>
struct is_l2_family<sqlite_vec_cpp::distances::L2Metric<T>> : std::true_type {};
} // namespace sqlite_vec_cpp::concepts::traits

namespace sqlite_vec_cpp::distances {

// Verify concept satisfaction
static_assert(concepts::DistanceMetric<L2Metric<float>, float>);
static_assert(concepts::DistanceMetric<L2Metric<std::int8_t>, std::int8_t>);
static_assert(concepts::SymmetricDistanceMetric<L2Metric<float>, float>);
static_assert(concepts::MetricSpace<L2Metric<float>, float>);

} // namespace sqlite_vec_cpp::distances
