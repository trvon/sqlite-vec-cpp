#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include <sqlite-vec-cpp/distances/cosine.hpp>
#include <sqlite-vec-cpp/distances/inner_product.hpp>
#include <sqlite-vec-cpp/distances/l2.hpp>
#include <sqlite-vec-cpp/simd/avx.hpp>
#include <sqlite-vec-cpp/simd/neon.hpp>
#include <sqlite-vec-cpp/sqlite_vec.hpp>

using namespace sqlite_vec_cpp;
using namespace sqlite_vec_cpp::distances;

// Helper to compare floats with tolerance
bool approx_equal(float a, float b, float epsilon = 0.0001f) {
    return std::abs(a - b) < epsilon;
}

void test_l2_distance() {
    std::cout << "Testing L2 distance..." << std::endl;

    // Test with float vectors
    std::vector<float> a_float = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> b_float = {2.0f, 3.0f, 4.0f, 5.0f};

    VectorView<const float> view_a(a_float);
    VectorView<const float> view_b(b_float);

    float dist = l2_distance(view_a.span(), view_b.span());
    // Expected: sqrt((1-2)^2 + (2-3)^2 + (3-4)^2 + (4-5)^2) = sqrt(4) = 2.0
    assert(approx_equal(dist, 2.0f));

    // Test with L2Metric functor
    L2Metric<float> metric;
    float dist2 = metric(view_a.span(), view_b.span());
    assert(approx_equal(dist2, 2.0f));

    // Test with int8_t vectors
    std::vector<std::int8_t> a_int8 = {1, 2, 3, 4};
    std::vector<std::int8_t> b_int8 = {2, 3, 4, 5};

    VectorView<const std::int8_t> view_a_int8(a_int8);
    VectorView<const std::int8_t> view_b_int8(b_int8);

    float dist_int8 = l2_distance(view_a_int8.span(), view_b_int8.span());
    assert(approx_equal(dist_int8, 2.0f));

    // Test zero distance (same vector)
    float dist_zero = l2_distance(view_a.span(), view_a.span());
    assert(approx_equal(dist_zero, 0.0f));

    std::cout << "  L2 distance tests passed!" << std::endl;
}

void test_l1_distance() {
    std::cout << "Testing L1 distance..." << std::endl;

    // Test with float vectors
    std::vector<float> a_float = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> b_float = {2.0f, 3.0f, 4.0f, 5.0f};

    VectorView<const float> view_a(a_float);
    VectorView<const float> view_b(b_float);

    float dist = l1_distance(view_a.span(), view_b.span());
    // Expected: |1-2| + |2-3| + |3-4| + |4-5| = 1+1+1+1 = 4.0
    assert(approx_equal(dist, 4.0f));

    // Test with L1Metric functor
    L1Metric<float> metric;
    float dist2 = metric(view_a.span(), view_b.span());
    assert(approx_equal(dist2, 4.0f));

    // Test with int8_t vectors
    std::vector<std::int8_t> a_int8 = {1, 2, 3, 4};
    std::vector<std::int8_t> b_int8 = {2, 3, 4, 5};

    VectorView<const std::int8_t> view_a_int8(a_int8);
    VectorView<const std::int8_t> view_b_int8(b_int8);

    float dist_int8 = l1_distance(view_a_int8.span(), view_b_int8.span());
    assert(approx_equal(dist_int8, 4.0f));

    // Test zero distance
    float dist_zero = l1_distance(view_a.span(), view_a.span());
    assert(approx_equal(dist_zero, 0.0f));

    std::cout << "  L1 distance tests passed!" << std::endl;
}

void test_cosine_distance() {
    std::cout << "Testing cosine distance..." << std::endl;

    // Test with orthogonal vectors (90 degrees)
    std::vector<float> a = {1.0f, 0.0f, 0.0f};
    std::vector<float> b = {0.0f, 1.0f, 0.0f};

    VectorView<const float> view_a(a);
    VectorView<const float> view_b(b);

    float dist = cosine_distance(view_a.span(), view_b.span());
    // Expected: 1 - cos(90°) = 1 - 0 = 1.0
    assert(approx_equal(dist, 1.0f));

    // Test with parallel vectors (0 degrees)
    std::vector<float> c = {1.0f, 2.0f, 3.0f};
    std::vector<float> d = {2.0f, 4.0f, 6.0f}; // c * 2

    VectorView<const float> view_c(c);
    VectorView<const float> view_d(d);

    float dist_parallel = cosine_distance(view_c.span(), view_d.span());
    // Expected: 1 - cos(0°) = 1 - 1 = 0.0
    assert(approx_equal(dist_parallel, 0.0f));

    // Test with CosineMetric functor
    CosineMetric<float> metric;
    float dist2 = metric(view_a.span(), view_b.span());
    assert(approx_equal(dist2, 1.0f));

    // Test with int8_t
    std::vector<std::int8_t> a_int8 = {1, 0, 0};
    std::vector<std::int8_t> b_int8 = {0, 1, 0};

    VectorView<const std::int8_t> view_a_int8(a_int8);
    VectorView<const std::int8_t> view_b_int8(b_int8);

    float dist_int8 = cosine_distance(view_a_int8.span(), view_b_int8.span());
    assert(approx_equal(dist_int8, 1.0f));

    // Zero vector guard (should not be NaN/inf and should be max distance)
    std::vector<float> zeros = {0.0f, 0.0f, 0.0f};
    std::vector<float> ones = {1.0f, 0.0f, 0.0f};
    VectorView<const float> view_zeros(zeros);
    VectorView<const float> view_ones(ones);
    float dist_zero = cosine_distance(view_zeros.span(), view_ones.span());
    assert(!std::isnan(dist_zero));
    assert(!std::isinf(dist_zero));
    assert(approx_equal(dist_zero, 1.0f));

    std::cout << "  Cosine distance tests passed!" << std::endl;
}

void test_hamming_distance() {
    std::cout << "Testing hamming distance..." << std::endl;

    // Test with bitvectors (represented as uint8_t arrays)
    std::vector<std::uint8_t> a = {0b10101010, 0b11110000}; // 16 bits total
    std::vector<std::uint8_t> b = {0b10101011, 0b11110001}; // Differs in 2 bits

    VectorView<const std::uint8_t> view_a(a);
    VectorView<const std::uint8_t> view_b(b);

    float dist = hamming_distance(view_a.span(), view_b.span(), 16);
    // Expected: 2.0 (bit 0 and bit 8 differ)
    assert(approx_equal(dist, 2.0f));

    // Test with HammingMetric functor
    HammingMetric metric(16);
    float dist2 = metric(view_a.span(), view_b.span());
    assert(approx_equal(dist2, 2.0f));

    // Test all zeros vs all ones
    std::vector<std::uint8_t> zeros = {0x00};
    std::vector<std::uint8_t> ones = {0xFF};

    VectorView<const std::uint8_t> view_zeros(zeros);
    VectorView<const std::uint8_t> view_ones(ones);

    float dist_all_diff = hamming_distance(view_zeros.span(), view_ones.span(), 8);
    assert(approx_equal(dist_all_diff, 8.0f)); // All 8 bits differ

    // Test same vectors
    float dist_zero = hamming_distance(view_a.span(), view_a.span(), 16);
    assert(approx_equal(dist_zero, 0.0f));

    std::cout << "  Hamming distance tests passed!" << std::endl;
}

void test_hamming_distance_unaligned() {
    std::cout << "Testing hamming distance with unaligned buffers..." << std::endl;

    std::vector<std::uint8_t> storage_a = {0x00, 0xAA, 0x55, 0x0F, 0xF0, 0x12, 0x34, 0x56, 0x78};
    std::vector<std::uint8_t> storage_b = {0x00, 0xAB, 0x55, 0x0E, 0xF0, 0x12, 0x35, 0x56, 0x79};

    auto a = std::span<const std::uint8_t>(storage_a.data() + 1, 8);
    auto b = std::span<const std::uint8_t>(storage_b.data() + 1, 8);

    float dist = hamming_distance(a, b, 64);
    float expected = hamming_distance_u8(a, b);
    assert(approx_equal(dist, expected));

    std::cout << "  Unaligned hamming distance test passed!" << std::endl;
}

void test_metric_traits() {
    std::cout << "Testing metric traits..." << std::endl;

    using namespace concepts::traits;

    // L1 and L2 are proper metrics (symmetric, triangle inequality)
    static_assert(is_symmetric_v<L1Metric<float>>);
    static_assert(is_metric_space_v<L1Metric<float>>);
    static_assert(is_symmetric_v<L2Metric<float>>);
    static_assert(is_metric_space_v<L2Metric<float>>);

    // Cosine is symmetric but NOT a proper metric (no triangle inequality)
    static_assert(is_symmetric_v<CosineMetric<float>>);
    static_assert(!is_metric_space_v<CosineMetric<float>>);
    static_assert(is_similarity_v<CosineMetric<float>>);

    // Hamming is a proper metric
    static_assert(is_symmetric_v<HammingMetric>);
    static_assert(is_metric_space_v<HammingMetric>);

    std::cout << "  Metric traits tests passed!" << std::endl;
}

void test_simd_consistency() {
    std::cout << "Testing SIMD vs scalar consistency..." << std::endl;

    std::vector<float> a(16);
    std::vector<float> b(16);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i) * 0.1f;
        b[i] = static_cast<float>(i) * 0.2f + 0.5f;
    }

    float l2_scalar = l2_distance_float(std::span<const float>(a), std::span<const float>(b));
    float cosine_scalar =
        cosine_distance_float(std::span<const float>(a), std::span<const float>(b));
    float ip_scalar =
        inner_product_distance_float(std::span<const float>(a), std::span<const float>(b));
    (void)l2_scalar;
    (void)cosine_scalar;
    (void)ip_scalar;

#ifdef SQLITE_VEC_ENABLE_AVX
    float l2_avx =
        distances::simd::l2_distance_float_avx(std::span<const float>(a), std::span<const float>(b));
    float cosine_avx = distances::simd::cosine_distance_float_avx(std::span<const float>(a),
                                                                  std::span<const float>(b));
    float ip_avx = distances::simd::inner_product_float_avx(std::span<const float>(a),
                                                            std::span<const float>(b));
    assert(approx_equal(l2_scalar, l2_avx, 1e-4f));
    assert(approx_equal(cosine_scalar, cosine_avx, 1e-4f));
    assert(approx_equal(ip_scalar, ip_avx, 1e-4f));
#endif

#ifdef SQLITE_VEC_ENABLE_NEON
    float l2_neon = distances::simd::l2_distance_float_neon(std::span<const float>(a),
                                                            std::span<const float>(b));
    float cosine_neon = distances::simd::cosine_distance_float_neon(std::span<const float>(a),
                                                                    std::span<const float>(b));
    float ip_neon = distances::simd::inner_product_float_neon(std::span<const float>(a),
                                                              std::span<const float>(b));
    assert(approx_equal(l2_scalar, l2_neon, 1e-4f));
    assert(approx_equal(cosine_scalar, cosine_neon, 1e-4f));
    assert(approx_equal(ip_scalar, ip_neon, 1e-4f));
#endif

    std::cout << "  SIMD consistency tests passed!" << std::endl;
}

void test_int8_neon_consistency() {
    std::cout << "Testing int8 NEON vs scalar consistency..." << std::endl;

#ifdef SQLITE_VEC_ENABLE_NEON
    // Generate deterministic int8 vectors large enough for NEON (>= 16 elements)
    constexpr size_t dims = 384;
    std::vector<std::int8_t> a(dims), b(dims);
    for (size_t i = 0; i < dims; ++i) {
        a[i] = static_cast<std::int8_t>((i * 7 + 13) % 255 - 127);
        b[i] = static_cast<std::int8_t>((i * 11 + 37) % 255 - 127);
    }

    // Cosine: dispatch (NEON) vs scalar
    float cosine_dispatch =
        cosine_distance(std::span<const std::int8_t>(a), std::span<const std::int8_t>(b));
    float cosine_scalar =
        cosine_distance_int(std::span<const std::int8_t>(a), std::span<const std::int8_t>(b));
    assert(approx_equal(cosine_dispatch, cosine_scalar, 1e-4f));
    assert(!std::isnan(cosine_dispatch));
    assert(cosine_dispatch >= 0.0f && cosine_dispatch <= 2.0f);

    // Inner product: dispatch (NEON) vs scalar
    float ip_dispatch =
        inner_product_distance(std::span<const std::int8_t>(a), std::span<const std::int8_t>(b));
    float ip_scalar = inner_product_distance_int(std::span<const std::int8_t>(a),
                                                 std::span<const std::int8_t>(b));
    assert(approx_equal(ip_dispatch, ip_scalar, 1e-4f));
    assert(!std::isnan(ip_dispatch));

    // Test multiple dimensions to exercise both NEON and scalar tails
    for (size_t dim : {16, 17, 32, 63, 128, 384, 768}) {
        std::vector<std::int8_t> va(dim), vb(dim);
        for (size_t i = 0; i < dim; ++i) {
            va[i] = static_cast<std::int8_t>((i * 3 + 5) % 255 - 127);
            vb[i] = static_cast<std::int8_t>((i * 9 + 17) % 255 - 127);
        }

        float cos_d =
            cosine_distance(std::span<const std::int8_t>(va), std::span<const std::int8_t>(vb));
        float cos_s =
            cosine_distance_int(std::span<const std::int8_t>(va), std::span<const std::int8_t>(vb));
        assert(approx_equal(cos_d, cos_s, 1e-4f));

        float ip_d = inner_product_distance(std::span<const std::int8_t>(va),
                                            std::span<const std::int8_t>(vb));
        float ip_s = inner_product_distance_int(std::span<const std::int8_t>(va),
                                                std::span<const std::int8_t>(vb));
        assert(approx_equal(ip_d, ip_s, 1e-4f));
    }

    std::cout << "  int8 NEON consistency tests passed!" << std::endl;
#else
    std::cout << "  (skipped: NEON not enabled)" << std::endl;
#endif
}

// Float dispatch (NEON, compile-time AVX, or x86 runtime AVX2) must agree with the scalar
// reference within float rounding for every length, including sub-vector tails.
void test_float_dispatch_matches_scalar() {
    std::cout << "Testing float dispatch vs scalar reference..." << std::endl;
#ifdef SQLITE_VEC_X86_RUNTIME_DISPATCH
    std::cout << "  x86 runtime dispatch compiled in; AVX2+FMA "
              << (x86::cpu_has_avx2_fma() ? "available" : "unavailable") << std::endl;
#endif
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::size_t> sizes;
    for (std::size_t n = 1; n <= 70; ++n)
        sizes.push_back(n);
    sizes.push_back(384);
    sizes.push_back(768);
    for (const std::size_t n : sizes) {
        std::vector<float> a(n);
        std::vector<float> b(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }
        const std::span<const float> sa(a);
        const std::span<const float> sb(b);
        const float tol = 1e-4f * static_cast<float>(n);
        assert(std::abs(inner_product_distance(sa, sb) - inner_product_distance_float(sa, sb)) <=
               tol);
        assert(std::abs(l2_distance(sa, sb) - l2_distance_float(sa, sb)) <= tol);
        assert(std::abs(cosine_distance(sa, sb) - cosine_distance_float(sa, sb)) <= 1e-5f);
        assert(std::abs(cosine_distance(sa, sa)) <= 1e-5f);
    }
    std::vector<float> zeros(64, 0.0f);
    std::vector<float> ones(64, 1.0f);
    assert(cosine_distance(std::span<const float>(zeros), std::span<const float>(ones)) == 1.0f);
    std::cout << "  ✓ float dispatch matches scalar" << std::endl;
}

void test_hamming_trailing_bits_masked() {
    std::cout << "Testing hamming trailing-bit masking..." << std::endl;

    // 10 bits: byte 0 has bits 0..7, byte 1 uses only bits 0..1; bits 2..7 are unused.
    std::vector<std::uint8_t> a = {0b10101010, 0b11111101};
    std::vector<std::uint8_t> b = {0b10101010, 0b00000001};
    assert(hamming_distance(std::span<const std::uint8_t>(a), std::span<const std::uint8_t>(b),
                            10) == 0.0f);

    // Flip bit 1 (within the 10-bit range) -> distance must be 1.0
    b[1] = 0b00000011;
    assert(hamming_distance(std::span<const std::uint8_t>(a), std::span<const std::uint8_t>(b),
                            10) == 1.0f);

    // 5 bits in a single byte: upper 3 bits differ, lower 5 bits match -> distance 0
    std::vector<std::uint8_t> c = {0b11101010};
    std::vector<std::uint8_t> d = {0b00001010};
    assert(hamming_distance(std::span<const std::uint8_t>(c), std::span<const std::uint8_t>(d),
                            5) == 0.0f);

    std::cout << "  ✓ hamming trailing bits masked" << std::endl;
}

void test_cosine_clamp_and_extreme_magnitudes() {
    std::cout << "Testing cosine clamp and extreme magnitudes..." << std::endl;

    // Identical vectors must never produce negative cosine distance
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (std::size_t n : {4, 16, 64, 384}) {
        std::vector<float> v(n);
        for (float& x : v)
            x = dist(rng);
        float d_same = cosine_distance(std::span<const float>(v), std::span<const float>(v));
        assert(std::isfinite(d_same) && d_same >= 0.0f && d_same <= 1e-5f);

        std::vector<float> neg(n);
        for (std::size_t i = 0; i < n; ++i)
            neg[i] = -v[i];
        float d_opp = cosine_distance(std::span<const float>(v), std::span<const float>(neg));
        assert(std::isfinite(d_opp) && d_opp <= 2.0f && d_opp >= 2.0f - 1e-5f);
    }

    // Extreme large magnitudes (> 1e19f) must not overflow to Inf/Inf = NaN
    std::vector<float> huge(32, 1e25f);
    float d_huge = cosine_distance(std::span<const float>(huge), std::span<const float>(huge));
    assert(std::isfinite(d_huge) && d_huge >= 0.0f && d_huge <= 1e-5f);

    // Extreme small normal magnitudes (< 1e-19f) must not underflow to 1.0
    std::vector<float> tiny(32, 1e-25f);
    float d_tiny = cosine_distance(std::span<const float>(tiny), std::span<const float>(tiny));
    assert(std::isfinite(d_tiny) && d_tiny >= 0.0f && d_tiny <= 1e-5f);

    std::cout << "  ✓ cosine clamp and extreme magnitudes passed" << std::endl;
}

void test_int8_dot_and_l2_parity() {
    std::cout << "Testing dot_i8, dot4_i8, and int8 L2 parity across dims..." << std::endl;

    const std::vector<std::size_t> dims = {0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 100, 384, 768, 1024};
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> dist(-127, 127);

    auto scalar_dot_i8 = [](const std::int8_t* a, const std::int8_t* b,
                            std::size_t n) -> std::int64_t {
        std::int64_t sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            sum += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
        }
        return sum;
    };

    auto scalar_l2_sq_i8 = [](const std::int8_t* a, const std::int8_t* b,
                              std::size_t n) -> float {
        std::int64_t sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t diff =
                static_cast<std::int64_t>(a[i]) - static_cast<std::int64_t>(b[i]);
            sum += diff * diff;
        }
        return static_cast<float>(sum);
    };

    for (const std::size_t dim : dims) {
        std::vector<std::int8_t> q(dim), d0(dim), d1(dim), d2(dim), d3(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            q[i] = static_cast<std::int8_t>(dist(rng));
            d0[i] = static_cast<std::int8_t>(dist(rng));
            d1[i] = static_cast<std::int8_t>(dist(rng));
            d2[i] = static_cast<std::int8_t>(dist(rng));
            d3[i] = static_cast<std::int8_t>(dist(rng));
        }

        // Random values in [-127, 127]: exact int64_t parity for dot_i8 and dot4_i8
        const std::int64_t got_dot = sqlite_vec_cpp::simd::dot_i8(q.data(), d0.data(), dim);
        const std::int64_t ref_dot = scalar_dot_i8(q.data(), d0.data(), dim);
        assert(got_dot == ref_dot);

        std::int64_t got_dot4[4] = {1, 2, 3, 4};
        sqlite_vec_cpp::simd::dot4_i8(q.data(), d0.data(), d1.data(), d2.data(), d3.data(), dim,
                                      got_dot4);
        assert(got_dot4[0] == scalar_dot_i8(q.data(), d0.data(), dim));
        assert(got_dot4[1] == scalar_dot_i8(q.data(), d1.data(), dim));
        assert(got_dot4[2] == scalar_dot_i8(q.data(), d2.data(), dim));
        assert(got_dot4[3] == scalar_dot_i8(q.data(), d3.data(), dim));

        // Single int8 L2 squared and L2 distance dispatch vs scalar
        const float got_l2_sq =
            l2_squared_distance(std::span<const std::int8_t>(q), std::span<const std::int8_t>(d0));
        const float ref_l2_sq = scalar_l2_sq_i8(q.data(), d0.data(), dim);
        assert(std::abs(got_l2_sq - ref_l2_sq) <= 1e-5f * std::max(1.0f, ref_l2_sq));

        const float got_l2 =
            l2_distance(std::span<const std::int8_t>(q), std::span<const std::int8_t>(d0));
        assert(std::abs(got_l2 - std::sqrt(ref_l2_sq)) <= 1e-4f * std::max(1.0f, got_l2));

        // 4x int8 L2 squared distance vs scalar
        float got_l2_4x[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        l2_squared_distance_4x_i8(q.data(), d0.data(), d1.data(), d2.data(), d3.data(), dim,
                                  got_l2_4x);
        const std::int8_t* ds[4] = {d0.data(), d1.data(), d2.data(), d3.data()};
        for (int k = 0; k < 4; ++k) {
            const float ref = scalar_l2_sq_i8(q.data(), ds[k], dim);
            assert(std::abs(got_l2_4x[k] - ref) <= 1e-5f * std::max(1.0f, ref));
        }

        // Extremes test: all +127 and all -127 (and alternating signs)
        std::vector<std::int8_t> pos(dim, 127);
        std::vector<std::int8_t> neg(dim, -127);
        std::vector<std::int8_t> alt(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            alt[i] = (i % 2 == 0) ? static_cast<std::int8_t>(127) : static_cast<std::int8_t>(-127);
        }

        assert(sqlite_vec_cpp::simd::dot_i8(pos.data(), neg.data(), dim) ==
               scalar_dot_i8(pos.data(), neg.data(), dim));
        assert(sqlite_vec_cpp::simd::dot_i8(neg.data(), neg.data(), dim) ==
               scalar_dot_i8(neg.data(), neg.data(), dim));
        assert(sqlite_vec_cpp::simd::dot_i8(alt.data(), neg.data(), dim) ==
               scalar_dot_i8(alt.data(), neg.data(), dim));

        sqlite_vec_cpp::simd::dot4_i8(neg.data(), pos.data(), neg.data(), alt.data(), d0.data(),
                                      dim, got_dot4);
        assert(got_dot4[0] == scalar_dot_i8(neg.data(), pos.data(), dim));
        assert(got_dot4[1] == scalar_dot_i8(neg.data(), neg.data(), dim));
        assert(got_dot4[2] == scalar_dot_i8(neg.data(), alt.data(), dim));
        assert(got_dot4[3] == scalar_dot_i8(neg.data(), d0.data(), dim));

        l2_squared_distance_4x_i8(pos.data(), neg.data(), pos.data(), alt.data(), d0.data(), dim,
                                  got_l2_4x);
        const std::int8_t* ext_ds[4] = {neg.data(), pos.data(), alt.data(), d0.data()};
        for (int k = 0; k < 4; ++k) {
            const float ref = scalar_l2_sq_i8(pos.data(), ext_ds[k], dim);
            assert(std::abs(got_l2_4x[k] - ref) <= 1e-5f * std::max(1.0f, ref));
        }
    }

    // Null pointer safety
    assert(sqlite_vec_cpp::simd::dot_i8(nullptr, nullptr, 16) == 0);
    std::int64_t null_dot4[4] = {9, 9, 9, 9};
    sqlite_vec_cpp::simd::dot4_i8(nullptr, nullptr, nullptr, nullptr, nullptr, 16, null_dot4);
    assert(null_dot4[0] == 0 && null_dot4[1] == 0 && null_dot4[2] == 0 && null_dot4[3] == 0);

    std::cout << "  ✓ int8 dot_i8, dot4_i8, and L2 parity tests passed!" << std::endl;
}

void test_int8_overflow_boundaries() {
    std::cout << "Testing int8 L2 and dot overflow boundaries (dims 33024..131073)..." << std::endl;

    const std::vector<std::size_t> dims = {33024, 33025, 33040, 131071, 131072, 131073};
    for (const std::size_t dim : dims) {
        std::vector<std::int8_t> neg128(dim, static_cast<std::int8_t>(-128));
        std::vector<std::int8_t> pos127(dim, static_cast<std::int8_t>(127));
        std::vector<std::int8_t> zeros(dim, static_cast<std::int8_t>(0));

        // B1: (-128 - 127)^2 = 65025 per dim; at dim >= 33025, dim * 65025 > INT32_MAX
        const std::int64_t expected_l2_sq_i64 = static_cast<std::int64_t>(dim) * 65025LL;
        const float expected_l2_sq = static_cast<float>(expected_l2_sq_i64);
        const float expected_l2_sq_zero =
            static_cast<float>(static_cast<std::int64_t>(dim) * 16384LL);

        const float got_l2_sq = l2_squared_distance(std::span<const std::int8_t>(neg128),
                                                    std::span<const std::int8_t>(pos127));
        assert(std::isfinite(got_l2_sq) && got_l2_sq > 0.0f);
        assert(got_l2_sq == expected_l2_sq);

        const float got_l2 = l2_distance(std::span<const std::int8_t>(neg128),
                                         std::span<const std::int8_t>(pos127));
        const float expected_l2 = std::sqrt(expected_l2_sq);
        assert(std::isfinite(got_l2) && got_l2 > 0.0f);
        assert(std::abs(got_l2 - expected_l2) <= 1e-5f * expected_l2);

        float got_l2_4x[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        l2_squared_distance_4x_i8(neg128.data(), pos127.data(), pos127.data(), neg128.data(),
                                  zeros.data(), dim, got_l2_4x);
        assert(got_l2_4x[0] == expected_l2_sq && got_l2_4x[0] > 0.0f);
        assert(got_l2_4x[1] == expected_l2_sq && got_l2_4x[1] > 0.0f);
        assert(got_l2_4x[2] == 0.0f);
        assert(got_l2_4x[3] == expected_l2_sq_zero && got_l2_4x[3] > 0.0f);

        // B2: (-128) * (-128) = 16384 per dim; at dim >= 131072, dim * 16384 > INT32_MAX
        const std::int64_t expected_dot_pp = static_cast<std::int64_t>(dim) * 16384LL;
        const std::int64_t expected_dot_np = static_cast<std::int64_t>(dim) * (-16256LL);

        const std::int64_t got_dot =
            sqlite_vec_cpp::simd::dot_i8(neg128.data(), neg128.data(), dim);
        assert(got_dot > 0 && got_dot == expected_dot_pp);

        std::int64_t got_dot4[4] = {-1, -1, -1, -1};
        sqlite_vec_cpp::simd::dot4_i8(neg128.data(), neg128.data(), pos127.data(), neg128.data(),
                                      zeros.data(), dim, got_dot4);
        assert(got_dot4[0] == expected_dot_pp && got_dot4[0] > 0);
        assert(got_dot4[1] == expected_dot_np && got_dot4[1] < 0);
        assert(got_dot4[2] == expected_dot_pp && got_dot4[2] > 0);
        assert(got_dot4[3] == 0);

        const float got_ip = inner_product_distance(std::span<const std::int8_t>(neg128),
                                                    std::span<const std::int8_t>(neg128));
        const float expected_ip = 1.0f - static_cast<float>(expected_dot_pp);
        assert(std::isfinite(got_ip) && got_ip < 0.0f);
        assert(got_ip == expected_ip);
    }

    std::cout << "  ✓ int8 overflow-boundary tests passed!" << std::endl;
}

void test_float_4x_parity() {
    std::cout << "Testing float l2_squared_distance_4x and inner_product_4x parity..." << std::endl;

    const std::vector<std::size_t> dims = {0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 100, 384, 768, 1024};
    std::mt19937 rng(9876);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (const std::size_t dim : dims) {
        std::vector<float> q(dim), d0(dim), d1(dim), d2(dim), d3(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            q[i] = dist(rng);
            d0[i] = dist(rng);
            d1[i] = dist(rng);
            d2[i] = dist(rng);
            d3[i] = dist(rng);
        }

        float l2_out[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        l2_squared_distance_4x(q.data(), d0.data(), d1.data(), d2.data(), d3.data(), dim, l2_out);

        float ip_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        inner_product_4x(q.data(), d0.data(), d1.data(), d2.data(), d3.data(), dim, ip_out);

        const std::vector<float>* ds[4] = {&d0, &d1, &d2, &d3};
        for (int k = 0; k < 4; ++k) {
            const float ref_l2 =
                l2_squared_distance_float(std::span<const float>(q), std::span<const float>(*ds[k]));
            const float ref_ip = inner_product_distance_float(std::span<const float>(q),
                                                              std::span<const float>(*ds[k]));
            const float l2_tol = 1e-4f * std::max(1.0f, std::abs(ref_l2));
            const float ip_tol = 1e-4f * std::max(1.0f, std::abs(ref_ip));
            assert(std::abs(l2_out[k] - ref_l2) <= l2_tol);
            assert(std::abs(ip_out[k] - ref_ip) <= ip_tol);
        }
    }

    std::cout << "  ✓ float 4x L2 squared and inner product parity tests passed!" << std::endl;
}

int main() {
    try {
        test_l2_distance();
        test_l1_distance();
        test_cosine_distance();
        test_hamming_distance();
        test_hamming_distance_unaligned();
        test_metric_traits();
        test_simd_consistency();
        test_int8_neon_consistency();
        test_float_dispatch_matches_scalar();
        test_hamming_trailing_bits_masked();
        test_cosine_clamp_and_extreme_magnitudes();
        test_int8_dot_and_l2_parity();
        test_int8_overflow_boundaries();
        test_float_4x_parity();

        std::cout << "\nAll distance metric tests passed! ✓" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
}
