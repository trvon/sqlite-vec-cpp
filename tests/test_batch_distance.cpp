// SPDX-License-Identifier: Apache-2.0 OR MIT
// Unit tests for batch distance calculations

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <vector>
#include <sqlite-vec-cpp/distances/batch.hpp>
#include <sqlite-vec-cpp/distances/inner_product.hpp>
#include <sqlite-vec-cpp/distances/l2.hpp>

using namespace sqlite_vec_cpp::distances;

// Helper to compare floats with tolerance
bool approx_equal(float a, float b, float epsilon = 0.0001f) {
    return std::abs(a - b) < epsilon;
}

void test_batch_basic() {
    std::cout << "Testing batch distance - basic functionality..." << std::endl;

    // Query vector
    std::vector<float> query = {1.0f, 2.0f, 3.0f};

    // Database vectors
    std::vector<std::vector<float>> db_vecs = {
        {1.0f, 2.0f, 3.0f}, // distance = 0 (identical)
        {2.0f, 3.0f, 4.0f}, // distance = sqrt(3)
        {0.0f, 0.0f, 0.0f}, // distance = sqrt(14)
        {4.0f, 5.0f, 6.0f}  // distance = sqrt(27)
    };

    // Convert to spans
    std::vector<std::span<const float>> db_spans;
    for (const auto& vec : db_vecs) {
        db_spans.emplace_back(vec);
    }

    // Test batch distance
    auto distances =
        batch::batch_distance(std::span<const float>(query),
                              std::span<const std::span<const float>>(db_spans), L2Metric<float>{});

    assert(distances.size() == 4);
    assert(approx_equal(distances[0], 0.0f));
    assert(approx_equal(distances[1], std::sqrt(3.0f)));
    assert(approx_equal(distances[2], std::sqrt(14.0f)));
    assert(approx_equal(distances[3], std::sqrt(27.0f)));

    std::cout << "  ✓ Basic batch distance passed" << std::endl;
}

void test_batch_contiguous() {
    std::cout << "Testing contiguous batch distance..." << std::endl;

    std::vector<float> query = {1.0f, 2.0f, 3.0f};

    // Flatten database into contiguous array
    std::vector<float> db_flat = {
        1.0f, 2.0f, 3.0f, // vec 0
        2.0f, 3.0f, 4.0f, // vec 1
        0.0f, 0.0f, 0.0f, // vec 2
        4.0f, 5.0f, 6.0f  // vec 3
    };

    auto distances = batch::batch_distance_contiguous(std::span<const float>(query),
                                                      std::span<const float>(db_flat),
                                                      4, // num_vectors
                                                      3, // dim
                                                      L2Metric<float>{});

    assert(distances.size() == 4);
    assert(approx_equal(distances[0], 0.0f));
    assert(approx_equal(distances[1], std::sqrt(3.0f)));

    std::cout << "  ✓ Contiguous batch distance passed" << std::endl;
}

void test_batch_top_k() {
    std::cout << "Testing top-K neighbors..." << std::endl;

    std::vector<float> query = {1.0f, 2.0f, 3.0f};

    std::vector<std::vector<float>> db_vecs = {
        {1.0f, 2.0f, 3.0f}, // distance = 0
        {2.0f, 3.0f, 4.0f}, // distance = sqrt(3)
        {0.0f, 0.0f, 0.0f}, // distance = sqrt(14)
        {4.0f, 5.0f, 6.0f}  // distance = sqrt(27)
    };

    std::vector<std::span<const float>> db_spans;
    for (const auto& vec : db_vecs) {
        db_spans.emplace_back(vec);
    }

    auto top_2 = batch::batch_top_k(std::span<const float>(query),
                                    std::span<const std::span<const float>>(db_spans),
                                    2, // k=2
                                    L2Metric<float>{});

    assert(top_2.size() == 2);
    assert(top_2[0] == 0); // Closest: identical vector
    assert(top_2[1] == 1); // Second: distance sqrt(3)

    std::cout << "  ✓ Top-K neighbors passed" << std::endl;
}

void test_batch_filtered() {
    std::cout << "Testing filtered distance..." << std::endl;

    std::vector<float> query = {1.0f, 2.0f, 3.0f};

    std::vector<std::vector<float>> db_vecs = {
        {1.0f, 2.0f, 3.0f}, // distance = 0
        {2.0f, 3.0f, 4.0f}, // distance = sqrt(3) ~ 1.73
        {0.0f, 0.0f, 0.0f}, // distance = sqrt(14) ~ 3.74
        {4.0f, 5.0f, 6.0f}  // distance = sqrt(27) ~ 5.20
    };

    std::vector<std::span<const float>> db_spans;
    for (const auto& vec : db_vecs) {
        db_spans.emplace_back(vec);
    }

    auto filtered = batch::batch_distance_filtered(
        std::span<const float>(query), std::span<const std::span<const float>>(db_spans),
        2.0f, // threshold
        L2Metric<float>{});

    // Only vectors 0 and 1 should pass (dist < 2.0)
    assert(filtered.size() == 2);
    assert(filtered[0].first == 0); // Index 0
    assert(approx_equal(filtered[0].second, 0.0f));
    assert(filtered[1].first == 1); // Index 1
    assert(approx_equal(filtered[1].second, std::sqrt(3.0f)));

    std::cout << "  ✓ Filtered distance passed" << std::endl;
}

void test_batch_int8() {
    std::cout << "Testing batch distance with int8 quantization..." << std::endl;

    std::vector<int8_t> query = {10, 20, 30};

    std::vector<std::vector<int8_t>> db_vecs = {
        {10, 20, 30}, // identical
        {11, 21, 31}, // close
        {0, 0, 0}     // far
    };

    std::vector<std::span<const int8_t>> db_spans;
    for (const auto& vec : db_vecs) {
        db_spans.emplace_back(vec);
    }

    auto distances = batch::batch_distance(std::span<const int8_t>(query),
                                           std::span<const std::span<const int8_t>>(db_spans),
                                           L2Metric<int8_t>{});

    assert(distances.size() == 3);
    assert(approx_equal(distances[0], 0.0f));
    assert(approx_equal(distances[1], std::sqrt(3.0f)));

    std::cout << "  ✓ int8 quantized batch distance passed" << std::endl;
}

void test_batch_consistency() {
    std::cout << "Testing consistency with single distance..." << std::endl;

    std::vector<float> query = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> db_vec = {2.0f, 3.0f, 4.0f, 5.0f};

    // Single distance computation
    float single_dist = l2_distance(std::span<const float>(query), std::span<const float>(db_vec));

    // Batch distance computation
    std::vector<std::span<const float>> db_spans = {std::span<const float>(db_vec)};
    auto batch_dists =
        batch::batch_distance(std::span<const float>(query),
                              std::span<const std::span<const float>>(db_spans), L2Metric<float>{});

    assert(batch_dists.size() == 1);
    assert(approx_equal(batch_dists[0], single_dist));

    std::cout << "  ✓ Consistency check passed" << std::endl;
}

void test_batch_4x_parity() {
    std::cout << "Testing 4-vector batched L2/IP parity across dims and counts..." << std::endl;

    const std::vector<std::size_t> dims = {0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 100, 384, 768, 1024};
    const std::vector<std::size_t> counts = {0, 1, 3, 4, 5, 7, 8, 13};

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> fdist(-5.0f, 5.0f);
    std::uniform_int_distribution<int> idist(-127, 127);

    // Float parity across counts (exercising 4x loop + 1x tail) and dims
    for (const std::size_t dim : dims) {
        const std::size_t n = (dim <= 33) ? 13 : 9;
        std::vector<float> query(dim);
        for (float& x : query) {
            x = fdist(rng);
        }

        std::vector<std::vector<float>> db(n, std::vector<float>(dim));
        std::vector<std::span<const float>> db_spans;
        std::vector<float> db_flat;
        db_flat.reserve(n * dim);
        for (std::size_t i = 0; i < n; ++i) {
            for (float& x : db[i]) {
                x = fdist(rng);
            }
            db_spans.emplace_back(db[i]);
            db_flat.insert(db_flat.end(), db[i].begin(), db[i].end());
        }

        auto l2_sq_s = batch::batch_l2_squared(std::span<const float>(query),
                                               std::span<const std::span<const float>>(db_spans));
        auto l2_sq_c = batch::batch_l2_squared_contiguous(
            std::span<const float>(query), std::span<const float>(db_flat), n, dim);
        auto l2_d_s = batch::batch_distance(std::span<const float>(query),
                                            std::span<const std::span<const float>>(db_spans),
                                            L2Metric<float>{});
        auto l2_d_c = batch::batch_distance_contiguous(
            std::span<const float>(query), std::span<const float>(db_flat), n, dim,
            L2Metric<float>{});
        auto ip_s = batch::batch_inner_product(std::span<const float>(query),
                                               std::span<const std::span<const float>>(db_spans));
        auto ip_c = batch::batch_inner_product_contiguous(
            std::span<const float>(query), std::span<const float>(db_flat), n, dim);
        auto ip_d_s = batch::batch_distance(std::span<const float>(query),
                                            std::span<const std::span<const float>>(db_spans),
                                            InnerProductMetric<float>{});
        auto ip_d_c = batch::batch_distance_contiguous(
            std::span<const float>(query), std::span<const float>(db_flat), n, dim,
            InnerProductMetric<float>{});

        for (std::size_t i = 0; i < n; ++i) {
            const float ref_l2_sq =
                l2_squared_distance_float(std::span<const float>(query), db_spans[i]);
            const float ref_l2 = std::sqrt(ref_l2_sq);
            const float ref_ip =
                inner_product_distance_float(std::span<const float>(query), db_spans[i]);
            const float tol_sq = 1e-4f * std::max(1.0f, std::abs(ref_l2_sq));
            const float tol_l2 = 1e-4f * std::max(1.0f, std::abs(ref_l2));
            const float tol_ip = 1e-4f * std::max(1.0f, std::abs(ref_ip));

            assert(std::abs(l2_sq_s[i] - ref_l2_sq) <= tol_sq);
            assert(std::abs(l2_sq_c[i] - ref_l2_sq) <= tol_sq);
            assert(std::abs(l2_d_s[i] - ref_l2) <= tol_l2);
            assert(std::abs(l2_d_c[i] - ref_l2) <= tol_l2);
            assert(std::abs(ip_s[i] - ref_ip) <= tol_ip);
            assert(std::abs(ip_c[i] - ref_ip) <= tol_ip);
            assert(std::abs(ip_d_s[i] - ref_ip) <= tol_ip);
            assert(std::abs(ip_d_c[i] - ref_ip) <= tol_ip);
        }
    }

    // int8 parity across counts and dims (including [-127, 127] extremes)
    for (const std::size_t dim : dims) {
        const std::size_t n = (dim <= 33) ? 13 : 9;
        std::vector<std::int8_t> query(dim);
        for (std::int8_t& x : query) {
            x = static_cast<std::int8_t>(idist(rng));
        }

        std::vector<std::vector<std::int8_t>> db(n, std::vector<std::int8_t>(dim));
        std::vector<std::span<const std::int8_t>> db_spans;
        std::vector<std::int8_t> db_flat;
        db_flat.reserve(n * dim);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < dim; ++j) {
                if (i == 0) {
                    db[i][j] = 127;
                } else if (i == 1) {
                    db[i][j] = -127;
                } else {
                    db[i][j] = static_cast<std::int8_t>(idist(rng));
                }
            }
            db_spans.emplace_back(db[i]);
            db_flat.insert(db_flat.end(), db[i].begin(), db[i].end());
        }

        auto l2_sq_s = batch::batch_l2_squared(
            std::span<const std::int8_t>(query),
            std::span<const std::span<const std::int8_t>>(db_spans));
        auto l2_sq_c = batch::batch_l2_squared_contiguous(
            std::span<const std::int8_t>(query), std::span<const std::int8_t>(db_flat), n, dim);
        auto l2_d_s = batch::batch_distance(
            std::span<const std::int8_t>(query),
            std::span<const std::span<const std::int8_t>>(db_spans), L2Metric<std::int8_t>{});
        auto l2_d_c = batch::batch_distance_contiguous(
            std::span<const std::int8_t>(query), std::span<const std::int8_t>(db_flat), n, dim,
            L2Metric<std::int8_t>{});
        auto ip_s = batch::batch_inner_product(
            std::span<const std::int8_t>(query),
            std::span<const std::span<const std::int8_t>>(db_spans));
        auto ip_c = batch::batch_inner_product_contiguous(
            std::span<const std::int8_t>(query), std::span<const std::int8_t>(db_flat), n, dim);
        auto ip_d_s = batch::batch_distance(
            std::span<const std::int8_t>(query),
            std::span<const std::span<const std::int8_t>>(db_spans),
            InnerProductMetric<std::int8_t>{});
        auto ip_d_c = batch::batch_distance_contiguous(
            std::span<const std::int8_t>(query), std::span<const std::int8_t>(db_flat), n, dim,
            InnerProductMetric<std::int8_t>{});

        for (std::size_t i = 0; i < n; ++i) {
            std::int64_t ref_sq = 0;
            std::int64_t ref_dot = 0;
            for (std::size_t j = 0; j < dim; ++j) {
                const std::int64_t qv = query[j];
                const std::int64_t dv = db[i][j];
                const std::int64_t diff = qv - dv;
                ref_sq += diff * diff;
                ref_dot += qv * dv;
            }
            const float ref_l2_sq = static_cast<float>(ref_sq);
            const float ref_l2 = std::sqrt(ref_l2_sq);
            const float ref_ip = 1.0f - static_cast<float>(ref_dot);
            const float tol_sq = 1e-5f * std::max(1.0f, ref_l2_sq);
            const float tol_l2 = 1e-4f * std::max(1.0f, ref_l2);
            const float tol_ip = 1e-5f * std::max(1.0f, std::abs(ref_ip));

            assert(std::abs(l2_sq_s[i] - ref_l2_sq) <= tol_sq);
            assert(std::abs(l2_sq_c[i] - ref_l2_sq) <= tol_sq);
            assert(std::abs(l2_d_s[i] - ref_l2) <= tol_l2);
            assert(std::abs(l2_d_c[i] - ref_l2) <= tol_l2);
            assert(std::abs(ip_s[i] - ref_ip) <= tol_ip);
            assert(std::abs(ip_c[i] - ref_ip) <= tol_ip);
            assert(std::abs(ip_d_s[i] - ref_ip) <= tol_ip);
            assert(std::abs(ip_d_c[i] - ref_ip) <= tol_ip);
        }
    }

    // Exercise edge counts (0, 1, 3, 4, 5, 7, 8, 13) explicitly
    for (const std::size_t n : counts) {
        constexpr std::size_t dim = 33;
        std::vector<float> q(dim, 1.0f);
        std::vector<float> flat(n * dim, 2.0f);
        auto res = batch::batch_l2_squared_contiguous(
            std::span<const float>(q), std::span<const float>(flat), n, dim);
        assert(res.size() == n);
        for (std::size_t i = 0; i < n; ++i) {
            assert(approx_equal(res[i], static_cast<float>(dim)));
        }
    }

    std::cout << "  ✓ 4-vector batched L2/IP parity passed" << std::endl;
}

void test_batch_int8_overflow_boundaries() {
    std::cout << "Testing batch int8 L2 and dot4 overflow boundaries (dims 33024..131073)..."
              << std::endl;

    const std::vector<std::size_t> dims = {33024, 33025, 33040, 131071, 131072, 131073};
    for (const std::size_t dim : dims) {
        std::vector<std::int8_t> neg128(dim, static_cast<std::int8_t>(-128));
        std::vector<std::int8_t> pos127(dim, static_cast<std::int8_t>(127));
        std::vector<std::int8_t> zeros(dim, static_cast<std::int8_t>(0));

        // 5 vectors: exercises both the 4x SIMD loop and the 1x tail
        std::vector<std::span<const std::int8_t>> db_spans = {
            std::span<const std::int8_t>(pos127), std::span<const std::int8_t>(pos127),
            std::span<const std::int8_t>(neg128), std::span<const std::int8_t>(zeros),
            std::span<const std::int8_t>(pos127)};

        std::vector<std::int8_t> db_flat;
        db_flat.reserve(5 * dim);
        for (const auto& s : db_spans) {
            db_flat.insert(db_flat.end(), s.begin(), s.end());
        }

        const float expected_max_sq =
            static_cast<float>(static_cast<std::int64_t>(dim) * 65025LL);
        const float expected_zero_sq =
            static_cast<float>(static_cast<std::int64_t>(dim) * 16384LL);

        auto l2_sq_s = batch::batch_l2_squared(
            std::span<const std::int8_t>(neg128),
            std::span<const std::span<const std::int8_t>>(db_spans));
        auto l2_sq_c = batch::batch_l2_squared_contiguous(
            std::span<const std::int8_t>(neg128), std::span<const std::int8_t>(db_flat), 5, dim);
        auto l2_d_s = batch::batch_distance(
            std::span<const std::int8_t>(neg128),
            std::span<const std::span<const std::int8_t>>(db_spans), L2Metric<std::int8_t>{});
        auto l2_d_c = batch::batch_distance_contiguous(
            std::span<const std::int8_t>(neg128), std::span<const std::int8_t>(db_flat), 5, dim,
            L2Metric<std::int8_t>{});

        const float expected_sq[5] = {expected_max_sq, expected_max_sq, 0.0f, expected_zero_sq,
                                      expected_max_sq};
        for (std::size_t i = 0; i < 5; ++i) {
            assert(std::isfinite(l2_sq_s[i]) && l2_sq_s[i] == expected_sq[i]);
            assert(std::isfinite(l2_sq_c[i]) && l2_sq_c[i] == expected_sq[i]);
            const float exp_d = std::sqrt(expected_sq[i]);
            const float tol = 1e-5f * std::max(1.0f, exp_d);
            assert(std::isfinite(l2_d_s[i]) && std::abs(l2_d_s[i] - exp_d) <= tol);
            assert(std::isfinite(l2_d_c[i]) && std::abs(l2_d_c[i] - exp_d) <= tol);
        }

        // Verify dot4_i8 exact int64_t output with -128 vs -128 across overflow boundary
        std::int64_t dots[4] = {-1, -1, -1, -1};
        sqlite_vec_cpp::simd::dot4_i8(neg128.data(), neg128.data(), pos127.data(), neg128.data(),
                                      zeros.data(), dim, dots);
        assert(dots[0] == static_cast<std::int64_t>(dim) * 16384LL && dots[0] > 0);
        assert(dots[1] == static_cast<std::int64_t>(dim) * (-16256LL) && dots[1] < 0);
        assert(dots[2] == static_cast<std::int64_t>(dim) * 16384LL && dots[2] > 0);
        assert(dots[3] == 0);
    }

    std::cout << "  ✓ batch int8 overflow-boundary tests passed" << std::endl;
}

int main() {
    std::cout << "Running batch distance tests...\n" << std::endl;

    test_batch_basic();
    test_batch_contiguous();
    test_batch_top_k();
    test_batch_filtered();
    test_batch_int8();
    test_batch_consistency();
    test_batch_4x_parity();
    test_batch_int8_overflow_boundaries();

    std::cout << "\nAll batch distance tests passed!" << std::endl;
    return 0;
}
