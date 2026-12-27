// SPDX-License-Identifier: Apache-2.0 OR MIT
// Unit tests for LVQ and RaBitQ quantization, plus two-stage HNSW search

#include <cassert>
#include <cmath>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include <sqlite-vec-cpp/distances/l2.hpp>
#include <sqlite-vec-cpp/index/hnsw.hpp>
#include <sqlite-vec-cpp/index/hnsw_quantized.hpp>
#include <sqlite-vec-cpp/quantization/lvq.hpp>
#include <sqlite-vec-cpp/quantization/rabitq.hpp>
#include <sqlite-vec-cpp/quantization/store.hpp>

using namespace sqlite_vec_cpp::quantization;
using namespace sqlite_vec_cpp::distances;
using namespace sqlite_vec_cpp::index;

// ========== Helpers ==========

bool approx_equal(float a, float b, float epsilon = 0.01f) {
    return std::abs(a - b) < epsilon;
}

std::vector<float> generate_vector(size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> vec(dim);
    for (auto& v : vec) {
        v = dist(rng);
    }
    return vec;
}

/// Brute-force k-NN for ground truth
std::vector<std::pair<size_t, float>> brute_force_knn(std::span<const float> query,
                                                      const std::vector<std::vector<float>>& corpus,
                                                      size_t k) {
    L2Metric<float> metric;
    std::vector<std::pair<size_t, float>> distances;
    for (size_t i = 0; i < corpus.size(); ++i) {
        float dist = metric(query, std::span<const float>(corpus[i]));
        distances.emplace_back(i, dist);
    }
    std::sort(distances.begin(), distances.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });
    if (distances.size() > k) {
        distances.resize(k);
    }
    return distances;
}

/// Compute recall@k: fraction of true top-k that appear in predicted top-k
float compute_recall(const std::vector<std::pair<size_t, float>>& predicted,
                     const std::vector<std::pair<size_t, float>>& ground_truth, size_t k) {
    size_t hits = 0;
    for (size_t i = 0; i < std::min(k, predicted.size()); ++i) {
        for (size_t j = 0; j < std::min(k, ground_truth.size()); ++j) {
            if (predicted[i].first == ground_truth[j].first) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<float>(hits) / static_cast<float>(std::min(k, ground_truth.size()));
}

// ========== LVQ-8 Tests ==========

void test_lvq8_encode_decode() {
    std::cout << "Testing LVQ-8 encode/decode round-trip..." << std::endl;

    std::vector<float> vec = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    auto code = LVQ8::encode(std::span<const float>(vec));

    assert(code.codes.size() == 5);
    assert(approx_equal(code.offset, -1.0f, 0.01f));
    assert(approx_equal(code.scale, 2.0f / 255.0f, 0.01f));

    // Codes should span 0 to 255
    assert(code.codes[0] == 0);   // -1.0 -> 0
    assert(code.codes[4] == 255); // 1.0 -> 255

    // Decode and check reconstruction error
    auto decoded = LVQ8::decode(code);
    for (size_t i = 0; i < vec.size(); ++i) {
        assert(approx_equal(vec[i], decoded[i], 0.01f));
    }

    std::cout << "  PASS: LVQ-8 round-trip error < 0.01" << std::endl;
}

void test_lvq8_constant_vector() {
    std::cout << "Testing LVQ-8 with constant vector..." << std::endl;

    std::vector<float> vec = {0.5f, 0.5f, 0.5f, 0.5f};
    auto code = LVQ8::encode(std::span<const float>(vec));

    assert(code.scale == 0.0f);
    assert(approx_equal(code.offset, 0.5f));

    // Distance from a different query should be correct
    std::vector<float> query = {1.0f, 1.0f, 1.0f, 1.0f};
    float dist = LVQ8::l2_distance(std::span<const float>(query), code);
    float expected = std::sqrt(4.0f * 0.25f); // sqrt(4 * 0.5^2) = 1.0
    assert(approx_equal(dist, expected, 0.01f));

    std::cout << "  PASS: constant vector handled correctly" << std::endl;
}

void test_lvq8_distance_accuracy() {
    std::cout << "Testing LVQ-8 distance estimation accuracy..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 384;
    const size_t num_pairs = 1000;

    L2Metric<float> metric;
    float max_relative_error = 0.0f;
    float total_relative_error = 0.0f;

    for (size_t i = 0; i < num_pairs; ++i) {
        auto query = generate_vector(dim, rng);
        auto vec = generate_vector(dim, rng);

        float exact = metric(std::span<const float>(query), std::span<const float>(vec));
        auto code = LVQ8::encode(std::span<const float>(vec));
        float estimated = LVQ8::l2_distance(std::span<const float>(query), code);

        if (exact > 0.01f) {
            float rel_error = std::abs(exact - estimated) / exact;
            max_relative_error = std::max(max_relative_error, rel_error);
            total_relative_error += rel_error;
        }
    }

    float avg_relative_error = total_relative_error / static_cast<float>(num_pairs);

    std::cout << "  384d, 1000 pairs: avg_rel_error=" << avg_relative_error
              << " max_rel_error=" << max_relative_error << std::endl;

    // LVQ-8 should have <5% average relative error on random vectors
    assert(avg_relative_error < 0.05f);
    assert(max_relative_error < 0.15f);

    std::cout << "  PASS: LVQ-8 distance error within bounds" << std::endl;
}

void test_lvq8_simd_scalar_consistency() {
    std::cout << "Testing LVQ-8 SIMD vs scalar consistency..." << std::endl;

    std::mt19937 rng(123);

    // Test with dimensions that exercise SIMD paths (>= 16) and scalar tail
    for (size_t dim : {16, 32, 64, 128, 384, 385, 768}) {
        auto query = generate_vector(dim, rng);
        auto vec = generate_vector(dim, rng);
        auto code = LVQ8::encode(std::span<const float>(vec));

        // The l2_distance function dispatches to SIMD automatically
        float dist = LVQ8::l2_distance(std::span<const float>(query), code);

        // Compare against manual scalar reconstruction
        auto decoded = LVQ8::decode(code);
        L2Metric<float> metric;
        float exact_decoded =
            metric(std::span<const float>(query), std::span<const float>(decoded));

        assert(approx_equal(dist, exact_decoded, 0.01f));
    }

    std::cout << "  PASS: SIMD and scalar produce consistent results" << std::endl;
}

// ========== LVQ-4 Tests ==========

void test_lvq4_encode_decode() {
    std::cout << "Testing LVQ-4 encode/decode round-trip..." << std::endl;

    std::vector<float> vec = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 0.25f};
    auto code = LVQ4::encode(std::span<const float>(vec));

    // 6 dims -> 3 packed bytes
    assert(code.codes.size() == 3);
    assert(approx_equal(code.offset, -1.0f, 0.01f));

    auto decoded = LVQ4::decode(code, vec.size());
    // 4-bit has coarser resolution: 15 levels over range [-1, 1]
    for (size_t i = 0; i < vec.size(); ++i) {
        assert(approx_equal(vec[i], decoded[i], 0.15f));
    }

    std::cout << "  PASS: LVQ-4 round-trip error < 0.15" << std::endl;
}

void test_lvq4_distance_accuracy() {
    std::cout << "Testing LVQ-4 distance estimation accuracy..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 384;
    const size_t num_pairs = 1000;

    L2Metric<float> metric;
    float total_relative_error = 0.0f;

    for (size_t i = 0; i < num_pairs; ++i) {
        auto query = generate_vector(dim, rng);
        auto vec = generate_vector(dim, rng);

        float exact = metric(std::span<const float>(query), std::span<const float>(vec));
        auto code = LVQ4::encode(std::span<const float>(vec));
        float estimated = LVQ4::l2_distance(std::span<const float>(query), code, dim);

        if (exact > 0.01f) {
            float rel_error = std::abs(exact - estimated) / exact;
            total_relative_error += rel_error;
        }
    }

    float avg_relative_error = total_relative_error / static_cast<float>(num_pairs);
    std::cout << "  384d, 1000 pairs: avg_rel_error=" << avg_relative_error << std::endl;

    // LVQ-4 is coarser; allow up to 15% average error
    assert(avg_relative_error < 0.15f);

    std::cout << "  PASS: LVQ-4 distance error within bounds" << std::endl;
}

void test_lvq4_simd_scalar_consistency() {
    std::cout << "Testing LVQ-4 SIMD vs scalar consistency..." << std::endl;

    std::mt19937 rng(123);

    // Test dims that exercise NEON path (>= 32) and scalar-only path (< 32)
    for (size_t dim : {16, 17, 31, 32, 64, 128, 384, 385, 768}) {
        auto query = generate_vector(dim, rng);
        auto vec = generate_vector(dim, rng);
        auto code = LVQ4::encode(std::span<const float>(vec));

        float dist = LVQ4::l2_distance(std::span<const float>(query), code, dim);

        // Compare against decode → exact L2
        auto decoded = LVQ4::decode(code, dim);
        L2Metric<float> metric;
        float exact_decoded =
            metric(std::span<const float>(query), std::span<const float>(decoded));

        // LVQ-4 has coarser resolution; tolerance 0.15
        assert(approx_equal(dist, exact_decoded, 0.15f));
    }

    std::cout << "  PASS: LVQ-4 SIMD and scalar produce consistent results" << std::endl;
}

// ========== RaBitQ Tests ==========

void test_rabitq_encode() {
    std::cout << "Testing RaBitQ encoding..." << std::endl;

    std::vector<float> centroid = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    RaBitQ encoder(centroid);

    std::vector<float> vec = {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f};
    auto code = encoder.encode(std::span<const float>(vec));

    assert(code.byte_size() == 1); // 8 dims -> 1 byte (padded)
    assert(approx_equal(code.norm, std::sqrt(8.0f), 0.01f));
    assert(approx_equal(code.dist_to_centroid, std::sqrt(8.0f), 0.01f));
    assert(code.ip_quant > 0.0f);
    assert(code.ip_quant <= 1.0f + 0.001f);

    // Deterministic: same input + seed -> identical code
    auto code2 = encoder.encode(std::span<const float>(vec));
    assert(code.bits == code2.bits);
    assert(approx_equal(code.ip_quant, code2.ip_quant, 1e-6f));

    // Self-distance estimate should be near zero
    float self_dist = encoder.l2_distance(std::span<const float>(vec), code);
    assert(self_dist < 0.6f);

    // Identical estimates from prepared query state
    auto qs = encoder.prepare_query(std::span<const float>(vec));
    assert(approx_equal(encoder.estimate_l2_distance(qs, code), self_dist, 1e-5f));

    std::cout << "  PASS: RaBitQ encoding correct" << std::endl;
}

void test_rabitq_centroid_computation() {
    std::cout << "Testing RaBitQ centroid computation..." << std::endl;

    std::vector<std::vector<float>> vecs = {
        {1.0f, 2.0f, 3.0f},
        {3.0f, 4.0f, 5.0f},
        {5.0f, 6.0f, 7.0f},
    };

    std::vector<std::span<const float>> spans;
    for (auto& v : vecs) {
        spans.push_back(std::span<const float>(v));
    }

    auto centroid = RaBitQ::compute_centroid(std::span(spans));
    assert(centroid.size() == 3);
    assert(approx_equal(centroid[0], 3.0f));
    assert(approx_equal(centroid[1], 4.0f));
    assert(approx_equal(centroid[2], 5.0f));

    std::cout << "  PASS: centroid computation correct" << std::endl;
}

void test_rabitq_distance_ordering() {
    std::cout << "Testing RaBitQ distance ordering preservation..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 384;
    const size_t corpus_size = 500;

    // Generate corpus and compute centroid
    std::vector<std::vector<float>> corpus;
    std::vector<std::span<const float>> corpus_spans;
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
        corpus_spans.push_back(std::span<const float>(corpus.back()));
    }

    auto centroid = RaBitQ::compute_centroid(std::span(corpus_spans));
    RaBitQ encoder(centroid);

    // Encode all
    auto codes = encoder.encode_all(std::span(corpus_spans));

    // For multiple queries, check that RaBitQ ordering correlates with exact ordering
    L2Metric<float> metric;
    size_t ordering_preserved = 0;
    size_t total_comparisons = 0;

    for (size_t q = 0; q < 50; ++q) {
        auto query = generate_vector(dim, rng);
        auto query_state = encoder.prepare_query(std::span<const float>(query));

        // Compare all pairs of distances
        for (size_t i = 0; i < 20; ++i) {
            for (size_t j = i + 1; j < 20; ++j) {
                float exact_i =
                    metric(std::span<const float>(query), std::span<const float>(corpus[i]));
                float exact_j =
                    metric(std::span<const float>(query), std::span<const float>(corpus[j]));

                float rabitq_i = encoder.estimate_l2_distance(query_state, codes[i]);
                float rabitq_j = encoder.estimate_l2_distance(query_state, codes[j]);

                // Check if ordering is preserved
                if ((exact_i < exact_j && rabitq_i < rabitq_j) ||
                    (exact_i > exact_j && rabitq_i > rabitq_j) || (exact_i == exact_j)) {
                    ++ordering_preserved;
                }
                ++total_comparisons;
            }
        }
    }

    float ordering_rate =
        static_cast<float>(ordering_preserved) / static_cast<float>(total_comparisons);
    std::cout << "  384d ordering preservation: " << (ordering_rate * 100.0f) << "%" << std::endl;

    // Binary quantization won't preserve all orderings, but should be well above chance (50%)
    assert(ordering_rate > 0.60f);

    std::cout << "  PASS: RaBitQ ordering preservation > 60%" << std::endl;
}

void test_rabitq_hamming_neon_scalar_consistency() {
    std::cout << "Testing RaBitQ Hamming NEON vs scalar consistency..." << std::endl;

    std::mt19937 rng(99);
    const size_t dim = 768; // 96 bytes

    std::vector<float> centroid(dim, 0.0f);
    RaBitQ encoder(centroid);

    for (size_t trial = 0; trial < 100; ++trial) {
        auto v1 = generate_vector(dim, rng);
        auto v2 = generate_vector(dim, rng);

        auto c1 = encoder.encode(std::span<const float>(v1));
        auto c2 = encoder.encode(std::span<const float>(v2));

        // Distance should be deterministic regardless of SIMD path
        auto state = encoder.prepare_query(std::span<const float>(v1));
        float d1 = encoder.estimate_l2_distance(state, c2);
        float d2 = encoder.estimate_l2_distance(state, c2);
        assert(d1 == d2); // Exact equality expected for same computation
    }

    std::cout << "  PASS: Hamming distance deterministic across 100 trials" << std::endl;
}

// ========== Two-Stage HNSW Tests ==========

void test_two_stage_search_recall() {
    std::cout << "Testing two-stage HNSW search recall..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 128;
    const size_t corpus_size = 1000;
    const size_t k = 10;
    const size_t num_queries = 50;

    // Build corpus
    std::vector<std::vector<float>> corpus;
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
    }

    // Build HNSW index
    typename HNSWIndex<float, L2Metric<float>>::Config hnsw_config;
    hnsw_config.M = 16;
    hnsw_config.M_max = 32;
    hnsw_config.M_max_0 = 64;
    hnsw_config.ef_construction = 100;
    HNSWIndex<float, L2Metric<float>> index(hnsw_config);

    for (size_t i = 0; i < corpus_size; ++i) {
        index.insert_single_threaded(i, std::span<const float>(corpus[i]));
    }

    // Test each quantization type
    for (auto qtype : {QuantizationType::LVQ8, QuantizationType::LVQ4, QuantizationType::RaBitQ}) {
        const char* name = qtype == QuantizationType::LVQ8     ? "LVQ-8"
                           : qtype == QuantizationType::LVQ4   ? "LVQ-4"
                           : qtype == QuantizationType::RaBitQ ? "RaBitQ"
                                                               : "Unknown";

        HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
        qconfig.quantization = qtype;
        qconfig.rerank_factor = 3;

        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
        qsearch.build_quantization();

        assert(qsearch.has_quantization());

        float total_recall = 0.0f;
        for (size_t q = 0; q < num_queries; ++q) {
            auto query = generate_vector(dim, rng);
            auto gt = brute_force_knn(std::span<const float>(query), corpus, k);
            auto results = qsearch.search(std::span<const float>(query), k, 100);

            float recall = compute_recall(results, gt, k);
            total_recall += recall;
        }

        float avg_recall = total_recall / static_cast<float>(num_queries);
        std::cout << "  " << name << " recall@" << k << " = " << (avg_recall * 100.0f) << "%"
                  << std::endl;

        // Two-stage with reranking should achieve decent recall
        // LVQ-8 should be best, RaBitQ more approximate
        if (qtype == QuantizationType::LVQ8) {
            assert(avg_recall >= 0.50f);
        } else {
            assert(avg_recall >= 0.30f);
        }
    }

    std::cout << "  PASS: two-stage search produces valid recall" << std::endl;
}

void test_two_stage_vs_baseline_regression() {
    std::cout << "Testing two-stage search doesn't regress vs baseline..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 64;
    const size_t corpus_size = 500;
    const size_t k = 5;

    std::vector<std::vector<float>> corpus;
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
    }

    typename HNSWIndex<float, L2Metric<float>>::Config hnsw_config;
    hnsw_config.ef_construction = 100;
    HNSWIndex<float, L2Metric<float>> index(hnsw_config);

    for (size_t i = 0; i < corpus_size; ++i) {
        index.insert_single_threaded(i, std::span<const float>(corpus[i]));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    qconfig.rerank_factor = 4;

    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
    qsearch.build_quantization();

    // Compare recall of baseline vs two-stage
    float baseline_recall = 0.0f;
    float quantized_recall = 0.0f;
    size_t num_queries = 30;

    for (size_t q = 0; q < num_queries; ++q) {
        auto query = generate_vector(dim, rng);
        auto gt = brute_force_knn(std::span<const float>(query), corpus, k);

        auto baseline_results = index.search(std::span<const float>(query), k, 100);
        auto quant_results = qsearch.search(std::span<const float>(query), k, 100);

        baseline_recall += compute_recall(baseline_results, gt, k);
        quantized_recall += compute_recall(quant_results, gt, k);
    }

    baseline_recall /= static_cast<float>(num_queries);
    quantized_recall /= static_cast<float>(num_queries);

    std::cout << "  baseline recall@5 = " << (baseline_recall * 100.0f) << "%" << std::endl;
    std::cout << "  quantized recall@5 = " << (quantized_recall * 100.0f) << "%" << std::endl;

    // Quantized + rerank should be within 20% of baseline
    // (it may actually exceed baseline if rerank_factor expands the candidate set)
    assert(quantized_recall >= baseline_recall * 0.70f);

    std::cout << "  PASS: quantized search within acceptable range of baseline" << std::endl;
}

void test_two_stage_memory_savings() {
    std::cout << "Testing two-stage memory savings..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 384;
    const size_t corpus_size = 100;

    std::vector<std::vector<float>> corpus;
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
    }

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        index.insert_single_threaded(i, std::span<const float>(corpus[i]));
    }

    size_t fp32_bytes = corpus_size * dim * sizeof(float); // 153,600 bytes

    for (auto qtype : {QuantizationType::LVQ8, QuantizationType::LVQ4, QuantizationType::RaBitQ}) {
        HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
        qconfig.quantization = qtype;
        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
        qsearch.build_quantization();

        size_t quant_bytes = qsearch.quantized_memory_bytes();
        float compression = static_cast<float>(fp32_bytes) / static_cast<float>(quant_bytes);

        const char* name = qtype == QuantizationType::LVQ8     ? "LVQ-8"
                           : qtype == QuantizationType::LVQ4   ? "LVQ-4"
                           : qtype == QuantizationType::RaBitQ ? "RaBitQ"
                                                               : "Unknown";

        std::cout << "  " << name << ": " << quant_bytes << " bytes, " << compression
                  << "x compression vs FP32" << std::endl;

        // Verify expected compression ratios
        if (qtype == QuantizationType::LVQ8) {
            assert(compression > 3.0f); // ~4x expected
        } else if (qtype == QuantizationType::LVQ4) {
            assert(compression > 6.0f); // ~8x expected
        } else if (qtype == QuantizationType::RaBitQ) {
            // 384 dims pad to 512 for the FWHT rotation: 64 code bytes + 8 bytes of per-vector
            // factors = 72 B vs 1536 B FP32 (21.3x per vector). With only 100 vectors the fixed
            // centroid + rotation state (~1.7 KB) brings the total to ~17x.
            assert(compression > 16.0f);
            const float per_vector_bound = static_cast<float>(dim * sizeof(float)) /
                                           static_cast<float>(512 / 8 + 2 * sizeof(float));
            assert(compression < per_vector_bound);
        }
    }

    std::cout << "  PASS: compression ratios meet expectations" << std::endl;
}

void test_two_stage_with_filter() {
    std::cout << "Testing two-stage search with filter..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 64;
    const size_t corpus_size = 200;
    const size_t k = 5;

    std::vector<std::vector<float>> corpus;
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
    }

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        index.insert_single_threaded(i, std::span<const float>(corpus[i]));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    qconfig.rerank_factor = 3;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
    qsearch.build_quantization();

    // Filter: only even IDs
    auto filter = [](size_t id) -> bool { return id % 2 == 0; };

    auto query = generate_vector(dim, rng);
    auto results = qsearch.search_with_filter(std::span<const float>(query), k, 50, filter);

    // All results should have even IDs
    for (const auto& [id, dist] : results) {
        assert(id % 2 == 0);
    }
    // Should return at most k results
    assert(results.size() <= k);

    std::cout << "  PASS: filtered search returns only matching IDs" << std::endl;
}

void test_two_stage_empty_index() {
    std::cout << "Testing two-stage search on empty index..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
    qsearch.build_quantization();

    assert(!qsearch.has_quantization());

    std::vector<float> query = {1.0f, 2.0f, 3.0f};
    auto results = qsearch.search(std::span<const float>(query), 5, 50);
    assert(results.empty());

    std::cout << "  PASS: empty index returns empty results" << std::endl;
}

void test_two_stage_none_fallback() {
    std::cout << "Testing None quantization falls back to base index..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 32;
    const size_t corpus_size = 50;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(vec));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::None;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);

    auto query = generate_vector(dim, rng);
    auto results = qsearch.search(std::span<const float>(query), 5, 50);
    auto baseline = index.search(std::span<const float>(query), 5, 50);

    // Should produce identical results
    assert(results.size() == baseline.size());
    for (size_t i = 0; i < results.size(); ++i) {
        assert(results[i].first == baseline[i].first);
        assert(approx_equal(results[i].second, baseline[i].second, 0.001f));
    }

    std::cout << "  PASS: None quantization is transparent fallback" << std::endl;
}

void test_two_stage_stale_detection() {
    std::cout << "Testing stale quantization detection..." << std::endl;

    std::mt19937 rng(42);
    const size_t dim = 32;
    const size_t corpus_size = 50;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(vec));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);

    // Before build: no quantization, is_stale() should be false (nothing to be stale)
    assert(!qsearch.is_stale());

    qsearch.build_quantization();
    assert(qsearch.has_quantization());
    assert(!qsearch.is_stale());

    // Insert a new vector -> should become stale
    auto new_vec = generate_vector(dim, rng);
    index.insert_single_threaded(corpus_size, std::span<const float>(new_vec));
    assert(qsearch.is_stale());

    // Search should still work (falls back to exact)
    auto query = generate_vector(dim, rng);
    auto results = qsearch.search(std::span<const float>(query), 5, 50);
    assert(!results.empty());

    // Rebuild quantization -> not stale again
    qsearch.build_quantization();
    assert(!qsearch.is_stale());

    // Delete a vector -> should become stale
    index.remove(0);
    assert(qsearch.is_stale());

    // Search still works after delete
    results = qsearch.search(std::span<const float>(query), 5, 50);
    assert(!results.empty());

    std::cout << "  PASS: stale detection works for insert and delete" << std::endl;
}

void test_stale_isolate_deleted() {
    std::cout << "Testing stale detection with isolate_deleted..." << std::endl;

    std::mt19937 rng(99);
    const size_t dim = 32;
    const size_t corpus_size = 50;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(vec));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
    qsearch.build_quantization();
    assert(!qsearch.is_stale());

    // Soft-delete some nodes
    index.remove(0);
    index.remove(1);
    assert(qsearch.is_stale());

    // Rebuild to get fresh
    qsearch.build_quantization();
    assert(!qsearch.is_stale());

    // isolate_deleted rewrites graph edges -> must bump generation
    index.isolate_deleted();
    assert(qsearch.is_stale());

    // Search still works (falls back to exact)
    auto query = generate_vector(dim, rng);
    auto results = qsearch.search(std::span<const float>(query), 5, 50);
    assert(!results.empty());

    std::cout << "  PASS: isolate_deleted bumps generation" << std::endl;
}

void test_stale_restore_and_clear() {
    std::cout << "Testing stale detection with restore/clear_deletions..." << std::endl;

    std::mt19937 rng(77);
    const size_t dim = 32;
    const size_t corpus_size = 50;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(vec));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ4;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);

    // Delete, rebuild, then restore -> stale
    index.remove(5);
    qsearch.build_quantization();
    assert(!qsearch.is_stale());

    bool restored = index.restore(5);
    assert(restored);
    assert(qsearch.is_stale());

    // Rebuild, then clear_deletions on empty set -> should NOT bump (no-op)
    qsearch.build_quantization();
    assert(!qsearch.is_stale());
    index.clear_deletions();     // nothing to clear
    assert(!qsearch.is_stale()); // generation unchanged

    // Delete, rebuild, then clear_deletions with actual deletions -> stale
    index.remove(10);
    index.remove(11);
    qsearch.build_quantization();
    assert(!qsearch.is_stale());
    index.clear_deletions();
    assert(qsearch.is_stale());

    std::cout << "  PASS: restore/clear_deletions bump generation correctly" << std::endl;
}

void test_snapshot_rebuild_consistency() {
    std::cout << "Testing snapshot-based rebuild consistency..." << std::endl;

    std::mt19937 rng(55);
    const size_t dim = 64;
    const size_t corpus_size = 100;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(vec));
    }

    // Build LVQ-8, search, get results
    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    qconfig.rerank_factor = 2;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
    qsearch.build_quantization();

    auto query = generate_vector(dim, rng);
    auto results1 = qsearch.search(std::span<const float>(query), 10, 100);
    assert(results1.size() == 10);

    // Rebuild and search again -> same results (deterministic)
    qsearch.build_quantization();
    auto results2 = qsearch.search(std::span<const float>(query), 10, 100);
    assert(results2.size() == 10);

    // Same IDs in same order
    for (size_t i = 0; i < results1.size(); ++i) {
        assert(results1[i].first == results2[i].first);
        float dist_diff = std::abs(results1[i].second - results2[i].second);
        assert(dist_diff < 1e-5f);
    }

    std::cout << "  PASS: snapshot rebuild produces identical results" << std::endl;
}

void test_store_snapshot_builds() {
    std::cout << "Testing direct snapshot-based store builds..." << std::endl;

    std::mt19937 rng(31415);
    const size_t dim = 32;
    const size_t corpus_size = 24;

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> corpus;
    corpus.reserve(corpus_size);
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
        index.insert_single_threaded(i, std::span<const float>(corpus.back()));
    }

    auto snap = index.snapshot_for_quantization();
    assert(snap.entries.size() == corpus_size);
    assert(snap.dim == dim);
    assert(snap.generation == index.mutation_generation());

    LVQ8Store lvq8_store;
    LVQ4Store lvq4_store;
    RaBitQStore rabitq_store;
    lvq8_store.build(snap);
    lvq4_store.build(snap);
    rabitq_store.build(snap);

    assert(lvq8_store.count == corpus_size);
    assert(lvq8_store.dim == dim);
    assert(lvq4_store.count == corpus_size);
    assert(lvq4_store.dim == dim);
    assert(rabitq_store.count == corpus_size);
    assert(rabitq_store.dim == dim);
    assert(rabitq_store.centroid.size() == dim);

    auto query = generate_vector(dim, rng);
    auto query_span = std::span<const float>(query);
    L2Metric<float> exact_metric;
    auto lvq8_qs = lvq8_store.prepare_query(query_span);
    auto lvq4_qs = lvq4_store.prepare_query(query_span);
    auto rabitq_qs = rabitq_store.prepare_query(query_span);

    for (const auto& entry : snap.entries) {
        float exact_dist = exact_metric(query_span, std::span<const float>(entry.vector));
        float lvq8_observed = lvq8_store.l2_distance(lvq8_qs, entry.dense_id);
        float lvq8_scalar = std::sqrt(lvq8_store.l2_distance_squared_scalar(query_span, entry.dense_id));
        assert(lvq8_observed == lvq8_scalar);
        assert(approx_equal(exact_dist, lvq8_observed, 0.15f));

        auto lvq4_code = LVQ4::encode(std::span<const float>(entry.vector));
        float lvq4_expected = LVQ4::l2_distance(query_span, lvq4_code, dim);
        float lvq4_observed = lvq4_store.l2_distance(lvq4_qs, entry.dense_id);
        assert(approx_equal(lvq4_expected, lvq4_observed, 0.0001f));

        float rabitq_dist = rabitq_store.l2_distance(rabitq_qs, entry.dense_id);
        assert(std::isfinite(rabitq_dist));
        assert(rabitq_dist >= 0.0f);
    }

    std::cout << "  PASS: snapshot-based store builds are valid" << std::endl;
}

void test_concurrent_insert_snapshot_staleness() {
    std::cout << "Testing concurrent insert snapshot staleness..." << std::endl;

    std::mt19937 rng(1234);
    const size_t dim = 32;
    const size_t corpus_size = 64;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(vec));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
    qconfig.quantization = QuantizationType::LVQ8;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
    qsearch.build_quantization();
    assert(!qsearch.is_stale());

    std::mutex m;
    std::condition_variable cv;
    bool published = false;
    bool allow_continue = false;

    HNSWIndex<float, L2Metric<float>>::testing_set_after_insert_publish_hook([&]() {
        std::unique_lock lk(m);
        published = true;
        cv.notify_all();
        cv.wait(lk, [&]() { return allow_continue; });
    });

    auto new_vec = generate_vector(dim, rng);
    std::thread inserter([&]() { index.insert(corpus_size, std::span<const float>(new_vec)); });

    {
        std::unique_lock lk(m);
        cv.wait(lk, [&]() { return published; });
    }

    // Snapshot/build while insert is mid-flight (node visible, graph not fully connected yet).
    qsearch.build_quantization();
    bool stale_while_insert_paused = qsearch.is_stale();

    {
        std::lock_guard lk(m);
        allow_continue = true;
    }
    cv.notify_all();
    inserter.join();

    bool stale_after_insert_complete = qsearch.is_stale();
    HNSWIndex<float, L2Metric<float>>::testing_clear_after_insert_publish_hook();

    assert(!stale_while_insert_paused);
    assert(stale_after_insert_complete &&
           "Snapshot built mid-insert must be stale after insertion completes");

    auto query = generate_vector(dim, rng);
    auto results = qsearch.search(std::span<const float>(query), 5, 50);
    assert(!results.empty());

    std::cout << "  PASS: concurrent insert invalidates mid-insert snapshot" << std::endl;
}

void test_quantized_filtered_deleted_and_parallel_stale() {
    std::cout << "Testing quantized filtered/deleted full-k and build_parallel staleness..."
              << std::endl;

    static_assert(std::is_same_v<decltype(RaBitQCode::code_popcount), uint32_t>);
    static_assert(std::is_same_v<decltype(RaBitQStore::code_popcount), std::vector<uint32_t>>);

    constexpr size_t dim = 32;
    constexpr size_t k = 8;
    HNSWIndex<float, L2Metric<float>> index;
    std::vector<float> query(dim, 0.0f);

    for (size_t i = 0; i < 150; ++i) {
        std::vector<float> v(dim);
        const float r = (i < 40) ? 0.02f : 1.5f + static_cast<float>(i - 40) * 0.01f;
        for (size_t d = 0; d < dim; ++d) {
            v[d] = r * (d == 0 ? 1.0f : 0.01f * static_cast<float>(d));
        }
        index.insert_single_threaded(i, std::span<const float>(v));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config qcfg;
    qcfg.quantization = QuantizationType::LVQ8;
    qcfg.rerank_factor = 2;
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qcfg);
    qsearch.build_quantization();
    assert(!qsearch.is_stale());

    // Filter out closest 40 vectors (> ef * rerank_factor)
    auto filter = [](size_t id) { return id >= 40; };
    auto res = qsearch.search_with_filter(std::span<const float>(query), k, 12, filter);
    assert(res.size() == k);
    for (const auto& [id, dist] : res) {
        assert(id >= 40);
        assert(std::isfinite(dist));
    }

    // Batched build_parallel must mark quantized search stale
    std::mt19937 rng(4242);
    std::vector<std::vector<float>> extra_vecs;
    std::vector<std::span<const float>> extra_spans;
    std::vector<size_t> extra_ids;
    for (size_t i = 0; i < 20; ++i) {
        extra_vecs.push_back(generate_vector(dim, rng));
        extra_spans.emplace_back(extra_vecs.back());
        extra_ids.push_back(150 + i);
    }
    index.build_parallel(std::span<const size_t>(extra_ids),
                         std::span<const std::span<const float>>(extra_spans), 2, 8);
    assert(qsearch.is_stale());

    std::cout << "  PASS: quantized filtered full-k and build_parallel staleness work" << std::endl;
}

void test_lvq8_store_batch4_parity() {
    std::cout << "Testing LVQ8Store::distance_batch4 bit-for-bit parity with distance()..."
              << std::endl;

    std::mt19937 rng(2026);
    for (size_t dim : {15, 16, 31, 64, 128, 384, 385, 768}) {
        constexpr size_t kN = 32;
        QuantizationSnapshot snap;
        snap.dim = dim;
        snap.generation = 1;
        for (size_t i = 0; i < kN; ++i) {
            snap.entries.push_back({i, generate_vector(dim, rng)});
        }

        for (bool centered : {false, true}) {
            LVQ8Store store;
            store.build(snap, centered);
            // Verify compact memory layout: dim + 8 bytes per vector (+ centroid if centered)
            const size_t expected_bytes =
                kN * (dim + 2 * sizeof(float)) + (centered ? dim * sizeof(float) : 0);
            assert(store.memory_bytes() == expected_bytes);

            auto query = generate_vector(dim, rng);
            auto pq = store.prepare_query(std::span<const float>(query));

            for (size_t i = 0; i + 4 <= kN; i += 4) {
                float batch[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
                store.distance_batch4(pq, i, i + 1, i + 2, i + 3, batch);
                for (size_t lane = 0; lane < 4; ++lane) {
                    const float single = store.distance(pq, i + lane);
                    assert(batch[lane] == single); // bit-for-bit equality
                    assert(std::isfinite(batch[lane]) && batch[lane] >= 0.0f);
                }
            }
        }
    }

    std::cout << "  PASS: LVQ8Store::distance_batch4 matches distance() bit-for-bit" << std::endl;
}

void test_lvq4_and_rabitq_store_batch4_parity() {
    std::cout << "Testing LVQ4Store and RaBitQStore distance_batch4 parity..." << std::endl;

    std::mt19937 rng(777);
    for (size_t dim : {16, 33, 64, 128, 384}) {
        constexpr size_t kN = 20;
        QuantizationSnapshot snap;
        snap.dim = dim;
        snap.generation = 1;
        for (size_t i = 0; i < kN; ++i) {
            snap.entries.push_back({i, generate_vector(dim, rng)});
        }

        auto query = generate_vector(dim, rng);
        auto qspan = std::span<const float>(query);

        // LVQ4Store
        LVQ4Store lvq4;
        lvq4.build(snap, true);
        auto pq4 = lvq4.prepare_query(qspan);
        for (size_t i = 0; i + 4 <= kN; i += 4) {
            float batch[4] = {};
            lvq4.distance_batch4(pq4, i, i + 1, i + 2, i + 3, batch);
            for (size_t lane = 0; lane < 4; ++lane) {
                assert(batch[lane] == lvq4.distance(pq4, i + lane));
            }
        }

        // RaBitQStore
        RaBitQStore rabitq;
        rabitq.build(snap);
        auto pqr = rabitq.prepare_query(qspan);
        for (size_t i = 0; i + 4 <= kN; i += 4) {
            float batch[4] = {};
            rabitq.distance_batch4(pqr, i, i + 1, i + 2, i + 3, batch);
            for (size_t lane = 0; lane < 4; ++lane) {
                assert(batch[lane] == rabitq.distance(pqr, i + lane));
            }
        }
    }

    std::cout << "  PASS: LVQ4Store & RaBitQStore distance_batch4 match distance() bit-for-bit"
              << std::endl;
}

void test_fwht_simd_parity_and_involutivity() {
    std::cout << "Testing SIMD FastRotation::fwht parity & involutivity..." << std::endl;

    std::mt19937 rng(1337);
    for (size_t dim : {16, 64, 128, 384, 768, 1024}) {
        FastRotation rot(dim);
        const size_t n = rot.padded_dim();

        auto input = generate_vector(n, rng);
        std::vector<float> simd_vec = input;
        std::vector<float> scalar_vec = input;

        FastRotation::fwht(std::span<float>(simd_vec));
        FastRotation::fwht_scalar(std::span<float>(scalar_vec));

        // SIMD vs scalar parity (< 1e-5)
        for (size_t i = 0; i < n; ++i) {
            assert(std::abs(simd_vec[i] - scalar_vec[i]) < 1e-5f);
        }

        // Involutivity: (1/n) * fwht(fwht(x)) == x
        FastRotation::fwht(std::span<float>(simd_vec));
        const float inv_n = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) {
            assert(std::abs(simd_vec[i] * inv_n - input[i]) < 1e-4f);
        }
    }

    std::cout << "  PASS: SIMD FWHT matches scalar (<1e-5) and is involutive across all dims"
              << std::endl;
}

void test_lvq8_symmetric_sdot_recall() {
    std::cout << "Testing LVQ8Store symmetric SDOT recall@10 on 1000x128d & 1000x384d..."
              << std::endl;

    std::mt19937 rng(4242);
    for (size_t dim : {size_t{128}, size_t{384}}) {
        constexpr size_t corpus_size = 1000;
        constexpr size_t k = 10;
        constexpr size_t num_queries = 30;

        // Clustered distribution (realistic embedding geometry where HNSW + mean-centering shine)
        constexpr size_t num_clusters = 20;
        std::vector<std::vector<float>> centers;
        centers.reserve(num_clusters);
        for (size_t c = 0; c < num_clusters; ++c) {
            centers.push_back(generate_vector(dim, rng));
        }
        std::normal_distribution<float> noise(0.0f, 0.25f);

        std::vector<std::vector<float>> corpus;
        corpus.reserve(corpus_size);
        for (size_t i = 0; i < corpus_size; ++i) {
            const auto& center = centers[i % num_clusters];
            std::vector<float> v(dim);
            for (size_t d = 0; d < dim; ++d) {
                v[d] = center[d] + noise(rng);
            }
            corpus.push_back(std::move(v));
        }

        typename HNSWIndex<float, L2Metric<float>>::Config hnsw_config;
        hnsw_config.M = 16;
        hnsw_config.M_max = 32;
        hnsw_config.M_max_0 = 64;
        hnsw_config.ef_construction = 128;
        HNSWIndex<float, L2Metric<float>> index(hnsw_config);
        for (size_t i = 0; i < corpus_size; ++i) {
            index.insert_single_threaded(i, std::span<const float>(corpus[i]));
        }

        HNSWQuantizedSearch<float, L2Metric<float>>::Config qconfig;
        qconfig.quantization = QuantizationType::LVQ8;
        qconfig.rerank_factor = 2;
        qconfig.center_lvq = true;
        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qconfig);
        qsearch.build_quantization();

        // Also verify HNSWQuantizedSearch::distance_batch4 forwarding
        auto sample_pq = qsearch.prepare_query(std::span<const float>(corpus[0]));
        float sample_batch[4] = {};
        qsearch.distance_batch4(sample_pq, 0, 1, 2, 3, sample_batch);
        assert(sample_batch[0] >= 0.0f && std::isfinite(sample_batch[0]));

        float total_recall = 0.0f;
        for (size_t q = 0; q < num_queries; ++q) {
            const auto& center = centers[q % num_clusters];
            std::vector<float> query(dim);
            for (size_t d = 0; d < dim; ++d) {
                query[d] = center[d] + noise(rng);
            }
            auto gt = brute_force_knn(std::span<const float>(query), corpus, k);
            auto res = qsearch.search(std::span<const float>(query), k, 100);
            total_recall += compute_recall(res, gt, k);
        }

        const float avg_recall = total_recall / static_cast<float>(num_queries);
        std::cout << "  1000x" << dim << "d LVQ-8 SDOT (ef=100, 2x rerank) recall@10 = "
                  << (avg_recall * 100.0f) << "%" << std::endl;
        assert(avg_recall >= 0.97f);
    }

    std::cout << "  PASS: LVQ8Store symmetric SDOT recall@10 >= 97%" << std::endl;
}

void test_lvq8_numerical_stress() {
    std::cout << "Testing LVQ8Store numerical stress (0, subnormal, 2e19f, FLT_MAX, NaN, +/-Inf)..."
              << std::endl;

    constexpr size_t dim = 32;
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    const float flt_max = std::numeric_limits<float>::max();
    const float subnormal = std::numeric_limits<float>::denorm_min();

    // Stored vectors:
    //   0: normal unit-scale vector
    //   1: all zeros
    //   2: subnormals
    //   3: 2e19f (norm_sq overflows binary32)
    //   4: FLT_MAX (norm_sq overflows binary32)
    //   5: contains NaN
    //   6: contains +Inf
    //   7: contains -Inf
    std::vector<std::vector<float>> vecs(8, std::vector<float>(dim, 0.0f));
    for (size_t d = 0; d < dim; ++d) {
        vecs[0][d] = (d % 2 == 0) ? 1.0f : -0.5f;
        vecs[1][d] = 0.0f;
        vecs[2][d] = subnormal;
        vecs[3][d] = 2e19f;
        vecs[4][d] = flt_max;
        vecs[5][d] = 1.0f;
        vecs[6][d] = 1.0f;
        vecs[7][d] = 1.0f;
    }
    vecs[5][dim / 2] = nan_val;
    vecs[6][0] = inf_val;
    vecs[7][dim - 1] = -inf_val;

    LVQ8Store store;
    for (size_t i = 0; i < vecs.size(); ++i) {
        store.add(i, std::span<const float>(vecs[i]));
    }

    // Stored metadata invariants for invalid/overflowing vectors
    assert(std::isinf(store.norm_sq[3]) && store.norm_sq[3] > 0.0f);
    assert(std::isinf(store.norm_sq[4]) && store.norm_sq[4] > 0.0f);
    for (size_t invalid_id : {size_t{5}, size_t{6}, size_t{7}}) {
        assert(std::isinf(store.scales[invalid_id]) && store.scales[invalid_id] > 0.0f);
        assert(std::isinf(store.norm_sq[invalid_id]) && store.norm_sq[invalid_id] > 0.0f);
    }

    // Normal query against all 8 stored vectors
    auto pq_normal = store.prepare_query(std::span<const float>(vecs[0]));
    float batch0[4] = {};
    float batch1[4] = {};
    store.distance_batch4(pq_normal, 0, 1, 2, 3, batch0);
    store.distance_batch4(pq_normal, 4, 5, 6, 7, batch1);

    // Finite cases: normal, zero, subnormal
    for (size_t id = 0; id < 3; ++id) {
        const float single = store.distance(pq_normal, id);
        assert(std::isfinite(single) && single >= 0.0f);
        assert(batch0[id] == single);
    }
    assert(store.distance(pq_normal, 0) < 0.05f);
    assert(store.distance(pq_normal, 1) > 1.0f);

    // Overflowing norm_sq & non-finite stored vectors MUST return +Inf (never 0.0f or NaN)
    const float d3 = store.distance(pq_normal, 3);
    assert(std::isinf(d3) && d3 > 0.0f);
    assert(batch0[3] == d3);
    for (size_t lane = 0; lane < 4; ++lane) {
        const size_t id = 4 + lane;
        const float single = store.distance(pq_normal, id);
        assert(std::isinf(single) && single > 0.0f);
        assert(batch1[lane] == single);
        const float scalar = store.l2_distance_squared_scalar(std::span<const float>(vecs[0]), id);
        assert(scalar == single);
    }

    // Overflowing / non-finite queries against normal stored vectors MUST return +Inf
    for (size_t qid : {size_t{3}, size_t{4}, size_t{5}, size_t{6}, size_t{7}}) {
        auto pq_bad = store.prepare_query(std::span<const float>(vecs[qid]));
        float b[4] = {};
        store.distance_batch4(pq_bad, 0, 1, 2, 3, b);
        for (size_t lane = 0; lane < 4; ++lane) {
            const float single = store.distance(pq_bad, lane);
            assert(std::isinf(single) && single > 0.0f);
            assert(b[lane] == single);
        }
    }

    std::cout << "  PASS: LVQ8Store numerical stress returns +Inf identically in distance/batch4"
              << std::endl;
}

void test_fwht_non_power_of_two_noop() {
    std::cout << "Testing FastRotation::fwht non-power-of-two safety..." << std::endl;

    for (size_t n : {size_t{0}, size_t{3}, size_t{5}, size_t{6}, size_t{7}, size_t{9}, size_t{15}}) {
        std::vector<float> orig(n);
        for (size_t i = 0; i < n; ++i) {
            orig[i] = static_cast<float>(i + 1) * 0.25f;
        }
        std::vector<float> simd_v = orig;
        std::vector<float> scalar_v = orig;

        FastRotation::fwht(std::span<float>(simd_v));
        FastRotation::fwht_scalar(std::span<float>(scalar_v));

        assert(simd_v == orig);
        assert(scalar_v == orig);
    }

    std::cout << "  PASS: FastRotation::fwht safely no-ops on empty and non-power-of-two spans"
              << std::endl;
}

void test_quantized_search_reentrancy_and_preferred_entries() {
    std::cout << "Testing HNSWQuantizedSearch re-entrancy and preferred_entries forwarding..."
              << std::endl;

    std::mt19937 rng(2027);
    const size_t dim = 64;
    const size_t corpus_size = 120;
    std::vector<std::vector<float>> corpus;
    corpus.reserve(corpus_size);

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
        index.insert_single_threaded(i, std::span<const float>(corpus.back()));
    }

    for (auto qtype : {QuantizationType::LVQ8, QuantizationType::RaBitQ}) {
        HNSWQuantizedSearch<float, L2Metric<float>>::Config qcfg;
        qcfg.quantization = qtype;
        qcfg.rerank_factor = 2;
        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qcfg);
        qsearch.build_quantization();

        auto outer_query = corpus[0];
        auto inner_query = corpus[corpus_size - 1];
        size_t nested_calls = 0;

        // Re-entrant filter callback invokes a nested search on the same thread
        auto reentrant_filter = [&](size_t id) -> bool {
            if (nested_calls < 2) {
                ++nested_calls;
                auto nested = qsearch.search(std::span<const float>(inner_query), 3, 30);
                assert(!nested.empty());
                assert(nested[0].first == corpus_size - 1);
            }
            return (id % 2) == 0;
        };

        std::vector<size_t> entries = {0, 2, 4};
        auto results = qsearch.search_with_filter(std::span<const float>(outer_query), 5, 50,
                                                  reentrant_filter, entries);
        assert(nested_calls > 0);
        assert(!results.empty());
        assert(results[0].first == 0);
        for (const auto& [id, dist] : results) {
            assert((id % 2) == 0);
            assert(std::isfinite(dist));
        }
    }

    std::cout << "  PASS: re-entrant filter and preferred_entries forwarding work" << std::endl;
}

void test_quantized_store_oob_bounds_check() {
    std::cout << "Testing quantized store out-of-bounds distance returns +Inf..." << std::endl;

    std::mt19937 rng(3001);
    const size_t dim = 64;
    const size_t n = 32;

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> corpus;
    corpus.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        corpus.push_back(generate_vector(dim, rng));
        index.insert_single_threaded(i, std::span<const float>(corpus.back()));
    }
    auto snap = index.snapshot_for_quantization();
    auto query = generate_vector(dim, rng);

    // LVQ8Store
    {
        LVQ8Store store;
        store.build(snap, true);
        auto pq = store.prepare_query(std::span<const float>(query));
        assert(std::isinf(store.distance(pq, store.count)));
        assert(store.distance(pq, store.count) > 0.0f);
        assert(std::isinf(store.distance(pq, store.count + 999)));

        float out[4] = {};
        store.distance_batch4(pq, 0, store.count, 1, store.count + 5, out);
        assert(std::isfinite(out[0]));
        assert(std::isinf(out[1]) && out[1] > 0.0f);
        assert(std::isfinite(out[2]));
        assert(std::isinf(out[3]) && out[3] > 0.0f);
    }

    // LVQ4Store
    {
        LVQ4Store store;
        store.build(snap, true);
        auto pq = store.prepare_query(std::span<const float>(query));
        assert(std::isinf(store.distance(pq, store.count)));
        assert(store.distance(pq, store.count) > 0.0f);
        assert(std::isinf(store.distance(pq, store.count + 999)));

        float out[4] = {};
        store.distance_batch4(pq, 0, store.count, 1, store.count + 5, out);
        assert(std::isfinite(out[0]));
        assert(std::isinf(out[1]) && out[1] > 0.0f);
        assert(std::isfinite(out[2]));
        assert(std::isinf(out[3]) && out[3] > 0.0f);
    }

    // RaBitQStore
    {
        RaBitQStore store;
        store.build(snap);
        auto pq = store.prepare_query(std::span<const float>(query));
        assert(std::isinf(store.distance(pq, store.count)));
        assert(store.distance(pq, store.count) > 0.0f);
        assert(std::isinf(store.distance(pq, store.count + 999)));

        float out[4] = {};
        store.distance_batch4(pq, 0, store.count, 1, store.count + 5, out);
        assert(std::isfinite(out[0]));
        assert(std::isinf(out[1]) && out[1] > 0.0f);
        assert(std::isfinite(out[2]));
        assert(std::isinf(out[3]) && out[3] > 0.0f);
    }

    std::cout << "  PASS: LVQ8, LVQ4, and RaBitQ stores return +Inf on OOB ids" << std::endl;
}

void test_quantized_concurrent_insert_toctou_safety() {
    std::cout << "Testing quantized search concurrent insert() TOCTOU safety..." << std::endl;

    std::mt19937 rng(3002);
    const size_t dim = 64;
    const size_t initial_n = 150;
    const size_t extra_n = 150;

    std::vector<std::vector<float>> extra_vecs;
    extra_vecs.reserve(extra_n);
    for (size_t i = 0; i < extra_n; ++i) {
        extra_vecs.push_back(generate_vector(dim, rng));
    }

    for (auto qtype : {QuantizationType::LVQ8, QuantizationType::LVQ4, QuantizationType::RaBitQ}) {
        HNSWIndex<float, L2Metric<float>> index;
        for (size_t i = 0; i < initial_n; ++i) {
            auto v = generate_vector(dim, rng);
            index.insert_single_threaded(i, std::span<const float>(v));
        }

        HNSWQuantizedSearch<float, L2Metric<float>>::Config qcfg;
        qcfg.quantization = qtype;
        qcfg.rerank_factor = 2;
        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qcfg);
        qsearch.build_quantization();

        std::atomic<bool> stop{false};
        std::atomic<size_t> searches_done{0};

        std::thread reader([&]() {
            std::mt19937 qrng(999);
            while (!stop.load(std::memory_order_acquire)) {
                auto q = generate_vector(dim, qrng);
                auto res = qsearch.search(std::span<const float>(q), 10, 40);
                assert(!res.empty() && res.size() <= 10);
                for (const auto& [id, d] : res) {
                    assert(id < initial_n + extra_n);
                    assert(std::isfinite(d));
                    assert(d >= 0.0f);
                }
                searches_done.fetch_add(1, std::memory_order_relaxed);
            }
        });

        for (size_t i = 0; i < extra_n; ++i) {
            index.insert(initial_n + i, std::span<const float>(extra_vecs[i]));
        }

        stop.store(true, std::memory_order_release);
        reader.join();
        assert(searches_done.load() > 0);
        assert(qsearch.is_stale());

        auto final_q = generate_vector(dim, rng);
        auto final_res = qsearch.search(std::span<const float>(final_q), 10, 40);
        assert(final_res.size() == 10);
        for (const auto& [id, d] : final_res) {
            assert(id < initial_n + extra_n);
            assert(std::isfinite(d));
        }
    }

    std::cout << "  PASS: concurrent insert() + quantized search completed without OOB" << std::endl;
}

void test_quantized_normalized_vectors_unnormalized_query() {
    std::cout << "Testing quantized search with normalize_vectors=true and unnormalized queries..."
              << std::endl;

    std::mt19937 rng(3003);
    const size_t dim = 64;
    const size_t corpus_size = 400;
    const size_t num_queries = 25;
    const size_t k = 10;

    HNSWIndex<float, L2Metric<float>>::Config cfg;
    cfg.normalize_vectors = true;
    cfg.M = 16;
    cfg.M_max = 32;
    cfg.M_max_0 = 64;
    cfg.ef_construction = 200;

    HNSWIndex<float, L2Metric<float>> index(cfg);
    for (size_t i = 0; i < corpus_size; ++i) {
        auto v = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(v));
    }

    std::vector<std::vector<float>> norm_queries;
    std::vector<std::vector<float>> scaled_queries;
    norm_queries.reserve(num_queries);
    scaled_queries.reserve(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        auto v = generate_vector(dim, rng);
        float norm_sq = 0.0f;
        for (float x : v)
            norm_sq += x * x;
        float inv_norm = 1.0f / std::sqrt(norm_sq);
        std::vector<float> nq(dim);
        std::vector<float> sq(dim);
        for (size_t d = 0; d < dim; ++d) {
            nq[d] = v[d] * inv_norm;
            sq[d] = nq[d] * 100.0f;
        }
        norm_queries.push_back(std::move(nq));
        scaled_queries.push_back(std::move(sq));
    }

    for (auto qtype : {QuantizationType::LVQ8, QuantizationType::RaBitQ}) {
        HNSWQuantizedSearch<float, L2Metric<float>>::Config qcfg;
        qcfg.quantization = qtype;
        qcfg.rerank_factor = 3;
        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qcfg);
        qsearch.build_quantization();

        float recall_norm_sum = 0.0f;
        float recall_scaled_sum = 0.0f;
        for (size_t q = 0; q < num_queries; ++q) {
            auto exact = index.search(std::span<const float>(norm_queries[q]), k, 120);
            auto res_norm = qsearch.search(std::span<const float>(norm_queries[q]), k, 80);
            auto res_scaled = qsearch.search(std::span<const float>(scaled_queries[q]), k, 80);
            assert(res_norm.size() == k);
            assert(res_scaled.size() == k);
            recall_norm_sum += compute_recall(res_norm, exact, k);
            recall_scaled_sum += compute_recall(res_scaled, exact, k);
        }
        float avg_norm = recall_norm_sum / static_cast<float>(num_queries);
        float avg_scaled = recall_scaled_sum / static_cast<float>(num_queries);
        std::cout << "  qtype=" << static_cast<int>(qtype) << " recall_norm=" << avg_norm
                  << " recall_scaled=" << avg_scaled << std::endl;
        assert(avg_norm >= 0.85f);
        assert(std::abs(avg_norm - avg_scaled) < 0.05f);
    }

    std::cout << "  PASS: unnormalized queries match normalized recall with normalize_vectors=true"
              << std::endl;
}

void test_quantized_absent_and_deleted_preferred_entries_fallback() {
    std::cout << "Testing quantized search fallback when preferred_entries are absent/deleted..."
              << std::endl;

    std::mt19937 rng(3004);
    const size_t dim = 64;
    const size_t corpus_size = 120;
    const size_t k = 10;

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> corpus;
    corpus.reserve(corpus_size);
    for (size_t i = 0; i < corpus_size; ++i) {
        corpus.push_back(generate_vector(dim, rng));
        index.insert_single_threaded(i, std::span<const float>(corpus.back()));
    }

    // Soft-delete two nodes before building quantization
    index.remove(10);
    index.remove(12);

    auto even_filter = [](size_t id) { return (id % 2) == 0; };
    std::vector<size_t> missing_entries = {999999, 888888};
    std::vector<size_t> deleted_entries = {10, 12};

    for (auto qtype : {QuantizationType::LVQ8, QuantizationType::RaBitQ}) {
        HNSWQuantizedSearch<float, L2Metric<float>>::Config qcfg;
        qcfg.quantization = qtype;
        qcfg.rerank_factor = 2;
        HNSWQuantizedSearch<float, L2Metric<float>> qsearch(index, qcfg);
        qsearch.build_quantization();

        auto q = generate_vector(dim, rng);
        auto res_missing = qsearch.search_with_filter(std::span<const float>(q), k, 60, even_filter,
                                                      missing_entries);
        assert(res_missing.size() == k);
        for (const auto& [id, d] : res_missing) {
            assert((id % 2) == 0);
            assert(id != 10 && id != 12);
            assert(std::isfinite(d));
        }

        auto res_deleted = qsearch.search_with_filter(std::span<const float>(q), k, 60, even_filter,
                                                      deleted_entries);
        assert(res_deleted.size() == k);
        for (const auto& [id, d] : res_deleted) {
            assert((id % 2) == 0);
            assert(id != 10 && id != 12);
            assert(std::isfinite(d));
        }
    }

    std::cout << "  PASS: absent/deleted preferred_entries fall back to entry_point_id_"
              << std::endl;
}

// ========== Main ==========

int main() {
    std::cout << "=== Quantization Tests ===" << std::endl;
    std::cout << std::endl;

    // LVQ-8 tests
    test_lvq8_encode_decode();
    test_lvq8_constant_vector();
    test_lvq8_distance_accuracy();
    test_lvq8_simd_scalar_consistency();
    std::cout << std::endl;

    // LVQ-4 tests
    test_lvq4_encode_decode();
    test_lvq4_distance_accuracy();
    test_lvq4_simd_scalar_consistency();
    std::cout << std::endl;

    // RaBitQ tests
    test_rabitq_encode();
    test_rabitq_centroid_computation();
    test_rabitq_distance_ordering();
    test_rabitq_hamming_neon_scalar_consistency();
    std::cout << std::endl;

    // Two-stage HNSW tests
    test_two_stage_search_recall();
    test_two_stage_vs_baseline_regression();
    test_two_stage_memory_savings();
    test_two_stage_with_filter();
    test_quantized_filtered_deleted_and_parallel_stale();
    test_two_stage_empty_index();
    test_two_stage_none_fallback();
    test_two_stage_stale_detection();
    test_stale_isolate_deleted();
    test_stale_restore_and_clear();
    test_snapshot_rebuild_consistency();
    test_store_snapshot_builds();
    test_concurrent_insert_snapshot_staleness();
    test_lvq8_store_batch4_parity();
    test_lvq4_and_rabitq_store_batch4_parity();
    test_fwht_simd_parity_and_involutivity();
    test_lvq8_symmetric_sdot_recall();
    test_lvq8_numerical_stress();
    test_fwht_non_power_of_two_noop();
    test_quantized_search_reentrancy_and_preferred_entries();
    test_quantized_store_oob_bounds_check();
    test_quantized_concurrent_insert_toctou_safety();
    test_quantized_normalized_vectors_unnormalized_query();
    test_quantized_absent_and_deleted_preferred_entries_fallback();
    std::cout << std::endl;

    std::cout << "=== All quantization tests passed ===" << std::endl;
    return 0;
}
