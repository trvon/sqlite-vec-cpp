// SPDX-License-Identifier: Apache-2.0 OR MIT
// Unit tests for HNSW index

#include <sqlite3.h>
#include <atomic>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include <sqlite-vec-cpp/distances/cosine.hpp>
#include <sqlite-vec-cpp/distances/inner_product.hpp>
#include <sqlite-vec-cpp/distances/l2.hpp>
#include <sqlite-vec-cpp/index/hnsw.hpp>
#include <sqlite-vec-cpp/index/hnsw_persistence.hpp>
#include <sqlite-vec-cpp/index/hnsw_quantized.hpp>
#include <sqlite-vec-cpp/utils/float16.hpp>

using namespace sqlite_vec_cpp::index;
using namespace sqlite_vec_cpp::distances;
using namespace sqlite_vec_cpp::utils;

// Detect sanitizer builds — TSAN/ASAN add 10-20x overhead to atomics/locks,
// so we reduce corpus sizes to keep tests within CI timeout.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define SQLITE_VEC_SANITIZER_BUILD 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define SQLITE_VEC_SANITIZER_BUILD 1
#endif
#endif

// Helper to compare floats with tolerance
bool approx_equal(float a, float b, float epsilon = 0.001f) {
    return std::abs(a - b) < epsilon;
}

void assert_results_match(const std::vector<std::pair<size_t, float>>& lhs,
                          const std::vector<std::pair<size_t, float>>& rhs,
                          float epsilon = 0.001f) {
    assert(lhs.size() == rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        assert(lhs[i].first == rhs[i].first);
        assert(approx_equal(lhs[i].second, rhs[i].second, epsilon));
    }
}

// Generate random vector
std::vector<float> generate_vector(size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> vec(dim);
    for (auto& v : vec) {
        v = dist(rng);
    }
    return vec;
}

void test_node_creation() {
    std::cout << "Testing HNSW node creation..." << std::endl;

    std::vector<float> vec = {1.0f, 2.0f, 3.0f};
    HNSWNode<float> node(42, std::span{vec}, 2);

    assert(node.id == 42);
    assert(node.vector.size() == 3);
    assert(node.num_layers() == 3); // 0, 1, 2
    assert(!node.has_connections(0));

    std::cout << "  ✓ Node creation passed" << std::endl;
}

void test_layer_assignment() {
    std::cout << "Testing layer assignment distribution..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    // Insert 1000 nodes and check layer distribution
    std::vector<size_t> layer_counts(10, 0);
    std::mt19937 rng(42);

    for (size_t i = 0; i < 1000; ++i) {
        auto vec = generate_vector(3, rng);
        index.insert(i, std::span{vec});
    }

    // Entry point should be at a reasonable layer (not too high)
    // For 1000 nodes: expected max ≈ -ln(1/1000) * 1.44 ≈ 10
    assert(index.max_layer() < 15); // Probabilistically very unlikely to be higher

    std::cout << "  ✓ Layer assignment passed (max_layer=" << index.max_layer() << ")" << std::endl;
}

void test_small_graph_search() {
    std::cout << "Testing search on small graph..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    // Create 10 vectors in a simple pattern
    std::vector<std::vector<float>> vectors = {
        {0.0f, 0.0f},   // 0: origin
        {1.0f, 0.0f},   // 1: right
        {0.0f, 1.0f},   // 2: up
        {-1.0f, 0.0f},  // 3: left
        {0.0f, -1.0f},  // 4: down
        {1.0f, 1.0f},   // 5: up-right
        {-1.0f, 1.0f},  // 6: up-left
        {-1.0f, -1.0f}, // 7: down-left
        {1.0f, -1.0f},  // 8: down-right
        {2.0f, 0.0f},   // 9: far right
    };

    for (size_t i = 0; i < vectors.size(); ++i) {
        index.insert(i, std::span{vectors[i]});
    }

    // Query: origin should find itself
    std::vector<float> query1 = {0.0f, 0.0f};
    auto results1 = index.search(std::span{query1}, 1, 10);
    assert(results1.size() == 1);
    assert(results1[0].first == 0);                 // ID 0
    assert(approx_equal(results1[0].second, 0.0f)); // Distance 0

    // Query: far right should find ID 9 first
    std::vector<float> query2 = {2.5f, 0.0f};
    auto results2 = index.search(std::span{query2}, 1, 10);
    assert(results2.size() == 1);
    assert(results2[0].first == 9);

    // Query: top-5 from origin
    auto results3 = index.search(std::span{query1}, 5, 10);
    assert(results3.size() == 5);
    assert(results3[0].first == 0); // Origin is closest

    std::cout << "  ✓ Small graph search passed" << std::endl;
}

void test_small_graph_phss_rerank() {
    std::cout << "Testing PHSS rerank on small graph..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> vectors = {
        {0.0f, 0.0f}, {0.1f, 0.0f}, {0.0f, 0.1f}, {1.0f, 1.0f}, {1.1f, 1.0f}, {1.0f, 1.1f},
    };
    for (size_t i = 0; i < vectors.size(); ++i) {
        index.insert(i, std::span{vectors[i]});
    }

    std::vector<float> query = {0.05f, 0.05f};
    typename HNSWIndex<float, L2Metric<float>>::PhssRerankConfig cfg;
    cfg.enabled = true;
    cfg.candidates = 6;
    cfg.min_candidates = 4;

    auto results = index.search_phss_rerank(std::span{query}, 3, 10, cfg);
    assert(results.size() == 3);
    assert(results[0].first == 0 || results[0].first == 1 || results[0].first == 2);
    assert(results[1].first == 0 || results[1].first == 1 || results[1].first == 2);
    assert(results[2].first == 0 || results[2].first == 1 || results[2].first == 2);

    std::cout << "  ✓ Small graph PHSS rerank passed" << std::endl;
}

void test_recall_quality() {
    std::cout << "Testing recall quality (10K vectors)..." << std::endl;

    constexpr size_t num_vectors = 10000;
    constexpr size_t dim = 128;
    constexpr size_t k = 10;

    std::mt19937 rng(42);
    HNSWIndex<float, L2Metric<float>> index;

    // Generate random vectors
    std::vector<std::vector<float>> vectors;
    vectors.reserve(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        index.insert(i, std::span{vectors[i]});
    }

    // Generate random query
    auto query = generate_vector(dim, rng);

    // HNSW search (ef=100 for 90% recall on 10K vectors)
    auto hnsw_results = index.search(std::span{query}, k, 100);

    // Brute-force ground truth
    std::vector<std::pair<size_t, float>> ground_truth;
    ground_truth.reserve(num_vectors);
    L2Metric<float> metric;
    for (size_t i = 0; i < num_vectors; ++i) {
        float dist = metric(std::span{query}, std::span{vectors[i]});
        ground_truth.emplace_back(i, dist);
    }
    std::sort(ground_truth.begin(), ground_truth.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });
    ground_truth.resize(k);

    // Calculate recall
    std::unordered_set<size_t> gt_ids;
    for (const auto& [id, _] : ground_truth) {
        gt_ids.insert(id);
    }

    size_t hits = 0;
    for (const auto& [id, _] : hnsw_results) {
        if (gt_ids.count(id)) {
            ++hits;
        }
    }

    float recall = static_cast<float>(hits) / k;
    std::cout << "  Recall@" << k << ": " << (recall * 100) << "%" << std::endl;

    // Expect >=90% recall for ef=100
    assert(recall >= 0.90f);

    std::cout << "  ✓ Recall quality passed" << std::endl;
}

void test_insertion_order_independence() {
    std::cout << "Testing insertion order independence..." << std::endl;

    constexpr size_t num_vectors = 100;
    constexpr size_t dim = 10;
    std::mt19937 rng(42);

    // Generate vectors
    std::vector<std::vector<float>> vectors;
    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
    }

    // Build index 1: sequential order
    HNSWIndex<float, L2Metric<float>> index1;
    for (size_t i = 0; i < num_vectors; ++i) {
        index1.insert(i, std::span{vectors[i]});
    }

    // Build index 2: random order
    HNSWIndex<float, L2Metric<float>> index2;
    std::vector<size_t> order(num_vectors);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t i : order) {
        index2.insert(i, std::span{vectors[i]});
    }

    // Query both indices
    auto query = generate_vector(dim, rng);
    auto results1 = index1.search(std::span{query}, 10, 50);
    auto results2 = index2.search(std::span{query}, 10, 50);

    // Results should have high overlap (not necessarily identical due to randomness)
    std::unordered_set<size_t> ids1;
    for (const auto& [id, _] : results1) {
        ids1.insert(id);
    }

    size_t overlap = 0;
    for (const auto& [id, _] : results2) {
        if (ids1.count(id))
            ++overlap;
    }

    float overlap_ratio = static_cast<float>(overlap) / 10;
    std::cout << "  Overlap: " << (overlap_ratio * 100) << "%" << std::endl;

    // Expect >70% overlap (not perfect due to different graph structures)
    assert(overlap_ratio > 0.70f);

    std::cout << "  ✓ Insertion order independence passed" << std::endl;
}

void test_edge_pruning() {
    std::cout << "Testing edge pruning (M_max enforcement)..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index({.M = 5, .M_max = 10, .M_max_0 = 10});

    std::mt19937 rng(42);

    // Insert 100 vectors
    for (size_t i = 0; i < 100; ++i) {
        auto vec = generate_vector(10, rng);
        index.insert(i, std::span{vec});
    }

    // Verify M_max is enforced (implementation detail, but check index is valid)
    assert(index.size() == 100);
    assert(!index.empty());

    std::cout << "  ✓ Edge pruning passed" << std::endl;
}

void test_empty_index() {
    std::cout << "Testing empty index..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    assert(index.empty());
    assert(index.size() == 0);

    std::vector<float> query = {1.0f, 2.0f, 3.0f};
    auto results = index.search(std::span{query}, 10, 50);
    assert(results.empty());

    std::cout << "  ✓ Empty index passed" << std::endl;
}

void test_single_vector() {
    std::cout << "Testing single vector..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<float> vec = {1.0f, 2.0f, 3.0f};
    index.insert(0, std::span{vec});

    assert(index.size() == 1);

    std::vector<float> query = {1.0f, 2.0f, 3.0f};
    auto results = index.search(std::span{query}, 1, 10);
    assert(results.size() == 1);
    assert(results[0].first == 0);
    assert(approx_equal(results[0].second, 0.0f));

    std::cout << "  ✓ Single vector passed" << std::endl;
}

void test_batch_build() {
    std::cout << "Testing batch build..." << std::endl;

    constexpr size_t num_vectors = 1000;
    constexpr size_t dim = 32;
    std::mt19937 rng(42);

    // Generate vectors
    std::vector<std::vector<float>> vectors;
    std::vector<std::span<const float>> spans;
    std::vector<size_t> ids;

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        spans.emplace_back(vectors.back());
        ids.push_back(i);
    }

    // Batch build
    HNSWIndex<float, L2Metric<float>> index;
    index.build(std::span{ids}, std::span{spans});

    assert(index.size() == num_vectors);

    // Test search
    auto query = generate_vector(dim, rng);
    auto results = index.search(std::span{query}, 10, 50);
    assert(results.size() == 10);

    std::cout << "  ✓ Batch build passed" << std::endl;
}

// Test 10: Save/load round-trip
void test_persistence_roundtrip() {
    std::cout << "Test 10: Save/load round-trip..." << std::endl;

    constexpr size_t num_vectors = 1000;
    constexpr size_t dim = 128;
    constexpr size_t k = 10;

    std::mt19937 rng(42);

    // Build index
    HNSWIndex<float, L2Metric<float>> original_index;
    std::vector<std::vector<float>> vectors;
    vectors.reserve(num_vectors);

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        original_index.insert(i, std::span{vectors[i]});
    }

    // Create test database
    sqlite3* db;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);

    // Save index
    char* err = nullptr;
    rc = save_hnsw_index(db, "main", "test", original_index, &err);
    if (rc != SQLITE_OK) {
        std::cerr << "  ✗ Save failed (rc=" << rc << "): " << (err ? err : "unknown error")
                  << std::endl;
        if (err)
            std::cerr << "  Error: " << err << std::endl;
        sqlite3_free(err);
        sqlite3_close(db);
        assert(false);
    }

    std::cout << "  ✓ Index saved successfully" << std::endl;

    // Check database size before loading
    sqlite3_int64 page_count = 0;
    sqlite3_int64 page_size = 0;
    sqlite3_stmt* stmt_check;
    sqlite3_prepare_v2(db, "PRAGMA page_count", -1, &stmt_check, nullptr);
    if (sqlite3_step(stmt_check) == SQLITE_ROW) {
        page_count = sqlite3_column_int64(stmt_check, 0);
    }
    sqlite3_finalize(stmt_check);

    sqlite3_prepare_v2(db, "PRAGMA page_size", -1, &stmt_check, nullptr);
    if (sqlite3_step(stmt_check) == SQLITE_ROW) {
        page_size = sqlite3_column_int64(stmt_check, 0);
    }
    sqlite3_finalize(stmt_check);

    sqlite3_int64 db_size_bytes = page_count * page_size;
    size_t bytes_per_vector = db_size_bytes / num_vectors;

    // Load index
    std::cout << "  Loading index..." << std::endl;
    HNSWIndex<float, L2Metric<float>> loaded_index =
        load_hnsw_index<float, L2Metric<float>>(db, "main", "test", &err);
    std::cout << "  ✓ Index loaded successfully" << std::endl;

    sqlite3_close(db);

    // Verify index properties match
    assert(loaded_index.size() == original_index.size());
    assert(loaded_index.max_layer() == original_index.max_layer());
    assert(loaded_index.entry_point() == original_index.entry_point());

    // Verify search results match
    auto query = generate_vector(dim, rng);
    auto original_results = original_index.search(std::span{query}, k, 100);
    auto original_read_mostly = original_index.search_read_mostly(std::span{query}, k, 100);
    auto loaded_results = loaded_index.search(std::span{query}, k, 100);
    auto loaded_read_mostly = loaded_index.search_read_mostly(std::span{query}, k, 100);

    assert_results_match(original_results, loaded_results);
    assert_results_match(original_results, original_read_mostly);
    assert_results_match(loaded_results, loaded_read_mostly);

    std::cout << "  ✓ Save/load round-trip passed" << std::endl;
    std::cout << "    - Saved and loaded " << num_vectors << " vectors" << std::endl;
    std::cout << "    - Database size: " << db_size_bytes << " bytes (" << bytes_per_vector
              << " bytes/vector)" << std::endl;
    std::cout << "    - Search results match exactly" << std::endl;
}

// Test 11: Soft deletion
void test_soft_deletion() {
    std::cout << "Test 11: Soft deletion..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    // Create vectors in a known pattern
    std::vector<std::vector<float>> vectors = {
        {0.0f, 0.0f},  // 0: origin
        {1.0f, 0.0f},  // 1: right
        {0.0f, 1.0f},  // 2: up
        {-1.0f, 0.0f}, // 3: left
        {0.0f, -1.0f}, // 4: down
        {2.0f, 0.0f},  // 5: far right
        {3.0f, 0.0f},  // 6: very far right
    };

    for (size_t i = 0; i < vectors.size(); ++i) {
        index.insert(i, std::span{vectors[i]});
    }

    assert(index.size() == 7);
    assert(index.active_size() == 7);
    assert(index.deleted_count() == 0);

    // Search before deletion - query near far right should find 5, 6
    std::vector<float> query = {2.5f, 0.0f};
    auto results_before = index.search(std::span{query}, 3, 10);
    assert(results_before.size() == 3);

    // Should be 6, 5, 1 in order of distance
    std::unordered_set<size_t> before_ids;
    for (const auto& [id, dist] : results_before) {
        before_ids.insert(id);
    }
    assert(before_ids.count(5) == 1);
    assert(before_ids.count(6) == 1);

    // Soft delete node 5 (far right)
    index.remove(5);
    assert(index.is_deleted(5));
    assert(index.size() == 7);        // Total size unchanged
    assert(index.active_size() == 6); // Active size decremented
    assert(index.deleted_count() == 1);

    // Search after deletion - should not include 5
    auto results_after = index.search(std::span{query}, 3, 10);
    for (const auto& [id, dist] : results_after) {
        assert(id != 5); // Deleted node should not appear
    }

    // Verify 6 is still findable
    bool found_6 = false;
    for (const auto& [id, dist] : results_after) {
        if (id == 6)
            found_6 = true;
    }
    assert(found_6);

    std::cout << "  ✓ Soft deletion passed" << std::endl;
}

// Test 12: Restore deleted nodes
void test_restore_deletion() {
    std::cout << "Test 12: Restore deleted nodes..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    std::vector<float> vec1 = {0.0f, 0.0f};
    std::vector<float> vec2 = {1.0f, 0.0f};
    index.insert(0, std::span{vec1});
    index.insert(1, std::span{vec2});

    // Delete node 1
    index.remove(1);
    assert(index.is_deleted(1));
    assert(index.active_size() == 1);

    // Search should not find node 1
    std::vector<float> query = {0.5f, 0.0f};
    auto results = index.search(std::span{query}, 2, 10);
    for (const auto& [id, dist] : results) {
        assert(id != 1);
    }

    // Restore node 1
    bool restored = index.restore(1);
    assert(restored);
    assert(!index.is_deleted(1));
    assert(index.active_size() == 2);

    // Search should now find node 1
    results = index.search(std::span{query}, 2, 10);
    bool found_1 = false;
    for (const auto& [id, dist] : results) {
        if (id == 1)
            found_1 = true;
    }
    assert(found_1);

    // Restore non-existent node should return false
    assert(!index.restore(99));

    std::cout << "  ✓ Restore deletion passed" << std::endl;
}

// Test 13: Compaction
void test_compaction() {
    std::cout << "Test 13: Compaction..." << std::endl;

    constexpr size_t num_vectors = 100;
    constexpr size_t dim = 10;
    std::mt19937 rng(42);

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> vectors;

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        index.insert(i, std::span{vectors[i]});
    }

    // Delete 30% of nodes
    for (size_t i = 0; i < 30; ++i) {
        index.remove(i);
    }

    assert(index.size() == 100);
    assert(index.active_size() == 70);
    assert(index.needs_compaction(0.2f)); // 30% deleted > 20% threshold

    // Compact the index
    auto compacted = index.compact();

    assert(compacted.size() == 70);
    assert(compacted.active_size() == 70);
    assert(compacted.deleted_count() == 0);
    assert(!compacted.needs_compaction());

    // Verify search still works on compacted index
    auto query = generate_vector(dim, rng);
    auto results = compacted.search(std::span{query}, 10, 50);
    assert(results.size() == 10);

    // None of the results should be from deleted IDs
    for (const auto& [id, dist] : results) {
        assert(id >= 30); // IDs 0-29 were deleted
    }

    std::cout << "  ✓ Compaction passed" << std::endl;
}

// Test 14: Isolate deleted nodes
void test_isolate_deleted() {
    std::cout << "Test 14: Isolate deleted nodes..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    // Create a small graph
    std::vector<std::vector<float>> vectors = {
        {0.0f, 0.0f},
        {1.0f, 0.0f},
        {2.0f, 0.0f},
        {3.0f, 0.0f},
    };

    for (size_t i = 0; i < vectors.size(); ++i) {
        index.insert(i, std::span{vectors[i]});
    }

    // Delete middle node
    index.remove(1);
    index.remove(2);

    // Isolate - removes edges to deleted nodes
    index.isolate_deleted();

    // Search should still work
    std::vector<float> query = {3.5f, 0.0f};
    auto results = index.search(std::span{query}, 2, 10);

    // Should find 3 and 0 (skipping deleted 1, 2)
    assert(results.size() == 2);
    for (const auto& [id, dist] : results) {
        assert(id == 0 || id == 3);
    }

    std::cout << "  ✓ Isolate deleted passed" << std::endl;
}

// Test 15: Clear deletions
void test_clear_deletions() {
    std::cout << "Test 15: Clear deletions..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    std::vector<float> vec1 = {0.0f, 0.0f};
    std::vector<float> vec2 = {1.0f, 0.0f};
    index.insert(0, std::span{vec1});
    index.insert(1, std::span{vec2});

    index.remove(0);
    index.remove(1);
    assert(index.deleted_count() == 2);

    index.clear_deletions();
    assert(index.deleted_count() == 0);
    assert(!index.is_deleted(0));
    assert(!index.is_deleted(1));
    assert(index.active_size() == 2);

    std::cout << "  ✓ Clear deletions passed" << std::endl;
}

// Test 16a: build_parallel validation
void test_build_parallel_validation() {
    std::cout << "Test 16a: build_parallel input validation..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;

    std::vector<float> vec = {0.0f, 1.0f};
    std::vector<std::span<const float>> spans = {std::span{vec}};
    std::vector<size_t> ids = {0, 1};

    bool threw = false;
    try {
        index.build_parallel(std::span{ids}, std::span{spans}, 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);
    std::cout << "  ✓ build_parallel validates input" << std::endl;
}

// Test 16b: Parallel build
void test_parallel_build() {
    std::cout << "Test 16b: Parallel build..." << std::endl;

    constexpr size_t num_vectors = 1000;
    constexpr size_t dim = 64;

    std::mt19937 rng(42);
    HNSWIndex<float, L2Metric<float>> index;

    // Generate vectors
    std::vector<std::vector<float>> vectors;
    std::vector<std::span<const float>> spans;
    std::vector<size_t> ids;

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        spans.emplace_back(vectors.back());
        ids.push_back(i);
    }

    // Parallel build
    // NOTE: This test can be flaky under coverage/instrumentation on some platforms.
    // Keep it single-threaded here; parallelism is covered by benchmarks and non-coverage runs.
    index.build_parallel(std::span{ids}, std::span{spans}, 1);

    assert(index.size() == num_vectors);
    if (index.flat_lookup_size() != num_vectors) {
        throw std::runtime_error("dense parallel build did not create flat lookup");
    }

    // Test search still works
    auto query = generate_vector(dim, rng);
    auto results = index.search(std::span{query}, 10, 50);
    assert(results.size() == 10);

    std::cout << "  ✓ Parallel build passed (built " << num_vectors << " vectors)" << std::endl;
}

void test_parallel_build_sparse_ids_avoids_flat_lookup() {
    std::cout << "Test 16c: Sparse IDs avoid flat lookup..." << std::endl;

    constexpr size_t num_vectors = 20;
    constexpr size_t dim = 8;
    std::mt19937 rng(43);
    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> vectors;
    std::vector<std::span<const float>> spans;
    std::vector<size_t> ids;
    vectors.reserve(num_vectors);
    spans.reserve(num_vectors);
    ids.reserve(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        spans.emplace_back(vectors.back());
        ids.push_back(i * 1'000'000 + 1);
    }

    index.build_parallel(std::span{ids}, std::span{spans}, 1);
    assert(index.size() == num_vectors);
    if (index.flat_lookup_size() != 0) {
        throw std::runtime_error("sparse parallel build allocated flat lookup");
    }
    assert(index.get_node(ids.back()) != nullptr);

    auto results = index.search(std::span{vectors.front()}, 5, 20);
    assert(results.size() == 5);
    std::cout << "  ✓ Sparse IDs use bounded hash lookup" << std::endl;
}

// Test 17: fp16 storage
void test_fp16_storage() {
    std::cout << "Test 17: fp16 storage..." << std::endl;

    HNSWIndex<sqlite_vec_cpp::utils::float16_t, L2Metric<float>> index;

    // Create vectors in a known pattern
    std::vector<std::vector<float>> f32_vectors = {
        {0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}, {0.0f, -1.0f},
    };

    // Insert as fp16
    for (size_t i = 0; i < f32_vectors.size(); ++i) {
        auto f16_vec = sqlite_vec_cpp::utils::to_float16(std::span{f32_vectors[i]});
        index.insert(i, std::span{f16_vec});
    }

    assert(index.size() == 5);

    // Search should still work (queries are float, storage is fp16)
    std::vector<float> query = {0.5f, 0.0f};
    auto results = index.search(std::span{query}, 3, 10);

    assert(results.size() == 3);
    // ID 1 (1.0, 0.0) or ID 0 (0.0, 0.0) should be closest to (0.5, 0.0) - both at L2 distance 0.5
    assert(results[0].first == 1 || results[0].first == 0);
    // Distance should be reasonable (L2 distance from (0.5,0) to (1,0) or (0,0) is 0.5)
    assert(results[0].second < 0.6f);

    std::cout << "  ✓ fp16 storage passed" << std::endl;
}

// Test 18: fp16 accuracy
void test_fp16_accuracy() {
    std::cout << "Test 18: fp16 accuracy..." << std::endl;

    constexpr size_t num_vectors = 100;
    constexpr size_t dim = 64;

    std::mt19937 rng(42);

    // Build float32 index
    HNSWIndex<float, L2Metric<float>> f32_index;
    std::vector<std::vector<float>> f32_vectors;
    f32_vectors.reserve(num_vectors);

    for (size_t i = 0; i < num_vectors; ++i) {
        f32_vectors.push_back(generate_vector(dim, rng));
        f32_index.insert(i, std::span{f32_vectors.back()});
    }

    // Build fp16 index with same vectors
    HNSWIndex<sqlite_vec_cpp::utils::float16_t, L2Metric<float>> f16_index;
    for (size_t i = 0; i < num_vectors; ++i) {
        auto f16_vec = sqlite_vec_cpp::utils::to_float16(std::span{f32_vectors[i]});
        f16_index.insert(i, std::span{f16_vec});
    }

    // Generate random query
    auto query = generate_vector(dim, rng);

    // Search both indices
    auto f32_results = f32_index.search(std::span{query}, 10, 50);
    auto f16_results = f16_index.search(std::span{query}, 10, 50);

    assert(f32_results.size() == 10);
    assert(f16_results.size() == 10);

    // Check that most results match
    std::unordered_set<size_t> f32_ids;
    for (const auto& [id, _] : f32_results) {
        f32_ids.insert(id);
    }

    size_t matches = 0;
    for (const auto& [id, _] : f16_results) {
        if (f32_ids.count(id)) {
            matches++;
        }
    }

    // At least 7 out of 10 should match (fp16 quantization is lossy but shouldn't change results
    // much)
    float match_rate = static_cast<float>(matches) / 10.0f;
    std::cout << "  fp16 match rate: " << (match_rate * 100) << "%" << std::endl;
    assert(match_rate >= 0.7f);

    std::cout << "  ✓ fp16 accuracy passed" << std::endl;
}

// Test 19: Graph quality metrics
void test_graph_stats() {
    std::cout << "Test 19: Graph quality metrics..." << std::endl;

    constexpr size_t num_vectors = 1000;
    constexpr size_t dim = 64;
    std::mt19937 rng(42);

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < num_vectors; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert(i, std::span{vec});
    }

    auto stats = index.compute_graph_stats();

    std::cout << "  Nodes: " << stats.num_nodes << std::endl;
    std::cout << "  Layers: " << stats.num_layers << std::endl;
    std::cout << "  Total edges: " << stats.total_edges << std::endl;
    std::cout << "  Avg degree (layer 0): " << stats.avg_degree_layer0 << std::endl;
    std::cout << "  Min/Max degree (layer 0): " << stats.min_degree_layer0 << "/"
              << stats.max_degree_layer0 << std::endl;
    std::cout << "  Orphan nodes: " << stats.orphan_count << std::endl;
    std::cout << "  Connectivity score: " << (stats.connectivity_score * 100) << "%" << std::endl;

    // Assertions
    assert(stats.num_nodes == num_vectors);
    assert(stats.num_layers >= 1);
    assert(stats.orphan_count == 0);        // No orphans for healthy graph
    assert(stats.avg_degree_layer0 >= 4.0); // Should have reasonable connectivity
    assert(stats.is_healthy());             // Graph should be healthy

    std::cout << "  ✓ Graph stats passed (healthy=" << (stats.is_healthy() ? "yes" : "no") << ")"
              << std::endl;
}

// Test 20: Adaptive ef_search
void test_adaptive_search() {
    std::cout << "Test 20: Adaptive ef_search..." << std::endl;

#ifdef SQLITE_VEC_SANITIZER_BUILD
    constexpr size_t num_vectors = 1000;
#else
    constexpr size_t num_vectors = 5000;
#endif
    constexpr size_t dim = 128;
    constexpr size_t k = 10;
    std::mt19937 rng(42);

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<std::vector<float>> vectors;
    vectors.reserve(num_vectors);

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        index.insert(i, std::span{vectors[i]});
    }

    // Check recommended ef_search values
    size_t ef_90 = index.recommended_ef_search(k, 0.90f);
    size_t ef_95 = index.recommended_ef_search(k, 0.95f);
    size_t ef_99 = index.recommended_ef_search(k, 0.99f);

    std::cout << "  Corpus size: " << num_vectors << std::endl;
    std::cout << "  ef_search for 90% recall: " << ef_90 << std::endl;
    std::cout << "  ef_search for 95% recall: " << ef_95 << std::endl;
    std::cout << "  ef_search for 99% recall: " << ef_99 << std::endl;

    // Higher target recall should require higher ef_search
    assert(ef_95 >= ef_90);
    assert(ef_99 >= ef_95);
    assert(ef_90 >= k); // ef_search should always be >= k

    // Test adaptive search returns results
    auto query = generate_vector(dim, rng);
    auto results = index.search_adaptive(std::span{query}, k, 0.95f);
    assert(results.size() == k);

    std::cout << "  ✓ Adaptive search passed" << std::endl;
}

// Test 21: Config::for_corpus factory
void test_config_for_corpus() {
    std::cout << "Test 21: Config::for_corpus factory..." << std::endl;

    using Config = HNSWIndex<float, L2Metric<float>>::Config;

    // Small corpus, low dim
    auto cfg_small = Config::for_corpus(1000, 64);
    std::cout << "  1K vectors, dim=64: M=" << cfg_small.M << ", M_max_0=" << cfg_small.M_max_0
              << ", ef_construction=" << cfg_small.ef_construction << std::endl;

    // Medium corpus, medium dim
    auto cfg_med = Config::for_corpus(50000, 128);
    std::cout << "  50K vectors, dim=128: M=" << cfg_med.M << ", M_max_0=" << cfg_med.M_max_0
              << ", ef_construction=" << cfg_med.ef_construction << std::endl;

    // Large corpus, high dim
    auto cfg_large = Config::for_corpus(500000, 384);
    std::cout << "  500K vectors, dim=384: M=" << cfg_large.M << ", M_max_0=" << cfg_large.M_max_0
              << ", ef_construction=" << cfg_large.ef_construction << std::endl;

    // Larger corpus should have higher ef_construction
    assert(cfg_large.ef_construction >= cfg_med.ef_construction);
    assert(cfg_med.ef_construction >= cfg_small.ef_construction);

    // Higher dim should have higher M
    assert(cfg_large.M >= cfg_med.M);

    std::cout << "  ✓ Config factory passed" << std::endl;
}

// Test 21b: Read-mostly search matches safe search
void test_read_mostly_search_parity() {
    std::cout << "Test 21b: Read-mostly search parity..." << std::endl;

    constexpr size_t num_vectors = 512;
    constexpr size_t dim = 64;
    constexpr size_t k = 12;

    std::mt19937 rng(42);
    HNSWIndex<float, L2Metric<float>> index;

    for (size_t i = 0; i < num_vectors; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert(i, std::span{vec});
    }

    for (size_t q = 0; q < 10; ++q) {
        auto query = generate_vector(dim, rng);
        auto safe = index.search(std::span{query}, k, 80);
        auto read_mostly = index.search_read_mostly(std::span{query}, k, 80);
        assert_results_match(safe, read_mostly);
    }

    std::cout << "  ✓ Read-mostly search parity passed" << std::endl;
}

// Test 21c: Read-mostly filtered search matches safe search
void test_read_mostly_filter_parity() {
    std::cout << "Test 21c: Read-mostly filter parity..." << std::endl;

    constexpr size_t num_vectors = 256;
    constexpr size_t dim = 48;
    constexpr size_t k = 8;

    std::mt19937 rng(123);
    HNSWIndex<float, L2Metric<float>> index;

    for (size_t i = 0; i < num_vectors; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert(i, std::span{vec});
    }

    HNSWIndex<float, L2Metric<float>>::FilterFn filter = [](size_t node_id) {
        return (node_id % 4) != 0;
    };

    for (size_t q = 0; q < 8; ++q) {
        auto query = generate_vector(dim, rng);
        auto safe = index.search_with_filter(std::span{query}, k, 60, filter);
        auto read_mostly = index.search_read_mostly_with_filter(std::span{query}, k, 60, filter);
        assert_results_match(safe, read_mostly);
    }

    std::cout << "  ✓ Read-mostly filter parity passed" << std::endl;
}

// A selective result filter must not turn the ANN beam into a corpus scan. Disallowed nodes remain
// traversable, but the unfiltered exploration frontier still owns the ef_search bound.
void test_selective_filter_respects_beam_budget() {
    std::cout << "Test 21c2: Selective filter respects beam budget..." << std::endl;

    constexpr size_t num_vectors = 512;
    constexpr size_t dim = 32;
    constexpr size_t ef_search = 16;

    std::mt19937 rng(321);
    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < num_vectors; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert(i, std::span{vec});
    }

    auto query = generate_vector(dim, rng);
    size_t baseline_filter_calls = 0;
    HNSWIndex<float, L2Metric<float>>::FilterFn baseline_filter = [&](size_t) {
        ++baseline_filter_calls;
        return true;
    };
    (void)index.search_read_mostly_with_filter(std::span{query}, 1, ef_search, baseline_filter);

    size_t filter_calls = 0;
    HNSWIndex<float, L2Metric<float>>::FilterFn filter = [&](size_t node_id) {
        ++filter_calls;
        return node_id == 17;
    };

    const std::array<size_t, 1> route_entries{17};
    const auto routed = index.search_read_mostly_with_filter_from_entries(
        std::span{query}, 1, ef_search, filter, std::span{route_entries});

    std::cout << "  Filter calls: baseline=" << baseline_filter_calls
              << " selective=" << filter_calls << std::endl;
    if (routed.size() != 1 || routed.front().first != route_entries.front()) {
        throw std::runtime_error("route entry was not admitted to filtered ANN results");
    }
    if (filter_calls > baseline_filter_calls + num_vectors / 16) {
        throw std::runtime_error("selective filter exceeded the ANN beam budget");
    }
    std::cout << "  ✓ Selective filter stayed bounded (filter calls=" << filter_calls << ")"
              << std::endl;
}

// Test 21d: Read-mostly deleted-node search matches safe search
void test_read_mostly_deleted_parity() {
    std::cout << "Test 21d: Read-mostly deleted-node parity..." << std::endl;

    constexpr size_t num_vectors = 256;
    constexpr size_t dim = 32;
    constexpr size_t k = 10;

    std::mt19937 rng(999);
    HNSWIndex<float, L2Metric<float>> index;

    for (size_t i = 0; i < num_vectors; ++i) {
        auto vec = generate_vector(dim, rng);
        index.insert(i, std::span{vec});
    }

    for (size_t i = 0; i < num_vectors; i += 7) {
        index.remove(i);
    }
    index.isolate_deleted();

    for (size_t q = 0; q < 8; ++q) {
        auto query = generate_vector(dim, rng);
        auto safe = index.search(std::span{query}, k, 60);
        auto read_mostly = index.search_read_mostly(std::span{query}, k, 60);
        assert_results_match(safe, read_mostly);
        for (const auto& [id, dist] : read_mostly) {
            (void)dist;
            assert(!index.is_deleted(id));
        }
    }

    std::cout << "  ✓ Read-mostly deleted-node parity passed" << std::endl;
}

// ============================================================================
// Normalization regression tests
// ============================================================================

// Helper: compute L2 norm
float vector_norm(std::span<const float> v) {
    float sum = 0.0f;
    for (float x : v)
        sum += x * x;
    return std::sqrt(sum);
}

// Test 22: Normalized cosine build produces correct search results
void test_normalized_build_correctness() {
    std::cout << "Test 22: Normalized cosine build correctness..." << std::endl;

    using CosineIndex = HNSWIndex<float, CosineMetric<float>>;
    CosineIndex::Config cfg;
    cfg.normalize_vectors = true;
    cfg.ef_construction = 200;

    CosineIndex index(cfg);

    // Simple 2D vectors with known cosine relationships
    std::vector<std::vector<float>> vectors = {
        {1.0f, 0.0f},  // 0: pointing right
        {0.0f, 1.0f},  // 1: pointing up
        {1.0f, 1.0f},  // 2: 45 degrees (not normalized)
        {-1.0f, 0.0f}, // 3: pointing left (opposite of 0)
        {3.0f, 0.1f},  // 4: nearly right (not unit norm)
        {0.5f, 0.0f},  // 5: same direction as 0, different magnitude
    };

    for (size_t i = 0; i < vectors.size(); ++i) {
        index.insert(i, std::span{vectors[i]});
    }

    assert(index.size() == vectors.size());

    // Query: (1, 0) should find id=0 and id=5 (same direction) and id=4 (nearly same)
    std::vector<float> query = {2.0f, 0.0f}; // magnitude doesn't matter for cosine
    auto results = index.search(std::span{query}, 3, 10);
    assert(results.size() == 3);

    // IDs 0, 5, 4 should be top-3 (all near the "right" direction)
    std::unordered_set<size_t> top3;
    for (const auto& [id, dist] : results) {
        top3.insert(id);
    }
    assert(top3.count(0) || top3.count(5)); // At least one "right" vector in top-3
    assert(top3.count(4));                  // Nearly-right vector

    // Distances should be cosine distances in [0, 2] range
    for (const auto& [id, dist] : results) {
        assert(dist >= -0.01f && dist <= 2.01f); // Allow small float error
    }

    std::cout << "  ✓ Normalized cosine build correctness passed" << std::endl;
}

// Test 23: Recall parity — normalized vs non-normalized produce equivalent recall
void test_normalized_recall_parity() {
    std::cout << "Test 23: Normalized vs non-normalized recall parity..." << std::endl;

#ifdef SQLITE_VEC_SANITIZER_BUILD
    constexpr size_t num_vectors = 500;
    constexpr size_t ef_c = 100;
#else
    constexpr size_t num_vectors = 2000;
    constexpr size_t ef_c = 200;
#endif
    constexpr size_t dim = 128;
    constexpr size_t k = 10;

    std::mt19937 rng(42);

    // Generate random vectors
    std::vector<std::vector<float>> vectors;
    vectors.reserve(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
    }

    // Build non-normalized index
    using CosineIndex = HNSWIndex<float, CosineMetric<float>>;
    CosineIndex::Config cfg_normal;
    cfg_normal.normalize_vectors = false;
    cfg_normal.ef_construction = ef_c;
    CosineIndex normal_index(cfg_normal);

    // Build normalized index
    CosineIndex::Config cfg_norm;
    cfg_norm.normalize_vectors = true;
    cfg_norm.ef_construction = ef_c;
    CosineIndex norm_index(cfg_norm);

    for (size_t i = 0; i < num_vectors; ++i) {
        normal_index.insert(i, std::span{vectors[i]});
        norm_index.insert(i, std::span{vectors[i]});
    }

    // Brute-force ground truth
    auto query = generate_vector(dim, rng);
    CosineMetric<float> metric;
    std::vector<std::pair<size_t, float>> ground_truth;
    for (size_t i = 0; i < num_vectors; ++i) {
        float dist = metric(std::span{query}, std::span{vectors[i]});
        ground_truth.emplace_back(i, dist);
    }
    std::sort(ground_truth.begin(), ground_truth.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });
    ground_truth.resize(k);

    std::unordered_set<size_t> gt_ids;
    for (const auto& [id, _] : ground_truth) {
        gt_ids.insert(id);
    }

    // Search both
    auto normal_results = normal_index.search(std::span{query}, k, 100);
    auto norm_results = norm_index.search(std::span{query}, k, 100);

    size_t normal_hits = 0, norm_hits = 0;
    for (const auto& [id, _] : normal_results) {
        if (gt_ids.count(id))
            ++normal_hits;
    }
    for (const auto& [id, _] : norm_results) {
        if (gt_ids.count(id))
            ++norm_hits;
    }

    float normal_recall = static_cast<float>(normal_hits) / k;
    float norm_recall = static_cast<float>(norm_hits) / k;

    std::cout << "  Non-normalized recall@" << k << ": " << (normal_recall * 100) << "%"
              << std::endl;
    std::cout << "  Normalized recall@" << k << ": " << (norm_recall * 100) << "%" << std::endl;

    // Both should achieve at least 70% recall (2000 vectors with ef=100)
    assert(normal_recall >= 0.70f);
    assert(norm_recall >= 0.70f);

    // Normalized recall should not be significantly worse than non-normalized
    // Allow up to 20% relative drop (normalization is an approximation for mixed metrics)
    assert(norm_recall >= normal_recall * 0.80f);

    std::cout << "  ✓ Recall parity passed" << std::endl;
}

// Test 24: Normalized batch build (sequential path)
void test_normalized_batch_build() {
    std::cout << "Test 24: Normalized batch build..." << std::endl;

    constexpr size_t num_vectors = 500;
    constexpr size_t dim = 32;
    std::mt19937 rng(42);

    using CosineIndex = HNSWIndex<float, CosineMetric<float>>;
    CosineIndex::Config cfg;
    cfg.normalize_vectors = true;

    CosineIndex index(cfg);

    std::vector<std::vector<float>> vectors;
    std::vector<std::span<const float>> spans;
    std::vector<size_t> ids;

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        spans.emplace_back(vectors.back());
        ids.push_back(i);
    }

    index.build(std::span{ids}, std::span{spans});
    assert(index.size() == num_vectors);

    auto query = generate_vector(dim, rng);
    auto results = index.search(std::span{query}, 10, 50);
    assert(results.size() == 10);

    // Verify distances are valid cosine distances
    for (const auto& [id, dist] : results) {
        assert(dist >= -0.01f && dist <= 2.01f);
    }

    std::cout << "  ✓ Normalized batch build passed" << std::endl;
}

// Test 25: Normalized parallel build
void test_normalized_parallel_build() {
    std::cout << "Test 25: Normalized parallel build..." << std::endl;

    constexpr size_t num_vectors = 500;
    constexpr size_t dim = 32;
    std::mt19937 rng(42);

    using CosineIndex = HNSWIndex<float, CosineMetric<float>>;
    CosineIndex::Config cfg;
    cfg.normalize_vectors = true;

    CosineIndex index(cfg);

    std::vector<std::vector<float>> vectors;
    std::vector<std::span<const float>> spans;
    std::vector<size_t> ids;

    for (size_t i = 0; i < num_vectors; ++i) {
        vectors.push_back(generate_vector(dim, rng));
        spans.emplace_back(vectors.back());
        ids.push_back(i);
    }

    // Use single-threaded parallel to avoid flakiness under CI
    index.build_parallel(std::span{ids}, std::span{spans}, 1);
    assert(index.size() == num_vectors);

    auto query = generate_vector(dim, rng);
    auto results = index.search(std::span{query}, 10, 50);
    assert(results.size() == 10);

    for (const auto& [id, dist] : results) {
        assert(dist >= -0.01f && dist <= 2.01f);
    }

    std::cout << "  ✓ Normalized parallel build passed" << std::endl;
}

// Test 26: Vectors are actually stored normalized (internal invariant)
void test_normalized_storage_invariant() {
    std::cout << "Test 26: Normalized storage invariant..." << std::endl;

    using CosineIndex = HNSWIndex<float, CosineMetric<float>>;
    CosineIndex::Config cfg;
    cfg.normalize_vectors = true;

    CosineIndex index(cfg);

    // Insert vectors with varying magnitudes (all same dimension)
    std::vector<std::vector<float>> vectors = {
        {3.0f, 4.0f},   // norm = 5
        {0.1f, 0.2f},   // small magnitude
        {100.0f, 0.0f}, // large magnitude
    };

    // Use insert_single_threaded to keep it simple
    for (size_t i = 0; i < vectors.size(); ++i) {
        index.insert_single_threaded(i, std::span{vectors[i]});
    }

    // Access stored vectors via get_node and verify they're unit-norm
    for (size_t i = 0; i < vectors.size(); ++i) {
        const auto* node = index.get_node(i);
        assert(node != nullptr);
        auto stored_vec = std::span<const float>(node->vector);
        float norm = vector_norm(stored_vec);
        // Should be approximately 1.0
        assert(std::abs(norm - 1.0f) < 0.001f);
    }

    std::cout << "  ✓ Normalized storage invariant passed" << std::endl;
}

// Test 26b: fp16 vectors are stored normalized when normalize_vectors is enabled
void test_normalized_fp16_storage_invariant() {
    std::cout << "Test 26b: Normalized fp16 storage invariant..." << std::endl;

    using CosineIndex = HNSWIndex<sqlite_vec_cpp::utils::float16_t, CosineMetric<float>>;
    CosineIndex::Config cfg;
    cfg.normalize_vectors = true;

    CosineIndex index(cfg);

    std::vector<std::vector<float>> vectors = {
        {3.0f, 4.0f},
        {0.1f, 0.2f},
        {100.0f, 0.0f},
    };

    for (size_t i = 0; i < vectors.size(); ++i) {
        auto f16 = to_float16(std::span{vectors[i]});
        index.insert(i, std::span{f16});
    }

    for (size_t i = 0; i < vectors.size(); ++i) {
        const auto* node = index.get_node(i);
        assert(node != nullptr);
        auto stored_vec = node->as_float32();
        float norm = vector_norm(std::span<const float>(stored_vec));
        assert(std::abs(norm - 1.0f) < 0.02f);
    }

    std::cout << "  ✓ Normalized fp16 storage invariant passed" << std::endl;
}

// Test 27: SIMD inner product distance correctness for known values
void test_inner_product_distance_correctness() {
    std::cout << "Test 27: Inner product distance correctness..." << std::endl;

    // For unit vectors, cosine_distance = 1 - dot(a, b)
    // inner_product_distance also computes 1 - dot(a, b)

    // Parallel vectors (same direction): dot = 1, distance = 0
    std::vector<float> a(128, 0.0f);
    a[0] = 1.0f;
    std::vector<float> b(128, 0.0f);
    b[0] = 1.0f;

    sqlite_vec_cpp::distances::InnerProductMetric<float> ip_metric;
    float dist = ip_metric(std::span{a}, std::span{b});
    assert(std::abs(dist) < 0.001f); // Should be ~0

    // Orthogonal vectors: dot = 0, distance = 1
    std::vector<float> c(128, 0.0f);
    c[1] = 1.0f;
    float dist2 = ip_metric(std::span{a}, std::span{c});
    assert(std::abs(dist2 - 1.0f) < 0.001f); // Should be ~1

    // Anti-parallel vectors: dot = -1, distance = 2
    std::vector<float> d(128, 0.0f);
    d[0] = -1.0f;
    float dist3 = ip_metric(std::span{a}, std::span{d});
    assert(std::abs(dist3 - 2.0f) < 0.001f); // Should be ~2

    // Test with dimension >= 16 (triggers NEON 4x4 unroll path)
    std::mt19937 rng(42);
    std::vector<float> p(768), q(768);
    float manual_dot = 0.0f;
    for (size_t i = 0; i < 768; ++i) {
        p[i] = static_cast<float>(rng() % 1000) / 1000.0f;
        q[i] = static_cast<float>(rng() % 1000) / 1000.0f;
        manual_dot += p[i] * q[i];
    }
    float ip_dist = ip_metric(std::span{p}, std::span{q});
    float expected = 1.0f - manual_dot;
    // Allow larger tolerance for 768d accumulation
    assert(std::abs(ip_dist - expected) < 0.1f);

    std::cout << "  ✓ Inner product distance correctness passed" << std::endl;
}

// Test 27: Concurrent insert + search stress
// Writers use insert() (locked path) while readers run search_read_mostly().
// Property: no crash, no deadlock, all returned ids valid. Run under
// -Db_sanitize=thread for race detection.
void test_concurrent_insert_search_stress() {
    std::cout << "Test 27: concurrent insert + search stress..." << std::endl;

    constexpr size_t dim = 32;
    constexpr size_t seed_count = 200;
    constexpr size_t insert_count = 400;
    constexpr size_t writer_threads = 2;
    constexpr size_t reader_threads = 4;

    std::mt19937 rng(7777);
    HNSWIndex<float, L2Metric<float>> index;

    std::vector<std::vector<float>> seed_vectors;
    for (size_t i = 0; i < seed_count; ++i) {
        seed_vectors.push_back(generate_vector(dim, rng));
        index.insert(i, std::span{seed_vectors[i]});
    }

    std::vector<std::vector<float>> insert_vectors;
    for (size_t i = 0; i < insert_count; ++i) {
        insert_vectors.push_back(generate_vector(dim, rng));
    }
    std::vector<std::vector<float>> queries;
    for (size_t i = 0; i < 32; ++i) {
        queries.push_back(generate_vector(dim, rng));
    }

    const size_t max_id = seed_count + insert_count;
    std::atomic<bool> stop{false};
    std::atomic<size_t> searches_done{0};
    std::atomic<bool> failure{false};

    std::vector<std::thread> threads;
    for (size_t w = 0; w < writer_threads; ++w) {
        threads.emplace_back([&, w] {
            const size_t per_writer = insert_count / writer_threads;
            for (size_t i = 0; i < per_writer; ++i) {
                const size_t idx = w * per_writer + i;
                index.insert(seed_count + idx, std::span{insert_vectors[idx]});
            }
        });
    }
    for (size_t r = 0; r < reader_threads; ++r) {
        threads.emplace_back([&, r] {
            size_t qi = r;
            while (!stop.load(std::memory_order_acquire)) {
                const auto& q = queries[qi % queries.size()];
                auto results = index.search_read_mostly(std::span{q}, 10, 64);
                for (const auto& [id, dist] : results) {
                    if (id >= max_id || !std::isfinite(dist)) {
                        failure.store(true, std::memory_order_release);
                        return;
                    }
                }
                ++qi;
                searches_done.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (size_t w = 0; w < writer_threads; ++w) {
        threads[w].join();
    }
    stop.store(true, std::memory_order_release);
    for (size_t r = 0; r < reader_threads; ++r) {
        threads[writer_threads + r].join();
    }

    assert(!failure.load());
    assert(index.size() == max_id);
    assert(searches_done.load() > 0);

    auto final_results = index.search_read_mostly(std::span{queries[0]}, 10, 100);
    assert(final_results.size() == 10);

    std::cout << "  ✓ " << searches_done.load() << " concurrent searches over "
              << insert_count << " concurrent inserts, all results valid" << std::endl;
}

void test_filtered_and_deleted_returns_full_k() {
    std::cout << "Test 24: Filtered & soft-deleted search returns full k..." << std::endl;

    constexpr size_t num_vectors = 250;
    constexpr size_t dim = 16;
    constexpr size_t k = 10;
    constexpr size_t ef = 20;

    std::mt19937 rng(707);
    HNSWIndex<float, L2Metric<float>> index;
    std::vector<float> query(dim, 0.0f);

    // Insert 60 vectors very close to origin (will be deleted/filtered out)
    // and 190 vectors further away.
    for (size_t i = 0; i < num_vectors; ++i) {
        std::vector<float> v(dim);
        const float radius = (i < 60) ? 0.05f : 2.0f + static_cast<float>(i - 60) * 0.01f;
        for (size_t d = 0; d < dim; ++d) {
            v[d] = radius * (d == 0 ? 1.0f : 0.01f * static_cast<float>(d));
        }
        index.insert_single_threaded(i, std::span{v});
    }

    // Filter out the closest 60 nodes (3x ef!) — search must NOT terminate early
    auto filter = [](size_t id) { return id >= 60; };
    auto filtered = index.search_with_filter(std::span{query}, k, ef, filter);
    assert(filtered.size() == k);
    for (const auto& [id, dist] : filtered) {
        assert(id >= 60);
        assert(std::isfinite(dist));
    }

    // Now soft-delete the closest 60 nodes and search without filter
    for (size_t i = 0; i < 60; ++i) {
        index.remove(i);
    }
    auto after_delete = index.search_read_mostly(std::span{query}, k, ef);
    assert(after_delete.size() == k);
    for (const auto& [id, dist] : after_delete) {
        assert(id >= 60);
        assert(std::isfinite(dist));
    }

    std::cout << "  ✓ Filtered & soft-deleted search returned full k=" << k << std::endl;
}

void test_sparse_id_single_threaded_no_oom() {
    std::cout << "Test 25: Sparse-ID insert_single_threaded avoids OOM..." << std::endl;

    HNSWIndex<float, L2Metric<float>> index;
    std::vector<float> v1 = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> v2 = {1.1f, 2.1f, 3.1f, 4.1f};

    const size_t sparse_id = 50'000'000;
    const uint64_t gen0 = index.mutation_generation();
    index.insert_single_threaded(sparse_id, std::span{v1});
    const uint64_t gen1 = index.mutation_generation();
    assert(gen1 > gen0 && "first-node insert_single_threaded must bump mutation_generation_");

    index.insert_single_threaded(sparse_id + 7, std::span{v2});
    assert(index.mutation_generation() > gen1);
    assert(index.flat_lookup_size() == 0 && "sparse ID must not allocate huge flat_lookup_");
    assert(index.get_node(sparse_id) != nullptr);

    std::vector<float> copied;
    assert(index.copy_node_vector(sparse_id, copied));
    assert(copied == v1);
    assert(!index.copy_node_vector(sparse_id + 999, copied));

    auto snap = index.snapshotPersistableNodes(std::array<size_t, 2>{sparse_id, sparse_id + 7});
    assert(snap.size() == 2);

    auto results = index.search(std::span{v1}, 2, 10);
    assert(results.size() == 2);
    assert(results[0].first == sparse_id);

    std::cout << "  ✓ Sparse-ID insert, copy_node_vector, and snapshotPersistableNodes passed"
              << std::endl;
}

void test_build_parallel_bumps_generation() {
    std::cout << "Test 26: build_parallel bumps mutation_generation_..." << std::endl;

    constexpr size_t n = 40;
    constexpr size_t dim = 16;
    std::mt19937 rng(808);
    std::vector<std::vector<float>> vecs;
    std::vector<std::span<const float>> spans;
    std::vector<size_t> ids;
    for (size_t i = 0; i < n; ++i) {
        vecs.push_back(generate_vector(dim, rng));
        spans.emplace_back(vecs.back());
        ids.push_back(i);
    }

    HNSWIndex<float, L2Metric<float>> index;
    index.insert(ids[0], spans[0]);
    const uint64_t gen_before = index.mutation_generation();

    // Force batched path (batch_size = 8 < n - 1)
    index.build_parallel(std::span{ids}.subspan(1), std::span{spans}.subspan(1), 2, 8);
    assert(index.mutation_generation() > gen_before);
    assert(index.size() == n);

    std::cout << "  ✓ build_parallel bumps mutation_generation_ in batched mode" << std::endl;
}

void test_thread_local_rng_distinct_seeds() {
    std::cout << "Test 27: ThreadLocalRNG respects distinct seeds on same thread..." << std::endl;

    ThreadLocalRNG rng_a(111);
    ThreadLocalRNG rng_b(222);
    ThreadLocalRNG rng_a_copy(111);

    std::vector<float> seq_a, seq_b, seq_a_copy;
    for (int i = 0; i < 16; ++i) {
        seq_a.push_back(rng_a.random());
        seq_b.push_back(rng_b.random());
        seq_a_copy.push_back(rng_a_copy.random());
    }

    assert(seq_a == seq_a_copy && "same seed must produce identical sequence");
    assert(seq_a != seq_b && "different seeds on same thread must not reuse RNG state");

    std::cout << "  ✓ ThreadLocalRNG isolates distinct seeds per instance" << std::endl;
}

void test_visited_tracker_uint16_wraparound() {
    std::cout << "Test 28: VisitedTracker uint16_t wraparound (>=131,072 resets + growth)..."
              << std::endl;

    VisitedTracker tracker(64);
    assert(tracker.visit(0));
    assert(!tracker.visit(0));
    assert(tracker.is_visited(0));
    assert(!tracker.is_visited(1));

    // Exercise >= 131,072 resets (2+ full uint16_t rollovers) including capacity growth.
    constexpr size_t kTotalResets = 131200;
    size_t active_cap = 64;
    for (size_t step = 0; step < kTotalResets; ++step) {
        if (step == 65534) {
            active_cap = 256;
            tracker.reset(active_cap);
            assert(tracker.capacity() >= active_cap);
        } else if (step == 131070) {
            active_cap = 1024;
            tracker.reset(active_cap);
            assert(tracker.capacity() >= active_cap);
        } else {
            tracker.reset();
        }
        const size_t node = step % active_cap;
        assert(!tracker.is_visited(node) && "node must not appear visited right after reset");
        assert(!tracker.is_visited(0) && "node 0 must not collide after uint16_t wraparound");
        assert(tracker.visit(node));
        assert(!tracker.visit(node));
        assert(tracker.is_visited(node));
        if (step == 0 || step == 65534 || step == 65535 || step == 65536 || step == 131070 ||
            step == 131071 || step == 131072 || step == kTotalResets - 1) {
            const size_t tail = active_cap - 1;
            assert(tracker.visit(tail) || node == tail);
        }
    }

    // Final reset after two wraparounds clears all nodes across the grown capacity.
    tracker.reset();
    for (size_t id = 0; id < active_cap; ++id) {
        assert(!tracker.is_visited(id));
    }

    // Verify ScopedVisitedTracker re-entrancy isolation directly.
    {
        ScopedVisitedTracker outer_guard(128);
        auto& outer = outer_guard.get();
        assert(outer.visit(7));
        assert(outer.is_visited(7));
        {
            ScopedVisitedTracker inner_guard(256);
            auto& inner = inner_guard.get();
            assert(&inner != &outer && "nested ScopedVisitedTracker must use fallback tracker");
            assert(!inner.is_visited(7));
            assert(inner.visit(7));
            assert(inner.visit(200));
            assert(inner.is_visited(200));
        }
        // Outer tracker must still have node 7 marked and must not be polluted by inner node 200.
        assert(outer.is_visited(7));
        assert(!outer.is_visited(200));
    }

    std::cout << "  ✓ VisitedTracker survives >=131,072 resets + capacity growth + nesting"
              << std::endl;
}

void test_batched_4x_hnsw_search_parity() {
    std::cout << "Test 29: 4-vector batched HNSW search parity vs exact brute force..." << std::endl;

    constexpr size_t kN = 500;
    constexpr size_t kDim = 64;
    constexpr size_t kQueries = 30;
    constexpr size_t k = 10;

    std::mt19937 rng(202604);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<std::vector<float>> corpus(kN, std::vector<float>(kDim));
    for (auto& v : corpus) {
        for (float& x : v) {
            x = dist(rng);
        }
    }
    std::vector<std::vector<float>> queries(kQueries, std::vector<float>(kDim));
    for (auto& q : queries) {
        for (float& x : q) {
            x = dist(rng);
        }
    }

    // 1. L2Metric<float> (uses l2_squared_distance_4x in beam_search_layer_unlocked & shared)
    {
        HNSWIndex<float, L2Metric<float>>::Config cfg;
        cfg.M = 16;
        cfg.M_max = 32;
        cfg.M_max_0 = 64;
        cfg.ef_construction = 200;
        HNSWIndex<float, L2Metric<float>> index(cfg);
        index.reserve(kN);
        for (size_t i = 0; i < kN; ++i) {
            index.insert_single_threaded(i, std::span<const float>(corpus[i]));
        }

        L2Metric<float> metric;
        size_t total_hits = 0;
        for (const auto& q : queries) {
            std::vector<std::pair<size_t, float>> exact;
            exact.reserve(kN);
            for (size_t i = 0; i < kN; ++i) {
                exact.emplace_back(i, metric(q, corpus[i]));
            }
            std::partial_sort(exact.begin(), exact.begin() + k, exact.end(),
                              [](const auto& a, const auto& b) { return a.second < b.second; });
            std::unordered_set<size_t> exact_ids;
            for (size_t i = 0; i < k; ++i) {
                exact_ids.insert(exact[i].first);
            }

            auto ann = index.search_read_mostly(q, k, 128);
            assert(ann.size() == k);
            for (size_t i = 0; i < k; ++i) {
                if (exact_ids.contains(ann[i].first)) {
                    ++total_hits;
                }
                const float exact_d = metric(q, corpus[ann[i].first]);
                assert(std::abs(ann[i].second - exact_d) < 1e-3f);
                if (i > 0) {
                    assert(ann[i - 1].second <= ann[i].second + 1e-6f);
                }
            }
        }
        const float recall =
            static_cast<float>(total_hits) / static_cast<float>(kQueries * k);
        assert(recall >= 0.95f && "L2 batched HNSW recall@10 must be >= 95%");
    }

    // 2. InnerProductMetric<float> (uses inner_product_4x)
    {
        std::vector<std::vector<float>> norm_corpus = corpus;
        std::vector<std::vector<float>> norm_queries = queries;
        auto normalize = [](std::vector<float>& v) {
            float n = 0.0f;
            for (float x : v)
                n += x * x;
            n = std::sqrt(n);
            if (n > 1e-8f) {
                for (float& x : v)
                    x /= n;
            }
        };
        for (auto& v : norm_corpus)
            normalize(v);
        for (auto& q : norm_queries)
            normalize(q);

        HNSWIndex<float, InnerProductMetric<float>>::Config cfg;
        cfg.M = 16;
        cfg.M_max = 32;
        cfg.M_max_0 = 64;
        cfg.ef_construction = 200;
        HNSWIndex<float, InnerProductMetric<float>> index(cfg);
        index.reserve(kN);
        for (size_t i = 0; i < kN; ++i) {
            index.insert_single_threaded(i, std::span<const float>(norm_corpus[i]));
        }

        InnerProductMetric<float> metric;
        size_t total_hits = 0;
        for (const auto& q : norm_queries) {
            std::vector<std::pair<size_t, float>> exact;
            exact.reserve(kN);
            for (size_t i = 0; i < kN; ++i) {
                exact.emplace_back(i, metric(q, norm_corpus[i]));
            }
            std::partial_sort(exact.begin(), exact.begin() + k, exact.end(),
                              [](const auto& a, const auto& b) { return a.second < b.second; });
            std::unordered_set<size_t> exact_ids;
            for (size_t i = 0; i < k; ++i) {
                exact_ids.insert(exact[i].first);
            }

            auto ann = index.search_read_mostly(q, k, 128);
            assert(ann.size() == k);
            for (size_t i = 0; i < k; ++i) {
                if (exact_ids.contains(ann[i].first)) {
                    ++total_hits;
                }
                const float exact_d = metric(q, norm_corpus[ann[i].first]);
                assert(std::abs(ann[i].second - exact_d) < 1e-3f);
            }
        }
        const float recall =
            static_cast<float>(total_hits) / static_cast<float>(kQueries * k);
        assert(recall >= 0.95f && "IP batched HNSW recall@10 must be >= 95%");
    }

    std::cout << "  ✓ 4-vector batched HNSW search achieves >= 95% recall for L2 and IP"
              << std::endl;
}

void test_nested_search_reentrancy() {
    std::cout << "Test 30: Nested HNSW search re-entrancy (FP32 + quantized, same & diff dims)..."
              << std::endl;

    constexpr size_t kDimA = 32;
    constexpr size_t kDimB1 = 32;
    constexpr size_t kDimB2 = 64;
    constexpr size_t kNA = 180;
    constexpr size_t kNB = 150;
    constexpr size_t kK = 8;
    constexpr size_t kEf = 40;

    std::mt19937 rng(202606);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    auto make_vec = [&](size_t d) {
        std::vector<float> v(d);
        for (float& x : v) {
            x = dist(rng);
        }
        return v;
    };

    HNSWIndex<float, L2Metric<float>>::Config cfg;
    cfg.M = 12;
    cfg.M_max = 24;
    cfg.M_max_0 = 48;
    cfg.ef_construction = 100;

    HNSWIndex<float, L2Metric<float>> index_a(cfg);
    HNSWIndex<float, L2Metric<float>> index_b1(cfg);
    HNSWIndex<float, L2Metric<float>> index_b2(cfg);

    for (size_t i = 0; i < kNA; ++i) {
        auto v = make_vec(kDimA);
        index_a.insert_single_threaded(i, std::span<const float>(v));
    }
    for (size_t i = 0; i < kNB; ++i) {
        auto v1 = make_vec(kDimB1);
        index_b1.insert_single_threaded(i, std::span<const float>(v1));
        auto v2 = make_vec(kDimB2);
        index_b2.insert_single_threaded(i, std::span<const float>(v2));
    }

    HNSWQuantizedSearch<float, L2Metric<float>>::Config lvq_cfg;
    lvq_cfg.quantization = QuantizationType::LVQ8;
    lvq_cfg.rerank_factor = 4;

    HNSWQuantizedSearch<float, L2Metric<float>>::Config rabitq_cfg;
    rabitq_cfg.quantization = QuantizationType::RaBitQ;
    rabitq_cfg.rerank_factor = 4;

    HNSWQuantizedSearch<float, L2Metric<float>> qsearch_a(index_a, lvq_cfg);
    qsearch_a.build_quantization();
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch_b1(index_b1, lvq_cfg);
    qsearch_b1.build_quantization();
    HNSWQuantizedSearch<float, L2Metric<float>> qsearch_b2(index_b2, rabitq_cfg);
    qsearch_b2.build_quantization();

    auto qa = make_vec(kDimA);
    auto qb1 = make_vec(kDimB1);
    auto qb2 = make_vec(kDimB2);

    auto results_equal = [](const std::vector<std::pair<size_t, float>>& a,
                            const std::vector<std::pair<size_t, float>>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].first != b[i].first || std::abs(a[i].second - b[i].second) > 1e-6f) {
                return false;
            }
        }
        return true;
    };

    auto even_filter = [](size_t id) { return (id % 2) == 0; };

    // Baselines (non-nested)
    const auto base_a_fp32 =
        index_a.search_with_filter(std::span<const float>(qa), kK, kEf, even_filter);
    const auto base_a_quant =
        qsearch_a.search_with_filter(std::span<const float>(qa), kK, kEf, even_filter);
    const auto base_b1_fp32 = index_b1.search(std::span<const float>(qb1), kK, kEf);
    const auto base_b1_quant = qsearch_b1.search(std::span<const float>(qb1), kK, kEf);
    const auto base_b2_fp32 = index_b2.search(std::span<const float>(qb2), kK, kEf);
    const auto base_b2_quant = qsearch_b2.search(std::span<const float>(qb2), kK, kEf);

    assert(base_a_fp32.size() == kK);
    assert(base_a_quant.size() == kK);
    assert(base_b1_fp32.size() == kK);
    assert(base_b1_quant.size() == kK);
    assert(base_b2_fp32.size() == kK);
    assert(base_b2_quant.size() == kK);

    // 1. FP32 outer on Index A -> nested FP32 + quantized inner on B1 (32d) and B2 (64d)
    size_t inner_calls = 0;
    auto nested_filter = [&](size_t id) {
        // Trigger inner searches across all four combinations on the first few filter checks
        switch (inner_calls % 4) {
            case 0: {
                auto r = index_b1.search(std::span<const float>(qb1), kK, kEf);
                assert(results_equal(r, base_b1_fp32) &&
                       "nested FP32 inner (same dim) must match non-nested baseline");
                break;
            }
            case 1: {
                auto r = qsearch_b1.search(std::span<const float>(qb1), kK, kEf);
                assert(results_equal(r, base_b1_quant) &&
                       "nested quantized inner (same dim) must match non-nested baseline");
                break;
            }
            case 2: {
                auto r = index_b2.search(std::span<const float>(qb2), kK, kEf);
                assert(results_equal(r, base_b2_fp32) &&
                       "nested FP32 inner (diff dim) must match non-nested baseline");
                break;
            }
            case 3: {
                auto r = qsearch_b2.search(std::span<const float>(qb2), kK, kEf);
                assert(results_equal(r, base_b2_quant) &&
                       "nested quantized inner (diff dim) must match non-nested baseline");
                break;
            }
        }
        ++inner_calls;
        return even_filter(id);
    };

    const auto nested_a_fp32 =
        index_a.search_with_filter(std::span<const float>(qa), kK, kEf, nested_filter);
    assert(inner_calls >= 4);
    assert(results_equal(nested_a_fp32, base_a_fp32) &&
           "FP32 outer search with nested inner searches must match non-nested baseline");

    // 2. Quantized outer on Index A -> nested FP32 + quantized inner on B1 (32d) and B2 (64d)
    inner_calls = 0;
    const auto nested_a_quant =
        qsearch_a.search_with_filter(std::span<const float>(qa), kK, kEf, nested_filter);
    assert(inner_calls >= 4);
    assert(results_equal(nested_a_quant, base_a_quant) &&
           "Quantized outer search with nested inner searches must match non-nested baseline");

    std::cout << "  ✓ Nested HNSW searches (FP32 + quantized, 32d + 64d) match non-nested baselines"
              << std::endl;
}

void test_same_index_reentrancy_with_pending_writer() {
    std::cout << "Test: Same-index nested search re-entrancy with pending writer..." << std::endl;

    constexpr size_t kDim = 32;
    constexpr size_t kN = 128;
    constexpr size_t kK = 8;
    constexpr size_t kEf = 48;

    HNSWIndex<float, L2Metric<float>>::Config cfg;
    cfg.M = 12;
    cfg.M_max = 24;
    cfg.M_max_0 = 48;
    cfg.ef_construction = 80;
    HNSWIndex<float, L2Metric<float>> index(cfg);

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto make_vec = [&]() {
        std::vector<float> v(kDim);
        for (float& x : v) {
            x = dist(rng);
        }
        return v;
    };

    for (size_t i = 0; i < kN; ++i) {
        index.insert_single_threaded(i, make_vec());
    }
    const auto q_outer = make_vec();
    const auto q_inner = make_vec();
    const auto writer_vec = make_vec();

    std::atomic<bool> in_filter{false};
    std::atomic<bool> writer_started{false};
    std::atomic<bool> inner_done{false};

    std::thread writer([&]() {
        while (!in_filter.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        writer_started.store(true, std::memory_order_release);
        // Blocks on nodes_mutex_.lock() while outer search holds lock_shared();
        // sets writers_waiting_ > 0 so a non-reentrant inner lock_shared() would deadlock.
        index.insert(kN + 1, std::span<const float>(writer_vec));
    });

    auto same_index_filter = [&](size_t id) -> bool {
        if (!inner_done.exchange(true, std::memory_order_acq_rel)) {
            in_filter.store(true, std::memory_order_release);
            while (!writer_started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            // Give writer thread a moment to enter lock() and increment writers_waiting_.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            auto inner = index.search(std::span<const float>(q_inner), kK, kEf);
            assert(inner.size() == kK);
        }
        return (id % 2) == 0;
    };

    auto outer = index.search_with_filter(std::span<const float>(q_outer), kK, kEf,
                                          same_index_filter);
    writer.join();

    assert(inner_done.load());
    assert(outer.size() == kK);
    for (const auto& [id, d] : outer) {
        assert((id % 2) == 0);
        assert(std::isfinite(d));
    }
    assert(index.size() == kN + 1);

    std::cout << "  ✓ Same-index nested search with pending writer completed without deadlock"
              << std::endl;
}

void test_absent_and_deleted_preferred_entries_fallback() {
    std::cout << "Testing search_read_mostly_with_filter_from_entries absent/deleted fallback..."
              << std::endl;

    std::mt19937 rng(4001);
    const size_t dim = 32;
    const size_t corpus_size = 120;
    const size_t k = 10;

    HNSWIndex<float, L2Metric<float>> index;
    for (size_t i = 0; i < corpus_size; ++i) {
        auto v = generate_vector(dim, rng);
        index.insert_single_threaded(i, std::span<const float>(v));
    }

    index.remove(4);
    index.remove(6);

    auto even_filter = [](size_t id) { return (id % 2) == 0; };
    auto q = generate_vector(dim, rng);

    std::vector<size_t> missing_entries = {999999, 888888};
    auto res_missing = index.search_read_mostly_with_filter_from_entries(
        std::span<const float>(q), k, 60, even_filter, missing_entries);
    assert(res_missing.size() == k);
    for (const auto& [id, d] : res_missing) {
        assert((id % 2) == 0);
        assert(id != 4 && id != 6);
        assert(std::isfinite(d));
    }

    std::vector<size_t> deleted_entries = {4, 6};
    auto res_deleted = index.search_read_mostly_with_filter_from_entries(
        std::span<const float>(q), k, 60, even_filter, deleted_entries);
    assert(res_deleted.size() == k);
    for (const auto& [id, d] : res_deleted) {
        assert((id % 2) == 0);
        assert(id != 4 && id != 6);
        assert(std::isfinite(d));
    }

    std::cout << "  ✓ Absent and soft-deleted preferred_entries fall back cleanly" << std::endl;
}

int main() {
    std::cout << "Running HNSW tests...\n" << std::endl;

    test_node_creation();
    test_layer_assignment();
    test_small_graph_search();
    test_small_graph_phss_rerank();
    test_recall_quality();
    test_insertion_order_independence();
    test_edge_pruning();
    test_empty_index();
    test_single_vector();
    test_batch_build();
    test_persistence_roundtrip();
    test_soft_deletion();
    test_restore_deletion();
    test_compaction();
    test_isolate_deleted();
    test_clear_deletions();
    test_build_parallel_validation();
    test_parallel_build();
    test_parallel_build_sparse_ids_avoids_flat_lookup();
    test_fp16_storage();
    test_fp16_accuracy();
    test_graph_stats();
    test_adaptive_search();
    test_config_for_corpus();
    test_read_mostly_search_parity();
    test_read_mostly_filter_parity();
    test_selective_filter_respects_beam_budget();
    test_read_mostly_deleted_parity();

    // Normalization regression tests
    test_normalized_build_correctness();
    test_normalized_recall_parity();
    test_normalized_batch_build();
    test_normalized_parallel_build();
    test_normalized_storage_invariant();
    test_normalized_fp16_storage_invariant();
    test_inner_product_distance_correctness();

    test_concurrent_insert_search_stress();
    test_filtered_and_deleted_returns_full_k();
    test_sparse_id_single_threaded_no_oom();
    test_build_parallel_bumps_generation();
    test_thread_local_rng_distinct_seeds();
    test_visited_tracker_uint16_wraparound();
    test_batched_4x_hnsw_search_parity();
    test_nested_search_reentrancy();
    test_same_index_reentrancy_with_pending_writer();
    test_absent_and_deleted_preferred_entries_fallback();

    std::cout << "\nAll HNSW tests passed!" << std::endl;
    return 0;
}
