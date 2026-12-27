// SPDX-License-Identifier: Apache-2.0 OR MIT
// Deterministic fuzz tests for HNSW persistence deserialization.
// Property under test: corrupt shadow-table blobs must fail cleanly
// (throw std::runtime_error) and never crash, OOM, or return invalid nodes.

#include <sqlite3.h>
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <sqlite-vec-cpp/distances/l2.hpp>
#include <sqlite-vec-cpp/index/hnsw.hpp>
#include <sqlite-vec-cpp/index/hnsw_persistence.hpp>

using namespace sqlite_vec_cpp::index;
using namespace sqlite_vec_cpp::distances;

namespace {

std::vector<float> generate_vector(size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> vec(dim);
    for (auto& v : vec) {
        v = dist(rng);
    }
    return vec;
}

void patch_u64(std::vector<uint8_t>& blob, size_t offset, uint64_t value) {
    assert(offset + 8 <= blob.size());
    for (int i = 0; i < 8; ++i) {
        blob[offset + i] = static_cast<uint8_t>((value >> (i * 8)) & 0xFF);
    }
}

struct SqliteErrGuard {
    char* msg = nullptr;
    SqliteErrGuard() = default;
    SqliteErrGuard(const SqliteErrGuard&) = delete;
    SqliteErrGuard& operator=(const SqliteErrGuard&) = delete;
    ~SqliteErrGuard() { reset(); }
    void reset() {
        if (msg) {
            sqlite3_free(msg);
            msg = nullptr;
        }
    }
    char** out() {
        reset();
        return &msg;
    }
};

template <typename Fn> bool throws_runtime_error(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

constexpr size_t kDim = 16;

std::vector<uint8_t> make_valid_node_blob() {
    std::mt19937 rng(7);
    auto vec = generate_vector(kDim, rng);
    HNSWNode<float> node(42, std::span<const float>(vec), 2);
    node.edges[0] = {1, 2, 3};
    node.edges[1] = {4, 5};
    node.edges[2] = {6};
    return serialize_hnsw_node(node);
}

void test_node_truncation_sweep() {
    std::cout << "Fuzz 1: node blob truncated at every offset..." << std::endl;

    auto blob = make_valid_node_blob();
    auto full = deserialize_hnsw_node<float>(blob.data(), blob.size());
    assert(full.id == 42);
    assert(full.vector.size() == kDim);
    assert(full.edges.size() == 3);

    size_t threw = 0;
    for (size_t len = 0; len < blob.size(); ++len) {
        try {
            auto node = deserialize_hnsw_node<float>(blob.data(), len);
            assert(node.vector.size() <= kDim);
            assert(node.edges.size() <= kMaxHnswLayers);
        } catch (const std::runtime_error&) {
            ++threw;
        }
    }
    assert(threw > 0);
    std::cout << "  ✓ " << blob.size() << " truncations survived (" << threw << " threw)"
              << std::endl;
}

void test_node_byte_flips() {
    std::cout << "Fuzz 2: single byte flips across node blob..." << std::endl;

    auto blob = make_valid_node_blob();
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    for (size_t pos = 0; pos < blob.size(); ++pos) {
        for (int round = 0; round < 4; ++round) {
            auto mutated = blob;
            mutated[pos] = static_cast<uint8_t>(byte_dist(rng));
            try {
                auto node = deserialize_hnsw_node<float>(mutated.data(), mutated.size());
                assert(node.edges.size() <= kMaxHnswLayers);
                assert(node.vector.size() * sizeof(float) <= mutated.size());
            } catch (const std::runtime_error&) {
            }
        }
    }
    std::cout << "  ✓ " << blob.size() * 4 << " byte flips survived" << std::endl;
}

void test_node_hostile_splices() {
    std::cout << "Fuzz 3: hostile num_layers / num_neighbors / dim splices..." << std::endl;

    auto blob = make_valid_node_blob();
    const size_t dim_offset = 8;
    const size_t num_layers_offset = 8 + 8 + kDim * sizeof(float);
    const size_t first_neighbor_count_offset = num_layers_offset + 8;

    for (uint64_t hostile :
         {uint64_t{kMaxHnswLayers + 1}, uint64_t{1} << 32, ~uint64_t{0}, ~uint64_t{0} / 8}) {
        auto mutated = blob;
        patch_u64(mutated, num_layers_offset, hostile);
        assert(throws_runtime_error(
            [&] { deserialize_hnsw_node<float>(mutated.data(), mutated.size()); }));
    }

    for (uint64_t hostile : {uint64_t{1} << 32, ~uint64_t{0}, ~uint64_t{0} / 8}) {
        auto mutated = blob;
        patch_u64(mutated, first_neighbor_count_offset, hostile);
        assert(throws_runtime_error(
            [&] { deserialize_hnsw_node<float>(mutated.data(), mutated.size()); }));
    }

    for (uint64_t hostile : {uint64_t{1} << 32, ~uint64_t{0}, ~uint64_t{0} / sizeof(float)}) {
        auto mutated = blob;
        patch_u64(mutated, dim_offset, hostile);
        assert(throws_runtime_error(
            [&] { deserialize_hnsw_node<float>(mutated.data(), mutated.size()); }));
    }

    std::cout << "  ✓ hostile splices all rejected" << std::endl;
}

void test_config_blob_corruption() {
    std::cout << "Fuzz 4: config blob truncation and bad version..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    Index::Config config;
    auto blob = serialize_hnsw_config<float, L2Metric<float>>(config);

    for (size_t len = 0; len < 40; ++len) {
        assert(throws_runtime_error(
            [&] { (void)deserialize_hnsw_config<float, L2Metric<float>>(blob.data(), len); }));
    }

    auto bad_version = blob;
    bad_version[0] = 0xEE;
    bad_version[1] = 0xEE;
    assert(throws_runtime_error([&] {
        (void)deserialize_hnsw_config<float, L2Metric<float>>(bad_version.data(),
                                                              bad_version.size());
    }));

    auto roundtrip = deserialize_hnsw_config<float, L2Metric<float>>(blob.data(), blob.size());
    assert(roundtrip.M == config.M);
    std::cout << "  ✓ config corruption rejected, valid blob round-trips" << std::endl;
}

void test_deleted_ids_hostile_count() {
    std::cout << "Fuzz 5: deleted-ids blob with hostile count..." << std::endl;

    std::unordered_set<size_t> ids = {1, 2, 3};
    auto blob = serialize_deleted_ids(ids);

    for (uint64_t hostile : {uint64_t{4}, uint64_t{1} << 32, ~uint64_t{0}, ~uint64_t{0} / 8}) {
        auto mutated = blob;
        patch_u64(mutated, 0, hostile);
        assert(throws_runtime_error(
            [&] { (void)deserialize_deleted_ids(mutated.data(), mutated.size()); }));
    }

    auto roundtrip = deserialize_deleted_ids(blob.data(), blob.size());
    assert(roundtrip == ids);
    std::cout << "  ✓ hostile counts rejected, valid blob round-trips" << std::endl;
}

void test_load_index_corrupt_shadow_rows() {
    std::cout << "Fuzz 6: load_hnsw_index over corrupted shadow tables..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    std::mt19937 rng(99);

    Index index;
    std::vector<std::vector<float>> vectors;
    for (size_t i = 0; i < 64; ++i) {
        vectors.push_back(generate_vector(kDim, rng));
        index.insert(i, std::span<const float>(vectors[i]));
    }

    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);
    SqliteErrGuard err;
    rc = save_hnsw_index(db, "main", "fuzz", index, err.out());
    assert(rc == SQLITE_OK);

    {
        auto loaded = load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz", err.out());
        assert(loaded.size() == index.size());
    }

    rc = sqlite3_exec(db, "UPDATE fuzz_hnsw_nodes SET data = x'DEADBEEF' WHERE node_id = 5",
                      nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    assert(throws_runtime_error([&] {
        SqliteErrGuard e;
        (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz", e.out());
    }));

    sqlite3_close(db);
    std::cout << "  ✓ corrupt node row rejected cleanly" << std::endl;
}

void test_load_index_dangling_edges() {
    std::cout << "Fuzz 7: dangling neighbor ids pruned on load..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    std::mt19937 rng(123);

    Index index;
    std::vector<std::vector<float>> vectors;
    for (size_t i = 0; i < 64; ++i) {
        vectors.push_back(generate_vector(kDim, rng));
        index.insert(i, std::span<const float>(vectors[i]));
    }

    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);
    SqliteErrGuard err;
    rc = save_hnsw_index(db, "main", "fuzz2", index, err.out());
    assert(rc == SQLITE_OK);

    const size_t victim = (index.entry_point() + 1) % 64;
    std::string del =
        "DELETE FROM fuzz2_hnsw_nodes WHERE node_id = " + std::to_string(victim);
    rc = sqlite3_exec(db, del.c_str(), nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);

    auto loaded = load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz2", err.out());
    assert(loaded.size() == index.size() - 1);

    auto query = generate_vector(kDim, rng);
    auto results = loaded.search_read_mostly(std::span<const float>(query), 10, 64);
    assert(!results.empty());
    for (const auto& [id, dist] : results) {
        assert(id != victim);
        assert(id < 64);
    }

    std::string del_entry = "DELETE FROM fuzz2_hnsw_nodes WHERE node_id = " +
                            std::to_string(index.entry_point());
    rc = sqlite3_exec(db, del_entry.c_str(), nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    assert(throws_runtime_error([&] {
        SqliteErrGuard e;
        (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz2", e.out());
    }));

    sqlite3_close(db);
    std::cout << "  ✓ dangling edges pruned, missing entry point rejected" << std::endl;
}

void test_entry_point_blob_corruption() {
    std::cout << "Fuzz 8: undersized entry_point meta blob..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    std::mt19937 rng(321);

    Index index;
    std::vector<std::vector<float>> vectors;
    for (size_t i = 0; i < 8; ++i) {
        vectors.push_back(generate_vector(kDim, rng));
        index.insert(i, std::span<const float>(vectors[i]));
    }

    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);
    SqliteErrGuard err;
    rc = save_hnsw_index(db, "main", "fuzz3", index, err.out());
    assert(rc == SQLITE_OK);

    rc = sqlite3_exec(db, "UPDATE fuzz3_hnsw_meta SET value = x'00' WHERE key = 'entry_point'",
                      nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    assert(throws_runtime_error([&] {
        SqliteErrGuard e;
        (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz3", e.out());
    }));

    auto [ep_id, ep_layer, max_id] =
        get_hnsw_checkpoint_info<float, L2Metric<float>>(db, "main", "fuzz3");
    assert(ep_id == 0);
    assert(ep_layer == 0);
    assert(max_id == 7);

    sqlite3_close(db);
    std::cout << "  ✓ undersized entry point rejected; checkpoint info degrades safely"
              << std::endl;
}

void test_mixed_dim_and_oob_entry_layer() {
    std::cout << "Fuzz 9: mixed-dim nodes & out-of-bounds entry_point_layer..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    std::mt19937 rng(777);

    Index index;
    for (size_t i = 0; i < 16; ++i) {
        auto v = generate_vector(kDim, rng);
        index.insert(i, std::span<const float>(v));
    }

    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);
    SqliteErrGuard err;
    rc = save_hnsw_index(db, "main", "fuzz4", index, err.out());
    assert(rc == SQLITE_OK);

    // 1) Inject a node with a different dimension (kDim + 4)
    {
        auto wrong_vec = generate_vector(kDim + 4, rng);
        HNSWNode<float> bad_node(999, std::span<const float>(wrong_vec), 0);
        auto bad_blob = serialize_hnsw_node(bad_node);

        sqlite3_stmt* stmt = nullptr;
        rc = sqlite3_prepare_v2(
            db, "INSERT INTO fuzz4_hnsw_nodes (node_id, data) VALUES (999, ?)", -1, &stmt, nullptr);
        assert(rc == SQLITE_OK);
        sqlite3_bind_blob(stmt, 1, bad_blob.data(), static_cast<int>(bad_blob.size()),
                          SQLITE_TRANSIENT);
        assert(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);

        assert(throws_runtime_error([&] {
            SqliteErrGuard e;
            (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz4", e.out());
        }));

        rc = sqlite3_exec(db, "DELETE FROM fuzz4_hnsw_nodes WHERE node_id = 999", nullptr, nullptr,
                          nullptr);
        assert(rc == SQLITE_OK);
    }

    // 2) Patch entry_point_layer to an out-of-bounds value (e.g., 32)
    {
        uint64_t bad_ep[2] = {index.entry_point(), 32};
        sqlite3_stmt* stmt = nullptr;
        rc = sqlite3_prepare_v2(
            db, "UPDATE fuzz4_hnsw_meta SET value = ? WHERE key = 'entry_point'", -1, &stmt,
            nullptr);
        assert(rc == SQLITE_OK);
        sqlite3_bind_blob(stmt, 1, bad_ep, sizeof(bad_ep), SQLITE_TRANSIENT);
        assert(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);

        assert(throws_runtime_error([&] {
            SqliteErrGuard e;
            (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "fuzz4", e.out());
        }));
    }

    sqlite3_close(db);
    std::cout << "  ✓ mixed-dim nodes and OOB entry_point_layer rejected cleanly" << std::endl;
}

void test_invalid_config_parameters() {
    std::cout << "Fuzz 10: invalid HNSW Config parameters rejected..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    auto check_rejected = [](Index::Config cfg) {
        auto blob = serialize_hnsw_config<float, L2Metric<float>>(cfg);
        assert(throws_runtime_error(
            [&] { (void)deserialize_hnsw_config<float, L2Metric<float>>(blob.data(), blob.size()); }));
    };

    {
        Index::Config c;
        c.M = 0;
        check_rejected(c);
    }
    {
        Index::Config c;
        c.M_max = 0;
        check_rejected(c);
    }
    {
        Index::Config c;
        c.M_max_0 = 0;
        check_rejected(c);
    }
    {
        Index::Config c;
        c.ef_construction = 0;
        check_rejected(c);
    }
    {
        Index::Config c;
        c.ml_factor = 0.0f;
        check_rejected(c);
    }
    {
        Index::Config c;
        c.ml_factor = -1.0f;
        check_rejected(c);
    }
    {
        Index::Config c;
        c.ml_factor = std::numeric_limits<float>::quiet_NaN();
        check_rejected(c);
    }
    {
        Index::Config c;
        c.ml_factor = std::numeric_limits<float>::infinity();
        check_rejected(c);
    }

    std::cout << "  ✓ all invalid Config parameters rejected" << std::endl;
}

void test_overwrite_after_compaction_and_savepoint_nesting() {
    std::cout << "Fuzz 11: save_hnsw_index overwrite after compaction & savepoint nesting..."
              << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    std::mt19937 rng(888);

    Index index;
    for (size_t i = 0; i < 32; ++i) {
        auto v = generate_vector(kDim, rng);
        index.insert(i, std::span<const float>(v));
    }
    // Soft-delete half the nodes and save
    for (size_t i = 0; i < 16; ++i) {
        index.remove(i);
    }

    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);
    SqliteErrGuard err;
    rc = save_hnsw_index(db, "main", "compact_tbl", index, err.out());
    assert(rc == SQLITE_OK);

    // Now compact (eliminating nodes 0..15 and clearing deleted_ids) and save inside an outer txn
    Index compacted = index.compact();
    assert(compacted.size() == 16);
    assert(compacted.deleted_ids_snapshot().empty());

    rc = sqlite3_exec(db, "BEGIN TRANSACTION", nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    rc = save_hnsw_index(db, "main", "compact_tbl", compacted, err.out());
    assert(rc == SQLITE_OK);
    rc = sqlite3_exec(db, "COMMIT", nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);

    // Reload and verify stale nodes (0..15) and stale deleted_ids meta row were purged
    auto reloaded = load_hnsw_index<float, L2Metric<float>>(db, "main", "compact_tbl", err.out());
    assert(reloaded.size() == 16);
    assert(reloaded.deleted_ids_snapshot().empty());

    // Also verify load_hnsw_nodes_incremental rejects node_id mismatch
    {
        auto v = generate_vector(kDim, rng);
        HNSWNode<float> mismatched(12345, std::span<const float>(v), 0);
        auto blob = serialize_hnsw_node(mismatched);
        sqlite3_stmt* stmt = nullptr;
        rc = sqlite3_prepare_v2(
            db, "INSERT INTO compact_tbl_hnsw_nodes (node_id, data) VALUES (9999, ?)", -1, &stmt,
            nullptr);
        assert(rc == SQLITE_OK);
        sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
        assert(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);

        assert(throws_runtime_error([&] {
            SqliteErrGuard e;
            (void)load_hnsw_nodes_incremental<float>(db, "main", "compact_tbl", 100, e.out());
        }));
    }

    sqlite3_close(db);
    std::cout << "  ✓ overwrite after compaction purged stale rows; nested SAVEPOINT succeeded"
              << std::endl;
}

void test_deleted_ids_null_or_empty_rejected() {
    std::cout << "Fuzz 12: NULL/empty deleted_ids metadata row rejected..." << std::endl;

    using Index = HNSWIndex<float, L2Metric<float>>;
    std::mt19937 rng(4242);

    Index index;
    for (size_t i = 0; i < 8; ++i) {
        auto v = generate_vector(kDim, rng);
        index.insert(i, std::span<const float>(v));
    }

    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    assert(rc == SQLITE_OK);
    SqliteErrGuard err;
    rc = save_hnsw_index(db, "main", "delmeta", index, err.out());
    assert(rc == SQLITE_OK);

    // NULL deleted_ids row must throw
    rc = sqlite3_exec(
        db, "INSERT OR REPLACE INTO delmeta_hnsw_meta (key, value) VALUES ('deleted_ids', NULL)",
        nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    assert(throws_runtime_error([&] {
        SqliteErrGuard e;
        (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "delmeta", e.out());
    }));

    // Empty BLOB deleted_ids row must throw
    rc = sqlite3_exec(
        db, "INSERT OR REPLACE INTO delmeta_hnsw_meta (key, value) VALUES ('deleted_ids', x'')",
        nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    assert(throws_runtime_error([&] {
        SqliteErrGuard e;
        (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "delmeta", e.out());
    }));

    // Non-BLOB (TEXT) deleted_ids row must throw
    rc = sqlite3_exec(
        db,
        "INSERT OR REPLACE INTO delmeta_hnsw_meta (key, value) VALUES ('deleted_ids', 'not-a-blob')",
        nullptr, nullptr, nullptr);
    assert(rc == SQLITE_OK);
    assert(throws_runtime_error([&] {
        SqliteErrGuard e;
        (void)load_hnsw_index<float, L2Metric<float>>(db, "main", "delmeta", e.out());
    }));

    sqlite3_close(db);
    std::cout << "  ✓ NULL/empty/non-BLOB deleted_ids metadata rejected cleanly" << std::endl;
}

} // namespace

int main() {
    std::cout << "=== HNSW Persistence Fuzz Tests ===" << std::endl;

    test_node_truncation_sweep();
    test_node_byte_flips();
    test_node_hostile_splices();
    test_config_blob_corruption();
    test_deleted_ids_hostile_count();
    test_load_index_corrupt_shadow_rows();
    test_load_index_dangling_edges();
    test_entry_point_blob_corruption();
    test_mixed_dim_and_oob_entry_layer();
    test_invalid_config_parameters();
    test_overwrite_after_compaction_and_savepoint_nesting();
    test_deleted_ids_null_or_empty_rejected();

    std::cout << "=== All persistence fuzz tests passed ===" << std::endl;
    return 0;
}
