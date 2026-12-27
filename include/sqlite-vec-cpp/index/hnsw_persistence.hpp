#pragma once

#include <sqlite3.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include "hnsw.hpp"
#include "hnsw_node.hpp"

namespace sqlite_vec_cpp::index {

inline constexpr size_t kMaxHnswLayers = 64;
inline constexpr size_t kMaxHnswDimensions = 65536;

namespace detail {

template <typename T>
[[nodiscard]] std::span<const std::uint8_t> as_uint8_bytes(std::span<const T> values) noexcept {
    static_assert(std::is_trivially_copyable_v<T>,
                  "HNSW persistence only supports trivially-copyable vector elements");
    auto bytes = std::as_bytes(values);
    return {static_cast<const std::uint8_t*>(static_cast<const void*>(bytes.data())), bytes.size()};
}

[[nodiscard]] inline bool checked_mul_size(size_t lhs, size_t rhs, size_t& out) noexcept {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

[[nodiscard]] inline bool is_valid_sql_ident(std::string_view ident) noexcept {
    if (ident.empty()) {
        return false;
    }
    for (char c : ident) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc < 0x20 || uc == 0x7f) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline std::string quote_sql_ident(std::string_view ident) {
    std::string out;
    out.reserve(ident.size() + 2);
    out.push_back('"');
    for (char c : ident) {
        if (c == '"') {
            out.push_back('"');
        }
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] inline std::string qualified_hnsw_table(std::string_view schema,
                                                      std::string_view table,
                                                      std::string_view suffix) {
    std::string full_table;
    full_table.reserve(table.size() + suffix.size());
    full_table.append(table);
    full_table.append(suffix);
    return quote_sql_ident(schema) + "." + quote_sql_ident(full_table);
}

using StmtPtr = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;

inline StmtPtr make_stmt(sqlite3_stmt* s = nullptr) noexcept {
    return StmtPtr(s, &sqlite3_finalize);
}

struct ScopedSavepoint {
    sqlite3* db = nullptr;
    std::string begin_sql_;
    std::string rollback_sql_;
    std::string release_sql_;
    bool active = false;

    ScopedSavepoint(sqlite3* db_in, const char* sp_name)
        : db(db_in),
          begin_sql_(std::string("SAVEPOINT ") + sp_name),
          rollback_sql_(std::string("ROLLBACK TO SAVEPOINT ") + sp_name),
          release_sql_(std::string("RELEASE SAVEPOINT ") + sp_name) {}
    ScopedSavepoint(const ScopedSavepoint&) = delete;
    ScopedSavepoint& operator=(const ScopedSavepoint&) = delete;

    int begin() noexcept {
        int rc = sqlite3_exec(db, begin_sql_.c_str(), nullptr, nullptr, nullptr);
        if (rc == SQLITE_OK) {
            active = true;
        }
        return rc;
    }

    int commit() noexcept {
        if (!active) {
            return SQLITE_OK;
        }
        int rc = sqlite3_exec(db, release_sql_.c_str(), nullptr, nullptr, nullptr);
        if (rc == SQLITE_OK) {
            active = false;
        }
        return rc;
    }

    void rollback() noexcept {
        if (!active) {
            return;
        }
        sqlite3_exec(db, rollback_sql_.c_str(), nullptr, nullptr, nullptr);
        sqlite3_exec(db, release_sql_.c_str(), nullptr, nullptr, nullptr);
        active = false;
    }

    ~ScopedSavepoint() noexcept { rollback(); }
};

} // namespace detail

/// HNSW Index Persistence Layer
/// Provides serialization/deserialization to SQLite shadow tables
///
/// Shadow Table Schema:
/// - {table}_hnsw_meta: Stores index metadata (config, entry point, deleted IDs, etc.)
/// - {table}_hnsw_nodes: Stores HNSW graph structure (nodes + edges)

/// Serialize HNSW index configuration to blob
template <typename T, typename Metric>
std::vector<uint8_t> serialize_hnsw_config(const typename HNSWIndex<T, Metric>::Config& config) {
    std::vector<uint8_t> blob;
    blob.reserve(64);

    // Version marker (for future compatibility)
    constexpr uint32_t version = 3;
    auto write_u32 = [&](uint32_t val) {
        for (int i = 0; i < 4; ++i) {
            blob.push_back((val >> (i * 8)) & 0xFF);
        }
    };
    auto write_u64 = [&](uint64_t val) {
        for (int i = 0; i < 8; ++i) {
            blob.push_back((val >> (i * 8)) & 0xFF);
        }
    };
    auto write_f32 = [&](float val) { write_u32(std::bit_cast<uint32_t>(val)); };

    write_u32(version);
    write_u64(config.M);
    write_u64(config.M_max);
    write_u64(config.M_max_0);
    write_u64(config.ef_construction);
    write_f32(config.ml_factor);
    write_u32(config.clamp_negative_distances ? 1U : 0U);
    write_u32(config.random_seed);

    return blob;
}

/// Deserialize HNSW index configuration from blob
template <typename T, typename Metric>
typename HNSWIndex<T, Metric>::Config deserialize_hnsw_config(const void* blob, size_t size) {
    // Config blob v1: version(4) + M(8) + M_max(8) + M_max_0(8) + ef_construction(8) + ml_factor(4)
    // = 40 bytes
    // Config blob v2: v1 + clamp_negative_distances(4) = 44 bytes
    // Config blob v3: v2 + random_seed(4) = 48 bytes
    if (size < 40) {
        throw std::runtime_error("Invalid HNSW config blob: too small");
    }

    const uint8_t* data = static_cast<const uint8_t*>(blob);
    size_t offset = 0;

    auto read_u32 = [&]() -> uint32_t {
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            val |= (static_cast<uint32_t>(data[offset++]) << (i * 8));
        }
        return val;
    };
    auto read_u64 = [&]() -> uint64_t {
        uint64_t val = 0;
        for (int i = 0; i < 8; ++i) {
            val |= (static_cast<uint64_t>(data[offset++]) << (i * 8));
        }
        return val;
    };
    auto read_f32 = [&]() -> float {
        uint32_t bits = read_u32();
        return std::bit_cast<float>(bits);
    };

    uint32_t version = read_u32();
    if (version != 1 && version != 2 && version != 3) {
        throw std::runtime_error("Unsupported HNSW config version");
    }

    typename HNSWIndex<T, Metric>::Config config;
    config.M = read_u64();
    config.M_max = read_u64();
    config.M_max_0 = read_u64();
    config.ef_construction = read_u64();
    config.ml_factor = read_f32();
    if (version >= 2) {
        if (size < 44) {
            throw std::runtime_error("Invalid HNSW config blob: missing clamp flag");
        }
        config.clamp_negative_distances = (read_u32() != 0);
    } else {
        config.clamp_negative_distances = true;
    }
    if (version >= 3) {
        if (size < 48) {
            throw std::runtime_error("Invalid HNSW config blob: missing random seed");
        }
        config.random_seed = read_u32();
    }

    if (config.M == 0 || config.M_max == 0 || config.M_max_0 == 0 ||
        config.ef_construction == 0 || !std::isfinite(config.ml_factor) ||
        config.ml_factor <= 0.0f) {
        throw std::runtime_error("Invalid HNSW config parameters");
    }

    return config;
}

/// Serialize deleted IDs set to blob
/// Format: count(8) + id1(8) + id2(8) + ...
inline std::vector<uint8_t> serialize_deleted_ids(const std::unordered_set<size_t>& deleted_ids) {
    std::vector<uint8_t> blob;
    blob.reserve(8 + deleted_ids.size() * 8);

    auto write_u64 = [&](uint64_t val) {
        for (int i = 0; i < 8; ++i) {
            blob.push_back((val >> (i * 8)) & 0xFF);
        }
    };

    write_u64(deleted_ids.size());
    for (size_t id : deleted_ids) {
        write_u64(id);
    }

    return blob;
}

/// Deserialize deleted IDs set from blob
inline std::unordered_set<size_t> deserialize_deleted_ids(const void* blob, size_t size) {
    const uint8_t* data = static_cast<const uint8_t*>(blob);
    size_t offset = 0;

    auto read_u64 = [&]() -> uint64_t {
        if (offset + 8 > size)
            throw std::runtime_error("Deleted IDs blob truncated");
        uint64_t val = 0;
        for (int i = 0; i < 8; ++i) {
            val |= (static_cast<uint64_t>(data[offset++]) << (i * 8));
        }
        return val;
    };

    uint64_t count = read_u64();
    if (count > (size - offset) / 8) {
        throw std::runtime_error("Deleted IDs blob truncated");
    }
    std::unordered_set<size_t> deleted_ids;
    deleted_ids.reserve(count);

    for (uint64_t i = 0; i < count; ++i) {
        deleted_ids.insert(read_u64());
    }

    return deleted_ids;
}

/// Serialize HNSW node to blob
template <typename T> std::vector<uint8_t> serialize_hnsw_node(const HNSWNode<T>& node) {
    std::vector<uint8_t> blob;
    blob.reserve(1024); // Typical node size

    auto write_u64 = [&](uint64_t val) {
        for (int i = 0; i < 8; ++i) {
            blob.push_back((val >> (i * 8)) & 0xFF);
        }
    };

    // Write node ID
    write_u64(node.id);

    // Write vector dimensions
    write_u64(node.vector.size());

    // Write vector data (as bytes, type-specific)
    const auto vec_bytes = detail::as_uint8_bytes(std::span<const T>(node.vector));
    blob.insert(blob.end(), vec_bytes.begin(), vec_bytes.end());

    // Write number of layers
    write_u64(node.edges.size());

    // Write edges for each layer
    for (const auto& layer : node.edges) {
        write_u64(layer.size()); // Number of neighbors at this layer
        for (size_t neighbor_id : layer) {
            write_u64(neighbor_id);
        }
    }

    return blob;
}

/// Deserialize HNSW node from blob
template <typename T> HNSWNode<T> deserialize_hnsw_node(const void* blob, size_t size) {
    const uint8_t* data = static_cast<const uint8_t*>(blob);
    size_t offset = 0;

    auto read_u64 = [&]() -> uint64_t {
        if (offset + 8 > size)
            throw std::runtime_error("HNSW node blob truncated");
        uint64_t val = 0;
        for (int i = 0; i < 8; ++i) {
            val |= (static_cast<uint64_t>(data[offset++]) << (i * 8));
        }
        return val;
    };

    // Read node ID
    size_t node_id = read_u64();

    // Read vector dimensions
    size_t dim = read_u64();
    if (dim == 0 || dim > kMaxHnswDimensions) {
        throw std::runtime_error("HNSW node dimension invalid");
    }

    // Read vector data
    size_t vec_bytes_size = 0;
    if (!detail::checked_mul_size(dim, sizeof(T), vec_bytes_size) || offset > size ||
        vec_bytes_size > size - offset) {
        throw std::runtime_error("HNSW node vector data truncated");
    }
    std::vector<T> vector(dim);
    std::memcpy(vector.data(), data + offset, vec_bytes_size);
    offset += vec_bytes_size;

    // Read number of layers
    size_t num_layers = read_u64();
    if (num_layers > kMaxHnswLayers || num_layers > (size - offset) / 8) {
        throw std::runtime_error("HNSW node layer count invalid");
    }

    // Create node with placeholder layer count
    HNSWNode<T> node(node_id, std::span<const T>{vector}, num_layers > 0 ? num_layers - 1 : 0);

    // Read edges for each layer
    for (size_t layer = 0; layer < num_layers; ++layer) {
        size_t num_neighbors = read_u64();
        if (num_neighbors > (size - offset) / 8) {
            throw std::runtime_error("HNSW node neighbor count invalid");
        }
        for (size_t i = 0; i < num_neighbors; ++i) {
            size_t neighbor_id = read_u64();
            // Edges are already allocated, so directly populate
            node.edges[layer].push_back(neighbor_id);
        }
    }

    return node;
}

/// Create HNSW shadow tables for persistence
inline int create_hnsw_shadow_tables(sqlite3* db, const char* schema, const char* table,
                                     char** pzErr) {
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr) {
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier for HNSW shadow tables");
        }
        return SQLITE_ERROR;
    }

    const std::string meta_table = detail::qualified_hnsw_table(schema, table, "_hnsw_meta");
    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");

    // Metadata table (config, entry point, layer)
    std::string meta_sql =
        "CREATE TABLE IF NOT EXISTS " + meta_table + " (key TEXT PRIMARY KEY, value BLOB)";

    char* err = nullptr;
    int rc = sqlite3_exec(db, meta_sql.c_str(), nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        if (pzErr && err) {
            *pzErr = sqlite3_mprintf("Failed to create HNSW meta table: %s", err);
        }
        sqlite3_free(err);
        return rc;
    }

    // Nodes table (graph structure)
    std::string nodes_sql =
        "CREATE TABLE IF NOT EXISTS " + nodes_table +
        " (node_id INTEGER PRIMARY KEY, data BLOB NOT NULL)";

    rc = sqlite3_exec(db, nodes_sql.c_str(), nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        if (pzErr && err) {
            *pzErr = sqlite3_mprintf("Failed to create HNSW nodes table: %s", err);
        }
        sqlite3_free(err);
        return rc;
    }

    return SQLITE_OK;
}

/// Save HNSW index to SQLite shadow tables
template <typename T, typename Metric>
int save_hnsw_index(sqlite3* db, const char* schema, const char* table,
                    const HNSWIndex<T, Metric>& index, char** pzErr) {
    // Create shadow tables (also validates db, schema, table)
    int rc = create_hnsw_shadow_tables(db, schema, table, pzErr);
    if (rc != SQLITE_OK)
        return rc;

    const std::string meta_table = detail::qualified_hnsw_table(schema, table, "_hnsw_meta");
    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");

    detail::ScopedSavepoint sp(db, "hnsw_save_index");
    rc = sp.begin();
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to begin savepoint: %s", sqlite3_errmsg(db));
        return rc;
    }

    // Save config
    {
        std::string config_sql =
            "INSERT OR REPLACE INTO " + meta_table + " (key, value) VALUES ('config', ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, config_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to prepare config save: %s", sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);
        auto config_blob = serialize_hnsw_config<T, Metric>(index.config());
        rc = sqlite3_bind_blob(stmt.get(), 1, config_blob.data(),
                               static_cast<int>(config_blob.size()), SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW config: %s", sqlite3_errmsg(db));
            return rc;
        }
        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save HNSW config: %s", sqlite3_errmsg(db));
            return rc;
        }
    }

    // Save entry point
    {
        std::string entry_sql =
            "INSERT OR REPLACE INTO " + meta_table + " (key, value) VALUES ('entry_point', ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, entry_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to prepare entry point save: %s", sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);
        uint64_t entry_data[2] = {index.entry_point(), index.max_layer()};
        rc = sqlite3_bind_blob(stmt.get(), 1, entry_data, sizeof(entry_data), SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW entry point: %s", sqlite3_errmsg(db));
            return rc;
        }
        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save HNSW entry point: %s", sqlite3_errmsg(db));
            return rc;
        }
    }

    const auto deleted_ids = index.deleted_ids_snapshot();

    // Save deleted IDs if any, or purge stale deleted_ids meta row on overwrite
    if (!deleted_ids.empty()) {
        std::string deleted_sql =
            "INSERT OR REPLACE INTO " + meta_table + " (key, value) VALUES ('deleted_ids', ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, deleted_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to prepare deleted_ids save: %s", sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);
        auto deleted_blob = serialize_deleted_ids(deleted_ids);
        rc = sqlite3_bind_blob(stmt.get(), 1, deleted_blob.data(),
                               static_cast<int>(deleted_blob.size()), SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW deleted_ids: %s", sqlite3_errmsg(db));
            return rc;
        }
        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save HNSW deleted_ids: %s", sqlite3_errmsg(db));
            return rc;
        }
    } else {
        std::string purge_deleted_sql =
            "DELETE FROM " + meta_table + " WHERE key = 'deleted_ids'";
        char* err = nullptr;
        rc = sqlite3_exec(db, purge_deleted_sql.c_str(), nullptr, nullptr, &err);
        if (rc != SQLITE_OK) {
            if (pzErr && err)
                *pzErr = sqlite3_mprintf("Failed to purge stale deleted_ids: %s", err);
            sqlite3_free(err);
            return rc;
        }
    }

    // Purge stale nodes before writing current snapshot
    {
        std::string purge_nodes_sql = "DELETE FROM " + nodes_table;
        char* err = nullptr;
        rc = sqlite3_exec(db, purge_nodes_sql.c_str(), nullptr, nullptr, &err);
        if (rc != SQLITE_OK) {
            if (pzErr && err)
                *pzErr = sqlite3_mprintf("Failed to purge stale HNSW nodes: %s", err);
            sqlite3_free(err);
            return rc;
        }
    }

    // Save all nodes
    {
        std::string nodes_sql =
            "INSERT OR REPLACE INTO " + nodes_table + " (node_id, data) VALUES (?, ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, nodes_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to prepare HNSW nodes save: %s", sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);

        bool nodeSaveFailed = false;
        size_t failedNodeId = 0;
        index.forEachPersistableNode([&](size_t node_id, const auto& node) {
            if (nodeSaveFailed) {
                return;
            }
            auto node_blob = serialize_hnsw_node(node);

            sqlite3_reset(stmt.get());
            sqlite3_clear_bindings(stmt.get());
            rc = sqlite3_bind_int64(stmt.get(), 1, static_cast<sqlite3_int64>(node_id));
            if (rc == SQLITE_OK) {
                rc = sqlite3_bind_blob(stmt.get(), 2, node_blob.data(),
                                       static_cast<int>(node_blob.size()), SQLITE_TRANSIENT);
            }
            if (rc != SQLITE_OK) {
                nodeSaveFailed = true;
                failedNodeId = node_id;
                return;
            }

            rc = sqlite3_step(stmt.get());
            if (rc != SQLITE_DONE) {
                nodeSaveFailed = true;
                failedNodeId = node_id;
            }
        });
        if (nodeSaveFailed) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save HNSW node %llu: %s",
                                         static_cast<unsigned long long>(failedNodeId),
                                         sqlite3_errmsg(db));
            return rc;
        }
    }

    rc = sp.commit();
    if (rc != SQLITE_OK && pzErr) {
        *pzErr = sqlite3_mprintf("Failed to release savepoint: %s", sqlite3_errmsg(db));
    }
    return rc;
}

/// Load HNSW index from SQLite shadow tables
template <typename T, typename Metric>
HNSWIndex<T, Metric> load_hnsw_index(sqlite3* db, const char* schema, const char* table,
                                     char** pzErr) {
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier for HNSW load");
        throw std::runtime_error("Invalid schema or table identifier for HNSW load");
    }

    const std::string meta_table = detail::qualified_hnsw_table(schema, table, "_hnsw_meta");
    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");

    // Load config
    typename HNSWIndex<T, Metric>::Config config;
    {
        std::string config_sql = "SELECT value FROM " + meta_table + " WHERE key='config'";
        sqlite3_stmt* raw_stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, config_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to load HNSW config: %s", sqlite3_errmsg(db));
            throw std::runtime_error("Failed to load HNSW config");
        }
        auto stmt = detail::make_stmt(raw_stmt);

        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_ROW) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("HNSW config not found");
            throw std::runtime_error("HNSW config not found");
        }

        const void* config_blob = sqlite3_column_blob(stmt.get(), 0);
        int config_size = sqlite3_column_bytes(stmt.get(), 0);
        if (!config_blob || config_size <= 0) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Invalid HNSW config blob");
            throw std::runtime_error("Invalid HNSW config blob");
        }
        config = deserialize_hnsw_config<T, Metric>(config_blob, static_cast<size_t>(config_size));
    }

    // Load entry point
    size_t entry_point_id = 0;
    size_t entry_point_layer = 0;
    {
        std::string entry_sql = "SELECT value FROM " + meta_table + " WHERE key='entry_point'";
        sqlite3_stmt* raw_stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, entry_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to load HNSW entry point: %s", sqlite3_errmsg(db));
            throw std::runtime_error("Failed to load HNSW entry point");
        }
        auto stmt = detail::make_stmt(raw_stmt);

        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_ROW) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("HNSW entry point not found");
            throw std::runtime_error("HNSW entry point not found");
        }

        const void* entry_blob = sqlite3_column_blob(stmt.get(), 0);
        const int entry_size = sqlite3_column_bytes(stmt.get(), 0);
        if (!entry_blob || entry_size != static_cast<int>(sizeof(uint64_t) * 2)) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Invalid HNSW entry point blob");
            throw std::runtime_error("Invalid HNSW entry point blob");
        }
        std::array<uint64_t, 2> entry_data{};
        std::memcpy(entry_data.data(), entry_blob, sizeof(entry_data));
        entry_point_id = entry_data[0];
        entry_point_layer = entry_data[1];
    }

    // Load all nodes
    std::unordered_map<size_t, HNSWNode<T>> nodes;
    size_t expected_dim = 0;
    {
        std::string nodes_sql =
            "SELECT node_id, data FROM " + nodes_table + " ORDER BY node_id";
        sqlite3_stmt* raw_stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, nodes_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to load HNSW nodes: %s", sqlite3_errmsg(db));
            throw std::runtime_error("Failed to load HNSW nodes");
        }
        auto stmt = detail::make_stmt(raw_stmt);

        while ((rc = sqlite3_step(stmt.get())) == SQLITE_ROW) {
            size_t node_id = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 0));
            const void* node_blob = sqlite3_column_blob(stmt.get(), 1);
            int node_size = sqlite3_column_bytes(stmt.get(), 1);
            if (!node_blob || node_size <= 0) {
                if (pzErr)
                    *pzErr = sqlite3_mprintf("Invalid HNSW node blob for rowid %llu",
                                             static_cast<unsigned long long>(node_id));
                throw std::runtime_error("Invalid HNSW node blob");
            }

            HNSWNode<T> node =
                deserialize_hnsw_node<T>(node_blob, static_cast<size_t>(node_size));
            if (node.id != node_id) {
                if (pzErr)
                    *pzErr = sqlite3_mprintf("HNSW node id mismatch for rowid %llu",
                                             static_cast<unsigned long long>(node_id));
                throw std::runtime_error("HNSW node id mismatch");
            }
            if (node.vector.empty() || node.vector.size() > kMaxHnswDimensions) {
                if (pzErr)
                    *pzErr = sqlite3_mprintf("HNSW node dimension invalid for rowid %llu",
                                             static_cast<unsigned long long>(node_id));
                throw std::runtime_error("HNSW node dimension invalid");
            }
            if (expected_dim == 0) {
                expected_dim = node.vector.size();
            } else if (node.vector.size() != expected_dim) {
                if (pzErr)
                    *pzErr = sqlite3_mprintf("HNSW node dimension mismatch for rowid %llu",
                                             static_cast<unsigned long long>(node_id));
                throw std::runtime_error("HNSW node dimension mismatch");
            }
            nodes.emplace(node_id, std::move(node));
        }

        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to iterate HNSW nodes: %s", sqlite3_errmsg(db));
            throw std::runtime_error("Failed to iterate HNSW nodes");
        }
    }

    if (!nodes.empty()) {
        auto entry_it = nodes.find(entry_point_id);
        if (entry_it == nodes.end()) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("HNSW entry point %llu missing from nodes",
                                         static_cast<unsigned long long>(entry_point_id));
            throw std::runtime_error("HNSW entry point missing from nodes");
        }
        if (entry_point_layer >= entry_it->second.edges.size()) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("HNSW entry point layer %llu out of bounds",
                                         static_cast<unsigned long long>(entry_point_layer));
            throw std::runtime_error("HNSW entry point layer out of bounds");
        }
    }

    for (auto& [id, node] : nodes) {
        for (size_t layer_idx = 0; layer_idx < node.edges.size(); ++layer_idx) {
            auto& layer = node.edges[layer_idx];
            std::erase_if(layer, [&](size_t neighbor_id) {
                auto nit = nodes.find(neighbor_id);
                return nit == nodes.end() || nit->second.edges.size() <= layer_idx;
            });
        }
    }

    // Load deleted IDs (optional row - absent means no deletions, but errors/corrupt values fail)
    std::unordered_set<size_t> deleted_ids;
    {
        std::string deleted_sql = "SELECT value FROM " + meta_table + " WHERE key='deleted_ids'";
        sqlite3_stmt* raw_stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, deleted_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to prepare deleted_ids load: %s",
                                         sqlite3_errmsg(db));
            throw std::runtime_error("Failed to prepare deleted_ids load");
        }
        auto stmt = detail::make_stmt(raw_stmt);
        rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_ROW) {
            const int col_type = sqlite3_column_type(stmt.get(), 0);
            const void* deleted_blob = sqlite3_column_blob(stmt.get(), 0);
            const int deleted_size = sqlite3_column_bytes(stmt.get(), 0);
            if (col_type != SQLITE_BLOB || !deleted_blob || deleted_size <= 0) {
                if (pzErr)
                    *pzErr = sqlite3_mprintf("Invalid deleted_ids metadata blob");
                throw std::runtime_error("Invalid deleted_ids metadata blob");
            }
            deleted_ids =
                deserialize_deleted_ids(deleted_blob, static_cast<size_t>(deleted_size));
        } else if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to load HNSW deleted_ids: %s", sqlite3_errmsg(db));
            throw std::runtime_error("Failed to load HNSW deleted_ids");
        }
    }

    // Use factory method to reconstruct index with deleted IDs
    return HNSWIndex<T, Metric>::from_serialized(config, entry_point_id, entry_point_layer,
                                                 std::move(nodes), std::move(deleted_ids));
}

/// Save a single node incrementally (for incremental persistence)
/// @return SQLITE_OK on success, or error code
template <typename T>
int save_hnsw_node_incremental(sqlite3* db, const char* schema, const char* table,
                               const HNSWNode<T>& node, char** pzErr) {
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier");
        return SQLITE_ERROR;
    }

    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");
    std::string sql = "INSERT OR REPLACE INTO " + nodes_table + " (node_id, data) VALUES (?, ?)";

    sqlite3_stmt* raw_stmt = nullptr;
    int rc = sqlite3_prepare_v2(db, sql.c_str(), -1, &raw_stmt, nullptr);
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to prepare incremental node insert: %s",
                                     sqlite3_errmsg(db));
        return rc;
    }
    auto stmt = detail::make_stmt(raw_stmt);

    auto node_blob = serialize_hnsw_node(node);
    rc = sqlite3_bind_int64(stmt.get(), 1, static_cast<sqlite3_int64>(node.id));
    if (rc == SQLITE_OK) {
        rc = sqlite3_bind_blob(stmt.get(), 2, node_blob.data(), static_cast<int>(node_blob.size()),
                               SQLITE_TRANSIENT);
    }
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to bind HNSW node %llu: %s",
                                     static_cast<unsigned long long>(node.id), sqlite3_errmsg(db));
        return rc;
    }

    rc = sqlite3_step(stmt.get());
    if (rc != SQLITE_DONE && pzErr) {
        *pzErr = sqlite3_mprintf("Failed to save HNSW node %llu: %s",
                                 static_cast<unsigned long long>(node.id), sqlite3_errmsg(db));
    }

    return rc;
}

/// Save multiple nodes incrementally (batch version for efficiency)
/// @param nodes_to_save Vector of node IDs to save (only new/modified nodes)
/// @return SQLITE_OK on success, or error code
template <typename T, typename Metric>
int save_hnsw_nodes_incremental(sqlite3* db, const char* schema, const char* table,
                                const HNSWIndex<T, Metric>& index,
                                std::span<const size_t> nodes_to_save, char** pzErr) {
    if (nodes_to_save.empty()) {
        return SQLITE_OK;
    }
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier");
        return SQLITE_ERROR;
    }

    detail::ScopedSavepoint sp(db, "hnsw_save_nodes_inc");
    int rc = sp.begin();
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to begin savepoint for incremental save: %s",
                                     sqlite3_errmsg(db));
        return rc;
    }

    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");
    std::string sql = "INSERT OR REPLACE INTO " + nodes_table + " (node_id, data) VALUES (?, ?)";

    sqlite3_stmt* raw_stmt = nullptr;
    rc = sqlite3_prepare_v2(db, sql.c_str(), -1, &raw_stmt, nullptr);
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to prepare incremental nodes statement: %s",
                                     sqlite3_errmsg(db));
        return rc;
    }
    auto stmt = detail::make_stmt(raw_stmt);

    const auto node_snapshot = index.snapshotPersistableNodes(nodes_to_save);

    for (const auto& node : node_snapshot) {
        auto node_blob = serialize_hnsw_node(node);

        sqlite3_reset(stmt.get());
        sqlite3_clear_bindings(stmt.get());
        rc = sqlite3_bind_int64(stmt.get(), 1, static_cast<sqlite3_int64>(node.id));
        if (rc == SQLITE_OK) {
            rc = sqlite3_bind_blob(stmt.get(), 2, node_blob.data(),
                                   static_cast<int>(node_blob.size()), SQLITE_TRANSIENT);
        }
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW node %llu: %s",
                                         static_cast<unsigned long long>(node.id),
                                         sqlite3_errmsg(db));
            return rc;
        }

        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save HNSW node %llu: %s",
                                         static_cast<unsigned long long>(node.id),
                                         sqlite3_errmsg(db));
            return rc;
        }
    }

    stmt.reset();
    rc = sp.commit();
    return rc;
}

/// Load only new nodes since last persistence (for incremental loading)
/// @param last_saved_id Load only nodes with ID > last_saved_id
/// @return Map of node_id -> node for newly loaded nodes
template <typename T>
std::unordered_map<size_t, HNSWNode<T>>
load_hnsw_nodes_incremental(sqlite3* db, const char* schema, const char* table,
                            size_t last_saved_id, char** pzErr) {
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier");
        throw std::runtime_error("Invalid schema or table identifier");
    }

    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");
    std::string sql =
        "SELECT node_id, data FROM " + nodes_table + " WHERE node_id > ? ORDER BY node_id";

    sqlite3_stmt* raw_stmt = nullptr;
    int rc = sqlite3_prepare_v2(db, sql.c_str(), -1, &raw_stmt, nullptr);
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to prepare incremental load: %s", sqlite3_errmsg(db));
        throw std::runtime_error("Failed to prepare incremental load");
    }
    auto stmt = detail::make_stmt(raw_stmt);
    rc = sqlite3_bind_int64(stmt.get(), 1, static_cast<sqlite3_int64>(last_saved_id));
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to bind incremental load: %s", sqlite3_errmsg(db));
        throw std::runtime_error("Failed to bind incremental load");
    }

    std::unordered_map<size_t, HNSWNode<T>> new_nodes;
    while ((rc = sqlite3_step(stmt.get())) == SQLITE_ROW) {
        size_t node_id = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 0));
        const void* node_blob = sqlite3_column_blob(stmt.get(), 1);
        int node_size = sqlite3_column_bytes(stmt.get(), 1);
        if (!node_blob || node_size <= 0) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Invalid HNSW node blob for rowid %llu",
                                         static_cast<unsigned long long>(node_id));
            throw std::runtime_error("Invalid HNSW node blob");
        }

        HNSWNode<T> node = deserialize_hnsw_node<T>(node_blob, static_cast<size_t>(node_size));
        if (node.id != node_id) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("HNSW node id mismatch for rowid %llu",
                                         static_cast<unsigned long long>(node_id));
            throw std::runtime_error("HNSW node id mismatch");
        }
        new_nodes.emplace(node_id, std::move(node));
    }

    if (rc != SQLITE_DONE) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Failed to iterate HNSW nodes: %s", sqlite3_errmsg(db));
        throw std::runtime_error("Failed to iterate HNSW nodes");
    }

    return new_nodes;
}

/// Get the maximum node ID currently persisted (for incremental persistence tracking)
template <typename T>
size_t get_max_persisted_node_id(sqlite3* db, const char* schema, const char* table, char** pzErr) {
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier");
        throw std::runtime_error("Invalid schema or table identifier");
    }

    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");
    std::string sql = "SELECT MAX(node_id) FROM " + nodes_table;

    sqlite3_stmt* raw_stmt = nullptr;
    int rc = sqlite3_prepare_v2(db, sql.c_str(), -1, &raw_stmt, nullptr);
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr =
                sqlite3_mprintf("Failed to prepare max node ID query: %s", sqlite3_errmsg(db));
        throw std::runtime_error("Failed to prepare max node ID query");
    }
    auto stmt = detail::make_stmt(raw_stmt);

    rc = sqlite3_step(stmt.get());
    if (rc != SQLITE_ROW || sqlite3_column_type(stmt.get(), 0) == SQLITE_NULL) {
        return 0; // No nodes persisted yet
    }

    int64_t max_id = sqlite3_column_int64(stmt.get(), 0);
    return static_cast<size_t>(max_id);
}

/// Checkpoint: Save metadata for incremental persistence coordination
/// Saves current entry point and deleted IDs so incremental loads know where to resume
template <typename T, typename Metric>
int save_hnsw_checkpoint(sqlite3* db, const char* schema, const char* table,
                         const HNSWIndex<T, Metric>& index, char** pzErr) {
    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("Invalid schema or table identifier");
        return SQLITE_ERROR;
    }

    const std::string meta_table = detail::qualified_hnsw_table(schema, table, "_hnsw_meta");

    detail::ScopedSavepoint sp(db, "hnsw_checkpoint");
    int rc = sp.begin();
    if (rc != SQLITE_OK) {
        if (pzErr)
            *pzErr =
                sqlite3_mprintf("Failed to begin checkpoint savepoint: %s", sqlite3_errmsg(db));
        return rc;
    }

    // Save config so checkpointed indices remain loadable without requiring a full save.
    {
        std::string config_sql =
            "INSERT OR REPLACE INTO " + meta_table + " (key, value) VALUES ('config', ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, config_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to prepare checkpoint config: %s", sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);
        auto config_blob = serialize_hnsw_config<T, Metric>(index.config());
        rc = sqlite3_bind_blob(stmt.get(), 1, config_blob.data(),
                               static_cast<int>(config_blob.size()), SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW config: %s", sqlite3_errmsg(db));
            return rc;
        }
        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr =
                    sqlite3_mprintf("Failed to save checkpoint config: %s", sqlite3_errmsg(db));
            return rc;
        }
    }

    // Save entry point
    {
        std::string entry_sql =
            "INSERT OR REPLACE INTO " + meta_table + " (key, value) VALUES ('entry_point', ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, entry_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to prepare checkpoint entry point: %s",
                                         sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);
        uint64_t entry_data[2] = {index.entry_point(), index.max_layer()};
        rc = sqlite3_bind_blob(stmt.get(), 1, entry_data, sizeof(entry_data), SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW entry point: %s", sqlite3_errmsg(db));
            return rc;
        }
        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save checkpoint entry point: %s",
                                         sqlite3_errmsg(db));
            return rc;
        }
    }

    const auto deleted_ids = index.deleted_ids_snapshot();

    // Save deleted IDs
    {
        std::string deleted_sql =
            "INSERT OR REPLACE INTO " + meta_table + " (key, value) VALUES ('deleted_ids', ?)";
        sqlite3_stmt* raw_stmt = nullptr;
        rc = sqlite3_prepare_v2(db, deleted_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to prepare checkpoint deleted_ids: %s",
                                         sqlite3_errmsg(db));
            return rc;
        }
        auto stmt = detail::make_stmt(raw_stmt);
        auto deleted_blob = serialize_deleted_ids(deleted_ids);
        rc = sqlite3_bind_blob(stmt.get(), 1, deleted_blob.data(),
                               static_cast<int>(deleted_blob.size()), SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to bind HNSW deleted_ids: %s", sqlite3_errmsg(db));
            return rc;
        }
        rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_DONE) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to save checkpoint deleted_ids: %s",
                                         sqlite3_errmsg(db));
            return rc;
        }
    }

    rc = sp.commit();
    return rc;
}

/// Get checkpoint info: returns (entry_point_id, entry_point_layer, max_node_id)
template <typename T, typename Metric>
std::tuple<size_t, size_t, size_t> get_hnsw_checkpoint_info(sqlite3* db, const char* schema,
                                                            const char* table) {
    size_t entry_point_id = 0;
    size_t entry_point_layer = 0;
    size_t max_node_id = 0;

    if (!db || !schema || !table || !detail::is_valid_sql_ident(schema) ||
        !detail::is_valid_sql_ident(table)) {
        return {entry_point_id, entry_point_layer, max_node_id};
    }

    const std::string meta_table = detail::qualified_hnsw_table(schema, table, "_hnsw_meta");
    const std::string nodes_table = detail::qualified_hnsw_table(schema, table, "_hnsw_nodes");

    // Load entry point
    {
        std::string entry_sql = "SELECT value FROM " + meta_table + " WHERE key='entry_point'";
        sqlite3_stmt* raw_stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, entry_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc == SQLITE_OK) {
            auto stmt = detail::make_stmt(raw_stmt);
            rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_ROW) {
                const void* entry_blob = sqlite3_column_blob(stmt.get(), 0);
                const int entry_size = sqlite3_column_bytes(stmt.get(), 0);
                if (entry_blob && entry_size == static_cast<int>(sizeof(uint64_t) * 2)) {
                    std::array<uint64_t, 2> entry_data{};
                    std::memcpy(entry_data.data(), entry_blob, sizeof(entry_data));
                    entry_point_id = entry_data[0];
                    entry_point_layer = entry_data[1];
                }
            }
        }
    }

    // Get max node ID
    {
        std::string max_sql = "SELECT MAX(node_id) FROM " + nodes_table;
        sqlite3_stmt* raw_stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, max_sql.c_str(), -1, &raw_stmt, nullptr);
        if (rc == SQLITE_OK) {
            auto stmt = detail::make_stmt(raw_stmt);
            rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_ROW && sqlite3_column_type(stmt.get(), 0) != SQLITE_NULL) {
                max_node_id = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 0));
            }
        }
    }

    return {entry_point_id, entry_point_layer, max_node_id};
}

} // namespace sqlite_vec_cpp::index
