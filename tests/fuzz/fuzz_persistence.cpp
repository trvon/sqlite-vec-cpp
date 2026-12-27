// SPDX-License-Identifier: Apache-2.0 OR MIT
// libFuzzer harness for HNSW persistence deserialization and SQLite shadow-table loading.

#include <sqlite3.h>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

#include <sqlite-vec-cpp/distances/l2.hpp>
#include <sqlite-vec-cpp/index/hnsw.hpp>
#include <sqlite-vec-cpp/index/hnsw_persistence.hpp>

namespace {

using Metric = sqlite_vec_cpp::distances::L2Metric<float>;
constexpr std::size_t kMaxInputBytes = 65536;

struct ScopedDb {
    sqlite3* db = nullptr;
    ~ScopedDb() {
        if (db) {
            sqlite3_close(db);
        }
    }
};

struct ByteCursor {
    const std::uint8_t* ptr;
    std::size_t rem;

    std::uint8_t read_u8() {
        if (rem == 0) {
            return 0;
        }
        std::uint8_t v = *ptr++;
        --rem;
        return v;
    }

    std::uint16_t read_u16() {
        std::uint16_t lo = read_u8();
        std::uint16_t hi = read_u8();
        return static_cast<std::uint16_t>(lo | (hi << 8));
    }

    void read_slice(const std::uint8_t*& out_ptr, std::size_t& out_len) {
        std::size_t want = read_u16();
        if (want > rem) {
            want = rem;
        }
        out_ptr = ptr;
        out_len = want;
        ptr += want;
        rem -= want;
    }
};

void insert_meta(sqlite3* db, const char* key, const std::uint8_t* blob, std::size_t len) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO main.t_hnsw_meta(key, value) VALUES (?, ?)",
                           -1, &stmt, nullptr) != SQLITE_OK) {
        return;
    }
    sqlite3_bind_text(stmt, 1, key, -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 2, blob, static_cast<int>(len), SQLITE_STATIC);
    (void)sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

void insert_node(sqlite3* db, std::int64_t node_id, const std::uint8_t* blob, std::size_t len) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(
            db, "INSERT OR REPLACE INTO main.t_hnsw_nodes(node_id, data) VALUES (?, ?)", -1, &stmt,
            nullptr) != SQLITE_OK) {
        return;
    }
    sqlite3_bind_int64(stmt, 1, node_id);
    sqlite3_bind_blob(stmt, 2, blob, static_cast<int>(len), SQLITE_STATIC);
    (void)sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > kMaxInputBytes) {
        return 0;
    }

    // 1. Direct blob deserializers must reject corrupt input cleanly without crashing or OOM.
    try {
        (void)sqlite_vec_cpp::index::deserialize_hnsw_config<float, Metric>(data, size);
    } catch (const std::exception&) {
    }

    try {
        (void)sqlite_vec_cpp::index::deserialize_deleted_ids(data, size);
    } catch (const std::exception&) {
    }

    try {
        (void)sqlite_vec_cpp::index::deserialize_hnsw_node<float>(data, size);
    } catch (const std::exception&) {
    }

    // 2. Full load_hnsw_index() from corrupted in-memory SQLite shadow tables.
    if (size < 8) {
        return 0;
    }

    ScopedDb scoped;
    if (sqlite3_open(":memory:", &scoped.db) != SQLITE_OK || !scoped.db) {
        return 0;
    }

    const char* schema_sql =
        "CREATE TABLE t_hnsw_meta(key TEXT PRIMARY KEY, value BLOB);"
        "CREATE TABLE t_hnsw_nodes(node_id INTEGER PRIMARY KEY, data BLOB);";
    if (sqlite3_exec(scoped.db, schema_sql, nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }

    ByteCursor cur{data, size};
    const std::uint8_t* slice_ptr = nullptr;
    std::size_t slice_len = 0;

    cur.read_slice(slice_ptr, slice_len);
    insert_meta(scoped.db, "config", slice_ptr, slice_len);

    cur.read_slice(slice_ptr, slice_len);
    insert_meta(scoped.db, "entry_point", slice_ptr, slice_len);

    cur.read_slice(slice_ptr, slice_len);
    insert_meta(scoped.db, "deleted_ids", slice_ptr, slice_len);

    const std::size_t num_nodes = cur.read_u8() % 8;
    for (std::size_t i = 0; i < num_nodes && cur.rem > 0; ++i) {
        std::int64_t node_id = static_cast<std::int64_t>(cur.read_u16());
        cur.read_slice(slice_ptr, slice_len);
        insert_node(scoped.db, node_id, slice_ptr, slice_len);
    }

    char* err = nullptr;
    try {
        auto idx =
            sqlite_vec_cpp::index::load_hnsw_index<float, Metric>(scoped.db, "main", "t", &err);
        (void)idx.size();
    } catch (const std::exception&) {
    }
    sqlite3_free(err);

    return 0;
}
