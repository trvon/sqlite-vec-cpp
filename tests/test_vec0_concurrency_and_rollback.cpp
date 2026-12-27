// SPDX-License-Identifier: Apache-2.0 OR MIT
// Concurrency and Transaction/Savepoint Rollback tests for vec0 virtual table.
// Verifies:
//   1. BEGIN; INSERT; ROLLBACK; keeps ANN index synchronized with _vectors.
//   2. SAVEPOINT; DELETE/UPDATE; ROLLBACK TO; keeps ANN index synchronized with _vectors.
//   3. Concurrent multi-threaded readers + writer + xColumn reads on a shared SQLite connection
//      (with barrier synchronization so operations deterministically overlap).

#include <sqlite3.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <sqlite-vec-cpp/sqlite/vec0_module.hpp>

extern "C" {
int sqlite3_vec_init(sqlite3* db, char** pzErrMsg, const sqlite3_api_routines* pApi);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " #expr           \
                      << std::endl;                                                                \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

sqlite3* open_shared_db() {
    sqlite3* db = nullptr;
    int rc = sqlite3_open_v2(
        ":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
        nullptr);
    CHECK(rc == SQLITE_OK);
    char* err = nullptr;
    rc = sqlite3_vec_init(db, &err, nullptr);
    CHECK(rc == SQLITE_OK);
    sqlite3_free(err);
    return db;
}

void exec_ok(sqlite3* db, const std::string& sql) {
    char* err = nullptr;
    int rc = sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        std::cerr << "SQL failed (" << rc << "): " << sql << " -> " << (err ? err : "unknown")
                  << std::endl;
        sqlite3_free(err);
        std::abort();
    }
    sqlite3_free(err);
}

void insert_vec(sqlite3* db, int64_t rowid, const std::vector<float>& vec) {
    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(db, "INSERT INTO vecs(rowid, embedding) VALUES (?, ?)", -1, &stmt,
                                nullptr);
    CHECK(rc == SQLITE_OK);
    sqlite3_bind_int64(stmt, 1, rowid);
    sqlite3_bind_blob(stmt, 2, vec.data(), static_cast<int>(vec.size() * sizeof(float)),
                      SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    CHECK(rc == SQLITE_DONE);
}

std::set<int64_t> query_vectors_table_rowids(sqlite3* db) {
    std::set<int64_t> ids;
    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(db, "SELECT rowid FROM vecs_vectors ORDER BY rowid", -1, &stmt,
                                nullptr);
    CHECK(rc == SQLITE_OK);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        ids.insert(sqlite3_column_int64(stmt, 0));
    }
    CHECK(rc == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ids;
}

std::set<int64_t> query_ann_rowids(sqlite3* db, const std::vector<float>& query, int k) {
    std::set<int64_t> ids;
    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(
        db, "SELECT rowid, embedding, distance FROM vecs WHERE embedding MATCH ? AND k = ?", -1,
        &stmt, nullptr);
    CHECK(rc == SQLITE_OK);
    sqlite3_bind_blob(stmt, 1, query.data(), static_cast<int>(query.size() * sizeof(float)),
                      SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, k);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        ids.insert(sqlite3_column_int64(stmt, 0));
        const void* blob = sqlite3_column_blob(stmt, 1);
        int bytes = sqlite3_column_bytes(stmt, 1);
        CHECK(blob != nullptr && bytes == static_cast<int>(query.size() * sizeof(float)));
    }
    CHECK(rc == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ids;
}

void test_transaction_insert_rollback() {
    std::cout << "Test 1: BEGIN; INSERT; ROLLBACK; keeps ANN in sync with _vectors..."
              << std::endl;

    sqlite3* db = open_shared_db();
    exec_ok(db, "CREATE VIRTUAL TABLE vecs USING vec0(embedding float[4])");

    for (int64_t i = 1; i <= 10; ++i) {
        insert_vec(db, i, {static_cast<float>(i), 0.0f, 0.0f, 0.0f});
    }

    // Warm the ANN index
    auto before = query_ann_rowids(db, {1.0f, 0.0f, 0.0f, 0.0f}, 20);
    CHECK(before == query_vectors_table_rowids(db));
    CHECK(before.size() == 10);

    // Begin transaction, insert new vectors, then ROLLBACK
    exec_ok(db, "BEGIN");
    for (int64_t i = 100; i <= 105; ++i) {
        insert_vec(db, i, {1.0f, 0.0f, 0.0f, 0.0f});
    }
    exec_ok(db, "ROLLBACK");

    auto expected = query_vectors_table_rowids(db);
    auto actual = query_ann_rowids(db, {1.0f, 0.0f, 0.0f, 0.0f}, 20);
    CHECK(expected.size() == 10);
    CHECK(actual == expected);
    for (int64_t i = 100; i <= 105; ++i) {
        CHECK(actual.find(i) == actual.end());
    }

    sqlite3_close(db);
    std::cout << "  ✓ ROLLBACK invalidated ANN index and search matches _vectors" << std::endl;
}

void test_savepoint_delete_and_update_rollback_to() {
    std::cout << "Test 2: SAVEPOINT; DELETE/UPDATE; ROLLBACK TO; keeps ANN in sync..." << std::endl;

    sqlite3* db = open_shared_db();
    exec_ok(db, "CREATE VIRTUAL TABLE vecs USING vec0(embedding float[4])");

    for (int64_t i = 1; i <= 12; ++i) {
        insert_vec(db, i, {static_cast<float>(i), 0.0f, 0.0f, 0.0f});
    }

    // Warm ANN index
    auto initial = query_ann_rowids(db, {1.0f, 0.0f, 0.0f, 0.0f}, 20);
    CHECK(initial == query_vectors_table_rowids(db));
    CHECK(initial.size() == 12);

    // Delete inside savepoint, then rollback to savepoint
    exec_ok(db, "BEGIN");
    exec_ok(db, "SAVEPOINT sp_del");
    exec_ok(db, "DELETE FROM vecs WHERE rowid IN (1, 2, 3, 4)");
    exec_ok(db, "ROLLBACK TO sp_del");
    exec_ok(db, "RELEASE sp_del");
    exec_ok(db, "COMMIT");

    auto after_del_rb = query_ann_rowids(db, {1.0f, 0.0f, 0.0f, 0.0f}, 20);
    CHECK(after_del_rb == query_vectors_table_rowids(db));
    CHECK(after_del_rb.size() == 12);
    CHECK(after_del_rb.count(1) == 1);
    CHECK(after_del_rb.count(2) == 1);

    // Update inside savepoint, then rollback to savepoint
    exec_ok(db, "BEGIN");
    exec_ok(db, "SAVEPOINT sp_upd");
    exec_ok(db, "UPDATE vecs SET embedding = '[999, 999, 999, 999]' WHERE rowid = 1");
    exec_ok(db, "ROLLBACK TO sp_upd");
    exec_ok(db, "RELEASE sp_upd");
    exec_ok(db, "COMMIT");

    // Nearest neighbor to [1, 0, 0, 0] must still be rowid 1 with distance ~0
    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(
        db,
        "SELECT rowid, distance FROM vecs WHERE embedding MATCH vec_f32('[1,0,0,0]') AND k = 1",
        -1, &stmt, nullptr);
    CHECK(rc == SQLITE_OK);
    CHECK(sqlite3_step(stmt) == SQLITE_ROW);
    CHECK(sqlite3_column_int64(stmt, 0) == 1);
    CHECK(std::fabs(sqlite3_column_double(stmt, 1)) < 1e-4);
    sqlite3_finalize(stmt);

    sqlite3_close(db);
    std::cout << "  ✓ SAVEPOINT ROLLBACK TO restored deleted/updated vectors in ANN" << std::endl;
}

class SimpleBarrier {
public:
    explicit SimpleBarrier(size_t count) : threshold_(count), remaining_(count) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (--remaining_ == 0) {
            ++generation_;
            remaining_ = threshold_;
            cv_.notify_all();
        } else {
            size_t gen = generation_;
            cv_.wait(lock, [&] { return gen != generation_; });
        }
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t threshold_;
    size_t remaining_;
    size_t generation_ = 0;
};

void test_concurrent_readers_writer_and_xcolumn() {
    std::cout << "Test 3: Concurrent vec0 readers + writer + xColumn on shared connection..."
              << std::endl;

    sqlite3* db = open_shared_db();
    exec_ok(db, "CREATE VIRTUAL TABLE vecs USING vec0(embedding float[8])");

    for (int64_t i = 1; i <= 64; ++i) {
        std::vector<float> v(8, 0.0f);
        v[static_cast<size_t>(i % 8)] = static_cast<float>(i);
        insert_vec(db, i, v);
    }

    // Warm ANN index before spawning threads
    auto warm = query_ann_rowids(db, {1.0f, 0, 0, 0, 0, 0, 0, 0}, 5);
    CHECK(!warm.empty());

    constexpr int kNumReaders = 4;
    constexpr int kIterations = 40;
    SimpleBarrier barrier(kNumReaders + 1);
    std::atomic<bool> failed{false};

    std::vector<std::thread> threads;
    threads.reserve(kNumReaders + 1);

    // Reader threads: run ANN MATCH queries AND exact queries reading rowid, embedding (xColumn), distance
    for (int r = 0; r < kNumReaders; ++r) {
        threads.emplace_back([&, r]() {
            barrier.arrive_and_wait();
            for (int iter = 0; iter < kIterations; ++iter) {
                std::vector<float> q(8, 0.0f);
                q[static_cast<size_t>((r + iter) % 8)] = static_cast<float>(iter + 1);

                // ANN query exercising xFilter + xColumn(copy_node_vector)
                sqlite3_stmt* stmt = nullptr;
                int rc = sqlite3_prepare_v2(
                    db,
                    "SELECT rowid, embedding, distance FROM vecs WHERE embedding MATCH ? AND k = 5",
                    -1, &stmt, nullptr);
                if (rc != SQLITE_OK) {
                    failed.store(true);
                    return;
                }
                sqlite3_bind_blob(stmt, 1, q.data(), static_cast<int>(q.size() * sizeof(float)),
                                  SQLITE_TRANSIENT);
                while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
                    const void* blob = sqlite3_column_blob(stmt, 1);
                    int bytes = sqlite3_column_bytes(stmt, 1);
                    if (!blob || bytes != static_cast<int>(8 * sizeof(float))) {
                        failed.store(true);
                    }
                }
                sqlite3_finalize(stmt);
                if (rc != SQLITE_DONE) {
                    failed.store(true);
                    return;
                }

                // Exact query exercising xColumn fallback cached stmt_select_embedding
                rc = sqlite3_prepare_v2(
                    db,
                    "SELECT rowid, embedding, distance FROM vecs WHERE embedding MATCH ? AND "
                    "rowid >= 1 AND k = 3",
                    -1, &stmt, nullptr);
                if (rc != SQLITE_OK) {
                    failed.store(true);
                    return;
                }
                sqlite3_bind_blob(stmt, 1, q.data(), static_cast<int>(q.size() * sizeof(float)),
                                  SQLITE_TRANSIENT);
                while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
                    const void* blob = sqlite3_column_blob(stmt, 1);
                    int bytes = sqlite3_column_bytes(stmt, 1);
                    if (!blob || bytes != static_cast<int>(8 * sizeof(float))) {
                        failed.store(true);
                    }
                }
                sqlite3_finalize(stmt);
                if (rc != SQLITE_DONE) {
                    failed.store(true);
                    return;
                }
            }
        });
    }

    // Writer thread: concurrently inserts, updates, and deletes rows via cached xUpdate statements
    threads.emplace_back([&]() {
        barrier.arrive_and_wait();
        for (int iter = 0; iter < kIterations; ++iter) {
            int64_t new_id = 1000 + iter;
            std::vector<float> v(8, 0.0f);
            v[static_cast<size_t>(iter % 8)] = static_cast<float>(iter + 10);

            sqlite3_stmt* ins = nullptr;
            int rc = sqlite3_prepare_v2(db, "INSERT INTO vecs(rowid, embedding) VALUES (?, ?)", -1,
                                        &ins, nullptr);
            if (rc != SQLITE_OK) {
                failed.store(true);
                return;
            }
            sqlite3_bind_int64(ins, 1, new_id);
            sqlite3_bind_blob(ins, 2, v.data(), static_cast<int>(v.size() * sizeof(float)),
                              SQLITE_TRANSIENT);
            rc = sqlite3_step(ins);
            sqlite3_finalize(ins);
            if (rc != SQLITE_DONE) {
                failed.store(true);
                return;
            }

            if (iter % 3 == 0) {
                sqlite3_stmt* del = nullptr;
                rc = sqlite3_prepare_v2(db, "DELETE FROM vecs WHERE rowid = ?", -1, &del, nullptr);
                if (rc != SQLITE_OK) {
                    failed.store(true);
                    return;
                }
                sqlite3_bind_int64(del, 1, new_id);
                rc = sqlite3_step(del);
                sqlite3_finalize(del);
                if (rc != SQLITE_DONE) {
                    failed.store(true);
                    return;
                }
            }
        }
    });

    for (auto& t : threads) {
        t.join();
    }

    CHECK(!failed.load());
    sqlite3_close(db);
    std::cout << "  ✓ concurrent readers + writer + xColumn completed cleanly" << std::endl;
}

void test_cross_connection_ann_cache_consistency() {
    std::cout << "Test 4: Cross-connection ANN cache consistency via PRAGMA data_version..."
              << std::endl;

    namespace fs = std::filesystem;
    const auto unique_tag =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path db_path =
        fs::temp_directory_path() / ("vec0_cross_conn_" + std::to_string(unique_tag) + ".db");
    auto cleanup = [&]() {
        std::error_code ec;
        fs::remove(db_path, ec);
        fs::remove(db_path.string() + "-wal", ec);
        fs::remove(db_path.string() + "-shm", ec);
        fs::remove(db_path.string() + "-journal", ec);
    };
    cleanup();

    auto open_file_db = [&]() {
        sqlite3* db = nullptr;
        const std::string path_str = db_path.string();
        int rc = sqlite3_open_v2(
            path_str.c_str(), &db,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_busy_timeout(db, 5000);
        char* err = nullptr;
        rc = sqlite3_vec_init(db, &err, nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_free(err);
        return db;
    };

    sqlite3* conn_a = open_file_db();
    sqlite3* conn_b = open_file_db();

    exec_ok(conn_a, "CREATE VIRTUAL TABLE vecs USING vec0(embedding float[4])");

    // Conn A inserts row 1 & warms ANN cache
    insert_vec(conn_a, 1, {1.0f, 0.0f, 0.0f, 0.0f});
    auto r1 = query_ann_rowids(conn_a, {1.0f, 0.0f, 0.0f, 0.0f}, 5);
    CHECK(r1 == std::set<int64_t>{1});

    // Conn B deletes row 1 & commits
    exec_ok(conn_b, "BEGIN IMMEDIATE");
    exec_ok(conn_b, "DELETE FROM vecs WHERE rowid = 1");
    exec_ok(conn_b, "COMMIT");

    // Conn A repeats ANN query: must detect data_version change and NOT return row 1
    auto r2 = query_ann_rowids(conn_a, {1.0f, 0.0f, 0.0f, 0.0f}, 5);
    CHECK(r2.empty());

    // Conn B inserts row 2 & commits
    exec_ok(conn_b, "BEGIN IMMEDIATE");
    insert_vec(conn_b, 2, {1.0f, 0.0f, 0.0f, 0.0f});
    exec_ok(conn_b, "COMMIT");

    // Conn A repeats ANN query: must see row 2
    auto r3 = query_ann_rowids(conn_a, {1.0f, 0.0f, 0.0f, 0.0f}, 5);
    CHECK(r3 == std::set<int64_t>{2});

    sqlite3_close(conn_b);
    sqlite3_close(conn_a);
    cleanup();
    std::cout << "  ✓ cross-connection DELETE and INSERT reflected in ANN cache" << std::endl;
}

} // namespace

int main() {
    std::cout << "=== vec0 Concurrency & Rollback Tests ===" << std::endl;

    test_transaction_insert_rollback();
    test_savepoint_delete_and_update_rollback_to();
    test_concurrent_readers_writer_and_xcolumn();
    test_cross_connection_ann_cache_consistency();

    std::cout << "=== All concurrency & rollback tests passed ===" << std::endl;
    return 0;
}
