// SPDX-License-Identifier: Apache-2.0 OR MIT
// Overflow, injection, parsing, and validation tests for vec0, scalar functions, and C API.

#include <sqlite3.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <sqlite-vec-cpp/sqlite/column_defs.hpp>
#include <sqlite-vec-cpp/sqlite/parsers.hpp>
#include <sqlite-vec-cpp/sqlite/vec0_module.hpp>

extern "C" {
int sqlite3_vec_init(sqlite3* db, char** pzErrMsg, const sqlite3_api_routines* pApi);
int sqlite3_vec_distance_l2(const void* vec1, size_t size1, const void* vec2, size_t size2,
                            float* result);
int sqlite3_vec_distance_cosine(const void* vec1, size_t size1, const void* vec2, size_t size2,
                                float* result);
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

sqlite3* open_db() {
    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    CHECK(rc == SQLITE_OK);
    char* err = nullptr;
    rc = sqlite3_vec_init(db, &err, nullptr);
    CHECK(rc == SQLITE_OK);
    sqlite3_free(err);
    return db;
}

int exec(sqlite3* db, const std::string& sql) {
    char* err = nullptr;
    int rc = sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err);
    sqlite3_free(err);
    return rc;
}

void test_dimension_caps_and_schema_parsing() {
    std::cout << "Overflow 1: dimension caps, stoul overflow & schema parsing..." << std::endl;

    sqlite3* db = open_db();

    CHECK(exec(db, "CREATE VIRTUAL TABLE t_zero USING vec0(embedding float[0])") != SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_huge USING vec0(embedding float[65537])") != SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_absurd USING vec0(embedding float[99999999999])") !=
          SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_u64ovf USING vec0(embedding float[99999999999999999999999])") !=
          SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_neg USING vec0(embedding float[-4])") != SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_trail USING vec0(embedding float[4abc])") != SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_empty USING vec0(embedding float[])") != SQLITE_OK);

    // rerank_factor and quantization validation
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_rr_neg USING vec0(embedding float[4], rerank_factor=-1)") !=
          SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_rr_zero USING vec0(embedding float[4], rerank_factor=0)") !=
          SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_rr_huge USING vec0(embedding float[4], rerank_factor=999999)") !=
          SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_rr_bad USING vec0(embedding float[4], rerank_factor=abc)") !=
          SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_q_bad USING vec0(embedding float[4], quantization=bogus)") !=
          SQLITE_OK);

    CHECK(exec(db, "CREATE VIRTUAL TABLE t_max USING vec0(embedding float[65536])") == SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_ok USING vec0(embedding float[4], rerank_factor=8)") ==
          SQLITE_OK);

    // column_defs::vector_byte_size overflow check
    CHECK(sqlite_vec_cpp::sqlite::vector_byte_size(
              sqlite_vec_cpp::sqlite::VectorElementType::Float32,
              std::numeric_limits<std::size_t>::max()) == 0);
    CHECK(sqlite_vec_cpp::sqlite::vector_byte_size(
              sqlite_vec_cpp::sqlite::VectorElementType::Float32, 4) == 16);

    sqlite3_close(db);
    std::cout << "  ✓ invalid dims, stoul overflows, and bad rerank_factor/quantization rejected"
              << std::endl;
}

void test_blob_size_mismatch_and_invalid_types() {
    std::cout << "Overflow 2: blob size mismatch and INTEGER/NULL embedding rejection..."
              << std::endl;

    sqlite3* db = open_db();
    CHECK(exec(db, "CREATE VIRTUAL TABLE t USING vec0(embedding float[4])") == SQLITE_OK);

    int64_t next_rowid = 1;
    auto insert_blob = [&](const std::vector<float>& values) {
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, "INSERT INTO t(rowid, embedding) VALUES (?, ?)", -1, &stmt,
                                    nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_bind_int64(stmt, 1, next_rowid++);
        sqlite3_bind_blob(stmt, 2, values.data(), static_cast<int>(values.size() * sizeof(float)),
                          SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        return rc;
    };

    CHECK(insert_blob({1.0f, 2.0f, 3.0f, 4.0f}) == SQLITE_DONE);
    CHECK(insert_blob({1.0f, 2.0f, 3.0f}) != SQLITE_DONE);
    CHECK(insert_blob({1.0f, 2.0f, 3.0f, 4.0f, 5.0f}) != SQLITE_DONE);

    // Reject NULL, INTEGER, REAL, and empty BLOB embeddings
    CHECK(exec(db, "INSERT INTO t(rowid, embedding) VALUES (10, NULL)") != SQLITE_OK);
    CHECK(exec(db, "INSERT INTO t(rowid, embedding) VALUES (11, 12345)") != SQLITE_OK);
    CHECK(exec(db, "INSERT INTO t(rowid, embedding) VALUES (12, 3.14159)") != SQLITE_OK);
    CHECK(exec(db, "INSERT INTO t(rowid, embedding) VALUES (13, x'')") != SQLITE_OK);

    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(
        db, "SELECT rowid, distance FROM t WHERE embedding MATCH vec_f32('[1,2,3,4]') AND k = 1",
        -1, &stmt, nullptr);
    CHECK(rc == SQLITE_OK);
    rc = sqlite3_step(stmt);
    CHECK(rc == SQLITE_ROW);
    CHECK(sqlite3_column_int64(stmt, 0) == 1);
    sqlite3_finalize(stmt);

    // Huge k must be safely bounded (both ANN and exact paths) without OOM or crash
    rc = sqlite3_prepare_v2(
        db,
        "SELECT rowid FROM t WHERE embedding MATCH vec_f32('[1,2,3,4]') AND k = 9223372036854775807",
        -1, &stmt, nullptr);
    CHECK(rc == SQLITE_OK);
    rc = sqlite3_step(stmt);
    CHECK(rc == SQLITE_ROW);
    CHECK(sqlite3_column_int64(stmt, 0) == 1);
    sqlite3_finalize(stmt);

    rc = sqlite3_prepare_v2(
        db,
        "SELECT rowid FROM t WHERE embedding MATCH vec_f32('[1,2,3,4]') AND rowid >= 1 AND k = "
        "9223372036854775807",
        -1, &stmt, nullptr);
    CHECK(rc == SQLITE_OK);
    rc = sqlite3_step(stmt);
    CHECK(rc == SQLITE_ROW);
    CHECK(sqlite3_column_int64(stmt, 0) == 1);
    sqlite3_finalize(stmt);

    sqlite3_close(db);
    std::cout << "  ✓ mismatched blobs, INTEGER/NULL embeddings, and huge k handled safely"
              << std::endl;
}

void test_column_name_and_sqli_table_names() {
    std::cout << "Overflow 3: embedding column validation & SQLi table names..." << std::endl;

    sqlite3* db = open_db();

    CHECK(exec(db, "CREATE VIRTUAL TABLE t_q USING vec0(a\"\"b float[4])") != SQLITE_OK);
    CHECK(exec(db, "CREATE VIRTUAL TABLE t_named USING vec0(my_vec float[8])") == SQLITE_OK);

    // Create canary table that must survive SQLi-shaped virtual table names
    CHECK(exec(db, "CREATE TABLE secret_canary(id INTEGER PRIMARY KEY, val TEXT)") == SQLITE_OK);
    CHECK(exec(db, "INSERT INTO secret_canary VALUES (1, 'alive')") == SQLITE_OK);

    // Attempt SQL injection via table name containing quotes and DDL
    int rc = exec(
        db,
        "CREATE VIRTUAL TABLE \"evil\"\"; DROP TABLE secret_canary; --\" USING vec0(embedding float[4])");
    if (rc == SQLITE_OK) {
        // Safely quoted: verify insert/query/drop work without touching secret_canary
        CHECK(exec(db, "INSERT INTO \"evil\"\"; DROP TABLE secret_canary; --\"(rowid, embedding) "
                       "VALUES (1, '[1,2,3,4]')") == SQLITE_OK);
        CHECK(exec(db, "DROP TABLE \"evil\"\"; DROP TABLE secret_canary; --\"") == SQLITE_OK);
    }

    // Canary table must still exist and hold its row
    sqlite3_stmt* stmt = nullptr;
    rc = sqlite3_prepare_v2(db, "SELECT val FROM secret_canary WHERE id = 1", -1, &stmt, nullptr);
    CHECK(rc == SQLITE_OK);
    CHECK(sqlite3_step(stmt) == SQLITE_ROW);
    CHECK(std::string(reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0))) == "alive");
    sqlite3_finalize(stmt);

    sqlite3_close(db);
    std::cout << "  ✓ quoted column names rejected; SQLi table names neutralized" << std::endl;
}

void test_corrupt_stored_vector_row() {
    std::cout << "Overflow 4: ANN build over corrupt stored vector row..." << std::endl;

    sqlite3* db = open_db();
    CHECK(exec(db, "CREATE VIRTUAL TABLE t USING vec0(embedding float[4])") == SQLITE_OK);

    for (int i = 1; i <= 8; ++i) {
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, "INSERT INTO t(rowid, embedding) VALUES (?, ?)", -1, &stmt,
                                    nullptr);
        CHECK(rc == SQLITE_OK);
        std::vector<float> v = {static_cast<float>(i), 0.0f, 0.0f, 0.0f};
        sqlite3_bind_int64(stmt, 1, i);
        sqlite3_bind_blob(stmt, 2, v.data(), static_cast<int>(v.size() * sizeof(float)),
                          SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        CHECK(rc == SQLITE_DONE);
    }

    CHECK(exec(db, "UPDATE t_vectors SET embedding = x'DEADBEEFDEAD' WHERE rowid = 3") ==
          SQLITE_OK);

    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(
        db, "SELECT rowid FROM t WHERE embedding MATCH vec_f32('[1,0,0,0]') AND k = 2", -1, &stmt,
        nullptr);
    if (rc == SQLITE_OK) {
        rc = sqlite3_step(stmt);
        CHECK(rc != SQLITE_ROW || sqlite3_column_int64(stmt, 0) != 3);
        sqlite3_finalize(stmt);
    }

    sqlite3_close(db);
    std::cout << "  ✓ corrupt stored row surfaces as clean error, no crash" << std::endl;
}

void test_vec_clamp_and_json_parser_bounds() {
    std::cout << "Overflow 5: vec_clamp(min > max) & bounded JSON float parser..." << std::endl;

    sqlite3* db = open_db();

    // vec_clamp with min > max must fail
    {
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, "SELECT vec_clamp(vec_f32('[1,2,3]'), 10.0, 2.0)", -1,
                                    &stmt, nullptr);
        CHECK(rc == SQLITE_OK);
        rc = sqlite3_step(stmt);
        CHECK(rc != SQLITE_ROW);
        sqlite3_finalize(stmt);
    }

    // parse_json_array on non-NUL-terminated string_view and invalid float tokens
    {
        const char raw[] = {'[', '1', '.', '5', ',', ' ', '2', '.', '5', ']', '9', '9', '9'};
        std::string_view sv(raw, 10); // ends right at ']', NOT NUL-terminated
        auto parsed = sqlite_vec_cpp::sqlite::parse_json_array<float>(sv);
        CHECK(parsed.has_value());
        CHECK(parsed->size() == 2);
        CHECK(std::fabs((*parsed)[0] - 1.5f) < 1e-6f);
        CHECK(std::fabs((*parsed)[1] - 2.5f) < 1e-6f);

        // Unterminated slice ending in digits (must not read trailing '9')
        std::string_view unterminated(raw, 4); // "[1.5"
        auto bad_unterm = sqlite_vec_cpp::sqlite::parse_json_array<float>(unterminated);
        CHECK(!bad_unterm.has_value());

        // Reject NaN, Inf, and hex floats
        CHECK(!sqlite_vec_cpp::sqlite::parse_json_array<float>("[NaN]").has_value());
        CHECK(!sqlite_vec_cpp::sqlite::parse_json_array<float>("[Inf]").has_value());
        CHECK(!sqlite_vec_cpp::sqlite::parse_json_array<float>("[-Infinity]").has_value());
        CHECK(!sqlite_vec_cpp::sqlite::parse_json_array<float>("[0x1p2]").has_value());
        CHECK(!sqlite_vec_cpp::sqlite::parse_json_array<float>("[1e40]").has_value());
    }

    sqlite3_close(db);
    std::cout << "  ✓ vec_clamp bounds and bounded JSON float parser validated" << std::endl;
}

void test_c_api_unaligned_and_invalid_blobs() {
    std::cout << "Overflow 6: C-API unaligned buffers and invalid sizes..." << std::endl;

    const float v1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float v2[4] = {4.0f, 6.0f, 3.0f, 4.0f};

    // Place copies at a 1-byte misaligned offset
    std::vector<std::uint8_t> buf1(sizeof(v1) + 1, 0);
    std::vector<std::uint8_t> buf2(sizeof(v2) + 1, 0);
    std::memcpy(buf1.data() + 1, v1, sizeof(v1));
    std::memcpy(buf2.data() + 1, v2, sizeof(v2));

    float dist = -1.0f;
    CHECK(sqlite3_vec_distance_l2(buf1.data() + 1, sizeof(v1), buf2.data() + 1, sizeof(v2),
                                  &dist) == SQLITE_OK);
    CHECK(std::fabs(dist - 5.0f) < 1e-5f);

    float cos_dist = -1.0f;
    CHECK(sqlite3_vec_distance_cosine(buf1.data() + 1, sizeof(v1), buf1.data() + 1, sizeof(v1),
                                      &cos_dist) == SQLITE_OK);
    CHECK(std::fabs(cos_dist) < 1e-5f);

    // Invalid sizes: 0 bytes, non-multiple of sizeof(float), mismatched sizes
    CHECK(sqlite3_vec_distance_l2(buf1.data(), 0, buf2.data(), 0, &dist) == SQLITE_ERROR);
    CHECK(sqlite3_vec_distance_l2(buf1.data(), 3, buf2.data(), 3, &dist) == SQLITE_ERROR);
    CHECK(sqlite3_vec_distance_l2(buf1.data(), 5, buf2.data(), 5, &dist) == SQLITE_ERROR);
    CHECK(sqlite3_vec_distance_cosine(buf1.data(), 0, buf2.data(), 0, &cos_dist) == SQLITE_ERROR);
    CHECK(sqlite3_vec_distance_cosine(buf1.data(), 6, buf2.data(), 6, &cos_dist) == SQLITE_ERROR);

    std::cout << "  ✓ C-API handles unaligned blobs safely and rejects invalid sizes" << std::endl;
}

void test_nonfinite_blob_rejection_and_exact_search_exclusion() {
    std::cout << "Overflow 7: NaN/Inf BLOB insert rejection & exact search exclusion..."
              << std::endl;

    sqlite3* db = open_db();
    CHECK(exec(db, "CREATE VIRTUAL TABLE t USING vec0(embedding float[4])") == SQLITE_OK);

    auto try_insert_blob = [&](int64_t rowid, const std::vector<float>& vals) {
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(db, "INSERT INTO t(rowid, embedding) VALUES (?, ?)", -1, &stmt,
                                    nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_bind_int64(stmt, 1, rowid);
        sqlite3_bind_blob(stmt, 2, vals.data(), static_cast<int>(vals.size() * sizeof(float)),
                          SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        return rc;
    };

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // Non-finite BLOB inserts must be rejected
    CHECK(try_insert_blob(1, {1.0f, qnan, 0.0f, 0.0f}) != SQLITE_DONE);
    CHECK(try_insert_blob(2, {1.0f, pinf, 0.0f, 0.0f}) != SQLITE_DONE);
    CHECK(try_insert_blob(3, {1.0f, ninf, 0.0f, 0.0f}) != SQLITE_DONE);

    // Insert a normal finite row (rowid 10) and a huge finite row whose L2^2 overflows float (rowid 11)
    CHECK(try_insert_blob(10, {1.0f, 0.0f, 0.0f, 0.0f}) == SQLITE_DONE);
    CHECK(try_insert_blob(11, {-1e20f, 0.0f, 0.0f, 0.0f}) == SQLITE_DONE);

    // Directly inject a NaN row into shadow table _vectors (rowid 12)
    {
        std::vector<float> nan_vec = {qnan, 0.0f, 0.0f, 0.0f};
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(
            db, "INSERT INTO t_vectors(rowid, embedding) VALUES (12, ?)", -1, &stmt, nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_bind_blob(stmt, 1, nan_vec.data(), static_cast<int>(nan_vec.size() * sizeof(float)),
                          SQLITE_TRANSIENT);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
    }

    // Query with [1, 0, 0, 0]:
    // - rowid 10 = [1,0,0,0]: dist_sq = 0 (finite)
    // - rowid 11 = [-1e20,0,0,0]: dist_sq = (1e20 + 1)^2 > FLT_MAX -> +Inf (excluded)
    // - rowid 12 = [NaN,0,0,0]: dist_sq = NaN (excluded, never clamped to 0.0f)
    const std::vector<float> finite_query = {1.0f, 0.0f, 0.0f, 0.0f};

    // 1) Bounded exact search (rowid >= 1 forces exact path; k = 5 uses bounded heap)
    {
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(
            db,
            "SELECT rowid, distance FROM t WHERE embedding MATCH ? AND rowid >= 1 AND k = 5",
            -1, &stmt, nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_bind_blob(stmt, 1, finite_query.data(),
                          static_cast<int>(finite_query.size() * sizeof(float)), SQLITE_TRANSIENT);
        std::vector<int64_t> rowids;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            rowids.push_back(sqlite3_column_int64(stmt, 0));
            double d = sqlite3_column_double(stmt, 1);
            CHECK(std::isfinite(d));
        }
        CHECK(rc == SQLITE_DONE);
        sqlite3_finalize(stmt);
        CHECK(rowids.size() == 1);
        CHECK(rowids[0] == 10);
    }

    // 2) Unbounded exact search (no k -> uses unbounded_results path)
    {
        sqlite3_stmt* stmt = nullptr;
        int rc = sqlite3_prepare_v2(
            db, "SELECT rowid, distance FROM t WHERE embedding MATCH ? AND rowid >= 1", -1, &stmt,
            nullptr);
        CHECK(rc == SQLITE_OK);
        sqlite3_bind_blob(stmt, 1, finite_query.data(),
                          static_cast<int>(finite_query.size() * sizeof(float)), SQLITE_TRANSIENT);
        std::vector<int64_t> rowids;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            rowids.push_back(sqlite3_column_int64(stmt, 0));
            double d = sqlite3_column_double(stmt, 1);
            CHECK(std::isfinite(d));
        }
        CHECK(rc == SQLITE_DONE);
        sqlite3_finalize(stmt);
        CHECK(rowids.size() == 1);
        CHECK(rowids[0] == 10);
    }

    sqlite3_close(db);
    std::cout << "  ✓ NaN/Inf BLOBs rejected; NaN/overflow _vectors rows excluded in exact search"
              << std::endl;
}

} // namespace

int main() {
    std::cout << "=== vec0 Overflow & Validation Tests ===" << std::endl;

    test_dimension_caps_and_schema_parsing();
    test_blob_size_mismatch_and_invalid_types();
    test_column_name_and_sqli_table_names();
    test_corrupt_stored_vector_row();
    test_vec_clamp_and_json_parser_bounds();
    test_c_api_unaligned_and_invalid_blobs();
    test_nonfinite_blob_rejection_and_exact_search_exclusion();

    std::cout << "=== All overflow tests passed ===" << std::endl;
    return 0;
}
