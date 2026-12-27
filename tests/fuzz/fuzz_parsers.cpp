// SPDX-License-Identifier: Apache-2.0 OR MIT
// libFuzzer harness for SQLite vector parsers and schema/type parsers.

#include <sqlite3.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <sqlite-vec-cpp/sqlite/column_defs.hpp>
#include <sqlite-vec-cpp/sqlite/parsers.hpp>
#include <sqlite-vec-cpp/sqlite/vec0_module.hpp>

extern "C" {
int sqlite3_vec_init(sqlite3* db, char** pzErrMsg, const sqlite3_api_routines* pApi);
}

namespace {

constexpr std::size_t kMaxInputBytes = 65536;

struct FuzzDb {
    sqlite3* db = nullptr;
    sqlite3_stmt* stmt_f32 = nullptr;
    sqlite3_stmt* stmt_int8 = nullptr;
    sqlite3_stmt* stmt_bit = nullptr;
    sqlite3_stmt* stmt_to_json = nullptr;

    FuzzDb() {
        if (sqlite3_open(":memory:", &db) == SQLITE_OK && db != nullptr) {
            char* err = nullptr;
            if (sqlite3_vec_init(db, &err, nullptr) == SQLITE_OK) {
                sqlite3_prepare_v2(db, "SELECT vec_f32(?)", -1, &stmt_f32, nullptr);
                sqlite3_prepare_v2(db, "SELECT vec_int8(?)", -1, &stmt_int8, nullptr);
                sqlite3_prepare_v2(db, "SELECT vec_bit(?)", -1, &stmt_bit, nullptr);
                sqlite3_prepare_v2(db, "SELECT vec_to_json(?)", -1, &stmt_to_json, nullptr);
            }
            sqlite3_free(err);
        }
    }

    ~FuzzDb() {
        sqlite3_finalize(stmt_f32);
        sqlite3_finalize(stmt_int8);
        sqlite3_finalize(stmt_bit);
        sqlite3_finalize(stmt_to_json);
        sqlite3_close(db);
    }
};

void run_text_stmt(sqlite3_stmt* stmt, const char* text, int len) {
    if (!stmt) {
        return;
    }
    sqlite3_reset(stmt);
    sqlite3_clear_bindings(stmt);
    sqlite3_bind_text(stmt, 1, text, len, SQLITE_STATIC);
    (void)sqlite3_step(stmt);
}

void run_blob_stmt(sqlite3_stmt* stmt, const void* blob, int len) {
    if (!stmt) {
        return;
    }
    sqlite3_reset(stmt);
    sqlite3_clear_bindings(stmt);
    sqlite3_bind_blob(stmt, 1, blob, len, SQLITE_STATIC);
    (void)sqlite3_step(stmt);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > kMaxInputBytes) {
        return 0;
    }

    // NUL-terminated copy so C string parsers cannot read past the buffer.
    std::string input(reinterpret_cast<const char*>(data), size);
    std::string_view sv(input);

    // 1. JSON array parsers (float, int8_t, double) + JSON formatter round-trip.
    if (auto f32 = sqlite_vec_cpp::sqlite::parse_json_array<float>(sv); f32.has_value()) {
        auto formatted = sqlite_vec_cpp::sqlite::format_vector_as_json<float>(f32.value());
        (void)formatted.size();
    }
    if (auto i8 = sqlite_vec_cpp::sqlite::parse_json_array<std::int8_t>(sv); i8.has_value()) {
        auto formatted = sqlite_vec_cpp::sqlite::format_vector_as_json<std::int8_t>(i8.value());
        (void)formatted.size();
    }
    if (auto f64 = sqlite_vec_cpp::sqlite::parse_json_array<double>(sv); f64.has_value()) {
        (void)f64.value().size();
    }

    // 2. Column element type & distance metric parsers.
    (void)sqlite_vec_cpp::sqlite::parse_element_type(sv);
    (void)sqlite_vec_cpp::sqlite::parse_distance_metric(sv);

    // 3. vec0 virtual table schema parser (split input on ',' or '\0' into argv).
    {
        std::vector<std::string> tokens = {"vec0", "main", "t"};
        std::size_t pos = 0;
        while (pos < input.size() && tokens.size() < 12) {
            std::size_t next = input.find_first_of(",\0", pos, 2);
            if (next == std::string::npos) {
                tokens.emplace_back(input.substr(pos));
                break;
            }
            tokens.emplace_back(input.substr(pos, next - pos));
            pos = next + 1;
        }
        std::vector<const char*> argv;
        argv.reserve(tokens.size());
        for (const auto& tok : tokens) {
            argv.push_back(tok.c_str());
        }
        std::string col_name;
        std::size_t dims = 0;
        sqlite_vec_cpp::index::QuantizationType qtype =
            sqlite_vec_cpp::index::QuantizationType::None;
        std::size_t rerank = 0;
        (void)sqlite_vec_cpp::sqlite::parse_vec0_schema(static_cast<int>(argv.size()), argv.data(),
                                                        col_name, dims, &qtype, &rerank);
    }

    // 4. SQLite scalar value parsers (TEXT and BLOB paths).
    static FuzzDb fdb;
    const int len = static_cast<int>(size);
    run_text_stmt(fdb.stmt_f32, input.data(), len);
    run_blob_stmt(fdb.stmt_f32, data, len);
    run_text_stmt(fdb.stmt_int8, input.data(), len);
    run_blob_stmt(fdb.stmt_int8, data, len);
    run_blob_stmt(fdb.stmt_bit, data, len);
    run_blob_stmt(fdb.stmt_to_json, data, len);

    return 0;
}
