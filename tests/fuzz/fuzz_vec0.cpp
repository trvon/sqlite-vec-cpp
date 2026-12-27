// SPDX-License-Identifier: Apache-2.0 OR MIT
// libFuzzer harness for the vec0 virtual table: CREATE VIRTUAL TABLE, INSERT,
// MATCH, DELETE, and transactional ROLLBACK on an :memory: SQLite database.

#include <sqlite3.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
int sqlite3_vec_init(sqlite3* db, char** pzErrMsg, const sqlite3_api_routines* pApi);
}

namespace {

constexpr std::size_t kMaxInputBytes = 16384;
constexpr std::size_t kMaxOps = 48;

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

    std::int64_t read_rowid() {
        return static_cast<std::int64_t>(read_u8() % 32) + 1;
    }

    void read_blob(std::vector<std::uint8_t>& out, std::size_t byte_len) {
        out.assign(byte_len, 0);
        const std::size_t take = byte_len < rem ? byte_len : rem;
        if (take > 0) {
            std::memcpy(out.data(), ptr, take);
            ptr += take;
            rem -= take;
        }
    }
};

void exec_ignore(sqlite3* db, const std::string& sql) {
    char* err = nullptr;
    (void)sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err);
    sqlite3_free(err);
}

void do_insert_blob(sqlite3* db, std::int64_t rowid, const std::vector<std::uint8_t>& blob) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, "INSERT INTO v(rowid, embedding) VALUES (?, ?)", -1, &stmt,
                           nullptr) != SQLITE_OK) {
        return;
    }
    sqlite3_bind_int64(stmt, 1, rowid);
    sqlite3_bind_blob(stmt, 2, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
    (void)sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

void do_delete_row(sqlite3* db, std::int64_t rowid) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, "DELETE FROM v WHERE rowid = ?", -1, &stmt, nullptr) != SQLITE_OK) {
        return;
    }
    sqlite3_bind_int64(stmt, 1, rowid);
    (void)sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

void do_match_query(sqlite3* db, const std::vector<std::uint8_t>& blob, int k) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(
            db, "SELECT rowid, distance FROM v WHERE embedding MATCH ? AND k = ?", -1, &stmt,
            nullptr) != SQLITE_OK) {
        return;
    }
    sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, k);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        (void)sqlite3_column_int64(stmt, 0);
        (void)sqlite3_column_double(stmt, 1);
    }
    sqlite3_finalize(stmt);
}

void do_insert_text(sqlite3* db, std::int64_t rowid, const std::string& text) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, "INSERT INTO v(rowid, embedding) VALUES (?, vec_f32(?))", -1, &stmt,
                           nullptr) != SQLITE_OK) {
        return;
    }
    sqlite3_bind_int64(stmt, 1, rowid);
    sqlite3_bind_text(stmt, 2, text.data(), static_cast<int>(text.size()), SQLITE_TRANSIENT);
    (void)sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 4 || size > kMaxInputBytes) {
        return 0;
    }

    ScopedDb scoped;
    if (sqlite3_open(":memory:", &scoped.db) != SQLITE_OK || !scoped.db) {
        return 0;
    }

    char* err = nullptr;
    int rc = sqlite3_vec_init(scoped.db, &err, nullptr);
    sqlite3_free(err);
    if (rc != SQLITE_OK) {
        return 0;
    }

    ByteCursor cur{data, size};
    const std::size_t dim = (cur.read_u8() % 16) + 1;
    const std::uint8_t quant_sel = cur.read_u8() % 4;

    std::string create_sql =
        "CREATE VIRTUAL TABLE v USING vec0(embedding float[" + std::to_string(dim) + "]";
    if (quant_sel == 1) {
        create_sql += ", quantization=lvq8";
    } else if (quant_sel == 2) {
        create_sql += ", quantization=lvq4";
    } else if (quant_sel == 3) {
        create_sql += ", quantization=rabitq";
    }
    create_sql += ")";

    if (sqlite3_exec(scoped.db, create_sql.c_str(), nullptr, nullptr, &err) != SQLITE_OK) {
        sqlite3_free(err);
        return 0;
    }

    const std::size_t expected_bytes = dim * sizeof(float);
    std::vector<std::uint8_t> blob;

    for (std::size_t op_idx = 0; op_idx < kMaxOps && cur.rem > 0; ++op_idx) {
        const std::uint8_t op = cur.read_u8() % 6;
        switch (op) {
            case 0: {
                // INSERT with either exact or intentionally mismatched blob length.
                const std::int64_t rowid = cur.read_rowid();
                const std::size_t len =
                    (cur.read_u8() % 5 == 0) ? (cur.read_u8() % 64) : expected_bytes;
                cur.read_blob(blob, len);
                do_insert_blob(scoped.db, rowid, blob);
                break;
            }
            case 1: {
                // MATCH query.
                const int k = static_cast<int>((cur.read_u8() % 16) + 1);
                cur.read_blob(blob, expected_bytes);
                do_match_query(scoped.db, blob, k);
                break;
            }
            case 2: {
                // DELETE.
                do_delete_row(scoped.db, cur.read_rowid());
                break;
            }
            case 3: {
                // Transactional INSERT + ROLLBACK.
                const std::int64_t rowid = cur.read_rowid();
                cur.read_blob(blob, expected_bytes);
                exec_ignore(scoped.db, "BEGIN");
                do_insert_blob(scoped.db, rowid, blob);
                exec_ignore(scoped.db, "ROLLBACK");
                break;
            }
            case 4: {
                // Transactional DELETE + ROLLBACK.
                const std::int64_t rowid = cur.read_rowid();
                exec_ignore(scoped.db, "BEGIN");
                do_delete_row(scoped.db, rowid);
                exec_ignore(scoped.db, "ROLLBACK");
                break;
            }
            case 5: {
                // INSERT via vec_f32(text).
                const std::int64_t rowid = cur.read_rowid();
                const std::size_t tlen = cur.read_u8() % 64;
                cur.read_blob(blob, tlen);
                std::string text(reinterpret_cast<const char*>(blob.data()), blob.size());
                do_insert_text(scoped.db, rowid, text);
                break;
            }
        }
    }

    return 0;
}
