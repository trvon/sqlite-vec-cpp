#pragma once

#include <sqlite3.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>
#include "../distances/l2.hpp"
#include "../index/hnsw.hpp"
#include "../index/hnsw_persistence.hpp"
#include "../index/hnsw_quantized.hpp"
#include "../utils/error.hpp"
#include "parsers.hpp"

#include <unordered_map>
#include "value.hpp"
#include "vtab.hpp"

namespace sqlite_vec_cpp::sqlite {

// Vec0 Virtual Table Implementation
// Provides full CREATE VIRTUAL TABLE ... USING vec0(...) support
// Compatible with original sqlite-vec C implementation

using Vec0AnnIndex = index::HNSWIndex<float, distances::L2Metric<float>>;
using Vec0QuantizedSearch = index::HNSWQuantizedSearch<float, distances::L2Metric<float>>;

constexpr int kVec0ColRowid = 0;
constexpr int kVec0ColEmbedding = 1;
constexpr int kVec0ColDistance = 2;
constexpr int kVec0ColK = 3;
constexpr int kVec0ColEfSearch = 4;
constexpr int kVec0ColQuery = 5;
constexpr int kVec0ColPhss = 6;
constexpr int kVec0ColPhssCandidates = 7;

constexpr int kVec0PlanFullScan = 0;
constexpr int kVec0PlanAnnMatch = 1 << 0;
constexpr int kVec0PlanAnnHiddenQuery = 1 << 1;
constexpr int kVec0PlanHasK = 1 << 2;
constexpr int kVec0PlanHasEfSearch = 1 << 3;
constexpr int kVec0PlanHasRowidEq = 1 << 4;
constexpr int kVec0PlanHasRowidIn = 1 << 5;
constexpr int kVec0PlanExactMatch = 1 << 6;
constexpr int kVec0PlanExactHiddenQuery = 1 << 7;
constexpr int kVec0PlanHasRowidGt = 1 << 8;
constexpr int kVec0PlanHasRowidGe = 1 << 9;
constexpr int kVec0PlanHasRowidLt = 1 << 10;
constexpr int kVec0PlanHasRowidLe = 1 << 11;
constexpr int kVec0PlanHasPhss = 1 << 12;
constexpr int kVec0PlanHasPhssCandidates = 1 << 13;

constexpr size_t kVec0DefaultK = 10;
constexpr size_t kVec0DefaultEfSearch = 64;
constexpr size_t kVec0DefaultPhssCandidates = 64;
inline constexpr size_t kMaxVec0K = 1'000'000;
inline constexpr size_t kMaxVec0RerankFactor = 1024;

[[nodiscard]] inline bool is_valid_ident(std::string_view ident) noexcept {
    return index::detail::is_valid_sql_ident(ident);
}

[[nodiscard]] inline std::string quote_ident(std::string_view ident) {
    return index::detail::quote_sql_ident(ident);
}

[[nodiscard]] inline std::string vec0_shadow_table_name(std::string_view schema_name,
                                                        std::string_view table_name,
                                                        std::string_view suffix) {
    return index::detail::qualified_hnsw_table(schema_name, table_name, suffix);
}

struct StatementUse {
    sqlite3_stmt* stmt = nullptr;
    explicit StatementUse(sqlite3_stmt* s) noexcept : stmt(s) {}
    StatementUse(const StatementUse&) = delete;
    StatementUse& operator=(const StatementUse&) = delete;
    ~StatementUse() noexcept {
        if (stmt) {
            sqlite3_reset(stmt);
            sqlite3_clear_bindings(stmt);
        }
    }
};

struct Vec0PhssRerankOptions {
    bool enabled = false;
    size_t candidates = kVec0DefaultPhssCandidates;
};

struct Vec0Table;

// Per-db registry of vec0 tables so external code can persist/restore ANN indexes.
inline std::unordered_map<std::string, Vec0Table*>& vec0_table_registry() {
    static std::unordered_map<std::string, Vec0Table*> reg;
    return reg;
}
inline std::mutex& vec0_registry_mutex() {
    static std::mutex m;
    return m;
}
inline std::string vec0_registry_key(sqlite3* db, std::string_view schema_name,
                                     std::string_view table_name) {
    std::ostringstream key;
    key << static_cast<const void*>(db) << '|' << schema_name << '|' << table_name;
    return key.str();
}
inline void vec0_registry_put(sqlite3* db, std::string_view schema_name,
                              std::string_view table_name, Vec0Table* t) {
    std::lock_guard<std::mutex> lk(vec0_registry_mutex());
    vec0_table_registry()[vec0_registry_key(db, schema_name, table_name)] = t;
}
inline void vec0_registry_remove(sqlite3* db, std::string_view schema_name,
                                 std::string_view table_name,
                                 const Vec0Table* expected = nullptr) {
    std::lock_guard<std::mutex> lk(vec0_registry_mutex());
    auto& reg = vec0_table_registry();
    auto it = reg.find(vec0_registry_key(db, schema_name, table_name));
    if (it != reg.end() && (expected == nullptr || it->second == expected)) {
        reg.erase(it);
    }
}
template <typename Fn>
inline auto vec0_with_table(sqlite3* db, std::string_view schema_name, std::string_view table_name,
                            Fn&& fn) -> decltype(fn(static_cast<Vec0Table*>(nullptr))) {
    std::lock_guard<std::mutex> lk(vec0_registry_mutex());
    auto& reg = vec0_table_registry();
    auto it = reg.find(vec0_registry_key(db, schema_name, table_name));
    if (it == reg.end()) {
        return fn(nullptr);
    }
    return fn(it->second);
}

inline constexpr size_t kMaxVec0Dimensions = 65536;

struct Vec0Table {
    sqlite3_vtab base{};
    sqlite3* db = nullptr;
    std::string schema_name;
    std::string table_name;
    std::string embedding_column;
    size_t dimensions = 384;
    bool use_shadow_tables = true;
    std::shared_ptr<Vec0AnnIndex> ann_index;
    bool ann_ready = false;
    int64_t ann_data_version = -1;
    index::QuantizationType quantization_type = index::QuantizationType::None;
    size_t quantized_rerank_factor = 4;
    std::shared_ptr<Vec0QuantizedSearch> quantized_search;
    mutable std::mutex ann_mutex;

    // Separate mutex protecting all cached sqlite3_stmt* lifecycles and uses.
    // Lock ordering invariant: never acquire ann_mutex while holding stmt_mutex or vice versa.
    mutable std::mutex stmt_mutex;

    // Cached prepared statements for xUpdate and xColumn (lazy-prepared, finalized on disconnect/destroy)
    sqlite3_stmt* stmt_select_embedding = nullptr;
    sqlite3_stmt* stmt_delete = nullptr;
    sqlite3_stmt* stmt_insert_with_rowid = nullptr;
    sqlite3_stmt* stmt_insert_auto_rowid = nullptr;
    sqlite3_stmt* stmt_update = nullptr;
    sqlite3_stmt* stmt_data_version = nullptr;

    Vec0Table() = default;

    ~Vec0Table() { finalize_cached_stmts(); }

    void finalize_cached_stmts() {
        std::unique_lock<std::mutex> lock(stmt_mutex);
        auto fin = [](sqlite3_stmt*& s) {
            if (s) {
                sqlite3_finalize(s);
                s = nullptr;
            }
        };
        fin(stmt_select_embedding);
        fin(stmt_delete);
        fin(stmt_insert_with_rowid);
        fin(stmt_insert_auto_rowid);
        fin(stmt_update);
        fin(stmt_data_version);
    }

    int prepare_cached_stmt_locked(const std::unique_lock<std::mutex>&, sqlite3_stmt*& slot,
                                   const std::string& sql) {
        if (!slot) {
            int rc = sqlite3_prepare_v2(db, sql.c_str(), -1, &slot, nullptr);
            if (rc != SQLITE_OK) {
                slot = nullptr;
                return rc;
            }
        } else {
            sqlite3_reset(slot);
            sqlite3_clear_bindings(slot);
        }
        return SQLITE_OK;
    }
};

struct Vec0Cursor {
    sqlite3_vtab_cursor base{};
    Vec0Table* table = nullptr;
    sqlite3_stmt* stmt = nullptr; // For shadow table queries
    int64_t current_rowid = 0;
    bool eof = true;
    bool ann_mode = false;
    float current_distance = 0.0f;
    size_t ann_pos = 0;
    std::vector<std::pair<int64_t, float>> ann_results;
    std::shared_ptr<Vec0AnnIndex> ann_index;
    std::vector<float> embedding_buf;

    Vec0Cursor() = default;

    ~Vec0Cursor() {
        if (stmt) {
            sqlite3_finalize(stmt);
            stmt = nullptr;
        }
    }
};

struct Vec0RowidFilter {
    bool active = false;
    std::unordered_set<int64_t> allowed_rowids;
    std::optional<int64_t> min_rowid;
    std::optional<int64_t> max_rowid;
    bool include_min = true;
    bool include_max = true;

    [[nodiscard]] bool matches(int64_t rowid) const {
        if (!allowed_rowids.empty() && !allowed_rowids.contains(rowid)) {
            return false;
        }
        if (min_rowid) {
            if (include_min) {
                if (rowid < *min_rowid) {
                    return false;
                }
            } else if (rowid <= *min_rowid) {
                return false;
            }
        }
        if (max_rowid) {
            if (include_max) {
                if (rowid > *max_rowid) {
                    return false;
                }
            } else if (rowid >= *max_rowid) {
                return false;
            }
        }
        return true;
    }
};

inline int vec0_set_error(Vec0Table* table, const std::string& message,
                          int rc = SQLITE_CONSTRAINT) {
    VTab(&table->base).set_error(message);
    return rc;
}

inline std::string vec0_vectors_table_name(const Vec0Table& table) {
    return vec0_shadow_table_name(table.schema_name, table.table_name, "_vectors");
}

inline int64_t vec0_query_data_version(Vec0Table* table) {
    std::unique_lock<std::mutex> lock(table->stmt_mutex);
    if (!table->stmt_data_version) {
        std::string sql = "PRAGMA " + quote_ident(table->schema_name) + ".data_version";
        int prep_rc = table->prepare_cached_stmt_locked(lock, table->stmt_data_version, sql);
        if (prep_rc != SQLITE_OK || !table->stmt_data_version) {
            return -1;
        }
    } else {
        sqlite3_reset(table->stmt_data_version);
        sqlite3_clear_bindings(table->stmt_data_version);
    }
    sqlite3_stmt* stmt = table->stmt_data_version;
    StatementUse stmt_guard(stmt);
    int rc = sqlite3_step(stmt);
    if (rc == SQLITE_ROW) {
        return sqlite3_column_int64(stmt, 0);
    }
    return -1;
}

inline void vec0_invalidate_ann_index(Vec0Table* table) {
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    table->quantized_search.reset();
    table->ann_index.reset();
    table->ann_ready = false;
    table->ann_data_version = -1;
}

inline void vec0_set_quantization(Vec0Table* table, index::QuantizationType type,
                                  size_t rerank_factor = 4) {
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    table->quantization_type = type;
    table->quantized_rerank_factor = std::max<size_t>(1, rerank_factor);
    table->quantized_search.reset();
}

inline void vec0_ann_on_delete(Vec0Table* table, int64_t old_rowid) {
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    if (!table->ann_ready || !table->ann_index) {
        return;
    }
    try {
        table->ann_index->remove(static_cast<size_t>(old_rowid));
        if (table->ann_index->needs_compaction()) {
            table->quantized_search.reset();
            table->ann_index = std::make_shared<Vec0AnnIndex>(table->ann_index->compact());
        }
    } catch (...) {
        table->quantized_search.reset();
        table->ann_index.reset();
        table->ann_ready = false;
        table->ann_data_version = -1;
    }
}

inline void vec0_ann_on_insert(Vec0Table* table, int64_t new_rowid, const void* blob, int bytes) {
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    if (!table->ann_ready || !table->ann_index) {
        return;
    }
    if (!blob || bytes <= 0 ||
        static_cast<size_t>(bytes) != table->dimensions * sizeof(float)) {
        return;
    }
    try {
        std::vector<float> vec(table->dimensions);
        std::memcpy(vec.data(), blob, static_cast<size_t>(bytes));
        const size_t id = static_cast<size_t>(new_rowid);
        // If this rowid still exists in nodes_ (e.g., previously soft-deleted and now reused),
        // compact first so insert() registers the new vector cleanly instead of no-oping.
        if (table->ann_index->get_node(id) != nullptr) {
            table->ann_index->remove(id);
            table->quantized_search.reset();
            table->ann_index = std::make_shared<Vec0AnnIndex>(table->ann_index->compact());
        }
        table->ann_index->insert(id, std::span<const float>(vec));
    } catch (...) {
        table->quantized_search.reset();
        table->ann_index.reset();
        table->ann_ready = false;
        table->ann_data_version = -1;
    }
}

inline void vec0_ann_on_update(Vec0Table* table, int64_t old_rowid, int64_t new_rowid,
                               const void* blob, int bytes) {
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    if (!table->ann_ready || !table->ann_index) {
        return;
    }
    try {
        const size_t old_id = static_cast<size_t>(old_rowid);
        const size_t new_id = static_cast<size_t>(new_rowid);
        table->ann_index->remove(old_id);

        if (blob && bytes > 0 && static_cast<size_t>(bytes) == table->dimensions * sizeof(float)) {
            std::vector<float> vec(table->dimensions);
            std::memcpy(vec.data(), blob, static_cast<size_t>(bytes));
            if (table->ann_index->get_node(new_id) != nullptr) {
                table->ann_index->remove(new_id);
                table->quantized_search.reset();
                table->ann_index = std::make_shared<Vec0AnnIndex>(table->ann_index->compact());
            }
            table->ann_index->insert(new_id, std::span<const float>(vec));
        }

        if (table->ann_index->needs_compaction()) {
            table->quantized_search.reset();
            table->ann_index = std::make_shared<Vec0AnnIndex>(table->ann_index->compact());
        }
    } catch (...) {
        table->quantized_search.reset();
        table->ann_index.reset();
        table->ann_ready = false;
        table->ann_data_version = -1;
    }
}

inline Result<std::shared_ptr<Vec0AnnIndex>> vec0_ensure_ann_index(Vec0Table* table) {
    const int64_t current_dv = vec0_query_data_version(table);
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    if (table->ann_ready && table->ann_index && current_dv >= 0 &&
        table->ann_data_version == current_dv) {
        return Result<std::shared_ptr<Vec0AnnIndex>>(table->ann_index);
    }

    table->quantized_search.reset();
    table->ann_index.reset();
    table->ann_ready = false;
    table->ann_data_version = -1;

    const std::string vectors_table = vec0_vectors_table_name(*table);

    sqlite3_stmt* raw_count_stmt = nullptr;
    std::string count_sql = "SELECT COUNT(*) FROM " + vectors_table;
    int rc = sqlite3_prepare_v2(table->db, count_sql.c_str(), -1, &raw_count_stmt, nullptr);
    if (rc != SQLITE_OK) {
        return err<std::shared_ptr<Vec0AnnIndex>>(Error::sqlite_error(
            std::string("Failed to count vec0 rows: ") + sqlite3_errmsg(table->db), rc));
    }
    auto count_stmt = index::detail::make_stmt(raw_count_stmt);

    size_t row_count = 0;
    rc = sqlite3_step(count_stmt.get());
    if (rc == SQLITE_ROW) {
        row_count = static_cast<size_t>(sqlite3_column_int64(count_stmt.get(), 0));
    } else if (rc != SQLITE_DONE) {
        return err<std::shared_ptr<Vec0AnnIndex>>(Error::sqlite_error(
            std::string("Failed to step vec0 row count: ") + sqlite3_errmsg(table->db), rc));
    }
    count_stmt.reset();

    auto cfg = Vec0AnnIndex::Config::for_corpus(std::max<size_t>(row_count, 1), table->dimensions);
    cfg.normalize_vectors = false;

    auto ann_index = std::make_shared<Vec0AnnIndex>(cfg);
    ann_index->reserve(row_count);

    sqlite3_stmt* raw_scan_stmt = nullptr;
    std::string scan_sql = "SELECT rowid, " + quote_ident(table->embedding_column) + " FROM " +
                           vectors_table + " ORDER BY rowid";
    rc = sqlite3_prepare_v2(table->db, scan_sql.c_str(), -1, &raw_scan_stmt, nullptr);
    if (rc != SQLITE_OK) {
        return err<std::shared_ptr<Vec0AnnIndex>>(Error::sqlite_error(
            std::string("Failed to scan vec0 vectors: ") + sqlite3_errmsg(table->db), rc));
    }
    auto scan_stmt = index::detail::make_stmt(raw_scan_stmt);

    const bool use_parallel_build = row_count >= 256 && std::thread::hardware_concurrency() > 1;
    std::vector<size_t> parallel_ids;
    std::vector<std::vector<float>> parallel_vectors;
    std::vector<std::span<const float>> parallel_spans;
    if (use_parallel_build) {
        parallel_ids.reserve(row_count);
        parallel_vectors.reserve(row_count);
        parallel_spans.reserve(row_count);
    }

    const size_t expected_bytes = table->dimensions * sizeof(float);
    std::vector<float> aligned_vec(table->dimensions);

    while ((rc = sqlite3_step(scan_stmt.get())) == SQLITE_ROW) {
        std::int64_t rowid = sqlite3_column_int64(scan_stmt.get(), 0);
        const void* blob = sqlite3_column_blob(scan_stmt.get(), 1);
        int bytes = sqlite3_column_bytes(scan_stmt.get(), 1);

        if (!blob || bytes <= 0) {
            continue;
        }

        if (static_cast<size_t>(bytes) != expected_bytes) {
            return err<std::shared_ptr<Vec0AnnIndex>>(Error::invalid_argument(
                "vec0 stored vector size mismatch for rowid " + std::to_string(rowid)));
        }

        std::memcpy(aligned_vec.data(), blob, expected_bytes);
        if (use_parallel_build) {
            parallel_ids.push_back(static_cast<size_t>(rowid));
            parallel_vectors.push_back(aligned_vec);
        } else {
            ann_index->insert_single_threaded(static_cast<size_t>(rowid),
                                              std::span<const float>(aligned_vec));
        }
    }

    if (rc != SQLITE_DONE) {
        return err<std::shared_ptr<Vec0AnnIndex>>(Error::sqlite_error(
            std::string("Failed while rebuilding vec0 ANN index: ") + sqlite3_errmsg(table->db),
            rc));
    }

    scan_stmt.reset();
    if (use_parallel_build) {
        for (const auto& vector : parallel_vectors) {
            parallel_spans.emplace_back(std::span<const float>(vector));
        }
        ann_index->build_parallel(std::span<const size_t>(parallel_ids),
                                  std::span<const std::span<const float>>(parallel_spans), 0);
    }
    table->ann_index = ann_index;
    table->ann_ready = true;
    table->ann_data_version = current_dv;
    return Result<std::shared_ptr<Vec0AnnIndex>>(ann_index);
}

/// Restore a previously-built ANN index into a vec0 table (called after reopen).
/// This avoids the O(n log n) HNSW build on every restart.
inline void vec0_restore_ann_index(Vec0Table* table, std::shared_ptr<Vec0AnnIndex> index) {
    const int64_t current_dv = vec0_query_data_version(table);
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    table->quantized_search.reset();
    table->ann_index = std::move(index);
    table->ann_ready = true;
    table->ann_data_version = current_dv;
}

/// Ensure a fresh quantized search wrapper is built for the current ANN index.
/// Returns both the base ANN index and quantized search wrapper so the base index
/// is guaranteed to stay alive for the entire query.
inline std::pair<std::shared_ptr<Vec0AnnIndex>, std::shared_ptr<Vec0QuantizedSearch>>
vec0_ensure_quantized_search(Vec0Table* table, const std::shared_ptr<Vec0AnnIndex>& ann_index) {
    std::lock_guard<std::mutex> lock(table->ann_mutex);
    if (table->quantization_type == index::QuantizationType::None || !ann_index) {
        return {ann_index, nullptr};
    }
    auto active_index = (table->ann_ready && table->ann_index) ? table->ann_index : ann_index;
    const bool needs_rebuild =
        !table->quantized_search ||
        &table->quantized_search->base_index() != active_index.get() ||
        table->quantized_search->quantization_type() != table->quantization_type ||
        !table->quantized_search->has_quantization() || table->quantized_search->is_stale();
    if (needs_rebuild) {
        Vec0QuantizedSearch::Config qcfg;
        qcfg.quantization = table->quantization_type;
        qcfg.rerank_factor = table->quantized_rerank_factor;
        auto qsearch = std::make_shared<Vec0QuantizedSearch>(*active_index, qcfg);
        qsearch->build_quantization();
        table->quantized_search = std::move(qsearch);
    }
    return {active_index, table->quantized_search};
}

inline Result<std::vector<float>> vec0_parse_query_vector(Vec0Table* table,
                                                          const Value& query_value) {
    auto parsed_query = parse_vector_from_value<float>(query_value);
    if (!parsed_query) {
        return err<std::vector<float>>(parsed_query.error());
    }
    if (parsed_query->size() != table->dimensions) {
        return err<std::vector<float>>(Error::invalid_argument(
            "vec0 query dimension mismatch: expected " + std::to_string(table->dimensions) +
            ", got " + std::to_string(parsed_query->size())));
    }
    return Result<std::vector<float>>(std::move(parsed_query.value()));
}

struct Vec0AnnQueryResult {
    std::vector<std::pair<int64_t, float>> results;
    std::shared_ptr<Vec0AnnIndex> ann_index;
};

inline Result<Vec0AnnQueryResult>
vec0_run_ann_query(Vec0Table* table, const Value& query_value, size_t k, size_t ef_search,
                   const Vec0RowidFilter& rowid_filter,
                   const Vec0PhssRerankOptions& phss_options = {}) {
    auto parsed_query = vec0_parse_query_vector(table, query_value);
    if (!parsed_query) {
        return err<Vec0AnnQueryResult>(parsed_query.error());
    }

    auto ann_index = vec0_ensure_ann_index(table);
    if (!ann_index) {
        return err<Vec0AnnQueryResult>(ann_index.error());
    }

    auto live_index = ann_index.value();

    typename Vec0AnnIndex::FilterFn filter;
    std::vector<size_t> route_entry_points;
    if (rowid_filter.active) {
        filter = [&rowid_filter](size_t rowid) {
            return rowid_filter.matches(static_cast<int64_t>(rowid));
        };
        if (!rowid_filter.allowed_rowids.empty()) {
            std::vector<int64_t> ordered_rowids(rowid_filter.allowed_rowids.begin(),
                                                rowid_filter.allowed_rowids.end());
            std::sort(ordered_rowids.begin(), ordered_rowids.end());
            constexpr size_t kMaxRouteEntryPoints = 4;
            const size_t entry_count = std::min(kMaxRouteEntryPoints, ordered_rowids.size());
            route_entry_points.reserve(entry_count);
            for (size_t i = 0; i < entry_count; ++i) {
                const size_t index =
                    entry_count == 1 ? 0 : i * (ordered_rowids.size() - 1) / (entry_count - 1);
                route_entry_points.push_back(static_cast<size_t>(ordered_rowids[index]));
            }
        }
    }

    std::vector<std::pair<size_t, float>> raw_results;
    if (phss_options.enabled) {
        typename Vec0AnnIndex::PhssRerankConfig cfg;
        cfg.enabled = true;
        cfg.candidates = std::max(k, phss_options.candidates);
        raw_results = live_index->search_phss_rerank_with_filter(
            std::span<const float>(parsed_query.value()), k, ef_search, cfg, filter,
            route_entry_points);
    } else {
        // Synchronizes quantization_type read under table->ann_mutex inside
        // vec0_ensure_quantized_search. Applies to both unfiltered and filtered queries.
        auto [live_ann, qsearch] = vec0_ensure_quantized_search(table, live_index);
        live_index = std::move(live_ann);
        if (qsearch) {
            raw_results = qsearch->search_with_filter(
                std::span<const float>(parsed_query.value()), k, ef_search, filter,
                route_entry_points);
        } else if (route_entry_points.empty()) {
            raw_results = live_index->search_read_mostly_with_filter(
                std::span<const float>(parsed_query.value()), k, ef_search, filter);
        } else {
            raw_results = live_index->search_read_mostly_with_filter_from_entries(
                std::span<const float>(parsed_query.value()), k, ef_search, filter,
                route_entry_points);
        }
    }

    Vec0AnnQueryResult out;
    out.ann_index = std::move(live_index);
    out.results.reserve(raw_results.size());
    for (const auto& [id, dist] : raw_results) {
        out.results.emplace_back(static_cast<int64_t>(id), dist);
    }

    return Result<Vec0AnnQueryResult>(std::move(out));
}

inline Result<std::vector<std::pair<int64_t, float>>>
vec0_run_exact_query(Vec0Table* table, const Value& query_value, std::optional<size_t> k,
                     const Vec0RowidFilter& rowid_filter) {
    auto parsed_query = vec0_parse_query_vector(table, query_value);
    if (!parsed_query) {
        return err<std::vector<std::pair<int64_t, float>>>(parsed_query.error());
    }

    // Small-filter fast-path: if allowed_rowids is small, push an IN (...) predicate
    // directly into SQLite's INTEGER PRIMARY KEY B-tree instead of full-scanning _vectors.
    constexpr size_t kSmallFilterThreshold = 128;
    std::vector<int64_t> small_filter_ids;
    const bool use_small_filter_sql =
        rowid_filter.active && !rowid_filter.allowed_rowids.empty() &&
        rowid_filter.allowed_rowids.size() <= kSmallFilterThreshold;
    if (use_small_filter_sql) {
        small_filter_ids.reserve(rowid_filter.allowed_rowids.size());
        for (int64_t rid : rowid_filter.allowed_rowids) {
            if (rowid_filter.matches(rid)) {
                small_filter_ids.push_back(rid);
            }
        }
        if (small_filter_ids.empty()) {
            return Result<std::vector<std::pair<int64_t, float>>>(
                std::vector<std::pair<int64_t, float>>{});
        }
        std::sort(small_filter_ids.begin(), small_filter_ids.end());
    }

    sqlite3_stmt* raw_stmt = nullptr;
    std::string sql;
    const std::string quoted_col = quote_ident(table->embedding_column);
    if (use_small_filter_sql) {
        std::ostringstream oss;
        oss << "SELECT rowid, " << quoted_col << " FROM " << vec0_vectors_table_name(*table)
            << " WHERE rowid IN (";
        for (size_t i = 0; i < small_filter_ids.size(); ++i) {
            if (i > 0) {
                oss << ',';
            }
            oss << '?';
        }
        oss << ") ORDER BY rowid";
        sql = oss.str();
    } else {
        sql = "SELECT rowid, " + quoted_col + " FROM " + vec0_vectors_table_name(*table) +
              " ORDER BY rowid";
    }

    int rc = sqlite3_prepare_v2(table->db, sql.c_str(), -1, &raw_stmt, nullptr);
    if (rc != SQLITE_OK) {
        return err<std::vector<std::pair<int64_t, float>>>(Error::sqlite_error(
            std::string("Failed to scan vec0 vectors for exact query: ") +
                sqlite3_errmsg(table->db),
            rc));
    }
    auto stmt = index::detail::make_stmt(raw_stmt);

    if (use_small_filter_sql) {
        for (size_t i = 0; i < small_filter_ids.size(); ++i) {
            rc = sqlite3_bind_int64(stmt.get(), static_cast<int>(i + 1), small_filter_ids[i]);
            if (rc != SQLITE_OK) {
                return err<std::vector<std::pair<int64_t, float>>>(Error::sqlite_error(
                    std::string("Failed to bind rowid filter for exact query: ") +
                        sqlite3_errmsg(table->db),
                    rc));
            }
        }
    }

    const std::span<const float> query_span(parsed_query.value());
    std::vector<float> buffer(table->dimensions);

    // Bounded max-heap of (dist_sq, rowid) when k is specified: avoids per-row sqrt and full sort.
    const bool use_heap = k.has_value();
    const size_t limit_k = std::min<size_t>(k.value_or(0), kMaxVec0K);
    auto heap_cmp = [](const std::pair<float, int64_t>& lhs,
                       const std::pair<float, int64_t>& rhs) {
        return lhs.first < rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    };
    std::vector<std::pair<float, int64_t>> top_heap;
    if (use_heap && limit_k > 0) {
        top_heap.reserve(std::min<size_t>(limit_k, 4096) + 1);
    }
    std::vector<std::pair<int64_t, float>> unbounded_results;

    while ((rc = sqlite3_step(stmt.get())) == SQLITE_ROW) {
        int64_t rowid = sqlite3_column_int64(stmt.get(), 0);
        if (!use_small_filter_sql && !rowid_filter.matches(rowid)) {
            continue;
        }

        const void* blob = sqlite3_column_blob(stmt.get(), 1);
        int bytes = sqlite3_column_bytes(stmt.get(), 1);
        if (!blob || bytes <= 0 ||
            static_cast<size_t>(bytes) != table->dimensions * sizeof(float)) {
            return err<std::vector<std::pair<int64_t, float>>>(Error::invalid_argument(
                "vec0 exact query encountered stored vector size mismatch for rowid " +
                std::to_string(rowid)));
        }

        std::memcpy(buffer.data(), blob, static_cast<size_t>(bytes));
        const float dist_sq =
            distances::l2_squared_distance(query_span, std::span<const float>(buffer));
        if (!std::isfinite(dist_sq)) {
            continue;
        }

        if (use_heap) {
            if (limit_k == 0) {
                continue;
            }
            if (top_heap.size() < limit_k) {
                top_heap.emplace_back(dist_sq, rowid);
                std::push_heap(top_heap.begin(), top_heap.end(), heap_cmp);
            } else if (dist_sq < top_heap.front().first ||
                       (dist_sq == top_heap.front().first && rowid < top_heap.front().second)) {
                std::pop_heap(top_heap.begin(), top_heap.end(), heap_cmp);
                top_heap.back() = {dist_sq, rowid};
                std::push_heap(top_heap.begin(), top_heap.end(), heap_cmp);
            }
        } else {
            unbounded_results.emplace_back(rowid, dist_sq);
        }
    }

    if (rc != SQLITE_DONE) {
        return err<std::vector<std::pair<int64_t, float>>>(Error::sqlite_error(
            std::string("Failed during vec0 exact query scan: ") + sqlite3_errmsg(table->db), rc));
    }

    stmt.reset();

    if (use_heap) {
        std::sort_heap(top_heap.begin(), top_heap.end(), heap_cmp);
        std::vector<std::pair<int64_t, float>> results;
        results.reserve(top_heap.size());
        for (const auto& [dist_sq, rowid] : top_heap) {
            results.emplace_back(rowid, std::sqrt(std::max(0.0f, dist_sq)));
        }
        return Result<std::vector<std::pair<int64_t, float>>>(std::move(results));
    }

    std::sort(unbounded_results.begin(), unbounded_results.end(),
              [](const auto& lhs, const auto& rhs) {
                  return lhs.second < rhs.second ||
                         (lhs.second == rhs.second && lhs.first < rhs.first);
              });
    for (auto& [rowid, dist_sq] : unbounded_results) {
        (void)rowid;
        dist_sq = std::sqrt(std::max(0.0f, dist_sq));
    }
    return Result<std::vector<std::pair<int64_t, float>>>(std::move(unbounded_results));
}

inline Result<Vec0RowidFilter> vec0_extract_rowid_filter(int idxNum, int argc, sqlite3_value** argv,
                                                         int& arg_idx) {
    Vec0RowidFilter filter;

    if ((idxNum & kVec0PlanHasRowidEq) != 0) {
        if (arg_idx >= argc) {
            return err<Vec0RowidFilter>(
                Error::invalid_argument("vec0 ANN query missing rowid equality argument"));
        }
        filter.active = true;
        filter.allowed_rowids.insert(sqlite3_value_int64(argv[arg_idx++]));
    }

    if ((idxNum & kVec0PlanHasRowidIn) != 0) {
        if (arg_idx >= argc) {
            return err<Vec0RowidFilter>(
                Error::invalid_argument("vec0 ANN query missing rowid IN argument"));
        }

        filter.active = true;
        sqlite3_value* list_value = argv[arg_idx++];
        sqlite3_value* item_value = nullptr;
        int rc = sqlite3_vtab_in_first(list_value, &item_value);
        if (rc != SQLITE_OK && rc != SQLITE_DONE) {
            return err<Vec0RowidFilter>(
                Error::sqlite_error("Failed to iterate vec0 rowid IN values", rc));
        }
        while (rc == SQLITE_OK && item_value) {
            filter.allowed_rowids.insert(sqlite3_value_int64(item_value));
            rc = sqlite3_vtab_in_next(list_value, &item_value);
        }
        if (rc != SQLITE_DONE) {
            return err<Vec0RowidFilter>(
                Error::sqlite_error("Failed to advance vec0 rowid IN values", rc));
        }
    }

    if ((idxNum & kVec0PlanHasRowidGt) != 0) {
        if (arg_idx >= argc) {
            return err<Vec0RowidFilter>(
                Error::invalid_argument("vec0 query missing rowid greater-than argument"));
        }
        filter.active = true;
        filter.min_rowid = sqlite3_value_int64(argv[arg_idx++]);
        filter.include_min = false;
    }

    if ((idxNum & kVec0PlanHasRowidGe) != 0) {
        if (arg_idx >= argc) {
            return err<Vec0RowidFilter>(
                Error::invalid_argument("vec0 query missing rowid greater-equal argument"));
        }
        filter.active = true;
        filter.min_rowid = sqlite3_value_int64(argv[arg_idx++]);
        filter.include_min = true;
    }

    if ((idxNum & kVec0PlanHasRowidLt) != 0) {
        if (arg_idx >= argc) {
            return err<Vec0RowidFilter>(
                Error::invalid_argument("vec0 query missing rowid less-than argument"));
        }
        filter.active = true;
        filter.max_rowid = sqlite3_value_int64(argv[arg_idx++]);
        filter.include_max = false;
    }

    if ((idxNum & kVec0PlanHasRowidLe) != 0) {
        if (arg_idx >= argc) {
            return err<Vec0RowidFilter>(
                Error::invalid_argument("vec0 query missing rowid less-equal argument"));
        }
        filter.active = true;
        filter.max_rowid = sqlite3_value_int64(argv[arg_idx++]);
        filter.include_max = true;
    }

    return Result<Vec0RowidFilter>(std::move(filter));
}

// Helper: Parse CREATE VIRTUAL TABLE statement for embedding column, dimensions,
// and optional quantization / rerank_factor settings.
inline bool parse_vec0_schema(int argc, const char* const* argv, std::string& embedding_col,
                              size_t& dims, index::QuantizationType* out_quant = nullptr,
                              size_t* out_rerank_factor = nullptr,
                              std::string* out_error = nullptr) {
    // Format: CREATE VIRTUAL TABLE name USING vec0(embedding float[dims], quantization=rabitq, rerank_factor=4)
    embedding_col = "embedding"; // default
    dims = 384;                  // default
    if (out_quant) {
        *out_quant = index::QuantizationType::None;
    }
    if (out_rerank_factor) {
        *out_rerank_factor = 4;
    }
    if (out_error) {
        out_error->clear();
    }

    auto set_err = [&](std::string msg) {
        if (out_error) {
            *out_error = std::move(msg);
        }
    };

    auto trim = [](std::string s) {
        size_t b = 0;
        while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
            ++b;
        }
        size_t e = s.size();
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
            --e;
        }
        return s.substr(b, e - b);
    };
    auto to_lower = [](std::string s) {
        for (char& ch : s) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return s;
    };
    auto parse_strict_size = [](std::string_view token, size_t& out) -> bool {
        if (token.empty()) {
            return false;
        }
        size_t val = 0;
        const char* begin = token.data();
        const char* end = begin + token.size();
        auto [ptr, ec] = std::from_chars(begin, end, val);
        if (ec != std::errc{} || ptr != end) {
            return false;
        }
        out = val;
        return true;
    };

    bool found_embedding = false;
    for (int i = 3; i < argc; i++) {
        if (!argv[i]) {
            set_err("null schema argument");
            return false;
        }
        std::string arg(argv[i]);

        // Look for pattern: column_name float[dimensions]
        auto float_pos = arg.find("float[");
        if (!found_embedding && float_pos != std::string::npos) {
            // Extract column name (everything before "float[")
            embedding_col = trim(arg.substr(0, float_pos));

            // Extract dimensions
            auto end_bracket = arg.find(']', float_pos);
            if (end_bracket == std::string::npos) {
                set_err("missing closing ']' in float[dimensions]");
                return false;
            }
            std::string trailing = trim(arg.substr(end_bracket + 1));
            if (!trailing.empty()) {
                set_err("unexpected trailing characters after float[dimensions]");
                return false;
            }
            std::string dim_str = trim(arg.substr(float_pos + 6, end_bracket - float_pos - 6));
            size_t parsed_dims = 0;
            if (!parse_strict_size(dim_str, parsed_dims)) {
                set_err("invalid dimensions: '" + dim_str + "'");
                return false;
            }
            dims = parsed_dims;
            found_embedding = true;
            continue;
        }

        // Optional key=value options (e.g., quantization=rabitq, rerank_factor=4)
        auto eq_pos = arg.find('=');
        if (eq_pos != std::string::npos) {
            std::string key = to_lower(trim(arg.substr(0, eq_pos)));
            std::string val = to_lower(trim(arg.substr(eq_pos + 1)));
            // Strip optional quotes around value
            if (val.size() >= 2 &&
                ((val.front() == '\'' && val.back() == '\'') ||
                 (val.front() == '"' && val.back() == '"'))) {
                val = val.substr(1, val.size() - 2);
            }
            if (key == "quantization") {
                if (val == "rabitq") {
                    if (out_quant)
                        *out_quant = index::QuantizationType::RaBitQ;
                } else if (val == "lvq8") {
                    if (out_quant)
                        *out_quant = index::QuantizationType::LVQ8;
                } else if (val == "lvq4") {
                    if (out_quant)
                        *out_quant = index::QuantizationType::LVQ4;
                } else if (val == "none" || val == "fp32" || val == "off") {
                    if (out_quant)
                        *out_quant = index::QuantizationType::None;
                } else {
                    set_err("invalid quantization option: '" + val + "'");
                    return false;
                }
            } else if (key == "rerank_factor") {
                size_t parsed_rerank = 0;
                if (!parse_strict_size(val, parsed_rerank) || parsed_rerank == 0 ||
                    parsed_rerank > kMaxVec0RerankFactor) {
                    set_err("rerank_factor must be an integer in [1, " +
                            std::to_string(kMaxVec0RerankFactor) + "]");
                    return false;
                }
                if (out_rerank_factor) {
                    *out_rerank_factor = parsed_rerank;
                }
            }
        }
    }
    return found_embedding;
}

// Helper: Create shadow tables for vec0 storage
inline int create_shadow_tables(sqlite3* db, const char* schema, const char* table,
                                const char* embedding_col, [[maybe_unused]] size_t dims,
                                char** pzErr) {
    // Note: dims parameter is reserved for future use (validation, typed vectors)
    (void)dims;

    const std::string meta_table = vec0_shadow_table_name(schema, table, "_metadata");
    const std::string vec_table = vec0_shadow_table_name(schema, table, "_vectors");
    const std::string quoted_col = quote_ident(embedding_col);

    // Shadow table for metadata
    std::string meta_sql = "CREATE TABLE IF NOT EXISTS " + meta_table +
                           " (rowid INTEGER PRIMARY KEY AUTOINCREMENT, data BLOB)";

    char* err = nullptr;
    int rc = sqlite3_exec(db, meta_sql.c_str(), nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        if (pzErr && err) {
            *pzErr = sqlite3_mprintf("Failed to create metadata shadow table: %s", err);
        }
        sqlite3_free(err);
        return rc;
    }

    // Shadow table for vectors
    std::string vec_sql = "CREATE TABLE IF NOT EXISTS " + vec_table +
                          " (rowid INTEGER PRIMARY KEY, " + quoted_col + " BLOB)";

    rc = sqlite3_exec(db, vec_sql.c_str(), nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        if (pzErr && err) {
            *pzErr = sqlite3_mprintf("Failed to create vectors shadow table: %s", err);
        }
        sqlite3_free(err);
        return rc;
    }

    return SQLITE_OK;
}

// xCreate: Called when CREATE VIRTUAL TABLE is executed
inline int vec0Create(sqlite3* db, void* pAux, int argc, const char* const* argv,
                      sqlite3_vtab** ppVTab, char** pzErr) {
    (void)pAux;
    try {
        // Enable shadow table writes through xUpdate
        sqlite3_vtab_config(db, SQLITE_VTAB_DIRECTONLY);

        if (argc < 3 || !argv[1] || !argv[2]) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("vec0: insufficient arguments");
            return SQLITE_ERROR;
        }

        const std::string_view schema_sv(argv[1]);
        const std::string_view table_sv(argv[2]);
        if (!is_valid_ident(schema_sv) || !is_valid_ident(table_sv)) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("vec0: invalid schema or table name");
            return SQLITE_ERROR;
        }

        std::string embedding_col;
        size_t dims = 0;
        index::QuantizationType quant_type = index::QuantizationType::None;
        size_t rerank_factor = 4;
        std::string parse_error;
        parse_vec0_schema(argc, argv, embedding_col, dims, &quant_type, &rerank_factor,
                          &parse_error);
        if (!parse_error.empty()) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("vec0: %s", parse_error.c_str());
            return SQLITE_ERROR;
        }

        if (dims == 0 || dims > kMaxVec0Dimensions) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("vec0: dimensions must be in [1, %llu], got %llu",
                                         static_cast<unsigned long long>(kMaxVec0Dimensions),
                                         static_cast<unsigned long long>(dims));
            return SQLITE_ERROR;
        }
        if (!is_valid_ident(embedding_col) || embedding_col.find('"') != std::string::npos) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("vec0: invalid embedding column name");
            return SQLITE_ERROR;
        }

        auto table = std::make_unique<Vec0Table>();
        table->db = db;
        table->schema_name.assign(schema_sv);
        table->table_name.assign(table_sv);
        table->embedding_column = embedding_col;
        table->dimensions = dims;
        table->quantization_type = quant_type;
        table->quantized_rerank_factor = rerank_factor;

        // Create shadow tables for actual storage
        int rc = create_shadow_tables(db, table->schema_name.c_str(), table->table_name.c_str(),
                                      embedding_col.c_str(), dims, pzErr);
        if (rc != SQLITE_OK) {
            return rc;
        }

        // Declare virtual table schema
        std::string schema = "CREATE TABLE x(rowid INTEGER PRIMARY KEY, " +
                             quote_ident(embedding_col) +
                             ", distance HIDDEN, k HIDDEN, ef_search HIDDEN, query HIDDEN, "
                             "phss HIDDEN, phss_candidates HIDDEN)";

        rc = sqlite3_declare_vtab(db, schema.c_str());
        if (rc != SQLITE_OK) {
            if (pzErr)
                *pzErr = sqlite3_mprintf("Failed to declare vtab schema: %s", sqlite3_errmsg(db));
            return rc;
        }

        Vec0Table* raw_table = table.release();
        *ppVTab = &raw_table->base;
        vec0_registry_put(raw_table->db, raw_table->schema_name, raw_table->table_name, raw_table);
        return SQLITE_OK;
    } catch (const std::bad_alloc&) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("vec0: out of memory");
        return SQLITE_NOMEM;
    } catch (const std::exception& e) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("vec0: %s", e.what());
        return SQLITE_ERROR;
    } catch (...) {
        if (pzErr)
            *pzErr = sqlite3_mprintf("vec0: unknown exception");
        return SQLITE_ERROR;
    }
}

// xConnect: Called when connecting to existing virtual table
inline int vec0Connect(sqlite3* db, void* pAux, int argc, const char* const* argv,
                       sqlite3_vtab** ppVTab, char** pzErr) {
    // For vec0, Connect behaves same as Create (shadow tables already exist)
    return vec0Create(db, pAux, argc, argv, ppVTab, pzErr);
}

// xDisconnect: Called when disconnecting from table
inline int vec0Disconnect(sqlite3_vtab* pVTab) {
    try {
        auto* table = reinterpret_cast<Vec0Table*>(pVTab);
        vec0_registry_remove(table->db, table->schema_name, table->table_name, table);
        table->finalize_cached_stmts();
        delete table;
        return SQLITE_OK;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

// xDestroy: Called when DROP TABLE is executed
inline int vec0Destroy(sqlite3_vtab* pVTab) {
    try {
        auto* table = reinterpret_cast<Vec0Table*>(pVTab);
        // Finalize cached statements before dropping shadow tables
        table->finalize_cached_stmts();

        const std::string meta_table =
            vec0_shadow_table_name(table->schema_name, table->table_name, "_metadata");
        const std::string vec_table =
            vec0_shadow_table_name(table->schema_name, table->table_name, "_vectors");

        char* err = nullptr;
        std::string drop_meta = "DROP TABLE IF EXISTS " + meta_table;
        int rc = sqlite3_exec(table->db, drop_meta.c_str(), nullptr, nullptr, &err);
        if (rc != SQLITE_OK) {
            std::string msg = "vec0 failed to drop metadata shadow table: ";
            msg += err ? err : sqlite3_errmsg(table->db);
            sqlite3_free(err);
            return vec0_set_error(table, msg, rc);
        }

        std::string drop_vec = "DROP TABLE IF EXISTS " + vec_table;
        rc = sqlite3_exec(table->db, drop_vec.c_str(), nullptr, nullptr, &err);
        if (rc != SQLITE_OK) {
            std::string msg = "vec0 failed to drop vectors shadow table: ";
            msg += err ? err : sqlite3_errmsg(table->db);
            sqlite3_free(err);
            return vec0_set_error(table, msg, rc);
        }

        vec0_registry_remove(table->db, table->schema_name, table->table_name, table);
        delete table;
        return SQLITE_OK;
    } catch (const std::bad_alloc&) {
        return SQLITE_NOMEM;
    } catch (const std::exception& e) {
        if (pVTab) {
            VTab(pVTab).set_error(e.what());
        }
        return SQLITE_ERROR;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

// xBestIndex: Query planner callback
inline int vec0BestIndex(sqlite3_vtab* pVTab, sqlite3_index_info* pInfo) {
    try {
        (void)pVTab;

        int match_constraint = -1;
    int query_constraint = -1;
    int k_constraint = -1;
    int ef_constraint = -1;
    int phss_constraint = -1;
    int phss_candidates_constraint = -1;
    int rowid_eq_constraint = -1;
    int rowid_in_constraint = -1;
    int rowid_gt_constraint = -1;
    int rowid_ge_constraint = -1;
    int rowid_lt_constraint = -1;
    int rowid_le_constraint = -1;

    for (int i = 0; i < pInfo->nConstraint; ++i) {
        const auto& constraint = pInfo->aConstraint[i];
        if (!constraint.usable) {
            continue;
        }

        if (constraint.iColumn == kVec0ColEmbedding &&
            constraint.op == SQLITE_INDEX_CONSTRAINT_MATCH && match_constraint < 0) {
            match_constraint = i;
        } else if (constraint.iColumn == kVec0ColQuery &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_EQ && query_constraint < 0) {
            query_constraint = i;
        } else if (constraint.iColumn == kVec0ColK && constraint.op == SQLITE_INDEX_CONSTRAINT_EQ &&
                   k_constraint < 0) {
            k_constraint = i;
        } else if (constraint.iColumn == kVec0ColEfSearch &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_EQ && ef_constraint < 0) {
            ef_constraint = i;
        } else if (constraint.iColumn == kVec0ColPhss &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_EQ && phss_constraint < 0) {
            phss_constraint = i;
        } else if (constraint.iColumn == kVec0ColPhssCandidates &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_EQ && phss_candidates_constraint < 0) {
            phss_candidates_constraint = i;
        } else if ((constraint.iColumn == kVec0ColRowid || constraint.iColumn < 0) &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_EQ) {
            if (sqlite3_vtab_in(pInfo, i, -1)) {
                if (rowid_in_constraint < 0 && rowid_eq_constraint < 0) {
                    rowid_in_constraint = i;
                }
            } else if (rowid_eq_constraint < 0 && rowid_in_constraint < 0) {
                rowid_eq_constraint = i;
            }
        } else if ((constraint.iColumn == kVec0ColRowid || constraint.iColumn < 0) &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_GT && rowid_gt_constraint < 0) {
            rowid_gt_constraint = i;
        } else if ((constraint.iColumn == kVec0ColRowid || constraint.iColumn < 0) &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_GE && rowid_ge_constraint < 0) {
            rowid_ge_constraint = i;
        } else if ((constraint.iColumn == kVec0ColRowid || constraint.iColumn < 0) &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_LT && rowid_lt_constraint < 0) {
            rowid_lt_constraint = i;
        } else if ((constraint.iColumn == kVec0ColRowid || constraint.iColumn < 0) &&
                   constraint.op == SQLITE_INDEX_CONSTRAINT_LE && rowid_le_constraint < 0) {
            rowid_le_constraint = i;
        }
    }

    const bool has_query_constraint = (match_constraint >= 0 || query_constraint >= 0);
    const bool has_rowid_range = (rowid_gt_constraint >= 0 || rowid_ge_constraint >= 0 ||
                                  rowid_lt_constraint >= 0 || rowid_le_constraint >= 0);
    const bool safe_ann_order =
        (pInfo->nOrderBy == 0) ||
        (pInfo->nOrderBy == 1 && pInfo->aOrderBy[0].iColumn == kVec0ColDistance &&
         !pInfo->aOrderBy[0].desc);
    const bool ann_eligible =
        has_query_constraint && k_constraint >= 0 && !has_rowid_range && safe_ann_order;

    int next_argv = 1;
    if (ann_eligible && match_constraint >= 0) {
        pInfo->idxNum |= kVec0PlanAnnMatch;
        pInfo->aConstraintUsage[match_constraint].argvIndex = next_argv++;
        pInfo->aConstraintUsage[match_constraint].omit = 1;
        if (query_constraint >= 0) {
            pInfo->aConstraintUsage[query_constraint].omit = 1;
        }
    } else if (ann_eligible && query_constraint >= 0) {
        pInfo->idxNum |= kVec0PlanAnnHiddenQuery;
        pInfo->aConstraintUsage[query_constraint].argvIndex = next_argv++;
        pInfo->aConstraintUsage[query_constraint].omit = 1;
    } else if (match_constraint >= 0) {
        pInfo->idxNum |= kVec0PlanExactMatch;
        pInfo->aConstraintUsage[match_constraint].argvIndex = next_argv++;
        pInfo->aConstraintUsage[match_constraint].omit = 1;
        if (query_constraint >= 0) {
            pInfo->aConstraintUsage[query_constraint].omit = 1;
        }
    } else if (query_constraint >= 0) {
        pInfo->idxNum |= kVec0PlanExactHiddenQuery;
        pInfo->aConstraintUsage[query_constraint].argvIndex = next_argv++;
        pInfo->aConstraintUsage[query_constraint].omit = 1;
    }

    if ((pInfo->idxNum & (kVec0PlanAnnMatch | kVec0PlanAnnHiddenQuery | kVec0PlanExactMatch |
                          kVec0PlanExactHiddenQuery)) != 0) {
        if (k_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasK;
            pInfo->aConstraintUsage[k_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[k_constraint].omit = 1;
        }
        if (ef_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasEfSearch;
            pInfo->aConstraintUsage[ef_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[ef_constraint].omit = 1;
        }
        if (phss_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasPhss;
            pInfo->aConstraintUsage[phss_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[phss_constraint].omit = 1;
        }
        if (phss_candidates_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasPhssCandidates;
            pInfo->aConstraintUsage[phss_candidates_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[phss_candidates_constraint].omit = 1;
        }
        if (rowid_eq_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasRowidEq;
            pInfo->aConstraintUsage[rowid_eq_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[rowid_eq_constraint].omit = 1;
        }
        if (rowid_in_constraint >= 0) {
            sqlite3_vtab_in(pInfo, rowid_in_constraint, 1);
            pInfo->idxNum |= kVec0PlanHasRowidIn;
            pInfo->aConstraintUsage[rowid_in_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[rowid_in_constraint].omit = 1;
        }
        if (rowid_gt_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasRowidGt;
            pInfo->aConstraintUsage[rowid_gt_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[rowid_gt_constraint].omit = 1;
        }
        if (rowid_ge_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasRowidGe;
            pInfo->aConstraintUsage[rowid_ge_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[rowid_ge_constraint].omit = 1;
        }
        if (rowid_lt_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasRowidLt;
            pInfo->aConstraintUsage[rowid_lt_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[rowid_lt_constraint].omit = 1;
        }
        if (rowid_le_constraint >= 0) {
            pInfo->idxNum |= kVec0PlanHasRowidLe;
            pInfo->aConstraintUsage[rowid_le_constraint].argvIndex = next_argv++;
            pInfo->aConstraintUsage[rowid_le_constraint].omit = 1;
        }

        bool orders_by_distance =
            (pInfo->nOrderBy == 1 && pInfo->aOrderBy[0].iColumn == kVec0ColDistance &&
             !pInfo->aOrderBy[0].desc);
        const bool ann_plan = (pInfo->idxNum & (kVec0PlanAnnMatch | kVec0PlanAnnHiddenQuery)) != 0;
        pInfo->orderByConsumed = (ann_plan && orders_by_distance) ? 1 : 0;
        pInfo->estimatedCost = ann_plan ? 1000.0 : 100000.0;
        pInfo->estimatedRows =
            static_cast<sqlite3_int64>(k_constraint >= 0 ? kVec0DefaultK : 1000000);
        const bool is_match = (pInfo->idxNum & (kVec0PlanAnnMatch | kVec0PlanExactMatch)) != 0;
        if (ann_plan) {
            pInfo->idxStr = sqlite3_mprintf(is_match ? "ann-match" : "ann-query");
        } else {
            pInfo->idxStr = sqlite3_mprintf(is_match ? "exact-match" : "exact-query");
        }
        pInfo->needToFreeIdxStr = 1;
    } else {
        pInfo->estimatedCost = 1000000.0;
        pInfo->estimatedRows = 1000000;
        pInfo->idxNum = kVec0PlanFullScan;
        pInfo->idxStr = sqlite3_mprintf("fullscan");
        pInfo->needToFreeIdxStr = 1;
    }

    return SQLITE_OK;
    } catch (const std::bad_alloc&) {
        return SQLITE_NOMEM;
    } catch (const std::exception& e) {
        if (pVTab) {
            VTab(pVTab).set_error(e.what());
        }
        return SQLITE_ERROR;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

// xOpen: Create a new cursor
inline int vec0Open(sqlite3_vtab* pVTab, sqlite3_vtab_cursor** ppCursor) {
    try {
        auto* table = reinterpret_cast<Vec0Table*>(pVTab);
        auto* cursor = new Vec0Cursor();
        cursor->table = table;
        *ppCursor = &cursor->base;
        return SQLITE_OK;
    } catch (const std::bad_alloc&) {
        return SQLITE_NOMEM;
    } catch (const std::exception& e) {
        if (pVTab) {
            VTab(pVTab).set_error(e.what());
        }
        return SQLITE_ERROR;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

// xClose: Destroy cursor
inline int vec0Close(sqlite3_vtab_cursor* pCursor) {
    try {
        auto* cursor = reinterpret_cast<Vec0Cursor*>(pCursor);
        delete cursor;
        return SQLITE_OK;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

// xFilter: Begin iteration
inline int vec0Filter(sqlite3_vtab_cursor* pCursor, int idxNum, const char* idxStr, int argc,
                      sqlite3_value** argv) {
    (void)idxStr;
    auto* cursor = reinterpret_cast<Vec0Cursor*>(pCursor);
    auto* table = cursor->table;

    try {
        cursor->ann_mode = false;
        cursor->ann_results.clear();
        cursor->ann_index.reset();
        cursor->ann_pos = 0;
        cursor->current_distance = 0.0f;

        // Prepare query on shadow table
        if (cursor->stmt) {
            sqlite3_finalize(cursor->stmt);
            cursor->stmt = nullptr;
        }

        if ((idxNum & (kVec0PlanAnnMatch | kVec0PlanAnnHiddenQuery | kVec0PlanExactMatch |
                       kVec0PlanExactHiddenQuery)) != 0) {
            if (argc < 1) {
                cursor->eof = true;
                return vec0_set_error(table, "vec0 vector query missing vector argument",
                                      SQLITE_MISUSE);
            }

            int arg_idx = 0;
            Value query_value(argv[arg_idx++]);
            std::optional<size_t> k;
            size_t ef_search = kVec0DefaultEfSearch;
            Vec0PhssRerankOptions phss_options;

            if ((idxNum & kVec0PlanHasK) != 0) {
                if (arg_idx >= argc) {
                    cursor->eof = true;
                    return vec0_set_error(table, "vec0 vector query missing k argument",
                                          SQLITE_MISUSE);
                }
                const int64_t raw_k = sqlite3_value_int64(argv[arg_idx++]);
                const int64_t clamped_k =
                    std::clamp<int64_t>(raw_k, 1, static_cast<int64_t>(kMaxVec0K));
                k = static_cast<size_t>(clamped_k);
            }

            const size_t min_ef = k.value_or(kVec0DefaultK);
            if ((idxNum & kVec0PlanHasEfSearch) != 0) {
                if (arg_idx >= argc) {
                    cursor->eof = true;
                    return vec0_set_error(table, "vec0 ANN query missing ef_search argument",
                                          SQLITE_MISUSE);
                }
                const int64_t raw_ef = sqlite3_value_int64(argv[arg_idx++]);
                const int64_t clamped_ef = std::clamp<int64_t>(
                    raw_ef, static_cast<int64_t>(min_ef), static_cast<int64_t>(kMaxVec0K));
                ef_search = static_cast<size_t>(clamped_ef);
            } else {
                ef_search = std::min<size_t>(std::max(ef_search, min_ef), kMaxVec0K);
            }

            if ((idxNum & kVec0PlanHasPhss) != 0) {
                if (arg_idx >= argc) {
                    cursor->eof = true;
                    return vec0_set_error(table, "vec0 ANN query missing phss argument",
                                          SQLITE_MISUSE);
                }
                phss_options.enabled = sqlite3_value_int(argv[arg_idx++]) != 0;
            }

            if ((idxNum & kVec0PlanHasPhssCandidates) != 0) {
                if (arg_idx >= argc) {
                    cursor->eof = true;
                    return vec0_set_error(table, "vec0 ANN query missing phss_candidates argument",
                                          SQLITE_MISUSE);
                }
                const int64_t raw_cand = sqlite3_value_int64(argv[arg_idx++]);
                const int64_t clamped_cand = std::clamp<int64_t>(
                    raw_cand, static_cast<int64_t>(min_ef), static_cast<int64_t>(kMaxVec0K));
                phss_options.candidates = static_cast<size_t>(clamped_cand);
            }

            auto rowid_filter = vec0_extract_rowid_filter(idxNum, argc, argv, arg_idx);
            if (!rowid_filter) {
                cursor->eof = true;
                return vec0_set_error(table, rowid_filter.error().message, SQLITE_ERROR);
            }

            const bool ann_plan = (idxNum & (kVec0PlanAnnMatch | kVec0PlanAnnHiddenQuery)) != 0;
            if (ann_plan) {
                auto ann_res = vec0_run_ann_query(table, query_value, k.value_or(kVec0DefaultK),
                                                  ef_search, rowid_filter.value(), phss_options);
                if (!ann_res) {
                    cursor->eof = true;
                    return vec0_set_error(table, ann_res.error().message, SQLITE_ERROR);
                }
                cursor->ann_results = std::move(ann_res.value().results);
                cursor->ann_index = std::move(ann_res.value().ann_index);
            } else {
                auto exact_res = vec0_run_exact_query(table, query_value, k, rowid_filter.value());
                if (!exact_res) {
                    cursor->eof = true;
                    return vec0_set_error(table, exact_res.error().message, SQLITE_ERROR);
                }
                cursor->ann_results = std::move(exact_res.value());
                cursor->ann_index.reset();
            }

            cursor->ann_mode = true;
            cursor->eof = cursor->ann_results.empty();
            if (!cursor->eof) {
                cursor->current_rowid = cursor->ann_results[0].first;
                cursor->current_distance = cursor->ann_results[0].second;
            }

            return SQLITE_OK;
        }

        std::string sql = "SELECT rowid, " + quote_ident(table->embedding_column) + " FROM " +
                          vec0_vectors_table_name(*table) + " ORDER BY rowid";

        int rc = sqlite3_prepare_v2(table->db, sql.c_str(), -1, &cursor->stmt, nullptr);
        if (rc != SQLITE_OK) {
            cursor->eof = true;
            return vec0_set_error(
                table, std::string("vec0 failed to prepare scan: ") + sqlite3_errmsg(table->db),
                rc);
        }

        // Advance to first row
        rc = sqlite3_step(cursor->stmt);
        if (rc == SQLITE_ROW) {
            cursor->current_rowid = sqlite3_column_int64(cursor->stmt, 0);
            cursor->eof = false;
            return SQLITE_OK;
        }
        if (rc == SQLITE_DONE) {
            cursor->eof = true;
            return SQLITE_OK;
        }

        cursor->eof = true;
        return vec0_set_error(
            table, std::string("vec0 scan step failed: ") + sqlite3_errmsg(table->db), rc);
    } catch (const std::bad_alloc&) {
        cursor->eof = true;
        return vec0_set_error(table, "vec0 filter: out of memory", SQLITE_NOMEM);
    } catch (const std::exception& e) {
        cursor->eof = true;
        return vec0_set_error(table, e.what(), SQLITE_ERROR);
    } catch (...) {
        cursor->eof = true;
        return vec0_set_error(table, "vec0 filter: unknown exception", SQLITE_ERROR);
    }
}

// xNext: Advance to next row
inline int vec0Next(sqlite3_vtab_cursor* pCursor) {
    auto* cursor = reinterpret_cast<Vec0Cursor*>(pCursor);
    try {
        if (cursor->ann_mode) {
            if (cursor->eof) {
                return SQLITE_OK;
            }

            ++cursor->ann_pos;
            if (cursor->ann_pos >= cursor->ann_results.size()) {
                cursor->eof = true;
            } else {
                cursor->current_rowid = cursor->ann_results[cursor->ann_pos].first;
                cursor->current_distance = cursor->ann_results[cursor->ann_pos].second;
            }
            return SQLITE_OK;
        }

        if (!cursor->stmt || cursor->eof) {
            return SQLITE_OK;
        }

        int rc = sqlite3_step(cursor->stmt);
        if (rc == SQLITE_ROW) {
            cursor->current_rowid = sqlite3_column_int64(cursor->stmt, 0);
            cursor->eof = false;
            return SQLITE_OK;
        }
        if (rc == SQLITE_DONE) {
            cursor->eof = true;
            return SQLITE_OK;
        }

        cursor->eof = true;
        return vec0_set_error(
            cursor->table,
            std::string("vec0 next step failed: ") + sqlite3_errmsg(cursor->table->db), rc);
    } catch (const std::bad_alloc&) {
        cursor->eof = true;
        return vec0_set_error(cursor->table, "vec0 next: out of memory", SQLITE_NOMEM);
    } catch (const std::exception& e) {
        cursor->eof = true;
        return vec0_set_error(cursor->table, e.what(), SQLITE_ERROR);
    } catch (...) {
        cursor->eof = true;
        return vec0_set_error(cursor->table, "vec0 next: unknown exception", SQLITE_ERROR);
    }
}

// xEof: Check if at end of result set
inline int vec0Eof(sqlite3_vtab_cursor* pCursor) {
    auto* cursor = reinterpret_cast<Vec0Cursor*>(pCursor);
    return cursor->eof ? 1 : 0;
}

// xColumn: Return column value
inline int vec0Column(sqlite3_vtab_cursor* pCursor, sqlite3_context* ctx, int col) {
    auto* cursor = reinterpret_cast<Vec0Cursor*>(pCursor);
    try {
        if (cursor->ann_mode) {
            if (cursor->eof) {
                sqlite3_result_null(ctx);
                return SQLITE_OK;
            }

            if (col == kVec0ColRowid) {
                sqlite3_result_int64(ctx, cursor->current_rowid);
                return SQLITE_OK;
            }

            if (col == kVec0ColEmbedding) {
                if (cursor->ann_index &&
                    cursor->ann_index->copy_node_vector(static_cast<size_t>(cursor->current_rowid),
                                                        cursor->embedding_buf) &&
                    !cursor->embedding_buf.empty()) {
                    sqlite3_result_blob(
                        ctx, cursor->embedding_buf.data(),
                        static_cast<int>(cursor->embedding_buf.size() * sizeof(float)),
                        SQLITE_TRANSIENT);
                    return SQLITE_OK;
                }

                std::string sql = "SELECT " + quote_ident(cursor->table->embedding_column) +
                                  " FROM " + vec0_vectors_table_name(*cursor->table) +
                                  " WHERE rowid=?";
                std::unique_lock<std::mutex> lock(cursor->table->stmt_mutex);
                int rc = cursor->table->prepare_cached_stmt_locked(
                    lock, cursor->table->stmt_select_embedding, sql);
                if (rc != SQLITE_OK || !cursor->table->stmt_select_embedding) {
                    std::string msg = std::string("vec0 column prepare failed: ") +
                                      sqlite3_errmsg(cursor->table->db);
                    sqlite3_result_error(ctx, msg.c_str(), -1);
                    return vec0_set_error(cursor->table, msg,
                                          rc != SQLITE_OK ? rc : SQLITE_ERROR);
                }
                sqlite3_stmt* stmt = cursor->table->stmt_select_embedding;
                StatementUse stmt_guard(stmt);
                rc = sqlite3_bind_int64(stmt, 1, cursor->current_rowid);
                if (rc != SQLITE_OK) {
                    std::string msg = std::string("vec0 column bind failed: ") +
                                      sqlite3_errmsg(cursor->table->db);
                    sqlite3_result_error(ctx, msg.c_str(), -1);
                    return vec0_set_error(cursor->table, msg, rc);
                }
                rc = sqlite3_step(stmt);
                if (rc == SQLITE_ROW) {
                    const void* blob = sqlite3_column_blob(stmt, 0);
                    int bytes = sqlite3_column_bytes(stmt, 0);
                    if (blob && bytes > 0) {
                        sqlite3_result_blob(ctx, blob, bytes, SQLITE_TRANSIENT);
                    } else {
                        sqlite3_result_null(ctx);
                    }
                    return SQLITE_OK;
                }
                if (rc == SQLITE_DONE) {
                    sqlite3_result_null(ctx);
                    return SQLITE_OK;
                }
                std::string msg =
                    std::string("vec0 column step failed: ") + sqlite3_errmsg(cursor->table->db);
                sqlite3_result_error(ctx, msg.c_str(), -1);
                return vec0_set_error(cursor->table, msg, rc);
            }

            if (col == kVec0ColDistance) {
                sqlite3_result_double(ctx, cursor->current_distance);
                return SQLITE_OK;
            }

            sqlite3_result_null(ctx);
            return SQLITE_OK;
        }

        if (!cursor->stmt || cursor->eof) {
            sqlite3_result_null(ctx);
            return SQLITE_OK;
        }

        if (col == kVec0ColRowid) {
            // rowid column
            sqlite3_result_int64(ctx, cursor->current_rowid);
        } else if (col == kVec0ColEmbedding) {
            // embedding column
            const void* blob = sqlite3_column_blob(cursor->stmt, 1);
            int bytes = sqlite3_column_bytes(cursor->stmt, 1);
            if (blob && bytes > 0) {
                sqlite3_result_blob(ctx, blob, bytes, SQLITE_TRANSIENT);
            } else {
                sqlite3_result_null(ctx);
            }
        } else if (col == kVec0ColDistance) {
            sqlite3_result_null(ctx);
        } else {
            sqlite3_result_null(ctx);
        }

        return SQLITE_OK;
    } catch (const std::bad_alloc&) {
        sqlite3_result_error_nomem(ctx);
        return SQLITE_NOMEM;
    } catch (const std::exception& e) {
        sqlite3_result_error(ctx, e.what(), -1);
        return vec0_set_error(cursor->table, e.what(), SQLITE_ERROR);
    } catch (...) {
        sqlite3_result_error(ctx, "vec0 column: unknown exception", -1);
        return vec0_set_error(cursor->table, "vec0 column: unknown exception", SQLITE_ERROR);
    }
}

// xRowid: Return current rowid
inline int vec0Rowid(sqlite3_vtab_cursor* pCursor, sqlite3_int64* pRowid) {
    auto* cursor = reinterpret_cast<Vec0Cursor*>(pCursor);
    *pRowid = cursor->current_rowid;
    return SQLITE_OK;
}

// xUpdate: INSERT, UPDATE, DELETE operations
inline int vec0Update(sqlite3_vtab* pVTab, int argc, sqlite3_value** argv, sqlite3_int64* pRowid) {
    auto* table = reinterpret_cast<Vec0Table*>(pVTab);
    try {
        // DELETE: argc==1, argv[0]=old_rowid
        if (argc == 1) {
            const int64_t old_rowid = sqlite3_value_int64(argv[0]);
            int rc = SQLITE_OK;
            {
                std::unique_lock<std::mutex> lock(table->stmt_mutex);
                if (!table->stmt_delete) {
                    std::string sql =
                        "DELETE FROM " + vec0_vectors_table_name(*table) + " WHERE rowid=?";
                    int prep_rc =
                        table->prepare_cached_stmt_locked(lock, table->stmt_delete, sql);
                    if (prep_rc != SQLITE_OK) {
                        return vec0_set_error(
                            table,
                            std::string("vec0 delete prepare failed: ") +
                                sqlite3_errmsg(table->db),
                            prep_rc);
                    }
                }
                sqlite3_stmt* stmt = table->stmt_delete;
                StatementUse stmt_guard(stmt);
                rc = sqlite3_bind_int64(stmt, 1, old_rowid);
                if (rc != SQLITE_OK) {
                    return vec0_set_error(
                        table,
                        std::string("vec0 delete bind failed: ") + sqlite3_errmsg(table->db), rc);
                }
                rc = sqlite3_step(stmt);
                if (rc != SQLITE_DONE) {
                    return vec0_set_error(
                        table,
                        std::string("vec0 delete step failed: ") + sqlite3_errmsg(table->db), rc);
                }
            }
            // stmt_mutex is released before acquiring ann_mutex
            vec0_ann_on_delete(table, old_rowid);
            return SQLITE_OK;
        }

        // INSERT: argc>1, argv[0]=NULL, argv[1]=new_rowid or NULL
        // UPDATE: argc>1, argv[0]=old_rowid, argv[1]=new_rowid
        if (argc > 1) {
            bool is_insert = (sqlite3_value_type(argv[0]) == SQLITE_NULL);
            int64_t old_rowid = is_insert ? 0 : sqlite3_value_int64(argv[0]);
            bool has_declared_rowid = sqlite3_value_type(argv[2]) != SQLITE_NULL;
            bool has_new_rowid = sqlite3_value_type(argv[1]) != SQLITE_NULL;
            int64_t new_rowid = has_declared_rowid
                                    ? sqlite3_value_int64(argv[2])
                                    : (has_new_rowid ? sqlite3_value_int64(argv[1]) : old_rowid);

            // argv layout per SQLite vtab spec:
            // - argv[0]: old rowid (or NULL)
            // - argv[1]: new rowid (or NULL)
            // - argv[2..]: column values in declared order
            if (argc < 4) {
                return SQLITE_MISUSE;
            }

            // Our declared schema is: CREATE TABLE x(rowid INTEGER PRIMARY KEY, "embedding")
            // So the embedding column value is argv[3] (argv[2] corresponds to rowid column value).
            // Check sqlite3_value_type BEFORE calling sqlite3_value_blob to avoid type coercion.
            sqlite3_value* embedding_val = argv[3];
            const int val_type = sqlite3_value_type(embedding_val);
            const void* blob = nullptr;
            int bytes = 0;
            std::vector<float> parsed_vec;

            if (val_type == SQLITE_TEXT) {
                Value value(embedding_val);
                auto parsed = parse_vector_from_value<float>(value);
                if (!parsed) {
                    return vec0_set_error(table, parsed.error().message, SQLITE_MISMATCH);
                }
                if (parsed->size() != table->dimensions) {
                    return vec0_set_error(table, "vec0 dimension mismatch: expected " +
                                                     std::to_string(table->dimensions) + ", got " +
                                                     std::to_string(parsed->size()));
                }
                parsed_vec = std::move(parsed.value());
                blob = parsed_vec.data();
                bytes = static_cast<int>(parsed_vec.size() * sizeof(float));
            } else if (val_type == SQLITE_BLOB) {
                blob = sqlite3_value_blob(embedding_val);
                bytes = sqlite3_value_bytes(embedding_val);
                if (!blob || bytes <= 0) {
                    return vec0_set_error(table, "vec0 embeddings must be non-empty BLOB or TEXT",
                                          SQLITE_MISMATCH);
                }
                if (bytes % static_cast<int>(sizeof(float)) != 0) {
                    return vec0_set_error(table,
                                          "vec0 embeddings must be float32 blobs aligned to 4 bytes",
                                          SQLITE_MISMATCH);
                }

                std::size_t dimensions = static_cast<std::size_t>(bytes) / sizeof(float);
                if (dimensions != table->dimensions) {
                    return vec0_set_error(table, "vec0 dimension mismatch: expected " +
                                                     std::to_string(table->dimensions) + ", got " +
                                                     std::to_string(dimensions));
                }

                const auto* raw_bytes = static_cast<const unsigned char*>(blob);
                for (std::size_t i = 0; i < dimensions; ++i) {
                    float v = 0.0f;
                    std::memcpy(&v, raw_bytes + i * sizeof(float), sizeof(float));
                    if (!std::isfinite(v)) {
                        return vec0_set_error(
                            table, "vec0 embeddings must contain only finite float32 values",
                            SQLITE_CONSTRAINT);
                    }
                }
            } else {
                return vec0_set_error(table, "vec0 embeddings must be non-empty BLOB or TEXT",
                                      SQLITE_MISMATCH);
            }

            if (is_insert) {
                const bool explicit_rowid = (has_declared_rowid || has_new_rowid);
                int64_t inserted_rowid = new_rowid;
                {
                    std::unique_lock<std::mutex> lock(table->stmt_mutex);
                    sqlite3_stmt*& slot = explicit_rowid ? table->stmt_insert_with_rowid
                                                         : table->stmt_insert_auto_rowid;
                    if (!slot) {
                        std::string sql;
                        if (explicit_rowid) {
                            sql = "INSERT INTO " + vec0_vectors_table_name(*table) +
                                  " (rowid, " + quote_ident(table->embedding_column) +
                                  ") VALUES (?, ?)";
                        } else {
                            sql = "INSERT INTO " + vec0_vectors_table_name(*table) + " (" +
                                  quote_ident(table->embedding_column) + ") VALUES (?)";
                        }
                        int prep_rc = table->prepare_cached_stmt_locked(lock, slot, sql);
                        if (prep_rc != SQLITE_OK) {
                            return vec0_set_error(
                                table,
                                std::string("vec0 insert prepare failed: ") +
                                    sqlite3_errmsg(table->db),
                                prep_rc);
                        }
                    }

                    sqlite3_stmt* stmt = slot;
                    StatementUse stmt_guard(stmt);
                    int bind_idx = 1;
                    if (explicit_rowid) {
                        int bind_rc = sqlite3_bind_int64(stmt, bind_idx++, new_rowid);
                        if (bind_rc != SQLITE_OK) {
                            return vec0_set_error(
                                table,
                                std::string("vec0 insert bind rowid failed: ") +
                                    sqlite3_errmsg(table->db),
                                bind_rc);
                        }
                    }
                    int bind_rc =
                        sqlite3_bind_blob(stmt, bind_idx, blob, bytes, SQLITE_TRANSIENT);
                    if (bind_rc != SQLITE_OK) {
                        return vec0_set_error(
                            table,
                            std::string("vec0 insert bind blob failed: ") +
                                sqlite3_errmsg(table->db),
                            bind_rc);
                    }

                    int rc = sqlite3_step(stmt);
                    if (rc != SQLITE_DONE) {
                        return vec0_set_error(
                            table,
                            std::string("vec0 insert step failed: ") + sqlite3_errmsg(table->db),
                            rc);
                    }
                    inserted_rowid =
                        explicit_rowid ? new_rowid : sqlite3_last_insert_rowid(table->db);
                    *pRowid = inserted_rowid;
                }
                // stmt_mutex is released before acquiring ann_mutex
                vec0_ann_on_insert(table, inserted_rowid, blob, bytes);
                return SQLITE_OK;
            } else {
                {
                    std::unique_lock<std::mutex> lock(table->stmt_mutex);
                    if (!table->stmt_update) {
                        std::string sql = "UPDATE " + vec0_vectors_table_name(*table) +
                                          " SET rowid=?, " +
                                          quote_ident(table->embedding_column) +
                                          "=? WHERE rowid=?";
                        int prep_rc =
                            table->prepare_cached_stmt_locked(lock, table->stmt_update, sql);
                        if (prep_rc != SQLITE_OK) {
                            return vec0_set_error(
                                table,
                                std::string("vec0 update prepare failed: ") +
                                    sqlite3_errmsg(table->db),
                                prep_rc);
                        }
                    }

                    sqlite3_stmt* stmt = table->stmt_update;
                    StatementUse stmt_guard(stmt);
                    int bind_rc = sqlite3_bind_int64(stmt, 1, new_rowid);
                    if (bind_rc == SQLITE_OK) {
                        bind_rc = sqlite3_bind_blob(stmt, 2, blob, bytes, SQLITE_TRANSIENT);
                    }
                    if (bind_rc == SQLITE_OK) {
                        bind_rc = sqlite3_bind_int64(stmt, 3, old_rowid);
                    }
                    if (bind_rc != SQLITE_OK) {
                        return vec0_set_error(
                            table,
                            std::string("vec0 update bind failed: ") + sqlite3_errmsg(table->db),
                            bind_rc);
                    }

                    int rc = sqlite3_step(stmt);
                    if (rc != SQLITE_DONE) {
                        return vec0_set_error(
                            table,
                            std::string("vec0 update step failed: ") + sqlite3_errmsg(table->db),
                            rc);
                    }
                    *pRowid = new_rowid;
                }
                // stmt_mutex is released before acquiring ann_mutex
                vec0_ann_on_update(table, old_rowid, new_rowid, blob, bytes);
                return SQLITE_OK;
            }
        }

        return SQLITE_OK;
    } catch (const std::bad_alloc&) {
        return vec0_set_error(table, "vec0 update: out of memory", SQLITE_NOMEM);
    } catch (const std::exception& e) {
        return vec0_set_error(table, e.what(), SQLITE_ERROR);
    } catch (...) {
        return vec0_set_error(table, "vec0 update: unknown exception", SQLITE_ERROR);
    }
}

// Transaction and savepoint callbacks to keep in-memory ANN index in sync with _vectors
inline int vec0Begin(sqlite3_vtab* pVTab) {
    (void)pVTab;
    return SQLITE_OK;
}

inline int vec0Sync(sqlite3_vtab* pVTab) {
    (void)pVTab;
    return SQLITE_OK;
}

inline int vec0Commit(sqlite3_vtab* pVTab) {
    (void)pVTab;
    return SQLITE_OK;
}

inline int vec0Rollback(sqlite3_vtab* pVTab) {
    try {
        if (pVTab) {
            auto* table = reinterpret_cast<Vec0Table*>(pVTab);
            vec0_invalidate_ann_index(table);
        }
        return SQLITE_OK;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

inline int vec0Savepoint(sqlite3_vtab* pVTab, int iSavepoint) {
    (void)pVTab;
    (void)iSavepoint;
    return SQLITE_OK;
}

inline int vec0Release(sqlite3_vtab* pVTab, int iSavepoint) {
    (void)pVTab;
    (void)iSavepoint;
    return SQLITE_OK;
}

inline int vec0RollbackTo(sqlite3_vtab* pVTab, int iSavepoint) {
    (void)iSavepoint;
    try {
        if (pVTab) {
            auto* table = reinterpret_cast<Vec0Table*>(pVTab);
            vec0_invalidate_ann_index(table);
        }
        return SQLITE_OK;
    } catch (...) {
        return SQLITE_ERROR;
    }
}

// Module definition
// Note: sqlite3_module struct size varies by SQLite version:
// - xShadowName added in 3.26.0 (20 fields with iVersion=2)
// - xIntegrity added in 3.44.0 (21 fields with iVersion=3)
// We use designated initializers for forward compatibility
static sqlite3_module vec0_module = {
    /* iVersion      */ 2,
    /* xCreate       */ vec0Create,
    /* xConnect      */ vec0Connect,
    /* xBestIndex    */ vec0BestIndex,
    /* xDisconnect   */ vec0Disconnect,
    /* xDestroy      */ vec0Destroy,
    /* xOpen         */ vec0Open,
    /* xClose        */ vec0Close,
    /* xFilter       */ vec0Filter,
    /* xNext         */ vec0Next,
    /* xEof          */ vec0Eof,
    /* xColumn       */ vec0Column,
    /* xRowid        */ vec0Rowid,
    /* xUpdate       */ vec0Update,
    /* xBegin        */ vec0Begin,
    /* xSync         */ vec0Sync,
    /* xCommit       */ vec0Commit,
    /* xRollback     */ vec0Rollback,
    /* xFindFunction */ nullptr,
    /* xRename       */ nullptr,
    /* xSavepoint    */ vec0Savepoint,
    /* xRelease      */ vec0Release,
    /* xRollbackTo   */ vec0RollbackTo,
    /* xShadowName   */ nullptr,
#if SQLITE_VERSION_NUMBER >= 3044000
    /* xIntegrity    */ nullptr,
#endif
};

inline Result<void> register_vec0_module(sqlite3* db) {
    if (!db) {
        return err<void>(Error::invalid_argument("database handle is null"));
    }

    int rc = sqlite3_create_module_v2(db, "vec0", &vec0_module, nullptr, nullptr);
    if (rc != SQLITE_OK) {
        return err<void>(Error::sqlite_error("Failed to register vec0 module", rc));
    }

    return Result<void>();
}

} // namespace sqlite_vec_cpp::sqlite
