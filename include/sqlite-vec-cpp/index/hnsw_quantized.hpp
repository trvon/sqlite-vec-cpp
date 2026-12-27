#pragma once

/// Two-stage quantized HNSW search
///
/// Wraps an existing HNSWIndex and adds a quantized distance layer for fast
/// graph traversal. The full pipeline:
///
///   1. Graph traversal uses quantized distances (LVQ-8, LVQ-4, or RaBitQ)
///   2. Candidate set (top ef_search results) reranked with exact FP32 distances
///   3. Final top-K returned with exact distances
///
/// This is the architecture used by production systems (Intel SVS, Pinecone).
/// Key benefit: quantized distances are ~2-5x faster to compute and fit more
/// vectors in cache, while reranking recovers any recall loss.
///
/// Implementation: delegates to HNSWIndex::search_quantized_rerank which runs
/// inside the HNSW internals with visited pool, prefetching, and lock-free
/// neighbor access — no external beam search or hash map lookups.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <span>
#include <variant>
#include <vector>

#include "../quantization/store.hpp"
#include "hnsw.hpp"

namespace sqlite_vec_cpp::index {

/// Quantization strategy selection
enum class QuantizationType {
    None,   ///< No quantization (baseline)
    LVQ8,   ///< 8-bit locally-adaptive (4x compression)
    LVQ4,   ///< 4-bit locally-adaptive (8x compression)
    RaBitQ, ///< Binary quantization (32x compression)
};

/// Two-stage quantized search wrapper for HNSWIndex
///
/// Stores quantized representations in flat, dense_id-indexed arrays
/// for O(1) cache-friendly access during beam search.
///
/// @tparam StorageT Base storage type (float or float16_t)
/// @tparam MetricT Distance metric type
template <concepts::VectorElement StorageT, typename MetricT> class HNSWQuantizedSearch {
    static_assert(concepts::traits::is_l2_family_v<MetricT>,
                  "HNSWQuantizedSearch requires an L2-family metric. "
                  "Quantized stores only implement L2 distance estimation.");

public:
    using BaseIndex = HNSWIndex<StorageT, MetricT>;
    using FilterFn = typename BaseIndex::FilterFn;

    struct Config {
        QuantizationType quantization = QuantizationType::LVQ8;
        size_t rerank_factor = 2; ///< Multiplier: fetch rerank_factor * ef_search candidates
                                  ///< from quantized search, then rerank to ef_search
        bool center_lvq = true;   ///< Mean-center LVQ8/LVQ4 vectors around dataset centroid
    };

    /// Construct with reference to existing HNSW index
    /// The base index is NOT owned -- caller must ensure it outlives this object
    HNSWQuantizedSearch(BaseIndex& base_index, Config config = {})
        : base_index_(base_index), config_(config) {}

    /// Build quantized representations from the current index contents.
    /// Must be called after all vectors are inserted into the base index.
    void build_quantization() {
        lvq8_store_ = {};
        lvq4_store_ = {};
        rabitq_store_ = {};

        if (base_index_.empty())
            return;

        // Capture a consistent snapshot under the index read lock.
        // Stores build from the snapshot, never iterating the live graph.
        auto snap = base_index_.snapshot_for_quantization();

        switch (config_.quantization) {
            case QuantizationType::LVQ8:
                lvq8_store_.build(snap, config_.center_lvq);
                break;
            case QuantizationType::LVQ4:
                lvq4_store_.build(snap, config_.center_lvq);
                break;
            case QuantizationType::RaBitQ:
                rabitq_store_.build(snap);
                break;
            case QuantizationType::None:
                break;
        }

        quantization_generation_ = snap.generation;
    }

    /// Two-stage search: quantized traversal + FP32 reranking
    ///
    /// Delegates to HNSWIndex::search_quantized_rerank which uses the internal
    /// beam search loop with visited pool, prefetching, and lock-free neighbors.
    std::vector<std::pair<size_t, float>> search(std::span<const float> query, size_t k,
                                                 size_t ef_search = 50,
                                                 SearchStats* stats = nullptr) const {
        return search_with_filter(query, k, ef_search, nullptr, stats);
    }

    /// Two-stage search with pre-filtering and optional preferred entry points
    std::vector<std::pair<size_t, float>>
    search_with_filter(std::span<const float> query, size_t k, size_t ef_search,
                       const FilterFn& filter, SearchStats* stats = nullptr,
                       std::span<const size_t> preferred_entries = {}) const {
        // If no quantization built or index was mutated since build, fall back to base index
        if (config_.quantization == QuantizationType::None || !has_quantization() || is_stale()) {
            if (!preferred_entries.empty()) {
                return base_index_.search_read_mostly_with_filter_from_entries(
                    query, k, ef_search, filter, preferred_entries, stats);
            }
            return filter ? base_index_.search_with_filter(query, k, ef_search, filter, stats)
                          : base_index_.search(query, k, ef_search, stats);
        }

        switch (config_.quantization) {
            case QuantizationType::LVQ8:
                return search_with_store(lvq8_store_, query, k, ef_search, filter, stats,
                                         preferred_entries);
            case QuantizationType::LVQ4:
                return search_with_store(lvq4_store_, query, k, ef_search, filter, stats,
                                         preferred_entries);
            case QuantizationType::RaBitQ:
                return search_rabitq(query, k, ef_search, filter, stats, preferred_entries);
            default:
                if (!preferred_entries.empty()) {
                    return base_index_.search_read_mostly_with_filter_from_entries(
                        query, k, ef_search, filter, preferred_entries, stats);
                }
                return base_index_.search(query, k, ef_search, stats);
        }
    }

    /// Two-stage search with pre-filtering and preferred entry points
    std::vector<std::pair<size_t, float>>
    search_with_filter(std::span<const float> query, size_t k, size_t ef_search,
                       const FilterFn& filter, std::span<const size_t> preferred_entries,
                       SearchStats* stats = nullptr) const {
        return search_with_filter(query, k, ef_search, filter, stats, preferred_entries);
    }

    /// Check if quantization data is available
    [[nodiscard]] bool has_quantization() const {
        switch (config_.quantization) {
            case QuantizationType::LVQ8:
                return lvq8_store_.count > 0;
            case QuantizationType::LVQ4:
                return lvq4_store_.count > 0;
            case QuantizationType::RaBitQ:
                return rabitq_store_.count > 0;
            case QuantizationType::None:
                return false;
        }
        return false;
    }

    /// Get the quantization type in use
    [[nodiscard]] QuantizationType quantization_type() const { return config_.quantization; }

    /// Check if the base index was mutated after build_quantization().
    /// When stale, search falls back to exact (slower but correct).
    [[nodiscard]] bool is_stale() const {
        return has_quantization() && base_index_.mutation_generation() != quantization_generation_;
    }

    /// Get memory usage of quantized data (approximate bytes)
    [[nodiscard]] size_t quantized_memory_bytes() const {
        switch (config_.quantization) {
            case QuantizationType::LVQ8:
                return lvq8_store_.memory_bytes();
            case QuantizationType::LVQ4:
                return lvq4_store_.memory_bytes();
            case QuantizationType::RaBitQ:
                return rabitq_store_.memory_bytes();
            case QuantizationType::None:
                return 0;
        }
        return 0;
    }

    [[nodiscard]] uint64_t quantization_generation() const { return quantization_generation_; }

    [[nodiscard]] const quantization::LVQ8Store& lvq8_store() const { return lvq8_store_; }

    [[nodiscard]] const quantization::LVQ4Store& lvq4_store() const { return lvq4_store_; }

    [[nodiscard]] const quantization::RaBitQStore& rabitq_store() const { return rabitq_store_; }

    /// Unified prepared query state across quantization backends
    using PreparedQuery = std::variant<std::monostate, quantization::LVQ8Store::PreparedQuery,
                                       quantization::LVQ4Store::PreparedQuery,
                                       quantization::RaBitQStore::PreparedQuery>;

    /// Prepare a query for the active quantization store
    [[nodiscard]] PreparedQuery prepare_query(std::span<const float> query) const {
        alignas(32) float norm_stack[2048];
        std::vector<float> norm_heap;
        const std::span<const float> effective_query =
            maybe_normalize_query(query, norm_stack, norm_heap);

        switch (config_.quantization) {
            case QuantizationType::LVQ8:
                return lvq8_store_.prepare_query(effective_query);
            case QuantizationType::LVQ4:
                return lvq4_store_.prepare_query(effective_query);
            case QuantizationType::RaBitQ:
                return rabitq_store_.prepare_query(effective_query);
            case QuantizationType::None:
                return std::monostate{};
        }
        return std::monostate{};
    }

    /// Batch-4 squared L2 distance forwarding to the active store
    void distance_batch4(const PreparedQuery& pq, size_t id0, size_t id1, size_t id2, size_t id3,
                         float out[4]) const {
        if (const auto* q8 = std::get_if<quantization::LVQ8Store::PreparedQuery>(&pq)) {
            lvq8_store_.distance_batch4(*q8, id0, id1, id2, id3, out);
        } else if (const auto* q4 = std::get_if<quantization::LVQ4Store::PreparedQuery>(&pq)) {
            lvq4_store_.distance_batch4(*q4, id0, id1, id2, id3, out);
        } else if (const auto* qr = std::get_if<quantization::RaBitQStore::PreparedQuery>(&pq)) {
            rabitq_store_.distance_batch4(*qr, id0, id1, id2, id3, out);
        } else {
            out[0] = out[1] = out[2] = out[3] = std::numeric_limits<float>::infinity();
        }
    }

    /// Direct typed batch-4 overloads for zero-overhead dispatch
    void distance_batch4(const quantization::LVQ8Store::PreparedQuery& pq, size_t id0, size_t id1,
                         size_t id2, size_t id3, float out[4]) const noexcept {
        lvq8_store_.distance_batch4(pq, id0, id1, id2, id3, out);
    }

    void distance_batch4(const quantization::LVQ4Store::PreparedQuery& pq, size_t id0, size_t id1,
                         size_t id2, size_t id3, float out[4]) const {
        lvq4_store_.distance_batch4(pq, id0, id1, id2, id3, out);
    }

    void distance_batch4(const quantization::RaBitQStore::PreparedQuery& pq, size_t id0, size_t id1,
                         size_t id2, size_t id3, float out[4]) const {
        rabitq_store_.distance_batch4(pq, id0, id1, id2, id3, out);
    }

    void clear_quantization() {
        lvq8_store_ = {};
        lvq4_store_ = {};
        rabitq_store_ = {};
        quantization_generation_ = 0;
    }

    void import_quantization(quantization::LVQ8Store store, uint64_t generation) {
        clear_quantization();
        lvq8_store_ = std::move(store);
        quantization_generation_ = generation;
    }

    void import_quantization(quantization::LVQ4Store store, uint64_t generation) {
        clear_quantization();
        lvq4_store_ = std::move(store);
        quantization_generation_ = generation;
    }

    void import_quantization(quantization::RaBitQStore store, uint64_t generation) {
        clear_quantization();
        rabitq_store_ = std::move(store);
        quantization_generation_ = generation;
    }

    /// Access the underlying base index
    BaseIndex& base_index() { return base_index_; }
    const BaseIndex& base_index() const { return base_index_; }

private:
    BaseIndex& base_index_;
    Config config_;
    uint64_t quantization_generation_ = 0; ///< Snapshot of base_index_.mutation_generation()

    // Flat, dense_id-indexed stores (only one is populated based on config)
    quantization::LVQ8Store lvq8_store_;
    quantization::LVQ4Store lvq4_store_;
    quantization::RaBitQStore rabitq_store_;

    /// Re-entrancy-safe PreparedQuery checkout: reuses a thread-local buffer on the
    /// common non-nested path and falls back to a stack-owned instance if a filter
    /// callback or nested query re-enters search on the same thread.
    template <typename Q> class ScopedQueryState {
    public:
        ScopedQueryState() noexcept {
            auto& slot = tls_slot();
            if (!slot.in_use) {
                slot.in_use = true;
                active_ = &slot.state;
                owns_tls_ = true;
            } else {
                active_ = &fallback_;
                owns_tls_ = false;
            }
        }

        ~ScopedQueryState() noexcept {
            if (owns_tls_) {
                tls_slot().in_use = false;
            }
        }

        ScopedQueryState(const ScopedQueryState&) = delete;
        ScopedQueryState& operator=(const ScopedQueryState&) = delete;

        [[nodiscard]] Q& get() noexcept { return *active_; }
        [[nodiscard]] const Q& get() const noexcept { return *active_; }

    private:
        struct Slot {
            Q state;
            bool in_use = false;
        };

        static Slot& tls_slot() noexcept {
            thread_local Slot slot;
            return slot;
        }

        Q fallback_{};
        Q* active_ = nullptr;
        bool owns_tls_ = false;
    };

    /// Callable adapter supporting both single-vector and batch-4 quantized scoring.
    template <typename StoreT> struct StoreDistAdapter {
        const StoreT& store;
        const typename StoreT::PreparedQuery& pq;

        [[nodiscard]] float operator()(std::span<const float> /*q*/, size_t dense_id) const {
            return store.distance(pq, dense_id);
        }

        void batch4(size_t id0, size_t id1, size_t id2, size_t id3, float out[4]) const {
            store.distance_batch4(pq, id0, id1, id2, id3, out);
        }
    };

    /// L2-normalize query into stack/heap buffer when base index stores normalized vectors.
    [[nodiscard]] std::span<const float>
    maybe_normalize_query(std::span<const float> query, float (&stack_buf)[2048],
                          std::vector<float>& heap_buf) const {
        if (!base_index_.config().normalize_vectors) {
            return query;
        }
        float* dst = stack_buf;
        if (query.size() > 2048) {
            heap_buf.resize(query.size());
            dst = heap_buf.data();
        }
        float norm_sq = 0.0f;
        for (float v : query) {
            norm_sq += v * v;
        }
        const float norm = std::sqrt(norm_sq);
        if (norm > 1e-8f) {
            const float inv_norm = 1.0f / norm;
            for (size_t i = 0; i < query.size(); ++i) {
                dst[i] = query[i] * inv_norm;
            }
        } else {
            std::copy(query.begin(), query.end(), dst);
        }
        return std::span<const float>(dst, query.size());
    }

    /// Search using an LVQ store (LVQ-8 or LVQ-4)
    /// Reuses thread_local PreparedQuery via ScopedQueryState to avoid per-query heap allocations
    /// while remaining safe under re-entrant filter callbacks.
    template <typename StoreT>
    std::vector<std::pair<size_t, float>>
    search_with_store(const StoreT& store, std::span<const float> query, size_t k, size_t ef_search,
                      const FilterFn& filter, SearchStats* stats = nullptr,
                      std::span<const size_t> preferred_entries = {}) const {
        alignas(32) float norm_stack[2048];
        std::vector<float> norm_heap;
        const std::span<const float> effective_query =
            maybe_normalize_query(query, norm_stack, norm_heap);

        ScopedQueryState<typename StoreT::PreparedQuery> query_state;
        store.prepare_query(effective_query, query_state.get());
        StoreDistAdapter<StoreT> approx_dist{store, query_state.get()};
        auto prefetch_fn = [&store](size_t dense_id) { store.prefetch(dense_id); };

        return base_index_.search_quantized_rerank(
            query, k, ef_search, config_.rerank_factor, approx_dist, prefetch_fn, filter, stats,
            preferred_entries, quantization_generation_, store.count);
    }

    /// Search using RaBitQ (reuses thread_local PreparedQuery via ScopedQueryState;
    /// uses squared distance in beam search)
    std::vector<std::pair<size_t, float>>
    search_rabitq(std::span<const float> query, size_t k, size_t ef_search, const FilterFn& filter,
                  SearchStats* stats = nullptr,
                  std::span<const size_t> preferred_entries = {}) const {
        alignas(32) float norm_stack[2048];
        std::vector<float> norm_heap;
        const std::span<const float> effective_query =
            maybe_normalize_query(query, norm_stack, norm_heap);

        ScopedQueryState<quantization::RaBitQStore::PreparedQuery> query_state;
        rabitq_store_.prepare_query(effective_query, query_state.get());
        StoreDistAdapter<quantization::RaBitQStore> approx_dist{rabitq_store_, query_state.get()};
        auto prefetch_fn = [this](size_t dense_id) { rabitq_store_.prefetch(dense_id); };

        return base_index_.search_quantized_rerank(
            query, k, ef_search, config_.rerank_factor, approx_dist, prefetch_fn, filter, stats,
            preferred_entries, quantization_generation_, rabitq_store_.count);
    }
};

} // namespace sqlite_vec_cpp::index
