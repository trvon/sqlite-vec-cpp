#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <execution>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>
#include "../concepts/distance_metric.hpp"
#include "../concepts/vector_element.hpp"
#include "cosine.hpp"
#include "inner_product.hpp"
#include "l1.hpp"
#include "l2.hpp"

namespace sqlite_vec_cpp::distances::batch {

/// Batch L2 squared distance: 1 query vs N database vectors (4-vector batched)
template <concepts::VectorElement T>
std::vector<float> batch_l2_squared(std::span<const T> query,
                                    std::span<const std::span<const T>> database) {
    const std::size_t n = database.size();
    const std::size_t dim = query.size();
    std::vector<float> out(n);

    std::size_t i = 0;
    if constexpr (std::is_same_v<T, float>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            l2_squared_distance_4x(query.data(), database[i].data(), database[i + 1].data(),
                                   database[i + 2].data(), database[i + 3].data(), dim, &out[i]);
        }
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            l2_squared_distance_4x_i8(query.data(), database[i].data(), database[i + 1].data(),
                                      database[i + 2].data(), database[i + 3].data(), dim, &out[i]);
        }
    }
    for (; i < n; ++i) {
        out[i] = l2_squared_distance(query, database[i]);
    }
    return out;
}

/// Batch L2 squared distance with contiguous database layout (4-vector batched)
template <concepts::VectorElement T>
std::vector<float> batch_l2_squared_contiguous(std::span<const T> query,
                                               std::span<const T> database,
                                               std::size_t num_vectors, std::size_t dim) {
    assert(query.size() == dim && "Query dimension mismatch");
    assert(database.size() == num_vectors * dim && "Database size mismatch");

    std::vector<float> out(num_vectors);
    const T* db_ptr = database.data();

    std::size_t i = 0;
    if constexpr (std::is_same_v<T, float>) {
        for (; i + 4 <= num_vectors; i += 4) {
            l2_squared_distance_4x(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                                   db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim, &out[i]);
        }
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= num_vectors; i += 4) {
            l2_squared_distance_4x_i8(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                                      db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim, &out[i]);
        }
    }
    for (; i < num_vectors; ++i) {
        out[i] = l2_squared_distance(query, database.subspan(i * dim, dim));
    }
    return out;
}

/// Batch inner product distance (1 - dot): 1 query vs N database vectors (4-vector batched)
template <concepts::VectorElement T>
std::vector<float> batch_inner_product(std::span<const T> query,
                                       std::span<const std::span<const T>> database) {
    const std::size_t n = database.size();
    const std::size_t dim = query.size();
    std::vector<float> out(n);

    std::size_t i = 0;
    if constexpr (std::is_same_v<T, float>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            inner_product_4x(query.data(), database[i].data(), database[i + 1].data(),
                             database[i + 2].data(), database[i + 3].data(), dim, &out[i]);
        }
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            std::int64_t dots[4];
            sqlite_vec_cpp::simd::dot4_i8(query.data(), database[i].data(), database[i + 1].data(),
                                          database[i + 2].data(), database[i + 3].data(), dim,
                                          dots);
            out[i] = 1.0f - static_cast<float>(dots[0]);
            out[i + 1] = 1.0f - static_cast<float>(dots[1]);
            out[i + 2] = 1.0f - static_cast<float>(dots[2]);
            out[i + 3] = 1.0f - static_cast<float>(dots[3]);
        }
    }
    for (; i < n; ++i) {
        out[i] = inner_product_distance(query, database[i]);
    }
    return out;
}

/// Batch inner product distance with contiguous database layout (4-vector batched)
template <concepts::VectorElement T>
std::vector<float> batch_inner_product_contiguous(std::span<const T> query,
                                                  std::span<const T> database,
                                                  std::size_t num_vectors, std::size_t dim) {
    assert(query.size() == dim && "Query dimension mismatch");
    assert(database.size() == num_vectors * dim && "Database size mismatch");

    std::vector<float> out(num_vectors);
    const T* db_ptr = database.data();

    std::size_t i = 0;
    if constexpr (std::is_same_v<T, float>) {
        for (; i + 4 <= num_vectors; i += 4) {
            inner_product_4x(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                             db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim, &out[i]);
        }
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= num_vectors; i += 4) {
            std::int64_t dots[4];
            sqlite_vec_cpp::simd::dot4_i8(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                                          db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim,
                                          dots);
            out[i] = 1.0f - static_cast<float>(dots[0]);
            out[i + 1] = 1.0f - static_cast<float>(dots[1]);
            out[i + 2] = 1.0f - static_cast<float>(dots[2]);
            out[i + 3] = 1.0f - static_cast<float>(dots[3]);
        }
    }
    for (; i < num_vectors; ++i) {
        out[i] = inner_product_distance(query, database.subspan(i * dim, dim));
    }
    return out;
}

/// Batch distance calculation: 1 query vs N database vectors
/// Optimized for cache locality and instruction-level parallelism (4-vector batched for L2/IP)
///
/// @param query Single query vector
/// @param database Span of database vectors (N vectors)
/// @param metric Distance metric to use
/// @return Vector of N distances
template <concepts::VectorElement T, concepts::DistanceMetric<T> Metric>
std::vector<float> batch_distance(std::span<const T> query,
                                  std::span<const std::span<const T>> database,
                                  const Metric& metric = Metric{}) {
    const std::size_t n = database.size();
    const std::size_t dim = query.size();
    std::vector<float> distances(n);

    std::size_t i = 0;
    if constexpr (std::is_same_v<Metric, L2Metric<float>> && std::is_same_v<T, float>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            float sq[4];
            l2_squared_distance_4x(query.data(), database[i].data(), database[i + 1].data(),
                                   database[i + 2].data(), database[i + 3].data(), dim, sq);
            distances[i] = std::sqrt(sq[0]);
            distances[i + 1] = std::sqrt(sq[1]);
            distances[i + 2] = std::sqrt(sq[2]);
            distances[i + 3] = std::sqrt(sq[3]);
        }
    } else if constexpr (std::is_same_v<Metric, L2Metric<std::int8_t>> &&
                         std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            float sq[4];
            l2_squared_distance_4x_i8(query.data(), database[i].data(), database[i + 1].data(),
                                      database[i + 2].data(), database[i + 3].data(), dim, sq);
            distances[i] = std::sqrt(sq[0]);
            distances[i + 1] = std::sqrt(sq[1]);
            distances[i + 2] = std::sqrt(sq[2]);
            distances[i + 3] = std::sqrt(sq[3]);
        }
    } else if constexpr (std::is_same_v<Metric, InnerProductMetric<float>> &&
                         std::is_same_v<T, float>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            inner_product_4x(query.data(), database[i].data(), database[i + 1].data(),
                             database[i + 2].data(), database[i + 3].data(), dim, &distances[i]);
        }
    } else if constexpr (std::is_same_v<Metric, InnerProductMetric<std::int8_t>> &&
                         std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= n; i += 4) {
            assert(database[i].size() == dim && database[i + 1].size() == dim &&
                   database[i + 2].size() == dim && database[i + 3].size() == dim);
            std::int64_t dots[4];
            sqlite_vec_cpp::simd::dot4_i8(query.data(), database[i].data(), database[i + 1].data(),
                                          database[i + 2].data(), database[i + 3].data(), dim,
                                          dots);
            distances[i] = 1.0f - static_cast<float>(dots[0]);
            distances[i + 1] = 1.0f - static_cast<float>(dots[1]);
            distances[i + 2] = 1.0f - static_cast<float>(dots[2]);
            distances[i + 3] = 1.0f - static_cast<float>(dots[3]);
        }
    }

    for (; i < n; ++i) {
        distances[i] = metric(query, database[i]);
    }

    return distances;
}

/// Batch distance with contiguous database layout
/// More cache-friendly when database vectors are stored contiguously
///
/// @param query Single query vector
/// @param database Contiguous array of database vectors (N * dim elements)
/// @param num_vectors Number of vectors in database
/// @param dim Dimension of each vector
/// @param metric Distance metric to use
template <concepts::VectorElement T, concepts::DistanceMetric<T> Metric>
std::vector<float> batch_distance_contiguous(std::span<const T> query, std::span<const T> database,
                                             size_t num_vectors, size_t dim,
                                             const Metric& metric = Metric{}) {
    assert(query.size() == dim && "Query dimension mismatch");
    assert(database.size() == num_vectors * dim && "Database size mismatch");

    std::vector<float> distances(num_vectors);
    const T* db_ptr = database.data();

    std::size_t i = 0;
    if constexpr (std::is_same_v<Metric, L2Metric<float>> && std::is_same_v<T, float>) {
        for (; i + 4 <= num_vectors; i += 4) {
            float sq[4];
            l2_squared_distance_4x(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                                   db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim, sq);
            distances[i] = std::sqrt(sq[0]);
            distances[i + 1] = std::sqrt(sq[1]);
            distances[i + 2] = std::sqrt(sq[2]);
            distances[i + 3] = std::sqrt(sq[3]);
        }
    } else if constexpr (std::is_same_v<Metric, L2Metric<std::int8_t>> &&
                         std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= num_vectors; i += 4) {
            float sq[4];
            l2_squared_distance_4x_i8(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                                      db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim, sq);
            distances[i] = std::sqrt(sq[0]);
            distances[i + 1] = std::sqrt(sq[1]);
            distances[i + 2] = std::sqrt(sq[2]);
            distances[i + 3] = std::sqrt(sq[3]);
        }
    } else if constexpr (std::is_same_v<Metric, InnerProductMetric<float>> &&
                         std::is_same_v<T, float>) {
        for (; i + 4 <= num_vectors; i += 4) {
            inner_product_4x(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                             db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim, &distances[i]);
        }
    } else if constexpr (std::is_same_v<Metric, InnerProductMetric<std::int8_t>> &&
                         std::is_same_v<T, std::int8_t>) {
        for (; i + 4 <= num_vectors; i += 4) {
            std::int64_t dots[4];
            sqlite_vec_cpp::simd::dot4_i8(query.data(), db_ptr + i * dim, db_ptr + (i + 1) * dim,
                                          db_ptr + (i + 2) * dim, db_ptr + (i + 3) * dim, dim,
                                          dots);
            distances[i] = 1.0f - static_cast<float>(dots[0]);
            distances[i + 1] = 1.0f - static_cast<float>(dots[1]);
            distances[i + 2] = 1.0f - static_cast<float>(dots[2]);
            distances[i + 3] = 1.0f - static_cast<float>(dots[3]);
        }
    }

    for (; i < num_vectors; ++i) {
        const size_t offset = i * dim;
        std::span<const T> db_vec = database.subspan(offset, dim);
        distances[i] = metric(query, db_vec);
    }

    return distances;
}

/// Top-K nearest neighbors using batch distance
/// Returns indices of K nearest vectors (sorted by distance)
///
/// @param query Single query vector
/// @param database Span of database vectors
/// @param k Number of nearest neighbors to return
/// @param metric Distance metric to use
template <concepts::VectorElement T, concepts::DistanceMetric<T> Metric>
std::vector<size_t> batch_top_k(std::span<const T> query,
                                std::span<const std::span<const T>> database, size_t k,
                                const Metric& metric = Metric{}) {
    // Compute all distances
    auto distances = batch_distance(query, database, metric);

    // Create index vector [0, 1, 2, ..., N-1]
    std::vector<size_t> indices(distances.size());
    std::iota(indices.begin(), indices.end(), 0);

    // Partial sort to get top-K (smallest distances)
    const size_t actual_k = std::min(k, indices.size());
    std::partial_sort(indices.begin(), indices.begin() + actual_k, indices.end(),
                      [&distances](size_t a, size_t b) { return distances[a] < distances[b]; });

    // Return only top-K indices
    indices.resize(actual_k);
    return indices;
}

/// Parallel batch distance (for large databases, N > 1000)
/// Uses C++17 parallel algorithms for multi-threaded processing
///
/// @param query Single query vector
/// @param database Span of database vectors
/// @param metric Distance metric to use
#ifdef __cpp_lib_parallel_algorithm
template <concepts::VectorElement T, concepts::DistanceMetric<T> Metric>
std::vector<float> batch_distance_parallel(std::span<const T> query,
                                           std::span<const std::span<const T>> database,
                                           const Metric& metric = Metric{}) {
    std::vector<float> distances(database.size());

    // Create index vector for parallel processing
    std::vector<size_t> indices(database.size());
    std::iota(indices.begin(), indices.end(), 0);

    // Parallel transform: compute distance for each index
    std::transform(std::execution::par_unseq, indices.begin(), indices.end(), distances.begin(),
                   [&](size_t i) { return metric(query, database[i]); });

    return distances;
}
#endif

/// Batch distance with result filtering (distance threshold)
/// Only returns distances below threshold (for approximate search)
///
/// @param query Single query vector
/// @param database Span of database vectors
/// @param threshold Maximum distance threshold
/// @param metric Distance metric to use
/// @return Pairs of (index, distance) for matches below threshold
template <concepts::VectorElement T, concepts::DistanceMetric<T> Metric>
std::vector<std::pair<size_t, float>>
batch_distance_filtered(std::span<const T> query, std::span<const std::span<const T>> database,
                        float threshold, const Metric& metric = Metric{}) {
    std::vector<std::pair<size_t, float>> results;
    results.reserve(database.size() / 10); // Heuristic: expect 10% matches

    for (size_t i = 0; i < database.size(); ++i) {
        float dist = metric(query, database[i]);
        if (dist < threshold) {
            results.emplace_back(i, dist);
        }
    }

    // Sort by distance
    std::sort(results.begin(), results.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    return results;
}

} // namespace sqlite_vec_cpp::distances::batch
