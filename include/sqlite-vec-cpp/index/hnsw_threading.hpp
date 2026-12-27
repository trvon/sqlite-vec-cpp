#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <shared_mutex>
#include <thread>
#include <vector>

// C++20 jthread support check
#if __has_include(<version>)
#include <version>
#endif

#if defined(__cpp_lib_jthread) && (__cpp_lib_jthread >= 201911L)
#define SQLITE_VEC_CPP_HAS_JTHREAD 1
#else
#define SQLITE_VEC_CPP_HAS_JTHREAD 0
#endif

namespace sqlite_vec_cpp::index {

/// Simple spinlock using atomic flag
class SpinLock {
    std::atomic_flag flag_ = ATOMIC_FLAG_INIT;

public:
    void lock() {
        while (flag_.test_and_set(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void unlock() { flag_.clear(std::memory_order_release); }
};

#if defined(__clang__)
#define SQLITE_VEC_CAPABILITY(x) __attribute__((capability(x)))
#define SQLITE_VEC_ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define SQLITE_VEC_RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define SQLITE_VEC_ACQUIRE_SHARED(...) __attribute__((acquire_shared_capability(__VA_ARGS__)))
#define SQLITE_VEC_RELEASE_SHARED(...) __attribute__((release_shared_capability(__VA_ARGS__)))
#define SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#else
#define SQLITE_VEC_CAPABILITY(x)
#define SQLITE_VEC_ACQUIRE(...)
#define SQLITE_VEC_RELEASE(...)
#define SQLITE_VEC_ACQUIRE_SHARED(...)
#define SQLITE_VEC_RELEASE_SHARED(...)
#define SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS
#endif

/// Shared mutex with writer priority.
/// glibc's pthread rwlock prefers readers by default, so sustained shared-lock
/// traffic (e.g. search threads in a tight loop) starves unique-lock waiters
/// (insert/remove) indefinitely on Linux. New readers back off while a writer
/// is waiting, bounding writer wait to the in-flight reader critical sections.
/// Satisfies the SharedMutex named requirements (drop-in for std::shared_mutex).
class SQLITE_VEC_CAPABILITY("mutex") WriterPrioritySharedMutex {
    std::shared_mutex mutex_;
    std::atomic<uint32_t> writers_waiting_{0};

public:
    void lock() SQLITE_VEC_ACQUIRE() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        writers_waiting_.fetch_add(1, std::memory_order_acquire);
        mutex_.lock();
        writers_waiting_.fetch_sub(1, std::memory_order_release);
    }

    bool try_lock() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS { return mutex_.try_lock(); }

    void unlock() SQLITE_VEC_RELEASE() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS { mutex_.unlock(); }

    void lock_shared() SQLITE_VEC_ACQUIRE_SHARED() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        while (writers_waiting_.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
        mutex_.lock_shared();
    }

    bool try_lock_shared() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS { return mutex_.try_lock_shared(); }

    void unlock_shared() SQLITE_VEC_RELEASE_SHARED() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        mutex_.unlock_shared();
    }
};

/// Thread-local random number generator for parallel operations
/// Avoids contention on shared RNG during parallel layer assignment.
/// Uses a bounded per-thread cache keyed by (instance_token, seed) so multiple
/// indexes with different seeds on the same thread never silently reuse another
/// index's RNG state.
class ThreadLocalRNG {
    static constexpr size_t kCacheSlots = 8;

    struct Slot {
        uint64_t token = 0;
        uint32_t seed = 0;
        bool valid = false;
        std::mt19937 rng{};
    };

    struct Cache {
        std::array<Slot, kCacheSlots> slots{};
        size_t next_evict = 0;
    };

    static Cache& cacheStorage() {
        // Function-local TLS avoids duplicate TLS init symbols on MinGW multi-TU builds.
        static thread_local Cache cache{};
        return cache;
    }

    static uint64_t nextToken() noexcept {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    std::uniform_real_distribution<float> dist_{0.0f, 1.0f};
    uint32_t seed_{42};
    uint64_t token_{nextToken()};

    std::mt19937& getRng() {
        auto& cache = cacheStorage();
        for (auto& slot : cache.slots) {
            if (slot.valid && slot.token == token_ && slot.seed == seed_) {
                return slot.rng;
            }
        }
        auto& slot = cache.slots[cache.next_evict];
        cache.next_evict = (cache.next_evict + 1) % kCacheSlots;
        slot.token = token_;
        slot.seed = seed_;
        slot.valid = true;
        slot.rng.seed(seed_);
        return slot.rng;
    }

public:
    explicit ThreadLocalRNG(uint32_t seed = 42) : seed_(seed), token_(nextToken()) {}

    void reseed(uint32_t seed) {
        seed_ = seed;
        token_ = nextToken();
    }

    [[nodiscard]] float random() {
        float r = dist_(getRng());
        if (r == 0.0f)
            r = 1e-9f;
        return r;
    }

    [[nodiscard]] size_t random_layer(float ml_factor) {
        return static_cast<size_t>(-std::log(random()) * ml_factor);
    }

    [[nodiscard]] uint32_t random_uint(uint32_t max) {
        std::uniform_int_distribution<uint32_t> dist(0, max - 1);
        return dist(getRng());
    }
};

/// Per-node lock array using pointer-based storage to avoid move issues
class NodeLocks {
    std::vector<std::unique_ptr<SpinLock>> locks_;
    size_t capacity_;

public:
    explicit NodeLocks(size_t capacity = 1000) : capacity_(capacity) {
        locks_.reserve(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            locks_.push_back(std::make_unique<SpinLock>());
        }
    }

    void resize(size_t new_capacity) {
        if (new_capacity <= capacity_) {
            return; // Only grow, never shrink
        }

        size_t old_capacity = capacity_;
        capacity_ = new_capacity;

        for (size_t i = old_capacity; i < new_capacity; ++i) {
            locks_.push_back(std::make_unique<SpinLock>());
        }
    }

    [[nodiscard]] size_t capacity() const { return capacity_; }

    SpinLock& get(size_t node_id) { return *locks_[node_id % capacity_]; }

    /// RAII guard for automatic lock/unlock
    class Guard {
        SpinLock* lock_;
        bool owns_lock_;

    public:
        explicit Guard(SpinLock& lock) : lock_(&lock), owns_lock_(true) { lock_->lock(); }

        ~Guard() {
            if (owns_lock_) {
                lock_->unlock();
            }
        }

        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

        Guard(Guard&& other) noexcept : lock_(other.lock_), owns_lock_(other.owns_lock_) {
            other.owns_lock_ = false;
        }

        Guard& operator=(Guard&& other) noexcept {
            if (this != &other) {
                if (owns_lock_) {
                    lock_->unlock();
                }
                lock_ = other.lock_;
                owns_lock_ = other.owns_lock_;
                other.owns_lock_ = false;
            }
            return *this;
        }
    };

    /// Create guard for specific node
    Guard guard_for(size_t node_id) { return Guard(get(node_id)); }
};

/// Hash-based striped lock manager for HNSW neighbor list modifications
/// Uses consistent hashing to prevent deadlocks (Apache Lucene pattern)
/// Reduces lock contention compared to per-node locking
class StripedLockManager {
    static constexpr size_t DEFAULT_NUM_STRIPES = 512;
    std::vector<std::unique_ptr<SpinLock>> locks_;
    size_t num_stripes_;

public:
    explicit StripedLockManager(size_t num_stripes = DEFAULT_NUM_STRIPES)
        : num_stripes_(num_stripes) {
        locks_.reserve(num_stripes);
        for (size_t i = 0; i < num_stripes; ++i) {
            locks_.push_back(std::make_unique<SpinLock>());
        }
    }

    /// Move constructor
    StripedLockManager(StripedLockManager&& other) noexcept
        : locks_(std::move(other.locks_)), num_stripes_(other.num_stripes_) {
        other.num_stripes_ = 0;
    }

    /// Move assignment
    StripedLockManager& operator=(StripedLockManager&& other) noexcept {
        if (this != &other) {
            locks_ = std::move(other.locks_);
            num_stripes_ = other.num_stripes_;
            other.num_stripes_ = 0;
        }
        return *this;
    }

    /// Delete copy operations
    StripedLockManager(const StripedLockManager&) = delete;
    StripedLockManager& operator=(const StripedLockManager&) = delete;

    void reserve(size_t expected_nodes) { (void)expected_nodes; }

    [[nodiscard]] static size_t hash_node_id(size_t node_id) {
        size_t h = node_id;
        h ^= (h >> 20) ^ (h >> 12);
        return h ^ (h >> 7) ^ (h >> 4);
    }

    [[nodiscard]] static size_t hash(size_t node_id, size_t level) {
        size_t h = level * 31 + node_id;
        h ^= (h >> 20) ^ (h >> 12);
        return h ^ (h >> 7) ^ (h >> 4);
    }

    [[nodiscard]] size_t num_stripes() const { return num_stripes_; }

    SpinLock& get(size_t node_id, size_t level) {
        size_t idx = hash(node_id, level) % num_stripes_;
        return *locks_[idx];
    }

    SpinLock& get_by_id(size_t node_id) {
        size_t idx = hash_node_id(node_id) % num_stripes_;
        return *locks_[idx];
    }

    /// RAII guard for automatic lock/unlock
    class Guard {
        SpinLock* lock_;
        bool owns_lock_;

    public:
        explicit Guard(SpinLock& lock) : lock_(&lock), owns_lock_(true) { lock_->lock(); }

        ~Guard() {
            if (owns_lock_) {
                lock_->unlock();
            }
        }

        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

        Guard(Guard&& other) noexcept : lock_(other.lock_), owns_lock_(other.owns_lock_) {
            other.owns_lock_ = false;
        }

        Guard& operator=(Guard&& other) noexcept {
            if (this != &other) {
                if (owns_lock_) {
                    lock_->unlock();
                }
                lock_ = other.lock_;
                owns_lock_ = other.owns_lock_;
                other.owns_lock_ = false;
            }
            return *this;
        }
    };

    /// Create guard for node (hash-based stripe selection)
    Guard guard(size_t node_id, size_t level) { return Guard(get(node_id, level)); }

    /// Create guard for node by ID only
    Guard guard_by_id(size_t node_id) { return Guard(get_by_id(node_id)); }
};

/// Thread pool executor for parallel operations
class ThreadPool {
    size_t num_threads_;
#if SQLITE_VEC_CPP_HAS_JTHREAD
    std::vector<std::jthread> threads_;
#else
    std::vector<std::thread> threads_;
#endif
    std::atomic<size_t> next_idx_{0};

public:
    explicit ThreadPool(size_t threads = 0)
        : num_threads_(threads ? threads : std::thread::hardware_concurrency()) {}

    [[nodiscard]] size_t num_threads() const { return num_threads_; }

    template <typename Func> void parallel_for(size_t count, Func&& func) {
        if (count == 0 || num_threads_ == 1) {
            for (size_t i = 0; i < count; ++i) {
                func(0, i);
            }
            return;
        }

        size_t local_count = count;
        next_idx_.store(0, std::memory_order_relaxed);
        threads_.clear();
        threads_.reserve(num_threads_);

        for (size_t t = 0; t < num_threads_; ++t) {
            threads_.emplace_back([this, &func, t, local_count] {
                while (true) {
                    size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= local_count) {
                        break;
                    }
                    func(t, idx);
                }
            });
        }

        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads_.clear();
    }

    template <typename Func> void parallel_for(size_t count, size_t threads, Func&& func) {
        if (count == 0 || threads == 1) {
            for (size_t i = 0; i < count; ++i) {
                func(0, i);
            }
            return;
        }

        size_t local_count = count;
        next_idx_.store(0, std::memory_order_relaxed);
        threads_.clear();
        threads_.reserve(threads);

        for (size_t t = 0; t < threads; ++t) {
            threads_.emplace_back([this, &func, t, local_count] {
                while (true) {
                    size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= local_count) {
                        break;
                    }
                    func(t, idx);
                }
            });
        }

        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads_.clear();
    }

    ~ThreadPool() {
        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.detach();
            }
        }
    }
};

/// Simple thread-safe counter for parallel reductions
template <typename T> class AtomicCounter {
    std::atomic<T> value_{0};

public:
    void add(T val) { value_.fetch_add(val, std::memory_order_relaxed); }

    void increment() { add(1); }

    [[nodiscard]] T load() const { return value_.load(std::memory_order_relaxed); }

    void reset() { value_.store(0, std::memory_order_relaxed); }
};

/// Reusable thread-confined visited set tracker using a version-based reset pattern.
/// Avoids expensive unordered_set allocation on every search and resets in O(1).
/// ThreadLocalVisitedPool owns one tracker per thread, so atomics would add hot-path
/// synchronization without protecting any shared state.
class VisitedTracker {
    std::vector<size_t> visited_version_; // Version when node was last visited
    size_t current_version_{1};           // Current search version (never 0)
    size_t capacity_{0};

public:
    explicit VisitedTracker(size_t initial_capacity = 1024) { resize(initial_capacity); }

    /// Ensure capacity for node IDs up to max_id
    void resize(size_t new_capacity) {
        if (new_capacity > capacity_) {
            // Grow by at least 2x to reduce reallocations
            new_capacity = std::max(new_capacity, capacity_ * 2);
            visited_version_.resize(new_capacity, 0);
            capacity_ = new_capacity;
        }
    }

    /// Reset for new search - O(1) by incrementing version
    void reset() {
        const size_t next_version = ++current_version_;
        // Handle version overflow when size_t wraps.
        if (next_version == 0) {
            // Reset all versions and start fresh
            std::fill(visited_version_.begin(), visited_version_.end(), 0);
            current_version_ = 1;
        }
    }

    /// Check if node was visited in current search
    [[nodiscard]] bool is_visited(size_t node_id) const {
        return node_id < capacity_ && visited_version_[node_id] == current_version_;
    }

    /// Mark node as visited, returns true if first visit
    bool visit(size_t node_id) {
        if (node_id >= capacity_) {
            // Shouldn't happen if properly sized, but handle gracefully
            resize(node_id + 1);
        }
        if (visited_version_[node_id] == current_version_) {
            return false; // Already visited
        }
        visited_version_[node_id] = current_version_;
        return true; // First visit
    }

    [[nodiscard]] size_t capacity() const { return capacity_; }
};

/// Thread-local visited tracker pool
/// Each thread gets its own tracker to avoid contention
class ThreadLocalVisitedPool {
    static VisitedTracker& trackerStorage() {
        // Function-local TLS avoids duplicate TLS init symbols on MinGW multi-TU builds.
        static thread_local VisitedTracker tracker{4096};
        return tracker;
    }

public:
    /// Get thread-local visited tracker, resized if needed
    static VisitedTracker& get(size_t min_capacity = 0) {
        auto& tracker = trackerStorage();
        if (min_capacity > 0 && tracker.capacity() < min_capacity) {
            tracker.resize(min_capacity);
        }
        tracker.reset();
        return tracker;
    }
};

} // namespace sqlite_vec_cpp::index
