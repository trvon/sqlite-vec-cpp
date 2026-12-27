#pragma once

#include <algorithm>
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

/// Shared mutex with writer priority and same-thread shared-lock re-entrancy.
/// glibc's pthread rwlock prefers readers by default, so sustained shared-lock
/// traffic (e.g. search threads in a tight loop) starves unique-lock waiters
/// (insert/remove) indefinitely on Linux. New readers back off while a writer
/// is waiting, bounding writer wait to the in-flight reader critical sections.
/// Active readers on the same thread may re-enter lock_shared() without
/// deadlocking against a waiting writer (e.g. filter callbacks performing a
/// nested search on the same index).
/// Satisfies the SharedMutex named requirements (drop-in for std::shared_mutex).
class SQLITE_VEC_CAPABILITY("mutex") WriterPrioritySharedMutex {
    std::shared_mutex mutex_;
    std::atomic<uint32_t> writers_waiting_{0};

    struct SharedHoldEntry {
        const WriterPrioritySharedMutex* ptr = nullptr;
        uint32_t depth = 0;
    };

    struct ThreadSharedHolds {
        static constexpr size_t kInlineSlots = 8;
        std::array<SharedHoldEntry, kInlineSlots> inline_slots{};
        size_t inline_count = 0;
        std::vector<SharedHoldEntry> overflow;

        uint32_t* find(const WriterPrioritySharedMutex* p) noexcept {
            for (size_t i = 0; i < inline_count; ++i) {
                if (inline_slots[i].ptr == p) {
                    return &inline_slots[i].depth;
                }
            }
            for (auto& e : overflow) {
                if (e.ptr == p) {
                    return &e.depth;
                }
            }
            return nullptr;
        }

        void reserve_one() {
            if (inline_count >= kInlineSlots && overflow.size() == overflow.capacity()) {
                overflow.reserve(overflow.empty() ? 8 : overflow.capacity() * 2);
            }
        }

        void push_new(const WriterPrioritySharedMutex* p) {
            if (inline_count < kInlineSlots) {
                inline_slots[inline_count++] = {p, 1};
            } else {
                overflow.push_back({p, 1});
            }
        }

        bool decrement_and_should_unlock(const WriterPrioritySharedMutex* p) noexcept {
            for (size_t i = 0; i < inline_count; ++i) {
                if (inline_slots[i].ptr == p) {
                    if (--inline_slots[i].depth == 0) {
                        inline_slots[i] = inline_slots[--inline_count];
                        inline_slots[inline_count] = {};
                        return true;
                    }
                    return false;
                }
            }
            for (size_t i = 0; i < overflow.size(); ++i) {
                if (overflow[i].ptr == p) {
                    if (--overflow[i].depth == 0) {
                        overflow[i] = overflow.back();
                        overflow.pop_back();
                        return true;
                    }
                    return false;
                }
            }
            return true;
        }
    };

    static ThreadSharedHolds& thread_holds() noexcept {
        static thread_local ThreadSharedHolds holds;
        return holds;
    }

public:
    void lock() SQLITE_VEC_ACQUIRE() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        writers_waiting_.fetch_add(1, std::memory_order_acquire);
        mutex_.lock();
        writers_waiting_.fetch_sub(1, std::memory_order_release);
    }

    bool try_lock() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS { return mutex_.try_lock(); }

    void unlock() SQLITE_VEC_RELEASE() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS { mutex_.unlock(); }

    void lock_shared() SQLITE_VEC_ACQUIRE_SHARED() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        auto& holds = thread_holds();
        if (uint32_t* depth = holds.find(this); depth != nullptr) {
            ++(*depth);
            return;
        }
        holds.reserve_one();
        while (writers_waiting_.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
        mutex_.lock_shared();
        try {
            holds.push_new(this);
        } catch (...) {
            mutex_.unlock_shared();
            throw;
        }
    }

    bool try_lock_shared() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        auto& holds = thread_holds();
        if (uint32_t* depth = holds.find(this); depth != nullptr) {
            ++(*depth);
            return true;
        }
        holds.reserve_one();
        if (mutex_.try_lock_shared()) {
            try {
                holds.push_new(this);
            } catch (...) {
                mutex_.unlock_shared();
                throw;
            }
            return true;
        }
        return false;
    }

    void unlock_shared() SQLITE_VEC_RELEASE_SHARED() SQLITE_VEC_NO_THREAD_SAFETY_ANALYSIS {
        if (thread_holds().decrement_and_should_unlock(this)) {
            mutex_.unlock_shared();
        }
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
/// Uses 16-bit version tags (2 bytes/node, 4x smaller cache footprint than size_t)
/// with wraparound handling every 65,535 resets.
/// ThreadLocalVisitedPool owns one tracker per thread, so atomics would add hot-path
/// synchronization without protecting any shared state.
class VisitedTracker {
    std::vector<uint16_t> visited_version_; // Version when node was last visited (2 B/node)
    uint16_t current_version_{1};           // Current search version (never 0)
    size_t capacity_{0};

public:
    explicit VisitedTracker(size_t initial_capacity = 1024) { resize(initial_capacity); }

    /// Ensure capacity for node IDs up to max_id
    void resize(size_t new_capacity) {
        if (new_capacity > capacity_) {
            // Grow by at least 2x to reduce reallocations
            new_capacity = std::max(new_capacity, capacity_ * 2);
            visited_version_.resize(new_capacity, uint16_t{0});
            capacity_ = new_capacity;
        }
    }

    /// Reset for new search - O(1) by incrementing version
    void reset() {
        ++current_version_;
        // Handle uint16_t version wraparound (every 65,535 resets).
        if (current_version_ == 0) {
            std::fill(visited_version_.begin(), visited_version_.end(), uint16_t{0});
            current_version_ = 1;
        }
    }

    /// Ensure capacity and reset for new search
    void reset(size_t min_capacity) {
        if (min_capacity > capacity_) {
            resize(min_capacity);
        }
        reset();
    }

    /// Check if node was visited in current search
    [[nodiscard]] bool is_visited(size_t node_id) const noexcept {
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

    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
};

/// Reusable binary heap backed by a std::vector to avoid per-query heap allocations.
template <typename T, typename Compare> class ResettableHeap {
    std::vector<T> data_;
    Compare comp_{};

public:
    void clear() noexcept { data_.clear(); }

    void reserve(size_t n) {
        if (data_.capacity() < n) {
            data_.reserve(n);
        }
    }

    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
    [[nodiscard]] size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] const T& top() const noexcept { return data_.front(); }

    template <typename... Args> void emplace(Args&&... args) {
        data_.emplace_back(std::forward<Args>(args)...);
        std::push_heap(data_.begin(), data_.end(), comp_);
    }

    void push(const T& value) {
        data_.push_back(value);
        std::push_heap(data_.begin(), data_.end(), comp_);
    }

    void pop() {
        std::pop_heap(data_.begin(), data_.end(), comp_);
        data_.pop_back();
    }

    [[nodiscard]] const std::vector<T>& container() const noexcept { return data_; }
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

/// RAII guard for thread-local VisitedTracker with re-entrancy fallback.
/// Uses a thread-local fast path when not already in use on the current thread,
/// and falls back to a local VisitedTracker for nested searches (e.g., a filter
/// callback that invokes another search on the same thread).
class ScopedVisitedTracker {
    struct Slot {
        VisitedTracker tracker{4096};
        bool in_use = false;
    };

    static Slot& tls_slot() {
        // Function-local TLS avoids duplicate TLS init symbols on MinGW multi-TU builds.
        static thread_local Slot slot{};
        return slot;
    }

    Slot* tl_slot_ = nullptr;
    VisitedTracker* tracker_ = nullptr;
    VisitedTracker fallback_{0};

public:
    explicit ScopedVisitedTracker(size_t min_capacity = 0) {
        auto& tl = tls_slot();
        if (!tl.in_use) {
            // Grow/reset before marking in_use so an allocation exception
            // cannot leave tl.in_use permanently true.
            tl.tracker.reset(min_capacity);
            tl.in_use = true;
            tl_slot_ = &tl;
            tracker_ = &tl.tracker;
        } else {
            fallback_.reset(min_capacity);
            tracker_ = &fallback_;
        }
    }

    ~ScopedVisitedTracker() {
        if (tl_slot_) {
            tl_slot_->in_use = false;
        }
    }

    ScopedVisitedTracker(const ScopedVisitedTracker&) = delete;
    ScopedVisitedTracker& operator=(const ScopedVisitedTracker&) = delete;

    [[nodiscard]] VisitedTracker& get() noexcept { return *tracker_; }
};

} // namespace sqlite_vec_cpp::index
