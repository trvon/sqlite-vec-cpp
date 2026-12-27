// SQLite-Vec C API Compatibility Layer
// Maintains backward compatibility with original sqlite-vec C API
// while leveraging modern C++20/23 implementation internally

#include <sqlite3.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <sqlite-vec-cpp/sqlite/registration.hpp>
#include <sqlite-vec-cpp/sqlite_vec.hpp>

// External C API entry point (maintains compatibility)
extern "C" {

#ifdef _WIN32
__declspec(dllexport)
#endif
int sqlite3_vec_init(sqlite3* db, char** pzErrMsg, const sqlite3_api_routines* pApi) {
    (void)pApi; // not using extension API; direct sqlite3.h

    // Test-only failpoint to exercise error path coverage.
    // When SQLITE_VEC_CPP_TESTING is enabled, tests can force this failure by passing
    // a non-null sqlite3_api_routines pointer. Normal usage passes NULL.
#ifdef SQLITE_VEC_CPP_TESTING
    if (pApi != nullptr) {
        if (pzErrMsg) {
            *pzErrMsg = sqlite3_mprintf("sqlite-vec test failpoint: init forced to fail");
        }
        return SQLITE_ERROR;
    }
#endif

    try {
        // Register all vector functions from C++ implementation
        auto result = sqlite_vec_cpp::sqlite::register_all_functions(db);

        if (!result) {
            if (pzErrMsg) {
                *pzErrMsg = sqlite3_mprintf("Failed to initialize sqlite-vec: %s",
                                            result.error().message.c_str());
            }
            return SQLITE_ERROR;
        }

        return SQLITE_OK;
    } catch (const std::exception& e) {
        if (pzErrMsg) {
            *pzErrMsg = sqlite3_mprintf("Exception during sqlite-vec initialization: %s", e.what());
        }
        return SQLITE_ERROR;
    } catch (...) {
        if (pzErrMsg) {
            *pzErrMsg = sqlite3_mprintf("Unknown exception during sqlite-vec initialization");
        }
        return SQLITE_ERROR;
    }
}

// Additional C API functions for YAMS compatibility
int sqlite3_vec_distance_l2(const void* vec1, size_t size1, const void* vec2, size_t size2,
                            float* result) {
    try {
        if (!vec1 || !vec2 || !result) {
            return SQLITE_ERROR;
        }

        if (size1 == 0 || size2 == 0 || (size1 % sizeof(float)) != 0 ||
            (size2 % sizeof(float)) != 0 || size1 != size2) {
            return SQLITE_ERROR;
        }

        const size_t dim = size1 / sizeof(float);
        const bool aligned1 = (reinterpret_cast<std::uintptr_t>(vec1) % alignof(float)) == 0;
        const bool aligned2 = (reinterpret_cast<std::uintptr_t>(vec2) % alignof(float)) == 0;
        if (aligned1 && aligned2) {
            std::span<const float> v1(static_cast<const float*>(vec1), dim);
            std::span<const float> v2(static_cast<const float*>(vec2), dim);
            *result = sqlite_vec_cpp::distances::l2_distance(v1, v2);
        } else {
            std::vector<float> buf1(dim);
            std::vector<float> buf2(dim);
            std::memcpy(buf1.data(), vec1, size1);
            std::memcpy(buf2.data(), vec2, size2);
            *result = sqlite_vec_cpp::distances::l2_distance(std::span<const float>(buf1),
                                                             std::span<const float>(buf2));
        }
        return SQLITE_OK;
    } catch (...) {
        // Propagate any exception as a generic error to the C API
        return SQLITE_ERROR;
    }
}

int sqlite3_vec_distance_cosine(const void* vec1, size_t size1, const void* vec2, size_t size2,
                                float* result) {
    try {
        if (!vec1 || !vec2 || !result) {
            return SQLITE_ERROR;
        }

        if (size1 == 0 || size2 == 0 || (size1 % sizeof(float)) != 0 ||
            (size2 % sizeof(float)) != 0 || size1 != size2) {
            return SQLITE_ERROR;
        }

        const size_t dim = size1 / sizeof(float);
        const bool aligned1 = (reinterpret_cast<std::uintptr_t>(vec1) % alignof(float)) == 0;
        const bool aligned2 = (reinterpret_cast<std::uintptr_t>(vec2) % alignof(float)) == 0;
        if (aligned1 && aligned2) {
            std::span<const float> v1(static_cast<const float*>(vec1), dim);
            std::span<const float> v2(static_cast<const float*>(vec2), dim);
            *result = sqlite_vec_cpp::distances::cosine_distance(v1, v2);
        } else {
            std::vector<float> buf1(dim);
            std::vector<float> buf2(dim);
            std::memcpy(buf1.data(), vec1, size1);
            std::memcpy(buf2.data(), vec2, size2);
            *result = sqlite_vec_cpp::distances::cosine_distance(std::span<const float>(buf1),
                                                                 std::span<const float>(buf2));
        }
        return SQLITE_OK;
    } catch (...) {
        // Propagate any exception as a generic error to the C API
        return SQLITE_ERROR;
    }
}

} // extern "C"
