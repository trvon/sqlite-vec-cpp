// SPDX-License-Identifier: Apache-2.0 OR MIT
// libFuzzer harness for HNSWIndex insert, search, soft-delete, and filtered search
// under arbitrary float bit patterns (including NaN/Inf/subnormals) and sparse IDs.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <span>
#include <vector>

#include <sqlite-vec-cpp/distances/l2.hpp>
#include <sqlite-vec-cpp/index/hnsw.hpp>

namespace {

using Metric = sqlite_vec_cpp::distances::L2Metric<float>;
using Index = sqlite_vec_cpp::index::HNSWIndex<float, Metric>;

constexpr std::size_t kMaxInputBytes = 16384;
constexpr std::size_t kMaxOps = 64;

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

    std::uint32_t read_u32() {
        std::uint32_t out = 0;
        for (int i = 0; i < 4; ++i) {
            out |= static_cast<std::uint32_t>(read_u8()) << (i * 8);
        }
        return out;
    }

    float read_float() {
        std::uint32_t bits = read_u32();
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    }

    void read_vector(std::vector<float>& out, std::size_t dim) {
        out.resize(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] = read_float();
        }
    }
};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 8 || size > kMaxInputBytes) {
        return 0;
    }

    ByteCursor cur{data, size};

    const std::size_t dim = (cur.read_u8() % 16) + 1;
    const std::size_t m = (cur.read_u8() % 7) + 2; // [2, 8]
    const std::size_t ef_c = (cur.read_u8() % 25) + 8; // [8, 32]
    const std::uint32_t seed = cur.read_u32();

    Index::Config cfg;
    cfg.M = m;
    cfg.M_max = m * 2;
    cfg.M_max_0 = m * 4;
    cfg.ef_construction = ef_c;
    cfg.random_seed = seed;
    cfg.clamp_negative_distances = (cur.read_u8() & 1) != 0;

    Index index(cfg);
    std::vector<float> buf;
    std::vector<std::size_t> inserted_ids;

    for (std::size_t op_idx = 0; op_idx < kMaxOps && cur.rem > 0; ++op_idx) {
        const std::uint8_t op = cur.read_u8() % 5;

        try {
            switch (op) {
                case 0: {
                    // Insert with either compact or sparse ID and arbitrary float bit patterns.
                    std::size_t id = (cur.read_u8() & 1) ? static_cast<std::size_t>(cur.read_u32())
                                                         : static_cast<std::size_t>(cur.read_u8());
                    cur.read_vector(buf, dim);
                    index.insert(id, std::span<const float>(buf));
                    if (inserted_ids.size() < kMaxOps) {
                        inserted_ids.push_back(id);
                    }
                    break;
                }
                case 1: {
                    // Standard search.
                    std::size_t k = (cur.read_u8() % 16) + 1;
                    std::size_t ef = (cur.read_u8() % 32) + 1;
                    cur.read_vector(buf, dim);
                    sqlite_vec_cpp::index::SearchStats stats{};
                    auto res = index.search(std::span<const float>(buf), k, ef, &stats);
                    (void)res.size();
                    break;
                }
                case 2: {
                    // Soft delete either an existing node or an arbitrary ID.
                    std::size_t target_id = 0;
                    if (!inserted_ids.empty() && (cur.read_u8() & 1)) {
                        target_id = inserted_ids[cur.read_u8() % inserted_ids.size()];
                    } else {
                        target_id = cur.read_u32();
                    }
                    index.remove(target_id);
                    break;
                }
                case 3: {
                    // Filtered search.
                    std::size_t k = (cur.read_u8() % 16) + 1;
                    std::size_t ef = (cur.read_u8() % 32) + 1;
                    std::size_t parity = cur.read_u8() & 1;
                    cur.read_vector(buf, dim);
                    auto res = index.search_with_filter(
                        std::span<const float>(buf), k, ef,
                        [parity](std::size_t node_id) { return (node_id & 1) == parity; });
                    (void)res.size();
                    break;
                }
                case 4: {
                    // Read-mostly search.
                    std::size_t k = (cur.read_u8() % 16) + 1;
                    std::size_t ef = (cur.read_u8() % 32) + 1;
                    cur.read_vector(buf, dim);
                    auto res = index.search_read_mostly(std::span<const float>(buf), k, ef);
                    (void)res.size();
                    break;
                }
            }
        } catch (const std::exception&) {
        }
    }

    return 0;
}
