#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace orion_update_memory {
constexpr uint64_t MiB = uint64_t{1} << 20;

inline uint64_t bytes_product(uint64_t count, uint64_t size) {
    if (size && count > std::numeric_limits<uint64_t>::max() / size)
        throw std::overflow_error("device reservation size overflow");
    return count * size;
}
inline uint64_t rounded_base_bytes(uint64_t used, uint64_t entry_bytes) {
    uint64_t capacity = 1;
    while (capacity < used) {
        if (capacity > std::numeric_limits<uint64_t>::max() / 2)
            throw std::overflow_error("block capacity overflow");
        capacity *= 2;
    }
    return bytes_product(capacity, entry_bytes);
}

inline uint64_t workload_capacity(uint64_t actual_max, uint64_t declared_max) {
    if (!actual_max) return 0;
    if (declared_max && declared_max < actual_max)
        throw std::invalid_argument("declared update capacity is smaller than a batch");
    const uint64_t cap = declared_max ? declared_max : actual_max;
    if (cap > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("update capacity exceeds signed GPU scan limits");
    return cap;
}

// Normalize the two phases before combining their benefits. Raw graph-edge
// counts otherwise overwhelm update affinity on billion-edge graphs. For tiny
// samples, shrink the update estimate toward the graph prior.
inline double placement_benefit(uint64_t edges, uint64_t total_edges,
                                uint64_t updates, uint64_t total_updates,
                                double update_weight) {
    const double graph = total_edges ? double(edges) / total_edges : 0.0;
    if (!total_updates) return graph;
    const double confidence = std::min(1.0, double(total_updates) / 4096.0);
    const double update = confidence * double(updates) / total_updates +
                          (1.0 - confidence) * graph;
    return graph + update_weight * update;
}

struct DeviceLedger {
    uint64_t total, state, nodes, input, scratch, metadata, safety, growth;
    uint64_t remaining() const {
        uint64_t left = total;
        for (uint64_t bytes : {state, nodes, input, scratch, metadata, safety, growth}) {
            if (bytes > left)
                throw std::runtime_error("device reservations exceed available GPU memory");
            left -= bytes;
        }
        return left;
    }
};

struct EvictionBudget {
    uint64_t hot_left, transfer_room;
    bool add(uint64_t bytes) {
        if (hot_left <= 1 || bytes > transfer_room) return false;
        --hot_left; transfer_room -= bytes;
        return true;
    }
};

// Promotions consume three independent resources. Hash bytes already in the
// reserved arena are not deducted from physical free bytes a second time.
struct PromotionBudget {
    uint64_t graph_room, physical_room, hash_room, transfer_room;
    bool add(uint64_t graph, uint64_t hash) {
        if (graph > graph_room || graph > physical_room ||
            hash > hash_room || graph > transfer_room) return false;
        graph_room -= graph; physical_room -= graph;
        hash_room -= hash; transfer_room -= graph;
        return true;
    }
};

// Dense block batches bypass hash insertion, so they need merge scratch but
// no new fixed-capacity hash tables. Reserve one table per selected block
// in a shared arena; released slices can be reused by any block.
inline uint64_t hash_arena_bytes(uint64_t count, uint64_t capacity,
                                uint64_t bytes_per_entry) {
    const uint64_t usable = std::max<uint64_t>(1, capacity * 3 / 4);
    return count && count <= usable ? capacity * bytes_per_entry : 0;
}

inline uint64_t round_arena_bytes(uint64_t bytes) {
    return (bytes / MiB + (bytes % MiB != 0)) * MiB;
}

// Jointly charge graph storage and only the selected blocks' hash slices.
// The requested minimum is a floor, not an additional per-block allocation.
struct ResidencyBudget {
    uint64_t total, arena_floor, graph_limit;
    uint64_t graph = 0, slices = 0;

    ResidencyBudget(uint64_t total_bytes, uint64_t minimum_arena,
                    uint64_t maximum_graph = std::numeric_limits<uint64_t>::max())
        : total(total_bytes), arena_floor(minimum_arena),
          graph_limit(maximum_graph) {}

    uint64_t arena() const {
        return std::max(arena_floor, round_arena_bytes(slices));
    }
    bool add(uint64_t graph_bytes, uint64_t hash_bytes) {
        if (graph > graph_limit || graph_bytes > graph_limit - graph) return false;
        if (hash_bytes > std::numeric_limits<uint64_t>::max() - slices) return false;
        const uint64_t next_slices = slices + hash_bytes;
        // Bound before rounding to avoid overflow on impossible requests.
        if (next_slices > total || graph_bytes > total || graph > total - graph_bytes)
            return false;
        const uint64_t next_graph = graph + graph_bytes;
        if (next_slices > std::numeric_limits<uint64_t>::max() - (MiB - 1))
            return false;
        const uint64_t next_arena = std::max(arena_floor, round_arena_bytes(next_slices));
        if (next_arena > total - next_graph) return false;
        graph = next_graph;
        slices = next_slices;
        return true;
    }
};
}  // namespace orion_update_memory
