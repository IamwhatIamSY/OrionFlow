#ifndef CPU_ORION_HPP
#define CPU_ORION_HPP

#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#include <tuple>
#include <atomic>
#include <mutex>
#include <iostream>
#include <unordered_map>
#include "cpu_memory_pool.hpp"
#include "../shared/orion_profile.hpp"

struct Edge;

// Orion fixes the number of source-partition blocks first, then derives the
// uniform source range used by routing, compaction, and migration.
static inline uint32_t orion_block_count(uint64_t num_vertices) {
    if (num_vertices == 0) return 1;
    uint64_t root = static_cast<uint64_t>(
        std::sqrt(static_cast<long double>(num_vertices)));
    while (root + 1 <= num_vertices / (root + 1)) ++root;
    while (root > num_vertices / root) --root;
    return static_cast<uint32_t>(std::max<uint64_t>(1, root));
}

static inline uint64_t orion_vertices_per_block(uint64_t num_vertices,
                                                uint32_t num_blocks) {
    const uint64_t blocks = std::max<uint64_t>(1, num_blocks);
    return std::max<uint64_t>(
        1, num_vertices == 0 ? 1 : 1 + (num_vertices - 1) / blocks);
}

#ifndef ORION_SKIP_UINT_T_ALIAS
#ifdef ORION_USE_ULL_UINT_T
using uint_t = unsigned long long;
#else
using uint_t = uint32_t;
#endif
#endif

#ifdef ORION_USE_ULL_UINT_T
static constexpr uint_t TOMBSTONE    = 0xFFFFFFFFFFFFFFFEull;
static constexpr uint_t SENTINEL     = 0xFFFFFFFFFFFFFFFFull;
static constexpr uint_t EMPTY_KEY    = 0xFFFFFFFFFFFFFFFDull;
static constexpr uint_t RESERVED_KEY = 0xFFFFFFFFFFFFFFFCull;
#else
static constexpr uint_t TOMBSTONE    = 0xFFFFFFFEu;
static constexpr uint_t SENTINEL     = 0xFFFFFFFFu;
static constexpr uint_t EMPTY_KEY    = 0xFFFFFFFDu;
static constexpr uint_t RESERVED_KEY = 0xFFFFFFFCu;
#endif

struct hash_slot_t {
    std::atomic<uint_t> dest;
    uint_t   src;
};

struct hash_t {
    hash_slot_t* slots;
    uint32_t* weights;
    uint32_t* dense_indices;
    uint64_t capacity;
    std::atomic<uint64_t> count;
    std::atomic<bool> dense_sorted;
    std::atomic<uint64_t> dense_sorted_count;
    bool owns_slots;

    hash_t() : slots(nullptr), weights(nullptr), dense_indices(nullptr),
               capacity(0), count(0), dense_sorted(true),
               dense_sorted_count(0), owns_slots(true) {}
};

// Locate one source vertex inside a source-sorted dense hash log. Unsorted
// buffers retain the legacy full-range fallback, so indexing is an optional
// performance optimization and never changes graph semantics.
static inline void cpu_hash_source_range(const hash_t* hash, uint_t src,
                                         uint64_t* begin, uint64_t* end) {
    const uint64_t count = hash->count.load(std::memory_order_acquire);
    *begin = 0;
    *end = count;
    if (!hash->dense_sorted.load(std::memory_order_acquire) || count == 0)
        return;

    auto source_at = [hash](uint64_t i) {
        return hash->slots[hash->dense_indices[i]].src;
    };
    uint64_t lo = 0, hi = count;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (source_at(mid) < src) lo = mid + 1;
        else hi = mid;
    }
    *begin = lo;
    hi = count;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (source_at(mid) <= src) lo = mid + 1;
        else hi = mid;
    }
    *end = lo;
}

struct block_t {
    uint_t   *dests;
    uint32_t *weights;
    std::vector<hash_t*> buffers;
    uint64_t capacity;
    uint64_t used;
    std::atomic<bool> need_merge;
    bool base_sorted;
    std::mutex mtx;

    block_t() : dests(nullptr), weights(nullptr), capacity(0), used(0),
                need_merge(false), base_sorted(true) {}
};

struct vertex_t {
    uint32_t blockID;
    uint64_t offset_this;
    std::atomic<uint_t> degree;
    std::atomic<uint_t> delta_degree;
    uint32_t value;

    vertex_t() : blockID(0), offset_this(0), degree(0),
                 delta_degree(0), value(0) {}
    vertex_t(const vertex_t& o)
        : blockID(o.blockID), offset_this(o.offset_this),
          degree(o.degree.load()), delta_degree(o.delta_degree.load()),
          value(o.value) {}
    vertex_t& operator=(const vertex_t& o) {
        blockID = o.blockID;
        offset_this = o.offset_this;
        degree.store(o.degree.load());
        delta_degree.store(o.delta_degree.load());
        value = o.value;
        return *this;
    }
};

class orion {
public:
    friend class gpu_orion;
    uint_t n;
    std::vector<block_t*> blocks;
    std::vector<vertex_t> nodes;

    uint64_t hash_buffer_size;
    uint64_t initial_block_capacity;
    bool store_weights;

    orion();
    orion(uint_t num_vertices,
          uint64_t init_block_cap = 1024,
          uint64_t hash_buf_size  = 256,
          bool store_edge_weights = true);
    ~orion();

    void print_graph();
    uint_t   get_vertex_num();
    uint64_t get_edge_num();
    uint_t   get_node_degree(uint_t vertexID);
    uint64_t print_graph_size();
    uint64_t base_end(uint_t vertexID) const {
        if (vertexID >= n) return 0;
        const vertex_t& node = nodes[vertexID];
        if (vertexID + 1 < n &&
            nodes[vertexID + 1].blockID == node.blockID) {
            return nodes[vertexID + 1].offset_this;
        }
        const block_t* block =
            node.blockID < blocks.size() ? blocks[node.blockID] : nullptr;
        return block ? block->used : node.offset_this + 1;
    }

    void insert_edge(uint_t src, uint_t dest, uint32_t weight);
    void remove_edge(uint_t src, uint_t dest);

    UpdateBatchResult insert_edge_batch(
        uint_t *src, uint_t *dest, uint32_t *weight, uint64_t batch_size,
        const std::vector<uint32_t>* block_counts_hint = nullptr,
        const std::vector<uint64_t>* block_offsets_hint = nullptr);
    void prepare_update_buffers_for_counts(
        const std::vector<uint32_t>& block_counts);
    void remove_edge_batch(uint_t *src, uint_t *dest, uint64_t batch_size);

    void build_from_edges(uint_t *src, uint_t *dest, uint32_t *weight, uint64_t num_edges,
                          bool input_sorted = false);

    // 调用方让出 src/dest/weight 的所有权：拷贝进内部排序缓冲区后立即释放，
    // 避免三份图数据（caller 数组 + edges_v + 最终 block 存储）同时驻留内存。
    void build_from_edges(std::vector<uint_t>& src, std::vector<uint_t>& dest,
                          std::vector<uint32_t>* weight, uint64_t num_edges,
                          bool input_sorted = false);

    // Build directly from graphIO's sorted Edge array, avoiding src/dst and
    // edge_tuple materialization copies on large initial snapshots.
    void build_from_sorted_edges(const Edge* edges, uint64_t num_edges);

    void assign_vertex_to_block(uint_t v, uint32_t blockID);

    // 释放热 block 的边存储，但保留顶点与 block 映射信息，供 GPU 迁移后同步使用。
    void cpu_remove_hot_block_storage(orion& g, const std::vector<uint32_t>& hot_ids);

private:
    using edge_tuple = std::tuple<uint_t, uint_t, uint32_t>;
    hash_slot_t* update_arena = nullptr;
    uint64_t update_arena_cap = 0;
    uint64_t update_arena_used = 0;
    std::unordered_map<uint64_t, std::vector<hash_slot_t*>> update_free_slices;
    bool prepared_update_buffers_ready = false;

    void reserve_update_arena(uint64_t preferred_slots);
    hash_slot_t* acquire_update_slice(uint64_t cap, bool* needs_init);
    void release_update_slice(hash_slot_t* slots, uint64_t cap);
    void init_hash_slots(hash_slot_t* slots, uint64_t cap);

    // 排序/去重并按 block 布局填充边数据；edges_v 中途即被原地重排，
    // 调用方拷贝完成后即可释放自己的输入数组。
    void build_blocks_from_edge_tuples(std::vector<edge_tuple>& edges_v, uint64_t num_edges,
                                       bool input_sorted);

    hash_t* allocate_hash_buffer(uint64_t cap);
    hash_t* acquire_target_buffer(block_t* b);
    
    void free_hash_buffer(hash_t* h);

    void allocate_block_storage(block_t* b, uint64_t cap);
    void free_block_storage(block_t* b);

    bool insert_into_hash(block_t* b, hash_t* target, uint_t src, uint_t dest,
                          uint32_t weight, bool* inserted_new = nullptr,
                          bool base_membership_checked = false);
    UpdateBatchResult bulk_merge_sorted_updates(
        uint32_t bid, const uint_t* src, const uint_t* dest,
        const uint32_t* weight, uint64_t begin, uint64_t end);
    void merge_buffer_to_dests(uint32_t bid, block_t* b,
                               bool force_all = false);
    
    bool remove_from_hash(block_t* b, uint_t src, uint_t dest);
    bool remove_from_dests(block_t* b, uint_t src, vertex_t& vnode,
                           uint_t dest);
};

#endif // CPU_ORION_HPP
