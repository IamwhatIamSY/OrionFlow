#ifndef GPU_ORION_CUH
#define GPU_ORION_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <atomic>
#include <vector>
#include <iostream>
#include <unordered_map>
#include "gpu_memory_pool.cuh"
#include "../shared/orion_profile.hpp"

#ifndef ORION_SKIP_UINT_T_ALIAS
#ifdef ORION_USE_ULL_UINT_T
using uint_t = unsigned long long;
#else
using uint_t = uint32_t;
#endif
#endif

// 前向声明，避免直接 include cpu_orion.hpp 引起常量重复定义
class orion;

// -------------------- GPU 端数据结构 --------------------
// 注：GPU 与 CPU 端结构语义一致，但不使用 std::atomic / std::mutex
// 并发同步通过 atomicCAS / atomicAdd 等 CUDA 原子操作实现

// 8 字节对齐：在 uint_t=32bit 时，{dest(低32位), src(高32位)} 恰好构成一个对齐的
// 64 位字，使插入路径可以用“单次 64 位 atomicCAS”一次性抢占整个 (src,dest) key，
// 从而彻底消除 RESERVED 半成品态、保证并发插入同一条边不产生重边（详见
// dev_insert_into_hash）。padding 不参与任何比较。
struct alignas(8) gpu_hash_slot_t {
    uint_t   dest;   // 使用 atomicCAS 修改
    uint_t   src;
};
static_assert(sizeof(gpu_hash_slot_t) == 2 * sizeof(uint_t),
              "delta key slot must contain only (dest,src)");

struct gpu_hash_t {
    gpu_hash_slot_t* slots;
    uint32_t* weights;            // null in unweighted mode
    uint32_t* dense_indices;      // first count entries identify occupied slots
    uint64_t capacity;
    unsigned long long count; // 使用 atomicAdd 修改
    unsigned long long dense_sorted_count; // source-sorted prefix length
    int dense_sorted;         // the whole dense log is source-sorted
    int owns_slots;           // 1=slots 单独分配，0=bulk arena 切片
};

struct gpu_hash_snapshot_t {
    gpu_hash_t* original;
    gpu_hash_t value;
};

__device__ __forceinline__ void gpu_hash_source_range(
    const gpu_hash_t* hash, uint_t src, uint64_t* begin, uint64_t* end)
{
    const uint64_t count = __ldcg(&hash->count);
    *begin = 0;
    *end = count;
    if (!__ldcg(&hash->dense_sorted) || count == 0) return;

    uint64_t lo = 0, hi = count;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        const uint32_t slot = hash->dense_indices[mid];
        if (hash->slots[slot].src < src) lo = mid + 1;
        else hi = mid;
    }
    *begin = lo;
    hi = count;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        const uint32_t slot = hash->dense_indices[mid];
        if (hash->slots[slot].src <= src) lo = mid + 1;
        else hi = mid;
    }
    *end = lo;
}

struct gpu_block_t {
    uint_t*        dests;
    uint32_t*      weights;
    gpu_hash_t**   buffers;       // device 上的 buffer 指针数组
    uint32_t       num_buffers;
    uint32_t       buffers_cap;   // buffers 指针数组容量
    uint64_t       capacity;
    uint64_t       used;
    int            need_merge;
    int            base_sorted;
    int            lock;          // 自旋锁，模拟 CPU 的 b->mtx
};

struct gpu_vertex_t {
    uint32_t blockID;
    // Block-local start offset. The end is the next vertex's start, or
    // block->used for the final vertex in a block.
    uint32_t offset_this;
    uint_t   degree;
    uint_t   delta_degree;
};
static_assert(sizeof(gpu_vertex_t) == 16,
              "gpu_vertex_t layout must stay compact");

__host__ __device__ __forceinline__
uint64_t gpu_base_end(const gpu_vertex_t* nodes, uint_t n, uint_t vertex,
                      const gpu_block_t* block) {
    const gpu_vertex_t& node = nodes[vertex];
    if (vertex + 1 < n && nodes[vertex + 1].blockID == node.blockID)
        return nodes[vertex + 1].offset_this;
    return block ? block->used : (uint64_t)node.offset_this + 1;
}

// -------------------- GPU Orion 类 --------------------
class gpu_orion {
public:
    struct migration_state;
    uint_t        n;
    uint32_t      num_blocks;

    // 使用 managed memory：CPU/GPU 都可访问
    gpu_block_t** blocks;       // managed: [num_blocks] 指向各 block 的指针
    gpu_vertex_t* nodes;        // managed: [n]
    int*          is_hot_block; // managed: [num_blocks] 1=GPU 上有该 block

    uint64_t hash_buffer_size;
    uint64_t initial_block_capacity;
    bool store_weights;

    gpu_orion();
    gpu_orion(uint_t num_vertices,
              uint32_t num_blks,
              uint64_t init_block_cap = 1024,
              uint64_t hash_buf_size  = 256,
              bool store_edge_weights = true);
    ~gpu_orion();

    // Upper bound for the first batch's per-block hash/index slices,
    // including a second table for retries. Called before Base allocation.
    static uint64_t first_update_arena_bytes(
        const std::vector<uint32_t>& block_counts, bool store_edge_weights);
    static std::vector<uint64_t> update_arena_bytes_per_block(
        const std::vector<uint32_t>& block_counts, bool store_edge_weights);

    // 从 CPU 拷贝指定的热 block 到 GPU；同步顶点 / block 元数据
    void transfer_hot_blocks_from_cpu(orion& cpu_graph,
                                      const std::vector<uint32_t>& hot_block_ids);

    // 双向同步
    void sync_metadata_from_cpu(orion& cpu_graph);
    void sync_metadata_to_cpu(orion& cpu_graph);

    // 判断某个 block 是否在 GPU 上（供 CPU 端边流分配使用）
    bool is_hot(uint32_t blockID) const;
    const int* host_hot_data() const { return host_hot_blocks.data(); }

    // Dynamic block residency. Preparation keeps current ownership visible.
    // Deferred copies start at the traversal boundary on the migration stream.
    // finish_block_migration waits for the copies and atomically publishes
    // all destination blocks before releasing their old storage.
    void begin_block_migration(orion& cpu_graph,
                               const std::vector<uint32_t>& to_cpu,
                               const std::vector<uint32_t>& to_gpu,
                               cudaStream_t stream,
                               bool defer_block_copies = false);
    void finish_block_migration(orion& cpu_graph);
    // Start prepared copies at the traversal boundary, after query initialization.
    void start_migration_copies(cudaStream_t compute_stream);
    // Serial ablation waits for transfer without publishing ownership early.
    void wait_block_migration_copies();
    bool migration_pending() const { return pending_migration != nullptr; }
    uint64_t block_storage_bytes(uint32_t blockID) const;
    uint64_t resident_storage_bytes() const;
    double update_arena_free_ratio() const;
    uint64_t resident_base_bytes() const;
    uint64_t update_arena_capacity_bytes() const;

    // 在更新轮次开始前预留每个热 block 的首个增量 hash buffer，避免
    // 第一批 update 把数千次 cudaMalloc/初始化 kernel 计入更新时间。
    void prepare_update_buffers(const std::vector<uint32_t>& hot_block_ids,
                                uint64_t min_capacity);
    void prepare_update_buffers_for_counts(
        const std::vector<uint32_t>& block_counts);
    void prefetch_update_metadata(cudaStream_t stream);
    void reserve_update_batch_capacity(uint64_t count,
                                       bool need_edge_pairs);

    // 批量更新接口（输入数组为 device 指针）
    void upload_update_edges(const std::vector<uint_t>& h_src,
                             const std::vector<uint_t>& h_dest,
                             uint_t** d_src_out,
                             uint_t** d_dest_out);
    void upload_update_edges_async(const uint_t* h_src,
                                   const uint_t* h_dest,
                                   uint64_t count,
                                   uint_t** d_src_out,
                                   uint_t** d_dest_out,
                                   cudaStream_t stream);
    void upload_update_edge_pairs(const void* h_edges,
                                  uint64_t edge_count,
                                  uint_t** d_src_out,
                                  uint_t** d_dest_out);
    void upload_update_edge_pairs_async(const void* h_edges,
                                        uint64_t edge_count,
                                        uint_t** d_src_out,
                                        uint_t** d_dest_out,
                                        cudaStream_t stream);
    UpdateBatchResult insert_edge_batch_gpu(
        uint_t* d_src, uint_t* d_dest, uint32_t* d_weight, uint64_t batch_size,
        const std::vector<unsigned int>* h_block_counts_hint = nullptr,
        std::atomic<bool>* host_setup_ready = nullptr);
    void remove_edge_batch_gpu(uint_t* d_src, uint_t* d_dest,
                               uint64_t batch_size);

    // 查询
    uint64_t get_edge_num();
    uint_t   get_node_degree(uint_t v);
    void     print_graph();

private:
    // Monotonic upper bound on resident Delta entries. Compaction/deletion
    // need not lower it. Importing historical Delta invalidates it, so the
    // index admission check always remains conservative across migration.
    uint64_t delta_entries_upper_bound = 0;
    migration_state* pending_migration = nullptr;
    std::vector<int> host_hot_blocks;
    // 在 GPU pool 上分配 / 释放
    gpu_hash_t*  allocate_hash_buffer(uint64_t cap);
    void         free_hash_buffer(gpu_hash_t* h);

    void allocate_block_storage(gpu_block_t* b, uint64_t cap);
    void free_block_storage(gpu_block_t* b);

    gpu_block_t* allocate_block(uint64_t cap);
    void         free_block(gpu_block_t* b);

    // 触发某个 block 的 merge（在 host 端调度 kernel）
    void merge_buffer_to_dests(uint32_t blockID, bool force_all = false);
    bool bulk_compact_blocks(const std::vector<uint32_t>& block_ids,
                             const uint_t* batch_src,
                             const uint_t* batch_dest,
                             const uint32_t* batch_weight,
                             const uint8_t* batch_inserted,
                             uint64_t batch_size,
                             const std::vector<uint8_t>& had_old_delta);

    // Persistent device buffers for insert_edge_batch_gpu — avoids the
    // cudaFree implicit-sync overhead on every batch call.
    uint8_t* d_done_buf     = nullptr;  // per-edge completion flag
    uint8_t* d_inserted_buf = nullptr;  // current-batch strict new-edge flag
    uint64_t d_done_buf_cap = 0;        // current allocation size in elements
    int*     d_any_failed   = nullptr;  // first word of contiguous retry state
    unsigned long long* d_update_counters = nullptr; // inserted, updated, rejected
    volatile unsigned long long* h_small_result = nullptr; // mapped counters + ready
    unsigned long long* d_small_result = nullptr;
    gpu_hash_snapshot_t* d_small_hash_snapshot = nullptr;
    gpu_hash_snapshot_t* h_small_hash_snapshot = nullptr;
    unsigned int* d_block_counts_buf = nullptr; // [num_blocks], reused per batch
    uint32_t* d_merge_candidates = nullptr;      // [num_blocks], unique candidate block IDs
    uint32_t* d_merge_candidate_count = nullptr; // second word of retry state
    uint32_t* d_merge_marked = nullptr;          // [num_blocks], candidate dedup marks
    uint8_t* d_direct_blocks = nullptr;           // [num_blocks], hybrid bulk selection
    uint32_t merge_epoch = 1;                    // avoids per-iteration full memset
    uint_t*  d_update_src_buf = nullptr;
    uint_t*  d_update_dst_buf = nullptr;
    uint64_t* d_update_edge_pairs_buf = nullptr;
    uint64_t d_update_buf_cap = 0;
    uint64_t d_update_edge_pairs_cap = 0;
    gpu_hash_slot_t* update_arena = nullptr;
    uint32_t* update_index_arena = nullptr;
    uint64_t update_arena_cap = 0;   // slots
    uint64_t update_arena_used = 0;  // slots
    std::vector<gpu_hash_slot_t*> bulk_hash_slot_arenas;
    std::vector<uint32_t*> bulk_hash_index_arenas;
    struct update_slice_t {
        gpu_hash_slot_t* slots;
        uint32_t* dense_indices;
    };
    std::unordered_map<uint64_t, std::vector<update_slice_t>> update_free_slices;
    bool prepared_update_buffers_ready = false;
    bool small_update_kernel_warmed = false;
    void* compact_scan_temp = nullptr;
    size_t compact_scan_temp_bytes = 0;
    void* compact_inserted_scan_temp = nullptr;
    size_t compact_inserted_scan_temp_bytes = 0;
    void* compact_sort_temp = nullptr;
    size_t compact_sort_temp_bytes = 0;
    uint_t* delta_index_keys_in = nullptr;
    uint_t* delta_index_keys_out = nullptr;
    uint32_t* delta_index_values_out = nullptr;
    uint32_t* delta_index_merge_out = nullptr;
    uint64_t delta_index_item_capacity = 0;
    int* delta_index_segment_offsets = nullptr;
    uint32_t delta_index_segment_capacity = 0;
    void* delta_index_segments = nullptr;
    uint32_t delta_index_segments_capacity = 0;
    void* delta_index_sort_temp = nullptr;
    size_t delta_index_sort_temp_bytes = 0;
    bool compact_async_pool_configured = false;

    void reserve_update_arena_from_free_memory();
    gpu_hash_slot_t* acquire_update_slice(uint64_t cap, bool* needs_init,
                                          uint32_t** dense_indices);
    void release_update_slice(gpu_hash_slot_t* slots, uint32_t* dense_indices,
                              uint64_t cap);
};

#endif // GPU_ORION_CUH
