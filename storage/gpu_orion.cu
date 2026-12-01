#include "gpu_orion.cuh"
#include "cpu_orion.hpp"
#include "../shared/update_memory_budget.hpp"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/merge.h>
#include <thrust/sort.h>
#include <cstdio>
#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <chrono>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unistd.h>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error %s:%d : %s\n",                            \
                __FILE__, __LINE__, cudaGetErrorString(_e));                  \
        throw std::runtime_error(cudaGetErrorString(_e));                    \
    }                                                                        \
} while(0)

namespace {
struct RelativeCompactOffset {
    uint64_t origin;
    __host__ __device__ uint64_t operator()(uint64_t value) const {
        return value - origin;
    }
};
constexpr uint64_t kBufferDensityNum = 3;
constexpr uint64_t kBufferDensityDen = 4;

__host__ __device__ __forceinline__ uint64_t usable_hash_slots(
    uint64_t capacity) {
    const uint64_t usable = capacity * kBufferDensityNum / kBufferDensityDen;
    return usable ? usable : 1;
}

uint64_t floor_power_of_two(uint64_t value) {
    uint64_t result = 1;
    while (result <= value / 2) result <<= 1;
    return result;
}

uint64_t cache_aware_gpu_hash_capacity(uint64_t requested,
                                       bool store_weights) {
    if (const char* env = std::getenv("ORION_GPU_HASH_BUFFER_SLOTS"))
        return std::max<uint64_t>(16, floor_power_of_two(
            std::max<uint64_t>(16, std::strtoull(env, nullptr, 10))));
    if (requested != 0) return std::max<uint64_t>(4, requested);
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        return 32768;
    }
    const uint64_t bytes_per_slot = sizeof(gpu_hash_slot_t) +
        sizeof(uint32_t) + (store_weights ? sizeof(uint32_t) : 0);
    const uint64_t target_bytes = std::max<uint64_t>(
        64 * 1024, static_cast<uint64_t>(prop.l2CacheSize) / 8);
    uint64_t capacity = std::max<uint64_t>(4096,
        floor_power_of_two(target_bytes / bytes_per_slot));
    // Use the declared workload capacity, never sampled block hits. Small
    // workloads should not reserve L2-sized paired tables for every block.
    // Full tables use the existing block-local merge path.
    if (const char* env = std::getenv("ORION_MAX_UPDATE_BATCH")) {
        const uint64_t batch = std::strtoull(env, nullptr, 10);
        if (batch)
            capacity = std::min(capacity, std::max<uint64_t>(4096,
                floor_power_of_two(batch)));
    }
    return capacity;
}

uint64_t base_capacity_for_used(uint64_t used) {
    uint64_t capacity = 1;
    used = std::max<uint64_t>(1, used);
    while (capacity < used) capacity <<= 1;
    return capacity;
}

uint64_t delta_index_total_min_entries() {
    if (const char* env = std::getenv("ORION_DELTA_INDEX_TOTAL_MIN"))
        return std::max<uint64_t>(1, std::strtoull(env, nullptr, 10));
    return 32768;
}
}  // namespace

// =====================================================================
// device 端工具
// =====================================================================
__device__ __forceinline__ uint64_t dev_hash_key(uint_t src, uint_t dest, uint64_t cap) {
    uint64_t h = (uint64_t)src * 2654435761ULL ^ (uint64_t)dest * 40503ULL;
    return h & (cap - 1);
}

struct dense_slot_index_less {
    const gpu_hash_slot_t* slots;

    __host__ __device__ bool operator()(uint32_t a, uint32_t b) const {
        const gpu_hash_slot_t& lhs = slots[a];
        const gpu_hash_slot_t& rhs = slots[b];
        if (lhs.src != rhs.src) return lhs.src < rhs.src;
        if (lhs.dest != rhs.dest) return lhs.dest < rhs.dest;
        return a < b;
    }
};

struct dense_slot_source_less {
    const gpu_hash_slot_t* slots;

    __host__ __device__ bool operator()(uint32_t a, uint32_t b) const {
        return slots[a].src < slots[b].src;
    }
};

__global__ void k_extract_delta_source_keys(
    const gpu_hash_slot_t* slots, const uint32_t* dense_indices,
    uint_t* keys, uint64_t count, uint_t source_base)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
    if (i < count) keys[i] = slots[dense_indices[i]].src - source_base;
}

struct delta_index_segment_t {
    const gpu_hash_slot_t* slots;
    uint32_t* dense_indices;
    uint64_t count;
    uint64_t offset;
    uint_t source_base;
};

__global__ void k_pack_delta_source_segments(
    const delta_index_segment_t* segments, uint_t* keys,
    uint32_t* values)
{
    const delta_index_segment_t segment = segments[blockIdx.x];
    const uint64_t shard = blockIdx.y;
    const uint64_t shards = gridDim.y;
    for (uint64_t i = shard * blockDim.x + threadIdx.x;
         i < segment.count; i += shards * blockDim.x) {
        const uint32_t slot = segment.dense_indices[i];
        values[segment.offset + i] = slot;
        keys[segment.offset + i] =
            segment.slots[slot].src - segment.source_base;
    }
}

__global__ void k_scatter_delta_source_segments(
    const delta_index_segment_t* segments, const uint32_t* values)
{
    const delta_index_segment_t segment = segments[blockIdx.x];
    const uint64_t shard = blockIdx.y;
    const uint64_t shards = gridDim.y;
    for (uint64_t i = shard * blockDim.x + threadIdx.x;
         i < segment.count; i += shards * blockDim.x)
        segment.dense_indices[i] = values[segment.offset + i];
}

__global__ void k_snapshot_single_delta(
    gpu_block_t** blocks, const int* hot, const unsigned int* counts,
    uint32_t block_count, const unsigned long long* result,
    gpu_hash_snapshot_t* snapshot)
{
    const uint32_t bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= block_count) return;
    snapshot[bid].original = nullptr;
    if (result[3] || !counts[bid] || !hot[bid]) return;
    gpu_block_t* block = blocks[bid];
    if (block && block->num_buffers == 1 && block->buffers[0]) {
        snapshot[bid].original = block->buffers[0];
        snapshot[bid].value = *block->buffers[0];
    }
}

__global__ void k_mark_delta_sorted(gpu_hash_t* hash, uint64_t count) {
    hash->dense_sorted_count = count;
    hash->dense_sorted = 1;
}

// A small Delta needs only source grouping, not a full device-wide radix
// sort. All sources belong to one contiguous graph block. Count and scatter
// its live slot indices in one CTA, preserving the original hash and weights.
__device__ uint32_t delta_source_lower(const gpu_hash_slot_t* slots,
    const uint32_t* dense, uint32_t prefix, uint_t source) {
    uint32_t lo=0, hi=prefix;
    while(lo<hi) { uint32_t mid=lo+(hi-lo)/2;
        if(slots[dense[mid]].src<source) lo=mid+1; else hi=mid;
    }
    return lo;
}

__global__ void k_index_small_delta_sources(
    const gpu_hash_slot_t* slots, uint32_t* dense_indices,
    uint32_t* scratch, uint32_t count, uint32_t prefix, uint_t source_base,
    gpu_hash_t* original)
{
    constexpr int buckets = 4096;
    using Scan = cub::BlockScan<uint32_t, 256>;
    __shared__ uint32_t offsets[buckets];
    __shared__ typename Scan::TempStorage scan_storage;
    for (int i = threadIdx.x; i < buckets; i += blockDim.x)
        offsets[i] = 0;
    __syncthreads();
    // Histogram only the newly appended tail; recover prefix counts by
    // binary search in the already source-sorted prefix.
    if (prefix) for (int b=threadIdx.x; b<buckets; b+=blockDim.x)
        offsets[b] = delta_source_lower(slots,dense_indices,prefix,source_base+b+1)
                   - delta_source_lower(slots,dense_indices,prefix,source_base+b);
    __syncthreads();
    for (uint32_t i = prefix+threadIdx.x; i < count; i += blockDim.x)
        atomicAdd(&offsets[slots[dense_indices[i]].src - source_base], 1u);
    __syncthreads();
    uint32_t counts[16];
    for (int j = 0; j < 16; ++j)
        counts[j] = offsets[threadIdx.x * 16 + j];
    Scan(scan_storage).ExclusiveSum(counts, counts);
    __syncthreads();
    for (int j = 0; j < 16; ++j)
        offsets[threadIdx.x * 16 + j] = counts[j];
    __syncthreads();
    // Merge the intact prefix runs with the tail's source buckets.
    if (prefix) for (int b=threadIdx.x; b<buckets; b+=blockDim.x) {
        const uint32_t lo=delta_source_lower(slots,dense_indices,prefix,source_base+b);
        const uint32_t hi=delta_source_lower(slots,dense_indices,prefix,source_base+b+1);
        const uint32_t dest=offsets[b];
        for(uint32_t i=lo;i<hi;++i) scratch[dest+i-lo]=dense_indices[i];
        offsets[b]+=hi-lo;
    }
    __syncthreads();
    for (uint32_t i = prefix+threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t slot = dense_indices[i];
        const uint32_t pos = atomicAdd(
            &offsets[slots[slot].src - source_base], 1u);
        scratch[pos] = slot;
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        dense_indices[i] = scratch[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        original->dense_sorted_count = count;
        original->dense_sorted = 1;
    }
}

static double build_gpu_delta_source_index(
    gpu_block_t** blocks, const int* is_hot_block, uint32_t num_blocks,
    uint_t n_vertices,
    const std::vector<uint32_t>& touched_blocks,
    uint_t*& keys_in, uint_t*& keys_out, uint32_t*& values_out,
    uint32_t*& values_in, int*& segment_offsets,
    uint32_t& segment_capacity,
    void*& segment_storage, uint32_t& segment_storage_capacity,
    uint64_t& item_capacity, void*& sort_temp, size_t& sort_temp_capacity,
    gpu_hash_snapshot_t* snapshot = nullptr)
{
    const char* enabled = std::getenv("ORION_DELTA_INDEX");
    if (enabled && std::strcmp(enabled, "0") == 0) return 0.0;
    uint64_t min_entries = 4096;
    if (const char* env = std::getenv("ORION_DELTA_INDEX_MIN"))
        min_entries = std::max<uint64_t>(1, std::strtoull(env, nullptr, 10));
    // A 10K delta is cheaper to scan than to sort on V100. Once the touched
    // unsorted working set is large, index its non-trivial buffers so skewed
    // batches do not leave a long tail of expensive block scans.
    const uint64_t total_min_entries = delta_index_total_min_entries();

    uint64_t unsorted_entries = 0;
    for (uint32_t bid : touched_blocks) {
        if (snapshot) {
            if (!snapshot[bid].original) continue;
            const gpu_hash_t& hash = snapshot[bid].value;
            if (!hash.dense_sorted)
                unsorted_entries += hash.count -
                    std::min(hash.dense_sorted_count, hash.count);
            continue;
        }
        if (!is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* block = blocks[bid];
        for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
            gpu_hash_t* hash = block->buffers[bi];
            if (hash && !hash->dense_sorted) {
                const uint64_t prefix = std::min<uint64_t>(
                    hash->dense_sorted_count, hash->count);
                unsorted_entries += hash->count - prefix;
            }
        }
    }
    if (unsorted_entries < total_min_entries) return 0.0;

    const uint64_t vertices_per_block =
        orion_vertices_per_block(n_vertices, num_blocks);
    int source_bits = 1;
    while (source_bits < static_cast<int>(sizeof(uint_t) * 8) &&
           (uint64_t{1} << source_bits) < vertices_per_block)
        ++source_bits;
    std::vector<gpu_hash_t*> candidates;
    std::vector<gpu_hash_t*> candidate_originals;
    std::vector<uint_t> candidate_source_bases;
    uint64_t total_count = 0;
    for (uint32_t bid : touched_blocks) {
        if (snapshot) {
            gpu_hash_t* hash = &snapshot[bid].value;
            if (!snapshot[bid].original || hash->dense_sorted ||
                hash->count < min_entries) continue;
            candidates.push_back(hash);
            candidate_originals.push_back(snapshot[bid].original);
            candidate_source_bases.push_back(static_cast<uint_t>(
                static_cast<uint64_t>(bid) * vertices_per_block));
            total_count += hash->count;
            continue;
        }
        if (!is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* block = blocks[bid];
        for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
            gpu_hash_t* hash = block->buffers[bi];
            if (!hash || hash->dense_sorted || hash->count < min_entries) continue;
            candidates.push_back(hash);
            candidate_source_bases.push_back(static_cast<uint_t>(
                static_cast<uint64_t>(bid) * vertices_per_block));
            total_count += hash->count;
        }
    }
    if (candidates.empty()) return 0.0;

    const auto start = std::chrono::high_resolution_clock::now();
    // The default stream already orders insertion, index construction and
    // subsequent queries. Avoid device-wide synchronization when growing the
    // persistent radix-sort scratch buffers.
    auto alloc_scratch = [](auto** ptr, size_t bytes) {
        return cudaMallocAsync(reinterpret_cast<void**>(ptr), bytes, 0);
    };
    auto free_scratch = [](void* ptr) {
        return ptr ? cudaFreeAsync(ptr, 0) : cudaSuccess;
    };
    const bool profile_index = candidates.size() > 4 &&
        std::getenv("ORION_DELTA_INDEX_PROFILE") != nullptr;
    cudaEvent_t index_events[4] = {};
    if (profile_index) {
        for (cudaEvent_t& event : index_events)
            CUDA_CHECK(cudaEventCreate(&event));
    }
    bool use_radix = total_count <= static_cast<uint64_t>(INT_MAX);
    if (use_radix && total_count > item_capacity) {
        uint_t* new_keys_in = nullptr;
        uint_t* new_keys_out = nullptr;
        uint32_t* new_values_out = nullptr;
        uint32_t* new_merge_out = nullptr;
        cudaError_t status = alloc_scratch(
            &new_keys_in, total_count * sizeof(uint_t));
        if (status == cudaSuccess)
            status = alloc_scratch(&new_keys_out,
                                   total_count * sizeof(uint_t));
        if (status == cudaSuccess)
            status = alloc_scratch(&new_values_out,
                                   total_count * sizeof(uint32_t));
        if (status == cudaSuccess)
            status = alloc_scratch(&new_merge_out,
                                   total_count * sizeof(uint32_t));

        if (status == cudaSuccess) {
            CUDA_CHECK(free_scratch(keys_in));
            CUDA_CHECK(free_scratch(keys_out));
            CUDA_CHECK(free_scratch(values_out));
            CUDA_CHECK(free_scratch(values_in));
            keys_in = new_keys_in;
            keys_out = new_keys_out;
            values_out = new_values_out;
            values_in = new_merge_out;
            item_capacity = total_count;
        } else {
            CUDA_CHECK(free_scratch(new_keys_in));
            CUDA_CHECK(free_scratch(new_keys_out));
            CUDA_CHECK(free_scratch(new_values_out));
            CUDA_CHECK(free_scratch(new_merge_out));
            cudaGetLastError();
            use_radix = false;
        }
    }

    const bool use_segmented = candidates.size() > 4;
    const uint32_t needed_segments =
        static_cast<uint32_t>(candidates.size() + 1);
    if (use_radix && use_segmented && needed_segments > segment_capacity) {
        int* new_offsets = nullptr;
        const cudaError_t status = alloc_scratch(
            &new_offsets, needed_segments * sizeof(int));
        if (status == cudaSuccess) {
            CUDA_CHECK(free_scratch(segment_offsets));
            segment_offsets = new_offsets;
            segment_capacity = needed_segments;
        } else {
            cudaGetLastError();
            use_radix = false;
        }
    }
    if (use_radix && use_segmented &&
        candidates.size() > segment_storage_capacity) {
        void* new_segments = nullptr;
        const cudaError_t status = alloc_scratch(
            &new_segments,
            candidates.size() * sizeof(delta_index_segment_t));
        if (status == cudaSuccess) {
            CUDA_CHECK(free_scratch(segment_storage));
            segment_storage = new_segments;
            segment_storage_capacity =
                static_cast<uint32_t>(candidates.size());
        } else {
            cudaGetLastError();
            use_radix = false;
        }
    }
    const auto index_alloc_done = std::chrono::high_resolution_clock::now();

    uint64_t indexed_edges = 0;
    const bool small_source_index = use_radix && !use_segmented &&
        vertices_per_block <= 4096 &&
        std::all_of(candidates.begin(), candidates.end(),
                    [](const gpu_hash_t* h) { return h->count <= 32768; }) &&
        (!std::getenv("ORION_DELTA_SMALL_INDEX") ||
         std::strcmp(std::getenv("ORION_DELTA_SMALL_INDEX"), "0") != 0);
    if (small_source_index) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            gpu_hash_t* hash = candidates[i];
            k_index_small_delta_sources<<<1, 256>>>(
                hash->slots, hash->dense_indices, values_out,
                static_cast<uint32_t>(hash->count),
                static_cast<uint32_t>(hash->dense_sorted_count >= 16384 ?
                    std::min(hash->dense_sorted_count,hash->count) : 0),
                candidate_source_bases[i],
                snapshot ? candidate_originals[i] : hash);
            indexed_edges += hash->count;
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (use_radix && !use_segmented && !small_source_index) {
        size_t required_temp = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, required_temp, keys_in, keys_out,
            static_cast<uint32_t*>(nullptr), values_out,
            static_cast<int>(total_count), 0, source_bits));
        if (required_temp > sort_temp_capacity) {
            void* new_temp = nullptr;
            const cudaError_t status = alloc_scratch(&new_temp, required_temp);
            if (status == cudaSuccess) {
                CUDA_CHECK(free_scratch(sort_temp));
                sort_temp = new_temp;
                sort_temp_capacity = required_temp;
            } else {
                cudaGetLastError();
                use_radix = false;
            }
        }
        if (use_radix) {
            for (size_t candidate_idx = 0;
                 candidate_idx < candidates.size(); ++candidate_idx) {
                gpu_hash_t* hash = candidates[candidate_idx];
                const uint64_t count = hash->count;
                k_extract_delta_source_keys<<<
                    static_cast<unsigned int>((count + 255) / 256), 256>>>(
                    hash->slots, hash->dense_indices, keys_in, count,
                    candidate_source_bases[candidate_idx]);
                size_t available_temp = sort_temp_capacity;
                CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                    sort_temp, available_temp, keys_in, keys_out,
                    hash->dense_indices, values_out,
                    static_cast<int>(count), 0, source_bits));
                CUDA_CHECK(cudaMemcpyAsync(
                    hash->dense_indices, values_out,
                    count * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
                indexed_edges += count;
            }
        }
    }
    if (use_radix && use_segmented) {
        std::vector<int> host_offsets(candidates.size() + 1, 0);
        std::vector<delta_index_segment_t> host_segments(candidates.size());
        uint64_t cursor = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            gpu_hash_t* hash = candidates[i];
            const uint64_t count = hash->count;
            host_offsets[i] = static_cast<int>(cursor);
            host_segments[i] = {
                hash->slots, hash->dense_indices, count, cursor,
                candidate_source_bases[i]};
            cursor += count;
        }
        host_offsets[candidates.size()] = static_cast<int>(cursor);
        CUDA_CHECK(cudaMemcpyAsync(
            segment_offsets, host_offsets.data(),
            host_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(
            segment_storage, host_segments.data(),
            host_segments.size() * sizeof(delta_index_segment_t),
            cudaMemcpyHostToDevice));
        constexpr unsigned int index_ctas_per_segment = 4;
        if (profile_index) CUDA_CHECK(cudaEventRecord(index_events[0]));
        k_pack_delta_source_segments<<<
            dim3(static_cast<unsigned int>(candidates.size()),
                 index_ctas_per_segment), 256>>>(
            static_cast<const delta_index_segment_t*>(segment_storage),
            keys_in, values_in);
        CUDA_CHECK(cudaGetLastError());
        if (profile_index) CUDA_CHECK(cudaEventRecord(index_events[1]));
        const auto index_pack_issued = std::chrono::high_resolution_clock::now();

        size_t required_temp = 0;
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
            nullptr, required_temp, keys_in, keys_out,
            values_in, values_out, static_cast<int>(total_count),
            static_cast<int>(candidates.size()),
            segment_offsets, segment_offsets + 1,
            0, source_bits));
        if (required_temp > sort_temp_capacity) {
            void* new_temp = nullptr;
            const cudaError_t status = alloc_scratch(&new_temp, required_temp);
            if (status == cudaSuccess) {
                CUDA_CHECK(free_scratch(sort_temp));
                sort_temp = new_temp;
                sort_temp_capacity = required_temp;
            } else {
                cudaGetLastError();
                use_radix = false;
            }
        }
        const auto index_temp_done = std::chrono::high_resolution_clock::now();
        if (use_radix) {
            size_t available_temp = sort_temp_capacity;
            CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
                sort_temp, available_temp, keys_in, keys_out,
                values_in, values_out, static_cast<int>(total_count),
                static_cast<int>(candidates.size()),
                segment_offsets, segment_offsets + 1,
                0, source_bits));
            if (profile_index) CUDA_CHECK(cudaEventRecord(index_events[2]));
            k_scatter_delta_source_segments<<<
                dim3(static_cast<unsigned int>(candidates.size()),
                     index_ctas_per_segment), 256>>>(
                static_cast<const delta_index_segment_t*>(segment_storage),
                values_out);
            CUDA_CHECK(cudaGetLastError());
            if (profile_index) CUDA_CHECK(cudaEventRecord(index_events[3]));
            indexed_edges = total_count;
        }
        if (profile_index) {
            const auto index_sort_issued = std::chrono::high_resolution_clock::now();
            auto stage_ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::cout << "[GPU delta index host stages] alloc="
                      << stage_ms(start, index_alloc_done)
                      << "ms pack_issue="
                      << stage_ms(index_alloc_done, index_pack_issued)
                      << "ms temp="
                      << stage_ms(index_pack_issued, index_temp_done)
                      << "ms sort_issue="
                      << stage_ms(index_temp_done, index_sort_issued)
                      << "ms\n";
        }
    }
    if (!use_radix) {
        // Low-memory fallback retains the previous implementation and graph
        // semantics; it is expected to be used only when scratch allocation
        // cannot be satisfied.
        for (gpu_hash_t* hash : candidates) {
            auto first = thrust::device_pointer_cast(hash->dense_indices);
            thrust::sort(thrust::device, first, first + hash->count,
                         dense_slot_source_less{hash->slots});
            indexed_edges += hash->count - std::min<uint64_t>(
                hash->dense_sorted_count, hash->count);
        }
    }
    if (snapshot && !small_source_index) {
        for (size_t i = 0; i < candidates.size(); ++i)
            k_mark_delta_sorted<<<1, 1>>>(
                candidate_originals[i], candidates[i]->count);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (profile_index && use_radix) {
        float pack_ms = 0, sort_ms = 0, scatter_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&pack_ms, index_events[0], index_events[1]));
        CUDA_CHECK(cudaEventElapsedTime(&sort_ms, index_events[1], index_events[2]));
        CUDA_CHECK(cudaEventElapsedTime(&scatter_ms, index_events[2], index_events[3]));
        std::cout << "[GPU delta index stages] pack=" << pack_ms
                  << "ms sort=" << sort_ms
                  << "ms scatter=" << scatter_ms << "ms\n";
    }
    if (profile_index)
        for (cudaEvent_t event : index_events) CUDA_CHECK(cudaEventDestroy(event));
    for (gpu_hash_t* hash : candidates) {
        hash->dense_sorted_count = hash->count;
        hash->dense_sorted = 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - start).count();
    std::cout << "[GPU delta index] buffers=" << candidates.size()
              << " edges=" << indexed_edges << " time=" << ms << "ms\n";
    return ms;
}

__device__ __forceinline__ void dev_mark_merge_candidate(uint32_t bid,
                                                         uint32_t* marked,
                                                         uint32_t* candidates,
                                                         uint32_t* count,
                                                         uint32_t epoch) {
    if (atomicExch(&marked[bid], epoch) != epoch) {
        uint32_t pos = atomicAdd(count, 1u);
        candidates[pos] = bid;
    }
}

__device__ __forceinline__ void dev_spin_lock(int* lock) {
    while (atomicCAS(lock, 0, 1) != 0) {
        // busy wait
    }
    __threadfence();
}

__device__ __forceinline__ void dev_spin_unlock(int* lock) {
    __threadfence();
    atomicExch(lock, 0);
}

// =====================================================================
// device: 哈希插入。严格模式会在 hash buffers 中更新已有边；fast append
// 模式默认输入是新增边，只找空槽插入，避免无意义的增量区查重。
// =====================================================================
__device__ bool dev_insert_into_hash(gpu_block_t* b,
                                     gpu_hash_t* target,
                                     uint_t src, uint_t dest, uint32_t weight,
                                     bool* out_inserted_new,
                                     uint32_t* out_slot_idx,
                                     bool defer_sorted_mark = false)
{
    *out_inserted_new = false;
    *out_slot_idx = 0;
    if (!b || !target || target->capacity == 0) return false;

    // 1) 在已分配的 dests 区先看能否更新已有边（对应 CPU 端的循环）
    gpu_vertex_t* vnode = reinterpret_cast<gpu_vertex_t*>(0); // placeholder, replaced by caller
    // 我们没法在 device 内部访问全局 nodes 指针——故由 caller 在调 dev_insert_into_hash 之前
    // 完成 dests 区域的查找。为简化，这里只处理 hash buffer 部分。

#ifndef ORION_GPU_FAST_APPEND
    auto try_update = [&] (gpu_hash_t* h) -> bool {
        if (!h || h->capacity == 0) return false;
        uint64_t cap = h->capacity;
        uint64_t pos = dev_hash_key(src, dest, cap);
        for (uint64_t i = 0; i < cap; ++i) {
            uint64_t idx = (pos + i) & (cap - 1);
            uint_t cur = h->slots[idx].dest;
            __threadfence();
            if (cur == EMPTY_KEY) break;
            if (cur == RESERVED_KEY) continue;
            if (cur == dest && h->slots[idx].src == src) {
                if (h->weights) h->weights[idx] = weight;
                return true;
            }
        }
        return false;
    };

    // 2) 其他已满的 buffer 中尝试更新（这些 buffer 在本次 kernel 内只读、不会被写，
    //    所以逐字段读取是安全的；用于跨 buffer 查重，避免同一条边落进不同 buffer）
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (!h || h == target) continue;
        if (try_update(h)) return true;
    }
#endif

    // 3) 在 target 中“查重或插入”。
#if !defined(ORION_USE_ULL_UINT_T) && !defined(FORCE_TWO_PHASE)
    // ---- 无锁、无中间态实现（uint_t=32bit）----------------------------------
    // 把 (src,dest) 打包进一个对齐的 64 位字，用“单次 atomicCAS”整体抢占整个 key。
    // 关键：key 是一次写入完成的，不存在 RESERVED 半成品态。于是当两个线程并发插入
    // 同一条边时，抢占失败的线程能立刻从 CAS 返回值判定“该槽已是我的 key”，从而只
    // 更新权重、绝不再插一条 —— 不需要 warp 内自旋等待，在 Pascal(sm_60) 上也无死锁。
    // 只在 EMPTY 槽抢占；TOMBSTONE 槽留给 merge 回收（避免“同一 key 已存在于墓碑之后
    // 却又在墓碑处重复插入”的问题）。线性探测序列对同一 key 是确定的，已存在的同一条
    // 边必定在遇到首个 EMPTY 之前被扫到，故不会重复。
    {
        uint64_t cap = target->capacity;
        uint64_t pos = dev_hash_key(src, dest, cap);
        const unsigned long long mykey =
            ((unsigned long long)src << 32) | (unsigned long long)dest;
        for (uint64_t i = 0; i < cap; ++i) {
            uint64_t idx = (pos + i) & (cap - 1);
            unsigned long long* kptr =
                reinterpret_cast<unsigned long long*>(&target->slots[idx].dest);
            // 对齐的 64 位 volatile 读：单条 ld.u64，读到的是“完整旧 key 或完整新 key”，
            // 不会与并发 atomicCAS 撕裂，也不会读到 L1 陈旧值。
            unsigned long long cur =
                *reinterpret_cast<volatile unsigned long long*>(kptr);
            uint_t cur_dest = (uint_t)(cur & 0xFFFFFFFFull);

#ifndef ORION_GPU_FAST_APPEND
            // 已经是同一条边 -> 只更新权重
            if (cur_dest == dest && (uint_t)(cur >> 32) == src) {
                if (target->weights) target->weights[idx] = weight;
                return true;
            }
#endif
            // 只在空槽抢占
            if (cur_dest == EMPTY_KEY) {
                unsigned long long prev = atomicCAS(kptr, cur, mykey);
                if (prev == cur) {                 // 抢占成功
                    if (target->weights) target->weights[idx] = weight;
                    __threadfence();
                    if (!defer_sorted_mark)
                        atomicExch(&target->dense_sorted, 0);
                    *out_slot_idx = static_cast<uint32_t>(idx);
                    *out_inserted_new = true;
                    return true;
                }
#ifndef ORION_GPU_FAST_APPEND
                // 抢占失败：prev 是别的线程“一次写入完成”的完整 key
                if ((uint_t)(prev & 0xFFFFFFFFull) == dest &&
                    (uint_t)(prev >> 32) == src) {
                    if (target->weights) target->weights[idx] = weight;
                    return true;
                }
#endif
                // 被别的 key 占了 -> 继续线性探测
            }
            // 其它情况(被占/墓碑) -> 继续探测
        }
        return false;
    }
#else
    // ---- uint_t=64bit：无法用单次 64 位 CAS 打包 (src,dest)（需要 128 位 CAS，
    //      sm_60 不支持），保留两阶段实现。该路径依赖“同一批次内 (src,dest) 唯一”的
    //      上游去重前提（见 update_generator 的批内 std::unique + 全局 seen 去重）。----
#ifndef ORION_GPU_FAST_APPEND
    if (try_update(target)) return true;
#endif
    {
        uint64_t cap = target->capacity;
        uint64_t pos = dev_hash_key(src, dest, cap);
        for (uint64_t i = 0; i < cap; ++i) {
            uint64_t idx = (pos + i) & (cap - 1);
            uint_t cur = target->slots[idx].dest;
            if (cur == RESERVED_KEY) continue;
#ifndef ORION_GPU_FAST_APPEND
            if (cur == dest && target->slots[idx].src == src) {
                if (target->weights) target->weights[idx] = weight;
                return true;
            }
#endif
            if (cur == EMPTY_KEY) {
                uint_t expected = cur;
                uint_t prev = atomicCAS(&target->slots[idx].dest,
                                        expected, RESERVED_KEY);
                if (prev == expected) {
                    target->slots[idx].src    = src;
                    if (target->weights) target->weights[idx] = weight;
                    __threadfence();
                    atomicExch(&target->slots[idx].dest, dest);
                    if (!defer_sorted_mark)
                        atomicExch(&target->dense_sorted, 0);
                    *out_slot_idx = static_cast<uint32_t>(idx);
                    *out_inserted_new = true;
                    return true;
                }
#ifndef ORION_GPU_FAST_APPEND
                uint_t newcur = target->slots[idx].dest;
                if (newcur == dest && target->slots[idx].src == src) {
                    if (target->weights) target->weights[idx] = weight;
                    return true;
                }
#endif
            }
        }
        return false;
    }
#endif
}

// =====================================================================
// device: hash 删除
// =====================================================================
__device__ bool dev_remove_from_hash(gpu_block_t* b, uint_t src, uint_t dest) {
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (!h || h->capacity == 0) continue;
        uint64_t cap = h->capacity;
        uint64_t pos = dev_hash_key(src, dest, cap);
        for (uint64_t i = 0; i < cap; ++i) {
            uint64_t idx = (pos + i) & (cap - 1);
            uint_t cur = h->slots[idx].dest;
            if (cur == EMPTY_KEY) break;
            if (cur == dest && h->slots[idx].src == src) {
                if (atomicCAS(&h->slots[idx].dest, dest, TOMBSTONE) == dest) {
                    return true;
                }
            }
        }
    }
    return false;
}

__device__ bool dev_remove_from_dests(gpu_block_t* b,
                                      const gpu_vertex_t* nodes,
                                      uint_t n, uint_t src,
                                      gpu_vertex_t& vnode, uint_t dest) {
    const uint64_t end = gpu_base_end(nodes, n, src, b);
    for (uint64_t i = vnode.offset_this; i < end; ++i) {
        if (b->dests[i] == dest) {
            if (atomicCAS(&b->dests[i], dest, TOMBSTONE) == dest) {
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ uint64_t dev_find_sorted_base_edge(
    const uint_t* dests, uint64_t begin, uint64_t end, uint_t dest)
{
    if (end - begin <= 8) {
        for (uint64_t i = begin; i < end; ++i) {
            const uint_t value = dests[i];
            if (value >= dest) return value == dest ? i : end;
        }
        return end;
    }
    uint64_t lo = begin, hi = end;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (dests[mid] < dest) lo = mid + 1;
        else hi = mid;
    }
    return lo < end && dests[lo] == dest ? lo : end;
}

// =====================================================================
// kernel: 插入边批量
// 每个线程处理一条边，使用 block 自旋锁来串行 acquire_target_buffer
// =====================================================================
// d_done: per-edge completion flag (uint8_t, 0 = not yet inserted, 1 = done).
// Threads skip edges already marked done from a prior round, so only truly
// failed edges are retried — not the entire batch.
__device__ __forceinline__ void dev_classify_sorted_batch_direct(
    uint64_t tid,
    gpu_block_t** g_blocks,
    gpu_vertex_t* g_nodes,
    const int* g_is_hot,
    const uint_t* src,
    const uint_t* dest,
    const uint32_t* weight,
    uint64_t batch_size,
    uint_t n_vertices,
    const uint8_t* direct_blocks,
    uint8_t* done,
    uint8_t* inserted,
    unsigned long long* update_counters)
{
    if (tid >= batch_size) return;

    const uint_t s = src[tid];
    if (s >= n_vertices) {
        atomicAdd(&update_counters[2], 1ULL);
        return;
    }
    gpu_vertex_t& vnode = g_nodes[s];
    const uint32_t bid = vnode.blockID;
    gpu_block_t* b = g_blocks[bid];
    if (!g_is_hot[bid] || !b || !direct_blocks[bid]) return;

    const uint_t d = dest[tid];
    if (tid + 1 < batch_size &&
        src[tid + 1] == s && dest[tid + 1] == d) {
        atomicAdd(&update_counters[1], 1ULL);
        done[tid] = 1;
        return;
    }

    const uint64_t base_end =
        gpu_base_end(g_nodes, n_vertices, s, b);
    const uint64_t base_pos = dev_find_sorted_base_edge(
        b->dests, vnode.offset_this + 1, base_end, d);
    const uint32_t w = weight ? weight[tid] : 1u;
    if (base_pos < base_end) {
        if (b->weights) b->weights[base_pos] = w;
        atomicAdd(&update_counters[1], 1ULL);
        done[tid] = 1;
        return;
    }

    // A Direct Compact can absorb Base, historical Delta, and this batch in
    // one materialization. Check historical Delta here so accounting and the
    // final packed adjacency remain strictly duplicate-free.
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (!h || h->capacity == 0) continue;
        const uint64_t pos = dev_hash_key(s, d, h->capacity);
        for (uint64_t probe = 0; probe < h->capacity; ++probe) {
            const uint64_t slot_idx = (pos + probe) & (h->capacity - 1);
            const gpu_hash_slot_t slot = h->slots[slot_idx];
            if (slot.dest == EMPTY_KEY) break;
            if (slot.dest == d && slot.src == s) {
                if (h->weights) h->weights[slot_idx] = w;
                atomicAdd(&update_counters[1], 1ULL);
                done[tid] = 1;
                return;
            }
        }
    }

    inserted[tid] = 1;
    done[tid] = 1;
    const uint32_t active = __activemask();
    const uint32_t peers = __match_any_sync(active, s);
    const uint32_t leader = __ffs(peers) - 1;
    if ((threadIdx.x & 31u) != leader) return;
    const unsigned int group_count = __popc(peers);
#ifdef ORION_USE_ULL_UINT_T
    atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.degree),
              static_cast<unsigned long long>(group_count));
    atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.delta_degree),
              static_cast<unsigned long long>(group_count));
#else
    atomicAdd(reinterpret_cast<unsigned int*>(&vnode.degree), group_count);
    atomicAdd(reinterpret_cast<unsigned int*>(&vnode.delta_degree), group_count);
#endif
    atomicAdd(&update_counters[0],
              static_cast<unsigned long long>(group_count));
}

// Direct-merge classification and hash insertion can share one pass.
// The unfused specialization remains available for controlled comparison.
template <bool FuseDirect>
__global__ void k_insert_edge_batch(gpu_block_t** g_blocks,
                                    gpu_vertex_t* g_nodes,
                                    int* g_is_hot,
                                    uint_t* src, uint_t* dest, uint32_t* weight,
                                    uint64_t batch_size,
                                    uint_t n_vertices,
                                    uint8_t* d_done,
                                    uint8_t* d_inserted,
                                    int*     d_any_failed,
                                    uint32_t* d_merge_candidates,
                                    uint32_t* d_merge_candidate_count,
                                    uint32_t* d_merge_marked,
                                    uint32_t merge_epoch,
                                    unsigned long long* update_counters,
                                    const uint8_t* direct_blocks = nullptr)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;
    if (d_done[tid]) return;   // already committed in a prior round — skip

    uint_t s = src[tid];
    if (s >= n_vertices) {
        atomicAdd(&update_counters[2], 1ULL);
        d_done[tid] = 1;
        return;
    }

    gpu_vertex_t& vnode = g_nodes[s];
    uint32_t bid = vnode.blockID;
    if (FuseDirect && direct_blocks[bid]) {
        dev_classify_sorted_batch_direct(tid, g_blocks, g_nodes, g_is_hot,
            src, dest, weight, batch_size, n_vertices, direct_blocks,
            d_done, d_inserted, update_counters);
        return;
    }


    if (!g_is_hot[bid]) {
        atomicAdd(&update_counters[2], 1ULL);
        d_done[tid] = 1;
        return;
    }

    gpu_block_t* b = g_blocks[bid];
    if (!b) {
        atomicAdd(&update_counters[2], 1ULL);
        d_done[tid] = 1;
        return;
    }

    uint_t d  = dest[tid];
    uint32_t w = weight ? weight[tid] : 1u;

#ifndef ORION_GPU_FAST_APPEND
    // Initial and sorted-compacted base adjacency supports exact logarithmic
    // membership checks. Blocks made unsorted by deletion/legacy merge fall
    // back to the linear path.
    const uint64_t base_end = gpu_base_end(g_nodes, n_vertices, s, b);
    if (b->base_sorted) {
        const uint64_t pos = dev_find_sorted_base_edge(
            b->dests, vnode.offset_this + 1, base_end, d);
        if (pos < base_end) {
            if (b->weights) b->weights[pos] = w;
            atomicAdd(&update_counters[1], 1ULL);
            d_done[tid] = 1;
            return;
        }
    } else {
        for (uint64_t i = vnode.offset_this + 1; i < base_end; ++i) {
            if (b->dests[i] == d) {
                if (b->weights) b->weights[i] = w;
                atomicAdd(&update_counters[1], 1ULL);
                d_done[tid] = 1;
                return;
            }
        }
    }
#endif

    // 2) Lock-free buffer insert.
    //
    // b->num_buffers is read-only during kernel execution: the host only
    // modifies it between kernel launches, with cudaDeviceSynchronize() in
    // between, so no lock is needed to read it.  The spin lock was removed
    // because it caused intra-warp deadlock on Volta (ITS): dev_spin_unlock's
    // __threadfence() stalls waiting for the warp's in-flight atomicCAS calls
    // from spinning threads to drain, but those threads keep issuing new CAS
    // calls — permanent stall.
    if (b->num_buffers == 0) {
        // no buffer yet — host will allocate one; signal failure
        atomicExch(d_any_failed, 1);
        return;
    }
    gpu_hash_t* target = b->buffers[b->num_buffers - 1];
    // A second buffer is provisioned before a predicted rollover. Always
    // insert into it: many concurrent threads can otherwise select the old
    // near-full buffer before its count is updated and fill every slot.
    // dev_insert_into_hash still searches older buffers for duplicates.
    // Use __ldcg (L2-level load) to bypass L1 cache.  atomicAdd writes to L2
    // only; a plain load may return a stale L1-cached count.
    if (__ldcg(&target->count) >= usable_hash_slots(target->capacity)) {
        // Buffer is full before this edge even tries — signal for merge+retry.
        // Do NOT mark d_done: this edge still needs to be inserted.
        atomicExch(&b->need_merge, 1);
        dev_mark_merge_candidate(bid, d_merge_marked,
                                 d_merge_candidates, d_merge_candidate_count,
                                 merge_epoch);
        atomicExch(d_any_failed, 1);
        return;
    }

    bool inserted_new = false;
    uint32_t inserted_slot = 0;
    const bool committed = dev_insert_into_hash(
        b, target, s, d, w, &inserted_new, &inserted_slot, true);

    // Updates arrive sorted by source. Reserve dense-log positions once per
    // warp/hash-buffer group so successful adjacent inserts remain contiguous
    // and target->count does not receive one atomic operation per edge.
    const uint32_t active = __activemask();
    const uint32_t new_mask =
        __ballot_sync(active, committed && inserted_new);
    if (committed && inserted_new) {
        const unsigned long long target_key =
            reinterpret_cast<unsigned long long>(target);
        const uint32_t peers = __match_any_sync(new_mask, target_key);
        const uint32_t lane = threadIdx.x & 31u;
        const int leader = __ffs(peers) - 1;
        const uint32_t lower_mask =
            lane == 0 ? 0u : ((1u << lane) - 1u);
        const uint32_t rank = __popc(peers & lower_mask);
        unsigned long long dense_base = 0;
        if ((int)lane == leader) {
            dense_base = atomicAdd(
                &target->count, (unsigned long long)__popc(peers));
            atomicExch(&target->dense_sorted, 0);
        }
        dense_base = __shfl_sync(peers, dense_base, leader);
        target->dense_indices[dense_base + rank] = inserted_slot;
        d_inserted[tid] = 1;

        // The update stream is source-sorted. Combine degree increments for
        // new edges from the same source, and count all new edges in this warp
        // with a single global counter update.
        const uint32_t source_peers = __match_any_sync(new_mask, s);
        if (lane == static_cast<uint32_t>(__ffs(source_peers) - 1)) {
#ifdef ORION_USE_ULL_UINT_T
            atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.degree),
                      static_cast<unsigned long long>(__popc(source_peers)));
            atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.delta_degree),
                      static_cast<unsigned long long>(__popc(source_peers)));
#else
            atomicAdd(reinterpret_cast<unsigned int*>(&vnode.degree),
                      static_cast<unsigned int>(__popc(source_peers)));
            atomicAdd(reinterpret_cast<unsigned int*>(&vnode.delta_degree),
                      static_cast<unsigned int>(__popc(source_peers)));
#endif
        }
        if (lane == static_cast<uint32_t>(__ffs(new_mask) - 1))
            atomicAdd(&update_counters[0],
                      static_cast<unsigned long long>(__popc(new_mask)));
    }

    if (committed) {
        d_done[tid] = 1;   // success — this edge is committed
        if (!inserted_new) {
            atomicAdd(&update_counters[1], 1ULL);
        }
        // Buffer may now be full after this insertion — trigger merge for the
        // NEXT batch, but this edge itself is already done (no retry needed).
        if (__ldcg(&target->count) >= usable_hash_slots(target->capacity)) {
            atomicExch(&b->need_merge, 1);
            dev_mark_merge_candidate(bid, d_merge_marked,
                                     d_merge_candidates, d_merge_candidate_count,
                                     merge_epoch);
        }
        return;
    }
    // Transient CAS race: another thread grabbed the last slot first.
    // Leave d_done[tid] = 0 so this edge is retried next round.
    atomicExch(&b->need_merge, 1);
    dev_mark_merge_candidate(bid, d_merge_marked,
                             d_merge_candidates, d_merge_candidate_count,
                             merge_epoch);
    atomicExch(d_any_failed, 1);
}

// Tiny batches retain the strict per-edge preflight and scalar counter
// from the plotted baseline. Keep the medium-batch kernel unchanged below.
__global__ void k_insert_tiny_strict(
    gpu_block_t** g_blocks,
    gpu_vertex_t* g_nodes,
    const int* g_is_hot,
    const uint_t* src,
    const uint_t* dest,
    const uint32_t* weight,
    uint64_t batch_size,
    uint_t n_vertices,
    uint8_t* done,
    uint8_t* inserted,
    unsigned long long* counters,
    unsigned long long* mapped_result,
    const unsigned int* block_counts, uint32_t /*block_count*/)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    __shared__ unsigned int local_counts[3];
    if (threadIdx.x < 3) local_counts[threadIdx.x] = 0;
    __syncthreads();
    for (uint64_t tid =
             (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         tid < batch_size;
         tid += (uint64_t)gridDim.x * blockDim.x) {
        const uint_t s = src[tid];
        if (s >= n_vertices) continue;
        const uint32_t bid = g_nodes[s].blockID;
        gpu_block_t* b = g_blocks[bid];
        if (!g_is_hot[bid] || !b) continue;
        if (b->num_buffers == 0 || (block_counts && b->num_buffers != 1)) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
            continue;
        }
        gpu_hash_t* target = b->buffers[b->num_buffers - 1];
        const uint64_t incoming = block_counts
            ? block_counts[bid] : batch_size;
        if (!target) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
        } else if (target->count >= usable_hash_slots(target->capacity)) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
        } else if (incoming >=
                   usable_hash_slots(target->capacity) - target->count) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
        }
    }
    grid.sync();
    if (counters[3] != 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            mapped_result[0] = 0;
            mapped_result[1] = 0;
            mapped_result[2] = 0;
            mapped_result[3] = 2;
            __threadfence_system();
            mapped_result[4] = 1;
        }
        return;
    }

    for (uint64_t tid =
             (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         tid < batch_size;
         tid += (uint64_t)gridDim.x * blockDim.x) {
        done[tid] = 0;
        inserted[tid] = 0;
        const uint_t s = src[tid];
        if (s >= n_vertices) {
            atomicAdd(&local_counts[2], 1u);
            done[tid] = 1;
            continue;
        }
        gpu_vertex_t& vnode = g_nodes[s];
        const uint32_t bid = vnode.blockID;
        gpu_block_t* b = g_blocks[bid];
        if (!g_is_hot[bid] || !b) {
            atomicAdd(&local_counts[2], 1u);
            done[tid] = 1;
            continue;
        }

        const uint_t d = dest[tid];
        const uint32_t w = weight ? weight[tid] : 1u;
#ifndef ORION_GPU_FAST_APPEND
        bool base_match = false;
        uint64_t base_pos = 0;
        const uint64_t base_end =
            gpu_base_end(g_nodes, n_vertices, s, b);
        if (b->base_sorted) {
            base_pos = dev_find_sorted_base_edge(
                b->dests, vnode.offset_this + 1, base_end, d);
            base_match = base_pos < base_end;
        } else {
            for (uint64_t i = vnode.offset_this + 1;
                 i < base_end; ++i) {
                if (b->dests[i] == d) {
                    base_pos = i;
                    base_match = true;
                    break;
                }
            }
        }
        if (base_match) {
            if (b->weights) b->weights[base_pos] = w;
            atomicAdd(&local_counts[1], 1u);
            done[tid] = 1;
            continue;
        }
#endif

        if (b->num_buffers == 0) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
            continue;
        }
        gpu_hash_t* target = b->buffers[b->num_buffers - 1];
        bool inserted_new = false;
        uint32_t inserted_slot = 0;
        const bool committed = dev_insert_into_hash(
            b, target, s, d, w, &inserted_new, &inserted_slot);
        if (!committed) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
            continue;
        }

        done[tid] = 1;
        if (inserted_new) {
            const unsigned long long dense =
                atomicAdd(&target->count, 1ULL);
            target->dense_indices[dense] = inserted_slot;
            inserted[tid] = 1;
            atomicAdd(&local_counts[0], 1u);
#ifdef ORION_USE_ULL_UINT_T
            atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.degree),
                      1ULL);
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&vnode.delta_degree),
                1ULL);
#else
            atomicAdd(reinterpret_cast<unsigned int*>(&vnode.degree), 1u);
            atomicAdd(reinterpret_cast<unsigned int*>(&vnode.delta_degree),
                      1u);
#endif
        } else {
            atomicAdd(&local_counts[1], 1u);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&counters[0],
                  static_cast<unsigned long long>(local_counts[0]));
        atomicAdd(&counters[1],
                  static_cast<unsigned long long>(local_counts[1]));
        atomicAdd(&counters[2],
                  static_cast<unsigned long long>(local_counts[2]));
        __threadfence();
        const unsigned long long completed =
            atomicAdd(&counters[4], 1ULL);
        if (completed + 1 == gridDim.x) {
            mapped_result[0] = counters[0];
            mapped_result[1] = counters[1];
            mapped_result[2] = counters[2];
            mapped_result[3] = counters[3];
            __threadfence_system();
            mapped_result[4] = 1;
        }
    }
}

// Strict large-batch path for input sorted by (src, dest). Only the final
// occurrence of a batch-local duplicate performs the base lookup, so the
// compact stage receives one dense-log item per genuinely new edge.
__global__ void k_insert_small_strict(
    gpu_block_t** g_blocks,
    gpu_vertex_t* g_nodes,
    const int* g_is_hot,
    const uint_t* src,
    const uint_t* dest,
    const uint32_t* weight,
    uint64_t batch_size,
    uint_t n_vertices,
    uint8_t* done,
    uint8_t* inserted,
    unsigned long long* counters,
    unsigned long long* mapped_result,
    const unsigned int* block_counts, uint32_t block_count)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    __shared__ unsigned int local_counts[3];
    if (threadIdx.x < 3) local_counts[threadIdx.x] = 0;
    __syncthreads();
    for (uint32_t bid=blockIdx.x*blockDim.x+threadIdx.x;
         bid<block_count; bid+=gridDim.x*blockDim.x) {
        if (!block_counts || !block_counts[bid]) continue;
        gpu_block_t* b=g_blocks[bid];
        if (!g_is_hot[bid] || !b) continue;
        if (b->num_buffers == 0 || (block_counts && b->num_buffers != 1)) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
            continue;
        }
        gpu_hash_t* target = b->buffers[b->num_buffers - 1];
        const uint64_t incoming = block_counts[bid];
        if (!target) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
        } else if (target->count >= usable_hash_slots(target->capacity)) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
        } else if (incoming >=
                   usable_hash_slots(target->capacity) - target->count) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
        }
    }
    grid.sync();
    if (counters[3] != 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            mapped_result[0] = 0;
            mapped_result[1] = 0;
            mapped_result[2] = 0;
            mapped_result[3] = 2;
            __threadfence_system();
            mapped_result[4] = 1;
        }
        return;
    }

    for (uint64_t tid =
             (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         tid < batch_size;
         tid += (uint64_t)gridDim.x * blockDim.x) {
        done[tid] = 0;
        inserted[tid] = 0;
        const uint_t s = src[tid];
        if (s >= n_vertices) {
            atomicAdd(&local_counts[2], 1u);
            done[tid] = 1;
            continue;
        }
        gpu_vertex_t& vnode = g_nodes[s];
        const uint32_t bid = vnode.blockID;
        gpu_block_t* b = g_blocks[bid];
        if (!g_is_hot[bid] || !b) {
            atomicAdd(&local_counts[2], 1u);
            done[tid] = 1;
            continue;
        }

        const uint_t d = dest[tid];
        const uint32_t w = weight ? weight[tid] : 1u;
#ifndef ORION_GPU_FAST_APPEND
        bool base_match = false;
        uint64_t base_pos = 0;
        const uint64_t base_end =
            gpu_base_end(g_nodes, n_vertices, s, b);
        if (b->base_sorted) {
            base_pos = dev_find_sorted_base_edge(
                b->dests, vnode.offset_this + 1, base_end, d);
            base_match = base_pos < base_end;
        } else {
            for (uint64_t i = vnode.offset_this + 1;
                 i < base_end; ++i) {
                if (b->dests[i] == d) {
                    base_pos = i;
                    base_match = true;
                    break;
                }
            }
        }
        if (base_match) {
            if (b->weights) b->weights[base_pos] = w;
            atomicAdd(&local_counts[1], 1u);
            done[tid] = 1;
            continue;
        }
#endif

        if (b->num_buffers == 0) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
            continue;
        }
        gpu_hash_t* target = b->buffers[b->num_buffers - 1];
        bool inserted_new = false;
        uint32_t inserted_slot = 0;
        const bool committed = dev_insert_into_hash(
            b, target, s, d, w, &inserted_new, &inserted_slot);
        if (!committed) {
            atomicExch(reinterpret_cast<int*>(&counters[3]), 1);
            continue;
        }

        done[tid] = 1;
        if (inserted_new) {
            // Reserve one dense-log interval per warp/target group.
            const unsigned int active=__activemask();
            const unsigned int peers=__match_any_sync(active,
                reinterpret_cast<unsigned long long>(target));
            const int lane=threadIdx.x&31, leader=__ffs(peers)-1;
            unsigned long long base=0;
            if(lane==leader) base=atomicAdd(&target->count,
                static_cast<unsigned long long>(__popc(peers)));
            base=__shfl_sync(peers,base,leader);
            const unsigned long long dense=base+__popc(peers & ((1u<<lane)-1));
            target->dense_indices[dense] = inserted_slot;
            inserted[tid] = 1;
            atomicAdd(&local_counts[0], 1u);
#ifdef ORION_USE_ULL_UINT_T
            atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.degree),
                      1ULL);
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&vnode.delta_degree),
                1ULL);
#else
            atomicAdd(reinterpret_cast<unsigned int*>(&vnode.degree), 1u);
            atomicAdd(reinterpret_cast<unsigned int*>(&vnode.delta_degree),
                      1u);
#endif
        } else {
            atomicAdd(&local_counts[1], 1u);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&counters[0],
                  static_cast<unsigned long long>(local_counts[0]));
        atomicAdd(&counters[1],
                  static_cast<unsigned long long>(local_counts[1]));
        atomicAdd(&counters[2],
                  static_cast<unsigned long long>(local_counts[2]));
        __threadfence();
        const unsigned long long completed =
            atomicAdd(&counters[4], 1ULL);
        if (completed + 1 == gridDim.x) {
            mapped_result[0] = counters[0];
            mapped_result[1] = counters[1];
            mapped_result[2] = counters[2];
            mapped_result[3] = counters[3];
            __threadfence_system();
            mapped_result[4] = 1;
        }
    }
}

// Strict large-batch path for input sorted by (src, dest). Only the final
// occurrence of a batch-local duplicate performs the base lookup, so the
// compact stage receives one dense-log item per genuinely new edge.
__global__ void k_classify_sorted_batch_direct(
    gpu_block_t** g_blocks,
    gpu_vertex_t* g_nodes,
    const int* g_is_hot,
    const uint_t* src,
    const uint_t* dest,
    const uint32_t* weight,
    uint64_t batch_size,
    uint_t n_vertices,
    const uint8_t* direct_blocks,
    uint8_t* done,
    uint8_t* inserted,
    unsigned long long* update_counters)
{
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    dev_classify_sorted_batch_direct(tid, g_blocks, g_nodes, g_is_hot,
        src, dest, weight, batch_size, n_vertices, direct_blocks,
        done, inserted, update_counters);
}

__global__ void k_remove_edge_batch(gpu_block_t** g_blocks,
                                    gpu_vertex_t* g_nodes,
                                    int* g_is_hot,
                                    uint_t* src, uint_t* dest,
                                    uint64_t batch_size,
                                    uint_t n_vertices)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    uint_t s = src[tid];
    if (s >= n_vertices) return;

    gpu_vertex_t& vnode = g_nodes[s];
    uint32_t bid = vnode.blockID;
    if (!g_is_hot[bid]) return;

    gpu_block_t* b = g_blocks[bid];
    if (!b) return;

    uint_t d = dest[tid];

    if (dev_remove_from_hash(b, s, d)) {
#ifdef ORION_USE_ULL_UINT_T
        atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.degree), static_cast<unsigned long long>(-1LL));
        atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.delta_degree), static_cast<unsigned long long>(-1LL));
#else
        atomicAdd(reinterpret_cast<unsigned int*>(&vnode.degree), static_cast<unsigned int>(-1));
        atomicAdd(reinterpret_cast<unsigned int*>(&vnode.delta_degree), static_cast<unsigned int>(-1));
#endif
        return;
    }
    if (dev_remove_from_dests(b, g_nodes, n_vertices, s, vnode, d)) {
        // A tombstone inside the sorted range invalidates binary search until
        // the next compaction removes it.
        b->base_sorted = 0;
#ifdef ORION_USE_ULL_UINT_T
        atomicAdd(reinterpret_cast<unsigned long long*>(&vnode.degree), static_cast<unsigned long long>(-1LL));
#else
        atomicAdd(reinterpret_cast<unsigned int*>(&vnode.degree), static_cast<unsigned int>(-1));
#endif
        return;
    }
}

__global__ void k_count_update_blocks(gpu_vertex_t* g_nodes,
                                      int* g_is_hot,
                                      uint_t* src,
                                      uint64_t batch_size,
                                      uint_t n_vertices,
                                      unsigned int* block_counts)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    uint_t s = src[tid];
    if (s >= n_vertices) return;

    uint32_t bid = g_nodes[s].blockID;
    if (!g_is_hot[bid]) return;
    atomicAdd(&block_counts[bid], 1u);
}

__global__ void k_check_sorted_update_pairs(
    const uint_t* src,
    const uint_t* dest,
    uint64_t batch_size,
    int* unsorted)
{
    const uint64_t i =
        (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 || i >= batch_size) return;
    const uint_t prev_src = src[i - 1];
    const uint_t cur_src = src[i];
    if (prev_src > cur_src ||
        (prev_src == cur_src && dest[i - 1] > dest[i]))
        atomicExch(unsorted, 1);
}

__global__ void k_unpack_edge_pairs(const uint64_t* edge_pairs,
                                    uint_t* src,
                                    uint_t* dest,
                                    uint64_t edge_count)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= edge_count) return;
    const uint64_t packed = edge_pairs[tid];
    src[tid]  = (uint_t)packed;
    dest[tid] = (uint_t)(packed >> 32);
}

// =====================================================================
// gpu_orion 实现
// =====================================================================
gpu_orion::gpu_orion()
    : n(0), num_blocks(0), blocks(nullptr), nodes(nullptr),
      is_hot_block(nullptr),
      hash_buffer_size(256), initial_block_capacity(1024), store_weights(true),
      update_arena(nullptr), update_index_arena(nullptr),
      update_arena_cap(0), update_arena_used(0) {}

gpu_orion::gpu_orion(uint_t num_vertices, uint32_t num_blks,
                     uint64_t init_block_cap, uint64_t hash_buf_size,
                     bool store_edge_weights)
    : n(num_vertices),
      num_blocks(num_blks),
      hash_buffer_size(cache_aware_gpu_hash_capacity(
          hash_buf_size, store_edge_weights)),
      initial_block_capacity(init_block_cap),
      store_weights(store_edge_weights),
      host_hot_blocks(num_blks, 0),
      update_arena(nullptr),
      update_index_arena(nullptr),
      update_arena_cap(0),
      update_arena_used(0)
{
    // 顶点数组（device-only）：全零初始化等价于原 host 循环逐字段置 0。
    nodes = static_cast<gpu_vertex_t*>(
        global_gpu_pool().allocate_device_exact(n * sizeof(gpu_vertex_t)));
    CUDA_CHECK(cudaMemset(nodes, 0, n * sizeof(gpu_vertex_t)));

    // block 指针数组（managed）
    blocks = static_cast<gpu_block_t**>(
        global_gpu_pool().allocate(num_blocks * sizeof(gpu_block_t*)));
    for (uint32_t i = 0; i < num_blocks; ++i) blocks[i] = nullptr;

    // is_hot_block
    is_hot_block = static_cast<int*>(
        global_gpu_pool().allocate(num_blocks * sizeof(int)));
    for (uint32_t i = 0; i < num_blocks; ++i) is_hot_block[i] = 0;

    // Persistent retry-loop device buffers — allocated once, reused per batch.
    // One transfer reads both retry status and the merge-candidate count.
    CUDA_CHECK(cudaMalloc(&d_any_failed, sizeof(int) + sizeof(uint32_t)));
    d_merge_candidate_count = reinterpret_cast<uint32_t*>(d_any_failed + 1);
    CUDA_CHECK(cudaMalloc(&d_update_counters,
                          5 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_small_hash_snapshot,
                          num_blocks * sizeof(gpu_hash_snapshot_t)));
    CUDA_CHECK(cudaMallocHost(&h_small_hash_snapshot,
                              num_blocks * sizeof(gpu_hash_snapshot_t)));
    void* small_result_host = nullptr;
    CUDA_CHECK(cudaHostAlloc(
        &small_result_host, 5 * sizeof(unsigned long long),
        cudaHostAllocMapped | cudaHostAllocPortable));
    h_small_result =
        static_cast<volatile unsigned long long*>(small_result_host);
    CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void**>(&d_small_result),
        small_result_host, 0));
    for (int i = 0; i < 5; ++i) h_small_result[i] = 0;
    CUDA_CHECK(cudaMalloc(&d_block_counts_buf,
                          num_blocks * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_merge_candidates,
                          num_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_merge_marked,
                          num_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_direct_blocks,
                          num_blocks * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(d_merge_marked, 0,
                          num_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_direct_blocks, 0,
                          num_blocks * sizeof(uint8_t)));
    d_done_buf_cap = 1ull << 20;
    CUDA_CHECK(cudaMalloc(&d_done_buf, d_done_buf_cap * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_inserted_buf,
                          d_done_buf_cap * sizeof(uint8_t)));
    d_update_buf_cap = 1ull << 20;
    CUDA_CHECK(cudaMalloc(&d_update_src_buf, d_update_buf_cap * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_update_dst_buf, d_update_buf_cap * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_update_edge_pairs_buf,
                          d_update_buf_cap * 2ull * sizeof(uint64_t)));
    d_update_edge_pairs_cap = d_update_buf_cap;
}

    gpu_orion::~gpu_orion() {
    if (blocks) {
        for (uint32_t i = 0; i < num_blocks; ++i) {
            if (blocks[i]) free_block(blocks[i]);
        }
        global_gpu_pool().deallocate(blocks);
    }
    if (update_arena) cudaFree(update_arena);
    if (update_index_arena) cudaFree(update_index_arena);
    for (auto* arena : bulk_hash_slot_arenas) {
        global_gpu_pool().deallocate_device(arena);
    }
    for (auto* arena : bulk_hash_index_arenas) {
        global_gpu_pool().deallocate_device(arena);
    }
    if (nodes)        global_gpu_pool().deallocate_device(nodes);
    if (is_hot_block) global_gpu_pool().deallocate(is_hot_block);
    if (d_done_buf)   cudaFree(d_done_buf);
    if (d_inserted_buf) cudaFree(d_inserted_buf);
    if (d_any_failed) cudaFree(d_any_failed);
    if (d_update_counters) cudaFree(d_update_counters);
    if (d_small_hash_snapshot) cudaFree(d_small_hash_snapshot);
    if (h_small_hash_snapshot) cudaFreeHost(h_small_hash_snapshot);
    if (h_small_result)
        cudaFreeHost(const_cast<unsigned long long*>(h_small_result));
    if (d_block_counts_buf) cudaFree(d_block_counts_buf);
    if (d_merge_candidates) cudaFree(d_merge_candidates);
    if (d_merge_marked) cudaFree(d_merge_marked);
    if (d_direct_blocks) cudaFree(d_direct_blocks);
    if (d_update_src_buf) cudaFree(d_update_src_buf);
    if (d_update_dst_buf) cudaFree(d_update_dst_buf);
    if (d_update_edge_pairs_buf) cudaFree(d_update_edge_pairs_buf);
    if (compact_scan_temp) cudaFree(compact_scan_temp);
    if (compact_inserted_scan_temp) cudaFree(compact_inserted_scan_temp);
    if (compact_sort_temp) cudaFree(compact_sort_temp);
    if (delta_index_keys_in) cudaFree(delta_index_keys_in);
    if (delta_index_keys_out) cudaFree(delta_index_keys_out);
    if (delta_index_values_out) cudaFree(delta_index_values_out);
    if (delta_index_merge_out) cudaFree(delta_index_merge_out);
    if (delta_index_segment_offsets) cudaFree(delta_index_segment_offsets);
    if (delta_index_segments) cudaFree(delta_index_segments);
    if (delta_index_sort_temp) cudaFree(delta_index_sort_temp);
}

// device kernel: 初始化 hash buffer 的 slots（替换原 host 端 init 循环，
// 结果与 host 版完全一致：dest=EMPTY_KEY, src=0, weight=0），避免在 host
// 上写入 managed slots 数组导致页面回迁。
__global__ void k_init_hash_buffer(gpu_hash_slot_t* slots, uint64_t cap) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap) return;
    slots[i].dest   = EMPTY_KEY;
    slots[i].src    = 0;
}

__global__ void k_gather_vertices(const gpu_vertex_t* nodes,
                                  const uint_t* ids,
                                  gpu_vertex_t* out,
                                  uint64_t count) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = nodes[ids[i]];
}

__global__ void k_scatter_vertices(gpu_vertex_t* nodes,
                                   const uint_t* ids,
                                   const gpu_vertex_t* in,
                                   uint64_t count) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) nodes[ids[i]] = in[i];
}

std::vector<uint64_t> gpu_orion::update_arena_bytes_per_block(
    const std::vector<uint32_t>& counts, bool weighted) {
    const uint64_t capacity = cache_aware_gpu_hash_capacity(0, weighted);
    std::vector<uint64_t> bytes(counts.size(), 0);
    for (size_t bid = 0; bid < counts.size(); ++bid)
        bytes[bid] = orion_update_memory::hash_arena_bytes(
            counts[bid], capacity,
            sizeof(gpu_hash_slot_t) + sizeof(uint32_t));
    return bytes;
}

uint64_t gpu_orion::first_update_arena_bytes(
    const std::vector<uint32_t>& counts, bool weighted) {
    uint64_t bytes = 0;
    for (uint64_t block_bytes : update_arena_bytes_per_block(counts, weighted))
        bytes += block_bytes;
    return bytes;
}

void gpu_orion::reserve_update_arena_from_free_memory() {
    if (update_arena) return;
    if (const char* disabled = std::getenv("ORION_DISABLE_UPDATE_ARENA")) {
        if (std::strcmp(disabled, "0") != 0) {
            std::cout << "[GPU update arena] disabled for query-only run\n";
            return;
        }
    }

    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    // Keep enough genuinely free VRAM for BFS scratch and dynamic CPU->GPU
    // block promotion. The arena cannot be partially returned to CUDA.
    size_t reserve_bytes = 2048ull << 20;
    if (const char* env = std::getenv("ORION_UPDATE_ARENA_RESERVE_MB")) {
        reserve_bytes = (size_t)std::strtoull(env, nullptr, 10) << 20;
    }

    size_t arena_bytes = (free_mem > reserve_bytes) ? (free_mem - reserve_bytes) : 0;
    // Match the default update-arena target used by the GPU budget planner.
    // Without a cap this arena consumes nearly all free VRAM, leaving large
    // update batches unable to allocate their input and compaction buffers.
    // Continuous updates commonly touch blocks that were not present in the
    // first batch. 512 MB is exhausted by the first LJ batch, turning later
    // buffer creation into many small device allocations and triggering
    // residency migration. Keep a larger reusable arena by default.
    size_t requested_mb = 1024;
    if (const char* env = std::getenv("ORION_UPDATE_ARENA_MB")) {
        requested_mb = (size_t)std::strtoull(env, nullptr, 10);
    }
    if (requested_mb > 0) {
        const size_t requested_bytes = requested_mb << 20;
        if (arena_bytes < requested_bytes)
            throw std::runtime_error(
                "GPU update arena reservation does not fit; reduce Base "
                "residency before graph transfer");
        arena_bytes = requested_bytes;
    }

    const size_t bytes_per_entry =
        sizeof(gpu_hash_slot_t) + sizeof(uint32_t);
    uint64_t arena_cap = arena_bytes / bytes_per_entry;
    arena_bytes = arena_cap * bytes_per_entry;
    if (arena_cap == 0) {
        std::cout << "[GPU update arena] skipped: free="
                  << free_mem / (1024.0 * 1024.0)
                  << " MB reserve=" << reserve_bytes / (1024.0 * 1024.0)
                  << " MB\n";
        throw std::runtime_error("GPU update arena has no reserved capacity");
    }

    const size_t slot_bytes = arena_cap * sizeof(gpu_hash_slot_t);
    const size_t index_bytes = arena_cap * sizeof(uint32_t);
    cudaError_t err = cudaMalloc(&update_arena, slot_bytes);
    if (err != cudaSuccess) {
        std::cout << "[GPU update arena] cudaMalloc failed for "
                  << arena_bytes / (1024.0 * 1024.0)
                  << " MB: " << cudaGetErrorString(err) << "\n";
        update_arena = nullptr;
        update_arena_cap = 0;
        update_arena_used = 0;
        throw std::runtime_error("GPU update arena slot allocation failed");
    }
    err = cudaMalloc(&update_index_arena, index_bytes);
    if (err != cudaSuccess) {
        cudaFree(update_arena);
        update_arena = nullptr;
        update_index_arena = nullptr;
        update_arena_cap = 0;
        update_arena_used = 0;
        std::cout << "[GPU update arena] dense-index allocation failed: "
                  << cudaGetErrorString(err) << "\n";
        throw std::runtime_error("GPU update arena index allocation failed");
    }

    update_arena_cap = arena_cap;
    update_arena_used = 0;

    int threads = 256;
    int grid = (int)((update_arena_cap + threads - 1) / threads);
    k_init_hash_buffer<<<grid, threads>>>(update_arena, update_arena_cap);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();

    std::cout << "[GPU update arena] reserved and initialized "
              << arena_bytes / (1024.0 * 1024.0)
              << " MB (" << update_arena_cap << " slots)\n";
}

gpu_hash_slot_t* gpu_orion::acquire_update_slice(
    uint64_t cap, bool* needs_init, uint32_t** dense_indices) {
    if (needs_init) *needs_init = false;
    if (dense_indices) *dense_indices = nullptr;

    auto it = update_free_slices.find(cap);
    if (it != update_free_slices.end() && !it->second.empty()) {
        update_slice_t slice = it->second.back();
        it->second.pop_back();
        if (needs_init) *needs_init = true;  // recycled slice contains old keys
        if (dense_indices) *dense_indices = slice.dense_indices;
        return slice.slots;
    }

    if (update_arena && update_arena_used + cap <= update_arena_cap) {
        gpu_hash_slot_t* p = update_arena + update_arena_used;
        if (dense_indices)
            *dense_indices = update_index_arena + update_arena_used;
        update_arena_used += cap;
        return p;  // arena was initialized up front
    }

    gpu_hash_slot_t* arena = static_cast<gpu_hash_slot_t*>(
        global_gpu_pool().allocate_device(cap * sizeof(gpu_hash_slot_t)));
    bulk_hash_slot_arenas.push_back(arena);
    uint32_t* indices = static_cast<uint32_t*>(
        global_gpu_pool().allocate_device(cap * sizeof(uint32_t)));
    bulk_hash_index_arenas.push_back(indices);
    if (dense_indices) *dense_indices = indices;
    if (needs_init) *needs_init = true;
    std::cout << "[GPU update arena] exhausted; fallback allocate "
              << (cap * sizeof(gpu_hash_slot_t)) / (1024.0 * 1024.0)
              << " MB\n";
    return arena;
}

void gpu_orion::release_update_slice(gpu_hash_slot_t* slots,
                                     uint32_t* dense_indices,
                                     uint64_t cap) {
    if (!slots || cap == 0) return;
    update_free_slices[cap].push_back({slots, dense_indices});
}

// ---------------- 内存辅助 ----------------
gpu_hash_t* gpu_orion::allocate_hash_buffer(uint64_t cap) {
    gpu_hash_t* h = static_cast<gpu_hash_t*>(
        global_gpu_pool().allocate(sizeof(gpu_hash_t)));
    h->capacity = cap;
    h->count    = 0;
    h->dense_sorted_count = 0;
    h->dense_sorted = 1;
    h->owns_slots = 1;
    h->slots = static_cast<gpu_hash_slot_t*>(
        global_gpu_pool().allocate_device(cap * sizeof(gpu_hash_slot_t)));
    h->weights = store_weights
        ? static_cast<uint32_t*>(
              global_gpu_pool().allocate_device(cap * sizeof(uint32_t)))
        : nullptr;
    h->dense_indices = static_cast<uint32_t*>(
        global_gpu_pool().allocate_device(cap * sizeof(uint32_t)));
    // slots 为 device-only，初始化在 GPU 上完成；同步以保证返回后调用方看到
    // 的是初始化后的内容，语义与原 host 循环一致。
    if (cap > 0) {
        int threads = 256;
        int grid = (int)((cap + threads - 1) / threads);
        k_init_hash_buffer<<<grid, threads>>>(h->slots, cap);
        CUDA_CHECK(cudaGetLastError());
    }
    return h;
}

void gpu_orion::free_hash_buffer(gpu_hash_t* h) {
    if (!h) return;
    if (h->weights) global_gpu_pool().deallocate_device(h->weights);
    if (h->slots) {
        if (h->owns_slots) {
            global_gpu_pool().deallocate_device(h->slots);
            global_gpu_pool().deallocate_device(h->dense_indices);
        } else {
            release_update_slice(h->slots, h->dense_indices, h->capacity);
        }
    }
    global_gpu_pool().deallocate(h);
}

// 复用 merge 的初始化 kernel（dest=TOMBSTONE, weight=0）做 device 端 block 存储初始化。
__global__ void k_merge_init(uint_t* new_dests, uint32_t* new_weights, uint64_t new_cap);

void gpu_orion::allocate_block_storage(gpu_block_t* b, uint64_t cap) {
    cap = base_capacity_for_used(cap);
    b->capacity = cap;
    b->dests = static_cast<uint_t*>(
        global_gpu_pool().allocate_device_base(cap * sizeof(uint_t)));
    b->weights = store_weights
        ? static_cast<uint32_t*>(
              global_gpu_pool().allocate_device_base(
                  cap * sizeof(uint32_t)))
        : nullptr;
    // Callers immediately overwrite the full allocation from CPU storage.
    // Merge allocates and initializes its replacement arrays explicitly.
}

void gpu_orion::free_block_storage(gpu_block_t* b) {
    if (b->dests)   global_gpu_pool().deallocate_device_base(b->dests);
    if (b->weights) global_gpu_pool().deallocate_device_base(b->weights);
    b->dests = nullptr;
    b->weights = nullptr;
}

gpu_block_t* gpu_orion::allocate_block(uint64_t cap) {
    gpu_block_t* b = static_cast<gpu_block_t*>(
        global_gpu_pool().allocate(sizeof(gpu_block_t)));
    b->dests = nullptr;
    b->weights = nullptr;
    b->buffers = nullptr;
    b->num_buffers = 0;
    b->buffers_cap = 0;
    b->capacity = 0;
    b->used = 0;
    b->need_merge = 0;
    b->base_sorted = 1;
    b->lock = 0;
    allocate_block_storage(b, cap);
    return b;
}

void gpu_orion::free_block(gpu_block_t* b) {
    if (!b) return;
    free_block_storage(b);
    if (b->buffers) {
        for (uint32_t i = 0; i < b->num_buffers; ++i) {
            if (b->buffers[i]) free_hash_buffer(b->buffers[i]);
        }
        global_gpu_pool().deallocate(b->buffers);
    }
    global_gpu_pool().deallocate(b);
}

// ---------------- 热 block 传输 ----------------
void gpu_orion::transfer_hot_blocks_from_cpu(
    orion& cpu_graph,
    const std::vector<uint32_t>& hot_block_ids)
{
    if (cpu_graph.store_weights != store_weights)
        throw std::runtime_error(
            "CPU/GPU Orion weight layouts must match");
    for (uint32_t bid : hot_block_ids) {
        if (bid >= cpu_graph.blocks.size() || !cpu_graph.blocks[bid]) continue;
        if (cpu_graph.blocks[bid]->capacity >
            std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error(
                "GPU Orion block capacity exceeds 32-bit local offsets");
        }
    }
    // 先同步顶点元信息（包括所有顶点的 blockID / offset / degree）
    sync_metadata_from_cpu(cpu_graph);

    for (uint32_t bid : hot_block_ids) {
        if (bid >= cpu_graph.blocks.size()) continue;
        block_t* cb = cpu_graph.blocks[bid];
        if (!cb) continue;

        // 在 GPU 上分配
        gpu_block_t* gb = allocate_block(cb->capacity);
        gb->used = cb->used;

        // 拷贝 dests / weights（device-only，用显式 H2D 拷贝）
        CUDA_CHECK(cudaMemcpy(gb->dests, cb->dests,
                              cb->used * sizeof(uint_t),
                              cudaMemcpyHostToDevice));
        if (gb->weights) {
            CUDA_CHECK(cudaMemcpy(gb->weights, cb->weights,
                                  cb->used * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
        }

        // 拷贝 buffers
        uint32_t nb = (uint32_t)cb->buffers.size();
        if (nb == 0) {
            // Keep update buffers lazy on the GPU as well.  BFS tolerates an
            // empty buffer list, and the update path will allocate only for
            // blocks touched by the current batch with a capacity sized from
            // that batch's block-local update count.
            gb->buffers_cap = 4;
            gb->buffers = static_cast<gpu_hash_t**>(
                global_gpu_pool().allocate(gb->buffers_cap * sizeof(gpu_hash_t*)));
            gb->num_buffers = 0;
        } else {
            gb->buffers_cap = std::max<uint32_t>(nb * 2, 4);
            gb->buffers = static_cast<gpu_hash_t**>(
                global_gpu_pool().allocate(gb->buffers_cap * sizeof(gpu_hash_t*)));
            for (uint32_t i = 0; i < nb; ++i) {
                hash_t* ch = cb->buffers[i];
                gpu_hash_t* gh = allocate_hash_buffer(ch->capacity);
                gh->count = ch->count.load();
                if (gh->count)
                    delta_entries_upper_bound = UINT64_MAX;
                gh->dense_sorted_count = ch->dense_sorted_count.load();
                gh->dense_sorted = ch->dense_sorted.load() ? 1 : 0;
                // slots 为 device-only：先在 host 暂存（逐字段读原子 dest），
                // 再一次性 H2D 拷贝到设备。
                std::vector<gpu_hash_slot_t> tmp(ch->capacity);
                for (uint64_t j = 0; j < ch->capacity; ++j) {
                    tmp[j].dest   = ch->slots[j].dest.load();
                    tmp[j].src    = ch->slots[j].src;
                }
                CUDA_CHECK(cudaMemcpy(gh->slots, tmp.data(),
                                      ch->capacity * sizeof(gpu_hash_slot_t),
                                      cudaMemcpyHostToDevice));
                if (gh->weights) {
                    CUDA_CHECK(cudaMemcpy(
                        gh->weights, ch->weights,
                        ch->capacity * sizeof(uint32_t),
                        cudaMemcpyHostToDevice));
                }
                CUDA_CHECK(cudaMemcpy(gh->dense_indices, ch->dense_indices,
                                      ch->count.load() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice));
                gb->buffers[i] = gh;
            }
            gb->num_buffers = nb;
        }
        gb->need_merge = cb->need_merge.load() ? 1 : 0;
        gb->base_sorted = cb->base_sorted ? 1 : 0;

        blocks[bid] = gb;
        is_hot_block[bid] = 1;
        host_hot_blocks[bid] = 1;
    }

    // cudaMallocManaged only reserves a virtual range — pages stay resident on
    // whichever processor first touches them. Every write above ran on the
    // CPU, so without an explicit migration this data would still live in
    // system RAM (cudaMemGetInfo wouldn't move, and bfs_orion_gpu would fault
    // each page in on first access). Prefetch everything to the active device
    // now, before any kernel runs, so "hot" blocks are actually hot on the GPU.
    int device = 0;
    cudaGetDevice(&device);
    global_gpu_pool().prefetch_to_device(device);

    // 让 GPU 看到所有 managed memory 的最新值（并等待预取完成）
    cudaDeviceSynchronize();

    // Reserve a large, pre-initialized update arena from the remaining VRAM.
    // Later update rounds only carve slices from this arena; they should not
    // pay cudaMalloc or first-use slot initialization on the critical path.
    reserve_update_arena_from_free_memory();

    // 通知 CPU 端删除已迁移的边数据（保留顶点信息及空 block 占位）
    // 这样 CPU 端和 GPU 端的边数据不重复，只共享顶点与 block 元信息。
    cpu_graph.cpu_remove_hot_block_storage(cpu_graph, hot_block_ids);
}

struct gpu_orion::migration_state {
    struct evicted_hash {
        hash_t* cpu_hash = nullptr;
        gpu_hash_slot_t* pinned_slots = nullptr;
        uint32_t* pinned_weights = nullptr;
        uint32_t* pinned_dense_indices = nullptr;
        uint64_t capacity = 0;
    };
    struct evicted_block {
        uint32_t bid = 0;
        gpu_block_t* gpu_block = nullptr;
        block_t* cpu_block = nullptr;
        std::vector<evicted_hash> hashes;
    };
    struct promoted_hash {
        gpu_hash_t* gpu_hash = nullptr;
        gpu_hash_slot_t* pinned_slots = nullptr;
        uint32_t* pinned_weights = nullptr;
        uint32_t* pinned_dense_indices = nullptr;
        uint64_t capacity = 0;
    };
    struct promoted_block {
        uint32_t bid = 0;
        block_t* cpu_block = nullptr;
        gpu_block_t* gpu_block = nullptr;
        std::vector<promoted_hash> hashes;
    };

    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t copy_start = nullptr;
    cudaEvent_t block_copy_done = nullptr;
    cudaEvent_t compute_start = nullptr;
    std::vector<void*> registered_base_ranges;
    bool trace = false;
    bool copies_launched = false;
    bool compute_marker_recorded = false;
    std::chrono::steady_clock::time_point enqueue_done;
    std::vector<evicted_block> evicted;
    std::vector<promoted_block> promoted;

    uint_t* pinned_evict_ids = nullptr;
    gpu_vertex_t* pinned_evict_nodes = nullptr;
    uint64_t evict_vertex_count = 0;
    uint_t* d_evict_ids = nullptr;
    gpu_vertex_t* d_evict_nodes = nullptr;

    uint_t* pinned_promote_ids = nullptr;
    gpu_vertex_t* pinned_promote_nodes = nullptr;
    uint64_t promote_vertex_count = 0;
    uint_t* d_promote_ids = nullptr;
    gpu_vertex_t* d_promote_nodes = nullptr;
};

uint64_t gpu_orion::block_storage_bytes(uint32_t blockID) const {
    if (blockID >= num_blocks || !is_hot_block[blockID] || !blocks[blockID])
        return 0;
    const gpu_block_t* b = blocks[blockID];
    uint64_t bytes = b->capacity *
                     (sizeof(uint_t) +
                      (b->weights ? sizeof(uint32_t) : 0));
    bytes += b->buffers_cap * sizeof(gpu_hash_t*);
    for (uint32_t i = 0; i < b->num_buffers; ++i) {
        const gpu_hash_t* h = b->buffers[i];
        if (h) bytes += sizeof(gpu_hash_t) +
                        h->capacity *
                            (sizeof(gpu_hash_slot_t) + sizeof(uint32_t) +
                             (h->weights ? sizeof(uint32_t) : 0));
    }
    return bytes + sizeof(gpu_block_t);
}

uint64_t gpu_orion::resident_storage_bytes() const {
    uint64_t bytes = 0;
    for (uint32_t bid = 0; bid < num_blocks; ++bid)
        bytes += block_storage_bytes(bid);
    return bytes;
}

uint64_t gpu_orion::resident_base_bytes() const {
    uint64_t bytes = 0;
    for (uint32_t bid = 0; bid < num_blocks; ++bid) {
        const gpu_block_t* b = blocks[bid];
        if (is_hot_block[bid] && b)
            bytes += b->capacity * (sizeof(uint_t) +
                (b->weights ? sizeof(uint32_t) : 0));
    }
    return bytes;
}

uint64_t gpu_orion::update_arena_capacity_bytes() const {
    return update_arena_cap * (sizeof(gpu_hash_slot_t) + sizeof(uint32_t));
}

double gpu_orion::update_arena_free_ratio() const {
    if (!update_arena || update_arena_cap == 0) return 1.0;
    uint64_t reusable = update_arena_cap - std::min(update_arena_used,
                                                    update_arena_cap);
    for (const auto& entry : update_free_slices)
        reusable += entry.first * entry.second.size();
    return std::min(1.0, (double)reusable / (double)update_arena_cap);
}

void gpu_orion::begin_block_migration(
    orion& cpu_graph,
    const std::vector<uint32_t>& to_cpu,
    const std::vector<uint32_t>& to_gpu,
    cudaStream_t stream,
    bool defer_block_copies)
{
    NvtxRange migration_range("Migration/async block copy", 0xFFE15759u);
    if (pending_migration || (to_cpu.empty() && to_gpu.empty())) return;
    const auto preparation_start = std::chrono::steady_clock::now();
    auto elapsed_ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b-a).count();
    };
    if (!to_gpu.empty()) delta_entries_upper_bound = UINT64_MAX;

    // Hash capacities are cache-specific to their owner.  Compact before an
    // ownership change so PCIe carries only the dense Base representation; the
    // destination allocates its local fixed-size Active Buffer lazily.
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const uint64_t compact_budget = free_bytes / 2;
    const std::vector<uint8_t> has_delta(num_blocks, 1);
    std::vector<uint32_t> compact_group;
    uint64_t group_bytes = 0;
    auto compact_selected = [&]() {
        if (compact_group.empty()) return;
        if (!bulk_compact_blocks(compact_group, nullptr, nullptr, nullptr,
                                 nullptr, 0, has_delta))
            throw std::runtime_error("Migration batch compaction failed");
        compact_group.clear();
        group_bytes = 0;
    };
    for (uint32_t bid : to_cpu) {
        if (bid >= num_blocks || !is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* b = blocks[bid];
        uint64_t delta_count = 0;
        for (uint32_t i = 0; i < b->num_buffers; ++i)
            if (b->buffers[i]) delta_count += b->buffers[i]->count;
        if (delta_count == 0) continue;
        // Bound simultaneous packed arrays, sort scratch, and replacement
        // storage conservatively for both weighted and unweighted blocks.
        const uint64_t estimated_bytes = (b->used + delta_count) * 64;
        if (!compact_group.empty() && group_bytes + estimated_bytes > compact_budget)
            compact_selected();
        compact_group.push_back(bid);
        group_bytes += estimated_bytes;
    }
    compact_selected();
    for (uint32_t bid : to_cpu) {
        if (bid >= num_blocks || !is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* b = blocks[bid];
        for (uint32_t i = 0; i < b->num_buffers; ++i)
            free_hash_buffer(b->buffers[i]);
        b->num_buffers = 0;
        b->need_merge = 0;
    }
    for (uint32_t bid : to_gpu) {
        if (bid >= cpu_graph.blocks.size() || is_hot_block[bid]) continue;
        block_t* b = cpu_graph.blocks[bid];
        if (!b) continue;
        cpu_graph.merge_buffer_to_dests(bid, b, true);
        for (hash_t* h : b->buffers) cpu_graph.free_hash_buffer(h);
        b->buffers.clear();
        b->need_merge.store(false, std::memory_order_relaxed);
    }

    const auto compaction_done = std::chrono::steady_clock::now();
    auto* state = new migration_state();
    state->trace = std::getenv("ORION_MIGRATION_TRACE") != nullptr;
    state->stream = stream;

    for (uint32_t bid : to_cpu) {
        if (bid >= num_blocks || !is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* gb = blocks[bid];
        migration_state::evicted_block item;
        item.bid = bid;
        item.gpu_block = gb;
        item.cpu_block = new block_t();
        cpu_graph.allocate_block_storage(item.cpu_block, gb->capacity);
        item.cpu_block->used = gb->used;
        item.cpu_block->need_merge.store(gb->need_merge != 0);
        item.cpu_block->base_sorted = gb->base_sorted != 0;

        for (uint32_t i = 0; i < gb->num_buffers; ++i) {
            gpu_hash_t* gh = gb->buffers[i];
            if (!gh) continue;
            migration_state::evicted_hash hs;
            hs.capacity = gh->capacity;
            hs.cpu_hash = cpu_graph.allocate_hash_buffer(gh->capacity);
            hs.cpu_hash->count.store(gh->count);
            hs.cpu_hash->dense_sorted_count.store(gh->dense_sorted_count);
            hs.cpu_hash->dense_sorted.store(gh->dense_sorted != 0);
            CUDA_CHECK(cudaMallocHost(&hs.pinned_slots,
                                      gh->capacity * sizeof(gpu_hash_slot_t)));
            if (gh->weights)
                CUDA_CHECK(cudaMallocHost(
                    &hs.pinned_weights,
                    gh->capacity * sizeof(uint32_t)));
            CUDA_CHECK(cudaMallocHost(&hs.pinned_dense_indices,
                                      gh->capacity * sizeof(uint32_t)));
            item.hashes.push_back(hs);
        }
        state->evicted.push_back(std::move(item));
    }

    for (uint32_t bid : to_gpu) {
        if (bid >= num_blocks || is_hot_block[bid]) continue;
        block_t* cb = cpu_graph.blocks[bid];
        if (!cb || !cb->dests) continue;
        migration_state::promoted_block item;
        item.bid = bid;
        item.cpu_block = cb;
        item.gpu_block = allocate_block(cb->capacity);
        item.gpu_block->used = cb->used;
        item.gpu_block->need_merge = cb->need_merge.load() ? 1 : 0;
        item.gpu_block->base_sorted = cb->base_sorted ? 1 : 0;
        item.gpu_block->buffers_cap =
            std::max<uint32_t>(4, (uint32_t)cb->buffers.size() * 2);
        item.gpu_block->buffers = static_cast<gpu_hash_t**>(
            global_gpu_pool().allocate(item.gpu_block->buffers_cap *
                                       sizeof(gpu_hash_t*)));
        item.gpu_block->num_buffers = 0;
        for (hash_t* ch : cb->buffers) {
            if (!ch) continue;
            migration_state::promoted_hash hs;
            hs.capacity = ch->capacity;
            hs.gpu_hash = allocate_hash_buffer(ch->capacity);
            hs.gpu_hash->count = ch->count.load();
            hs.gpu_hash->dense_sorted_count = ch->dense_sorted_count.load();
            hs.gpu_hash->dense_sorted = ch->dense_sorted.load() ? 1 : 0;
            CUDA_CHECK(cudaMallocHost(&hs.pinned_slots,
                                      ch->capacity * sizeof(gpu_hash_slot_t)));
            if (ch->weights)
                CUDA_CHECK(cudaMallocHost(
                    &hs.pinned_weights,
                    ch->capacity * sizeof(uint32_t)));
            CUDA_CHECK(cudaMallocHost(&hs.pinned_dense_indices,
                                      ch->capacity * sizeof(uint32_t)));
            for (uint64_t j = 0; j < ch->capacity; ++j) {
                hs.pinned_slots[j].dest =
                    ch->slots[j].dest.load(std::memory_order_relaxed);
                hs.pinned_slots[j].src = ch->slots[j].src;
            }
            if (ch->weights)
                std::copy(ch->weights, ch->weights + ch->capacity,
                          hs.pinned_weights);
            std::copy(ch->dense_indices,
                      ch->dense_indices + ch->count.load(),
                      hs.pinned_dense_indices);
            item.gpu_block->buffers[item.gpu_block->num_buffers++] = hs.gpu_hash;
            item.hashes.push_back(hs);
        }
        state->promoted.push_back(std::move(item));
    }

    // Register only the migrating Base ranges, not the entire host graph.
    // Merge page-aligned ranges because small buddy allocations can share pages.
    std::vector<std::pair<uintptr_t, uintptr_t>> host_ranges;
    const uintptr_t page_size = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    auto add_host_range = [&](void* ptr, size_t bytes) {
        if (!ptr || !bytes) return;
        const uintptr_t first = reinterpret_cast<uintptr_t>(ptr);
        host_ranges.emplace_back(first - first % page_size,
            ((first + bytes + page_size - 1) / page_size) * page_size);
    };
    for (const auto& item : state->evicted) {
        add_host_range(item.cpu_block->dests, item.gpu_block->used * sizeof(uint_t));
        if (item.gpu_block->weights)
            add_host_range(item.cpu_block->weights, item.gpu_block->used * sizeof(uint32_t));
    }
    for (const auto& item : state->promoted) {
        add_host_range(item.cpu_block->dests, item.cpu_block->used * sizeof(uint_t));
        if (item.cpu_block->weights)
            add_host_range(item.cpu_block->weights, item.cpu_block->used * sizeof(uint32_t));
    }
    std::sort(host_ranges.begin(), host_ranges.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged_ranges;
    for (const auto& range : host_ranges) {
        if (!merged_ranges.empty() && range.first <= merged_ranges.back().second)
            merged_ranges.back().second = std::max(merged_ranges.back().second, range.second);
        else merged_ranges.push_back(range);
    }
    for (const auto& range : merged_ranges) {
        void* ptr = reinterpret_cast<void*>(range.first);
        const cudaError_t status = cudaHostRegister(ptr, range.second - range.first,
                                                  cudaHostRegisterDefault);
        if (status != cudaSuccess) {
            for (void* registered : state->registered_base_ranges)
                cudaHostUnregister(registered);
            CUDA_CHECK(status);
        }
        state->registered_base_ranges.push_back(ptr);
    }

    // Finish allocation/initialization before nonblocking copies race with
    // kernels on the default compute stream.
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto allocation_done = std::chrono::steady_clock::now();
    std::vector<uint_t> evict_ids;
    std::vector<uint_t> promote_ids;
    std::vector<uint8_t> evict_mark(num_blocks, 0);
    std::vector<uint8_t> promote_mark(num_blocks, 0);
    for (const auto& item : state->evicted) evict_mark[item.bid] = 1;
    for (const auto& item : state->promoted) promote_mark[item.bid] = 1;
    const uint64_t migration_block_width =
        orion_vertices_per_block(cpu_graph.n, num_blocks);
    for (uint32_t bid = 0; bid < num_blocks; ++bid) {
        if (!evict_mark[bid] && !promote_mark[bid]) continue;
        const uint64_t end = std::min<uint64_t>(
            cpu_graph.n, (bid + 1) * migration_block_width);
        auto& ids = evict_mark[bid] ? evict_ids : promote_ids;
        for (uint64_t v = bid * migration_block_width; v < end; ++v)
            ids.push_back(static_cast<uint_t>(v));
    }

    state->evict_vertex_count = evict_ids.size();
    if (!evict_ids.empty()) {
        CUDA_CHECK(cudaMallocHost(&state->pinned_evict_ids,
                                  evict_ids.size() * sizeof(uint_t)));
        CUDA_CHECK(cudaMallocHost(&state->pinned_evict_nodes,
                                  evict_ids.size() * sizeof(gpu_vertex_t)));
        std::copy(evict_ids.begin(), evict_ids.end(), state->pinned_evict_ids);
        CUDA_CHECK(cudaMalloc(&state->d_evict_ids,
                              evict_ids.size() * sizeof(uint_t)));
        CUDA_CHECK(cudaMalloc(&state->d_evict_nodes,
                              evict_ids.size() * sizeof(gpu_vertex_t)));
        CUDA_CHECK(cudaMemcpyAsync(state->d_evict_ids,
                                   state->pinned_evict_ids,
                                   evict_ids.size() * sizeof(uint_t),
                                   cudaMemcpyHostToDevice, stream));
        int threads = 256;
        int grid = (int)((evict_ids.size() + threads - 1) / threads);
        k_gather_vertices<<<grid, threads, 0, stream>>>(
            nodes, state->d_evict_ids, state->d_evict_nodes,
            evict_ids.size());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(state->pinned_evict_nodes,
                                   state->d_evict_nodes,
                                   evict_ids.size() * sizeof(gpu_vertex_t),
                                   cudaMemcpyDeviceToHost, stream));
    }

    state->promote_vertex_count = promote_ids.size();
    if (!promote_ids.empty()) {
        CUDA_CHECK(cudaMallocHost(&state->pinned_promote_ids,
                                  promote_ids.size() * sizeof(uint_t)));
        CUDA_CHECK(cudaMallocHost(&state->pinned_promote_nodes,
                                  promote_ids.size() * sizeof(gpu_vertex_t)));
        for (size_t i = 0; i < promote_ids.size(); ++i) {
            uint_t v = promote_ids[i];
            block_t* cpu_block =
                cpu_graph.blocks[cpu_graph.nodes[v].blockID];
            if (cpu_graph.nodes[v].offset_this >
                    std::numeric_limits<uint32_t>::max() ||
                (cpu_block && cpu_block->used >
                    std::numeric_limits<uint32_t>::max())) {
                throw std::runtime_error(
                    "GPU Orion vertex offset exceeds 32-bit local offsets");
            }
            state->pinned_promote_ids[i] = v;
            state->pinned_promote_nodes[i].blockID =
                cpu_graph.nodes[v].blockID;
            state->pinned_promote_nodes[i].offset_this =
                static_cast<uint32_t>(cpu_graph.nodes[v].offset_this);
            state->pinned_promote_nodes[i].degree =
                cpu_graph.nodes[v].degree.load();
            state->pinned_promote_nodes[i].delta_degree =
                cpu_graph.nodes[v].delta_degree.load();
        }
        CUDA_CHECK(cudaMalloc(&state->d_promote_ids,
                              promote_ids.size() * sizeof(uint_t)));
        CUDA_CHECK(cudaMalloc(&state->d_promote_nodes,
                              promote_ids.size() * sizeof(gpu_vertex_t)));
        CUDA_CHECK(cudaMemcpyAsync(state->d_promote_ids,
                                   state->pinned_promote_ids,
                                   promote_ids.size() * sizeof(uint_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(state->d_promote_nodes,
                                   state->pinned_promote_nodes,
                                   promote_ids.size() * sizeof(gpu_vertex_t),
                                   cudaMemcpyHostToDevice, stream));
        int threads = 256;
        int grid = (int)((promote_ids.size() + threads - 1) / threads);
        k_scatter_vertices<<<grid, threads, 0, stream>>>(
            nodes, state->d_promote_ids, state->d_promote_nodes,
            promote_ids.size());
        CUDA_CHECK(cudaGetLastError());
    }

    const auto vertex_setup_done = std::chrono::steady_clock::now();
    if (state->trace) {
        CUDA_CHECK(cudaEventCreate(&state->copy_start));
        CUDA_CHECK(cudaEventCreate(&state->block_copy_done));
        CUDA_CHECK(cudaEventCreate(&state->compute_start));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&state->ready,
        state->trace ? cudaEventDefault : cudaEventDisableTiming));
    pending_migration = state;
    if (!defer_block_copies) start_migration_copies(nullptr);
    state->enqueue_done = std::chrono::steady_clock::now();
    if (state->trace)
        std::cout << "[Migration preparation] compact_ms="
                  << elapsed_ms(preparation_start, compaction_done)
                  << " allocation_sync_ms=" << elapsed_ms(compaction_done, allocation_done)
                  << " copy_metadata_enqueue_ms=" << elapsed_ms(allocation_done, state->enqueue_done)
                  << " vertex_setup_ms=" << elapsed_ms(allocation_done, vertex_setup_done)
                  << " total_ms=" << elapsed_ms(preparation_start, state->enqueue_done)
                  << " ready_at_enqueue_return="
                  << (state->copies_launched && cudaEventQuery(state->ready) == cudaSuccess)
                  << " copy_deferred=" << defer_block_copies
                  << "\n";
}

void gpu_orion::start_migration_copies(cudaStream_t compute_stream) {
    auto* state = pending_migration;
    if (!state) return;
    if (!state->copies_launched) {
        const auto start = std::chrono::steady_clock::now();
        cudaStream_t stream = state->stream;
        if (state->trace) CUDA_CHECK(cudaEventRecord(state->copy_start, stream));
        for (auto& item : state->evicted) {
            gpu_block_t* gb = item.gpu_block;
            CUDA_CHECK(cudaMemcpyAsync(item.cpu_block->dests, gb->dests,
                                       gb->used * sizeof(uint_t),
                                       cudaMemcpyDeviceToHost, stream));
            if (gb->weights) {
                CUDA_CHECK(cudaMemcpyAsync(item.cpu_block->weights, gb->weights,
                                           gb->used * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, stream));
            }
            size_t hi = 0;
            for (uint32_t i = 0; i < gb->num_buffers; ++i) {
                gpu_hash_t* gh = gb->buffers[i];
                if (!gh) continue;
                auto& hs = item.hashes[hi++];
                CUDA_CHECK(cudaMemcpyAsync(hs.pinned_slots, gh->slots,
                                           gh->capacity * sizeof(gpu_hash_slot_t),
                                           cudaMemcpyDeviceToHost, stream));
                if (gh->weights)
                    CUDA_CHECK(cudaMemcpyAsync(
                        hs.pinned_weights, gh->weights,
                        gh->capacity * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    hs.pinned_dense_indices, gh->dense_indices,
                    gh->count * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, stream));
            }
        }

        for (auto& item : state->promoted) {
            block_t* cb = item.cpu_block;
            gpu_block_t* gb = item.gpu_block;
            CUDA_CHECK(cudaMemcpyAsync(gb->dests, cb->dests,
                                       cb->used * sizeof(uint_t),
                                       cudaMemcpyHostToDevice, stream));
            if (gb->weights) {
                CUDA_CHECK(cudaMemcpyAsync(gb->weights, cb->weights,
                                           cb->used * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream));
            }
            for (auto& hs : item.hashes) {
                CUDA_CHECK(cudaMemcpyAsync(hs.gpu_hash->slots, hs.pinned_slots,
                                           hs.capacity * sizeof(gpu_hash_slot_t),
                                           cudaMemcpyHostToDevice, stream));
                if (hs.gpu_hash->weights)
                    CUDA_CHECK(cudaMemcpyAsync(
                        hs.gpu_hash->weights, hs.pinned_weights,
                        hs.capacity * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    hs.gpu_hash->dense_indices, hs.pinned_dense_indices,
                    hs.gpu_hash->count * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, stream));
            }
        }

        if (state->trace) CUDA_CHECK(cudaEventRecord(state->block_copy_done, stream));
        CUDA_CHECK(cudaEventRecord(state->ready, stream));
        state->copies_launched = true;
        if (state->trace)
            std::cout << "[Migration copy launch] block_copy_host_ms="
                      << std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start).count()
                      << " block_copy_ready_at_launch_return="
                      << (cudaEventQuery(state->block_copy_done) == cudaSuccess) << "\n";
    }
    if (state->trace && compute_stream) {
        CUDA_CHECK(cudaEventRecord(state->compute_start, compute_stream));
        state->compute_marker_recorded = true;
    }
}

void gpu_orion::wait_block_migration_copies() {
    auto* state = pending_migration;
    if (!state) return;
    if (!state->copies_launched) start_migration_copies(nullptr);
    CUDA_CHECK(cudaEventSynchronize(state->ready));
}

void gpu_orion::finish_block_migration(orion& cpu_graph) {
    NvtxRange commit_range("Migration/commit ownership", 0xFFB07AA1u);
    auto* state = pending_migration;
    if (!state) return;
    if (!state->copies_launched) start_migration_copies(nullptr);
    const auto commit_start = std::chrono::steady_clock::now();
    const bool ready_before_commit = cudaEventQuery(state->ready) == cudaSuccess;
    CUDA_CHECK(cudaEventSynchronize(state->ready));
    const auto wait_done = std::chrono::steady_clock::now();
    const auto unpin_start = wait_done;
    for (void* ptr : state->registered_base_ranges)
        CUDA_CHECK(cudaHostUnregister(ptr));
    const auto unpin_done = std::chrono::steady_clock::now();
    float stream_ms = 0;
    float block_copy_ms = 0;
    float compute_start_ms = 0;
    if (state->trace)
        CUDA_CHECK(cudaEventElapsedTime(&stream_ms, state->copy_start, state->ready));
    if (state->trace)
        CUDA_CHECK(cudaEventElapsedTime(&block_copy_ms, state->copy_start, state->block_copy_done));
    if (state->compute_marker_recorded)
        CUDA_CHECK(cudaEventElapsedTime(&compute_start_ms, state->copy_start, state->compute_start));

    #pragma omp parallel for schedule(static) if(state->evict_vertex_count >= 65536)
    for (size_t i = 0; i < state->evict_vertex_count; ++i) {
        uint_t v = state->pinned_evict_ids[i];
        const gpu_vertex_t& src = state->pinned_evict_nodes[i];
        cpu_graph.nodes[v].offset_this = src.offset_this;
        // Computation has joined and ownership is published below, before
        // the next update. Per-vertex sequentially consistent fences are redundant.
        cpu_graph.nodes[v].degree.store(src.degree, std::memory_order_relaxed);
        cpu_graph.nodes[v].delta_degree.store(src.delta_degree, std::memory_order_relaxed);
    }

    const auto vertex_metadata_done = std::chrono::steady_clock::now();
    for (auto& item : state->evicted) {
        for (auto& hs : item.hashes) {
            for (uint64_t j = 0; j < hs.capacity; ++j) {
                hs.cpu_hash->slots[j].dest.store(
                    hs.pinned_slots[j].dest, std::memory_order_relaxed);
                hs.cpu_hash->slots[j].src = hs.pinned_slots[j].src;
            }
            if (hs.cpu_hash->weights)
                std::copy(hs.pinned_weights,
                          hs.pinned_weights + hs.capacity,
                          hs.cpu_hash->weights);
            std::copy(hs.pinned_dense_indices,
                      hs.pinned_dense_indices + hs.cpu_hash->count.load(),
                      hs.cpu_hash->dense_indices);
            item.cpu_block->buffers.push_back(hs.cpu_hash);
            cudaFreeHost(hs.pinned_slots);
            if (hs.pinned_weights) cudaFreeHost(hs.pinned_weights);
            cudaFreeHost(hs.pinned_dense_indices);
        }
        block_t* placeholder = cpu_graph.blocks[item.bid];
        cpu_graph.blocks[item.bid] = item.cpu_block;
        is_hot_block[item.bid] = 0;
        host_hot_blocks[item.bid] = 0;
        blocks[item.bid] = nullptr;
        free_block(item.gpu_block);
        if (placeholder) delete placeholder;
    }

    std::vector<uint32_t> promoted_ids;
    for (auto& item : state->promoted) {
        for (auto& hs : item.hashes) {
            cudaFreeHost(hs.pinned_slots);
            if (hs.pinned_weights) cudaFreeHost(hs.pinned_weights);
            cudaFreeHost(hs.pinned_dense_indices);
        }
        blocks[item.bid] = item.gpu_block;
        is_hot_block[item.bid] = 1;
        host_hot_blocks[item.bid] = 1;
        promoted_ids.push_back(item.bid);
    }
    if (!promoted_ids.empty())
        cpu_graph.cpu_remove_hot_block_storage(cpu_graph, promoted_ids);

    const auto ownership_reclaim_done = std::chrono::steady_clock::now();
    if (state->pinned_evict_ids) cudaFreeHost(state->pinned_evict_ids);
    if (state->pinned_evict_nodes) cudaFreeHost(state->pinned_evict_nodes);
    if (state->pinned_promote_ids) cudaFreeHost(state->pinned_promote_ids);
    if (state->pinned_promote_nodes) cudaFreeHost(state->pinned_promote_nodes);
    if (state->d_evict_ids) cudaFree(state->d_evict_ids);
    if (state->d_evict_nodes) cudaFree(state->d_evict_nodes);
    if (state->d_promote_ids) cudaFree(state->d_promote_ids);
    if (state->d_promote_nodes) cudaFree(state->d_promote_nodes);
    cudaEventDestroy(state->ready);
    if (state->copy_start) cudaEventDestroy(state->copy_start);
    if (state->block_copy_done) cudaEventDestroy(state->block_copy_done);
    if (state->compute_start) cudaEventDestroy(state->compute_start);
    if (state->trace) {
        const auto cleanup_done = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b-a).count();
        };
        std::cout << "[Migration commit breakdown] ready_before_commit=" << ready_before_commit
                  << " stream_interval_ms=" << stream_ms
                  << " block_copy_interval_ms=" << block_copy_ms
                  << " bfs_traversal_start_ms=" << compute_start_ms
                  << " copy_remaining_at_bfs_start_ms="
                  << (state->compute_marker_recorded ? std::max(0.0f, block_copy_ms - std::max(0.0f, compute_start_ms)) : 0.0f)
                  << " compute_window_ms=" << ms(state->enqueue_done, commit_start)
                  << " residual_wait_ms=" << ms(commit_start, wait_done)
                  << " host_unregister_ms=" << ms(unpin_start, unpin_done)
                  << " vertex_metadata_ms=" << ms(unpin_done, vertex_metadata_done)
                  << " ownership_reclaim_ms=" << ms(vertex_metadata_done, ownership_reclaim_done)
                  << " staging_cleanup_ms=" << ms(ownership_reclaim_done, cleanup_done)
                  << " total_ms=" << ms(commit_start, cleanup_done) << "\n";
    }
    delete state;
    pending_migration = nullptr;
}

// ---------------- 元数据同步 ----------------
void gpu_orion::sync_metadata_from_cpu(orion& cpu_graph) {
    uint_t lim = std::min<uint_t>(n, cpu_graph.n);
    // nodes 为 device-only：在 host 暂存后一次性 H2D 拷贝。
    std::vector<gpu_vertex_t> tmp(lim);
    for (uint_t i = 0; i < lim; ++i) {
        block_t* cpu_block =
            cpu_graph.blocks[cpu_graph.nodes[i].blockID];
        if (cpu_graph.nodes[i].offset_this >
                std::numeric_limits<uint32_t>::max() ||
            (cpu_block && cpu_block->used >
                std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error(
                "GPU Orion vertex offset exceeds 32-bit local offsets");
        }
        tmp[i].blockID     = cpu_graph.nodes[i].blockID;
        tmp[i].offset_this =
            static_cast<uint32_t>(cpu_graph.nodes[i].offset_this);
        tmp[i].degree      = cpu_graph.nodes[i].degree.load();
        tmp[i].delta_degree = cpu_graph.nodes[i].delta_degree.load();
    }
    CUDA_CHECK(cudaMemcpy(nodes, tmp.data(), lim * sizeof(gpu_vertex_t),
                          cudaMemcpyHostToDevice));
    cudaDeviceSynchronize();
}

void gpu_orion::sync_metadata_to_cpu(orion& cpu_graph) {
    cudaDeviceSynchronize();
    uint_t lim = std::min<uint_t>(n, cpu_graph.n);
    // nodes 为 device-only：先 D2H 拷回 host 暂存再写回 CPU 子图。
    std::vector<gpu_vertex_t> tmp(lim);
    CUDA_CHECK(cudaMemcpy(tmp.data(), nodes, lim * sizeof(gpu_vertex_t),
                          cudaMemcpyDeviceToHost));
    for (uint_t i = 0; i < lim; ++i) {
        // 仅同步 GPU 上有数据的顶点 degree
        uint32_t bid = tmp[i].blockID;
        if (bid < num_blocks && is_hot_block[bid]) {
            cpu_graph.nodes[i].degree.store(tmp[i].degree);
            cpu_graph.nodes[i].delta_degree.store(tmp[i].delta_degree);
            cpu_graph.nodes[i].offset_this = tmp[i].offset_this;
        }
    }
}

bool gpu_orion::is_hot(uint32_t blockID) const {
    if (blockID >= num_blocks) return false;
    return host_hot_blocks[blockID] != 0;
}

void gpu_orion::prepare_update_buffers(const std::vector<uint32_t>& hot_block_ids,
                                       uint64_t min_capacity)
{
    (void)min_capacity;
    uint64_t cap = hash_buffer_size;

    for (uint32_t bid : hot_block_ids) {
        if (bid >= num_blocks || !is_hot_block[bid]) continue;
        gpu_block_t* b = blocks[bid];
        if (!b || b->num_buffers != 0) continue;
        if (b->buffers_cap == 0) {
            b->buffers_cap = 4;
            b->buffers = static_cast<gpu_hash_t**>(
                global_gpu_pool().allocate(b->buffers_cap * sizeof(gpu_hash_t*)));
        }
        bool needs_init = false;
        uint32_t* dense_indices = nullptr;
        gpu_hash_slot_t* slots =
            acquire_update_slice(cap, &needs_init, &dense_indices);
        if (needs_init) {
            int threads = 256;
            int grid = (int)((cap + threads - 1) / threads);
            k_init_hash_buffer<<<grid, threads>>>(slots, cap);
            CUDA_CHECK(cudaGetLastError());
        }
        gpu_hash_t* h = static_cast<gpu_hash_t*>(
            global_gpu_pool().allocate(sizeof(gpu_hash_t)));
        h->capacity = cap;
        h->count = 0;
        h->dense_sorted_count = 0;
        h->dense_sorted = 1;
        h->owns_slots = 0;
        h->slots = slots;
        h->weights = store_weights
            ? static_cast<uint32_t*>(
                  global_gpu_pool().allocate_device(cap * sizeof(uint32_t)))
            : nullptr;
        h->dense_indices = dense_indices;
        b->buffers[0] = h;
        b->num_buffers = 1;
        b->need_merge = 0;
    }
    cudaDeviceSynchronize();
}

void gpu_orion::prepare_update_buffers_for_counts(
    const std::vector<uint32_t>& block_counts)
{
    for (uint32_t bid = 0;
         bid < num_blocks && bid < block_counts.size(); ++bid) {
        const uint64_t count = block_counts[bid];
        if (!count || !is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* b = blocks[bid];
        // Keep the historical fixed capacity so sparse batches retain room
        // below the merge threshold instead of filling tiny tables exactly.
        const uint64_t desired = hash_buffer_size;
        if (count > usable_hash_slots(desired)) continue;
        if (b->buffers_cap == 0) {
            b->buffers_cap = 4;
            b->buffers = static_cast<gpu_hash_t**>(
                global_gpu_pool().allocate(
                    b->buffers_cap * sizeof(gpu_hash_t*)));
        }

        gpu_hash_t* target =
            b->num_buffers ? b->buffers[b->num_buffers - 1] : nullptr;
        if (target && target->count == 0 && target->capacity != desired) {
            --b->num_buffers;
            free_hash_buffer(target);
            target = nullptr;
        }
        if (target && b->num_buffers == 1) {
            const uint64_t usable = usable_hash_slots(target->capacity);
            const uint64_t remaining = target->count < usable
                ? usable - target->count : 0;
            if (count <= remaining ||
                count > remaining + usable_hash_slots(desired)) {
                continue;
            }
        } else if (target) {
            continue;
        }

        bool needs_init = false;
        uint32_t* dense_indices = nullptr;
        gpu_hash_slot_t* slots = acquire_update_slice(
            desired, &needs_init, &dense_indices);
        if (needs_init) {
            constexpr int threads = 256;
            const int grid =
                static_cast<int>((desired + threads - 1) / threads);
            k_init_hash_buffer<<<grid, threads>>>(slots, desired);
            CUDA_CHECK(cudaGetLastError());
        }
        gpu_hash_t* h = static_cast<gpu_hash_t*>(
            global_gpu_pool().allocate(sizeof(gpu_hash_t)));
        h->capacity = desired;
        h->count = 0;
        h->dense_sorted_count = 0;
        h->dense_sorted = 1;
        h->owns_slots = 0;
        h->slots = slots;
        h->weights = store_weights
            ? static_cast<uint32_t*>(
                  global_gpu_pool().allocate_device(
                      desired * sizeof(uint32_t)))
            : nullptr;
        h->dense_indices = dense_indices;
        b->buffers[b->num_buffers++] = h;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Pay cooperative-kernel module setup before the first timed update.
    // A zero-edge launch executes no graph reads or writes.
    if (!small_update_kernel_warmed) {
        uint_t* null_vertex = nullptr;
        uint32_t* null_weight = nullptr;
        uint8_t* null_flag = nullptr;
        uint64_t zero_edges = 0;
        const unsigned int* warm_block_counts = nullptr;
        CUDA_CHECK(cudaMemset(d_update_counters, 0,
                              5 * sizeof(unsigned long long)));
        h_small_result[4] = 0;
        void* warm_args[] = {
            &blocks, &nodes, &is_hot_block,
            &null_vertex, &null_vertex, &null_weight, &zero_edges, &n,
            &null_flag, &null_flag, &d_update_counters,
            &d_small_result, &warm_block_counts, &num_blocks};
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(k_insert_small_strict),
            dim3(1), dim3(32), warm_args));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemset(d_update_counters, 0,
                              5 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(k_insert_tiny_strict),
            dim3(1), dim3(32), warm_args));
        CUDA_CHECK(cudaDeviceSynchronize());
        small_update_kernel_warmed = true;
    }
    prepared_update_buffers_ready = true;
}

void gpu_orion::prefetch_update_metadata(cudaStream_t stream)
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    global_gpu_pool().prefetch_to_device(device, stream);
}

void gpu_orion::reserve_update_batch_capacity(uint64_t count,
                                              bool need_edge_pairs)
{
    if (count == 0) return;
    if (!compact_async_pool_configured) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        // Large compactions free their temporary arrays on the default
        // stream. If the pool immediately returns them to CUDA, the next
        // synchronization waits for that release. Keep enough pooled memory
        // for reuse, bounded by the device's currently available memory.
        uint64_t retain_bytes = std::min<uint64_t>(
            4096ull << 20, static_cast<uint64_t>(free_bytes) / 4);
        if (const char* env = std::getenv("ORION_COMPACT_POOL_RETAIN_MB"))
            retain_bytes = std::strtoull(env, nullptr, 10) << 20;
        cudaMemPool_t pool = nullptr;
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
        CUDA_CHECK(cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &retain_bytes));

        constexpr uint64_t safety_bytes = 512ull << 20;
        const uint64_t available =
            free_bytes > safety_bytes ? free_bytes - safety_bytes : 0;
        const uint64_t estimated =
            count > UINT64_MAX / 24ull ? UINT64_MAX : count * 24ull;
        const uint64_t warm_bytes =
            std::min<uint64_t>(retain_bytes,
                               std::min<uint64_t>(available, estimated));
        if (warm_bytes != 0) {
            void* warm = nullptr;
            const cudaError_t alloc_status =
                cudaMallocAsync(&warm, warm_bytes, 0);
            if (alloc_status == cudaSuccess) {
                CUDA_CHECK(cudaFreeAsync(warm, 0));
                CUDA_CHECK(cudaStreamSynchronize(0));
            } else {
                cudaGetLastError();
            }
        }
        compact_async_pool_configured = true;
    }
    if (d_done_buf_cap < count) {
        if (d_done_buf) CUDA_CHECK(cudaFree(d_done_buf));
        if (d_inserted_buf) CUDA_CHECK(cudaFree(d_inserted_buf));
        CUDA_CHECK(cudaMalloc(&d_done_buf, count * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_inserted_buf,
                              count * sizeof(uint8_t)));
        d_done_buf_cap = count;
    }
    if (d_update_buf_cap < count) {
        if (d_update_src_buf) CUDA_CHECK(cudaFree(d_update_src_buf));
        if (d_update_dst_buf) CUDA_CHECK(cudaFree(d_update_dst_buf));
        CUDA_CHECK(cudaMalloc(&d_update_src_buf, count * sizeof(uint_t)));
        CUDA_CHECK(cudaMalloc(&d_update_dst_buf, count * sizeof(uint_t)));
        d_update_buf_cap = count;
    }
    if (need_edge_pairs && d_update_edge_pairs_cap < count) {
        if (d_update_edge_pairs_buf)
            CUDA_CHECK(cudaFree(d_update_edge_pairs_buf));
        CUDA_CHECK(cudaMalloc(&d_update_edge_pairs_buf,
                              count * sizeof(uint64_t)));
        d_update_edge_pairs_cap = count;
    }
}

void gpu_orion::upload_update_edges(const std::vector<uint_t>& h_src,
                                    const std::vector<uint_t>& h_dest,
                                    uint_t** d_src_out,
                                    uint_t** d_dest_out)
{
    uint64_t count = (uint64_t)h_src.size();
    upload_update_edges_async(h_src.data(), h_dest.data(), count,
                              d_src_out, d_dest_out, 0);
    CUDA_CHECK(cudaStreamSynchronize(0));
}

void gpu_orion::upload_update_edges_async(const uint_t* h_src,
                                          const uint_t* h_dest,
                                          uint64_t count,
                                          uint_t** d_src_out,
                                          uint_t** d_dest_out,
                                          cudaStream_t stream)
{
    if (count == 0) {
        *d_src_out = nullptr;
        *d_dest_out = nullptr;
        return;
    }
    if (d_update_buf_cap < count) {
        if (d_update_src_buf) cudaFree(d_update_src_buf);
        if (d_update_dst_buf) cudaFree(d_update_dst_buf);
        CUDA_CHECK(cudaMalloc(&d_update_src_buf, count * sizeof(uint_t)));
        CUDA_CHECK(cudaMalloc(&d_update_dst_buf, count * sizeof(uint_t)));
        d_update_buf_cap = count;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_update_src_buf, h_src,
                               count * sizeof(uint_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_update_dst_buf, h_dest,
                               count * sizeof(uint_t),
                               cudaMemcpyHostToDevice, stream));
    *d_src_out = d_update_src_buf;
    *d_dest_out = d_update_dst_buf;
}

void gpu_orion::upload_update_edge_pairs(const void* h_edges,
                                         uint64_t edge_count,
                                         uint_t** d_src_out,
                                         uint_t** d_dest_out)
{
    upload_update_edge_pairs_async(h_edges, edge_count, d_src_out, d_dest_out, 0);
    CUDA_CHECK(cudaStreamSynchronize(0));
}

void gpu_orion::upload_update_edge_pairs_async(const void* h_edges,
                                               uint64_t edge_count,
                                               uint_t** d_src_out,
                                               uint_t** d_dest_out,
                                               cudaStream_t stream)
{
    if (edge_count == 0) {
        *d_src_out = nullptr;
        *d_dest_out = nullptr;
        return;
    }
    if (d_update_buf_cap < edge_count) {
        if (d_update_src_buf) cudaFree(d_update_src_buf);
        if (d_update_dst_buf) cudaFree(d_update_dst_buf);
        CUDA_CHECK(cudaMalloc(&d_update_src_buf, edge_count * sizeof(uint_t)));
        CUDA_CHECK(cudaMalloc(&d_update_dst_buf, edge_count * sizeof(uint_t)));
        d_update_buf_cap = edge_count;
    }
    if (d_update_edge_pairs_cap < edge_count) {
        if (d_update_edge_pairs_buf) cudaFree(d_update_edge_pairs_buf);
        CUDA_CHECK(cudaMalloc(&d_update_edge_pairs_buf,
                              edge_count * sizeof(uint64_t)));
        d_update_edge_pairs_cap = edge_count;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_update_edge_pairs_buf, h_edges,
                               edge_count * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, stream));
    int threads = 256;
    int grid = (int)((edge_count + threads - 1) / threads);
    k_unpack_edge_pairs<<<grid, threads, 0, stream>>>(
        d_update_edge_pairs_buf, d_update_src_buf, d_update_dst_buf, edge_count);
    CUDA_CHECK(cudaGetLastError());

    *d_src_out = d_update_src_buf;
    *d_dest_out = d_update_dst_buf;
}

// =====================================================================
// device kernels: merge buffer to dests
// 仅把原 host 版 merge_buffer_to_dests 中扫描/填充大数组（dests / weights /
// buffer slots）的循环搬到 GPU，算法与遍历顺序与 host 版严格一致，避免在
// host 上触碰 managed 内存导致页面回迁。内存分配/回收仍由 host 端内存池负责。
// =====================================================================

// ---- 并行版 merge 统计/规划 ----
// Block 覆盖连续的顶点 ID 范围。merge 必须按该范围升序布局，
// 使下一个顶点的 offset_this 可以同时作为当前顶点的结束位置。

// 统计满 buffer 数(out[0]) 与满 buffer 中有效 slot 数(out[1])。
// buffer 总量小（eager merge 下每次仅极少满 buffer），单线程即可。
__global__ void k_count_buffers(gpu_block_t* b, uint64_t* out, int force_all) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint64_t num_full = 0, num_valid = 0;
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (h && h->capacity > 0 &&
            (h->count >= usable_hash_slots(h->capacity) ||
             (force_all && h->count > 0))) {
            ++num_full;
            for (uint64_t i = 0; i < h->count; ++i) {
                uint32_t idx = h->dense_indices[i];
                uint_t d = h->slots[idx].dest;
                if (d == EMPTY_KEY || d == TOMBSTONE || d == RESERVED_KEY) continue;
                ++num_valid;
            }
        }
    }
    out[0] = num_full;
    out[1] = num_valid;
}

__global__ void k_fill_block_vs_sorted(uint_t begin_v, uint64_t m,
                                       uint_t* block_vs) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) block_vs[i] = begin_v + static_cast<uint_t>(i);
}

// Count live Base edges once per vertex. Delta edges are counted separately,
// once per occupied slot, instead of scanning every buffer for every vertex.
__global__ void k_merge_deg(gpu_block_t* b, gpu_vertex_t* g_nodes, uint_t n,
                            uint64_t m,
                            uint_t* block_vs, uint64_t* new_deg,
                            int force_all) {
    uint64_t ii = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= m) return;
    uint_t v = block_vs[ii];
    uint64_t live_base = 0;
    const uint64_t old_end = gpu_base_end(g_nodes, n, v, b);
    for (uint64_t j = g_nodes[v].offset_this + 1; j < old_end; ++j) {
        uint_t d = b->dests[j];
        if (d != TOMBSTONE && d != SENTINEL) ++live_base;
    }
    new_deg[ii] = live_base;
}

__global__ void k_merge_count_delta(gpu_block_t* b, gpu_vertex_t* g_nodes,
                                    uint_t begin_v, uint64_t m,
                                    uint64_t* new_deg, int force_all) {
    const uint32_t bi = blockIdx.x;
    if (bi >= b->num_buffers) return;
    gpu_hash_t* h = b->buffers[bi];
    if (!h || h->capacity == 0 ||
        (!force_all && h->count < usable_hash_slots(h->capacity)) ||
        h->count == 0) return;
    for (uint64_t i = threadIdx.x; i < h->count; i += blockDim.x) {
        const uint32_t idx = h->dense_indices[i];
        const gpu_hash_slot_t slot = h->slots[idx];
        if (slot.dest == EMPTY_KEY || slot.dest == TOMBSTONE ||
            slot.dest == RESERVED_KEY || slot.src < begin_v ||
            static_cast<uint64_t>(slot.src - begin_v) >= m) continue;
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &new_deg[slot.src - begin_v]), 1ULL);
        atomicSub(&g_nodes[slot.src].delta_degree, static_cast<uint_t>(1));
    }
}

// 单线程前缀和 new_off / cur_off（m 远小于 capacity，开销小）。
__global__ void k_merge_prefix(uint64_t m, uint64_t* new_deg, uint64_t* new_off,
                               uint64_t* out_cur_off) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint64_t cur = 0;
    for (uint64_t i = 0; i < m; ++i) {
        new_off[i] = cur;
        cur += 1 + new_deg[i];
    }
    *out_cur_off = cur;
}

// 初始化新存储为 TOMBSTONE / 0（替换 host 端 init 循环）
__global__ void k_merge_init(uint_t* new_dests, uint32_t* new_weights,
                             uint64_t new_cap) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= new_cap) return;
    new_dests[i]   = TOMBSTONE;
    if (new_weights) new_weights[i] = 0;
}

__global__ void k_merge_segments(uint64_t m,
                                 const uint_t* block_vs,
                                 const uint64_t* new_deg,
                                 const uint64_t* new_off,
                                 uint64_t* segment_begin,
                                 uint64_t* segment_end,
                                 uint_t* sorted_dests,
                                 uint32_t* sorted_weights) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const uint64_t base = new_off[i];
    segment_begin[i] = base + 1;
    segment_end[i] = base + 1 + new_deg[i];
    sorted_dests[base] = SENTINEL;
    sorted_weights[base] = block_vs[i];
}

__global__ void k_bulk_compact_pack_base(
    gpu_block_t** blocks,
    const gpu_vertex_t* nodes,
    uint_t n,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    unsigned long long* fill_counts,
    uint64_t vertex_count,
    uint_t* packed_dests,
    uint32_t* packed_weights)
{
    const uint64_t global_thread =
        (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t warp = global_thread >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp >= vertex_count) return;

    const uint_t v = vertex_ids[warp];
    const gpu_vertex_t vnode = nodes[v];
    gpu_block_t* b = blocks[vnode.blockID];
    if (!b) return;
    const uint64_t base_end = gpu_base_end(nodes, n, v, b);
    const uint64_t packed_base = packed_offsets[warp];
    if (lane == 0) {
        packed_dests[packed_base] = SENTINEL;
        if (packed_weights) packed_weights[packed_base] = v;
    }

    // Sorted Base has no tombstones: deletion clears base_sorted before
    // leaving a hole. Copy its contiguous adjacency without ballots or
    // per-chunk rank computation.
    if (b->base_sorted) {
        const uint64_t count = base_end - (vnode.offset_this + 1);
        for (uint64_t j = lane; j < count; j += 32) {
            const uint64_t old_pos = vnode.offset_this + 1 + j;
            packed_dests[packed_base + 1 + j] = b->dests[old_pos];
            if (packed_weights)
                packed_weights[packed_base + 1 + j] =
                    b->weights ? b->weights[old_pos] : 1u;
        }
        if (lane == 0) fill_counts[warp] = count;
        return;
    }

    unsigned long long written = 0;
    for (uint64_t chunk = vnode.offset_this + 1;
         chunk < base_end; chunk += 32) {
        const uint64_t i = chunk + lane;
        const bool in_range = i < base_end;
        const uint_t dst = in_range ? b->dests[i] : TOMBSTONE;
        const bool live = in_range && dst != TOMBSTONE && dst != SENTINEL;
        const uint32_t mask = __ballot_sync(0xffffffffu, live);
        const uint32_t lower_mask =
            lane == 0 ? 0u : ((1u << lane) - 1u);
        const uint32_t rank = __popc(mask & lower_mask);
        if (live) {
            const uint64_t pos = written + rank;
            packed_dests[packed_base + 1 + pos] = dst;
            if (packed_weights)
                packed_weights[packed_base + 1 + pos] =
                    b->weights ? b->weights[i] : 1u;
        }
        written += __popc(mask);
    }
    if (lane == 0) fill_counts[warp] = written;
}

__global__ void k_bulk_compact_pack_delta(
    gpu_block_t** blocks,
    const gpu_vertex_t* nodes,
    const uint32_t* plan_block_ids,
    const uint64_t* plan_vertex_begin,
    const uint_t* plan_first_vertex,
    const uint64_t* packed_offsets,
    unsigned long long* fill_counts,
    const uint8_t* plan_direct,
    uint64_t plan_count,
    uint_t* packed_dests,
    uint32_t* packed_weights)
{
    const uint64_t plan_idx = blockIdx.x;
    if (plan_idx >= plan_count) return;
    if (plan_direct[plan_idx]) return;
    gpu_block_t* b = blocks[plan_block_ids[plan_idx]];
    if (!b) return;

    const uint_t first_v = plan_first_vertex[plan_idx];
    const uint64_t first_idx = plan_vertex_begin[plan_idx];
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (!h || h->count == 0) continue;
        for (uint64_t i = threadIdx.x; i < h->count; i += blockDim.x) {
            const uint32_t slot_idx = h->dense_indices[i];
            const gpu_hash_slot_t slot = h->slots[slot_idx];
            if (slot.dest == EMPTY_KEY || slot.dest == TOMBSTONE ||
                slot.dest == RESERVED_KEY || slot.src < first_v)
                continue;
            const uint64_t vertex_idx =
                first_idx + static_cast<uint64_t>(slot.src - first_v);
            const gpu_vertex_t vnode = nodes[slot.src];
            const unsigned long long pos =
                atomicAdd(&fill_counts[vertex_idx], 1ULL);
            if (pos < vnode.degree) {
                const uint64_t packed_base = packed_offsets[vertex_idx];
                packed_dests[packed_base + 1 + pos] = slot.dest;
                if (packed_weights)
                    packed_weights[packed_base + 1 + pos] =
                        h->weights ? h->weights[slot_idx] : 1u;
            }
        }
    }
}

// A single block needs one local scan, not the full device-wide planning
// pipeline and separate host uploads for vertex IDs and plan boundaries.
__global__ void k_single_compact_plan(
    const gpu_vertex_t* nodes, uint_t first, uint64_t count,
    uint_t* ids, uint64_t* offsets, uint64_t* plan_vertices,
    uint64_t* plan_bounds)
{
    using Scan = cub::BlockScan<uint64_t, 256>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ uint64_t carry;
    if (threadIdx.x == 0) {
        carry = 0;
        plan_vertices[0] = 0;
        plan_vertices[1] = count;
        plan_bounds[0] = 0;
    }
    __syncthreads();
    for (uint64_t start = 0; start < count; start += blockDim.x) {
        const uint64_t i = start + threadIdx.x;
        const uint64_t length = i < count ? uint64_t(nodes[first+i].degree)+1 : 0;
        uint64_t prefix, total;
        Scan(temp).ExclusiveSum(length, prefix, total);
        if (i < count) { ids[i] = first+i; offsets[i] = carry+prefix; }
        __syncthreads();
        if (threadIdx.x == 0) carry += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) { offsets[count] = carry; plan_bounds[1] = carry; }
}

// Give a skewed source a whole CTA instead of serializing all its incoming
// updates through one warp. Per-warp ballots retain stable input order.
__global__ void k_single_compact_pack_batch_cta(
    const uint_t* vertex_ids, uint64_t vertex_count,
    const uint_t* src, const uint_t* dest, const uint32_t* weight,
    const uint8_t* inserted, uint64_t batch_size,
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    unsigned long long* fill_counts,
    uint_t* packed_dests, uint32_t* packed_weights)
{
    const uint64_t vi = blockIdx.x;
    if (vi >= vertex_count) return;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x / 32;
    __shared__ uint64_t begin, end, written;
    __shared__ unsigned counts[8];
    __shared__ uint64_t prefixes[8];
    if (threadIdx.x == 0) {
        const uint_t v = vertex_ids[vi];
        uint64_t lo=0, hi=batch_size;
        while(lo<hi){uint64_t mid=lo+(hi-lo)/2;
            if(src[mid]<v)lo=mid+1;else hi=mid;}
        begin=lo;hi=batch_size;
        while(lo<hi){uint64_t mid=lo+(hi-lo)/2;
            if(src[mid]<=v)lo=mid+1;else hi=mid;}
        end=lo;written=0;
    }
    __syncthreads();
    const uint64_t base = base_counts[vi];
    for(uint64_t chunk=begin;chunk<end;chunk+=blockDim.x){
        const uint64_t i=chunk+threadIdx.x;
        const bool live=i<end && inserted[i];
        const unsigned mask=__ballot_sync(0xffffffffu,live);
        if(lane==0)counts[warp]=__popc(mask);
        __syncthreads();
        if(threadIdx.x==0){
            for(unsigned w=0;w<8;++w){prefixes[w]=written;written+=counts[w];}
        }
        __syncthreads();
        if(live){
            const unsigned lower=lane?((1u<<lane)-1):0;
            const uint64_t out=packed_offsets[vi]+1+base+prefixes[warp]+__popc(mask&lower);
            packed_dests[out]=dest[i];
            if(packed_weights)packed_weights[out]=weight?weight[i]:1u;
        }
    }
    if(threadIdx.x==0)fill_counts[vi]=base+written;
}

// One selected block: locate each vertex's sorted input interval directly.
// A warp compacts only that interval, avoiding batch-wide prefix scans and
// a graph-sized source-prefix allocation.
__global__ void k_single_compact_pack_batch(
    const uint_t* vertex_ids, uint64_t vertex_count,
    const uint_t* src, const uint_t* dest, const uint32_t* weight,
    const uint8_t* inserted, uint64_t batch_size,
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    unsigned long long* fill_counts,
    uint_t* packed_dests, uint32_t* packed_weights)
{
    const uint64_t warp =
        ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= vertex_count) return;
    const unsigned lane = threadIdx.x & 31u;
    const uint_t v = vertex_ids[warp];
    uint64_t begin = 0, end = 0;
    if (lane == 0) {
        uint64_t lo = 0, hi = batch_size;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (src[mid] < v) lo = mid + 1; else hi = mid;
        }
        begin = lo;
        hi = batch_size;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (src[mid] <= v) lo = mid + 1; else hi = mid;
        }
        end = lo;
    }
    begin = __shfl_sync(0xffffffffu, begin, 0);
    end = __shfl_sync(0xffffffffu, end, 0);
    uint64_t written = 0;
    const uint64_t base = base_counts[warp];
    for (uint64_t chunk = begin; chunk < end; chunk += 32) {
        const uint64_t i = chunk + lane;
        const bool live = i < end && inserted[i];
        const unsigned mask = __ballot_sync(0xffffffffu, live);
        if (live) {
            const unsigned lower = lane ? ((1u << lane) - 1u) : 0u;
            const uint64_t out = packed_offsets[warp] + 1 + base +
                written + __popc(mask & lower);
            packed_dests[out] = dest[i];
            if (packed_weights) packed_weights[out] = weight ? weight[i] : 1u;
        }
        written += __popc(mask);
    }
    if (lane == 0) fill_counts[warp] = base + written;
}

__global__ void k_bulk_mark_source_prefix(
    const uint_t* src,
    const uint32_t* inserted_prefix,
    uint64_t batch_size,
    uint_t n_vertices,
    uint32_t* source_prefix)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size) return;
    const uint_t s = src[i];
    if (s >= n_vertices) return;
    if (i == 0 || src[i - 1] != s)
        source_prefix[s] = inserted_prefix[i];
}

__global__ void k_bulk_pack_sorted_batch(
    const gpu_vertex_t* nodes,
    const uint_t* src,
    const uint_t* dest,
    const uint32_t* weight,
    const uint8_t* inserted,
    const uint32_t* inserted_prefix,
    const uint32_t* source_prefix,
    uint64_t batch_size,
    const int32_t* block_plan,
    const uint64_t* plan_vertex_begin,
    const uint_t* plan_first_vertex,
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    unsigned long long* fill_counts,
    uint_t* packed_dests,
    uint32_t* packed_weights)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size) return;
    const uint_t s = src[i];
    const uint32_t bid = nodes[s].blockID;
    const int32_t plan = block_plan[bid];
    if (plan < 0) return;
    const uint64_t vertex_idx =
        plan_vertex_begin[plan] + (uint64_t)(s - plan_first_vertex[plan]);
    const uint64_t source_begin = source_prefix[s];
    const unsigned long long base_count = base_counts[vertex_idx];
    if (inserted[i]) {
        const uint64_t rank = inserted_prefix[i] - source_begin;
        const uint64_t out = packed_offsets[vertex_idx] + 1 + base_count + rank;
        packed_dests[out] = dest[i];
        if (packed_weights)
            packed_weights[out] = weight ? weight[i] : 1u;
    }
    if (i + 1 == batch_size || src[i + 1] != s) {
        const uint64_t inserted_count =
            inserted_prefix[i] + (inserted[i] ? 1ull : 0ull) - source_begin;
        fill_counts[vertex_idx] = base_count + inserted_count;
    }
}

__global__ void k_bulk_compact_update_nodes(
    gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* local_offsets,
    uint64_t vertex_count)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;
    gpu_vertex_t& node = nodes[vertex_ids[i]];
    node.offset_this = local_offsets[i];
    node.delta_degree = 0;
}

__global__ void k_bulk_compact_lengths(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    uint64_t vertex_count,
    uint64_t* lengths)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vertex_count)
        lengths[i] = 1ull + nodes[vertex_ids[i]].degree;
    else if (i == vertex_count)
        lengths[i] = 0;
}

__global__ void k_bulk_compact_segments(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    uint64_t vertex_count,
    uint64_t* segment_begin,
    uint64_t* segment_end)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;
    const uint64_t base = packed_offsets[i];
    segment_begin[i] = base + 1;
    segment_end[i] = base + 1 + nodes[vertex_ids[i]].degree;
}

__global__ void k_bulk_compact_delta_segments(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    uint64_t vertex_count,
    uint64_t* segment_begin,
    uint64_t* segment_end)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;
    const uint64_t begin = packed_offsets[i] + 1;
    segment_begin[i] = begin + base_counts[i];
    segment_end[i] = begin + nodes[vertex_ids[i]].degree;
}

__global__ void k_bulk_compact_copy_base(
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    uint64_t vertex_count,
    const uint_t* input_dests,
    const uint32_t* input_weights,
    uint_t* output_dests,
    uint32_t* output_weights)
{
    const uint64_t vi = blockIdx.x;
    if (vi >= vertex_count) return;
    const uint64_t begin = packed_offsets[vi] + 1;
    for (uint64_t i = threadIdx.x; i < base_counts[vi]; i += blockDim.x) {
        output_dests[begin + i] = input_dests[begin + i];
        if (output_weights)
            output_weights[begin + i] = input_weights[begin + i];
    }
}

__global__ void k_bulk_compact_segments_by_plan(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    const uint64_t* plan_vertex_begin,
    const uint8_t* plan_direct,
    uint64_t plan_count,
    uint64_t* segment_begin,
    uint64_t* segment_end)
{
    const uint64_t plan = blockIdx.x;
    if (plan >= plan_count) return;
    const uint64_t begin = plan_vertex_begin[plan];
    const uint64_t end = plan_vertex_begin[plan + 1];
    for (uint64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const uint64_t edge_begin = packed_offsets[i] + 1;
        segment_begin[i] = edge_begin;
        segment_end[i] = plan_direct[plan]
            ? edge_begin
            : edge_begin + nodes[vertex_ids[i]].degree;
    }
}

__global__ void k_bulk_compact_merge_direct(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    const uint64_t* plan_vertex_begin,
    const uint8_t* plan_direct,
    uint64_t plan_count,
    const uint_t* input_dests,
    const uint32_t* input_weights,
    uint_t* output_dests,
    uint32_t* output_weights)
{
    const uint64_t plan = blockIdx.x;
    if (plan >= plan_count || !plan_direct[plan]) return;
    const uint64_t begin = plan_vertex_begin[plan];
    const uint64_t end = plan_vertex_begin[plan + 1];
    for (uint64_t vi = begin + threadIdx.x; vi < end; vi += blockDim.x) {
        const uint64_t packed = packed_offsets[vi];
        const uint64_t base_count = base_counts[vi];
        const uint64_t degree = nodes[vertex_ids[vi]].degree;
        uint64_t left = packed + 1;
        const uint64_t left_end = left + base_count;
        uint64_t right = left_end;
        const uint64_t right_end = packed + 1 + degree;
        uint64_t out = packed + 1;
        while (left < left_end && right < right_end) {
            const bool take_left = input_dests[left] <= input_dests[right];
            const uint64_t pick = take_left ? left++ : right++;
            output_dests[out] = input_dests[pick];
            output_weights[out++] = input_weights[pick];
        }
        while (left < left_end) {
            output_dests[out] = input_dests[left];
            output_weights[out++] = input_weights[left++];
        }
        while (right < right_end) {
            output_dests[out] = input_dests[right];
            output_weights[out++] = input_weights[right++];
        }
    }
}

__global__ void k_bulk_compact_merge_direct_warp(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    const unsigned long long* base_counts,
    const uint64_t* plan_vertex_begin,
    uint64_t plan_count,
    const uint_t* input_dests,
    const uint32_t* input_weights,
    uint_t* output_dests,
    uint32_t* output_weights)
{
    const uint64_t plan = blockIdx.x;
    if (plan >= plan_count) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint64_t begin = plan_vertex_begin[plan];
    const uint64_t end = plan_vertex_begin[plan + 1];

    for (uint64_t vi =
             begin + (uint64_t)blockIdx.y * warps_per_block + warp;
         vi < end;
         vi += (uint64_t)gridDim.y * warps_per_block) {
        const uint64_t packed = packed_offsets[vi];
        const uint64_t a_count = base_counts[vi];
        const uint64_t total = nodes[vertex_ids[vi]].degree;
        const uint64_t b_count = total - a_count;
        const uint64_t a_begin = packed + 1;
        const uint64_t b_begin = a_begin + a_count;

        const uint64_t chunk = (total + 31) / 32;
        const uint64_t out_begin =
            min(total, (uint64_t)lane * chunk);
        const uint64_t out_end = min(total, out_begin + chunk);
        if (out_begin < out_end) {
            uint64_t lo = out_begin > b_count ? out_begin - b_count : 0;
            uint64_t hi = out_begin < a_count ? out_begin : a_count;
            while (lo < hi) {
                const uint64_t a = lo + (hi - lo) / 2;
                const uint64_t b = out_begin - a;
                if (a < a_count && b > 0 &&
                    input_dests[b_begin + b - 1] >
                        input_dests[a_begin + a]) {
                    lo = a + 1;
                } else {
                    hi = a;
                }
            }
            uint64_t a = lo;
            uint64_t b = out_begin - a;
            for (uint64_t k = out_begin; k < out_end; ++k) {
                const bool take_a =
                    a < a_count &&
                    (b >= b_count ||
                     input_dests[a_begin + a] <= input_dests[b_begin + b]);
                const uint64_t pick = take_a ? a_begin + a++ : b_begin + b++;
                output_dests[packed + 1 + k] = input_dests[pick];
                if (output_weights)
                    output_weights[packed + 1 + k] = input_weights[pick];
            }
        }
    }
}

__global__ void k_bulk_compact_plan_bounds(
    const uint64_t* packed_offsets,
    const uint64_t* plan_vertex_begin,
    uint64_t plan_count,
    uint64_t* plan_bounds)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= plan_count)
        plan_bounds[i] = packed_offsets[plan_vertex_begin[i]];
}

__global__ void k_bulk_compact_validate_fill(
    const gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const unsigned long long* fill_counts,
    uint64_t vertex_count,
    int* invalid)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vertex_count && fill_counts[i] != nodes[vertex_ids[i]].degree)
        atomicCAS(invalid, 0, static_cast<int>(i + 1));
}

__global__ void k_bulk_compact_update_nodes_by_plan(
    gpu_vertex_t* nodes,
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    const uint64_t* plan_vertex_begin,
    const uint64_t* plan_bounds,
    uint64_t plan_count)
{
    const uint64_t plan = blockIdx.x;
    if (plan >= plan_count) return;
    const uint64_t begin = plan_vertex_begin[plan];
    const uint64_t end = plan_vertex_begin[plan + 1];
    const uint64_t packed_begin = plan_bounds[plan];
    for (uint64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        gpu_vertex_t& node = nodes[vertex_ids[i]];
        const uint64_t local = packed_offsets[i] - packed_begin;
        node.offset_this = local;
        node.delta_degree = 0;
    }
}

__global__ void k_bulk_compact_set_sentinels(
    const uint_t* vertex_ids,
    const uint64_t* packed_offsets,
    uint64_t vertex_count,
    uint_t* packed_dests,
    uint32_t* packed_weights)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vertex_count) return;
    packed_dests[packed_offsets[i]] = SENTINEL;
    if (packed_weights)
        packed_weights[packed_offsets[i]] = vertex_ids[i];
}

struct gpu_bulk_storage_plan_t {
    uint_t* dests;
    uint32_t* weights;
    uint64_t capacity;
    uint64_t used;
    uint64_t packed_begin;
};

__global__ void k_bulk_compact_materialize(
    const gpu_bulk_storage_plan_t* plans,
    uint64_t plan_count,
    const uint_t* packed_dests,
    const uint32_t* packed_weights)
{
    const uint64_t plan_idx = blockIdx.x;
    if (plan_idx >= plan_count) return;
    const gpu_bulk_storage_plan_t plan = plans[plan_idx];
    for (uint64_t i = (uint64_t)blockIdx.y * blockDim.x + threadIdx.x;
         i < plan.used;
         i += (uint64_t)gridDim.y * blockDim.x) {
        plan.dests[i] = packed_dests[plan.packed_begin + i];
        if (plan.weights)
            plan.weights[i] = packed_weights[plan.packed_begin + i];
    }
}

// Copy each vertex's live Base once; initialize its Delta scatter cursor.
__global__ void k_merge_fill(gpu_block_t* b, gpu_vertex_t* g_nodes, uint_t n,
                             uint64_t m,
                             uint_t* block_vs, uint64_t* new_deg, uint64_t* new_off,
                             uint_t* new_dests, uint32_t* new_weights,
                             uint64_t* delta_cursor) {
    uint64_t ii = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= m) return;

    uint_t v = block_vs[ii];
    uint64_t base = new_off[ii];
    new_dests[base]   = SENTINEL;
    if (new_weights) new_weights[base] = v;

    uint64_t fill = base + 1;
    const uint64_t old_end = gpu_base_end(g_nodes, n, v, b);
    for (uint64_t j = g_nodes[v].offset_this + 1; j < old_end; ++j) {
        uint_t d = b->dests[j];
        if (d != TOMBSTONE && d != SENTINEL) {
            new_dests[fill]   = d;
            if (new_weights)
                new_weights[fill] = b->weights ? b->weights[j] : 1u;
            fill++;
        }
    }
    delta_cursor[ii] = fill;
}

// Scatter each occupied Delta slot exactly once. The following segmented sort
// restores per-vertex destination order, including the associated weights.
__global__ void k_merge_fill_delta(gpu_block_t* b, uint_t begin_v, uint64_t m,
                                   uint64_t* delta_cursor,
                                   uint_t* new_dests, uint32_t* new_weights,
                                   int force_all) {
    const uint32_t bi = blockIdx.x;
    if (bi >= b->num_buffers) return;
    gpu_hash_t* h = b->buffers[bi];
    if (!h || h->capacity == 0 ||
        (!force_all && h->count < usable_hash_slots(h->capacity)) ||
        h->count == 0) return;
    for (uint64_t i = threadIdx.x; i < h->count; i += blockDim.x) {
        const uint32_t idx = h->dense_indices[i];
        const gpu_hash_slot_t slot = h->slots[idx];
        if (slot.dest == EMPTY_KEY || slot.dest == TOMBSTONE ||
            slot.dest == RESERVED_KEY || slot.src < begin_v ||
            static_cast<uint64_t>(slot.src - begin_v) >= m) continue;
        const uint64_t pos = atomicAdd(
            reinterpret_cast<unsigned long long*>(
                &delta_cursor[slot.src - begin_v]), 1ULL);
        new_dests[pos] = slot.dest;
        if (new_weights)
            new_weights[pos] = h->weights ? h->weights[idx] : 1u;
    }
}

__global__ void k_merge_publish_offsets(gpu_vertex_t* nodes,
                                        const uint_t* block_vs,
                                        const uint64_t* new_off,
                                        uint64_t m) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        nodes[block_vs[i]].offset_this = static_cast<uint32_t>(new_off[i]);
}

// ---------------- merge buffer to dests（host 调度，计算在 GPU）----------------
// 严格对照 CPU 版本的 merge_buffer_to_dests
void gpu_orion::merge_buffer_to_dests(uint32_t blockID, bool force_all) {
    if (blockID >= num_blocks) return;
    gpu_block_t* b = blocks[blockID];
    if (!b) return;

    cudaDeviceSynchronize();

    // grid 规模辅助：grid-stride 覆盖 capacity，封顶避免过多 block。
    auto grid_for = [](uint64_t n)->int {
        uint64_t g = (n + 255) / 256;
        if (g < 1) g = 1;
        if (g > 4096) g = 4096;
        return (int)g;
    };

    const uint64_t vertices_per_block =
        orion_vertices_per_block(n, num_blocks);
    const uint_t begin_v = static_cast<uint_t>(std::min<uint64_t>(
        n, static_cast<uint64_t>(blockID) * vertices_per_block));
    const uint_t end_v = static_cast<uint_t>(std::min<uint64_t>(
        n, static_cast<uint64_t>(begin_v) + vertices_per_block));
    const uint64_t m = static_cast<uint64_t>(end_v - begin_v);
    if (m == 0) return;

    // 1) 统计满 buffer 数和其中的有效 slot 数。
    //    d_scalars: [1]=num_full, [2]=num_valid, [3]=cur_off。
    uint64_t* d_scalars = static_cast<uint64_t*>(
        global_gpu_pool().allocate(5 * sizeof(uint64_t)));
    for (int i = 0; i < 5; ++i) d_scalars[i] = 0;
    k_count_buffers<<<1, 1>>>(b, &d_scalars[1], force_all ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();
    uint64_t num_full  = d_scalars[1];
    uint64_t num_valid = d_scalars[2];

    if (num_full == 0) {        // 对应 full_buffers.empty()
        b->need_merge = 0;
        global_gpu_pool().deallocate(d_scalars);
        return;
    }
    if (num_valid == 0) {       // 对应 per_src.empty()
        b->need_merge = 0;
        global_gpu_pool().deallocate(d_scalars);
        return;
    }

    // 2) 规划：block_vs / new_deg / new_off / cur_off
    //    这些仅由 kernel 读写（host 不读），用 device-only 分配。
    uint_t*   block_vs = static_cast<uint_t*>(
        global_gpu_pool().allocate_device(m * sizeof(uint_t)));
    uint64_t* new_deg  = static_cast<uint64_t*>(
        global_gpu_pool().allocate_device(m * sizeof(uint64_t)));
    uint64_t* new_off  = static_cast<uint64_t*>(
        global_gpu_pool().allocate_device(m * sizeof(uint64_t)));
    uint64_t* delta_cursor = static_cast<uint64_t*>(
        global_gpu_pool().allocate_device(m * sizeof(uint64_t)));

    // 2a) 直接生成 block 中按顶点 ID 升序的顶点列表。
    k_fill_block_vs_sorted<<<grid_for(m), 256>>>(begin_v, m, block_vs);
    // 2b) 并行算 new_deg；2c) 单线程前缀和算 new_off / cur_off
    k_merge_deg<<<grid_for(m), 256>>>(
        b, nodes, n, m, block_vs, new_deg, force_all ? 1 : 0);
    k_merge_count_delta<<<b->num_buffers, 256>>>(
        b, nodes, begin_v, m, new_deg, force_all ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();
    k_merge_prefix<<<1, 1>>>(m, new_deg, new_off, &d_scalars[3]);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();
    uint64_t cur_off = d_scalars[3];

    auto next_pow2 = [](uint64_t x){ uint64_t p=1; while(p<x) p<<=1; return p; };

    uint64_t new_cap = b->capacity;
    if (cur_off > b->capacity) new_cap = next_pow2(cur_off);

    // 3) 分配新存储（device-only，对应 b->dests/weights）
    uint_t*   new_dests   = static_cast<uint_t*>(
        global_gpu_pool().allocate_device(new_cap * sizeof(uint_t)));
    uint32_t* new_weights = static_cast<uint32_t*>(
        global_gpu_pool().allocate_device(new_cap * sizeof(uint32_t)));

    // 4) 初始化 + 填充（在 GPU 上完成，保留原 dests 中非 TOMBSTONE 的边 + buffer 中的边）
    if (new_cap > 0) {
        int threads = 256;
        k_merge_init<<<grid_for(cur_off), threads>>>(
            new_dests, new_weights, cur_off);
        CUDA_CHECK(cudaGetLastError());
    }
    if (m > 0) {
        int threads = 256;
        int grid = (int)((m + threads - 1) / threads);
        k_merge_fill<<<grid, threads>>>(b, nodes, n, m, block_vs, new_deg, new_off,
                                        new_dests, new_weights, delta_cursor);
        k_merge_fill_delta<<<b->num_buffers, threads>>>(
            b, begin_v, m, delta_cursor, new_dests, new_weights,
            force_all ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }
    cudaDeviceSynchronize();

    // The complete old Base is now materialized in new_dests/new_weights.
    // Release it before requesting the final sorted Base so the buddy allocator
    // can reuse the same size class and compact does not need 2x Base memory.
    free_block_storage(b);

    // 5) Sort each vertex adjacency segment while carrying weights. This
    // restores exact binary-search membership after compaction.
    uint_t* sorted_dests = static_cast<uint_t*>(
        global_gpu_pool().allocate_device_base(new_cap * sizeof(uint_t)));
    uint32_t* sorted_weights = static_cast<uint32_t*>(
        global_gpu_pool().allocate_device_base(new_cap * sizeof(uint32_t)));
    uint64_t* segment_begin = static_cast<uint64_t*>(
        global_gpu_pool().allocate_device(m * sizeof(uint64_t)));
    uint64_t* segment_end = static_cast<uint64_t*>(
        global_gpu_pool().allocate_device(m * sizeof(uint64_t)));

    k_merge_init<<<grid_for(cur_off), 256>>>(
        sorted_dests, sorted_weights, cur_off);
    k_merge_segments<<<grid_for(m), 256>>>(
        m, block_vs, new_deg, new_off, segment_begin, segment_end,
        sorted_dests, sorted_weights);
    CUDA_CHECK(cudaGetLastError());

    void* sort_temp = nullptr;
    size_t sort_temp_bytes = 0;
    cub::DeviceSegmentedRadixSort::SortPairs(
        sort_temp, sort_temp_bytes,
        new_dests, sorted_dests,
        new_weights, sorted_weights,
        static_cast<int>(cur_off), static_cast<int>(m),
        segment_begin, segment_end,
        0, sizeof(uint_t) * 8);
    sort_temp = global_gpu_pool().allocate_device(sort_temp_bytes);
    cub::DeviceSegmentedRadixSort::SortPairs(
        sort_temp, sort_temp_bytes,
        new_dests, sorted_dests,
        new_weights, sorted_weights,
        static_cast<int>(cur_off), static_cast<int>(m),
        segment_begin, segment_end,
        0, sizeof(uint_t) * 8);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();

    // All readers of the old layout have finished. Publish starts only now;
    // otherwise adjacent threads could overwrite an end offset still in use.
    k_merge_publish_offsets<<<grid_for(m), 256>>>(
        nodes, block_vs, new_off, m);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();

    global_gpu_pool().deallocate_device(new_dests);
    global_gpu_pool().deallocate_device(new_weights);
    global_gpu_pool().deallocate_device(segment_begin);
    global_gpu_pool().deallocate_device(segment_end);
    global_gpu_pool().deallocate_device(sort_temp);

    // 6) Replace storage.
    b->dests = sorted_dests;
    if (store_weights) {
        b->weights = sorted_weights;
    } else {
        global_gpu_pool().deallocate_device_base(sorted_weights);
        b->weights = nullptr;
    }
    b->capacity = new_cap;
    b->used = cur_off;
    b->base_sorted = 1;

    global_gpu_pool().deallocate_device(block_vs);
    global_gpu_pool().deallocate_device(new_deg);
    global_gpu_pool().deallocate_device(new_off);
    global_gpu_pool().deallocate_device(delta_cursor);
    global_gpu_pool().deallocate(d_scalars);

    // 7) 回收满 buffer，保留未满 buffer
    std::vector<gpu_hash_t*> keep;
    for (uint32_t i = 0; i < b->num_buffers; ++i) {
        gpu_hash_t* h = b->buffers[i];
        if (h && h->capacity > 0 &&
            (h->count >= usable_hash_slots(h->capacity) ||
             (force_all && h->count > 0))) {
            free_hash_buffer(h);
        } else {
            keep.push_back(h);
        }
    }
    // 写回 buffers 数组
    for (uint32_t i = 0; i < (uint32_t)keep.size(); ++i) b->buffers[i] = keep[i];
    b->num_buffers = (uint32_t)keep.size();

    if (b->num_buffers == 0) {
        // Provision lazily from the next batch's counts. An empty full-size
        // replacement here wastes the first-batch arena on already-completed
        // blocks and defeats the precomputed capacity bound.
        b->need_merge = 0;
    } else {
        bool still = false;
        for (uint32_t i = 0; i < b->num_buffers; ++i) {
            if (b->buffers[i] && b->buffers[i]->count >=
                    usable_hash_slots(b->buffers[i]->capacity)) {
                still = true; break;
            }
        }
        b->need_merge = still ? 1 : 0;
    }

    cudaDeviceSynchronize();
}

bool gpu_orion::bulk_compact_blocks(
    const std::vector<uint32_t>& block_ids,
    const uint_t* batch_src,
    const uint_t* batch_dest,
    const uint32_t* batch_weight,
    const uint8_t* batch_inserted,
    uint64_t batch_size,
    const std::vector<uint8_t>& had_old_delta)
{
    if (block_ids.empty()) return true;
    NvtxRange compact_range("GPU update/bulk compact", 0xFFE15759u);
    using BulkClock = std::chrono::high_resolution_clock;
    auto bulk_ms = [](BulkClock::time_point begin,
                      BulkClock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    const auto bulk_t0 = BulkClock::now();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> selected(num_blocks, 0);
    for (uint32_t bid : block_ids) {
        if (bid < num_blocks && is_hot_block[bid] && blocks[bid])
            selected[bid] = 1;
    }

    const uint64_t vertices_per_block =
        orion_vertices_per_block(n, num_blocks);

    struct BlockPlan {
        uint32_t bid = 0;
        uint64_t packed_begin = 0;
        uint64_t vertex_begin = 0;
        uint_t first_vertex = 0;
        uint64_t used = 0;
        uint64_t capacity = 0;
        uint_t* new_dests = nullptr;
        uint32_t* new_weights = nullptr;
    };
    std::vector<BlockPlan> plans;
    std::vector<uint_t> vertex_ids;
    plans.reserve(block_ids.size());
    vertex_ids.reserve(block_ids.size() * vertices_per_block);

    bool sort_workspace_in_use = false;
    auto reclaim_idle_sort_workspace = [&]() {
        if (sort_workspace_in_use || !compact_sort_temp) return false;
        const size_t released = compact_sort_temp_bytes;
        cudaGetLastError();
        CUDA_CHECK(cudaFreeAsync(compact_sort_temp, 0));
        compact_sort_temp = nullptr;
        compact_sort_temp_bytes = 0;
        CUDA_CHECK(cudaStreamSynchronize(0));
        int device = 0;
        cudaMemPool_t pool = nullptr;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
        CUDA_CHECK(cudaMemPoolTrimTo(pool, 0));
        std::cout << "[Compact idle workspace reclaimed] released_bytes="
                  << released << "\n";
        return true;
    };
    auto alloc_async = [&](auto** ptr, size_t bytes) {
        cudaError_t status = cudaMallocAsync(reinterpret_cast<void**>(ptr), bytes, 0);
        if (status == cudaErrorMemoryAllocation && reclaim_idle_sort_workspace())
            status = cudaMallocAsync(reinterpret_cast<void**>(ptr), bytes, 0);
        if (status == cudaErrorMemoryAllocation) {
            size_t free_bytes = 0, total_bytes = 0;
            cudaMemGetInfo(&free_bytes, &total_bytes);
            std::cerr << "[Compact temporary allocation failed] requested_bytes="
                      << bytes << " device_free_bytes=" << free_bytes << "\n";
        }
        return status;
    };
    auto free_async = [](void* ptr) {
        return ptr ? cudaFreeAsync(ptr, 0) : cudaSuccess;
    };
    auto reserve_cub_temp = [&](void*& ptr, size_t& capacity,
                                size_t required) {
        if (required <= capacity) return;
        const size_t old_capacity = capacity;
        // CUB operations and these allocations all use stream 0. Queue the
        // release after the previous use and before allocating its replacement,
        // so the old workspace can be reused without a device-wide synchronize.
        // Reserve the requested size rather than doubling a multi-GiB buffer.
        if (ptr) {
            CUDA_CHECK(cudaFreeAsync(ptr, 0));
            ptr = nullptr;
            capacity = 0;
        }
        if (std::getenv("ORION_COMPACT_WORKSPACE_TRACE"))
            std::cout << "[Compact workspace growth] old_bytes=" << old_capacity
                      << " required_bytes=" << required
                      << " allocated_bytes=" << required
                      << " release_before_allocate=1\n";
        void* replacement = nullptr;
        cudaError_t allocation_status =
            cudaMallocAsync(&replacement, required, 0);
        if (allocation_status == cudaErrorMemoryAllocation) {
            // Stream ordering ends the old allocation's lifetime, but cached
            // pool pages may still prevent a larger replacement from fitting.
            // Reclaim completed free pages only on the allocation-failure path.
            cudaGetLastError();
            CUDA_CHECK(cudaStreamSynchronize(0));
            int device = 0;
            cudaMemPool_t pool = nullptr;
            CUDA_CHECK(cudaGetDevice(&device));
            CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
            uint64_t used = 0, reserved = 0;
            CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
            CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
            size_t free_before = 0, total = 0, free_after = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
            CUDA_CHECK(cudaMemPoolTrimTo(pool, 0));
            CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
            std::cout << "[Compact workspace pool retry] required_bytes=" << required
                      << " pool_used_bytes=" << used
                      << " pool_reserved_bytes=" << reserved
                      << " device_free_before_bytes=" << free_before
                      << " device_free_after_bytes=" << free_after << "\n";
            allocation_status = cudaMallocAsync(&replacement, required, 0);
        }
        if (allocation_status != cudaSuccess)
            std::cerr << "[Compact workspace allocation failed] old_bytes="
                      << old_capacity << " required_bytes=" << required
                      << " release_before_allocate=1\n";
        CUDA_CHECK(allocation_status);
        ptr = replacement;
        capacity = required;
    };

    for (uint32_t bid : block_ids) {
        if (bid >= num_blocks || !selected[bid]) continue;
        const uint_t begin_v = (uint_t)std::min<uint64_t>(
            n, (uint64_t)bid * vertices_per_block);
        const uint_t end_v = (uint_t)std::min<uint64_t>(
            n, (uint64_t)begin_v + vertices_per_block);
        if (begin_v >= end_v) continue;
        BlockPlan plan;
        plan.bid = bid;
        plan.vertex_begin = vertex_ids.size();
        plan.first_vertex = begin_v;
        for (uint_t v = begin_v; v < end_v; ++v)
            vertex_ids.push_back(v);
        plans.push_back(plan);
    }

    if (plans.empty()) return true;
    const uint64_t vertex_count = vertex_ids.size();
    const char* single_env = std::getenv("ORION_GPU_SINGLE_COMPACT");
    const bool single_direct = plans.size() == 1 && batch_size != 0 &&
        (!single_env || std::strcmp(single_env, "0") != 0);

    const char* plan_env = std::getenv("ORION_GPU_SINGLE_PLAN");
    const bool single_plan = single_direct &&
        (!plan_env || std::strcmp(plan_env, "0") != 0);
    if (vertex_count > static_cast<size_t>(INT_MAX)) return false;
    std::vector<uint64_t> plan_vertex_begin(plans.size() + 1);
    for (size_t i = 0; i < plans.size(); ++i)
        plan_vertex_begin[i] = plans[i].vertex_begin;
    plan_vertex_begin[plans.size()] = vertex_count;

    uint_t* d_vertex_ids = nullptr;
    uint64_t* d_packed_offsets = nullptr;
    uint64_t* d_lengths = nullptr;
    uint64_t* d_segment_begin = nullptr;
    uint64_t* d_segment_end = nullptr;
    uint32_t* d_plan_block_ids = nullptr;
    uint64_t* d_plan_vertex_begin = nullptr;
    uint64_t* d_plan_bounds = nullptr;
    uint_t* d_plan_first_vertex = nullptr;
    uint8_t* d_plan_direct = nullptr;
    int32_t* d_block_plan = nullptr;
    unsigned long long* d_fill_counts = nullptr;
    unsigned long long* d_base_counts = nullptr;
    int* d_invalid_fill = nullptr;
    uint_t* packed_dests_in = nullptr;
    uint_t* packed_dests_out = nullptr;
    uint32_t* packed_weights_in = nullptr;
    uint32_t* packed_weights_out = nullptr;
    void* sort_temp = nullptr;
    void* scan_temp = nullptr;
    void* inserted_scan_temp = nullptr;
    uint32_t* d_inserted_prefix = nullptr;
    uint32_t* d_source_prefix = nullptr;
    gpu_bulk_storage_plan_t* d_storage_plans = nullptr;

    CUDA_CHECK(alloc_async(&d_vertex_ids,
                           vertex_count * sizeof(uint_t)));
    CUDA_CHECK(alloc_async(&d_packed_offsets,
                           (vertex_count + 1) * sizeof(uint64_t)));
    CUDA_CHECK(alloc_async(&d_lengths,
                           (vertex_count + 1) * sizeof(uint64_t)));
    CUDA_CHECK(alloc_async(&d_plan_vertex_begin,
                           (plans.size() + 1) * sizeof(uint64_t)));
    CUDA_CHECK(alloc_async(&d_plan_bounds,
                           (plans.size() + 1) * sizeof(uint64_t)));
    constexpr int threads = 256;
    if (single_plan) {
        k_single_compact_plan<<<1,threads>>>(nodes, plans[0].first_vertex,
            vertex_count, d_vertex_ids, d_packed_offsets,
            d_plan_vertex_begin, d_plan_bounds);
        CUDA_CHECK(cudaGetLastError());
    } else {
    CUDA_CHECK(cudaMemcpy(d_vertex_ids, vertex_ids.data(),
                          vertex_count * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plan_vertex_begin, plan_vertex_begin.data(),
                          (plans.size() + 1) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice));

    k_bulk_compact_lengths<<<
        static_cast<int>((vertex_count + 1 + threads - 1) / threads),
        threads>>>(nodes, d_vertex_ids, vertex_count, d_lengths);
    CUDA_CHECK(cudaGetLastError());
    size_t scan_temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(
        scan_temp, scan_temp_bytes, d_lengths, d_packed_offsets,
        static_cast<int>(vertex_count + 1));
    reserve_cub_temp(compact_scan_temp, compact_scan_temp_bytes,
                     scan_temp_bytes);
    scan_temp = compact_scan_temp;
    cub::DeviceScan::ExclusiveSum(
        scan_temp, scan_temp_bytes, d_lengths, d_packed_offsets,
        static_cast<int>(vertex_count + 1));
    k_bulk_compact_plan_bounds<<<
        static_cast<int>((plans.size() + 1 + threads - 1) / threads),
        threads>>>(d_packed_offsets, d_plan_vertex_begin,
                   plans.size(), d_plan_bounds);
    CUDA_CHECK(cudaGetLastError());
    }
    std::vector<uint64_t> plan_bounds(plans.size() + 1);
    CUDA_CHECK(cudaMemcpy(plan_bounds.data(), d_plan_bounds,
                          (plans.size() + 1) * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    const uint64_t packed_cursor = plan_bounds.back();
    if (packed_cursor > static_cast<uint64_t>(INT_MAX)) {
        CUDA_CHECK(free_async(d_vertex_ids));
        CUDA_CHECK(free_async(d_packed_offsets));
        CUDA_CHECK(free_async(d_lengths));
        CUDA_CHECK(free_async(d_plan_vertex_begin));
        CUDA_CHECK(free_async(d_plan_bounds));
        return false;
    }
    for (size_t i = 0; i < plans.size(); ++i) {
        plans[i].packed_begin = plan_bounds[i];
        plans[i].used = plan_bounds[i + 1] - plan_bounds[i];
        // Base adjacency is immutable between compactions; subsequent inserts
        // go to the delta hash. Keeping spare base capacity only increases
        // materialization, migration and residency cost.
        plans[i].capacity = base_capacity_for_used(plans[i].used);
    }
    const auto plan_t1 = BulkClock::now();

    CUDA_CHECK(alloc_async(&d_segment_begin,
                           vertex_count * sizeof(uint64_t)));
    CUDA_CHECK(alloc_async(&d_segment_end,
                           vertex_count * sizeof(uint64_t)));
    CUDA_CHECK(alloc_async(&d_plan_block_ids,
                           plans.size() * sizeof(uint32_t)));
    CUDA_CHECK(alloc_async(&d_plan_first_vertex,
                           plans.size() * sizeof(uint_t)));
    CUDA_CHECK(alloc_async(&d_plan_direct,
                           plans.size() * sizeof(uint8_t)));
    CUDA_CHECK(alloc_async(&d_block_plan,
                           num_blocks * sizeof(int32_t)));
    CUDA_CHECK(alloc_async(&d_fill_counts,
                           vertex_count * sizeof(unsigned long long)));
    CUDA_CHECK(alloc_async(&d_base_counts,
                           vertex_count * sizeof(unsigned long long)));
    CUDA_CHECK(alloc_async(&d_invalid_fill, sizeof(int)));
    if (batch_size != 0 && !single_direct) {
        // CUB's item count is signed int; batch-local ranks fit in uint32_t.
        if (batch_size > static_cast<uint64_t>(INT_MAX))
            throw std::runtime_error("GPU compact batch exceeds CUB item limit");
        CUDA_CHECK(alloc_async(&d_inserted_prefix,
                               batch_size * sizeof(uint32_t)));
        CUDA_CHECK(alloc_async(&d_source_prefix, n * sizeof(uint32_t)));
    }
    CUDA_CHECK(alloc_async(&packed_dests_in,
                           packed_cursor * sizeof(uint_t)));
    CUDA_CHECK(alloc_async(&packed_dests_out,
                           packed_cursor * sizeof(uint_t)));
    if (store_weights) {
        CUDA_CHECK(alloc_async(&packed_weights_in,
                               packed_cursor * sizeof(uint32_t)));
        CUDA_CHECK(alloc_async(&packed_weights_out,
                               packed_cursor * sizeof(uint32_t)));
    }

    std::vector<uint32_t> plan_block_ids(plans.size());
    std::vector<uint_t> plan_first_vertex(plans.size());
    std::vector<uint8_t> plan_direct(plans.size(), 0);
    std::vector<int32_t> block_plan(num_blocks, -1);
    for (size_t i = 0; i < plans.size(); ++i) {
        plan_block_ids[i] = plans[i].bid;
        plan_first_vertex[i] = plans[i].first_vertex;
        const bool has_old_delta =
            plans[i].bid < had_old_delta.size() &&
            had_old_delta[plans[i].bid];
        // plan_direct only controls whether historical Delta is packed.
        // Incoming direct-batch edges are packed for every selected Block.
        plan_direct[i] = has_old_delta ? 0 : 1;
        block_plan[plans[i].bid] = static_cast<int32_t>(i);
    }
    CUDA_CHECK(cudaMemcpy(d_plan_block_ids, plan_block_ids.data(),
                          plans.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plan_first_vertex, plan_first_vertex.data(),
                          plans.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plan_direct, plan_direct.data(),
                          plans.size() * sizeof(uint8_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_block_plan, block_plan.data(),
                          num_blocks * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    if (batch_size != 0 && !single_direct) {
        size_t inserted_scan_bytes = 0;
        cub::DeviceScan::ExclusiveSum(
            inserted_scan_temp, inserted_scan_bytes,
            batch_inserted, d_inserted_prefix, static_cast<int>(batch_size));
        reserve_cub_temp(compact_inserted_scan_temp,
                         compact_inserted_scan_temp_bytes,
                         inserted_scan_bytes);
        inserted_scan_temp = compact_inserted_scan_temp;
        cub::DeviceScan::ExclusiveSum(
            inserted_scan_temp, inserted_scan_bytes,
            batch_inserted, d_inserted_prefix, static_cast<int>(batch_size));
        k_bulk_mark_source_prefix<<<
            static_cast<int>((batch_size + threads - 1) / threads), threads>>>(
            batch_src, d_inserted_prefix, batch_size, n, d_source_prefix);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemset(d_fill_counts, 0,
                          vertex_count * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_invalid_fill, 0, sizeof(int)));
    k_bulk_compact_segments<<<
        static_cast<int>((vertex_count + threads - 1) / threads), threads>>>(
        nodes, d_vertex_ids, d_packed_offsets, vertex_count,
        d_segment_begin, d_segment_end);
    CUDA_CHECK(cudaGetLastError());
    const auto setup_t1 = BulkClock::now();

    const uint64_t warp_threads = vertex_count * 32ull;
    const int pack_grid =
        static_cast<int>((warp_threads + threads - 1) / threads);
    k_bulk_compact_pack_base<<<pack_grid, threads>>>(
        blocks, nodes, n, d_vertex_ids, d_packed_offsets, d_fill_counts,
        vertex_count, packed_dests_in, packed_weights_in);
    CUDA_CHECK(cudaGetLastError());
    // Historical-Delta compaction sorts only the Delta suffix, so it needs
    // the Base-only count before pack_delta advances fill_counts.
    if (batch_size == 0) {
        CUDA_CHECK(cudaMemcpy(d_base_counts, d_fill_counts,
                              vertex_count * sizeof(unsigned long long),
                              cudaMemcpyDeviceToDevice));
    }
    k_bulk_compact_pack_delta<<<static_cast<int>(plans.size()), threads>>>(
        blocks, nodes, d_plan_block_ids, d_plan_vertex_begin,
        d_plan_first_vertex, d_packed_offsets, d_fill_counts,
        d_plan_direct, plans.size(), packed_dests_in, packed_weights_in);
    CUDA_CHECK(cudaGetLastError());
    if (batch_size != 0) {
        // Incoming batch edges follow both Base and historical Delta.
        CUDA_CHECK(cudaMemcpy(d_base_counts, d_fill_counts,
                              vertex_count * sizeof(unsigned long long),
                              cudaMemcpyDeviceToDevice));
    }
    const char* pack_env = std::getenv("ORION_GPU_SINGLE_PACK_CTA");
    const bool single_cta = single_direct &&
        (!pack_env || std::strcmp(pack_env, "0") != 0);
    if (single_cta) {
        k_single_compact_pack_batch_cta<<<vertex_count, threads>>>(
            d_vertex_ids, vertex_count, batch_src, batch_dest, batch_weight,
            batch_inserted, batch_size, d_packed_offsets, d_base_counts,
            d_fill_counts, packed_dests_in, packed_weights_in);
        CUDA_CHECK(cudaGetLastError());
    } else if (single_direct) {
        k_single_compact_pack_batch<<<pack_grid, threads>>>(
            d_vertex_ids, vertex_count, batch_src, batch_dest, batch_weight,
            batch_inserted, batch_size, d_packed_offsets, d_base_counts,
            d_fill_counts, packed_dests_in, packed_weights_in);
        CUDA_CHECK(cudaGetLastError());
    } else if (batch_size != 0) {
        k_bulk_pack_sorted_batch<<<
            static_cast<int>((batch_size + threads - 1) / threads), threads>>>(
            nodes, batch_src, batch_dest, batch_weight, batch_inserted,
            d_inserted_prefix, d_source_prefix, batch_size,
            d_block_plan, d_plan_vertex_begin, d_plan_first_vertex,
            d_packed_offsets, d_base_counts, d_fill_counts,
            packed_dests_in, packed_weights_in);
        CUDA_CHECK(cudaGetLastError());
    }

    k_bulk_compact_validate_fill<<<
        static_cast<int>((vertex_count + threads - 1) / threads), threads>>>(
        nodes, d_vertex_ids, d_fill_counts, vertex_count, d_invalid_fill);
    CUDA_CHECK(cudaGetLastError());
    int invalid_fill = 0;
    CUDA_CHECK(cudaMemcpy(&invalid_fill, d_invalid_fill, sizeof(int),
                          cudaMemcpyDeviceToHost));
    if (invalid_fill) {
        const uint64_t bad = static_cast<uint64_t>(invalid_fill - 1);
        uint_t bad_vertex = 0;
        unsigned long long packed_count = 0;
        gpu_vertex_t bad_node = {};
        CUDA_CHECK(cudaMemcpy(&bad_vertex, d_vertex_ids + bad,
                              sizeof(bad_vertex), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&packed_count, d_fill_counts + bad,
                              sizeof(packed_count), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bad_node, nodes + bad_vertex,
                              sizeof(bad_node), cudaMemcpyDeviceToHost));
        std::cerr << "[GPU bulk compact] packed live-edge count mismatch"
                  << " vertex=" << bad_vertex
                  << " packed=" << packed_count
                  << " degree=" << bad_node.degree << "\n";
        CUDA_CHECK(free_async(d_vertex_ids));
        CUDA_CHECK(free_async(d_packed_offsets));
        CUDA_CHECK(free_async(d_lengths));
        CUDA_CHECK(free_async(d_segment_begin));
        CUDA_CHECK(free_async(d_segment_end));
        CUDA_CHECK(free_async(d_plan_block_ids));
        CUDA_CHECK(free_async(d_plan_vertex_begin));
        CUDA_CHECK(free_async(d_plan_bounds));
        CUDA_CHECK(free_async(d_plan_first_vertex));
        CUDA_CHECK(free_async(d_plan_direct));
        CUDA_CHECK(free_async(d_block_plan));
        CUDA_CHECK(free_async(d_fill_counts));
        CUDA_CHECK(free_async(d_base_counts));
        CUDA_CHECK(free_async(d_invalid_fill));
        CUDA_CHECK(free_async(d_inserted_prefix));
        CUDA_CHECK(free_async(d_source_prefix));
        CUDA_CHECK(free_async(packed_dests_in));
        CUDA_CHECK(free_async(packed_dests_out));
        CUDA_CHECK(free_async(packed_weights_in));
        CUDA_CHECK(free_async(packed_weights_out));
        return false;
    }
    // Prefix arrays are only consumed while packing incoming edges. Retire
    // them before growing the sorting workspace, on the same ordered stream.
    CUDA_CHECK(free_async(d_inserted_prefix));
    d_inserted_prefix = nullptr;
    CUDA_CHECK(free_async(d_source_prefix));
    d_source_prefix = nullptr;
    const auto pack_t1 = BulkClock::now();

    k_merge_init<<<static_cast<int>((packed_cursor + threads - 1) / threads),
                   threads>>>(
        packed_dests_out, packed_weights_out, packed_cursor);
    CUDA_CHECK(cudaGetLastError());

    int dest_bits = 1;
    for (uint64_t max_dest = n > 0 ? n - 1 : 0;
         max_dest >>= 1; ++dest_bits) {}
    dest_bits = std::min(dest_bits, static_cast<int>(sizeof(uint_t) * 8));
    // Direct plans already contain two sorted runs. Graph size alone is not
    // a reason to re-sort them: the old 128M crossover sent dense graphs to
    // full radix sorting. Keep the existing INT_MAX packed-size safety bound
    // and retain the override for experiments. Mixed plans still use CUB.
    uint64_t merge_path_max = static_cast<uint64_t>(INT_MAX);
    if (const char* env = std::getenv("ORION_GPU_MERGE_PATH_MAX"))
        merge_path_max = std::strtoull(env, nullptr, 10);
    const bool all_direct =
        std::find(plan_direct.begin(), plan_direct.end(), uint8_t{0}) ==
        plan_direct.end();
    bool use_merge_path = all_direct && packed_cursor <= merge_path_max;
    // Backward-compatible force/experiment knob used by earlier benchmarks.
    if (const char* env = std::getenv("ORION_GPU_MERGE_PATH_MIN"))
        use_merge_path =
            all_direct &&
            packed_cursor >= std::strtoull(env, nullptr, 10);
    // A rollover contains an already sorted Base and an unordered Delta.
    // Sorting the entire packed adjacency repeats work done for Base.
    const bool sorted_base_for_delta = std::all_of(
        plans.begin(), plans.end(), [&](const BlockPlan& plan) {
            return blocks[plan.bid]->base_sorted != 0;
        });
    const bool sort_delta_then_merge =
        !all_direct && batch_size == 0 && sorted_base_for_delta;
    if (sort_delta_then_merge) {
        k_bulk_compact_delta_segments<<<
            static_cast<int>((vertex_count + threads - 1) / threads),
            threads>>>(nodes, d_vertex_ids, d_packed_offsets,
                       d_base_counts, vertex_count,
                       d_segment_begin, d_segment_end);
        CUDA_CHECK(cudaGetLastError());
    }
    sort_workspace_in_use = true;
    if (use_merge_path) {
        // Distribute substantial skewed segments across more CTAs; retain
        // the existing 8-CTA launch for tiny compactions.
        unsigned int merge_ctas_per_plan =
            packed_cursor >= 262144 ? 32 : 8;
        if (const char* env =
                std::getenv("ORION_GPU_MERGE_CTAS_PER_PLAN")) {
            merge_ctas_per_plan = static_cast<unsigned int>(
                std::max<uint64_t>(
                    1, std::min<uint64_t>(
                           32, std::strtoull(env, nullptr, 10))));
        }
        k_bulk_compact_merge_direct_warp<<<
            dim3(static_cast<unsigned int>(plans.size()),
                 merge_ctas_per_plan),
            threads>>>(
            nodes, d_vertex_ids, d_packed_offsets, d_base_counts,
            d_plan_vertex_begin, plans.size(),
            packed_dests_in, packed_weights_in,
            packed_dests_out, packed_weights_out);
        CUDA_CHECK(cudaGetLastError());
    } else {
        // Bound CUB scratch by sorting contiguous groups of complete blocks.
        // Existing packed buffers and segment descriptors are reused.
        auto sort_group = [&](size_t first, size_t last, void* workspace,
                              size_t& bytes) {
            const uint64_t origin = plan_bounds[first];
            const int count = static_cast<int>(plan_bounds[last] - origin);
            const uint64_t vertex_begin = plan_vertex_begin[first];
            const int segments = static_cast<int>(
                plan_vertex_begin[last] - vertex_begin);
            using Offsets = cub::TransformInputIterator<
                uint64_t, RelativeCompactOffset, const uint64_t*>;
            Offsets begins(d_segment_begin + vertex_begin,
                           RelativeCompactOffset{origin});
            Offsets ends(d_segment_end + vertex_begin,
                         RelativeCompactOffset{origin});
            if (store_weights) {
                CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
                    workspace, bytes, packed_dests_in + origin,
                    packed_dests_out + origin, packed_weights_in + origin,
                    packed_weights_out + origin, count, segments,
                    begins, ends, 0, dest_bits));
            } else {
                CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortKeys(
                    workspace, bytes, packed_dests_in + origin,
                    packed_dests_out + origin, count, segments,
                    begins, ends, 0, dest_bits));
            }
        };
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        size_t scratch_budget = free_bytes + compact_sort_temp_bytes;
        if (const char* limit = std::getenv("ORION_COMPACT_SORT_MAX_BYTES"))
            scratch_budget = std::min(scratch_budget,
                static_cast<size_t>(std::strtoull(limit, nullptr, 10)));
        size_t first = 0;
        size_t groups = 0;
        while (first < plans.size()) {
            size_t last = plans.size();
            size_t required = 0;
            sort_group(first, last, nullptr, required);
            while (required > scratch_budget && last > first + 1) {
                last = first + (last - first) / 2;
                sort_group(first, last, nullptr, required);
            }
            reserve_cub_temp(compact_sort_temp, compact_sort_temp_bytes,
                             required);
            sort_group(first, last, compact_sort_temp, required);
            first = last;
            ++groups;
        }
        if (groups > 1)
            std::cout << "[Compact grouped sort] groups=" << groups
                      << " scratch_budget_bytes=" << scratch_budget << "\n";
        if (sort_delta_then_merge) {
            k_bulk_compact_copy_base<<<
                static_cast<int>(vertex_count), threads>>>(
                d_packed_offsets, d_base_counts, vertex_count,
                packed_dests_in, packed_weights_in,
                packed_dests_out, packed_weights_out);
            CUDA_CHECK(cudaGetLastError());
            unsigned int delta_ctas = packed_cursor >= 262144 ? 32 : 8;
            if (const char* env = std::getenv("ORION_GPU_DELTA_MERGE_CTAS"))
                delta_ctas = static_cast<unsigned int>(
                    std::max(1, std::min(32, std::atoi(env))));
            k_bulk_compact_merge_direct_warp<<<
                dim3(static_cast<unsigned int>(plans.size()), delta_ctas),
                threads>>>(
                nodes, d_vertex_ids, d_packed_offsets, d_base_counts,
                d_plan_vertex_begin, plans.size(),
                packed_dests_out, packed_weights_out,
                packed_dests_in, packed_weights_in);
            CUDA_CHECK(cudaGetLastError());
            std::swap(packed_dests_in, packed_dests_out);
            std::swap(packed_weights_in, packed_weights_out);
        }
    }
    k_bulk_compact_set_sentinels<<<
        static_cast<int>((vertex_count + threads - 1) / threads), threads>>>(
        d_vertex_ids, d_packed_offsets, vertex_count,
        packed_dests_out, packed_weights_out);
    CUDA_CHECK(cudaGetLastError());
    // Materialization only reads the sorted output. Releasing the input before
    // the existing synchronization lets the async pool return unused pages
    // before the Base allocator requests replacement adjacency storage.
    CUDA_CHECK(free_async(packed_dests_in));
    packed_dests_in = nullptr;
    CUDA_CHECK(free_async(packed_weights_in));
    packed_weights_in = nullptr;
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto sort_t1 = BulkClock::now();
    sort_workspace_in_use = false;

    std::vector<gpu_bulk_storage_plan_t> storage_plans(plans.size());
    uint64_t max_storage_capacity = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        auto& plan = plans[i];
        // Base and Delta have already been packed into packed_dests_out. Free
        // the old Base first, then satisfy the replacement from the matching
        // buddy class whenever its capacity is unchanged.
        free_block_storage(blocks[plan.bid]);
        plan.new_dests = static_cast<uint_t*>(
            global_gpu_pool().allocate_device_base(
                plan.capacity * sizeof(uint_t)));
        plan.new_weights = store_weights
            ? static_cast<uint32_t*>(
                  global_gpu_pool().allocate_device_base(
                      plan.capacity * sizeof(uint32_t)))
            : nullptr;
        if (!plan.new_dests || (store_weights && !plan.new_weights)) {
            if (reclaim_idle_sort_workspace()) {
                if (!plan.new_dests)
                    plan.new_dests = static_cast<uint_t*>(
                        global_gpu_pool().allocate_device_base(
                            plan.capacity * sizeof(uint_t)));
                if (store_weights && !plan.new_weights)
                    plan.new_weights = static_cast<uint32_t*>(
                        global_gpu_pool().allocate_device_base(
                            plan.capacity * sizeof(uint32_t)));
            }
        }
        if (!plan.new_dests || (store_weights && !plan.new_weights)) {
            std::cerr << "[GPU bulk compact] async storage allocation failed"
                      << " block=" << plan.bid
                      << " capacity=" << plan.capacity << "\n";
            return false;
        }
        storage_plans[i] = {plan.new_dests, plan.new_weights,
                            plan.capacity, plan.used, plan.packed_begin};
        max_storage_capacity = std::max(max_storage_capacity, plan.capacity);
    }
    CUDA_CHECK(alloc_async(&d_storage_plans,
                           plans.size() * sizeof(gpu_bulk_storage_plan_t)));
    CUDA_CHECK(cudaMemcpy(d_storage_plans, storage_plans.data(),
                          plans.size() * sizeof(gpu_bulk_storage_plan_t),
                          cudaMemcpyHostToDevice));
    const unsigned int storage_ctas_per_plan =
        static_cast<unsigned int>(std::min<uint64_t>(
            32, (max_storage_capacity + threads - 1) / threads));
    k_bulk_compact_materialize<<<
        dim3(static_cast<unsigned int>(plans.size()), storage_ctas_per_plan),
        threads>>>(
        d_storage_plans, plans.size(), packed_dests_out, packed_weights_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto storage_t1 = BulkClock::now();

    k_bulk_compact_update_nodes_by_plan<<<
        static_cast<int>(plans.size()), threads>>>(
        nodes, d_vertex_ids, d_packed_offsets,
        d_plan_vertex_begin, d_plan_bounds, plans.size());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto nodes_t1 = BulkClock::now();

    for (auto& plan : plans) {
        gpu_block_t* b = blocks[plan.bid];
        for (uint32_t i = 0; i < b->num_buffers; ++i)
            free_hash_buffer(b->buffers[i]);
        b->num_buffers = 0;
        b->dests = plan.new_dests;
        b->weights = plan.new_weights;
        b->capacity = plan.capacity;
        b->used = plan.used;
        b->need_merge = 0;
        b->base_sorted = 1;
    }

    CUDA_CHECK(free_async(d_vertex_ids));
    CUDA_CHECK(free_async(d_packed_offsets));
    CUDA_CHECK(free_async(d_lengths));
    CUDA_CHECK(free_async(d_segment_begin));
    CUDA_CHECK(free_async(d_segment_end));
    CUDA_CHECK(free_async(d_plan_block_ids));
    CUDA_CHECK(free_async(d_plan_vertex_begin));
    CUDA_CHECK(free_async(d_plan_bounds));
    CUDA_CHECK(free_async(d_plan_first_vertex));
    CUDA_CHECK(free_async(d_plan_direct));
    CUDA_CHECK(free_async(d_block_plan));
    CUDA_CHECK(free_async(d_fill_counts));
    CUDA_CHECK(free_async(d_base_counts));
    CUDA_CHECK(free_async(d_invalid_fill));
    CUDA_CHECK(free_async(d_inserted_prefix));
    CUDA_CHECK(free_async(d_source_prefix));
    CUDA_CHECK(free_async(packed_dests_in));
    CUDA_CHECK(free_async(packed_dests_out));
    CUDA_CHECK(free_async(packed_weights_in));
    CUDA_CHECK(free_async(packed_weights_out));
    CUDA_CHECK(free_async(d_storage_plans));
    const auto bulk_t1 = BulkClock::now();
    std::cout << "[GPU bulk compact PROF] blocks=" << plans.size()
              << " single_direct=" << single_direct
              << " single_plan=" << single_plan << " pack_cta=" << single_cta
              << " vertices=" << vertex_count
              << " packed_items=" << packed_cursor
              << " plan=" << bulk_ms(bulk_t0, plan_t1) << "ms"
              << " setup=" << bulk_ms(plan_t1, setup_t1) << "ms"
              << " pack=" << bulk_ms(setup_t1, pack_t1) << "ms"
              << (use_merge_path ? " merge_path=" :
                  sort_delta_then_merge ? " delta_sort_merge=" : " sort=")
              << bulk_ms(pack_t1, sort_t1) << "ms"
              << " storage=" << bulk_ms(sort_t1, storage_t1) << "ms"
              << " nodes=" << bulk_ms(storage_t1, nodes_t1) << "ms"
              << " reclaim=" << bulk_ms(nodes_t1, bulk_t1) << "ms"
              << " total=" << bulk_ms(bulk_t0, bulk_t1) << "ms\n";
    return true;
}

// ---------------- 主入口：批量插入 ----------------
UpdateBatchResult gpu_orion::insert_edge_batch_gpu(
    uint_t* d_src, uint_t* d_dest, uint32_t* d_weight, uint64_t batch_size,
    const std::vector<unsigned int>* h_block_counts_hint,
    std::atomic<bool>* host_setup_ready)
{
    NvtxRange batch_range("GPU update/insert batch", 0xFFF28E2Bu);
    UpdateBatchResult result;
    result.requested = batch_size;
#ifdef ORION_GPU_FAST_APPEND
    result.strategy = UpdateStrategy::FastAppend;
#else
    result.strategy = UpdateStrategy::DirectHash;
#endif
    if (batch_size == 0) return result;
    auto batch_start = std::chrono::high_resolution_clock::now();
    delta_entries_upper_bound += std::min<uint64_t>(
        batch_size, UINT64_MAX - delta_entries_upper_bound);
    const bool may_build_delta_index =
        delta_entries_upper_bound >= delta_index_total_min_entries();
    prepared_update_buffers_ready = false;

    std::vector<unsigned int> local_block_counts;
    const std::vector<unsigned int>* h_block_counts =
        h_block_counts_hint;
    if (h_block_counts_hint) {
        // Borrow the prepared routing counts. Copying this vector can suffer
        // allocator latency while a large pinned staging buffer is resident.
    } else {
        local_block_counts.resize(num_blocks);
        h_block_counts = &local_block_counts;
    }
    const auto counts_ready = std::chrono::high_resolution_clock::now();
    std::vector<uint32_t> touched_blocks;
    touched_blocks.reserve(num_blocks);
    auto refresh_touched_blocks = [&]() {
        touched_blocks.clear();
        for (uint32_t bid = 0; bid < num_blocks; ++bid)
            if ((*h_block_counts)[bid]) touched_blocks.push_back(bid);
    };

    struct BufferPlan {
        gpu_block_t* b;
        uint32_t slot_idx;
        uint64_t cap;
        gpu_hash_t* old_empty;
        bool append;
    };

    std::vector<uint8_t> direct_block_flags(num_blocks, 0);

    auto ensure_buffer_array_capacity = [&](gpu_block_t* b, uint32_t need) {
        if (need <= b->buffers_cap) return;
        uint32_t newcap = std::max<uint32_t>(4, b->buffers_cap * 2);
        while (newcap < need) newcap *= 2;
        gpu_hash_t** newbufs = static_cast<gpu_hash_t**>(
            global_gpu_pool().allocate(newcap * sizeof(gpu_hash_t*)));
        for (uint32_t i = 0; i < b->num_buffers; ++i)
            newbufs[i] = b->buffers[i];
        if (b->buffers) global_gpu_pool().deallocate(b->buffers);
        b->buffers = newbufs;
        b->buffers_cap = newcap;
    };

    auto ensure_buffers_bulk = [&]() {
        std::vector<BufferPlan> plans;
        plans.reserve(1024);

        for (uint32_t i : touched_blocks) {
            if (!is_hot_block[i] ||
                direct_block_flags[i]) continue;
            gpu_block_t* b = blocks[i];
            if (!b) continue;

            const uint64_t desired_cap = hash_buffer_size;
            const uint64_t incoming = (*h_block_counts)[i];

            if (b->num_buffers == 0) {
                ensure_buffer_array_capacity(b, 1);
                plans.push_back({b, 0, desired_cap, nullptr, true});
            } else {
                gpu_hash_t* target = b->buffers[b->num_buffers - 1];
                if (target->count == 0 &&
                    target->capacity < desired_cap) {
                    plans.push_back({b, b->num_buffers - 1, desired_cap, target, false});
                } else if (b->num_buffers == 1) {
                    const uint64_t used = target->count;
                    const uint64_t usable = usable_hash_slots(target->capacity);
                    const uint64_t remaining = used < usable ? usable - used : 0;
                    if (incoming > remaining &&
                        incoming <= remaining + usable_hash_slots(desired_cap)) {
                        ensure_buffer_array_capacity(b, 2);
                        plans.push_back({b, 1, desired_cap, nullptr, true});
                    }
                }
            }
        }

        if (plans.empty()) return;

        for (const auto& p : plans) {
            if (p.old_empty) free_hash_buffer(p.old_empty);
            bool needs_init = false;
            uint32_t* dense_indices = nullptr;
            gpu_hash_slot_t* slots =
                acquire_update_slice(p.cap, &needs_init, &dense_indices);
            if (needs_init) {
                int threads = 256;
                int grid = (int)((p.cap + threads - 1) / threads);
                k_init_hash_buffer<<<grid, threads>>>(slots, p.cap);
                CUDA_CHECK(cudaGetLastError());
            }
            gpu_hash_t* h = static_cast<gpu_hash_t*>(
                global_gpu_pool().allocate(sizeof(gpu_hash_t)));
            h->capacity = p.cap;
            h->count = 0;
            h->dense_sorted_count = 0;
            h->dense_sorted = 1;
            h->owns_slots = 0;
            h->slots = slots;
            h->weights = store_weights
                ? static_cast<uint32_t*>(
                      global_gpu_pool().allocate_device(
                          p.cap * sizeof(uint32_t)))
                : nullptr;
            h->dense_indices = dense_indices;
            p.b->buffers[p.slot_idx] = h;
            if (p.append) p.b->num_buffers += 1;
        }
    };

    // d_done_buf / d_any_failed are persistent class members — grown lazily to
    // avoid cudaMalloc/cudaFree on every batch call (cudaFree can trigger an
    // implicit device sync which costs ~15ms per call).
    if (d_done_buf_cap < batch_size) {
        if (d_done_buf) CUDA_CHECK(cudaFree(d_done_buf));
        if (d_inserted_buf) CUDA_CHECK(cudaFree(d_inserted_buf));
        CUDA_CHECK(cudaMalloc(&d_done_buf, batch_size * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_inserted_buf,
                              batch_size * sizeof(uint8_t)));
        d_done_buf_cap = batch_size;
    }
    const auto done_capacity_ready =
        std::chrono::high_resolution_clock::now();
    uint64_t small_fast_max = 131072;
    if (const char* env = std::getenv("ORION_GPU_SMALL_FAST_MAX"))
        small_fast_max = std::strtoull(env, nullptr, 10);
    bool try_small_fast = batch_size <= small_fast_max &&
        h_block_counts_hint && h_block_counts_hint->size() >= num_blocks;
    if (!try_small_fast) {
        CUDA_CHECK(cudaMemset(d_done_buf, 0,
                              batch_size * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(d_inserted_buf, 0,
                              batch_size * sizeof(uint8_t)));
    }
    const auto done_zero_enqueued =
        std::chrono::high_resolution_clock::now();
    // Async submission avoids the host-blocking memset API on this stream.
    const bool async_reset = std::getenv("ORION_UPDATE_ASYNC_RESET") &&
        std::strcmp(std::getenv("ORION_UPDATE_ASYNC_RESET"), "0") != 0;
    if (async_reset)
        CUDA_CHECK(cudaMemsetAsync(d_update_counters, 0,
                                   5 * sizeof(unsigned long long), 0));
    else
        CUDA_CHECK(cudaMemset(d_update_counters, 0,
                              5 * sizeof(unsigned long long)));
    const auto persistent_setup_done =
        std::chrono::high_resolution_clock::now();

    bool fast_partial_retry = false;
    if (try_small_fast) {
        const bool snapshot_fast_index = may_build_delta_index && batch_size > 2048 &&
            (!std::getenv("ORION_FAST_INDEX_SNAPSHOT") ||
             std::strcmp(std::getenv("ORION_FAST_INDEX_SNAPSHOT"), "0") != 0);
        // Use the exact per-block count even for tiny batches.  Falling back
        // to batch_size makes every touched block reserve space for the whole
        // batch and causes later batches to leave the fast path prematurely.
        CUDA_CHECK(cudaMemcpyAsync(
            d_block_counts_buf, h_block_counts_hint->data(),
            num_blocks * sizeof(unsigned int), cudaMemcpyHostToDevice));
        const unsigned int* fast_block_counts = d_block_counts_buf;
        if (host_setup_ready)
            host_setup_ready->store(true, std::memory_order_release);
        auto small_kernel_begin =
            std::chrono::high_resolution_clock::now();
        h_small_result[4] = 0;
        std::atomic_thread_fence(std::memory_order_release);
        // Preserve the tiny-batch launch; medium batches benefit from more
        // resident warps per CTA. The strict cooperative preflight stays intact.
        int small_threads = batch_size > 16384 ? 128 : 32;
        if (const char* env = std::getenv("ORION_UPDATE_CTA_THREADS")) {
            const int requested = std::atoi(env);
            if (requested == 32 || requested == 64 || requested == 128 || requested == 256)
                small_threads = requested;
        }
        const int small_grid = static_cast<int>(
            std::min<uint64_t>(batch_size <= 16384 ? 64 : 256,
                               (batch_size + small_threads - 1) / small_threads));
        void* small_args[] = {
            &blocks, &nodes, &is_hot_block,
            &d_src, &d_dest, &d_weight, &batch_size, &n,
            &d_done_buf, &d_inserted_buf, &d_update_counters,
            &d_small_result, &fast_block_counts, &num_blocks};
        const bool tiny_batch = batch_size <= 2048 && batch_size < num_blocks;
        const void* small_kernel = tiny_batch
            ? reinterpret_cast<const void*>(k_insert_tiny_strict)
            : reinterpret_cast<const void*>(k_insert_small_strict);
        CUDA_CHECK(cudaLaunchCooperativeKernel(small_kernel,
            dim3(small_grid), dim3(small_threads), small_args));
        if (snapshot_fast_index) {
            k_snapshot_single_delta<<<(num_blocks + 255) / 256, 256>>>(
                blocks, is_hot_block, fast_block_counts, num_blocks,
                d_update_counters, d_small_hash_snapshot);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(h_small_hash_snapshot,
                d_small_hash_snapshot, num_blocks * sizeof(gpu_hash_snapshot_t),
                cudaMemcpyDeviceToHost));
        }
        // Waiting on a mapped host flag makes completion depend on a
        // GPU-to-CPU system-scope write becoming visible over PCIe. For tiny
        // batches that propagation dominates the actual insertion. Stream
        // completion provides the same visibility guarantee and lets the
        // CUDA driver use its low-latency completion path.
        CUDA_CHECK(cudaStreamSynchronize(0));
        std::atomic_thread_fence(std::memory_order_acquire);
        unsigned long long small_result[4] = {
            h_small_result[0], h_small_result[1],
            h_small_result[2], h_small_result[3]};
        auto small_kernel_done =
            std::chrono::high_resolution_clock::now();
        if (small_result[3] == 0) {
            result.inserted = small_result[0];
            result.updated = small_result[1];
            result.rejected = small_result[2];
            double small_index_ms = 0.0;
            if (may_build_delta_index && batch_size > 2048) {
                refresh_touched_blocks();
                small_index_ms = build_gpu_delta_source_index(
                    blocks, is_hot_block, num_blocks, n, touched_blocks,
                    delta_index_keys_in, delta_index_keys_out,
                    delta_index_values_out, delta_index_merge_out,
                    delta_index_segment_offsets,
                    delta_index_segment_capacity,
                    delta_index_segments, delta_index_segments_capacity,
                    delta_index_item_capacity,
                    delta_index_sort_temp, delta_index_sort_temp_bytes,
                    snapshot_fast_index ? h_small_hash_snapshot : nullptr);
            }
            result.kernel_ms =
                std::chrono::duration<double, std::milli>(
                    small_kernel_done - small_kernel_begin).count();
            result.total_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() -
                    batch_start).count();
            const char* verbose = std::getenv("ORION_VERBOSE_UPDATE");
            if (verbose && std::strcmp(verbose, "0") != 0) {
                std::cout << "[GPU small update] edges=" << batch_size
                          << " kernel+sync=" << result.kernel_ms
                          << "ms deltaIndex=" << small_index_ms
                          << "ms total=" << result.total_ms
                          << "ms inserted=" << result.inserted
                          << " updated=" << result.updated
                          << " rejected=" << result.rejected << "\n";
            }
            return result;
        }
        if (small_result[3] == 2) {
            CUDA_CHECK(cudaMemset(d_done_buf, 0,
                                  batch_size * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemset(d_inserted_buf, 0,
                                  batch_size * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemset(d_update_counters, 0,
                                  5 * sizeof(unsigned long long)));
        }
        // For larger batches a rare insertion failure can follow successful
        // commits. Keep their flags and counters; retry unfinished edges only.
        fast_partial_retry = small_result[3] == 1;
    }

    // The cooperative tiny-batch path returns above without using block
    // planning. Build the touched list only for the general path.
    if (h_block_counts_hint) refresh_touched_blocks();
    std::vector<uint8_t> had_old_delta(num_blocks, 0);
    std::vector<uint32_t> direct_compact_candidates;
    direct_compact_candidates.reserve(256);
    for (uint32_t bid : touched_blocks) {
        if (!is_hot_block[bid] || !blocks[bid])
            continue;
        gpu_block_t* b = blocks[bid];
        for (uint32_t i = 0; i < b->num_buffers; ++i) {
            if (b->buffers[i] && b->buffers[i]->count != 0) {
                had_old_delta[bid] = 1;
                break;
            }
        }
        const uint64_t batch_edges = (*h_block_counts)[bid];
        const uint64_t active_count = b->num_buffers && b->buffers[0]
            ? b->buffers[0]->count : 0;
        const uint64_t active_usable = b->num_buffers && b->buffers[0]
            ? usable_hash_slots(b->buffers[0]->capacity) : 0;
        const uint64_t active_remaining = active_count < active_usable
            ? active_usable - active_count : 0;
        gpu_hash_t* newest = b->num_buffers
            ? b->buffers[b->num_buffers - 1] : nullptr;
        const uint64_t newest_usable = newest
            ? usable_hash_slots(newest->capacity) : 0;
        const uint64_t newest_remaining = newest && newest->count < newest_usable
            ? newest_usable - newest->count : 0;
        const bool batch_exceeds_fixed_buffer =
            batch_edges > usable_hash_slots(hash_buffer_size) ||
            (b->num_buffers > 1 && batch_edges > newest_remaining) ||
            batch_edges > active_remaining +
                usable_hash_slots(hash_buffer_size);
        if (!fast_partial_retry && h_block_counts_hint &&
            batch_exceeds_fixed_buffer &&
            b->base_sorted) {
            direct_block_flags[bid] = 1;
            direct_compact_candidates.push_back(bid);
        }
    }
    if (!direct_compact_candidates.empty()) {
        CUDA_CHECK(cudaMemset(d_any_failed, 0, sizeof(int)));
        constexpr int check_threads = 256;
        const int check_grid = static_cast<int>(
            (batch_size + check_threads - 1) / check_threads);
        k_check_sorted_update_pairs<<<check_grid, check_threads>>>(
            d_src, d_dest, batch_size, d_any_failed);
        CUDA_CHECK(cudaGetLastError());
        int unsorted = 0;
        CUDA_CHECK(cudaMemcpy(&unsorted, d_any_failed, sizeof(int),
                              cudaMemcpyDeviceToHost));
        if (unsorted) {
            std::fill(direct_block_flags.begin(),
                      direct_block_flags.end(), uint8_t{0});
            direct_compact_candidates.clear();
        }
    }
    // A large block-local batch uses exactly one update path. Historical
    // Delta remains visible to the classifier and is folded together with
    // Base and this batch by bulk_compact_blocks().
    CUDA_CHECK(cudaMemcpy(d_direct_blocks, direct_block_flags.data(),
                          num_blocks * sizeof(uint8_t),
                          cudaMemcpyHostToDevice));

    // Loop until every edge in the batch is committed.  d_done_buf tracks
    // per-edge completion so only genuinely failed edges are retried; the
    // loop exits as soon as h_any_failed is 0 (all edges done).
    // ---- [PROF] instrumentation ----
    int      prof_iters = 0;
    long long prof_merges = 0;
    double   prof_t_ensure = 0, prof_t_kernel = 0, prof_t_mscan = 0, prof_t_merge = 0;
    auto prof_now = []{ return std::chrono::high_resolution_clock::now(); };
    auto prof_ms  = [](auto a, auto b){ return std::chrono::duration<double,std::milli>(b-a).count(); };
    double prof_t_count = 0, prof_t_count_copy = 0, prof_t_failed_copy = 0;
    const bool profile_insert = std::getenv("ORION_INSERT_PROFILE") != nullptr;
    cudaEvent_t insert_start = nullptr, insert_end = nullptr;
    if (profile_insert) {
        CUDA_CHECK(cudaEventCreate(&insert_start));
        CUDA_CHECK(cudaEventCreate(&insert_end));
    }
    bool need_ensure = true;
    bool direct_classified = direct_compact_candidates.empty();
    for (;;) {
        ++prof_iters;
        auto t0 = prof_now();

        if (need_ensure) {
            auto th = t0;
            if (!h_block_counts_hint) {
                CUDA_CHECK(cudaMemset(d_block_counts_buf, 0,
                                      num_blocks * sizeof(unsigned int)));
                int cthreads = 256;
                int cgrid  = (int)((batch_size + cthreads - 1) / cthreads);
                k_count_update_blocks<<<cgrid, cthreads>>>(
                    nodes, is_hot_block, d_src, batch_size, n, d_block_counts_buf);
                CUDA_CHECK(cudaGetLastError());
                cudaDeviceSynchronize();
                auto tc = prof_now(); prof_t_count += prof_ms(t0, tc);

                CUDA_CHECK(cudaMemcpy(local_block_counts.data(), d_block_counts_buf,
                                      num_blocks * sizeof(unsigned int),
                                      cudaMemcpyDeviceToHost));
                th = prof_now(); prof_t_count_copy += prof_ms(tc, th);
                refresh_touched_blocks();
            }

            {
                NvtxRange ensure_range("GPU update/ensure", 0xFFB07AA1u);
                ensure_buffers_bulk();
            }
            if (host_setup_ready)
                host_setup_ready->store(true, std::memory_order_release);
            t0 = th;
        }

        CUDA_CHECK(cudaMemset(d_any_failed, 0,
                              sizeof(int) + sizeof(uint32_t)));
        ++merge_epoch;
        if (merge_epoch == 0) {
            CUDA_CHECK(cudaMemset(d_merge_marked, 0,
                                  num_blocks * sizeof(uint32_t)));
            merge_epoch = 1;
        }
        // All setup operations and insertion use the default stream. Stream
        // ordering is sufficient here; the post-insert synchronization below
        // is where the host first needs device results.
        auto t1 = prof_now(); prof_t_ensure += prof_ms(t0, t1);

        int threads = 256;
        int gridSz  = (int)((batch_size + threads - 1) / threads);
        const char* hybrid_env = std::getenv("ORION_GPU_HYBRID_FAST");
        const bool fuse_direct = !direct_classified && prof_iters == 1 &&
            hybrid_env && std::strcmp(hybrid_env, "0") != 0;
        if (!direct_classified && !fuse_direct) {
            auto classify_begin = prof_now();
            k_classify_sorted_batch_direct<<<gridSz, threads>>>(
                blocks, nodes, is_hot_block, d_src, d_dest, d_weight,
                batch_size, n, d_direct_blocks, d_done_buf,
                d_inserted_buf, d_update_counters);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto classify_done = prof_now();
            prof_t_kernel += prof_ms(classify_begin, classify_done);
            direct_classified = true;
            t1 = classify_done;
        }
        {
            NvtxRange kernel_range("GPU update/kernel", 0xFFF28E2Bu);
            if (profile_insert) CUDA_CHECK(cudaEventRecord(insert_start));
            if (fuse_direct) {
                k_insert_edge_batch<true><<<gridSz, threads>>>(
                    blocks, nodes, is_hot_block,
                    d_src, d_dest, d_weight, batch_size, n,
                    d_done_buf, d_inserted_buf, d_any_failed,
                    d_merge_candidates, d_merge_candidate_count, d_merge_marked,
                    merge_epoch,
                    d_update_counters, d_direct_blocks);
                direct_classified = true;
            } else {
                k_insert_edge_batch<false><<<gridSz, threads>>>(
                    blocks, nodes, is_hot_block,
                    d_src, d_dest, d_weight, batch_size, n,
                    d_done_buf, d_inserted_buf, d_any_failed,
                    d_merge_candidates, d_merge_candidate_count, d_merge_marked,
                    merge_epoch,
                    d_update_counters);
            }
            CUDA_CHECK(cudaGetLastError());
            if (profile_insert) CUDA_CHECK(cudaEventRecord(insert_end));
            cudaDeviceSynchronize();
        }
        auto t2 = prof_now(); prof_t_kernel += prof_ms(t1, t2);
        if (profile_insert) {
            float gpu_ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, insert_start, insert_end));
            std::cout << "[GPU insert iteration] iter=" << prof_iters
                      << " gpu=" << gpu_ms << "ms"
                      << " launch_sync=" << prof_ms(t1, t2) << "ms\n";
        }

        // Both status words are adjacent, so one D2H transfer covers them.
        struct { int failed; uint32_t candidate_count; } h_retry_state{};
        CUDA_CHECK(cudaMemcpy(&h_retry_state, d_any_failed,
                              sizeof(h_retry_state), cudaMemcpyDeviceToHost));
        const int h_any_failed = h_retry_state.failed;
        auto tf = prof_now(); prof_t_failed_copy += prof_ms(t2, tf);
        t2 = tf;

        auto scan_start = prof_now();
        const double merge_before_scan = prof_t_merge;
        uint32_t h_candidate_count = h_retry_state.candidate_count;
        if (h_candidate_count > num_blocks) h_candidate_count = num_blocks;
        if (profile_insert)
            std::cout << "[GPU insert state] iter=" << prof_iters
                      << " failed=" << h_any_failed
                      << " merge_candidates=" << h_candidate_count << "\n";
        std::vector<uint32_t> h_candidates(h_candidate_count);
        if (h_candidate_count > 0) {
            CUDA_CHECK(cudaMemcpy(h_candidates.data(), d_merge_candidates,
                                  h_candidate_count * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));
        }

        // Process only blocks marked by the insert kernel.  A full buffer after
        // a successful insert still needs merging for future batches, but the
        // current edge is already done; transient marks are cleared here.
        NvtxRange merge_range("GPU update/merge", 0xFFE15759u);
        std::vector<uint32_t> overflow_blocks;
        overflow_blocks.reserve(h_candidates.size());
        for (uint32_t bid : h_candidates) {
            if (bid >= num_blocks || !is_hot_block[bid] || !blocks[bid] ||
                !blocks[bid]->need_merge) continue;
            if (profile_insert) {
                gpu_block_t* pb = blocks[bid];
                std::cout << "[GPU insert candidate] iter=" << prof_iters
                          << " block=" << bid
                          << " incoming=" << (*h_block_counts)[bid]
                          << " buffers=" << pb->num_buffers;
                for (uint32_t j = 0; j < pb->num_buffers; ++j) {
                    gpu_hash_t* ph = pb->buffers[j];
                    if (ph)
                        std::cout << " " << ph->count << "/"
                                  << usable_hash_slots(ph->capacity);
                }
                std::cout << "\n";
            }
            bool actually_full = false;
            for (uint32_t j = 0; j < blocks[bid]->num_buffers; ++j) {
                auto* h = blocks[bid]->buffers[j];
                if (h && h->count >= usable_hash_slots(h->capacity)) {
                    actually_full = true;
                    break;
                }
            }
            if (actually_full) {
                overflow_blocks.push_back(bid);
            } else
                blocks[bid]->need_merge = 0;
        }
        if (!overflow_blocks.empty()) {
            auto tm0 = prof_now();
            // Already committed edges are in Delta; this compaction has no
            // separate incoming batch. Allocate the per-block flag list only
            // for the rare update that actually overflows a buffer.
            const std::vector<uint8_t> compact_has_delta(num_blocks, 1);
            if (!bulk_compact_blocks(
                    overflow_blocks, nullptr, nullptr, nullptr, nullptr,
                    0, compact_has_delta)) {
                std::cerr << "[GPU overflow bulk] compact failed\n";
                std::abort();
            }
            prof_t_merge += prof_ms(tm0, prof_now());
            prof_merges += overflow_blocks.size();
        }
        // Only a retry needs empty rollover buffers removed before the next
        // ensure pass. Successful batches handle them in the final scan.
        if (h_any_failed) {
            for (uint32_t bid : touched_blocks) {
                if (bid >= num_blocks || !blocks[bid]) continue;
                gpu_block_t* b = blocks[bid];
                if (b->num_buffers == 2 && b->buffers[1] &&
                    b->buffers[1]->count == 0) {
                    free_hash_buffer(b->buffers[1]);
                    b->num_buffers = 1;
                }
            }
        }
        auto t3 = prof_now();
        prof_t_mscan += prof_ms(scan_start, t3) -
                        (prof_t_merge - merge_before_scan);

        if (!h_any_failed) break;  // every edge is committed — done
        need_ensure = true;
    }
    if (profile_insert) {
        CUDA_CHECK(cudaEventDestroy(insert_start));
        CUDA_CHECK(cudaEventDestroy(insert_end));
    }
    const auto insert_loop_done = std::chrono::high_resolution_clock::now();

    // A provisioned rollover buffer may receive edges without either buffer
    // reaching its hard threshold. Restore the one-active-buffer invariant at
    // the end of the batch and include the compaction in update time.
    std::vector<uint32_t> rollover_blocks;
    for (uint32_t bid : touched_blocks) {
        if (direct_block_flags[bid] ||
            !is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* b = blocks[bid];
        if (b->num_buffers == 2 && b->buffers[1] &&
            b->buffers[1]->count == 0) {
            free_hash_buffer(b->buffers[1]);
            b->num_buffers = 1;
        }
        if (b->num_buffers > 1 && b->buffers[b->num_buffers - 1] &&
            b->buffers[b->num_buffers - 1]->count > 0)
            rollover_blocks.push_back(bid);
    }
    if (!rollover_blocks.empty()) {
        auto tm0 = prof_now();
        const std::vector<uint8_t> compact_has_delta(num_blocks, 1);
        if (!bulk_compact_blocks(
                rollover_blocks, nullptr, nullptr, nullptr, nullptr,
                0, compact_has_delta)) {
            std::cerr << "[GPU rollover bulk] compact failed\n";
            std::abort();
        }
        prof_t_merge += prof_ms(tm0, prof_now());
        prof_merges += rollover_blocks.size();
    }

    if (!direct_compact_candidates.empty()) {
        auto tm0 = prof_now();
        if (!bulk_compact_blocks(
                direct_compact_candidates, d_src, d_dest, d_weight,
                d_inserted_buf, batch_size, had_old_delta)) {
            std::cerr << "[GPU hybrid bulk] direct compact failed\n";
            std::abort();
        }
        prof_t_merge += prof_ms(tm0, prof_now());
        prof_merges += direct_compact_candidates.size();
    }

    // Bulk compaction consumes all Delta buffers. Reattach an empty buffer to
    // compacted touched blocks while their released slices are immediately
    // reusable; otherwise the next batch must leave the fast path solely to
    // recreate that buffer.
    if (prof_merges > 0)
        prepare_update_buffers_for_counts(*h_block_counts);

    const auto eager_scan_done = std::chrono::high_resolution_clock::now();
    const double delta_index_ms = build_gpu_delta_source_index(
        blocks, is_hot_block, num_blocks, n, touched_blocks,
        delta_index_keys_in, delta_index_keys_out,
        delta_index_values_out, delta_index_merge_out,
        delta_index_segment_offsets, delta_index_segment_capacity,
        delta_index_segments, delta_index_segments_capacity,
        delta_index_item_capacity,
        delta_index_sort_temp, delta_index_sort_temp_bytes,
        nullptr);
    std::cout << "[PROF] iters=" << prof_iters
              << " merges=" << prof_merges
              << " | count=" << prof_t_count << "ms"
              << " countD2H=" << prof_t_count_copy << "ms"
              << " | ensure=" << prof_t_ensure << "ms"
              << " kernel=" << prof_t_kernel << "ms"
              << " failD2H=" << prof_t_failed_copy << "ms"
              << " deltaIndex=" << delta_index_ms << "ms"
              << " mergescan=" << prof_t_mscan << "ms"
              << " merge=" << prof_t_merge << "ms\n";
    unsigned long long counters[3] = {};
    CUDA_CHECK(cudaMemcpy(counters, d_update_counters, sizeof(counters),
                          cudaMemcpyDeviceToHost));
    result.inserted = counters[0];
    result.updated = counters[1];
    result.rejected = counters[2];
    result.retries = prof_iters > 0 ? (uint64_t)(prof_iters - 1) : 0;
    result.merges = prof_merges;
    result.ensure_ms = prof_t_ensure;
    result.kernel_ms = prof_t_kernel;
    result.merge_ms = prof_t_merge;
    if (prof_merges > 0) result.strategy = UpdateStrategy::SortMerge;
    result.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - batch_start).count();
    const auto finalize_done = std::chrono::high_resolution_clock::now();
    std::cout << "[GPU update wall] setup="
              << std::chrono::duration<double, std::milli>(
                     persistent_setup_done - batch_start).count()
              << "ms loop="
              << std::chrono::duration<double, std::milli>(
                     insert_loop_done - persistent_setup_done).count()
              << "ms eager_scan="
              << std::chrono::duration<double, std::milli>(
                     eager_scan_done - insert_loop_done).count()
              << "ms compact="
              << std::chrono::duration<double, std::milli>(
                     finalize_done - eager_scan_done).count()
              << "ms total=" << result.total_ms << "ms\n";
    std::cout << "[GPU setup detail] host_counts="
              << std::chrono::duration<double, std::milli>(
                     counts_ready - batch_start).count()
              << "ms capacity="
              << std::chrono::duration<double, std::milli>(
                     done_capacity_ready - counts_ready).count()
              << "ms done_memset="
              << std::chrono::duration<double, std::milli>(
                     done_zero_enqueued - done_capacity_ready).count()
              << "ms counters_memset="
              << std::chrono::duration<double, std::milli>(
                     persistent_setup_done - done_zero_enqueued).count()
              << "ms\n";
    std::cout << "[GPU update result] inserted=" << result.inserted
              << " updated=" << result.updated
              << " rejected=" << result.rejected
              << " strategy=" << update_strategy_name(result.strategy)
              << "\n";
    // d_done_buf and d_any_failed are class members — freed in destructor.
    return result;
}

// ---------------- 主入口：批量删除 ----------------
void gpu_orion::remove_edge_batch_gpu(uint_t* d_src, uint_t* d_dest,
                                      uint64_t batch_size)
{
    if (batch_size == 0) return;
    int threads = 128;
    int gridSz  = (int)((batch_size + threads - 1) / threads);
    k_remove_edge_batch<<<gridSz, threads>>>(
        blocks, nodes, is_hot_block,
        d_src, d_dest, batch_size, n);
    CUDA_CHECK(cudaGetLastError());
    cudaDeviceSynchronize();
}

// ---------------- 查询接口 ----------------
uint64_t gpu_orion::get_edge_num() {
    cudaDeviceSynchronize();
    // nodes 为 device-only：先 D2H 拷回 host 暂存再统计。
    std::vector<gpu_vertex_t> h_nodes(n);
    CUDA_CHECK(cudaMemcpy(h_nodes.data(), nodes, n * sizeof(gpu_vertex_t),
                          cudaMemcpyDeviceToHost));
    uint64_t total = 0;
    for (uint_t i = 0; i < n; ++i) {
        uint32_t bid = h_nodes[i].blockID;
        if (bid < num_blocks && is_hot_block[bid]) {
            total += h_nodes[i].degree;
        }
    }
    return total;
}

uint_t gpu_orion::get_node_degree(uint_t v) {
    if (v >= n) return 0;
    cudaDeviceSynchronize();
    // nodes 为 device-only：拷回单个顶点。
    gpu_vertex_t hv;
    CUDA_CHECK(cudaMemcpy(&hv, &nodes[v], sizeof(gpu_vertex_t),
                          cudaMemcpyDeviceToHost));
    return hv.degree;
}

void gpu_orion::print_graph() {
    cudaDeviceSynchronize();
    // nodes 为 device-only：先 D2H 拷回 host 暂存。
    std::vector<gpu_vertex_t> h_nodes(n);
    CUDA_CHECK(cudaMemcpy(h_nodes.data(), nodes, n * sizeof(gpu_vertex_t),
                          cudaMemcpyDeviceToHost));
    std::cout << "===== GPU Orion Graph =====\n";
    for (uint32_t bid = 0; bid < num_blocks; ++bid) {
        if (!is_hot_block[bid] || !blocks[bid]) continue;
        gpu_block_t* b = blocks[bid];
        std::cout << "[Hot Block " << bid << "] cap=" << b->capacity
                  << " used=" << b->used
                  << " buffers=" << b->num_buffers << "\n";
        // dests / weights / slots 为 device-only：按 block 一次性拷回 host 暂存。
        std::vector<uint_t>   h_dests(b->capacity);
        std::vector<uint32_t> h_weights;
        CUDA_CHECK(cudaMemcpy(h_dests.data(), b->dests,
                              b->capacity * sizeof(uint_t), cudaMemcpyDeviceToHost));
        if (b->weights) {
            h_weights.resize(b->capacity);
            CUDA_CHECK(cudaMemcpy(h_weights.data(), b->weights,
                                  b->capacity * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<std::vector<gpu_hash_slot_t>> h_bufs(b->num_buffers);
        std::vector<std::vector<uint32_t>> h_buf_weights(b->num_buffers);
        for (uint32_t k = 0; k < b->num_buffers; ++k) {
            gpu_hash_t* h = b->buffers[k];
            h_bufs[k].resize(h->capacity);
            CUDA_CHECK(cudaMemcpy(h_bufs[k].data(), h->slots,
                                  h->capacity * sizeof(gpu_hash_slot_t),
                                  cudaMemcpyDeviceToHost));
            if (h->weights) {
                h_buf_weights[k].resize(h->capacity);
                CUDA_CHECK(cudaMemcpy(
                    h_buf_weights[k].data(), h->weights,
                    h->capacity * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost));
            }
        }
        for (uint_t v = 0; v < n; ++v) {
            if (h_nodes[v].blockID != bid) continue;
            std::cout << "  V " << v << " (deg=" << h_nodes[v].degree << "): ";
            const uint64_t base_end =
                v + 1 < n && h_nodes[v + 1].blockID == bid
                    ? h_nodes[v + 1].offset_this
                    : b->used;
            for (uint64_t i = h_nodes[v].offset_this + 1;
                 i < base_end; ++i) {
                uint_t d = h_dests[i];
                if (d == TOMBSTONE || d == SENTINEL) continue;
                std::cout << "(" << d << ","
                          << (h_weights.empty() ? 1u : h_weights[i]) << ") ";
            }
            for (uint32_t k = 0; k < b->num_buffers; ++k) {
                gpu_hash_t* h = b->buffers[k];
                for (uint64_t i = 0; i < h->capacity; ++i) {
                    uint_t d = h_bufs[k][i].dest;
                    if (d == EMPTY_KEY || d == TOMBSTONE || d == RESERVED_KEY) continue;
                    if (h_bufs[k][i].src == v)
                        std::cout << "[" << d << ","
                                  << (h_buf_weights[k].empty()
                                          ? 1u : h_buf_weights[k][i])
                                  << "] ";
                }
            }
            std::cout << "\n";
        }
    }
}
