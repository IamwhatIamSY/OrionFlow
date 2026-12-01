/*
 * bfs-async.cu  —  Streaming-graph BFS with CPU-GPU heterogeneous cooperation
 *                  using the Orion data structure (replaces the original PMA/GPMA version).
 *
 * Pipeline
 * ────────
 * 1) Load edge list from file
 * 2) Build CPU Orion  (build_from_edges)
 * 3) Select hot blocks by predicted compute benefit per resident GPU byte
 * 4) Transfer hot blocks to gpu_orion; CPU deletes that edge data
 * 5) Initial computation:
 *    Phase-1 – async BFS: CPU on cold blocks ‖ GPU on hot blocks
 *    Phase-2 – sync convergence: merge results, iterate until stable
 *    (skipped automatically in GPU-only mode, where Phase-1 already
 *     covers the whole graph)
 * 6) N rounds of streaming update + computation (--round, default 1):
 *    each round = one update batch (route new edges to GPU hot blocks or
 *    CPU cold blocks, apply in parallel, sync metadata) followed by one
 *    full re-computation (Phase-1 + Phase-2) on the updated graph.
 *    The last round's result is the final output; the average round time
 *    is reported as the streaming-graph query time.
 */

#include "../shared/globals.hpp"
#include "../shared/timer.hpp"
#include "../shared/argument_parsing.cuh"
#include "../shared/gpu_error_check.cuh"
#include "../shared/graphIO.cuh"
#include "../shared/subway_utilities.hpp"
#include "../shared/update_generator.h"
#include "../shared/update_stream_cache.hpp"
#include "../shared/update_memory_budget.hpp"

// Orion data structures
#include "../storage/cpu_orion.hpp"
#define ORION_SKIP_UINT_T_ALIAS      // prevent duplicate 'uint_t' alias
#include "../storage/gpu_orion.cuh"

#include <omp.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <sys/sysinfo.h>
#include <thread>
#include <cstring>
#include <chrono>
#include <queue>
#include <unordered_set>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <memory>
#include <exception>

// The calling thread remains the compute thread (and retains its CUDA and
// OpenMP state). A single worker prepares batches for the entire stream.
class BatchPreparationWorker {
    std::mutex mutex_;
    std::condition_variable ready_, finished_;
    std::function<void()> task_;
    std::exception_ptr error_;
    bool pending_ = false, stop_ = false;
    std::thread worker_;
public:
    BatchPreparationWorker() : worker_([this] {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [this] { return pending_ || stop_; });
            if (stop_) return;
            auto task = std::move(task_);
            lock.unlock();
            std::exception_ptr error;
            try { task(); } catch (...) { error = std::current_exception(); }
            lock.lock();
            error_ = error;
            pending_ = false;
            finished_.notify_one();
        }
    }) {}
    void submit(std::function<void()> task) {
        std::lock_guard<std::mutex> lock(mutex_);
        task_ = std::move(task);
        error_ = nullptr;
        pending_ = true;
        ready_.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [this] { return !pending_; });
        if (error_) std::rethrow_exception(error_);
    }
    void compute_and_wait(const std::function<void()>& compute) {
        try { compute(); }
        catch (...) {
            const auto error = std::current_exception();
            try { wait(); } catch (...) {}
            std::rethrow_exception(error);
        }
        wait();
    }
    ~BatchPreparationWorker() {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            finished_.wait(lock, [this] { return !pending_; });
            stop_ = true;
            ready_.notify_one();
        }
        worker_.join();
    }
};

// Memory we can actually obtain for new allocations (used to size the CPU
// bump-allocator pool to the host's real headroom rather than a flat default).
// sysinfo().freeram only counts completely untouched pages — it excludes
// reclaimable page cache (e.g. the mmap'd edge-list file in load_data, which
// can linger as tens of GB of "Cached" memory after munmap). That makes
// freeram look far lower than what's truly obtainable. /proc/meminfo's
// MemAvailable is the kernel's own estimate of that, accounting for reclaim,
// so prefer it and fall back to sysinfo() only if it's missing (pre-3.14 kernels).
static size_t getAvailableHostMemory() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                fclose(f);
                return (size_t)kb * 1024ULL;
            }
        }
        fclose(f);
    }

    struct sysinfo info;
    if (sysinfo(&info) != 0) return 0;
    return (size_t)info.freeram * (size_t)info.mem_unit;
}

inline void printCpuMemory(const std::string& label) {
    struct sysinfo info;
    if (sysinfo(&info) != 0) {
        printf("[%s] Failed to get CPU memory info\n", label.c_str());
        return;
    }
    size_t avail = getAvailableHostMemory();
    double free_gb  = (double)avail / 1024.0 / 1024.0 / 1024.0;
    double total_gb = (double)info.totalram * info.mem_unit / 1024.0 / 1024.0 / 1024.0;
    printf("[%s] CPU Memory: Free %.2f GB / Total %.2f GB\n", label.c_str(), free_gb, total_gb);
}

class ReferenceGraphVerifier {
public:
    struct UpdateCounts {
        uint64_t inserted = 0;
        uint64_t updated = 0;
        uint64_t rejected = 0;
    };

    ReferenceGraphVerifier() = default;

    void build(uint64_t num_nodes, const thrust::host_vector<Edge>& edges) {
        n_ = num_nodes;
        offsets_.assign(n_ + 1, 0);
        delta_by_src_.assign(n_, {});

        uint64_t unique = 0;
        uint64_t i = 0;
        while (i < edges.size()) {
            const uint64_t src = edges[i].source;
            const uint64_t dst = edges[i].end;
            uint64_t j = i + 1;
            while (j < edges.size() &&
                   edges[j].source == src && edges[j].end == dst)
                ++j;
            if (src < n_ && dst < n_) {
                offsets_[src + 1]++;
                ++unique;
            }
            i = j;
        }
        for (uint64_t v = 0; v < n_; ++v)
            offsets_[v + 1] += offsets_[v];

        base_dests_.resize(unique);
        std::vector<uint64_t> cursor = offsets_;
        i = 0;
        while (i < edges.size()) {
            const uint64_t src = edges[i].source;
            const uint64_t dst = edges[i].end;
            uint64_t j = i + 1;
            while (j < edges.size() &&
                   edges[j].source == src && edges[j].end == dst)
                ++j;
            if (src < n_ && dst < n_)
                base_dests_[cursor[src]++] = (uint_t)dst;
            i = j;
        }
        enabled_ = true;
        std::cout << "[Correctness] reference CSR built: vertices=" << n_
                  << " edges=" << unique << "\n";
    }

    UpdateCounts apply_insert_batch(const thrust::host_vector<Edge>& edges) {
        UpdateCounts counts;
        for (const Edge& edge : edges) {
            const uint64_t src = edge.source;
            const uint64_t dst = edge.end;
            if (src >= n_ || dst >= n_) {
                ++counts.rejected;
                continue;
            }
            const auto begin = base_dests_.begin() + offsets_[src];
            const auto end = base_dests_.begin() + offsets_[src + 1];
            if (std::binary_search(begin, end, (uint_t)dst)) {
                ++counts.updated;
                continue;
            }
            const uint64_t key = (src << 32) | dst;
            if (delta_keys_.insert(key).second) {
                delta_by_src_[src].push_back((uint_t)dst);
                ++counts.inserted;
            } else {
                ++counts.updated;
            }
        }
        return counts;
    }

    bool verify_bfs(uint64_t source, const std::vector<uint>& actual,
                    const char* stage) const {
        if (!enabled_) return true;
        std::vector<uint> expected(n_, DIST_INFINITY);
        std::queue<uint_t> frontier;
        expected[source] = 0;
        frontier.push((uint_t)source);

        while (!frontier.empty()) {
            const uint_t src = frontier.front();
            frontier.pop();
            const uint next = expected[src] + 1;
            for (uint64_t i = offsets_[src]; i < offsets_[src + 1]; ++i)
                relax(base_dests_[i], next, expected, frontier);
            for (uint_t dst : delta_by_src_[src])
                relax(dst, next, expected, frontier);
        }

        uint64_t mismatches = 0;
        for (uint64_t v = 0; v < n_; ++v) {
            if (actual[v] == expected[v]) continue;
            if (mismatches < 16) {
                std::cerr << "[Correctness] BFS mismatch stage=" << stage
                          << " vertex=" << v
                          << " expected=" << expected[v]
                          << " actual=" << actual[v] << "\n";
            }
            ++mismatches;
        }
        if (mismatches != 0) {
            std::cerr << "[Correctness] BFS FAILED stage=" << stage
                      << " mismatches=" << mismatches << "\n";
            return false;
        }
        std::cout << "[Correctness] BFS passed stage=" << stage
                  << " vertices=" << n_ << "\n";
        return true;
    }

private:
    static void relax(uint_t dst, uint next, std::vector<uint>& distances,
                      std::queue<uint_t>& frontier) {
        if (next >= distances[dst]) return;
        distances[dst] = next;
        frontier.push(dst);
    }

    bool enabled_ = false;
    uint64_t n_ = 0;
    std::vector<uint64_t> offsets_;
    std::vector<uint_t> base_dests_;
    std::vector<std::vector<uint_t>> delta_by_src_;
    std::unordered_set<uint64_t> delta_keys_;
};

// gpu_orion is embedded by value; rebuild this TU when its class layout changes.
// ======================================================================
// GPU BFS kernel over the Orion structure
// One thread per vertex; only processes vertices whose block is on GPU.
// Uses atomicMin for distance relaxation and marks the finished flag.
// ======================================================================
__device__ __forceinline__ bool bfs_relax_distance(
    uint* target, uint candidate)
{
    if (candidate >= __ldcg(target)) return false;
    return candidate < atomicMin(target, candidate);
}

__global__ void bfs_orion_gpu(
    uint64_t           n,
    gpu_block_t**      blocks,
    gpu_vertex_t*      nodes,
    const int*         is_hot,
    bool*              d_finished,
    const bool*        d_frontier_in,
    bool*              d_frontier_out,
    uint*              d_distances)
{
    uint64_t v = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    if (!d_frontier_in[v]) return;

    const uint32_t bid = nodes[v].blockID;
    if (!is_hot[bid]) return;

    gpu_block_t* b = blocks[bid];
    if (!b) return;

    const uint my_dist = d_distances[v];
    if (my_dist >= 0xFFFFFFFFu) return;   // DIST_INFINITY guard
    const uint new_dist = my_dist + 1;

    // ---- dests array (offset_this is the SENTINEL slot; edges start at +1) ----
    const uint64_t base_end = gpu_base_end(
        nodes, static_cast<uint_t>(n), static_cast<uint_t>(v), b);
    for (uint64_t i = nodes[v].offset_this + 1; i < base_end; ++i) {
        uint_t w = b->dests[i];
        if (w >= n) continue;             // filters TOMBSTONE / SENTINEL / EMPTY_KEY
        if (bfs_relax_distance(&d_distances[w], new_dist)) {
            d_frontier_out[w] = true;
            *d_finished        = false;
        }
    }

    // ---- hash buffers ----
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (!h || __ldcg(&h->count) == 0) continue;
        uint64_t begin = 0, end = 0;
        gpu_hash_source_range(h, (uint_t)v, &begin, &end);
        for (uint64_t i = begin; i < end; ++i) {
            const uint32_t slot_idx = h->dense_indices[i];
            uint_t d = h->slots[slot_idx].dest;
            if (d >= n) continue;         // sentinel / reserved values
            if (h->slots[slot_idx].src != (uint_t)v) continue;
            if (bfs_relax_distance(&d_distances[d], new_dist)) {
                d_frontier_out[d] = true;
                *d_finished        = false;
            }
        }
    }
}

__device__ __forceinline__ void record_sparse_change(
    uint_t vertex,
    uint epoch,
    uint* changed_epoch,
    uint_t* changed_vertices,
    uint* changed_count)
{
    if (atomicExch(&changed_epoch[vertex], epoch) != epoch) {
        uint pos = atomicAdd(changed_count, 1u);
        changed_vertices[pos] = vertex;
    }
}

// With a GPU-only unit-weight BFS, every current-frontier vertex has the same
// depth. The first successful discovery-bit transition therefore fixes the
// destination's shortest distance and uniquely owns its next-frontier slot.
template <bool DiscoveryOnly>
__device__ __forceinline__ void bfs_sparse_relax_and_queue(
    uint* target, uint candidate, uint_t vertex, uint epoch,
    uint* changed_epoch, uint_t* changed_vertices, uint* changed_count)
{
    if (DiscoveryOnly) {
        // In GPU-only level-synchronous BFS, an exact discovery bitmap is
        // sufficient to elect one writer. It has 1/32 the footprint of the
        // distance array and reuses the otherwise unused epoch workspace.
        const uint mask = 1u << (vertex & 31u);
        uint* word = changed_epoch + (vertex >> 5);
        if (__ldcg(word) & mask) return;
        if (!(atomicOr(word, mask) & mask)) {
            *target = candidate;
            const uint pos = atomicAdd(changed_count, 1u);
            changed_vertices[pos] = vertex;
        }
    } else if (bfs_relax_distance(target, candidate)) {
        record_sparse_change(vertex, epoch, changed_epoch,
                             changed_vertices, changed_count);
    }
}

// Sparse Phase-2 kernel: one thread per active vertex. Successful relaxations
// are deduplicated with an epoch array, so the output list is bounded by |V|.
template <bool DiscoveryOnly>
__global__ void bfs_orion_gpu_sparse_low(
    uint64_t           n,
    gpu_block_t**      blocks,
    gpu_vertex_t*      nodes,
    const int*         is_hot,
    const uint_t*      active_vertices,
    uint               active_count,
    uint*              distances,
    uint               epoch,
    uint*              changed_epoch,
    uint_t*            changed_vertices,
    uint*              changed_count,
    uint              warp_threshold)
{
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_count) return;

    const uint_t v = active_vertices[idx];
    const uint32_t bid = nodes[v].blockID;
    if (!is_hot[bid]) return;

    gpu_block_t* b = blocks[bid];
    if (!b) return;
    if (nodes[v].degree >= warp_threshold || nodes[v].delta_degree != 0) return;

    const uint my_dist = distances[v];
    if (my_dist >= 0xFFFFFFFFu) return;
    const uint new_dist = my_dist + 1;

    const uint64_t base_end = gpu_base_end(nodes, (uint_t)n, v, b);
    for (uint64_t i = nodes[v].offset_this + 1; i < base_end; ++i) {
        uint_t w = b->dests[i];
        if (w >= n) continue;
        bfs_sparse_relax_and_queue<DiscoveryOnly>(
            &distances[w], new_dist, w, epoch, changed_epoch,
            changed_vertices, changed_count);
    }

    // delta_degree == 0 by construction for this path, so no hash scan.
}

// One warp cooperatively processes a vertex selected by the degree threshold
// or a vertex with a non-empty delta hash. The threshold is shared with the
// thread-per-vertex path so each active vertex is processed exactly once.
template <bool DiscoveryOnly>
__global__ void bfs_orion_gpu_sparse_warp(
    uint64_t           n,
    gpu_block_t**      blocks,
    gpu_vertex_t*      nodes,
    const int*         is_hot,
    const uint_t*      active_vertices,
    uint               active_count,
    uint*              distances,
    uint               epoch,
    uint*              changed_epoch,
    uint_t*            changed_vertices,
    uint*              changed_count,
    uint              warp_threshold,
    uint              warps_per_vertex)
{
    const uint global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint physical_warp = global_thread >> 5;
    const uint warp_idx = physical_warp / warps_per_vertex;
    const uint row_warp = physical_warp % warps_per_vertex;
    const uint lane = threadIdx.x & 31u;
    if (warp_idx >= active_count) return;

    const uint_t v = active_vertices[warp_idx];
    const uint32_t bid = nodes[v].blockID;
    if (!is_hot[bid]) return;
    gpu_block_t* b = blocks[bid];
    if (!b) return;

    const bool has_delta = nodes[v].delta_degree != 0;
    if (nodes[v].degree < warp_threshold && !has_delta) return;

    // Split long rows across independent warps without allocating a task list.
    const uint row_warps = nodes[v].degree >= 4096 ? warps_per_vertex : 1u;
    if (row_warp >= row_warps) return;
    const uint row_lane = row_warp * 32u + lane;
    const uint row_stride = row_warps * 32u;

    const uint my_dist = distances[v];
    if (my_dist >= 0xFFFFFFFFu) return;
    const uint new_dist = my_dist + 1;

    const uint64_t base_end = gpu_base_end(nodes, (uint_t)n, v, b);
    for (uint64_t i = nodes[v].offset_this + 1 + row_lane;
         i < base_end; i += row_stride) {
        const uint_t dst = b->dests[i];
        if (dst >= n) continue;
        bfs_sparse_relax_and_queue<DiscoveryOnly>(
            &distances[dst], new_dist, dst, epoch, changed_epoch,
            changed_vertices, changed_count);
    }

    if (has_delta) {
        for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
            gpu_hash_t* h = b->buffers[bi];
            if (!h || __ldcg(&h->count) == 0) continue;
            uint64_t begin = 0, end = 0;
            if (lane == 0) gpu_hash_source_range(h, v, &begin, &end);
            begin = __shfl_sync(0xffffffffu, begin, 0);
            end = __shfl_sync(0xffffffffu, end, 0);
            for (uint64_t i = begin + row_lane; i < end; i += row_stride) {
                const uint32_t slot_idx = h->dense_indices[i];
                const uint_t dst = h->slots[slot_idx].dest;
                if (dst >= n || h->slots[slot_idx].src != v) continue;
                bfs_sparse_relax_and_queue<DiscoveryOnly>(
                    &distances[dst], new_dist, dst, epoch, changed_epoch,
                    changed_vertices, changed_count);
            }
        }
    }
}

__global__ void collect_bfs_high_active(
    const gpu_vertex_t* nodes,
    const uint_t* active_vertices,
    uint active_count,
    uint_t* high_vertices,
    uint* high_count,
    uint warp_threshold)
{
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ uint selected_count;
    __shared__ uint output_base;
    __shared__ uint_t selected[256];
    if (threadIdx.x == 0) selected_count = 0;
    __syncthreads();

    bool is_high = false;
    uint local_pos = 0;
    uint_t vertex = 0;
    if (idx < active_count) {
        vertex = active_vertices[idx];
        is_high = nodes[vertex].degree >= warp_threshold ||
                  nodes[vertex].delta_degree != 0;
        if (is_high) {
            local_pos = atomicAdd(&selected_count, 1u);
            selected[local_pos] = vertex;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        output_base = atomicAdd(high_count, selected_count);
    __syncthreads();
    if (is_high)
        high_vertices[output_base + local_pos] = selected[local_pos];
}

static void launch_bfs_orion_gpu_sparse(
    uint64_t n,
    gpu_block_t** blocks,
    gpu_vertex_t* nodes,
    const int* is_hot,
    const uint_t* active_vertices,
    uint active_count,
    uint* distances,
    uint epoch,
    uint* changed_epoch,
    uint_t* changed_vertices,
    uint* changed_count,
    uint_t* high_vertices,
    uint* high_count,
    bool discovery_only,
    cudaStream_t stream)
{
    if (active_count == 0) return;
    // A low threshold avoids serial row scans on skewed graphs. Keep a runtime
    // override so other graph families can be measured with the same binary.
    static const uint warp_threshold = [] {
        const char* value = std::getenv("ORION_BFS_WARP_THRESHOLD");
        if (!value) return 2u;
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        return end != value && *end == '\0' && parsed >= 2 &&
               parsed <= 1024 ? static_cast<uint>(parsed) : 2u;
    }();
    constexpr int threads = 256;
    const unsigned low_grid = (active_count + threads - 1) / threads;
    if (discovery_only)
        bfs_orion_gpu_sparse_low<true><<<low_grid, threads, 0, stream>>>(
            n, blocks, nodes, is_hot, active_vertices, active_count,
            distances, epoch, changed_epoch, changed_vertices, changed_count,
            warp_threshold);
    else
        bfs_orion_gpu_sparse_low<false><<<low_grid, threads, 0, stream>>>(
            n, blocks, nodes, is_hot, active_vertices, active_count,
            distances, epoch, changed_epoch, changed_vertices, changed_count,
            warp_threshold);
    gpuErrorcheck(cudaGetLastError());

    uint warp_vertex_count = active_count;
    const uint_t* warp_vertices = active_vertices;
    constexpr uint compact_threshold = 65536;
    static const bool compact_high = [] {
        const char* value = std::getenv("ORION_COMPACT_HIGH_FRONTIER");
        return value && std::strcmp(value, "0") != 0;
    }();
    if (compact_high && active_count >= compact_threshold &&
        high_vertices && high_count) {
        gpuErrorcheck(cudaMemsetAsync(high_count, 0, sizeof(uint), stream));
        collect_bfs_high_active<<<low_grid, threads, 0, stream>>>(
            nodes, active_vertices, active_count, high_vertices, high_count,
            warp_threshold);
        gpuErrorcheck(cudaGetLastError());
        gpuErrorcheck(cudaMemcpyAsync(
            &warp_vertex_count, high_count, sizeof(uint),
            cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        warp_vertices = high_vertices;
    }

    if (warp_vertex_count == 0) return;
    // Empirical size threshold, not a hardware-derived performance boundary.
    // Use cooperative long-row scheduling for
    // large GPU-only traversals. Heterogeneous traversal keeps the established
    // path until its performance has been measured independently.
    // Explicit 1/4 overrides remain available for reproducible ablations.
    static const uint row_warps_override = [] {
        const char* v = std::getenv("ORION_BFS_ROW_WARPS");
        if (v && std::strcmp(v, "4") == 0) return 4u;
        if (v && std::strcmp(v, "1") == 0) return 1u;
        return 0u;
    }();
    constexpr uint64_t large_graph_vertex_threshold = 1ull << 25;
    const uint row_warps = row_warps_override ? row_warps_override :
        (discovery_only && n >= large_graph_vertex_threshold ? 4u : 1u);
    static unsigned reported_modes = 0;
    const unsigned mode_bit = 1u << row_warps;
    if (!(reported_modes & mode_bit)) {
        std::cout << "[BFS row scheduling] warps=" << row_warps
                  << " policy=" << (row_warps_override ? "override" : "auto")
                  << " vertices=" << n
                  << " gpu_only=" << discovery_only << "\n";
        reported_modes |= mode_bit;
    }
    const uint64_t warp_threads = (uint64_t)warp_vertex_count * 32ull * row_warps;
    const unsigned warp_grid =
        (unsigned)((warp_threads + threads - 1) / threads);
    if (discovery_only)
        bfs_orion_gpu_sparse_warp<true><<<warp_grid, threads, 0, stream>>>(
            n, blocks, nodes, is_hot, warp_vertices, warp_vertex_count,
            distances, epoch, changed_epoch, changed_vertices, changed_count,
            warp_threshold, row_warps);
    else
        bfs_orion_gpu_sparse_warp<false><<<warp_grid, threads, 0, stream>>>(
            n, blocks, nodes, is_hot, warp_vertices, warp_vertex_count,
            distances, epoch, changed_epoch, changed_vertices, changed_count,
            warp_threshold, row_warps);
    gpuErrorcheck(cudaGetLastError());
}

// Dense-frontier companion to bfs_orion_gpu_sparse. Epoch arrays avoid
// clearing an |V|-sized bool frontier every level.
__global__ void bfs_orion_gpu_dense_epoch(
    uint64_t           n,
    gpu_block_t**      blocks,
    gpu_vertex_t*      nodes,
    const int*         is_hot,
    const uint*        active_epoch,
    uint               active_epoch_value,
    uint*              distances,
    uint               output_epoch,
    uint*              changed_epoch,
    uint_t*            changed_vertices,
    uint*              changed_count)
{
    uint64_t v = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || active_epoch[v] != active_epoch_value) return;

    const uint32_t bid = nodes[v].blockID;
    if (!is_hot[bid]) return;
    gpu_block_t* b = blocks[bid];
    if (!b) return;

    const uint my_dist = distances[v];
    if (my_dist >= 0xFFFFFFFFu) return;
    const uint new_dist = my_dist + 1;

    const uint64_t base_end = gpu_base_end(
        nodes, static_cast<uint_t>(n), static_cast<uint_t>(v), b);
    for (uint64_t i = nodes[v].offset_this + 1;
         i < base_end; ++i) {
        uint_t w = b->dests[i];
        if (w >= n) continue;
        if (bfs_relax_distance(&distances[w], new_dist))
            record_sparse_change(w, output_epoch, changed_epoch,
                                 changed_vertices, changed_count);
    }
    for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
        gpu_hash_t* h = b->buffers[bi];
        if (!h || __ldcg(&h->count) == 0) continue;
        uint64_t begin = 0, end = 0;
        gpu_hash_source_range(h, (uint_t)v, &begin, &end);
        for (uint64_t i = begin; i < end; ++i) {
            const uint32_t slot_idx = h->dense_indices[i];
            uint_t d = h->slots[slot_idx].dest;
            if (d >= n || h->slots[slot_idx].src != (uint_t)v) continue;
            if (bfs_relax_distance(&distances[d], new_dist))
                record_sparse_change(d, output_epoch, changed_epoch,
                                     changed_vertices, changed_count);
        }
    }
}

__global__ void gather_sparse_distances(
    const uint_t* vertices,
    uint count,
    const uint* distances,
    uint* gathered_distances)
{
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) gathered_distances[idx] = distances[vertices[idx]];
}

__global__ void apply_sparse_distances(
    const uint_t* vertices,
    const uint* values,
    uint count,
    uint* distances)
{
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) distances[vertices[idx]] = values[idx];
}

__global__ void mark_dense_frontier(const uint_t* vertices,
                                    uint count,
                                    bool* frontier) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) frontier[vertices[idx]] = true;
}

// ======================================================================
// CPU BFS step over the Orion structure
// Processes only cold-block vertices (b->dests != nullptr).
// Thread-safe: uses CAS loop for distance update, raw bool[] for frontier.
// ======================================================================
static void bfs_orion_cpu(
    orion*       g,
    uint64_t     n,
    bool&        finished,
    const bool*  frontier_in,
    bool*        frontier_out,
    uint*        distances,
    const int*   gpu_owned = nullptr)
{
    bool found = false;

    #pragma omp parallel for reduction(||:found) schedule(dynamic, 64)
    for (int64_t u = 0; u < (int64_t)n; ++u) {
        if (!frontier_in[u]) continue;

        auto& vnode = g->nodes[(uint_t)u];
        if (gpu_owned && gpu_owned[vnode.blockID]) continue;
        block_t* b  = g->blocks[vnode.blockID];
        if (!b || !b->dests) continue;     // hot block removed — skip

        const uint my_dist = distances[u];
        if (my_dist >= DIST_INFINITY) continue;
        const uint new_dist = my_dist + 1;

        // ---- dests array ----
        const uint64_t base_end = g->base_end((uint_t)u);
        for (uint64_t i = vnode.offset_this + 1; i < base_end; ++i) {
            uint_t w = b->dests[i];
            if (w >= n) continue;
            uint exp = distances[w];
            while (new_dist < exp) {
                if (__atomic_compare_exchange_n(
                        &distances[w], &exp, new_dist,
                        /*weak=*/false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                    frontier_out[w] = true;
                    found = true;
                    break;
                }
            }
        }

        // ---- hash buffers ----
        if (vnode.delta_degree.load(std::memory_order_acquire) != 0) {
            for (auto* h : b->buffers) {
                if (!h || h->count.load(std::memory_order_acquire) == 0) continue;
                uint64_t begin = 0, end = 0;
                cpu_hash_source_range(h, (uint_t)u, &begin, &end);
                for (uint64_t i = begin; i < end; ++i) {
                    uint32_t slot_idx = h->dense_indices[i];
                    uint_t d = h->slots[slot_idx].dest.load(
                        std::memory_order_relaxed);
                    if (d >= n) continue;     // sentinel / reserved
                    if (h->slots[slot_idx].src != (uint_t)u) continue;
                    uint exp = distances[d];
                    while (new_dist < exp) {
                        if (__atomic_compare_exchange_n(
                                &distances[d], &exp, new_dist,
                                false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                            frontier_out[d] = true;
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (found) finished = false;
}

// Phase-2 uses a shared sparse frontier. Avoid scanning every vertex on the
// CPU when only a small fraction of vertices are active.
static void bfs_orion_cpu_sparse(
    orion*             g,
    uint64_t           n,
    const uint_t*      active_vertices,
    size_t             active_count,
    uint*              distances,
    std::vector<uint_t>& changed_vertices,
    std::vector<std::vector<uint_t>>& changed_tls,
    const int*          gpu_owned = nullptr)
{
    for (auto& local : changed_tls) local.clear();

    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t idx = 0; idx < (int64_t)active_count; ++idx) {
        auto& local_changed = changed_tls[omp_get_thread_num()];
        const uint_t u = active_vertices[idx];
        auto& vnode = g->nodes[u];
        if (gpu_owned && gpu_owned[vnode.blockID]) continue;
        block_t* b = g->blocks[vnode.blockID];
        if (!b || !b->dests) continue;

        const uint my_dist = distances[u];
        if (my_dist >= DIST_INFINITY) continue;
        const uint new_dist = my_dist + 1;

        const uint64_t base_end = g->base_end(u);
        for (uint64_t i = vnode.offset_this + 1; i < base_end; ++i) {
            uint_t w = b->dests[i];
            if (w >= n) continue;
            uint exp = distances[w];
            while (new_dist < exp) {
                if (__atomic_compare_exchange_n(
                        &distances[w], &exp, new_dist,
                        false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                    local_changed.push_back(w);
                    break;
                }
            }
        }

        if (vnode.delta_degree.load(std::memory_order_acquire) != 0) {
            for (auto* h : b->buffers) {
                if (!h || h->count.load(std::memory_order_acquire) == 0) continue;
                uint64_t begin = 0, end = 0;
                cpu_hash_source_range(h, u, &begin, &end);
                for (uint64_t i = begin; i < end; ++i) {
                    uint32_t slot_idx = h->dense_indices[i];
                    uint_t d = h->slots[slot_idx].dest.load(
                        std::memory_order_relaxed);
                    if (d >= n || h->slots[slot_idx].src != u) continue;
                    uint exp = distances[d];
                    while (new_dist < exp) {
                        if (__atomic_compare_exchange_n(
                                &distances[d], &exp, new_dist,
                                false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                            local_changed.push_back(d);
                            break;
                        }
                    }
                }
            }
        }
    }

    changed_vertices.clear();
    size_t changed_count = 0;
    for (const auto& local : changed_tls) changed_count += local.size();
    changed_vertices.reserve(changed_count);
    for (auto& local : changed_tls)
        changed_vertices.insert(changed_vertices.end(), local.begin(), local.end());
}

// ======================================================================
// Hot-block selection
// Seeds the cost model by ranking blocks by predicted CPU time saved per
// resident GPU byte. Runtime observations refine this estimate later.
// ======================================================================
static std::vector<uint32_t> select_hot_blocks(
    const orion& g,
    size_t combined_budget_bytes,
    const std::vector<uint64_t>& update_arena_bytes,
    const std::vector<uint32_t>& first_update_counts,
    size_t minimum_arena_bytes,
    size_t graph_limit_bytes,
    size_t& selected_arena_bytes)
{
    uint32_t nb = (uint32_t)g.blocks.size();
    std::vector<uint64_t> blk_edges(nb, 0);
    std::vector<uint64_t> blk_bytes(nb, 0);
    std::vector<double> benefit_per_byte(nb, 0.0);

    for (uint_t v = 0; v < g.n; ++v) {
        uint32_t bid = g.nodes[v].blockID;
        blk_edges[bid] += g.nodes[v].degree.load();
    }
    for (uint32_t b = 0; b < nb; ++b) {
        const block_t* block = g.blocks[b];
        if (!block) continue;
        uint64_t bytes =
            block->capacity *
            (sizeof(uint_t) +
             (block->weights ? sizeof(uint32_t) : 0));
        for (const hash_t* h : block->buffers)
            if (h) bytes += sizeof(gpu_hash_t) +
                            h->capacity *
                                (sizeof(gpu_hash_slot_t) + sizeof(uint32_t) +
                                 (h->weights ? sizeof(uint32_t) : 0));
        blk_bytes[b] = bytes;
        constexpr double seed_cpu_ns_per_edge = 5.0;
        constexpr double seed_gpu_ns_per_edge = 1.0;
        if (bytes > 0) {
            benefit_per_byte[b] =
                blk_edges[b] *
                (seed_cpu_ns_per_edge - seed_gpu_ns_per_edge) /
                (bytes + static_cast<double>(update_arena_bytes[b]));
        }
    }

    std::vector<uint32_t> order(nb);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) {
                  if (benefit_per_byte[a] != benefit_per_byte[b])
                      return benefit_per_byte[a] > benefit_per_byte[b];
                  return blk_edges[a] > blk_edges[b];
              });

    std::vector<uint32_t> hot;
    std::vector<unsigned char> selected(nb, 0);
    orion_update_memory::ResidencyBudget budget(
        combined_budget_bytes, minimum_arena_bytes, graph_limit_bytes);
    uint64_t resident_edges = 0;
    auto select = [&](uint32_t bid) {
        if (!g.blocks[bid] || selected[bid]) return false;
        if (!budget.add(blk_bytes[bid], update_arena_bytes[bid])) return false;
        selected[bid] = 1;
        hot.push_back(bid);
        resident_edges += blk_edges[bid];
        return true;
    };
    // Placement is independent of this batch's sampled update hits.
    for (uint32_t bid : order) select(bid);
    if (hot.empty())
        throw std::runtime_error(
            "GPU participation required: no graph block fits device memory");
    uint64_t signature = 1469598103934665603ULL;
    for (uint32_t bid = 0; bid < nb; ++bid) {
        signature ^= selected[bid] ? uint64_t(bid) + 1 : 0;
        signature *= 1099511628211ULL;
    }
    std::cout << "[Placement signature] " << signature << "\n";
    const size_t used = budget.graph;
    selected_arena_bytes = budget.arena();
    uint64_t gpu_update_edges = 0;
    for (uint32_t bid : hot) gpu_update_edges += first_update_counts[bid];
    std::cout << "[Joint placement] graph=" << used / (1ULL << 20)
              << " MB hash_arena=" << selected_arena_bytes / (1ULL << 20)
              << " MB combined_budget=" << combined_budget_bytes / (1ULL << 20)
              << " MB gpu_update_edges=" << gpu_update_edges << "\n";

    std::cout << "[Hot-block] " << hot.size() << '/' << nb
              << " blocks selected, " << resident_edges << " edges, ~"
              << used / (1024.0 * 1024.0) << " MB\n";
    return hot;
}

struct BlockMigrationPlan {
    std::vector<uint32_t> to_cpu;
    std::vector<uint32_t> to_gpu;
    std::vector<int> target_hot;

    bool empty() const { return to_cpu.empty() && to_gpu.empty(); }
};

class BlockResidencyManager {
public:
    BlockResidencyManager(const orion& cpu_graph,
                          const gpu_orion& gpu_graph,
                          size_t graph_budget_bytes)
        : stats_(cpu_graph.blocks.size()),
          graph_budget_bytes_(graph_budget_bytes)
    {
        for (uint_t v = 0; v < cpu_graph.n; ++v) {
            BlockRuntimeStats& stat =
                stats_[cpu_graph.nodes[v].blockID];
            const uint64_t degree = cpu_graph.nodes[v].degree.load();
            stat.live_edges += degree;
            stat.bfs_active_edges += degree;
        }
        for (uint32_t bid = 0; bid < stats_.size(); ++bid) {
            block_t* block = cpu_graph.blocks[bid];
            if (!block) continue;
            stats_[bid].storage_bytes =
                block->capacity *
                (sizeof(uint_t) +
                 (block->weights ? sizeof(uint32_t) : 0));
            for (hash_t* h : block->buffers) {
                if (!h) continue;
                stats_[bid].storage_bytes +=
                    sizeof(gpu_hash_t) +
                    h->capacity *
                        (sizeof(gpu_hash_slot_t) + sizeof(uint32_t) +
                         (h->weights ? sizeof(uint32_t) : 0));
                stats_[bid].delta_slots += h->capacity;
            }
            stats_[bid].cpu_ns_per_edge = cpu_ns_per_edge_;
            stats_[bid].gpu_ns_per_edge = gpu_ns_per_edge_;
        }

        const uint64_t initial_resident = gpu_graph.resident_storage_bytes();
        resident_target_bytes_ = std::max<uint64_t>(
            graph_budget_bytes_,
            (uint64_t)(initial_resident * 1.10));
    }

    void observe(const std::vector<uint32_t>& cpu_counts,
                 const std::vector<unsigned int>& gpu_counts,
                 double cpu_ms,
                 double gpu_ms)
    {
        uint64_t cpu_edges = 0;
        uint64_t gpu_edges = 0;
        for (uint32_t count : cpu_counts) cpu_edges += count;
        for (unsigned int count : gpu_counts) gpu_edges += count;
        update_ewma(cpu_ns_per_edge_,
                    cpu_edges ? cpu_ms * 1.0e6 / cpu_edges : 0.0);
        update_ewma(gpu_ns_per_edge_,
                    gpu_edges ? gpu_ms * 1.0e6 / gpu_edges : 0.0);

        for (size_t bid = 0; bid < stats_.size(); ++bid) {
            BlockRuntimeStats& stat = stats_[bid];
            stat.bfs_active_edges =
                (uint64_t)(stat.bfs_active_edges * 0.875);
            const uint64_t cpu_updates =
                bid < cpu_counts.size() ? cpu_counts[bid] : 0;
            const uint64_t gpu_updates =
                bid < gpu_counts.size() ? gpu_counts[bid] : 0;
            const uint64_t updates = cpu_updates + gpu_updates;
            stat.update_inserts += updates;
            stat.recent_update_edges =
                stat.recent_update_edges == 0.0
                    ? static_cast<double>(updates)
                    : stat.recent_update_edges * 0.5 +
                          static_cast<double>(updates) * 0.5;
            stat.bfs_active_edges +=
                updates * update_heat_weight_;
            stat.cpu_ns_per_edge = cpu_ns_per_edge_;
            stat.gpu_ns_per_edge = gpu_ns_per_edge_;
        }
        std::cout << "[Residency model] cpu=" << cpu_ns_per_edge_
                  << " ns/edge gpu=" << gpu_ns_per_edge_
                  << " ns/edge, observed cpu_edges=" << cpu_edges
                  << " gpu_edges=" << gpu_edges << "\n";
        ++round_;
    }

    BlockMigrationPlan make_plan(const orion& cpu_graph,
                                 const gpu_orion& gpu_graph)
    {
        BlockMigrationPlan plan;
        plan.target_hot.resize(stats_.size(), 0);
        for (uint32_t bid = 0; bid < stats_.size(); ++bid)
            plan.target_hot[bid] = gpu_graph.is_hot(bid) ? 1 : 0;

        const uint64_t resident = gpu_graph.resident_storage_bytes();
        const double arena_free = gpu_graph.update_arena_free_ratio();
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);

        double high_ratio = 0.95;
        double low_ratio = 0.70;
        uint64_t max_move = 256ull << 20;
        uint64_t keep_free = 1024ull << 20;
        int64_t cooldown_rounds = 4;
        double min_gain_ms = 0.05;
        if (const char* env = std::getenv("ORION_MIGRATE_HIGH"))
            high_ratio = std::atof(env);
        if (const char* env = std::getenv("ORION_MIGRATE_LOW"))
            low_ratio = std::atof(env);
        if (const char* env = std::getenv("ORION_MIGRATE_MAX_MB"))
            max_move = std::strtoull(env, nullptr, 10) << 20;
        if (const char* env = std::getenv("ORION_MIGRATE_KEEP_FREE_MB"))
            keep_free = std::strtoull(env, nullptr, 10) << 20;
        if (const char* env = std::getenv("ORION_MIGRATE_COOLDOWN"))
            cooldown_rounds = std::strtoll(env, nullptr, 10);
        if (const char* env = std::getenv("ORION_MIGRATE_MIN_GAIN_MS"))
            min_gain_ms = std::atof(env);

        if (max_move == 0) return plan;

        const bool soft_budget_exceeded =
            resident_target_bytes_ > 0 &&
            resident > (uint64_t)(resident_target_bytes_ * high_ratio);
        const double target_ratio = (low_ratio + high_ratio) * 0.5;
        const uint64_t midpoint_bytes =
            (uint64_t)(resident_target_bytes_ * target_ratio);
        const bool pressure =
            arena_free < 0.08 || soft_budget_exceeded;
        if (std::getenv("ORION_MIGRATION_TRACE")) {
            const double mib = double(1ull << 20);
            std::cout << "[Migration decision inputs] resident_mib=" << resident/mib
                      << " resident_base_mib=" << gpu_graph.resident_base_bytes()/mib
                      << " target_mib=" << resident_target_bytes_/mib
                      << " resident_ratio=" << double(resident)/resident_target_bytes_
                      << " update_arena_capacity_mib=" << gpu_graph.update_arena_capacity_bytes()/mib
                      << " update_arena_free_ratio=" << arena_free
                      << " device_free_mib=" << free_mem/mib
                      << " device_total_mib=" << total_mem/mib
                      << " high=" << high_ratio << " low=" << low_ratio
                      << " midpoint_ratio=" << target_ratio
                      << " midpoint_mib=" << midpoint_bytes/mib
                      << " device_free_gate_enabled=0"
                      << " pressure_free_threshold_mib="
                      << (keep_free+std::min<uint64_t>(max_move,keep_free))/mib
                      << " arena_pressure=" << (arena_free < 0.08)
                      << " soft_budget_exceeded=" << soft_budget_exceeded
                      << " device_free_low="
                      << (free_mem < keep_free+std::min<uint64_t>(max_move,keep_free))
                      << " pressure=" << pressure << "\n";
        }

        if (pressure) {
            std::vector<uint32_t> candidates;
            for (uint32_t bid = 0; bid < stats_.size(); ++bid) {
                if (gpu_graph.is_hot(bid) &&
                    cooldown_elapsed(bid, cooldown_rounds))
                    candidates.push_back(bid);
            }
            std::sort(candidates.begin(), candidates.end(),
                      [&](uint32_t a, uint32_t b) {
                          return predicted_compute_gain_ms(a) <
                                 predicted_compute_gain_ms(b);
                      });

            uint64_t target = resident > midpoint_bytes
                ? resident - midpoint_bytes : (64ull << 20);
            // High-watermark reclamation must reach the midpoint. A fixed
            // throughput-oriented move cap must not truncate this target.
            if (!soft_budget_exceeded) target = std::min(target, max_move);
            uint64_t selected = 0;
            for (uint32_t bid : candidates) {
                plan.to_cpu.push_back(bid);
                plan.target_hot[bid] = 0;
                selected += gpu_graph.block_storage_bytes(bid);
                mark_migrated(bid);
                if (selected >= target) break;
            }
            if (std::getenv("ORION_MIGRATION_TRACE"))
                std::cout << "[Migration release target] requested_mib="
                          << double(target)/(1ull<<20)
                          << " selected_mib=" << double(selected)/(1ull<<20)
                          << " midpoint_reached="
                          << (resident <= selected || resident-selected <= midpoint_bytes)
                          << "\n";
            if (!plan.to_cpu.empty()) std::cout
                      << "[Block migration plan] GPU pressure: resident="
                      << resident / (1024.0 * 1024.0)
                      << " MB arena_free=" << arena_free * 100.0
                      << "%, evict " << plan.to_cpu.size()
                      << " cold blocks (~" << selected / (1024.0 * 1024.0)
                      << " MB)\n";
        } else if (resident_target_bytes_ > 0 &&
                   resident < (uint64_t)(resident_target_bytes_ * low_ratio) &&
                   free_mem > keep_free) {
            std::vector<uint32_t> candidates;
            for (uint32_t bid = 0; bid < stats_.size(); ++bid) {
                block_t* b = cpu_graph.blocks[bid];
                if (!gpu_graph.is_hot(bid) && b && b->dests &&
                    cooldown_elapsed(bid, cooldown_rounds) &&
                    net_migration_gain_ms(bid) >= min_gain_ms)
                    candidates.push_back(bid);
            }
            std::sort(candidates.begin(), candidates.end(),
                      [&](uint32_t a, uint32_t b) {
                          const double a_score =
                              net_migration_gain_ms(a) /
                              std::max<uint64_t>(1, stats_[a].storage_bytes);
                          const double b_score =
                              net_migration_gain_ms(b) /
                              std::max<uint64_t>(1, stats_[b].storage_bytes);
                          return a_score > b_score;
                      });

            uint64_t available = std::min<uint64_t>(free_mem - keep_free,
                                                    max_move);
            available = std::min<uint64_t>(available,
                midpoint_bytes > resident ? midpoint_bytes - resident : 0);
            uint64_t selected = 0;
            for (uint32_t bid : candidates) {
                block_t* b = cpu_graph.blocks[bid];
                uint64_t bytes =
                    b->capacity *
                    (sizeof(uint_t) +
                     (b->weights ? sizeof(uint32_t) : 0));
                for (hash_t* h : b->buffers)
                    if (h) bytes += h->capacity *
                        (sizeof(hash_slot_t) + sizeof(uint32_t) +
                         (h->weights ? sizeof(uint32_t) : 0));
                if (selected + bytes > available) continue;
                plan.to_gpu.push_back(bid);
                plan.target_hot[bid] = 1;
                selected += bytes;
                mark_migrated(bid);
            }
            if (!plan.to_gpu.empty()) {
                std::cout << "[Block migration plan] GPU under-filled: resident="
                          << resident / (1024.0 * 1024.0)
                          << " MB free=" << free_mem / (1024.0 * 1024.0)
                          << " MB, promote " << plan.to_gpu.size()
                          << " hot blocks (~" << selected / (1024.0 * 1024.0)
                          << " MB), predicted gain="
                          << selected_gain_ms(plan.to_gpu) << " ms\n";
            }
        }
        if (std::getenv("ORION_MIGRATION_TRACE"))
            std::cout << "[Migration decision result] evict=" << plan.to_cpu.size()
                      << " promote=" << plan.to_gpu.size() << "\n";
        return plan;
    }

private:
    static void update_ewma(double& value, double sample) {
        if (sample <= 0.0) return;
        value = value <= 0.0 ? sample : value * 0.8 + sample * 0.2;
    }

    bool cooldown_elapsed(uint32_t bid, int64_t cooldown_rounds) const {
        const int64_t last = stats_[bid].last_migration_round;
        return last < 0 || round_ - last >= cooldown_rounds;
    }

    void mark_migrated(uint32_t bid) {
        stats_[bid].last_migration_round = round_;
    }

    double predicted_compute_gain_ms(uint32_t bid) const {
        const BlockRuntimeStats& stat = stats_[bid];
        return stat.bfs_active_edges *
               std::max(0.0, stat.cpu_ns_per_edge - stat.gpu_ns_per_edge) /
               1.0e6;
    }

    double net_migration_gain_ms(uint32_t bid) const {
        constexpr double pcie_bytes_per_ms = 12.0 * 1024.0 * 1024.0;
        constexpr double unhidden_fraction = 0.10;
        const double migration_ms =
            stats_[bid].storage_bytes / pcie_bytes_per_ms;
        return predicted_compute_gain_ms(bid) -
               migration_ms * unhidden_fraction;
    }

    double selected_gain_ms(const std::vector<uint32_t>& blocks) const {
        double gain = 0.0;
        for (uint32_t bid : blocks) gain += net_migration_gain_ms(bid);
        return gain;
    }

    std::vector<BlockRuntimeStats> stats_;
    size_t graph_budget_bytes_;
    uint64_t resident_target_bytes_ = 0;
    int64_t round_ = 0;
    double cpu_ns_per_edge_ = 5.0;
    double gpu_ns_per_edge_ = 1.0;
    static constexpr uint64_t update_heat_weight_ = 128;
};

struct BfsWorkspace {
    uint64_t n = 0;
    uint* d_distances = nullptr;
    uint_t* d_active = nullptr;
    uint_t* d_changed = nullptr;
    uint* d_changed_dist = nullptr;
    uint* d_changed_count = nullptr;
    uint* d_changed_epoch = nullptr;
    uint_t* d_high_active = nullptr;
    uint* d_high_count = nullptr;
    bool* d_frontier1 = nullptr;
    bool* d_frontier2 = nullptr;
    bool* d_finished = nullptr;
    cudaStream_t compute_stream = nullptr;
    uint gpu_epoch = 1;
    bool used_discovery_bitmap = false;
    uint host_epoch = 1;

    std::vector<uint> h_gpu_dist;
    std::vector<uint> host_seen;
    std::vector<uint_t> cpu_active;
    std::vector<uint_t> cpu_changed;
    std::vector<uint_t> gpu_changed;
    std::vector<uint> gpu_changed_dist;
    std::vector<uint> active_distances;
    std::vector<std::vector<uint_t>> cpu_changed_tls;
    std::vector<std::vector<uint_t>> initial_active_tls;

    explicit BfsWorkspace(uint64_t num_nodes, bool use_gpu)
        : n(num_nodes),
          h_gpu_dist(num_nodes, DIST_INFINITY),
          host_seen(num_nodes, 0),
          cpu_changed_tls(omp_get_max_threads()),
          initial_active_tls(omp_get_max_threads())
    {
        if (!use_gpu) return;
        int least_priority = 0;
        int greatest_priority = 0;
        gpuErrorcheck(cudaDeviceGetStreamPriorityRange(
            &least_priority, &greatest_priority));
        gpuErrorcheck(cudaStreamCreateWithPriority(
            &compute_stream, cudaStreamNonBlocking, greatest_priority));
        gpuErrorcheck(cudaMalloc(&d_distances, n * sizeof(uint)));
        gpuErrorcheck(cudaMalloc(&d_active, n * sizeof(uint_t)));
        gpuErrorcheck(cudaMalloc(&d_changed, n * sizeof(uint_t)));
        gpuErrorcheck(cudaMalloc(&d_changed_dist, n * sizeof(uint)));
        gpuErrorcheck(cudaMalloc(&d_changed_count, sizeof(uint)));
        gpuErrorcheck(cudaMalloc(&d_changed_epoch, n * sizeof(uint)));
        const char* compact = std::getenv("ORION_COMPACT_HIGH_FRONTIER");
        if (compact && std::strcmp(compact, "0") != 0) {
            gpuErrorcheck(cudaMalloc(&d_high_active, n * sizeof(uint_t)));
            gpuErrorcheck(cudaMalloc(&d_high_count, sizeof(uint)));
        }
        gpuErrorcheck(cudaMalloc(&d_frontier1, n * sizeof(bool)));
        gpuErrorcheck(cudaMalloc(&d_frontier2, n * sizeof(bool)));
        gpuErrorcheck(cudaMalloc(&d_finished, sizeof(bool)));
        gpuErrorcheck(cudaMemset(d_changed_epoch, 0, n * sizeof(uint)));
    }

    ~BfsWorkspace() {
        if (d_distances) cudaFree(d_distances);
        if (d_active) cudaFree(d_active);
        if (d_changed) cudaFree(d_changed);
        if (d_changed_dist) cudaFree(d_changed_dist);
        if (d_changed_count) cudaFree(d_changed_count);
        if (d_changed_epoch) cudaFree(d_changed_epoch);
        if (d_high_active) cudaFree(d_high_active);
        if (d_high_count) cudaFree(d_high_count);
        if (d_frontier1) cudaFree(d_frontier1);
        if (d_frontier2) cudaFree(d_frontier2);
        if (d_finished) cudaFree(d_finished);
        if (compute_stream) cudaStreamDestroy(compute_stream);
    }

    uint next_gpu_epoch() {
        ++gpu_epoch;
        if (gpu_epoch == 0) {
            gpuErrorcheck(cudaMemset(d_changed_epoch, 0, n * sizeof(uint)));
            gpu_epoch = 1;
        }
        return gpu_epoch;
    }

    uint next_host_epoch() {
        ++host_epoch;
        if (host_epoch == 0) {
            std::fill(host_seen.begin(), host_seen.end(), 0);
            host_epoch = 1;
        }
        return host_epoch;
    }

};

// ======================================================================
// Phase-1 (async) + Phase-2 (sync convergence) BFS over the current graph
// state. Resets the GPU/CPU scratch buffers for a fresh run, then writes
// the converged distances into h_dist. Used both for the initial
// computation and for each update round's re-computation.
// ======================================================================
static void run_bfs_computation(
    orion&             cpu_graph,
    gpu_orion&         gpu_graph,
    uint64_t           num_nodes,
    uint64_t           source_node,
    bool               use_cpu,
    bool               use_gpu,
    BfsWorkspace&      workspace,
    std::vector<uint>& h_dist)
{
    NvtxRange compute_range("Pipeline/BFS computation", 0xFF4E79A7u);
    Timer timer;
    cudaStream_t compute_stream = workspace.compute_stream;
    using profile_clock = std::chrono::steady_clock;
    auto elapsed_ms = [](profile_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(
                   profile_clock::now() - start).count();
    };

    // ---- Reset state for this run ----
    std::fill(h_dist.begin(), h_dist.end(), DIST_INFINITY);
    h_dist[source_node] = 0u;

    if (use_gpu) {
        gpuErrorcheck(cudaMemsetAsync(workspace.d_distances, 0xFF,
                                      num_nodes * sizeof(uint),
                                      compute_stream));
        uint sd = 0;
        uint_t source = (uint_t)source_node;
        if (!use_cpu) {
            gpuErrorcheck(cudaMemsetAsync(workspace.d_changed_epoch, 0,
                ((num_nodes + 31) / 32) * sizeof(uint), compute_stream));
            const uint source_bit = 1u << (source & 31u);
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.d_changed_epoch + (source >> 5), &source_bit,
                sizeof(uint), cudaMemcpyHostToDevice, compute_stream));
        } else if (workspace.used_discovery_bitmap) {
            // A later heterogeneous run must not interpret bitmap words as
            // per-vertex epochs if residency changes between computations.
            gpuErrorcheck(cudaMemsetAsync(workspace.d_changed_epoch, 0,
                num_nodes * sizeof(uint), compute_stream));
            workspace.gpu_epoch = 1;
        }
        workspace.used_discovery_bitmap = !use_cpu;
        gpuErrorcheck(cudaMemcpyAsync(workspace.d_distances + source_node,
                                      &sd, sizeof(uint), cudaMemcpyHostToDevice,
                                      compute_stream));
        gpuErrorcheck(cudaMemcpyAsync(workspace.d_active, &source,
                                      sizeof(uint_t), cudaMemcpyHostToDevice,
                                      compute_stream));
        // Subway starts its processing timer after algorithm-state
        // initialization and initial H2D copies have completed.
        gpuErrorcheck(cudaStreamSynchronize(compute_stream));
    }

    Timer subway_processing_timer;
    double subway_processing_ms = -1.0;
    subway_processing_timer.Start();

    // ------------------------------------------------------------------
    // Phase-1: async BFS
    //   CPU traverses cold-block adjacency lists, GPU traverses hot-block
    //   ones. Both run independently until local convergence.
    // ------------------------------------------------------------------
    std::cout << "Phase-1: async BFS (CPU cold-blocks ‖ GPU hot-blocks)...\n";
    orion_nvtx_push("BFS/Phase-1 async");
    timer.Start();

    std::thread phase1_cpu_worker;
    if (use_cpu) {
        phase1_cpu_worker = std::thread([&] {
                workspace.cpu_active.clear();
                workspace.cpu_active.push_back((uint_t)source_node);
                uint itr = 0;
                while (!workspace.cpu_active.empty()) {
                    bfs_orion_cpu_sparse(
                        &cpu_graph, num_nodes,
                        workspace.cpu_active.data(), workspace.cpu_active.size(),
                        h_dist.data(), workspace.cpu_changed,
                        workspace.cpu_changed_tls,
                        use_gpu ? gpu_graph.host_hot_data() : nullptr);
                    workspace.cpu_active.swap(workspace.cpu_changed);
                    ++itr;
                }
                std::cout << "[CPU] Phase-1 done — " << itr << " iters\n";
        });
    }

    if (use_gpu) {
        const int BLK = 256;
        gpu_graph.start_migration_copies(compute_stream);
        uint active_count = 1;
        uint itr = 0;
        uint sparse_iters = 0;
        uint dense_iters = 0;
        uint64_t sparse_vertex_visits = 0;
        uint peak_frontier = active_count;
        uint dense_threshold = UINT32_MAX;
        if (const char* env = std::getenv("ORION_BFS_SPARSE_LIMIT")) {
            const unsigned long parsed = std::strtoul(env, nullptr, 10);
            dense_threshold = parsed > UINT32_MAX
                ? UINT32_MAX
                : (uint)parsed;
        }
        while (active_count > 0 && active_count < dense_threshold) {
            sparse_vertex_visits += active_count;
            peak_frontier = std::max(peak_frontier, active_count);
            gpuErrorcheck(cudaMemsetAsync(workspace.d_changed_count, 0,
                                          sizeof(uint), compute_stream));
            launch_bfs_orion_gpu_sparse(
                num_nodes, gpu_graph.blocks, gpu_graph.nodes,
                gpu_graph.is_hot_block,
                workspace.d_active, active_count, workspace.d_distances,
                workspace.gpu_epoch, workspace.d_changed_epoch,
                workspace.d_changed, workspace.d_changed_count,
                workspace.d_high_active, workspace.d_high_count,
                !use_cpu,
                compute_stream);
            gpuErrorcheck(cudaMemcpyAsync(&active_count,
                                          workspace.d_changed_count,
                                          sizeof(uint), cudaMemcpyDeviceToHost,
                                          compute_stream));
            gpuErrorcheck(cudaStreamSynchronize(compute_stream));
            std::swap(workspace.d_active, workspace.d_changed);
            workspace.next_gpu_epoch();
            ++itr;
            ++sparse_iters;
        }

        if (active_count > 0) {
            gpuErrorcheck(cudaMemsetAsync(workspace.d_frontier1, 0,
                                          num_nodes * sizeof(bool),
                                          compute_stream));
            gpuErrorcheck(cudaMemsetAsync(workspace.d_frontier2, 0,
                                          num_nodes * sizeof(bool),
                                          compute_stream));
            const unsigned mark_grid = (active_count + BLK - 1) / BLK;
            mark_dense_frontier<<<mark_grid, BLK, 0, compute_stream>>>(
                workspace.d_active, active_count, workspace.d_frontier1);
            gpuErrorcheck(cudaGetLastError());

            bool done = false;
            bool* d_in = workspace.d_frontier1;
            bool* d_out = workspace.d_frontier2;
            const unsigned dense_grid = (num_nodes + 511) / 512;
            while (!done) {
                done = true;
                gpuErrorcheck(cudaMemcpyAsync(workspace.d_finished, &done,
                                              sizeof(bool),
                                              cudaMemcpyHostToDevice,
                                              compute_stream));
                gpuErrorcheck(cudaMemsetAsync(d_out, 0,
                                              num_nodes * sizeof(bool),
                                              compute_stream));
                bfs_orion_gpu<<<dense_grid, 512, 0, compute_stream>>>(
                    num_nodes, gpu_graph.blocks, gpu_graph.nodes,
                    gpu_graph.is_hot_block, workspace.d_finished,
                    d_in, d_out, workspace.d_distances);
                gpuErrorcheck(cudaGetLastError());
                gpuErrorcheck(cudaMemcpyAsync(&done, workspace.d_finished,
                                              sizeof(bool),
                                              cudaMemcpyDeviceToHost,
                                              compute_stream));
                gpuErrorcheck(cudaStreamSynchronize(compute_stream));
                std::swap(d_in, d_out);
                ++itr;
                ++dense_iters;
            }
        }
        std::cout << "[GPU] Phase-1 done — " << itr
                  << " iters (sparse=" << sparse_iters
                  << ", dense=" << dense_iters
                  << ", sparse_vertex_visits=" << sparse_vertex_visits
                  << ", peak_frontier=" << peak_frontier << ")\n";
    }
    if (phase1_cpu_worker.joinable()) phase1_cpu_worker.join();
    if (!(use_cpu && use_gpu))
        subway_processing_ms = subway_processing_timer.Finish();
    std::cout << "Phase-1 total: " << timer.Finish() << " ms\n";
    orion_nvtx_pop();

    // ------------------------------------------------------------------
    // Phase-2: sync convergence
    //   1) Merge Phase-1 results; initialise cross-device frontier.
    //   2) Iteratively run one BFS step on both sides from the shared frontier.
    //   3) After each step, merge distances and rebuild the frontier.
    //   4) Stop when neither side found any improvement.
    //   GPU-only mode (no cold blocks) needs no convergence: Phase-1 already
    //   covered the whole graph, so h_dist already equals the GPU result.
    // ------------------------------------------------------------------
    std::cout << "Phase-2: sync convergence...\n";
    orion_nvtx_push("BFS/Phase-2 sparse sync");
    timer.Start();

    double p2_initial_d2h_ms = 0.0;
    double p2_initial_merge_ms = 0.0;
    double p2_alloc_ms = 0.0;
    double p2_initial_h2d_ms = 0.0;
    double p2_sparse_h2d_ms = 0.0;
    double p2_gpu_reset_ms = 0.0;
    double p2_cpu_step_ms = 0.0;
    double p2_gpu_step_ms = 0.0;
    double p2_count_d2h_ms = 0.0;
    double p2_sparse_d2h_ms = 0.0;
    double p2_merge_ms = 0.0;
    uint64_t p2_h2d_vertices = 0;
    uint64_t p2_d2h_vertices = 0;

    std::vector<uint>& h_dist_gpu = workspace.h_gpu_dist;
    if (use_gpu) {
        auto t = profile_clock::now();
        uint* phase1_host_result =
            use_cpu ? h_dist_gpu.data() : h_dist.data();
        gpuErrorcheck(cudaMemcpyAsync(phase1_host_result, workspace.d_distances,
                                      num_nodes * sizeof(uint),
                                      cudaMemcpyDeviceToHost, compute_stream));
        gpuErrorcheck(cudaStreamSynchronize(compute_stream));
        p2_initial_d2h_ms += elapsed_ms(t);
    }

    bool p2_active = false;
    auto& initial_active_tls = workspace.initial_active_tls;
    for (auto& local : initial_active_tls) local.clear();

    std::vector<uint_t> active_vertices;
    uint64_t initial_finite = 0;
    if (!use_cpu) {
        // Phase-1 covered the complete graph. The D2H above already wrote the
        // final result, so do not build a huge list of every finite GPU vertex.
        for (uint64_t i = 0; i < num_nodes; ++i) {
            if (h_dist[i] != DIST_INFINITY) ++initial_finite;
        }
        std::cout << "GPU-only mode — skipping Phase-2, using Phase-1 GPU result as final\n";
    } else {
        auto initial_merge_start = profile_clock::now();
        const size_t blocks = cpu_graph.blocks.size();
        const uint64_t width = orion_vertices_per_block(num_nodes, blocks);
        #pragma omp parallel for reduction(+:initial_finite)
        for (size_t block = 0; block < blocks; ++block) {
            const bool hot = use_gpu && gpu_graph.is_hot(block);
            const uint64_t end = std::min<uint64_t>(num_nodes, (block + 1) * width);
            auto& active = initial_active_tls[omp_get_thread_num()];
            for (uint64_t i = block * width; i < end; ++i) {
                const uint dg = h_dist_gpu[i];
                const uint dc = h_dist[i];
                h_dist[i] = std::min(dg, dc);
                initial_finite += h_dist[i] != DIST_INFINITY;
                // Local convergence already expanded this vertex at its owner's distance.
                if (hot ? dc < dg : dg < dc) active.push_back(i);
            }
        }
        size_t initial_active_count = 0;
        for (const auto& local : initial_active_tls)
            initial_active_count += local.size();
        active_vertices.reserve(initial_active_count);
        for (auto& local : initial_active_tls)
            active_vertices.insert(active_vertices.end(),
                                   local.begin(), local.end());
        p2_initial_merge_ms += elapsed_ms(initial_merge_start);
        p2_active = !active_vertices.empty();
    }
    std::cout << "[Phase-2 state] initial_finite=" << initial_finite
              << " initial_active=" << active_vertices.size() << "\n";

    uint_t* d_p2_active = workspace.d_active;
    uint_t* d_p2_changed = workspace.d_changed;
    uint* d_p2_changed_dist = workspace.d_changed_dist;
    uint* d_p2_changed_count = workspace.d_changed_count;
    uint* d_p2_changed_epoch = workspace.d_changed_epoch;

    if (use_gpu && p2_active) {
        auto t = profile_clock::now();
        // Phase-1 distances are merged once. Subsequent synchronization is sparse.
        gpuErrorcheck(cudaMemcpyAsync(workspace.d_distances, h_dist.data(),
                                      num_nodes * sizeof(uint),
                                      cudaMemcpyHostToDevice, compute_stream));
        gpuErrorcheck(cudaMemcpyAsync(d_p2_active, active_vertices.data(),
                                      active_vertices.size() * sizeof(uint_t),
                                      cudaMemcpyHostToDevice, compute_stream));
        gpuErrorcheck(cudaStreamSynchronize(compute_stream));
        p2_initial_h2d_ms += elapsed_ms(t);
    }

    std::vector<uint_t>& cpu_changed = workspace.cpu_changed;
    std::vector<uint_t>& gpu_changed = workspace.gpu_changed;
    std::vector<uint>& gpu_changed_dist = workspace.gpu_changed_dist;
    std::vector<uint>& active_distances = workspace.active_distances;
    std::vector<uint>& host_seen = workspace.host_seen;
    uint gpu_epoch = workspace.gpu_epoch;

    uint sync_itr = 0;
    uint p2_loop_iters = 0;
    while (p2_active) {
        ++p2_loop_iters;
        if (use_gpu) {
            auto t = profile_clock::now();
            gpuErrorcheck(cudaMemsetAsync(d_p2_changed_count, 0, sizeof(uint),
                                          compute_stream));
            p2_gpu_reset_ms += elapsed_ms(t);
        }

        double cpu_step_ms = 0.0;
        double gpu_step_ms = 0.0;
        uint gpu_changed_count = 0;
        std::thread cpu_worker;
        if (use_cpu) {
            cpu_worker = std::thread([&] {
                auto section_start = profile_clock::now();
                bfs_orion_cpu_sparse(&cpu_graph, num_nodes,
                                     active_vertices.data(), active_vertices.size(),
                                     h_dist.data(), cpu_changed,
                                     workspace.cpu_changed_tls,
                                     use_gpu ? gpu_graph.host_hot_data() : nullptr);
                cpu_step_ms = elapsed_ms(section_start);
            });
        }
        if (use_gpu) {
            auto section_start = profile_clock::now();
            const int BLK = 256;
            launch_bfs_orion_gpu_sparse(
                num_nodes,
                gpu_graph.blocks, gpu_graph.nodes, gpu_graph.is_hot_block,
                d_p2_active, (uint)active_vertices.size(), workspace.d_distances,
                gpu_epoch, d_p2_changed_epoch,
                d_p2_changed, d_p2_changed_count,
                workspace.d_high_active, workspace.d_high_count,
                false,
                compute_stream);
            gpuErrorcheck(cudaStreamSynchronize(compute_stream));
            gpu_step_ms = elapsed_ms(section_start);

            auto t = profile_clock::now();
            gpuErrorcheck(cudaMemcpyAsync(&gpu_changed_count,
                                          d_p2_changed_count, sizeof(uint),
                                          cudaMemcpyDeviceToHost,
                                          compute_stream));
            gpuErrorcheck(cudaStreamSynchronize(compute_stream));
            p2_count_d2h_ms += elapsed_ms(t);

            gpu_changed.resize(gpu_changed_count);
            gpu_changed_dist.resize(gpu_changed_count);
            if (gpu_changed_count > 0) {
                const unsigned gather_grid =
                    (gpu_changed_count + BLK - 1) / BLK;
                gather_sparse_distances<<<gather_grid, BLK, 0, compute_stream>>>(
                    d_p2_changed, gpu_changed_count,
                    workspace.d_distances, d_p2_changed_dist);
                gpuErrorcheck(cudaGetLastError());
                t = profile_clock::now();
                gpuErrorcheck(cudaMemcpyAsync(
                    gpu_changed.data(), d_p2_changed,
                    gpu_changed_count * sizeof(uint_t),
                    cudaMemcpyDeviceToHost, compute_stream));
                gpuErrorcheck(cudaMemcpyAsync(
                    gpu_changed_dist.data(), d_p2_changed_dist,
                    gpu_changed_count * sizeof(uint),
                    cudaMemcpyDeviceToHost, compute_stream));
                gpuErrorcheck(cudaStreamSynchronize(compute_stream));
                p2_sparse_d2h_ms += elapsed_ms(t);
                p2_d2h_vertices += gpu_changed_count;
            }
        }
        if (cpu_worker.joinable()) cpu_worker.join();
        p2_cpu_step_ms += cpu_step_ms;
        p2_gpu_step_ms += gpu_step_ms;

        auto t = profile_clock::now();
        active_vertices.clear();
        active_vertices.reserve(cpu_changed.size() + gpu_changed.size());
        const uint host_epoch = workspace.next_host_epoch();
        for (uint_t v : cpu_changed) {
            if (host_seen[v] != host_epoch) {
                host_seen[v] = host_epoch;
                active_vertices.push_back(v);
            }
        }
        for (size_t i = 0; i < gpu_changed.size(); ++i) {
            uint_t v = gpu_changed[i];
            h_dist[v] = std::min(h_dist[v], gpu_changed_dist[i]);
            if (host_seen[v] != host_epoch) {
                host_seen[v] = host_epoch;
                active_vertices.push_back(v);
            }
        }
        p2_merge_ms += elapsed_ms(t);

        p2_active = !active_vertices.empty();
        if (p2_active) {
            active_distances.resize(active_vertices.size());
            for (size_t i = 0; i < active_vertices.size(); ++i)
                active_distances[i] = h_dist[active_vertices[i]];

            if (use_gpu) {
                t = profile_clock::now();
                gpuErrorcheck(cudaMemcpyAsync(
                    d_p2_active, active_vertices.data(),
                    active_vertices.size() * sizeof(uint_t),
                    cudaMemcpyHostToDevice, compute_stream));
                gpuErrorcheck(cudaMemcpyAsync(
                    d_p2_changed_dist, active_distances.data(),
                    active_distances.size() * sizeof(uint),
                    cudaMemcpyHostToDevice, compute_stream));
                const int BLK = 256;
                const unsigned GRD =
                    (unsigned)((active_vertices.size() + BLK - 1) / BLK);
                apply_sparse_distances<<<GRD, BLK, 0, compute_stream>>>(
                    d_p2_active, d_p2_changed_dist,
                    (uint)active_vertices.size(), workspace.d_distances);
                gpuErrorcheck(cudaGetLastError());
                gpuErrorcheck(cudaStreamSynchronize(compute_stream));
                p2_sparse_h2d_ms += elapsed_ms(t);
                p2_h2d_vertices += active_vertices.size();
            }
            ++sync_itr;
        }
        gpu_epoch = workspace.next_gpu_epoch();
    }

    if (subway_processing_ms < 0.0)
        subway_processing_ms = subway_processing_timer.Finish();
    double phase2_total_ms = timer.Finish();
    uint64_t final_finite = initial_finite;
    if (use_cpu) {
        final_finite = 0;
        for (uint value : h_dist)
            if (value != DIST_INFINITY) ++final_finite;
    }
    std::cout << "Phase-2 done — " << sync_itr
              << " sync iters in " << phase2_total_ms << " ms"
              << " finite=" << final_finite << "\n";
    std::cout << "[Phase-2 profile] init_d2h=" << p2_initial_d2h_ms
              << "ms init_merge=" << p2_initial_merge_ms
              << "ms alloc=" << p2_alloc_ms
              << "ms init_h2d=" << p2_initial_h2d_ms << "ms\n"
              << "  sparse_h2d=" << p2_sparse_h2d_ms
              << "ms gpu_reset=" << p2_gpu_reset_ms
              << "ms count_d2h=" << p2_count_d2h_ms << "ms\n"
              << "  cpu_step=" << p2_cpu_step_ms
              << "ms gpu_step=" << p2_gpu_step_ms
              << "ms sparse_d2h=" << p2_sparse_d2h_ms
              << "ms host_merge=" << p2_merge_ms << "ms\n"
              << "  sparse_vertices: d2h=" << p2_d2h_vertices
              << " h2d=" << p2_h2d_vertices << "\n";
    std::cout << "[BFS] Subway-compatible processing="
              << subway_processing_ms
              << " ms (excludes initialization and final result materialization)\n";
    if (p2_loop_iters > 0) {
        const double iters = static_cast<double>(p2_loop_iters);
        std::cout << "[Phase-2 profile/iter] cpu_step=" << p2_cpu_step_ms / iters
                  << "ms gpu_step=" << p2_gpu_step_ms / iters
                  << "ms sparse_PCIe="
                  << ((p2_d2h_vertices + p2_h2d_vertices) * 2.0 * sizeof(uint))
                         / (1024.0 * 1024.0)
                  << " MiB total, loop_iters=" << p2_loop_iters << "\n";
    }

    orion_nvtx_pop();
}

// ======================================================================
// Generate a synthetic edge batch for one update round.
// Run before the round timer starts — edge generation is test-data setup,
// not part of the graph-update or query time being measured.
// ======================================================================
static void generate_update_batch(
    uint64_t                    num_nodes,
    uint                        batch_size,
    thrust::host_vector<Edge>&  upd_edges,
    uint                        seed = 1)
{
    Timer timer;

    std::cout << "Generating update batch (" << batch_size
              << " edges, seed=" << seed << ")...\n";
    timer.Start();

    size_t nn = 1ull << (log2_up(num_nodes) - 1);
    if (nn == 0) nn = 1;
    const char* directory = std::getenv("ORION_UPDATE_STREAM_CACHE");
    std::string cached;
    if (directory && *directory) {
        cached = orion_stream_cache::path(directory, nn, batch_size, seed);
        uint64_t hash = 0;
        if (orion_stream_cache::load(cached, nn, batch_size, seed, upd_edges, hash)) {
            std::cout << "UPDATE_STREAM protocol=rmat-generation-order-v2 vertices="
                      << nn << " batch=" << upd_edges.size() << " seed=" << seed
                      << " hash=" << hash << std::endl;
            std::cout << "[Update cache hit] " << cached << " load_verify_ms="
                      << timer.Finish() << "\n";
            return;
        }
    }
    batch_generator((uint)nn, batch_size, upd_edges, seed);
    if (!cached.empty()) {
        orion_stream_cache::save(cached, nn, seed, upd_edges);
        std::cout << "[Update cache saved] " << cached << "\n";
    }

    std::cout << "Generated " << upd_edges.size() << " edges in "
              << timer.Finish() << " ms\n";
}

struct PinnedUpdateStaging {
    uint64_t* edge_pairs = nullptr;
    uint64_t pair_capacity = 0;

    ~PinnedUpdateStaging() {
        if (edge_pairs) cudaFreeHost(edge_pairs);
    }

    void reserve_pairs(uint64_t count) {
        if (pair_capacity >= count) return;
        if (edge_pairs) gpuErrorcheck(cudaFreeHost(edge_pairs));
        gpuErrorcheck(cudaMallocHost(&edge_pairs, count * sizeof(uint64_t)));
        pair_capacity = count;
    }
};

struct PreparedUpdate {
    std::vector<uint_t>   cpu_src;
    std::vector<uint_t>   cpu_dst;
    std::vector<uint32_t> cpu_wt;
    std::vector<uint32_t> cpu_block_counts;
    std::vector<uint64_t> cpu_block_offsets;

    std::vector<unsigned int> gpu_block_counts_hint;
    uint_t*  d_upd_src = nullptr;
    uint_t*  d_upd_dst = nullptr;
    uint64_t gpu_count = 0;

    double route_ms = 0.0;
    double upload_enqueue_ms = 0.0;

    uint64_t* pinned_edge_pairs = nullptr;
    cudaEvent_t upload_ready_event = nullptr;
    bool upload_event_recorded = false;

    PreparedUpdate() = default;
    PreparedUpdate(const PreparedUpdate&) = delete;
    PreparedUpdate& operator=(const PreparedUpdate&) = delete;

    PreparedUpdate(PreparedUpdate&& other) noexcept {
        move_from(other);
    }

    PreparedUpdate& operator=(PreparedUpdate&& other) noexcept {
        if (this != &other) {
            release();
            move_from(other);
        }
        return *this;
    }

    ~PreparedUpdate() {
        release();
    }

    void move_from(PreparedUpdate& other) {
        cpu_src = std::move(other.cpu_src);
        cpu_dst = std::move(other.cpu_dst);
        cpu_wt = std::move(other.cpu_wt);
        cpu_block_counts = std::move(other.cpu_block_counts);
        cpu_block_offsets = std::move(other.cpu_block_offsets);
        gpu_block_counts_hint = std::move(other.gpu_block_counts_hint);
        d_upd_src = other.d_upd_src;
        d_upd_dst = other.d_upd_dst;
        gpu_count = other.gpu_count;
        route_ms = other.route_ms;
        upload_enqueue_ms = other.upload_enqueue_ms;
        pinned_edge_pairs = other.pinned_edge_pairs;
        upload_ready_event = other.upload_ready_event;
        upload_event_recorded = other.upload_event_recorded;

        other.d_upd_src = nullptr;
        other.d_upd_dst = nullptr;
        other.gpu_count = 0;
        other.route_ms = 0.0;
        other.upload_enqueue_ms = 0.0;
        other.pinned_edge_pairs = nullptr;
        other.upload_ready_event = nullptr;
        other.upload_event_recorded = false;
    }

    void release_pinned() {
        pinned_edge_pairs = nullptr;
    }

    double wait_upload_ready() {
        if (!upload_event_recorded || !upload_ready_event) return 0.0;
        Timer timer;
        timer.Start();
        gpuErrorcheck(cudaEventSynchronize(upload_ready_event));
        double wait_ms = timer.Finish();
        gpuErrorcheck(cudaEventDestroy(upload_ready_event));
        upload_ready_event = nullptr;
        upload_event_recorded = false;
        release_pinned();
        return wait_ms;
    }

    void release() {
        if (upload_event_recorded && upload_ready_event) {
            cudaEventSynchronize(upload_ready_event);
            cudaEventDestroy(upload_ready_event);
            upload_ready_event = nullptr;
            upload_event_recorded = false;
        }
        release_pinned();
    }

    void clear_host_payload() {
        release();
        cpu_src.clear();
        cpu_dst.clear();
        cpu_wt.clear();
        cpu_block_counts.clear();
        cpu_block_offsets.clear();
        gpu_block_counts_hint.clear();
        d_upd_src = nullptr;
        d_upd_dst = nullptr;
        gpu_count = 0;
        route_ms = 0.0;
        upload_enqueue_ms = 0.0;
    }
};

struct ApplyUpdateTiming {
    double ready_wait_ms = 0.0;
    double insert_ms = 0.0;
    double cpu_apply_ms = 0.0;
    double gpu_apply_ms = 0.0;
    UpdateBatchResult cpu_result;
    UpdateBatchResult gpu_result;
};

// ======================================================================
// Prepare one update batch for the next graph-update stage.
// Route/count/upload are deliberately separated from insertion so they can
// run during graph computation in the streaming pipeline.
// ======================================================================
static void prepare_update_round(
    orion&                            cpu_graph,
    gpu_orion&                        gpu_graph,
    uint64_t                          num_nodes,
    bool                              use_cpu,
    bool                              use_gpu,
    const thrust::host_vector<Edge>&  upd_edges,
    PreparedUpdate&                   prepared,
    cudaStream_t                      update_stream,
    PinnedUpdateStaging&              staging,
    const std::vector<int>*           target_hot = nullptr)
{
    NvtxRange prepare_range("Pipeline/route-count-upload", 0xFF76B7B2u);
    Timer stage_timer;
    prepared.clear_host_payload();

    // Route edges
    NvtxRange route_range("Pipeline/route-count", 0xFF76B7B2u);
    stage_timer.Start();
    uint64_t routed_gpu_count = 0;
    prepared.cpu_block_counts.assign(cpu_graph.blocks.size(), 0);
    prepared.cpu_block_offsets.assign(cpu_graph.blocks.size() + 1, 0);
    prepared.gpu_block_counts_hint.assign(cpu_graph.blocks.size(), 0);

    bool target_has_cold = use_cpu;
    if (target_hot) {
        target_has_cold =
            std::find(target_hot->begin(), target_hot->end(), 0) !=
            target_hot->end();
    }
    const bool gpu_only_update = use_gpu && !target_has_cold;
    if (gpu_only_update) {
        // All blocks live on GPU: no CPU-side per-edge routing/packing needed.
        // batch_generator emits updates sorted by source, so per-block counts
        // can be computed with one binary search per block.  Passing this hint
        // lets gpu_orion skip the GPU histogram kernel and D2H count copy.
        const uint64_t vertices_per_block = orion_vertices_per_block(
            num_nodes, static_cast<uint32_t>(cpu_graph.blocks.size()));
        auto source_less = [](const Edge& e, uint64_t value) {
            return e.source < value;
        };
        auto begin = upd_edges.begin();
        auto end = upd_edges.end();
        auto prev = begin;
        for (uint32_t bid = 0; bid < (uint32_t)prepared.gpu_block_counts_hint.size(); ++bid) {
            uint64_t hi = std::min<uint64_t>(
                num_nodes, (uint64_t)(bid + 1) * vertices_per_block);
            auto next = std::lower_bound(prev, end, hi, source_less);
            prepared.gpu_block_counts_hint[bid] = (unsigned int)(next - prev);
            prev = next;
        }
    } else {
        prepared.cpu_src.reserve(upd_edges.size());
        prepared.cpu_dst.reserve(upd_edges.size());
        prepared.cpu_wt.reserve(upd_edges.size());

        const uint64_t width = orion_vertices_per_block(
            num_nodes, static_cast<uint32_t>(cpu_graph.blocks.size()));
        auto first = upd_edges.begin();
        for (uint32_t bid = 0; bid < cpu_graph.blocks.size(); ++bid) {
            const uint64_t end_source = std::min<uint64_t>(num_nodes, (bid + 1) * width);
            auto last = std::lower_bound(first, upd_edges.end(), end_source,
                [](const Edge& edge, uint64_t source) { return edge.source < source; });
            const bool hot = target_hot ? (*target_hot)[bid] != 0
                                       : use_gpu && gpu_graph.is_hot(bid);
            const size_t count = last - first;
            if (hot) {
                prepared.gpu_block_counts_hint[bid] = count;
                if (count > 0) {
                    staging.reserve_pairs(upd_edges.size());
                    const uint64_t offset = first - upd_edges.begin();
                    std::memcpy(staging.edge_pairs + routed_gpu_count,
                                upd_edges.data() + offset, count * sizeof(Edge));
                    routed_gpu_count += count;
                }
            } else {
                prepared.cpu_block_counts[bid] = count;
                for (auto edge = first; edge != last; ++edge) {
                    prepared.cpu_src.push_back((*edge).source);
                    prepared.cpu_dst.push_back((*edge).end);
                    prepared.cpu_wt.push_back(1u);
                }
            }
            first = last;
        }
    }

    prepared.gpu_count = gpu_only_update
        ? (uint64_t)upd_edges.size()
        : routed_gpu_count;

    for (size_t bid = 0; bid < prepared.cpu_block_counts.size(); ++bid)
        prepared.cpu_block_offsets[bid + 1] =
            prepared.cpu_block_offsets[bid] +
            prepared.cpu_block_counts[bid];

    std::cout << "Edge routing — hot (GPU): " << prepared.gpu_count
              << "  cold (CPU): " << prepared.cpu_src.size() << "\n";
    prepared.route_ms = stage_timer.Finish();

    // Cache-aware fixed capacities are selected when CPU/GPU Orion is created.
    // Per-block counts now choose Hash versus Direct Compact; batches no longer
    // resize the table.

    // Transfer GPU-bound edges to device
    stage_timer.Start();

    if (use_gpu && prepared.gpu_count > 0) {
        static_assert(sizeof(Edge) == sizeof(uint64_t),
                      "packed GPU update upload requires two uint32_t fields");
        if (gpu_only_update) {
            staging.reserve_pairs(prepared.gpu_count);
            std::memcpy(staging.edge_pairs, upd_edges.data(),
                        prepared.gpu_count * sizeof(Edge));
        }
        prepared.pinned_edge_pairs = staging.edge_pairs;
        gpu_graph.upload_update_edge_pairs_async(
            prepared.pinned_edge_pairs, prepared.gpu_count,
            &prepared.d_upd_src, &prepared.d_upd_dst, update_stream);
    }
    if (use_gpu && prepared.gpu_count > 0) {
        // Route and buffer preparation touch managed block/hash metadata on
        // the CPU. Move those pages back while BFS is still running so a tiny
        // update kernel does not pay UVM first-touch latency.
        gpu_graph.prefetch_update_metadata(update_stream);
        gpuErrorcheck(cudaEventCreateWithFlags(&prepared.upload_ready_event,
                                               cudaEventDisableTiming));
        gpuErrorcheck(cudaEventRecord(prepared.upload_ready_event, update_stream));
        prepared.upload_event_recorded = true;
    }
    prepared.upload_enqueue_ms = stage_timer.Finish();

    std::cout << "[Prepared update] route=" << prepared.route_ms
              << "ms upload_enqueue=" << prepared.upload_enqueue_ms << "ms\n";
}

// ======================================================================
// Apply a prepared streaming update batch.
// This stage only inserts into CPU/GPU Orion; route/count/upload time is
// intentionally excluded from graph-update timing.
// ======================================================================
static ApplyUpdateTiming apply_prepared_update(
    orion&          cpu_graph,
    gpu_orion&      gpu_graph,
    bool            use_gpu,
    PreparedUpdate& prepared)
{
    NvtxRange update_range("Pipeline/update apply", 0xFFF28E2Bu);
    Timer timer;
    ApplyUpdateTiming timing;

    timing.ready_wait_ms = prepared.wait_upload_ready();
    if (timing.ready_wait_ms > 0.0) {
        std::cout << "[Update ready wait] async upload completion waited "
                  << timing.ready_wait_ms << " ms\n";
    }

    timer.Start();

    const bool do_cpu_update = !prepared.cpu_src.empty();
    const bool do_gpu_update = use_gpu && prepared.gpu_count > 0;
    double t_cpu_apply = 0.0;
    double t_gpu_apply = 0.0;
    bool parallel_apply = true;
    if (const char* env = std::getenv("ORION_UPDATE_PARALLEL"))
        parallel_apply = std::strcmp(env, "0") != 0;
    std::cout << "Applying updates ("
              << ((do_cpu_update && do_gpu_update && parallel_apply)
                      ? "CPU ‖ GPU" : "ordered")
              << ")...\n";

    if (do_cpu_update && do_gpu_update && !parallel_apply) {
        Timer section_timer;
        section_timer.Start();
        timing.gpu_result = gpu_graph.insert_edge_batch_gpu(
            prepared.d_upd_src, prepared.d_upd_dst,
            nullptr, prepared.gpu_count,
            &prepared.gpu_block_counts_hint);
        t_gpu_apply = section_timer.Finish();

        section_timer.Start();
        timing.cpu_result = cpu_graph.insert_edge_batch(
            prepared.cpu_src.data(), prepared.cpu_dst.data(),
            prepared.cpu_wt.data(),
            (uint64_t)prepared.cpu_src.size(),
            &prepared.cpu_block_counts,
            &prepared.cpu_block_offsets);
        t_cpu_apply = section_timer.Finish();
    } else if (do_cpu_update && do_gpu_update) {
        std::atomic<bool> gpu_host_ready{false};
        std::thread gpu_update_worker([&] {
            Timer section_timer;
            section_timer.Start();
            timing.gpu_result = gpu_graph.insert_edge_batch_gpu(
                prepared.d_upd_src, prepared.d_upd_dst,
                nullptr, prepared.gpu_count,
                &prepared.gpu_block_counts_hint,
                &gpu_host_ready);
            t_gpu_apply = section_timer.Finish();
        });

        while (!gpu_host_ready.load(std::memory_order_acquire))
            std::this_thread::yield();

        Timer section_timer;
        section_timer.Start();
        timing.cpu_result = cpu_graph.insert_edge_batch(
            prepared.cpu_src.data(), prepared.cpu_dst.data(),
            prepared.cpu_wt.data(),
            (uint64_t)prepared.cpu_src.size(),
            &prepared.cpu_block_counts,
            &prepared.cpu_block_offsets);
        t_cpu_apply = section_timer.Finish();
        gpu_update_worker.join();
    } else if (do_cpu_update) {
        Timer section_timer;
        section_timer.Start();
        timing.cpu_result = cpu_graph.insert_edge_batch(
            prepared.cpu_src.data(), prepared.cpu_dst.data(),
            prepared.cpu_wt.data(),
            (uint64_t)prepared.cpu_src.size(),
            &prepared.cpu_block_counts,
            &prepared.cpu_block_offsets);
        t_cpu_apply = section_timer.Finish();
    } else if (do_gpu_update) {
        Timer section_timer;
        section_timer.Start();
        timing.gpu_result = gpu_graph.insert_edge_batch_gpu(
            prepared.d_upd_src, prepared.d_upd_dst,
            nullptr, prepared.gpu_count,
            &prepared.gpu_block_counts_hint);
        t_gpu_apply = section_timer.Finish();
    }

    timing.insert_ms = timer.Finish();
    timing.cpu_apply_ms = t_cpu_apply;
    timing.gpu_apply_ms = t_gpu_apply;
    std::cout << "[Update apply breakdown] total=" << timing.insert_ms
              << "ms cpu=" << t_cpu_apply << "ms (" << prepared.cpu_src.size()
              << " edges) gpu=" << t_gpu_apply << "ms (" << prepared.gpu_count
              << " edges)";
    if (do_cpu_update && do_gpu_update && parallel_apply) {
        double longest = std::max(t_cpu_apply, t_gpu_apply);
        std::cout << " cpu_wait~" << std::max(0.0, longest - t_cpu_apply)
                  << "ms gpu_wait~" << std::max(0.0, longest - t_gpu_apply)
                  << "ms";
    }
    std::cout << "\n";
    std::cout << "Updates applied in " << timing.insert_ms << " ms\n";

    return timing;
}

// ======================================================================
// main
// ======================================================================
int main(int argc, char** argv)
{
    std::cout << "[Planner revision] stable-joint-capacity-v1\n";
    // CPU update and GPU submission run concurrently. libgomp's default
    // post-parallel spin can starve the GPU host thread under a CPU quota,
    // adding roughly a second of nondeterministic update latency.
    if (!std::getenv("OMP_WAIT_POLICY"))
        setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
    if (!std::getenv("GOMP_SPINCOUNT"))
        setenv("GOMP_SPINCOUNT", "0", 0);
    cudaFree(0);  // initialise CUDA context early
    ReferenceGraphVerifier reference_verifier;
    const bool verify_correctness =
        std::getenv("ORION_VERIFY_CORRECTNESS") &&
        std::strcmp(std::getenv("ORION_VERIFY_CORRECTNESS"), "0") != 0;

    // canHaveRounds=true: --round selects how many update+compute rounds
    // to run after the initial computation (default 1).
    ArgumentParser arguments(argc, argv, /*canHaveSource=*/true, /*canHaveRounds=*/true);
    if (arguments.batchSize == 0 && !std::getenv("ORION_BATCH_MATRIX"))
        setenv("ORION_DISABLE_UPDATE_ARENA", "1", 0);
    Timer timer;

    // ------------------------------------------------------------------
    // 1. Load graph
    // ------------------------------------------------------------------
    std::cout << "Loading graph: " << arguments.input << "\n";
    printGpuMemory("before graph load");
    timer.Start();
    orion_nvtx_push("Startup/load graph");

    thrust::host_vector<Edge> edges;
    uint64_t num_nodes     = 0;
    ull      num_edges_raw = 0;
    std::vector<uint64_t> vertex_map;   // original_id = vertex_map[compact_id]
    load_data(arguments.input.c_str(), edges, num_nodes, num_edges_raw,
              /*is_undirected=*/!arguments.isDirected, &vertex_map);
    orion_nvtx_pop();
    uint64_t num_edges = (uint64_t)num_edges_raw;

    if (verify_correctness) {
        uint64_t max_nodes = 2000000;
        if (const char* env = std::getenv("ORION_VERIFY_MAX_N"))
            max_nodes = std::strtoull(env, nullptr, 10);
        if (num_nodes > max_nodes || num_nodes > UINT32_MAX) {
            std::cerr << "ERROR: ORION_VERIFY_CORRECTNESS requires n <= "
                      << std::min<uint64_t>(max_nodes, UINT32_MAX)
                      << "; current n=" << num_nodes << "\n";
            return 2;
        }
        reference_verifier.build(num_nodes, edges);
    }

    std::cout << "Loaded " << num_nodes << " nodes, "
              << num_edges << " edges in " << timer.Finish() << " ms\n";
    printGpuMemory("after graph load");
    printCpuMemory("after graph load");

    // Size the CPU bump-allocator pool from the actual graph + host headroom
    // instead of the flat 1 GiB default — must happen before the first
    // global_cpu_pool() access (inside build_from_edges below).
    {
        // getAvailableHostMemory() is sampled while 'edges' (one copy of graph
        // data) is still resident, so it already has that copy's bytes carved
        // out of it. By the time the CPU pool is first touched (inside
        // build_from_edges' block construction), 'edges' and src_v/dst_v have
        // all been freed and only the internal edge_tuple buffer — itself
        // about one graph's worth — is live alongside it. The two roughly
        // cancel out, so 'avail' is already the right headroom; 
        size_t headroom   = getAvailableHostMemory() * 0.8;
        std::cout << "headroom host memory: " << (headroom / (1024.0 * 1024.0 * 1024.0)) << " GB\n";
        // Unweighted BFS stores only base destinations (4 B/slot). Keep extra
        // room for sentinels and the CPU update arena without reporting the
        // obsolete weighted, power-of-two estimate.
        size_t graph_need       = (size_t)num_edges * 12;
        std::cout << "graph need: " << (graph_need / (1024.0 * 1024.0 * 1024.0)) << " GB\n";
        size_t cpu_pool_bytes   = std::min(headroom, graph_need);
        configure_cpu_pool_size(cpu_pool_bytes);
        std::cout << "CPU memory pool sized at "
                  << (cpu_pool_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB\n";
    }

    // ------------------------------------------------------------------
    // 2. Build CPU Orion  (build_from_edges handles dedup + block layout)
    // ------------------------------------------------------------------
    std::cout << "Building CPU Orion...\n";
    timer.Start();
    orion_nvtx_push("Startup/build CPU Orion");

    orion cpu_graph((uint_t)num_nodes, 1024, 0,
                    /*store_edge_weights=*/false);
    std::cout << "Orion base layout: unweighted (destinations only)\n";
    {
        // graphIO already sorted edges by (source, destination). Build CPU
        // Orion directly from that array to avoid src/dst and edge_tuple copies.
        cpu_graph.build_from_sorted_edges(edges.data(), num_edges);

        // Free edge list before hot-block transfer to reduce peak memory.
        edges.clear();
        edges.shrink_to_fit();
        printCpuMemory("after cpu_graph build");
    }
    uint32_t num_blocks = (uint32_t)cpu_graph.blocks.size();
    std::cout << "CPU Orion built in " << timer.Finish() << " ms  ("
              << num_blocks << " blocks, " << cpu_graph.get_edge_num() << " edges)\n";
    orion_nvtx_pop();

    // ------------------------------------------------------------------
    // 3. Select hot blocks
    // ------------------------------------------------------------------
    std::vector<uint64_t> benchmark_batch_sizes;
    if (const char* matrix = std::getenv("ORION_BATCH_MATRIX")) {
        const char* p = matrix;
        while (*p) {
            char* end = nullptr;
            const uint64_t value = std::strtoull(p, &end, 10);
            if (end == p) {
                ++p;
                continue;
            }
            if (value > 0) benchmark_batch_sizes.push_back(value);
            p = end;
        }
        if (!benchmark_batch_sizes.empty()) {
            std::cout << "Batch matrix:";
            for (uint64_t value : benchmark_batch_sizes)
                std::cout << " " << value;
            std::cout << "\n";
        }
    }
    const uint64_t actual_max_batch_size = benchmark_batch_sizes.empty()
        ? arguments.batchSize
        : *std::max_element(benchmark_batch_sizes.begin(),
                            benchmark_batch_sizes.end());

    const char* capacity = std::getenv("ORION_MAX_UPDATE_BATCH");
    const uint64_t max_batch_size = orion_update_memory::workload_capacity(
        actual_max_batch_size, capacity ? std::strtoull(capacity, nullptr, 10) : 0);

    // Computation-only runs execute the initial algorithm once and have no
    // empty update/recompute rounds.
    int rounds = max_batch_size == 0 ? 0 : (benchmark_batch_sizes.empty()
        ? std::max(1, arguments.numberOfRounds)
        : (int)benchmark_batch_sizes.size());
    std::vector<uint64_t> batch_sizes(rounds, arguments.batchSize);
    if (!benchmark_batch_sizes.empty())
        batch_sizes = benchmark_batch_sizes;
    std::vector<thrust::host_vector<Edge>> update_batches(rounds);
    std::cout << "\n=== Preparing update edge stream (" << rounds
              << " batch" << (rounds == 1 ? "" : "es") << ") ===\n";
    timer.Start();
    for (int r = 0; r < rounds; ++r) {
        generate_update_batch(num_nodes, (uint)batch_sizes[r],
                              update_batches[r], (uint)(r + 1));
    }
    std::cout << "Prepared all update batches in " << timer.Finish() << " ms\n";

    std::vector<uint32_t> initial_block_counts(num_blocks, 0);
    if (!update_batches.empty()) {
        for (const Edge& edge : update_batches.front())
            ++initial_block_counts[cpu_graph.nodes[(uint_t)edge.source].blockID];
    }
    printGpuMemory("before hot-block selection");
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    const size_t mib = 1ULL << 20;
    const size_t safety_mb = std::getenv("ORION_GPU_SAFETY_MB")
        ? (size_t)std::strtoull(std::getenv("ORION_GPU_SAFETY_MB"), nullptr, 10)
        : 768ULL;
    const size_t requested_arena_mb = std::getenv("ORION_UPDATE_ARENA_MB")
        ? (size_t)std::strtoull(std::getenv("ORION_UPDATE_ARENA_MB"), nullptr, 10)
        : 512ULL;
    // Plan reusable paired hash slices for every selected GPU block, not
    // just blocks hit by this particular random batch. Otherwise untouched
    // blocks appear artificially cheap and placement varies with batch skew.
    const std::vector<uint32_t> reusable_hash_counts(
        num_blocks, max_batch_size ? 1u : 0u);
    const std::vector<uint64_t> block_update_arena_bytes =
        gpu_orion::update_arena_bytes_per_block(reusable_hash_counts, false);
    const size_t minimum_arena_bytes =
        max_batch_size ? requested_arena_mb * mib : 0;
    // src/dst + packed pairs + done/inserted flags; reserve additional
    // sorting/compaction scratch before giving any memory to the Base arena.
    const uint64_t update_input_bytes = max_batch_size * 18ULL;
    const uint64_t update_temp_bytes = max_batch_size * 72ULL;
    const uint64_t workspace_bytes = num_nodes * 22ULL;
    const uint64_t node_bytes = num_nodes * sizeof(gpu_vertex_t);
    // Cover the managed metadata pool and transfer bookkeeping as well;
    // otherwise they silently eat into the promised update-arena target.
    // Hash slices are charged jointly with the graph blocks that need them.
    // Retain worst-case whole-batch input/merge scratch so later routing can
    // safely change without exceeding the stage-buffer reservation.
    const uint64_t non_graph_bytes = workspace_bytes + node_bytes +
        update_input_bytes + update_temp_bytes +
        (uint64_t)(safety_mb + 256ULL) * mib;
    const size_t combined_budget = free_mem > non_graph_bytes
        ? static_cast<size_t>(free_mem - non_graph_bytes) : 0;
    const size_t growth_reserve = 256ULL * mib;
    const size_t selection_budget = combined_budget > growth_reserve
        ? combined_budget - growth_reserve : 0;
    size_t graph_limit = std::numeric_limits<size_t>::max();
    if (const char* budget_mb_env = std::getenv("ORION_GPU_BUDGET_MB")) {
        const size_t requested =
            (size_t)std::strtoull(budget_mb_env, nullptr, 10) * mib;
        if (requested > 0) {
            graph_limit = requested;
            std::cout << "GPU budget overridden by ORION_GPU_BUDGET_MB="
                      << budget_mb_env << " MB\n";
        }
    }
    size_t selected_arena_bytes = 0;
    std::vector<uint32_t> hot_ids = select_hot_blocks(
        cpu_graph, selection_budget, block_update_arena_bytes,
        initial_block_counts, minimum_arena_bytes, graph_limit,
        selected_arena_bytes);
    const size_t arena_mb = selected_arena_bytes / mib;
    const std::string planned_arena = std::to_string(arena_mb);
    setenv("ORION_UPDATE_ARENA_MB", planned_arena.c_str(), 1);
    size_t gpu_budget = std::min(
        graph_limit, combined_budget - selected_arena_bytes);
    if (!std::getenv("ORION_UPDATE_ARENA_RESERVE_MB")) {
        // The workspace is allocated before the arena; reserving it again
        // here can prevent the update arena from being created at all.
        const uint64_t reserve_mb = safety_mb +
            (update_input_bytes + update_temp_bytes + mib - 1) / mib;
        const std::string value = std::to_string(reserve_mb);
        setenv("ORION_UPDATE_ARENA_RESERVE_MB", value.c_str(), 0);
    }
    if (max_batch_size == 0)
        setenv("ORION_DISABLE_UPDATE_ARENA", "1", 0);
    std::cout << "[Adaptive GPU budget] free=" << free_mem / mib
              << " MB nodes=" << node_bytes / mib
              << " MB workspace=" << workspace_bytes / mib
              << " MB update_input=" << update_input_bytes / mib
              << " MB update_temp=" << update_temp_bytes / mib
              << " MB arena_target=" << arena_mb
              << " MB safety=" << safety_mb
              << " MB graph_budget=" << gpu_budget / mib << " MB\n";

    // Materialize persistent BFS state before reserving the graph pool so hot
    // blocks cannot consume the workspace reservation through fallbacks.
    const bool expect_gpu =
        gpu_budget > 0 && !cpu_graph.blocks.empty();
    BfsWorkspace bfs_workspace(num_nodes, expect_gpu);

    // Keep managed metadata separate from the device-only Base arena.
    const size_t metadata_pool_mb = std::getenv("ORION_GPU_METADATA_POOL_MB")
        ? (size_t)std::strtoull(
              std::getenv("ORION_GPU_METADATA_POOL_MB"), nullptr, 10)
        : 64ULL;
    const size_t metadata_pool_bytes =
        std::min(gpu_budget, metadata_pool_mb * mib);
    // Reserve the entire graph-storage budget as the initial Base arena.
    const size_t base_arena_bytes = gpu_budget;
    configure_gpu_pool_size(metadata_pool_bytes);
    configure_gpu_device_pool_size(base_arena_bytes);
    std::cout << "GPU metadata pool sized at "
              << metadata_pool_bytes / (1024.0 * 1024.0)
              << " MB; base adjacency arena "
              << base_arena_bytes / (1024.0 * 1024.0)
              << " MB\n";
    bool use_gpu = !hot_ids.empty();
    bool use_cpu = ((size_t)hot_ids.size() < (size_t)num_blocks);
    if (use_cpu && use_gpu && !std::getenv("ORION_CPU_UPDATE_THREADS")) {
        const int cpu_update_threads = std::max(1, omp_get_max_threads() - 1);
        const std::string value = std::to_string(cpu_update_threads);
        setenv("ORION_CPU_UPDATE_THREADS", value.c_str(), 0);
    }

    if (!use_cpu) std::cout << "All blocks transferred to GPU — GPU-only mode\n";

    // ------------------------------------------------------------------
    // 4. Create GPU Orion and transfer hot blocks
    //    transfer_hot_blocks_from_cpu also calls cpu_remove_hot_block_storage,
    //    so CPU and GPU edge data do not overlap after this point.
    // ------------------------------------------------------------------
    gpu_orion gpu_graph((uint_t)num_nodes, num_blocks, 1024, 0,
                        /*store_edge_weights=*/false);

    if (use_gpu) {
        std::cout << "Transferring " << hot_ids.size() << " hot blocks to GPU...\n";
        timer.Start();
        orion_nvtx_push("Startup/initial hot-block transfer");
        gpu_graph.transfer_hot_blocks_from_cpu(cpu_graph, hot_ids);
        orion_nvtx_pop();
        std::cout << "Transfer done in " << timer.Finish() << " ms\n";
        printGpuMemory("after hot-block transfer");
        printCpuMemory("after hot-block transfer");
    }
    BlockResidencyManager residency_manager(cpu_graph, gpu_graph, gpu_budget);

    // Remap source node if vertex IDs were compacted during load
    uint64_t source_node = (uint64_t)arguments.sourceNode;
    if (!vertex_map.empty()) {
        auto it = std::lower_bound(vertex_map.begin(), vertex_map.end(), source_node);
        if (it == vertex_map.end() || *it != source_node) {
            std::cerr << "ERROR: source node " << arguments.sourceNode
                      << " does not appear in the graph\n";
            return 1;
        }
        source_node = (uint64_t)(it - vertex_map.begin());
        std::cout << "Source node " << arguments.sourceNode
                  << " remapped to compact ID " << source_node << "\n";
    }

    if (arguments.sourceNode < 0 || source_node >= num_nodes) {
        std::cerr << "ERROR: source node " << arguments.sourceNode
                  << " >= n=" << num_nodes << "\n";
        return 1;
    }

    // ------------------------------------------------------------------
    // 5. Allocate persistent BFS scratch buffers
    //    Reused across the initial computation and every update round.
    // ------------------------------------------------------------------
    std::vector<uint> h_dist(num_nodes, DIST_INFINITY);
    cudaStream_t update_stream = nullptr;
    cudaStream_t migration_stream = nullptr;
    if (use_gpu) {
        int least_priority = 0;
        int greatest_priority = 0;
        gpuErrorcheck(cudaDeviceGetStreamPriorityRange(
            &least_priority, &greatest_priority));
        const int upload_priority =
            greatest_priority + (least_priority - greatest_priority) / 2;
        gpuErrorcheck(cudaStreamCreateWithPriority(
            &update_stream, cudaStreamNonBlocking, upload_priority));
        gpuErrorcheck(cudaStreamCreateWithPriority(
            &migration_stream, cudaStreamNonBlocking, least_priority));
    }

    if (use_gpu) {
        std::cout << "Preparing GPU update buffers...\n";
        timer.Start();
        // Per-block hash buffers stay lazy. The pre-scan below allocates them
        // only for blocks touched by at least one prepared update batch.
        gpu_graph.reserve_update_batch_capacity(
            max_batch_size, true);
        std::cout << "GPU update buffers ready in " << timer.Finish() << " ms\n";
    }

    // ------------------------------------------------------------------
    // 6. Materialize first-batch hash tables using the stream counted before
    //    residency planning. Generation remains outside update/query timing.
    // ------------------------------------------------------------------
    if (rounds > 0) {
        // Only the first batch is published before initial computation.
        // Reserving for the union of all future batches wastes arena space
        // and can trigger migration long before those updates are consumed.
        std::vector<uint32_t> first_cpu_counts(num_blocks, 0);
        std::vector<uint32_t> first_gpu_counts(num_blocks, 0);
        for (const Edge& edge : update_batches.front()) {
            const uint32_t bid =
                cpu_graph.nodes[(uint_t)edge.source].blockID;
            if (use_gpu && gpu_graph.is_hot(bid))
                ++first_gpu_counts[bid];
            else
                ++first_cpu_counts[bid];
        }
        timer.Start();
        if (use_cpu)
            cpu_graph.prepare_update_buffers_for_counts(first_cpu_counts);
        if (use_gpu)
            gpu_graph.prepare_update_buffers_for_counts(first_gpu_counts);
        std::cout << "First-batch update buffers pre-sized in "
                  << timer.Finish() << " ms\n";
    }

    PinnedUpdateStaging update_staging;
    if (use_gpu) update_staging.reserve_pairs(max_batch_size);

    // ------------------------------------------------------------------
    // 7. Initial computation, excluded from the measured query sequence.
    // ------------------------------------------------------------------
    std::cout << "\n=== Initial computation";
    std::cout << " ===\n";

    PreparedUpdate prepared_update;
    const bool pipeline_enabled = !std::getenv("ORION_DISABLE_QUERY_PIPELINE");
    std::unique_ptr<BatchPreparationWorker> preparation_worker;
    if (pipeline_enabled && rounds > 0)
        preparation_worker.reset(new BatchPreparationWorker);
    std::cout << "[Query pipeline] " << (pipeline_enabled ? "enabled" : "disabled") << "\n";
    timer.Start();
    run_bfs_computation(cpu_graph, gpu_graph, num_nodes, source_node,
                        use_cpu, use_gpu, bfs_workspace, h_dist);
    std::cout << "Initial computation total: " << timer.Finish() << " ms\n";
    if (verify_correctness &&
        !reference_verifier.verify_bfs(source_node, h_dist, "initial")) {
        return 3;
    }

    // ------------------------------------------------------------------
    // 8. Multi-round graph update + computation
    //    One round = one update batch applied, followed by one full
    //    re-computation on the updated graph while the next edge batch is
    //    routed/counted/uploaded. Route/count/upload is therefore reported
    //    as preparation time and excluded from update-stage timing.
    // ------------------------------------------------------------------
    std::vector<double> round_times;
    round_times.reserve(rounds);
    std::vector<BatchProfile> batch_profiles;
    batch_profiles.reserve(rounds);

    // Charge pipeline fill to the first measured query. There is no unmeasured
    // preceding query whose computation can hide first-batch preparation.
    const auto query_sequence_start = std::chrono::steady_clock::now();
    if (pipeline_enabled && rounds > 0)
        prepare_update_round(cpu_graph, gpu_graph, num_nodes, use_cpu, use_gpu,
                             update_batches[0], prepared_update, update_stream,
                             update_staging);

    for (int r = 0; r < rounds; ++r) {
        const auto query_round_start = r == 0 ? query_sequence_start
            : std::chrono::steady_clock::now();
        if (!pipeline_enabled)
            prepare_update_round(cpu_graph, gpu_graph, num_nodes, use_cpu, use_gpu,
                                 update_batches[r], prepared_update, update_stream,
                                 update_staging);
        if (std::getenv("ORION_MIGRATION_TRACE")) {
            size_t free_bytes=0,total_bytes=0;
            gpuErrorcheck(cudaMemGetInfo(&free_bytes,&total_bytes));
            std::cout << "[Before update memory] round=" << r+1
                      << " device_free_mib=" << double(free_bytes)/(1ull<<20)
                      << " resident_mib=" << double(gpu_graph.resident_storage_bytes())/(1ull<<20)
                      << " update_arena_free_ratio=" << gpu_graph.update_arena_free_ratio()
                      << "\n";
        }
        std::cout << "\n=== Round " << (r + 1) << "/" << rounds
                  << " (graph update + computation) ===\n";

        timer.Start();
        ApplyUpdateTiming update_timing =
            apply_prepared_update(cpu_graph, gpu_graph, use_gpu, prepared_update);
        if (verify_correctness) {
            const auto expected =
                reference_verifier.apply_insert_batch(update_batches[r]);
            const uint64_t actual_inserted =
                update_timing.cpu_result.inserted +
                update_timing.gpu_result.inserted;
            const uint64_t actual_updated =
                update_timing.cpu_result.updated +
                update_timing.gpu_result.updated;
            const uint64_t actual_rejected =
                update_timing.cpu_result.rejected +
                update_timing.gpu_result.rejected;
            if (actual_inserted != expected.inserted ||
                actual_updated != expected.updated ||
                actual_rejected != expected.rejected) {
                std::cerr << "[Correctness] update accounting FAILED round="
                          << (r + 1)
                          << " expected(inserted=" << expected.inserted
                          << ", updated=" << expected.updated
                          << ", rejected=" << expected.rejected
                          << ") actual(inserted=" << actual_inserted
                          << ", updated=" << actual_updated
                          << ", rejected=" << actual_rejected << ")\n";
                return 4;
            }
            std::cout << "[Correctness] update accounting passed round="
                      << (r + 1) << "\n";
        }
        BatchProfile batch_profile;
        batch_profile.batch_size =
            prepared_update.cpu_src.size() + prepared_update.gpu_count;
        batch_profile.cpu_edges = prepared_update.cpu_src.size();
        batch_profile.gpu_edges = prepared_update.gpu_count;
        batch_profile.route_ms = prepared_update.route_ms;
        batch_profile.upload_ms = prepared_update.upload_enqueue_ms;
        batch_profile.update_ms = update_timing.insert_ms;
        batch_profile.cpu_update = update_timing.cpu_result;
        batch_profile.gpu_update = update_timing.gpu_result;
        batch_profile.cpu_wait_ms =
            std::max(0.0, update_timing.gpu_apply_ms - update_timing.cpu_apply_ms);
        batch_profile.gpu_wait_ms =
            std::max(0.0, update_timing.cpu_apply_ms - update_timing.gpu_apply_ms);
        batch_profile.pcie_mb =
            prepared_update.gpu_count * 2.0 * sizeof(uint_t) /
            (1024.0 * 1024.0);
        residency_manager.observe(prepared_update.cpu_block_counts,
                                  prepared_update.gpu_block_counts_hint,
                                  update_timing.cpu_apply_ms,
                                  update_timing.gpu_apply_ms);
        BlockMigrationPlan migration_plan;
        if (std::getenv("ORION_MIGRATION_TRACE"))
            std::cout << "[Migration decision round] " << r+1 << "\n";
        if (batch_profile.batch_size != 0)
            migration_plan =
                residency_manager.make_plan(cpu_graph, gpu_graph);
        prepared_update.clear_host_payload();

        if (!migration_plan.empty()) {
            gpu_graph.begin_block_migration(cpu_graph,
                                            migration_plan.to_cpu,
                                            migration_plan.to_gpu,
                                            migration_stream,
                                            pipeline_enabled);
            if (!pipeline_enabled)
                gpu_graph.wait_block_migration_copies();
        }

        timer.Start();
        PreparedUpdate next_prepared;
        const bool has_next_batch = pipeline_enabled && (r + 1 < rounds);
        if (has_next_batch) {
            std::cout << "Computing updated graph while preparing update batch "
                      << (r + 2) << "...\n";
            preparation_worker->submit([&] {
                prepare_update_round(cpu_graph, gpu_graph, num_nodes, use_cpu, use_gpu,
                                     update_batches[r + 1], next_prepared, update_stream,
                                     update_staging,
                                     migration_plan.empty()
                                         ? nullptr
                                         : &migration_plan.target_hot);
            });
            preparation_worker->compute_and_wait([&] {
                run_bfs_computation(cpu_graph, gpu_graph, num_nodes, source_node,
                                    use_cpu, use_gpu, bfs_workspace, h_dist);
            });
        } else {
            run_bfs_computation(cpu_graph, gpu_graph, num_nodes, source_node,
                                use_cpu, use_gpu, bfs_workspace, h_dist);
        }
        double migration_commit_ms = 0.0;
        if (gpu_graph.migration_pending()) {
            Timer migration_commit_timer;
            migration_commit_timer.Start();
            gpu_graph.finish_block_migration(cpu_graph);
            size_t hot_count = 0;
            for (uint32_t bid = 0; bid < num_blocks; ++bid)
                hot_count += gpu_graph.is_hot(bid) ? 1 : 0;
            use_gpu = hot_count > 0;
            if (!use_gpu)
                throw std::runtime_error(
                    "GPU participation required: migration removed all GPU "
                    "blocks; CPU-only fallback is disabled");
            use_cpu = hot_count < num_blocks;
            migration_commit_ms = migration_commit_timer.Finish();
            std::cout << "[Block migration] committed in "
                      << migration_commit_ms
                      << " ms; hot=" << hot_count
                      << " cold=" << (num_blocks - hot_count) << "\n";
        }
        // Buffers are provisioned lazily by the next ordered update, after
        // traversal completes; no separate metadata prefetch/sync is needed.
        if (verify_correctness) {
            const std::string stage = "round-" + std::to_string(r + 1);
            if (!reference_verifier.verify_bfs(
                    source_node, h_dist, stage.c_str())) {
                return 5;
            }
        }
        double t_compute = timer.Finish();
        const double t = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - query_round_start).count();
        std::cout << "Query round wall time: "
                  << t
                  << " ms\n";
        if (has_next_batch) prepared_update = std::move(next_prepared);

        round_times.push_back(t);
        batch_profile.compute_ms = t_compute;
        batch_profile.end_to_end_ms = t;
        if (!migration_plan.empty() && t_compute > 0.0)
            batch_profile.migration_hidden_ratio =
                std::max(0.0, 1.0 - migration_commit_ms / t_compute);
        batch_profiles.push_back(batch_profile);
        if (update_timing.ready_wait_ms > 0.0) {
            std::cout << "Round " << (r + 1)
                      << " upload-ready wait: " << update_timing.ready_wait_ms
                      << " ms\n";
        }
        std::cout << "Round " << (r + 1) << " update time: "
                  << update_timing.insert_ms << " ms\n";
        std::cout << "Round " << (r + 1)
                  << (has_next_batch ? " compute(+prepare next) time: "
                                     : " compute time: ")
                  << t_compute << " ms\n";
        std::cout << "Round " << (r + 1) << " (update + compute) total: " << t << " ms\n";
    }

    double avg_round_time =
        std::accumulate(round_times.begin(), round_times.end(), 0.0) / std::max(1, rounds);
    std::cout << "\nStreaming query time (avg over " << rounds
              << " round" << (rounds == 1 ? "" : "s") << "): "
              << avg_round_time << " ms\n";
    if (const char* csv_path = std::getenv("ORION_PROFILE_CSV")) {
        const bool append = std::getenv("ORION_PROFILE_APPEND") != nullptr;
        FILE* profile_out = std::fopen(csv_path, append ? "a" : "w");
        if (profile_out) {
            if (!append) write_batch_profile_csv_header(profile_out);
            for (const auto& profile : batch_profiles)
                write_batch_profile_csv(profile_out, profile);
            std::fclose(profile_out);
            std::cout << "Batch profile CSV written to " << csv_path << "\n";
        } else {
            std::cerr << "Failed to open ORION_PROFILE_CSV=" << csv_path << "\n";
        }
    }

    // ------------------------------------------------------------------
    // 9. Print / save final results (last round's computation)
    // ------------------------------------------------------------------
    utilities::PrintResults(h_dist.data(), (uint)std::min((uint64_t)30u, num_nodes));
    if (arguments.hasOutput)
        utilities::SaveResults(arguments.output, h_dist.data(), (uint)num_nodes);

    // ------------------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------------------
    if (update_stream) cudaStreamDestroy(update_stream);
    if (migration_stream) cudaStreamDestroy(migration_stream);
    return 0;
}
