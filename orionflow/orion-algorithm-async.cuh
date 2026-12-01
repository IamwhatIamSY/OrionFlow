#include "../shared/wcc_union.cuh"
#pragma once

#include "../shared/globals.hpp"
#include "../shared/timer.hpp"
#include "../shared/argument_parsing.cuh"
#include "../shared/gpu_error_check.cuh"
#include "../shared/graphIO.cuh"
#include "../shared/update_generator.h"
#include "../shared/sssp_weight.cuh"
#include "../storage/cpu_orion.hpp"
#define ORION_SKIP_UINT_T_ALIAS
#include "../storage/gpu_orion.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#if (defined(ORION_ALGO_SSSP) + defined(ORION_ALGO_SSWP) + \
     defined(ORION_ALGO_CC) + defined(ORION_ALGO_PR)) != 1
#error "Select exactly one Orion algorithm"
#endif

#if defined(ORION_ALGO_SSSP)
static constexpr const char* kAlgorithmName = "SSSP";
using algo_value_t = uint32_t;
#elif defined(ORION_ALGO_SSWP)
static constexpr const char* kAlgorithmName = "SSWP";
using algo_value_t = uint32_t;
#elif defined(ORION_ALGO_CC)
static constexpr const char* kAlgorithmName = "CC";
using algo_value_t = uint32_t;
#else
static constexpr const char* kAlgorithmName = "PR";
using algo_value_t = float;
#endif

#if defined(ORION_ALGO_SSSP) || defined(ORION_ALGO_SSWP)
static constexpr bool kAlgorithmUsesEdgeWeights = true;
#else
static constexpr bool kAlgorithmUsesEdgeWeights = false;
#endif

static bool g_materialize_full_result = true;

__device__ inline void atomic_add_float(float* p, float value) {
    atomicAdd(p, value);
}

#if !defined(ORION_ALGO_PR)

__global__ void initialize_algo_values_gpu(
    algo_value_t* values, uint_t n, uint_t source)
{
    const uint_t vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex >= n) return;
#if defined(ORION_ALGO_SSSP)
    values[vertex] = vertex == source ? 0u : DIST_INFINITY;
#elif defined(ORION_ALGO_SSWP)
    values[vertex] = vertex == source ? DIST_INFINITY : 0u;
#else
    values[vertex] = vertex;
#endif
}

__device__ __forceinline__ void record_algo_change(
    uint_t vertex, uint32_t epoch, uint32_t* changed_epoch,
    uint_t* changed_vertices, uint32_t* changed_count)
{
    if (atomicExch(changed_epoch + vertex, epoch) != epoch) {
        const uint32_t pos = atomicAdd(changed_count, 1u);
        changed_vertices[pos] = vertex;
    }
}

__device__ __forceinline__ bool algo_relax_device(
    uint32_t* target, uint32_t source_value, uint32_t weight)
{
#if defined(ORION_ALGO_SSSP)
    const uint32_t w = weight ? weight : 1u;
    const uint32_t candidate =
        source_value > DIST_INFINITY - w ? DIST_INFINITY : source_value + w;
    if (candidate >= __ldcg(target)) return false;
    return candidate < atomicMin(target, candidate);
#elif defined(ORION_ALGO_SSWP)
    const uint32_t w = weight ? weight : 1u;
    const uint32_t candidate = min(source_value, w);
    if (candidate <= __ldcg(target)) return false;
    return candidate > atomicMax(target, candidate);
#else
    if (source_value >= __ldcg(target)) return false;
    return source_value < atomicMin(target, source_value);
#endif
}

template <bool WarpMode>
__global__ void orion_sparse_relax_gpu(
    gpu_block_t** blocks, const gpu_vertex_t* nodes, const int* is_hot,
    uint_t n, const uint_t* active_vertices, uint32_t active_count,
    uint32_t* values, uint32_t epoch, uint32_t* changed_epoch,
    uint_t* changed_vertices, uint32_t* changed_count,
    uint32_t warp_threshold)
{
    constexpr uint32_t warp_size = 32;
    const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t active_idx =
        WarpMode ? global_thread / warp_size : global_thread;
    const uint32_t lane = WarpMode ? threadIdx.x & (warp_size - 1) : 0;
    if (active_idx >= active_count) return;

    const uint_t src = active_vertices[active_idx];
    const gpu_vertex_t vnode = nodes[src];
    const bool high = vnode.degree >= warp_threshold || vnode.delta_degree != 0;
    if (high != WarpMode || !is_hot[vnode.blockID]) return;
    gpu_block_t* block = blocks[vnode.blockID];
    if (!block) return;

    const uint32_t source_value = values[src];
#if defined(ORION_ALGO_SSSP)
    if (source_value == DIST_INFINITY) return;
#elif defined(ORION_ALGO_SSWP)
    if (source_value == 0) return;
#endif

    const uint64_t stride = WarpMode ? warp_size : 1;
    const uint64_t base_end = gpu_base_end(nodes, n, src, block);
    for (uint64_t i = vnode.offset_this + 1 + lane;
         i < base_end; i += stride) {
        const uint_t dst = block->dests[i];
        if (dst >= n) continue;
        const uint32_t weight = block->weights ? block->weights[i] : 1u;
        if (algo_relax_device(values + dst, source_value, weight))
            record_algo_change(dst, epoch, changed_epoch,
                               changed_vertices, changed_count);
    }

    if (vnode.delta_degree == 0) return;
    for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
        gpu_hash_t* hash = block->buffers[bi];
        if (!hash || hash->count == 0) continue;
        uint64_t begin = 0, end = 0;
        if (!WarpMode || lane == 0)
            gpu_hash_source_range(hash, src, &begin, &end);
        if (WarpMode) {
            begin = __shfl_sync(0xffffffffu, begin, 0);
            end = __shfl_sync(0xffffffffu, end, 0);
        }
        for (uint64_t i = begin + lane; i < end; i += stride) {
            const uint32_t slot_idx = hash->dense_indices[i];
            const gpu_hash_slot_t slot = hash->slots[slot_idx];
            if (slot.src != src || slot.dest >= n) continue;
            const uint32_t weight = hash->weights ? hash->weights[slot_idx] : 1u;
            if (algo_relax_device(values + slot.dest, source_value, weight))
                record_algo_change(slot.dest, epoch, changed_epoch,
                                   changed_vertices, changed_count);
        }
    }
}

__global__ void collect_algo_high_active(
    const gpu_vertex_t* nodes, const uint_t* active, uint32_t active_count,
    uint_t* high_active, uint32_t* high_count,
    uint32_t warp_threshold)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ uint32_t selected_count;
    __shared__ uint32_t output_base;
    __shared__ uint_t selected[256];
    if (threadIdx.x == 0) selected_count = 0;
    __syncthreads();

    bool is_high = false;
    uint32_t local_pos = 0;
    uint_t vertex = 0;
    if (i < active_count) {
        vertex = active[i];
        const gpu_vertex_t vnode = nodes[vertex];
        is_high = vnode.degree >= warp_threshold || vnode.delta_degree != 0;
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
        high_active[output_base + local_pos] = selected[local_pos];
}

static void launch_algo_sparse_gpu(
    gpu_orion& graph, uint_t n, const uint_t* active, uint32_t active_count,
    uint32_t* values, uint32_t epoch, uint32_t* changed_epoch,
    uint_t* changed, uint32_t* changed_count, uint_t* high_active,
    uint32_t* high_count, cudaStream_t stream)
{
    if (active_count == 0) return;
    // Use the same threshold in both kernels and optional high-frontier
    // compaction so each active vertex is processed exactly once.
    static const uint32_t warp_threshold = [] {
        const char* value = std::getenv("ORION_ALGO_WARP_THRESHOLD");
        if (!value) return 2u;
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        return end != value && *end == '\0' && parsed >= 2 &&
               parsed <= 1024 ? static_cast<uint32_t>(parsed) : 2u;
    }();
    constexpr uint32_t threads = 256;
    const uint32_t low_grid = (active_count + threads - 1) / threads;
    orion_sparse_relax_gpu<false><<<low_grid, threads, 0, stream>>>(
        graph.blocks, graph.nodes, graph.is_hot_block, n, active, active_count,
        values, epoch, changed_epoch, changed, changed_count,
        warp_threshold);
    gpuErrorcheck(cudaGetLastError());

    uint32_t warp_active_count = active_count;
    const uint_t* warp_active = active;
#if defined(ORION_ALGO_CC)
    constexpr uint32_t compact_threshold = 65536;
    static const bool compact_high = [] {
        const char* value = std::getenv("ORION_COMPACT_HIGH_FRONTIER");
        return value && std::strcmp(value, "0") != 0;
    }();
    if (compact_high && active_count >= compact_threshold &&
        high_active && high_count) {
        gpuErrorcheck(cudaMemsetAsync(
            high_count, 0, sizeof(uint32_t), stream));
        collect_algo_high_active<<<low_grid, threads, 0, stream>>>(
            graph.nodes, active, active_count, high_active, high_count,
            warp_threshold);
        gpuErrorcheck(cudaGetLastError());
        gpuErrorcheck(cudaMemcpyAsync(
            &warp_active_count, high_count, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        warp_active = high_active;
    }
#endif
    if (warp_active_count == 0) return;
    const uint64_t warp_threads = (uint64_t)warp_active_count * 32ull;
    const uint32_t warp_grid =
        (uint32_t)((warp_threads + threads - 1) / threads);
    orion_sparse_relax_gpu<true><<<warp_grid, threads, 0, stream>>>(
        graph.blocks, graph.nodes, graph.is_hot_block, n,
        warp_active, warp_active_count,
        values, epoch, changed_epoch, changed, changed_count,
        warp_threshold);
    gpuErrorcheck(cudaGetLastError());
}

__global__ void fill_vertex_ids(uint_t* vertices, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) vertices[i] = i;
}

#if defined(ORION_ALGO_CC)
__global__ void cc_dense_gpu(
    gpu_block_t** blocks, const gpu_vertex_t* nodes, const int* is_hot,
    uint_t n, uint32_t* values, const bool* frontier_in,
    bool* frontier_out)
{
    const uint_t src = (uint_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (src >= n || !frontier_in[src]) return;
    const gpu_vertex_t vnode = nodes[src];
    if (!is_hot[vnode.blockID]) return;
    gpu_block_t* block = blocks[vnode.blockID];
    if (!block) return;

    const uint32_t source_value = values[src];
    const uint64_t base_end = gpu_base_end(nodes, n, src, block);
    for (uint64_t i = vnode.offset_this + 1;
         i < base_end; ++i) {
        const uint_t dst = block->dests[i];
        if (dst >= n) continue;
        if (source_value < __ldcg(values + dst) &&
            source_value < atomicMin(values + dst, source_value)) {
            frontier_out[dst] = true;
        }
    }
    if (vnode.delta_degree == 0) return;
    for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
        gpu_hash_t* hash = block->buffers[bi];
        if (!hash) continue;
        uint64_t begin = 0, end = 0;
        gpu_hash_source_range(hash, src, &begin, &end);
        for (uint64_t i = begin; i < end; ++i) {
            const uint32_t slot_idx = hash->dense_indices[i];
            const gpu_hash_slot_t slot = hash->slots[slot_idx];
            if (slot.src != src || slot.dest >= n) continue;
            if (source_value < __ldcg(values + slot.dest) &&
                source_value <
                atomicMin(values + slot.dest, source_value)) {
                frontier_out[slot.dest] = true;
            }
        }
    }
}

__global__ void compact_cc_frontier(
    const bool* frontier, uint_t n, uint_t* active,
    uint32_t* active_count)
{
    const uint_t vertex = (uint_t)blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ uint32_t selected_count;
    __shared__ uint32_t output_base;
    __shared__ uint_t selected[256];
    if (threadIdx.x == 0) selected_count = 0;
    __syncthreads();

    bool is_active = vertex < n && frontier[vertex];
    uint32_t local = 0;
    if (is_active) {
        local = atomicAdd(&selected_count, 1u);
        selected[local] = vertex;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        output_base = atomicAdd(active_count, selected_count);
    __syncthreads();
    if (is_active)
        active[output_base + local] = selected[local];
}
#endif

__global__ void gather_algo_values(
    const uint_t* vertices, uint32_t count, const uint32_t* values,
    uint32_t* gathered)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gathered[i] = values[vertices[i]];
}

__global__ void apply_algo_values(
    const uint_t* vertices, const uint32_t* updates, uint32_t count,
    uint32_t* values)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[vertices[i]] = updates[i];
}

__global__ void apply_algo_values_monotonic(
    const uint_t* vertices, const uint32_t* updates, uint32_t count,
    uint32_t* values)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
#if defined(ORION_ALGO_SSWP)
    atomicMax(values + vertices[i], updates[i]);
#else
    atomicMin(values + vertices[i], updates[i]);
#endif
}

__global__ void partition_algo_changes(
    const gpu_vertex_t* nodes, const int* is_hot,
    const uint_t* changed, uint32_t changed_count,
    uint_t* local_next, uint32_t* local_count,
    uint_t* boundary, uint32_t* boundary_count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= changed_count) return;
    const uint_t vertex = changed[i];
    if (is_hot[nodes[vertex].blockID]) {
        const uint32_t pos = atomicAdd(local_count, 1u);
        local_next[pos] = vertex;
    } else {
        const uint32_t pos = atomicAdd(boundary_count, 1u);
        boundary[pos] = vertex;
    }
}

static inline bool algo_relax_host(
    uint32_t* target, uint32_t source_value, uint32_t weight)
{
    uint32_t candidate = source_value;
#if defined(ORION_ALGO_SSSP)
    const uint32_t w = weight ? weight : 1u;
    candidate =
        source_value > DIST_INFINITY - w ? DIST_INFINITY : source_value + w;
#elif defined(ORION_ALGO_SSWP)
    candidate = std::min(source_value, weight ? weight : 1u);
#endif
    uint32_t old = __atomic_load_n(target, __ATOMIC_RELAXED);
#if defined(ORION_ALGO_SSWP)
    while (candidate > old) {
#else
    while (candidate < old) {
#endif
        if (__atomic_compare_exchange_n(
                target, &old, candidate, false,
                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            return true;
        }
    }
    return false;
}

static void relax_cpu_sparse(
    orion& graph, const uint_t* active, size_t active_count,
    uint32_t* values, std::vector<uint_t>& changed,
    std::vector<std::vector<uint_t>>& changed_tls,
    const int* gpu_owned)
{
    for (auto& local : changed_tls) local.clear();
#pragma omp parallel for schedule(dynamic, 64) if(active_count >= 4096)
    for (int64_t raw = 0; raw < (int64_t)active_count; ++raw) {
        auto& local = changed_tls[omp_get_thread_num()];
        const uint_t src = active[raw];
        const vertex_t& vnode = graph.nodes[src];
        if (gpu_owned && gpu_owned[vnode.blockID]) continue;
        block_t* block = graph.blocks[vnode.blockID];
        if (!block || !block->dests) continue;

        const uint32_t source_value =
            __atomic_load_n(values + src, __ATOMIC_RELAXED);
#if defined(ORION_ALGO_SSSP)
        if (source_value == DIST_INFINITY) continue;
#elif defined(ORION_ALGO_SSWP)
        if (source_value == 0) continue;
#endif
        const uint64_t base_end = graph.base_end(src);
        for (uint64_t i = vnode.offset_this + 1;
             i < base_end; ++i) {
            const uint_t dst = block->dests[i];
            if (dst >= graph.n) continue;
            const uint32_t weight = block->weights ? block->weights[i] : 1u;
            if (algo_relax_host(values + dst, source_value, weight))
                local.push_back(dst);
        }
        if (vnode.delta_degree.load(std::memory_order_acquire) == 0) continue;
        for (hash_t* hash : block->buffers) {
            if (!hash) continue;
            const uint64_t count =
                hash->count.load(std::memory_order_acquire);
            uint64_t begin = 0, end = count;
            cpu_hash_source_range(hash, src, &begin, &end);
            for (uint64_t i = begin; i < end; ++i) {
                const uint32_t slot_idx = hash->dense_indices[i];
                const hash_slot_t& slot = hash->slots[slot_idx];
                const uint_t dst =
                    slot.dest.load(std::memory_order_relaxed);
                if (slot.src != src || dst >= graph.n) continue;
                const uint32_t weight = hash->weights ? hash->weights[slot_idx] : 1u;
                if (algo_relax_host(values + dst, source_value, weight))
                    local.push_back(dst);
            }
        }
    }
    changed.clear();
    size_t total = 0;
    for (const auto& local : changed_tls) total += local.size();
    changed.reserve(total);
    for (auto& local : changed_tls)
        changed.insert(changed.end(), local.begin(), local.end());
}

#endif

#if defined(ORION_ALGO_PR)
struct PrConfig {
    float damping = 0.85f;
    float teleport_mass = 0.15f;
    float vertex_epsilon = 1.0e-12f;
    double l1_epsilon = 1.0e-6;
    float pull_vertex_ratio = 0.10f;
    // Bounded iterations are used only by the independent correctness oracle.
    // Live PR stops when its active frontier is empty.
    uint32_t reference_max_steps = 1000;
    bool enable_pull = true;
    // Match Subway's published PR semantics by default. The strict fixed-point
    // engine remains available with ORION_PR_ENGINE=delta.
    bool subway_residual = true;
    float residual_accuracy = 0.01f;
    uint32_t residual_high_degree = 2;
    uint32_t residual_high_vertex_budget = 4u * 1024u * 1024u;

    static PrConfig from_environment() {
        PrConfig cfg;
        if (const char* value = std::getenv("ORION_PR_DAMPING"))
            cfg.damping = std::strtof(value, nullptr);
        if (const char* value = std::getenv("ORION_PR_TELEPORT_MASS"))
            cfg.teleport_mass = std::strtof(value, nullptr);
        if (const char* value = std::getenv("ORION_PR_VERTEX_EPS"))
            cfg.vertex_epsilon = std::strtof(value, nullptr);
        if (const char* value = std::getenv("ORION_PR_L1_EPS"))
            cfg.l1_epsilon = std::strtod(value, nullptr);
        if (const char* value = std::getenv("ORION_PR_PULL_VERTEX_RATIO"))
            cfg.pull_vertex_ratio = std::strtof(value, nullptr);
        if (const char* value = std::getenv("ORION_PR_REFERENCE_MAX_STEPS"))
            cfg.reference_max_steps =
                (uint32_t)std::strtoul(value, nullptr, 10);
        if (const char* value = std::getenv("ORION_PR_ENABLE_PULL"))
            cfg.enable_pull = std::strcmp(value, "0") != 0;
        if (const char* value = std::getenv("ORION_PR_ENGINE")) {
            if (std::strcmp(value, "subway-residual") == 0 ||
                std::strcmp(value, "residual") == 0) {
                cfg.subway_residual = true;
            } else if (std::strcmp(value, "delta") == 0 ||
                       std::strcmp(value, "strict") == 0) {
                cfg.subway_residual = false;
            }
        }
        if (const char* value = std::getenv("ORION_PR_RESIDUAL_ACC"))
            cfg.residual_accuracy = std::strtof(value, nullptr);
        if (const char* value = std::getenv("ORION_PR_HIGH_DEGREE"))
            cfg.residual_high_degree =
                (uint32_t)std::strtoul(value, nullptr, 10);
        if (const char* value =
                std::getenv("ORION_PR_HIGH_VERTEX_BUDGET"))
            cfg.residual_high_vertex_budget =
                (uint32_t)std::strtoul(value, nullptr, 10);
        cfg.damping = std::max(0.0f, std::min(1.0f, cfg.damping));
        cfg.teleport_mass = std::max(0.0f, cfg.teleport_mass);
        cfg.vertex_epsilon = std::max(0.0f, cfg.vertex_epsilon);
        cfg.l1_epsilon = std::max(0.0, cfg.l1_epsilon);
        cfg.pull_vertex_ratio =
            std::max(0.0f, std::min(1.0f, cfg.pull_vertex_ratio));
        cfg.reference_max_steps = std::max(1u, cfg.reference_max_steps);
        cfg.residual_accuracy = std::max(0.0f, cfg.residual_accuracy);
        cfg.residual_high_degree = std::max(1u, cfg.residual_high_degree);
        return cfg;
    }

    float teleport(uint_t n) const {
        return teleport_mass / (float)std::max<uint_t>(1, n);
    }
};

struct PrIncomingEdge {
    uint_t dst;
    uint_t src;
};

static inline bool pr_incoming_less(const PrIncomingEdge& a,
                                    const PrIncomingEdge& b) {
    return a.dst < b.dst || (a.dst == b.dst && a.src < b.src);
}

struct PrPullIndex {
    std::vector<uint64_t> offsets;
    std::vector<uint_t> sources;
    std::vector<uint_t> high_destinations;
    std::vector<PrIncomingEdge> delta_edges;
    std::vector<uint64_t> delta_offsets;
    std::vector<uint_t> delta_sources;
    uint64_t* d_offsets = nullptr;
    uint_t* d_sources = nullptr;
    uint_t* d_high_destinations = nullptr;
    uint64_t* d_delta_offsets = nullptr;
    uint_t* d_delta_sources = nullptr;
    uint_t n = 0;
    uint32_t high_count = 0;
    uint32_t high_degree_threshold = 64;
    bool valid = false;

    ~PrPullIndex() { release_device(); }

    void release_device() {
        if (d_offsets) cudaFree(d_offsets);
        if (d_sources) cudaFree(d_sources);
        if (d_high_destinations) cudaFree(d_high_destinations);
        if (d_delta_offsets) cudaFree(d_delta_offsets);
        if (d_delta_sources) cudaFree(d_delta_sources);
        d_offsets = nullptr;
        d_sources = nullptr;
        d_high_destinations = nullptr;
        d_delta_offsets = nullptr;
        d_delta_sources = nullptr;
        high_count = 0;
        valid = false;
    }

    bool contains_base(uint_t dst, uint_t src) const {
        if (dst >= n || offsets.empty()) return false;
        const uint64_t begin = offsets[dst];
        const uint64_t end = offsets[dst + 1];
        return std::binary_search(sources.begin() + begin,
                                  sources.begin() + end, src);
    }

    bool build(const thrust::host_vector<Edge>& edges, const orion& graph,
               const gpu_orion& gpu_graph, cudaStream_t stream) {
        release_device();
        n = graph.n;
        offsets.assign((size_t)n + 1, 0);
        const int* gpu_owned = gpu_graph.host_hot_data();
        uint_t previous_src = SENTINEL;
        uint_t previous_dst = SENTINEL;
        uint64_t edge_count = 0;
        for (const Edge& edge : edges) {
            const uint_t src = (uint_t)edge.source;
            const uint_t dst = (uint_t)edge.end;
            if (src >= n || dst >= n) continue;
            if (!gpu_owned[graph.nodes[src].blockID]) continue;
            if (src == previous_src && dst == previous_dst) continue;
            previous_src = src;
            previous_dst = dst;
            ++offsets[(size_t)dst + 1];
            ++edge_count;
        }
        for (size_t i = 1; i < offsets.size(); ++i)
            offsets[i] += offsets[i - 1];
        if (const char* env = std::getenv("ORION_PR_PULL_HIGH_INDEGREE"))
            high_degree_threshold =
                std::max<uint32_t>(1, (uint32_t)std::strtoul(env, nullptr, 10));
        high_destinations.clear();
        high_destinations.reserve(n / 32 + 1);
        for (uint_t dst = 0; dst < n; ++dst) {
            const uint64_t degree = offsets[(size_t)dst + 1] - offsets[dst];
            if (degree >= high_degree_threshold)
                high_destinations.push_back(dst);
        }
        high_count = (uint32_t)high_destinations.size();

        size_t free_bytes = 0, total_bytes = 0;
        gpuErrorcheck(cudaMemGetInfo(&free_bytes, &total_bytes));
        const uint64_t required =
            offsets.size() * sizeof(uint64_t) +
            edge_count * sizeof(uint_t) +
            high_destinations.size() * sizeof(uint_t);
        uint64_t safety = 256ull << 20;
        if (const char* env = std::getenv("ORION_PR_PULL_INDEX_SAFETY_MB"))
            safety = std::strtoull(env, nullptr, 10) << 20;
        if (required + safety > free_bytes) {
            std::cout << "[PR pull index] disabled: need "
                      << required / (1024.0 * 1024.0) << " MB, free "
                      << free_bytes / (1024.0 * 1024.0) << " MB\n";
            offsets.clear();
            return false;
        }

        sources.resize(edge_count);
        std::vector<uint64_t> cursor(offsets.begin(), offsets.end() - 1);
        previous_src = SENTINEL;
        previous_dst = SENTINEL;
        for (const Edge& edge : edges) {
            const uint_t src = (uint_t)edge.source;
            const uint_t dst = (uint_t)edge.end;
            if (src >= n || dst >= n) continue;
            if (!gpu_owned[graph.nodes[src].blockID]) continue;
            if (src == previous_src && dst == previous_dst) continue;
            previous_src = src;
            previous_dst = dst;
            sources[cursor[dst]++] = src;
        }
        // load_data orders the input by (src,dst), so scattering in that
        // order also leaves every destination segment ordered by src.
        cudaError_t alloc_error = cudaMalloc(
            &d_offsets, offsets.size() * sizeof(uint64_t));
        if (alloc_error == cudaSuccess && !sources.empty())
            alloc_error = cudaMalloc(
                &d_sources, sources.size() * sizeof(uint_t));
        if (alloc_error == cudaSuccess && !high_destinations.empty())
            alloc_error = cudaMalloc(
                &d_high_destinations,
                high_destinations.size() * sizeof(uint_t));
        if (alloc_error != cudaSuccess) {
            std::cout << "[PR pull index] allocation failed: "
                      << cudaGetErrorString(alloc_error)
                      << "; using exact sparse push\n";
            cudaGetLastError();
            release_device();
            offsets.clear();
            sources.clear();
            return false;
        }
        gpuErrorcheck(cudaMemcpyAsync(
            d_offsets, offsets.data(), offsets.size() * sizeof(uint64_t),
            cudaMemcpyHostToDevice, stream));
        if (!sources.empty()) {
            gpuErrorcheck(cudaMemcpyAsync(
                d_sources, sources.data(), sources.size() * sizeof(uint_t),
                cudaMemcpyHostToDevice, stream));
        }
        if (!high_destinations.empty()) {
            gpuErrorcheck(cudaMemcpyAsync(
                d_high_destinations, high_destinations.data(),
                high_destinations.size() * sizeof(uint_t),
                cudaMemcpyHostToDevice, stream));
        }
        gpuErrorcheck(cudaStreamSynchronize(stream));
        valid = true;
        std::cout << "[PR pull index] built GPU-owned CSC: edges="
                  << edge_count << " bytes=" << required
                  << " high_dst=" << high_count
                  << " threshold=" << high_degree_threshold
                  << " (build excluded from PR compute time)\n";
        return true;
    }

    bool apply_updates(const thrust::host_vector<Edge>& batch,
                       const orion& graph, const gpu_orion& gpu_graph,
                       bool all_updates_applied, cudaStream_t stream) {
        if (!valid) return false;
        if (!all_updates_applied) {
            std::cout << "[PR pull index] update rejected by Orion; "
                         "falling back to exact sparse push\n";
            valid = false;
            return false;
        }
        const int* gpu_owned = gpu_graph.host_hot_data();
        std::vector<PrIncomingEdge> incoming;
        incoming.reserve(batch.size());
        for (const Edge& edge : batch) {
            const uint_t src = (uint_t)edge.source;
            const uint_t dst = (uint_t)edge.end;
            if (src >= n || dst >= n) continue;
            if (!gpu_owned[graph.nodes[src].blockID]) continue;
            incoming.push_back({dst, src});
        }
        std::sort(incoming.begin(), incoming.end(), pr_incoming_less);
        incoming.erase(std::unique(incoming.begin(), incoming.end(),
            [](const PrIncomingEdge& a, const PrIncomingEdge& b) {
                return a.dst == b.dst && a.src == b.src;
            }), incoming.end());
        incoming.erase(std::remove_if(incoming.begin(), incoming.end(),
            [&](const PrIncomingEdge& edge) {
                return contains_base(edge.dst, edge.src) ||
                    std::binary_search(delta_edges.begin(), delta_edges.end(),
                                       edge, pr_incoming_less);
            }), incoming.end());
        if (incoming.empty()) return true;

        std::vector<PrIncomingEdge> merged;
        merged.reserve(delta_edges.size() + incoming.size());
        std::merge(delta_edges.begin(), delta_edges.end(),
                   incoming.begin(), incoming.end(),
                   std::back_inserter(merged), pr_incoming_less);
        delta_edges.swap(merged);
        delta_offsets.assign((size_t)n + 1, 0);
        for (const auto& edge : delta_edges)
            ++delta_offsets[(size_t)edge.dst + 1];
        for (size_t i = 1; i < delta_offsets.size(); ++i)
            delta_offsets[i] += delta_offsets[i - 1];
        delta_sources.resize(delta_edges.size());
        for (size_t i = 0; i < delta_edges.size(); ++i)
            delta_sources[i] = delta_edges[i].src;

        if (d_delta_offsets) cudaFree(d_delta_offsets);
        if (d_delta_sources) cudaFree(d_delta_sources);
        d_delta_offsets = nullptr;
        d_delta_sources = nullptr;
        cudaError_t alloc_error = cudaMalloc(
            &d_delta_offsets, delta_offsets.size() * sizeof(uint64_t));
        if (alloc_error == cudaSuccess && !delta_sources.empty())
            alloc_error = cudaMalloc(
                &d_delta_sources, delta_sources.size() * sizeof(uint_t));
        if (alloc_error != cudaSuccess) {
            cudaGetLastError();
            if (d_delta_offsets) cudaFree(d_delta_offsets);
            if (d_delta_sources) cudaFree(d_delta_sources);
            d_delta_offsets = nullptr;
            d_delta_sources = nullptr;
            valid = false;
            std::cout << "[PR pull index] delta allocation failed; "
                         "falling back to exact sparse push\n";
            return false;
        }
        gpuErrorcheck(cudaMemcpyAsync(
            d_delta_offsets, delta_offsets.data(),
            delta_offsets.size() * sizeof(uint64_t),
            cudaMemcpyHostToDevice, stream));
        if (!delta_sources.empty()) {
            gpuErrorcheck(cudaMemcpyAsync(
                d_delta_sources, delta_sources.data(),
                delta_sources.size() * sizeof(uint_t),
                cudaMemcpyHostToDevice, stream));
        }
        gpuErrorcheck(cudaStreamSynchronize(stream));
        std::cout << "[PR pull index] delta edges=" << delta_edges.size()
                  << " newly_added=" << incoming.size() << "\n";
        return true;
    }
};
#endif

struct AlgoWorkspace {
    algo_value_t* d_values = nullptr;
    algo_value_t* d_changed_values = nullptr;
    uint_t* d_active = nullptr;
    uint_t* d_changed = nullptr;
    uint32_t* d_changed_count = nullptr;
    uint32_t* d_boundary_count = nullptr;
    uint32_t* d_changed_epoch = nullptr;
    uint_t* d_high_active = nullptr;
    uint32_t* d_high_count = nullptr;
#if defined(ORION_ALGO_CC)
    bool* d_frontier1 = nullptr;
    bool* d_frontier2 = nullptr;
    bool* d_finished = nullptr;
#endif
#if defined(ORION_ALGO_PR)
    float* d_sent = nullptr;
    float* d_partial = nullptr;
    uint_t* d_touched = nullptr;
    uint32_t* d_touched_count = nullptr;
    uint32_t* d_touched_epoch = nullptr;
    uint32_t* d_pr_active_epoch = nullptr;
    double* d_pr_l1_error = nullptr;
    uint32_t* d_pr_max_error_bits = nullptr;
    uint_t* d_pr_high_sources = nullptr;
    uint32_t* d_pr_high_source_bits = nullptr;
    uint32_t pr_high_source_count = 0;
#endif
    cudaStream_t stream = nullptr;
    size_t n = 0;
    uint32_t gpu_epoch = 1;
    uint32_t host_epoch = 1;

    std::vector<algo_value_t> gpu_values;
    std::vector<uint32_t> host_seen;
    std::vector<uint_t> cpu_active;
    std::vector<uint_t> cpu_changed;
    std::vector<uint_t> gpu_changed;
    std::vector<algo_value_t> gpu_changed_values;
    std::vector<algo_value_t> active_values;
    std::vector<std::vector<uint_t>> changed_tls;
#if defined(ORION_ALGO_PR)
    std::vector<float> cpu_sent;
    std::vector<float> cpu_partial;
    std::vector<float> gpu_partial;
    std::vector<uint_t> cpu_touched;
    std::vector<uint_t> gpu_touched;
    std::vector<float> gpu_touched_values;
    std::vector<uint32_t> touched_seen;
    std::vector<std::vector<uint_t>> touched_tls;
    uint32_t cpu_touched_epoch = 1;
    PrPullIndex pr_pull_index;
#endif

    explicit AlgoWorkspace(size_t count, bool use_gpu)
        : n(count), gpu_values(count), host_seen(count, 0),
          changed_tls(omp_get_max_threads())
#if defined(ORION_ALGO_PR)
          , cpu_sent(count, 0.0f), cpu_partial(count, 0.0f),
          gpu_partial(count, 0.0f), touched_seen(count, 0),
          touched_tls(omp_get_max_threads())
#endif
    {
        if (!use_gpu) return;
        gpuErrorcheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        gpuErrorcheck(cudaMalloc(&d_values, n * sizeof(algo_value_t)));
        gpuErrorcheck(cudaMalloc(&d_changed_values,
                                 n * sizeof(algo_value_t)));
        gpuErrorcheck(cudaMalloc(&d_active, n * sizeof(uint_t)));
        gpuErrorcheck(cudaMalloc(&d_changed, n * sizeof(uint_t)));
        gpuErrorcheck(cudaMalloc(&d_changed_count, sizeof(uint32_t)));
        gpuErrorcheck(cudaMalloc(&d_boundary_count, sizeof(uint32_t)));
        gpuErrorcheck(cudaMalloc(&d_changed_epoch, n * sizeof(uint32_t)));
        gpuErrorcheck(cudaMemset(d_changed_epoch, 0,
                                n * sizeof(uint32_t)));
#if defined(ORION_ALGO_CC)
        const char* compact = std::getenv("ORION_COMPACT_HIGH_FRONTIER");
        if (compact && std::strcmp(compact, "0") != 0) {
            gpuErrorcheck(cudaMalloc(&d_high_active, n * sizeof(uint_t)));
            gpuErrorcheck(cudaMalloc(&d_high_count, sizeof(uint32_t)));
        }
        gpuErrorcheck(cudaMalloc(&d_frontier1, n * sizeof(bool)));
        gpuErrorcheck(cudaMalloc(&d_frontier2, n * sizeof(bool)));
        gpuErrorcheck(cudaMalloc(&d_finished, sizeof(bool)));
#endif
#if defined(ORION_ALGO_PR)
        gpuErrorcheck(cudaMalloc(&d_sent, n * sizeof(float)));
        gpuErrorcheck(cudaMalloc(&d_partial, n * sizeof(float)));
        gpuErrorcheck(cudaMalloc(&d_touched, n * sizeof(uint_t)));
        gpuErrorcheck(cudaMalloc(&d_touched_count, sizeof(uint32_t)));
        gpuErrorcheck(cudaMalloc(&d_touched_epoch,
                                 n * sizeof(uint32_t)));
        gpuErrorcheck(cudaMemset(d_touched_epoch, 0,
                                n * sizeof(uint32_t)));
        gpuErrorcheck(cudaMalloc(&d_pr_active_epoch,
                                 n * sizeof(uint32_t)));
        gpuErrorcheck(cudaMemset(d_pr_active_epoch, 0,
                                n * sizeof(uint32_t)));
        gpuErrorcheck(cudaMalloc(&d_pr_l1_error, sizeof(double)));
        gpuErrorcheck(cudaMalloc(&d_pr_max_error_bits, sizeof(uint32_t)));
#endif
    }
    ~AlgoWorkspace() {
        if (d_values) cudaFree(d_values);
        if (d_changed_values) cudaFree(d_changed_values);
        if (d_active) cudaFree(d_active);
        if (d_changed) cudaFree(d_changed);
        if (d_changed_count) cudaFree(d_changed_count);
        if (d_boundary_count) cudaFree(d_boundary_count);
        if (d_changed_epoch) cudaFree(d_changed_epoch);
        if (d_high_active) cudaFree(d_high_active);
        if (d_high_count) cudaFree(d_high_count);
#if defined(ORION_ALGO_CC)
        if (d_frontier1) cudaFree(d_frontier1);
        if (d_frontier2) cudaFree(d_frontier2);
        if (d_finished) cudaFree(d_finished);
#endif
#if defined(ORION_ALGO_PR)
        if (d_sent) cudaFree(d_sent);
        if (d_partial) cudaFree(d_partial);
        if (d_touched) cudaFree(d_touched);
        if (d_touched_count) cudaFree(d_touched_count);
        if (d_touched_epoch) cudaFree(d_touched_epoch);
        if (d_pr_active_epoch) cudaFree(d_pr_active_epoch);
        if (d_pr_l1_error) cudaFree(d_pr_l1_error);
        if (d_pr_max_error_bits) cudaFree(d_pr_max_error_bits);
        if (d_pr_high_sources) cudaFree(d_pr_high_sources);
        if (d_pr_high_source_bits) cudaFree(d_pr_high_source_bits);
#endif
        if (stream) cudaStreamDestroy(stream);
    }
    uint32_t next_gpu_epoch() {
        if (++gpu_epoch == 0) {
            gpuErrorcheck(cudaMemset(d_changed_epoch, 0,
                                    n * sizeof(uint32_t)));
#if defined(ORION_ALGO_PR)
            gpuErrorcheck(cudaMemset(d_touched_epoch, 0,
                                    n * sizeof(uint32_t)));
            gpuErrorcheck(cudaMemset(d_pr_active_epoch, 0,
                                    n * sizeof(uint32_t)));
#endif
            gpu_epoch = 1;
        }
        return gpu_epoch;
    }
    uint32_t next_host_epoch() {
        if (++host_epoch == 0) {
            std::fill(host_seen.begin(), host_seen.end(), 0);
            host_epoch = 1;
        }
        return host_epoch;
    }
#if defined(ORION_ALGO_PR)
    void prepare_pr_high_sources(
        const orion& graph, const gpu_orion& gpu_graph,
        uint32_t degree_threshold, uint32_t high_vertex_budget,
        bool allow_bounded_overflow)
    {
        if (!stream || d_pr_high_sources || d_pr_high_source_bits) return;
        const auto index_started = std::chrono::steady_clock::now();
        // Keep the index bounded. Prefer higher degree buckets instead of
        // disabling all cooperative traversal when candidates exceed capacity.
        uint32_t degree_bins[32] = {};
        uint32_t candidate_count = 0;
        const int* gpu_owned = gpu_graph.host_hot_data();
        auto candidate_degree = [&](uint_t src) -> uint32_t {
            const vertex_t& vnode = graph.nodes[src];
            if (!gpu_owned[vnode.blockID]) return 0;
            const uint32_t degree = vnode.degree.load(std::memory_order_relaxed);
            return degree >= degree_threshold ? degree : 0;
        };
        for (uint_t src = 0; src < n; ++src) {
            const uint32_t degree = candidate_degree(src);
            if (!degree) continue;
            ++candidate_count;
            ++degree_bins[31u - __builtin_clz(degree)];
        }
        // The hybrid engine interleaves CPU boundary propagation with GPU
        // residual passes. Retain its existing single-kernel scheduling on
        // overflow: splitting low/high passes did not improve hybrid timings.
        const bool hybrid_fallback = !allow_bounded_overflow &&
            candidate_count > high_vertex_budget;
        const uint32_t selected_count = hybrid_fallback ? 0 :
            std::min(candidate_count, high_vertex_budget);
        int boundary_bin = -1;
        if (candidate_count > selected_count && selected_count) {
            uint32_t higher_count = 0;
            for (int bin = 31; bin >= 0; --bin) {
                if (degree_bins[bin] >= selected_count - higher_count) {
                    boundary_bin = bin;
                    break;
                }
                higher_count += degree_bins[bin];
            }
        }
        std::vector<uint_t> high_sources;
        high_sources.reserve(selected_count);
        std::vector<uint32_t> bits((n + 31) / 32, 0);
        auto select = [&](uint_t src) {
            high_sources.push_back(src);
            bits[(size_t)src >> 5] |= 1u << (src & 31u);
        };
        if (selected_count) {
            for (uint_t src = 0; src < n; ++src) {
                const uint32_t degree = candidate_degree(src);
                if (degree && (boundary_bin < 0 ||
                    31u - __builtin_clz(degree) > (uint32_t)boundary_bin))
                    select(src);
            }
            // Fill the boundary bucket in vertex order. Higher buckets are
            // already included; unselected sources retain the thread path.
            if (boundary_bin >= 0) {
                for (uint_t src = 0; src < n && high_sources.size() < selected_count; ++src) {
                    const uint32_t degree = candidate_degree(src);
                    if (degree && 31u - __builtin_clz(degree) == (uint32_t)boundary_bin)
                        select(src);
                }
            }
        }
        const double index_build_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - index_started).count();
        std::cout << "[PR bounded degree index] candidates=" << candidate_count
                  << " selected=" << high_sources.size()
                  << " capacity=" << high_vertex_budget
                  << " hybrid_fallback=" << hybrid_fallback
                  << " boundary_bin=" << boundary_bin
                  << " host_build_ms=" << index_build_ms << "\n";
        pr_high_source_count = (uint32_t)high_sources.size();
        if (pr_high_source_count != 0) {
            gpuErrorcheck(cudaMalloc(
                &d_pr_high_sources,
                high_sources.size() * sizeof(uint_t)));
            gpuErrorcheck(cudaMemcpyAsync(
                d_pr_high_sources, high_sources.data(),
                high_sources.size() * sizeof(uint_t),
                cudaMemcpyHostToDevice, stream));
        }
        gpuErrorcheck(cudaMalloc(
            &d_pr_high_source_bits, bits.size() * sizeof(uint32_t)));
        gpuErrorcheck(cudaMemcpyAsync(
            d_pr_high_source_bits, bits.data(),
            bits.size() * sizeof(uint32_t),
            cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        std::cout << "[PR degree index] high_sources="
                  << pr_high_source_count
                  << " threshold=" << degree_threshold
                  << " bitset_MB="
                  << bits.size() * sizeof(uint32_t) / (1024.0 * 1024.0)
                  << "\n";
    }

    uint32_t next_cpu_touched_epoch() {
        if (++cpu_touched_epoch == 0) {
            std::fill(touched_seen.begin(), touched_seen.end(), 0);
            cpu_touched_epoch = 1;
        }
        return cpu_touched_epoch;
    }
#endif
};

#if !defined(ORION_ALGO_PR)
static inline algo_value_t merge_algo_value(
    algo_value_t a, algo_value_t b)
{
#if defined(ORION_ALGO_SSWP)
    return std::max(a, b);
#else
    return std::min(a, b);
#endif
}

#if defined(ORION_ALGO_CC)
__global__ void orion_wcc_base(gpu_block_t** blocks,const gpu_vertex_t* nodes,
 const int* hot,uint_t n,uint32_t* parent) {
 unsigned lane=threadIdx.x&31;
 for(uint_t u=(blockIdx.x*blockDim.x+threadIdx.x)/32;u<n;u+=(gridDim.x*blockDim.x)/32){
  auto node=nodes[u];if(!hot[node.blockID])continue;
  auto b=blocks[node.blockID];if(!b)continue;
  uint64_t end=gpu_base_end(nodes,n,u,b);
  for(uint64_t e=node.offset_this+1+lane;e<end;e+=32)wcc_join(parent,u,b->dests[e]);
  if(node.delta_degree) for(uint32_t bi=0;bi<b->num_buffers;++bi){
   auto hash=b->buffers[bi];if(!hash)continue;uint64_t first=0,last=0;
   gpu_hash_source_range(hash,u,&first,&last);
   for(uint64_t i=first+lane;i<last;i+=32){auto slot=hash->slots[hash->dense_indices[i]];
    if(slot.src==u && slot.dest<n)wcc_join(parent,u,slot.dest);
   }
  }
 }
}
static uint32_t host_wcc_root(uint32_t* p,uint32_t x){
 uint32_t y=__atomic_load_n(p+x,__ATOMIC_RELAXED);
 while(y!=x){x=y;y=__atomic_load_n(p+x,__ATOMIC_RELAXED);}return x;
}
static void host_wcc_join(uint32_t* p,uint32_t a,uint32_t b){
 for(;;){a=host_wcc_root(p,a);b=host_wcc_root(p,b);if(a==b)return;
  uint32_t hi=std::max(a,b),lo=std::min(a,b),want=hi;
  if(__atomic_compare_exchange_n(p+hi,&want,lo,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED))return;
 }
}
static void run_wcc_native(orion& cpu,gpu_orion& gpu,uint_t n,bool use_cpu,
 bool use_gpu,AlgoWorkspace& workspace,std::vector<algo_value_t>& result){
 result.resize(n);std::iota(result.begin(),result.end(),0u);
 if(use_gpu)gpuErrorcheck(cudaStreamSynchronize(workspace.stream));
 auto start=std::chrono::steady_clock::now();
 if(use_cpu){
 #pragma omp parallel for schedule(dynamic,64)
 for(uint64_t u=0;u<n;++u){
  auto bid=cpu.nodes[u].blockID;if(use_gpu && gpu.is_hot(bid))continue;
  auto b=cpu.blocks[bid];
  for(uint64_t e=cpu.nodes[u].offset_this+1;e<cpu.base_end(u);++e)
   host_wcc_join(result.data(),u,b->dests[e]);
  if(cpu.nodes[u].delta_degree.load())for(auto hash:b->buffers){
   if(!hash)continue;uint64_t first=0,last=0;cpu_hash_source_range(hash,u,&first,&last);
   for(uint64_t i=first;i<last;++i){auto& slot=hash->slots[hash->dense_indices[i]];
    auto dst=slot.dest.load();if(slot.src==u && dst<n)host_wcc_join(result.data(),u,dst);
   }
  }
 }
 }
 const auto cpu_union_end=std::chrono::steady_clock::now();
 if(use_gpu){
  gpuErrorcheck(cudaMemcpy(workspace.d_values,result.data(),n*sizeof(uint32_t),cudaMemcpyHostToDevice));
  orion_wcc_base<<<4096,256>>>(gpu.blocks,gpu.nodes,gpu.is_hot_block,n,workspace.d_values);
  wcc_compress<<<std::min<uint64_t>(4096,(n+255)/256),256>>>(workspace.d_values,n);
  gpuErrorcheck(cudaGetLastError());gpuErrorcheck(cudaDeviceSynchronize());
 }else{
 #pragma omp parallel for
 for(uint64_t u=0;u<n;++u){auto root=host_wcc_root(result.data(),u);__atomic_store_n(result.data()+u,root,__ATOMIC_RELAXED);}
 }
 const auto merge_end=std::chrono::steady_clock::now();
 double ms=std::chrono::duration<double,std::milli>(merge_end-start).count();
 const double cpu_union_ms=std::chrono::duration<double,std::milli>(cpu_union_end-start).count();
 const double global_merge_ms=std::chrono::duration<double,std::milli>(merge_end-cpu_union_end).count();
 std::cout<<"[WCC phase breakdown] cpu_edge_union_ms="<<cpu_union_ms
          <<" global_merge_compress_ms="<<global_merge_ms
          <<" total_ms="<<ms<<" gpu="<<use_gpu<<" cpu="<<use_cpu<<"\n";
 if(use_gpu)gpuErrorcheck(cudaMemcpy(result.data(),workspace.d_values,n*sizeof(uint32_t),cudaMemcpyDeviceToHost));
 uint64_t components=0;for(uint_t u=0;u<n;++u)components+=result[u]==u;
 std::cout<<"[CC] Subway-compatible processing="<<ms<<" ms\n";
 std::cout<<"CC_RESULT vertices="<<n<<" components="<<components<<" converged=1 definition=WCC\n";
}
#endif

static void run_algorithm(orion& cpu_graph, gpu_orion& gpu_graph,
                          uint_t n, uint_t source, bool use_cpu, bool use_gpu,
                          AlgoWorkspace& workspace,
                          std::vector<algo_value_t>& result)
{
#if defined(ORION_ALGO_CC)
    run_wcc_native(cpu_graph,gpu_graph,n,use_cpu,use_gpu,workspace,result);
    return;
#endif
#if defined(ORION_ALGO_SSSP)
    result.assign(n, DIST_INFINITY);
    result[source] = 0;
#elif defined(ORION_ALGO_SSWP)
    result.assign(n, 0);
    result[source] = DIST_INFINITY;
#else
    result.resize(n);
    std::iota(result.begin(), result.end(), 0u);
#endif

    Timer total_timer;
    Timer phase_timer;
    total_timer.Start();
    cudaStream_t stream = workspace.stream;

    if (use_gpu) {
        constexpr uint32_t init_threads = 256;
        initialize_algo_values_gpu<<<
            (n + init_threads - 1) / init_threads,
            init_threads, 0, stream>>>(
            workspace.d_values, n, source);
        gpuErrorcheck(cudaGetLastError());
#if defined(ORION_ALGO_CC)
        constexpr uint32_t threads = 256;
        fill_vertex_ids<<<(n + threads - 1) / threads,
                          threads, 0, stream>>>(workspace.d_active, n);
        gpuErrorcheck(cudaGetLastError());
#else
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_active, &source, sizeof(uint_t),
            cudaMemcpyHostToDevice, stream));
#endif
        gpuErrorcheck(cudaStreamSynchronize(stream));
    }

#if defined(ORION_ALGO_CC)
    workspace.cpu_active.resize(n);
    std::iota(workspace.cpu_active.begin(), workspace.cpu_active.end(), 0u);
    uint32_t gpu_active_count = n;
#else
    workspace.cpu_active.assign(1, source);
    uint32_t gpu_active_count = 1;
#endif

    Timer subway_processing_timer;
    double subway_processing_ms = -1.0;
    subway_processing_timer.Start();
    std::cout << "[" << kAlgorithmName
              << "] Phase-1 local async convergence...\n";
    phase_timer.Start();
    uint32_t cpu_iters = 0;
    uint32_t gpu_iters = 0;
    uint64_t gpu_active_visits = 0;
    uint32_t gpu_peak_frontier = gpu_active_count;
    std::thread cpu_worker;
    if (use_cpu) {
        cpu_worker = std::thread([&] {
            while (!workspace.cpu_active.empty()) {
                relax_cpu_sparse(
                    cpu_graph, workspace.cpu_active.data(),
                    workspace.cpu_active.size(), result.data(),
                    workspace.cpu_changed, workspace.changed_tls,
                    use_gpu ? gpu_graph.host_hot_data() : nullptr);
                workspace.cpu_active.swap(workspace.cpu_changed);
                ++cpu_iters;
            }
        });
    }
    if (use_gpu) {
        bool continue_sparse = true;
#if defined(ORION_ALGO_CC)
        const char* dense_env = std::getenv("ORION_CC_DENSE");
        const bool use_dense_cc = dense_env
            ? std::strcmp(dense_env, "0") != 0
            : n >= 64ull * 1000ull * 1000ull;
        if (!use_cpu && use_dense_cc) {
            double sparse_pct = 5.0;
            if (const char* env =
                    std::getenv("ORION_CC_DENSE_TO_SPARSE_PCT"))
                sparse_pct = std::max(0.0, std::atof(env));
            const uint32_t sparse_threshold =
                (uint32_t)std::min<double>(
                    n, std::ceil((double)n * sparse_pct / 100.0));
            std::cout << "[CC] GPU frontier path=adaptive dense->sparse"
                      << " threshold=" << sparse_threshold
                      << " (" << sparse_pct << "%)\n";
            constexpr uint32_t threads = 256;
            const uint32_t grid =
                (uint32_t)(((uint64_t)n + threads - 1) / threads);
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_frontier1, 1, n * sizeof(bool), stream));
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_frontier2, 0, n * sizeof(bool), stream));
            bool* frontier_in = workspace.d_frontier1;
            bool* frontier_out = workspace.d_frontier2;
            uint32_t dense_active_count = n;
            while (dense_active_count > 0) {
                gpuErrorcheck(cudaMemsetAsync(
                    frontier_out, 0, n * sizeof(bool), stream));
                gpuErrorcheck(cudaMemsetAsync(
                    workspace.d_changed_count, 0,
                    sizeof(uint32_t), stream));
                cc_dense_gpu<<<grid, threads, 0, stream>>>(
                    gpu_graph.blocks, gpu_graph.nodes,
                    gpu_graph.is_hot_block, n, workspace.d_values,
                    frontier_in, frontier_out);
                gpuErrorcheck(cudaGetLastError());
                compact_cc_frontier<<<grid, threads, 0, stream>>>(
                    frontier_out, n, workspace.d_changed,
                    workspace.d_changed_count);
                gpuErrorcheck(cudaGetLastError());
                gpuErrorcheck(cudaMemcpyAsync(
                    &dense_active_count, workspace.d_changed_count,
                    sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaStreamSynchronize(stream));
                std::swap(frontier_in, frontier_out);
                gpu_active_visits += n;
                gpu_peak_frontier = n;
                ++gpu_iters;
                if (dense_active_count == 0) {
                    gpu_active_count = 0;
                    continue_sparse = false;
                    break;
                }
                if (dense_active_count <= sparse_threshold) {
                    gpu_active_count = dense_active_count;
                    std::swap(workspace.d_active, workspace.d_changed);
                    std::cout << "[CC] frontier switched dense->sparse at "
                              << dense_active_count << " vertices after "
                              << gpu_iters << " dense iterations\n";
                    break;
                }
            }
        }
#endif
#if defined(ORION_ALGO_CC)
        if (!use_cpu && !use_dense_cc)
            std::cout << "[CC] GPU frontier path=sparse\n";
#endif
        if (continue_sparse) {
        while (gpu_active_count > 0) {
            gpu_active_visits += gpu_active_count;
            gpu_peak_frontier =
                std::max(gpu_peak_frontier, gpu_active_count);
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_changed_count, 0, sizeof(uint32_t), stream));
            launch_algo_sparse_gpu(
                gpu_graph, n, workspace.d_active, gpu_active_count,
                workspace.d_values, workspace.gpu_epoch,
                workspace.d_changed_epoch, workspace.d_changed,
                workspace.d_changed_count, workspace.d_high_active,
                workspace.d_high_count, stream);
            gpuErrorcheck(cudaMemcpyAsync(
                &gpu_active_count, workspace.d_changed_count,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            std::swap(workspace.d_active, workspace.d_changed);
            workspace.next_gpu_epoch();
            ++gpu_iters;
        }
        }
    }
    if (cpu_worker.joinable()) cpu_worker.join();
    if (!(use_cpu && use_gpu))
        subway_processing_ms = subway_processing_timer.Finish();
    std::cout << "[" << kAlgorithmName << "] Phase-1 done in "
              << phase_timer.Finish() << " ms cpu_iters=" << cpu_iters
              << " gpu_iters=" << gpu_iters
              << " gpu_active_visits=" << gpu_active_visits
              << " gpu_peak_frontier=" << gpu_peak_frontier << "\n";

    if (!use_cpu) {
        std::cout << "[" << kAlgorithmName
                  << "] Subway-compatible processing="
                  << subway_processing_ms
                  << " ms (excludes initialization and final result materialization)\n";
        if (use_gpu) {
            const uint_t materialized =
                g_materialize_full_result ? n : std::min<uint_t>(30, n);
            gpuErrorcheck(cudaMemcpyAsync(
                result.data(), workspace.d_values,
                materialized * sizeof(algo_value_t),
                cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            if (!g_materialize_full_result)
                std::cout << "[" << kAlgorithmName
                          << "] result materialization: prefix="
                          << materialized << "\n";
        }
        std::cout << "[" << kAlgorithmName
                  << "] GPU-only mode: Phase-2 skipped\n";
        std::cout << "[" << kAlgorithmName << "] converged in "
                  << gpu_iters << " iterations, "
                  << total_timer.Finish() << " ms\n";
        return;
    }
    if (!use_gpu) {
        std::cout << "[" << kAlgorithmName
                  << "] Subway-compatible processing="
                  << subway_processing_ms
                  << " ms (excludes initialization and final result materialization)\n";
        std::cout << "[" << kAlgorithmName << "] converged in "
                  << cpu_iters << " iterations, "
                  << total_timer.Finish() << " ms\n";
        return;
    }

    phase_timer.Start();
    gpuErrorcheck(cudaMemcpyAsync(
        workspace.gpu_values.data(), workspace.d_values,
        n * sizeof(algo_value_t), cudaMemcpyDeviceToHost, stream));
    gpuErrorcheck(cudaStreamSynchronize(stream));

    std::vector<uint_t> active;
    std::vector<std::vector<uint_t>> initial_tls(omp_get_max_threads());
    const int* gpu_owned = gpu_graph.host_hot_data();
    const uint64_t initial_block_width = orion_vertices_per_block(
        n, cpu_graph.blocks.size());
#pragma omp parallel for schedule(static)
    for (size_t bid = 0; bid < cpu_graph.blocks.size(); ++bid) {
        const bool owner_is_gpu = gpu_owned[bid] != 0;
        const uint64_t end = std::min<uint64_t>(n, (bid + 1) * initial_block_width);
        for (uint64_t raw = bid * initial_block_width; raw < end; ++raw) {
            const uint_t v = (uint_t)raw;
            const algo_value_t cpu_value = result[v];
            const algo_value_t gpu_value = workspace.gpu_values[v];
            const algo_value_t merged =
                merge_algo_value(cpu_value, gpu_value);
            result[v] = merged;
#if defined(ORION_ALGO_CC)
            // CC starts from every vertex label. A non-owner replica can carry a
            // component label that still needs to cross the partition even when
            // it happens to equal the owner's current value.
            if (cpu_value != gpu_value)
#else
            // Single-source monotone algorithms can reactivate only when the
            // opposite partition improved the owning partition's value.
            const algo_value_t owner_value =
                owner_is_gpu ? gpu_value : cpu_value;
            if (merged != owner_value)
#endif
                initial_tls[omp_get_thread_num()].push_back(v);
        }
    }
    size_t initial_count = 0;
    for (const auto& local : initial_tls) initial_count += local.size();
    active.reserve(initial_count);
    for (auto& local : initial_tls)
        active.insert(active.end(), local.begin(), local.end());

    if (!active.empty()) {
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_values, result.data(),
            n * sizeof(algo_value_t), cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_active, active.data(),
            active.size() * sizeof(uint_t), cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
    }

#if defined(ORION_ALGO_SSSP) || defined(ORION_ALGO_SSWP)
    const bool local_boundary_sync = [] {
        const char* value = std::getenv("ORION_LOCAL_BOUNDARY_SYNC");
        return !value || std::strcmp(value, "0") != 0;
    }();
    if (local_boundary_sync) {
        uint32_t boundary_supersteps = 0;
        uint64_t cpu_local_iters = 0;
        uint64_t gpu_local_iters = 0;
        uint64_t h2d_vertices = 0;
        uint64_t d2h_vertices = 0;
        std::vector<uint_t> cpu_seed;
        std::vector<uint_t> gpu_seed;
        std::vector<uint_t> cpu_to_gpu;
        std::vector<uint_t> gpu_to_cpu;
        std::vector<algo_value_t> gpu_to_cpu_values;

        while (!active.empty()) {
            cpu_seed.clear();
            gpu_seed.clear();
            cpu_seed.reserve(active.size());
            gpu_seed.reserve(active.size());
            for (uint_t vertex : active) {
                if (gpu_owned[cpu_graph.nodes[vertex].blockID])
                    gpu_seed.push_back(vertex);
                else
                    cpu_seed.push_back(vertex);
            }

            cpu_to_gpu.clear();
            gpu_to_cpu.clear();
            gpu_to_cpu_values.clear();

            if (!gpu_seed.empty()) {
                workspace.active_values.resize(gpu_seed.size());
                for (size_t i = 0; i < gpu_seed.size(); ++i)
                    workspace.active_values[i] = result[gpu_seed[i]];
                gpuErrorcheck(cudaMemcpyAsync(
                    workspace.d_active, gpu_seed.data(),
                    gpu_seed.size() * sizeof(uint_t),
                    cudaMemcpyHostToDevice, stream));
                gpuErrorcheck(cudaMemcpyAsync(
                    workspace.d_changed_values,
                    workspace.active_values.data(),
                    gpu_seed.size() * sizeof(algo_value_t),
                    cudaMemcpyHostToDevice, stream));
                constexpr uint32_t threads = 256;
                apply_algo_values_monotonic<<<
                    (gpu_seed.size() + threads - 1) / threads,
                    threads, 0, stream>>>(
                    workspace.d_active, workspace.d_changed_values,
                    (uint32_t)gpu_seed.size(), workspace.d_values);
                gpuErrorcheck(cudaGetLastError());
                h2d_vertices += gpu_seed.size();
            }

            std::thread local_cpu([&] {
                std::vector<uint_t> local = cpu_seed;
                std::vector<uint_t> next;
                while (!local.empty()) {
                    relax_cpu_sparse(
                        cpu_graph, local.data(), local.size(), result.data(),
                        workspace.cpu_changed, workspace.changed_tls,
                        gpu_owned);
                    next.clear();
                    next.reserve(workspace.cpu_changed.size());
                    for (uint_t vertex : workspace.cpu_changed) {
                        if (gpu_owned[cpu_graph.nodes[vertex].blockID])
                            cpu_to_gpu.push_back(vertex);
                        else
                            next.push_back(vertex);
                    }
                    local.swap(next);
                    ++cpu_local_iters;
                }
            });

            uint32_t gpu_local_count = (uint32_t)gpu_seed.size();
            while (gpu_local_count != 0) {
                gpuErrorcheck(cudaMemsetAsync(
                    workspace.d_changed_count, 0,
                    sizeof(uint32_t), stream));
                launch_algo_sparse_gpu(
                    gpu_graph, n, workspace.d_active, gpu_local_count,
                    workspace.d_values, workspace.gpu_epoch,
                    workspace.d_changed_epoch, workspace.d_changed,
                    workspace.d_changed_count, workspace.d_high_active,
                    workspace.d_high_count, stream);
                uint32_t raw_changed_count = 0;
                gpuErrorcheck(cudaMemcpyAsync(
                    &raw_changed_count, workspace.d_changed_count,
                    sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaStreamSynchronize(stream));
                workspace.next_gpu_epoch();
                ++gpu_local_iters;
                if (raw_changed_count == 0) {
                    gpu_local_count = 0;
                    break;
                }

                gpuErrorcheck(cudaMemsetAsync(
                    workspace.d_changed_count, 0,
                    sizeof(uint32_t), stream));
                gpuErrorcheck(cudaMemsetAsync(
                    workspace.d_boundary_count, 0,
                    sizeof(uint32_t), stream));
                constexpr uint32_t threads = 256;
                partition_algo_changes<<<
                    (raw_changed_count + threads - 1) / threads,
                    threads, 0, stream>>>(
                    gpu_graph.nodes, gpu_graph.is_hot_block,
                    workspace.d_changed, raw_changed_count,
                    workspace.d_active, workspace.d_changed_count,
                    reinterpret_cast<uint_t*>(
                        workspace.d_changed_values),
                    workspace.d_boundary_count);
                gpuErrorcheck(cudaGetLastError());

                uint32_t boundary_count = 0;
                gpuErrorcheck(cudaMemcpyAsync(
                    &gpu_local_count, workspace.d_changed_count,
                    sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaMemcpyAsync(
                    &boundary_count, workspace.d_boundary_count,
                    sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaStreamSynchronize(stream));
                if (boundary_count == 0) continue;

                const size_t old_size = gpu_to_cpu.size();
                gpu_to_cpu.resize(old_size + boundary_count);
                gpu_to_cpu_values.resize(old_size + boundary_count);
                gather_algo_values<<<
                    (boundary_count + threads - 1) / threads,
                    threads, 0, stream>>>(
                    reinterpret_cast<uint_t*>(
                        workspace.d_changed_values),
                    boundary_count, workspace.d_values,
                    reinterpret_cast<uint32_t*>(workspace.d_changed));
                gpuErrorcheck(cudaGetLastError());
                gpuErrorcheck(cudaMemcpyAsync(
                    gpu_to_cpu.data() + old_size,
                    workspace.d_changed_values,
                    boundary_count * sizeof(uint_t),
                    cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaMemcpyAsync(
                    gpu_to_cpu_values.data() + old_size,
                    workspace.d_changed,
                    boundary_count * sizeof(algo_value_t),
                    cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaStreamSynchronize(stream));
                d2h_vertices += boundary_count;
            }
            local_cpu.join();

            active.clear();
            const uint32_t epoch = workspace.next_host_epoch();
            for (uint_t vertex : cpu_to_gpu) {
                if (workspace.host_seen[vertex] != epoch) {
                    workspace.host_seen[vertex] = epoch;
                    active.push_back(vertex);
                }
            }
            for (size_t i = 0; i < gpu_to_cpu.size(); ++i) {
                const uint_t vertex = gpu_to_cpu[i];
                const algo_value_t old_value = result[vertex];
                const algo_value_t merged =
                    merge_algo_value(old_value, gpu_to_cpu_values[i]);
                result[vertex] = merged;
                if (merged != old_value &&
                    workspace.host_seen[vertex] != epoch) {
                    workspace.host_seen[vertex] = epoch;
                    active.push_back(vertex);
                }
            }
            ++boundary_supersteps;
        }

        subway_processing_ms = subway_processing_timer.Finish();
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.gpu_values.data(), workspace.d_values,
            n * sizeof(algo_value_t), cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
#pragma omp parallel for schedule(static)
        for (int64_t raw = 0; raw < (int64_t)n; ++raw) {
            const uint_t vertex = (uint_t)raw;
            result[vertex] = merge_algo_value(
                result[vertex], workspace.gpu_values[vertex]);
        }

        std::cout << "[" << kAlgorithmName
                  << "] Phase-2 local-boundary sync done in "
                  << phase_timer.Finish() << " ms supersteps="
                  << boundary_supersteps
                  << " initial_active=" << initial_count
                  << " cpu_local_iters=" << cpu_local_iters
                  << " gpu_local_iters=" << gpu_local_iters
                  << " h2d_vertices=" << h2d_vertices
                  << " d2h_vertices=" << d2h_vertices << "\n";
        std::cout << "[" << kAlgorithmName
                  << "] Subway-compatible processing="
                  << subway_processing_ms
                  << " ms (excludes initialization and final result materialization)\n";
        std::cout << "[" << kAlgorithmName << "] converged in "
                  << cpu_iters + gpu_iters + boundary_supersteps
                  << " local/boundary steps, "
                  << total_timer.Finish() << " ms\n";
        return;
    }
#endif

    uint32_t sync_iters = 0;
    uint64_t h2d_vertices = active.size();
    uint64_t d2h_vertices = 0;
    while (!active.empty()) {
        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_changed_count, 0, sizeof(uint32_t), stream));
        uint32_t gpu_changed_count = 0;
        std::thread sync_cpu([&] {
            relax_cpu_sparse(
                cpu_graph, active.data(), active.size(), result.data(),
                workspace.cpu_changed, workspace.changed_tls, gpu_owned);
        });
        launch_algo_sparse_gpu(
            gpu_graph, n, workspace.d_active, (uint32_t)active.size(),
            workspace.d_values, workspace.gpu_epoch,
            workspace.d_changed_epoch, workspace.d_changed,
            workspace.d_changed_count, workspace.d_high_active,
            workspace.d_high_count, stream);
        gpuErrorcheck(cudaMemcpyAsync(
            &gpu_changed_count, workspace.d_changed_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));

        workspace.gpu_changed.resize(gpu_changed_count);
        workspace.gpu_changed_values.resize(gpu_changed_count);
        if (gpu_changed_count > 0) {
            constexpr uint32_t threads = 256;
            gather_algo_values<<<
                (gpu_changed_count + threads - 1) / threads,
                threads, 0, stream>>>(
                    workspace.d_changed, gpu_changed_count,
                    workspace.d_values, workspace.d_changed_values);
            gpuErrorcheck(cudaGetLastError());
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.gpu_changed.data(), workspace.d_changed,
                gpu_changed_count * sizeof(uint_t),
                cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.gpu_changed_values.data(),
                workspace.d_changed_values,
                gpu_changed_count * sizeof(algo_value_t),
                cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            d2h_vertices += gpu_changed_count;
        }
        sync_cpu.join();

        active.clear();
        const uint32_t epoch = workspace.next_host_epoch();
        for (uint_t v : workspace.cpu_changed) {
            if (workspace.host_seen[v] != epoch) {
                workspace.host_seen[v] = epoch;
                active.push_back(v);
            }
        }
        for (uint32_t i = 0; i < gpu_changed_count; ++i) {
            const uint_t v = workspace.gpu_changed[i];
            result[v] = merge_algo_value(
                result[v], workspace.gpu_changed_values[i]);
            if (workspace.host_seen[v] != epoch) {
                workspace.host_seen[v] = epoch;
                active.push_back(v);
            }
        }
        workspace.next_gpu_epoch();
        if (active.empty()) break;

        workspace.active_values.resize(active.size());
        for (size_t i = 0; i < active.size(); ++i)
            workspace.active_values[i] = result[active[i]];
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_active, active.data(),
            active.size() * sizeof(uint_t), cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_changed_values, workspace.active_values.data(),
            active.size() * sizeof(algo_value_t),
            cudaMemcpyHostToDevice, stream));
        constexpr uint32_t threads = 256;
        apply_algo_values<<<(active.size() + threads - 1) / threads,
                            threads, 0, stream>>>(
            workspace.d_active, workspace.d_changed_values,
            (uint32_t)active.size(), workspace.d_values);
        gpuErrorcheck(cudaGetLastError());
        gpuErrorcheck(cudaStreamSynchronize(stream));
        h2d_vertices += active.size();
        ++sync_iters;
    }
    subway_processing_ms = subway_processing_timer.Finish();
    std::cout << "[" << kAlgorithmName << "] Phase-2 sparse sync done in "
              << phase_timer.Finish() << " ms sync_iters=" << sync_iters
              << " initial_active=" << initial_count
              << " h2d_vertices=" << h2d_vertices
              << " d2h_vertices=" << d2h_vertices << "\n";
    std::cout << "[" << kAlgorithmName
              << "] Subway-compatible processing="
              << subway_processing_ms
              << " ms (excludes initialization and final result materialization)\n";
    std::cout << "[" << kAlgorithmName << "] converged in "
              << cpu_iters + gpu_iters + sync_iters << " local/sync steps, "
              << total_timer.Finish() << " ms\n";
}
#endif

#if defined(ORION_ALGO_PR)

__global__ void fill_pr_vertex_ids(uint_t* vertices, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) vertices[i] = i;
}

__device__ __forceinline__ void record_pr_vertex(
    uint_t vertex, uint32_t epoch, uint32_t* seen,
    uint_t* vertices, uint32_t* count);

__global__ void mark_pr_active_vertices(
    const uint_t* active, uint32_t active_count, uint32_t epoch,
    uint32_t* active_epoch)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < active_count) active_epoch[active[i]] = epoch;
}

__global__ void commit_pr_sent_gpu(
    const uint_t* active, uint32_t active_count,
    const gpu_vertex_t* nodes, const int* is_hot,
    const float* ranks, float* sent)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= active_count) return;
    const uint_t src = active[i];
    if (is_hot[nodes[src].blockID]) sent[src] = ranks[src];
}

__global__ void pr_pull_accumulate_low_gpu(
    uint_t n, const uint64_t* offsets, const uint_t* sources,
    const uint64_t* delta_offsets, const uint_t* delta_sources,
    const gpu_vertex_t* nodes, const float* ranks, const float* sent,
    uint32_t active_epoch_value, const uint32_t* active_epoch,
    uint32_t high_degree_threshold, float* incoming_delta)
{
    const uint32_t dst = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst >= n) return;
    if (offsets[dst + 1] - offsets[dst] >= high_degree_threshold) return;

    float sum = 0.0f;
    for (uint64_t i = offsets[dst]; i < offsets[dst + 1]; ++i) {
        const uint_t src = sources[i];
        if (active_epoch[src] != active_epoch_value) continue;
        const uint32_t degree = nodes[src].degree;
        if (degree != 0) sum += (ranks[src] - sent[src]) / (float)degree;
    }
    if (delta_offsets) {
        for (uint64_t i = delta_offsets[dst];
             i < delta_offsets[dst + 1]; ++i) {
            const uint_t src = delta_sources[i];
            if (active_epoch[src] != active_epoch_value) continue;
            const uint32_t degree = nodes[src].degree;
            if (degree != 0)
                sum += (ranks[src] - sent[src]) / (float)degree;
        }
    }
    incoming_delta[dst] = sum;
}

__global__ void pr_pull_accumulate_high_gpu(
    const uint_t* high_destinations, uint32_t high_count,
    const uint64_t* offsets, const uint_t* sources,
    const uint64_t* delta_offsets, const uint_t* delta_sources,
    const gpu_vertex_t* nodes, const float* ranks, const float* sent,
    uint32_t active_epoch_value, const uint32_t* active_epoch,
    float* incoming_delta)
{
    constexpr uint32_t warp_size = 32;
    const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t warp_idx = global_thread / warp_size;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp_idx >= high_count) return;
    const uint_t dst = high_destinations[warp_idx];
    float sum = 0.0f;
    for (uint64_t i = offsets[dst] + lane; i < offsets[dst + 1];
         i += warp_size) {
        const uint_t src = sources[i];
        if (active_epoch[src] != active_epoch_value) continue;
        const uint32_t degree = nodes[src].degree;
        if (degree != 0) sum += (ranks[src] - sent[src]) / (float)degree;
    }
    if (delta_offsets) {
        for (uint64_t i = delta_offsets[dst] + lane;
             i < delta_offsets[dst + 1]; i += warp_size) {
            const uint_t src = delta_sources[i];
            if (active_epoch[src] != active_epoch_value) continue;
            const uint32_t degree = nodes[src].degree;
            if (degree != 0) sum += (ranks[src] - sent[src]) / (float)degree;
        }
    }
    for (uint32_t offset = warp_size >> 1; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) incoming_delta[dst] = sum;
}

__device__ __forceinline__ void record_pr_error_block(
    float error, double* l1_error, uint32_t* max_error_bits)
{
    __shared__ double l1_shared[256];
    __shared__ float max_shared[256];
    const uint32_t tid = threadIdx.x;
    l1_shared[tid] = (double)error;
    max_shared[tid] = error;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            l1_shared[tid] += l1_shared[tid + stride];
            max_shared[tid] = fmaxf(max_shared[tid],
                                    max_shared[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (l1_shared[0] > 0.0)
            atomicAdd(l1_error, l1_shared[0]);
        if (max_shared[0] > 0.0f)
            atomicMax(max_error_bits, __float_as_uint(max_shared[0]));
    }
}

__global__ void pr_finalize_pull_gpu(
    uint_t n, float teleport, float damping, float epsilon,
    const float* incoming_delta, float* partial, float* ranks,
    uint32_t epoch, uint32_t* changed_epoch,
    uint_t* changed, uint32_t* changed_count,
    double* l1_error, uint32_t* max_error_bits)
{
    const uint32_t vertex = blockIdx.x * blockDim.x + threadIdx.x;
    float error = 0.0f;
    bool changed_flag = false;
    if (vertex < n) {
        partial[vertex] += incoming_delta[vertex];
        const float next = teleport + damping * partial[vertex];
        error = fabsf(next - ranks[vertex]);
        ranks[vertex] = next;
        changed_flag = error > epsilon;
    }
    record_pr_error_block(error, l1_error, max_error_bits);
    if (changed_flag)
        record_pr_vertex(vertex, epoch, changed_epoch,
                         changed, changed_count);
}

__device__ __forceinline__ void record_pr_vertex(
    uint_t vertex, uint32_t epoch, uint32_t* seen,
    uint_t* vertices, uint32_t* count)
{
    if (atomicExch(seen + vertex, epoch) != epoch) {
        const uint32_t pos = atomicAdd(count, 1u);
        vertices[pos] = vertex;
    }
}

template <bool WarpMode>
__global__ void pr_push_gpu(
    gpu_block_t** blocks, const gpu_vertex_t* nodes, const int* is_hot,
    uint_t n, const uint_t* active, uint32_t active_count,
    const float* ranks, float* sent, float* partial,
    uint32_t epoch, uint32_t* touched_epoch,
    uint_t* touched, uint32_t* touched_count)
{
    constexpr uint32_t warp_size = 32;
    const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t active_idx =
        WarpMode ? global_thread / warp_size : global_thread;
    const uint32_t lane = WarpMode ? threadIdx.x & 31u : 0;
    if (active_idx >= active_count) return;

    const uint_t src = active[active_idx];
    const gpu_vertex_t vnode = nodes[src];
    const bool high = vnode.degree >= 64 || vnode.delta_degree != 0;
    if (high != WarpMode || !is_hot[vnode.blockID]) return;
    gpu_block_t* block = blocks[vnode.blockID];
    if (!block) return;

    float delta = 0.0f;
    if (!WarpMode || lane == 0) {
        const float rank = ranks[src];
        delta = rank - sent[src];
        sent[src] = rank;
    }
    if (WarpMode)
        delta = __shfl_sync(0xffffffffu, delta, 0);
    const uint32_t degree = vnode.degree;
    if (degree == 0 || delta == 0.0f) return;
    const float contribution = delta / (float)degree;
    const uint64_t stride = WarpMode ? warp_size : 1;
    const uint64_t base_end = gpu_base_end(nodes, n, src, block);

    for (uint64_t i = vnode.offset_this + 1 + lane;
         i < base_end; i += stride) {
        const uint_t dst = block->dests[i];
        if (dst >= n) continue;
        atomicAdd(partial + dst, contribution);
        record_pr_vertex(dst, epoch, touched_epoch,
                         touched, touched_count);
    }
    if (vnode.delta_degree == 0) return;
    for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
        gpu_hash_t* hash = block->buffers[bi];
        if (!hash || hash->count == 0) continue;
        uint64_t begin = 0, end = 0;
        if (!WarpMode || lane == 0)
            gpu_hash_source_range(hash, src, &begin, &end);
        if (WarpMode) {
            begin = __shfl_sync(0xffffffffu, begin, 0);
            end = __shfl_sync(0xffffffffu, end, 0);
        }
        for (uint64_t i = begin + lane; i < end; i += stride) {
            const uint32_t slot_idx = hash->dense_indices[i];
            const gpu_hash_slot_t slot = hash->slots[slot_idx];
            if (slot.src != src || slot.dest >= n) continue;
            atomicAdd(partial + slot.dest, contribution);
            record_pr_vertex(slot.dest, epoch, touched_epoch,
                             touched, touched_count);
        }
    }
}

static void launch_pr_push_gpu(
    gpu_orion& graph, uint_t n, const uint_t* active,
    uint32_t active_count, const float* ranks, float* sent, float* partial,
    uint32_t epoch, uint32_t* touched_epoch,
    uint_t* touched, uint32_t* touched_count, cudaStream_t stream)
{
    if (active_count == 0) return;
    constexpr uint32_t threads = 256;
    pr_push_gpu<false><<<(active_count + threads - 1) / threads,
                         threads, 0, stream>>>(
        graph.blocks, graph.nodes, graph.is_hot_block, n,
        active, active_count, ranks, sent, partial, epoch,
        touched_epoch, touched, touched_count);
    gpuErrorcheck(cudaGetLastError());
    const uint64_t warp_threads = (uint64_t)active_count * 32ull;
    pr_push_gpu<true><<<(warp_threads + threads - 1) / threads,
                        threads, 0, stream>>>(
        graph.blocks, graph.nodes, graph.is_hot_block, n,
        active, active_count, ranks, sent, partial, epoch,
        touched_epoch, touched, touched_count);
    gpuErrorcheck(cudaGetLastError());
}

__global__ void pr_finalize_local_gpu(
    const uint_t* touched, uint32_t touched_count, float teleport,
    float damping,
    float epsilon, const float* partial, float* ranks,
    uint32_t epoch, uint32_t* changed_epoch,
    uint_t* changed, uint32_t* changed_count,
    double* l1_error, uint32_t* max_error_bits)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint_t vertex = 0;
    float error = 0.0f;
    bool changed_flag = false;
    if (i < touched_count) {
        vertex = touched[i];
        const float next = teleport + damping * partial[vertex];
        const float old = ranks[vertex];
        ranks[vertex] = next;
        error = fabsf(next - old);
        changed_flag = error > epsilon;
    }
    record_pr_error_block(error, l1_error, max_error_bits);
    if (changed_flag)
        record_pr_vertex(vertex, epoch, changed_epoch,
                         changed, changed_count);
}

__global__ void gather_pr_partial(
    const uint_t* vertices, uint32_t count,
    const float* partial, float* gathered)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gathered[i] = partial[vertices[i]];
}

__global__ void apply_pr_ranks(
    const uint_t* vertices, const float* updates,
    uint32_t count, float* ranks)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) ranks[vertices[i]] = updates[i];
}

static inline void atomic_add_host_float(float* target, float value) {
    auto* bits = reinterpret_cast<uint32_t*>(target);
    uint32_t old_bits = __atomic_load_n(bits, __ATOMIC_RELAXED);
    while (true) {
        float old;
        std::memcpy(&old, &old_bits, sizeof(old));
        const float next = old + value;
        uint32_t next_bits;
        std::memcpy(&next_bits, &next, sizeof(next_bits));
        if (__atomic_compare_exchange_n(
                bits, &old_bits, next_bits, false,
                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            return;
        }
    }
}

static void pr_push_cpu(
    orion& graph, const uint_t* active, size_t active_count,
    const float* ranks, float* sent, float* partial,
    std::vector<uint_t>& touched,
    std::vector<std::vector<uint_t>>& touched_tls,
    std::vector<uint32_t>& touched_seen, uint32_t epoch,
    const int* gpu_owned)
{
    for (auto& local : touched_tls) local.clear();
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t raw = 0; raw < (int64_t)active_count; ++raw) {
        auto& local = touched_tls[omp_get_thread_num()];
        const uint_t src = active[raw];
        const vertex_t& vnode = graph.nodes[src];
        if (gpu_owned && gpu_owned[vnode.blockID]) continue;
        block_t* block = graph.blocks[vnode.blockID];
        if (!block || !block->dests) continue;

        const float rank = ranks[src];
        const float delta = rank - sent[src];
        sent[src] = rank;
        const uint32_t degree =
            vnode.degree.load(std::memory_order_relaxed);
        if (degree == 0 || delta == 0.0f) continue;
        const float contribution = delta / (float)degree;
        auto visit = [&](uint_t dst) {
            if (dst >= graph.n) return;
            atomic_add_host_float(partial + dst, contribution);
            if (__atomic_exchange_n(
                    touched_seen.data() + dst, epoch,
                    __ATOMIC_RELAXED) != epoch) {
                local.push_back(dst);
            }
        };
        const uint64_t base_end = graph.base_end(src);
        for (uint64_t i = vnode.offset_this + 1;
             i < base_end; ++i)
            visit(block->dests[i]);
        if (vnode.delta_degree.load(std::memory_order_acquire) == 0) continue;
        for (hash_t* hash : block->buffers) {
            if (!hash) continue;
            const uint64_t count =
                hash->count.load(std::memory_order_acquire);
            uint64_t begin = 0, end = count;
            cpu_hash_source_range(hash, src, &begin, &end);
            for (uint64_t i = begin; i < end; ++i) {
                const uint32_t slot_idx = hash->dense_indices[i];
                const hash_slot_t& slot = hash->slots[slot_idx];
                const uint_t dst =
                    slot.dest.load(std::memory_order_relaxed);
                if (slot.src == src) visit(dst);
            }
        }
    }
    touched.clear();
    size_t total = 0;
    for (const auto& local : touched_tls) total += local.size();
    touched.reserve(total);
    for (auto& local : touched_tls)
        touched.insert(touched.end(), local.begin(), local.end());
}

__global__ void fill_pr_values(float* values, uint_t n, float value) {
    const uint_t i = (uint_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] = value;
}

// Subway's PR is an asynchronous residual propagation: a vertex consumes its
// current residual only when it exceeds acc, then pushes damping*residual to
// its outgoing neighbors. Keep Subway's original value scale throughout.
__device__ __forceinline__ void pr_enqueue_residual(
    uint_t dst, uint_t* next, uint32_t* next_count,
    uint32_t* queued_epoch, uint32_t epoch)
{
    if (atomicExch(queued_epoch + dst, epoch) != epoch)
        next[atomicAdd(next_count, 1u)] = dst;
}

__global__ void pr_subway_residual_low_gpu(
    gpu_block_t** blocks, const gpu_vertex_t* nodes, const int* is_hot,
    const uint32_t* high_source_bits,
    const uint_t* frontier, uint32_t frontier_count,
    uint_t n, float damping, float residual_threshold,
    float* ranks, float* residual, uint_t* next,
    uint32_t* next_count, uint32_t* queued_epoch, uint32_t epoch)
{
    const uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= frontier_count) return;
    const uint_t src = frontier[pos];
    if ((high_source_bits[(size_t)src >> 5] >> (src & 31u)) & 1u)
        return;
    const gpu_vertex_t vnode = nodes[src];
    if (!is_hot[vnode.blockID]) return;
    const float delta = residual[src];
    if (!(delta > residual_threshold)) return;

    // There is exactly one thread for each source, while incoming residuals
    // may be updated concurrently by any source.
    ranks[src] += delta;
    const uint32_t degree = vnode.degree;
    if (degree != 0) {
        gpu_block_t* block = blocks[vnode.blockID];
        if (block) {
            const float contribution = damping * delta / (float)degree;
            const uint64_t base_end = gpu_base_end(nodes, n, src, block);
            for (uint64_t i = vnode.offset_this + 1;
                 i < base_end; ++i) {
                const uint_t dst = block->dests[i];
                if (dst < n) {
                    atomicAdd(residual + dst, contribution);
                    if (is_hot[nodes[dst].blockID])
                        pr_enqueue_residual(dst, next, next_count,
                                            queued_epoch, epoch);
                }
            }
            if (vnode.delta_degree != 0) {
                for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
                    gpu_hash_t* hash = block->buffers[bi];
                    if (!hash) continue;
                    uint64_t begin = 0, end = 0;
                    gpu_hash_source_range(hash, src, &begin, &end);
                    for (uint64_t i = begin; i < end; ++i) {
                        const uint32_t slot_idx = hash->dense_indices[i];
                        const gpu_hash_slot_t slot = hash->slots[slot_idx];
                        if (slot.src == src && slot.dest < n) {
                            atomicAdd(residual + slot.dest, contribution);
                            if (is_hot[nodes[slot.dest].blockID])
                                pr_enqueue_residual(slot.dest, next, next_count,
                                                    queued_epoch, epoch);
                        }
                    }
                }
            }
        }
    }
    atomicAdd(residual + src, -delta);
}

__global__ void collect_pr_frontier_high(
    const uint_t* frontier, uint32_t frontier_count,
    const uint32_t* high_source_bits, uint_t* high_frontier,
    uint32_t* high_count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frontier_count) return;
    const uint_t src = frontier[i];
    if ((high_source_bits[(size_t)src >> 5] >> (src & 31u)) & 1u)
        high_frontier[atomicAdd(high_count, 1u)] = src;
}

__global__ void collect_pr_active_high(
    const uint_t* high_sources, uint32_t high_count,
    const float* residual, float residual_threshold,
    uint_t* active_high, uint32_t* active_high_count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ uint32_t selected_count;
    __shared__ uint32_t output_base;
    __shared__ uint_t selected[256];
    if (threadIdx.x == 0) selected_count = 0;
    __syncthreads();

    bool active = false;
    uint32_t local_pos = 0;
    uint_t vertex = 0;
    if (i < high_count) {
        vertex = high_sources[i];
        active = residual[vertex] > residual_threshold;
        if (active) {
            local_pos = atomicAdd(&selected_count, 1u);
            selected[local_pos] = vertex;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        output_base = atomicAdd(active_high_count, selected_count);
    __syncthreads();
    if (active)
        active_high[output_base + local_pos] = selected[local_pos];
}

__global__ void pr_subway_residual_high_gpu(
    gpu_block_t** blocks, const gpu_vertex_t* nodes, const int* is_hot,
    const uint_t* high_sources, uint32_t high_count,
    uint_t n, float damping, float residual_threshold,
    float* ranks, float* residual, uint_t* next,
    uint32_t* next_count, uint32_t* queued_epoch, uint32_t epoch)
{
    constexpr uint32_t warp_size = 32;
    const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t warp = global_thread / warp_size;
    const uint32_t lane = threadIdx.x & (warp_size - 1);
    if (warp >= high_count) return;
    const uint_t src = high_sources[warp];
    const gpu_vertex_t vnode = nodes[src];
    if (!is_hot[vnode.blockID]) return;

    float delta = lane == 0 ? residual[src] : 0.0f;
    delta = __shfl_sync(0xffffffffu, delta, 0);
    if (!(delta > residual_threshold)) return;
    if (lane == 0) ranks[src] += delta;

    const uint32_t degree = vnode.degree;
    gpu_block_t* block = blocks[vnode.blockID];
    if (degree != 0 && block) {
        const float contribution = damping * delta / (float)degree;
        const uint64_t base_end = gpu_base_end(nodes, n, src, block);
        for (uint64_t i = vnode.offset_this + 1 + lane;
             i < base_end; i += warp_size) {
            const uint_t dst = block->dests[i];
            if (dst < n) {
                atomicAdd(residual + dst, contribution);
                if (is_hot[nodes[dst].blockID])
                    pr_enqueue_residual(dst, next, next_count,
                                        queued_epoch, epoch);
            }
        }
        if (vnode.delta_degree != 0) {
            for (uint32_t bi = 0; bi < block->num_buffers; ++bi) {
                gpu_hash_t* hash = block->buffers[bi];
                if (!hash) continue;
                uint64_t begin = 0, end = 0;
                if (lane == 0)
                    gpu_hash_source_range(hash, src, &begin, &end);
                begin = __shfl_sync(0xffffffffu, begin, 0);
                end = __shfl_sync(0xffffffffu, end, 0);
                for (uint64_t i = begin + lane; i < end; i += warp_size) {
                    const uint32_t slot_idx = hash->dense_indices[i];
                    const gpu_hash_slot_t slot = hash->slots[slot_idx];
                    if (slot.src == src && slot.dest < n) {
                        atomicAdd(residual + slot.dest, contribution);
                        if (is_hot[nodes[slot.dest].blockID])
                            pr_enqueue_residual(slot.dest, next, next_count,
                                                queued_epoch, epoch);
                    }
                }
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        atomicAdd(residual + src, -delta);
    }
}

static void run_pr_subway_residual_gpu(
    gpu_orion& graph, uint_t n, const PrConfig& config,
    AlgoWorkspace& workspace, std::vector<algo_value_t>& result)
{
    cudaStream_t stream = workspace.stream;
    constexpr uint32_t threads = 256;
    const uint32_t blocks = (uint32_t)(((uint64_t)n + threads - 1) / threads);
    const float initial_residual = config.teleport_mass;
    const float residual_threshold = config.residual_accuracy;

    gpuErrorcheck(cudaMemsetAsync(
        workspace.d_values, 0, n * sizeof(float), stream));
    fill_pr_values<<<blocks, threads, 0, stream>>>(
        workspace.d_partial, n, initial_residual);
    fill_pr_vertex_ids<<<blocks, threads, 0, stream>>>(
        workspace.d_active, n);
    gpuErrorcheck(cudaGetLastError());
    gpuErrorcheck(cudaStreamSynchronize(stream));

    Timer timer;
    timer.Start();
    uint32_t steps = 0;
    uint32_t active_count = n;
    uint64_t active_high_visits = 0;
    while (active_count != 0) {
        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_changed_count, 0, sizeof(uint32_t), stream));
        uint32_t active_high_count = 0;
        if (workspace.pr_high_source_count != 0) {
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_touched_count, 0, sizeof(uint32_t), stream));
            const uint32_t collect_blocks =
                (active_count + threads - 1) / threads;
            collect_pr_frontier_high<<<collect_blocks, threads, 0, stream>>>(
                workspace.d_active, active_count,
                workspace.d_pr_high_source_bits, workspace.d_touched,
                workspace.d_touched_count);
            gpuErrorcheck(cudaGetLastError());
        }
        pr_subway_residual_low_gpu<<<
            (active_count + threads - 1) / threads, threads, 0, stream>>>(
            graph.blocks, graph.nodes, graph.is_hot_block,
            workspace.d_pr_high_source_bits,
            workspace.d_active, active_count, n,
            config.damping, residual_threshold, workspace.d_values,
            workspace.d_partial, workspace.d_changed,
            workspace.d_changed_count, workspace.d_changed_epoch,
            workspace.gpu_epoch);
        gpuErrorcheck(cudaGetLastError());
        if (workspace.pr_high_source_count != 0) {
            gpuErrorcheck(cudaMemcpyAsync(
                &active_high_count, workspace.d_touched_count,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            active_high_visits += active_high_count;
            if (active_high_count != 0) {
                const uint64_t active_high_threads =
                    (uint64_t)active_high_count * 32ull;
                const uint32_t active_high_blocks =
                    (uint32_t)((active_high_threads + threads - 1) / threads);
                pr_subway_residual_high_gpu<<<
                    active_high_blocks, threads, 0, stream>>>(
                        graph.blocks, graph.nodes, graph.is_hot_block,
                        workspace.d_touched, active_high_count, n,
                        config.damping, residual_threshold,
                        workspace.d_values, workspace.d_partial,
                        workspace.d_changed, workspace.d_changed_count,
                        workspace.d_changed_epoch, workspace.gpu_epoch);
                gpuErrorcheck(cudaGetLastError());
            }
        }
        gpuErrorcheck(cudaMemcpyAsync(
            &active_count, workspace.d_changed_count, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        std::swap(workspace.d_active, workspace.d_changed);
        workspace.next_gpu_epoch();
        ++steps;
    }
    const double compute_ms = timer.Finish();
    std::cout << "[PR] Subway-compatible processing="
              << compute_ms
              << " ms (excludes initialization and final result materialization)\n";
    result.resize(n);
    gpuErrorcheck(cudaMemcpyAsync(
        result.data(), workspace.d_values, n * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    gpuErrorcheck(cudaStreamSynchronize(stream));
    std::cout << "[PR subway-residual] steps=" << steps
              << " scaled_accuracy=" << config.residual_accuracy
              << " residual_threshold=" << residual_threshold
              << " frontier=sparse"
              << " active_high_visits=" << active_high_visits
              << " converged=yes"
              << " compute_ms=" << compute_ms << "\n";
    std::cout << "[PR] GPU-only mode: Phase-2 skipped\n";
    std::cout << "[PR] "
              << "converged"
              << " in " << steps
              << " residual steps, " << compute_ms << " ms\n";
}

static void run_pr_residual_cpu_local(
    orion& graph, AlgoWorkspace& workspace,
    std::vector<algo_value_t>& ranks, const int* gpu_owned,
    const PrConfig& config, uint64_t& steps)
{
    auto& residual = workspace.cpu_partial;
    while (!workspace.cpu_active.empty()) {
        const uint32_t epoch = workspace.next_cpu_touched_epoch();
        for (auto& local : workspace.touched_tls) local.clear();
#pragma omp parallel for schedule(dynamic, 64)
        for (int64_t raw = 0;
             raw < (int64_t)workspace.cpu_active.size(); ++raw) {
            auto& local = workspace.touched_tls[omp_get_thread_num()];
            const uint_t src = workspace.cpu_active[raw];
            const vertex_t& vnode = graph.nodes[src];
            if (gpu_owned && gpu_owned[vnode.blockID]) continue;
            uint32_t bits = __atomic_load_n(
                reinterpret_cast<uint32_t*>(residual.data() + src),
                __ATOMIC_RELAXED);
            float delta;
            std::memcpy(&delta, &bits, sizeof(delta));
            if (!(delta > config.residual_accuracy)) continue;
            ranks[src] += delta;
            atomic_add_host_float(residual.data() + src, -delta);
            block_t* block = graph.blocks[vnode.blockID];
            const uint32_t degree =
                vnode.degree.load(std::memory_order_relaxed);
            if (!block || !block->dests || degree == 0) continue;
            const float contribution =
                config.damping * delta / (float)degree;
            auto visit = [&](uint_t dst) {
                if (dst >= graph.n) return;
                atomic_add_host_float(residual.data() + dst,
                                      contribution);
                if (gpu_owned &&
                    gpu_owned[graph.nodes[dst].blockID]) return;
                if (__atomic_exchange_n(
                        workspace.touched_seen.data() + dst, epoch,
                        __ATOMIC_RELAXED) != epoch)
                    local.push_back(dst);
            };
            const uint64_t base_end = graph.base_end(src);
            for (uint64_t i = vnode.offset_this + 1;
                 i < base_end; ++i)
                visit(block->dests[i]);
            if (vnode.delta_degree.load(
                    std::memory_order_acquire) == 0) continue;
            for (hash_t* hash : block->buffers) {
                if (!hash) continue;
                uint64_t begin = 0;
                uint64_t end =
                    hash->count.load(std::memory_order_acquire);
                cpu_hash_source_range(hash, src, &begin, &end);
                for (uint64_t i = begin; i < end; ++i) {
                    const uint32_t slot_idx = hash->dense_indices[i];
                    const hash_slot_t& slot = hash->slots[slot_idx];
                    if (slot.src == src)
                        visit(slot.dest.load(std::memory_order_relaxed));
                }
            }
        }
        workspace.cpu_changed.clear();
        for (const auto& local : workspace.touched_tls)
            workspace.cpu_changed.insert(workspace.cpu_changed.end(),
                                         local.begin(), local.end());
        workspace.cpu_active.swap(workspace.cpu_changed);
        ++steps;
    }
}

static void run_pr_residual_gpu_local(
    gpu_orion& graph, uint_t n, const PrConfig& config,
    AlgoWorkspace& workspace, uint32_t active_count,
    uint64_t& steps, uint64_t& active_high_visits)
{
    cudaStream_t stream = workspace.stream;
    constexpr uint32_t threads = 256;
    while (active_count != 0) {
        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_changed_count, 0, sizeof(uint32_t), stream));
        uint32_t active_high_count = 0;
        if (workspace.pr_high_source_count != 0) {
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_touched_count, 0, sizeof(uint32_t), stream));
            collect_pr_frontier_high<<<
                (active_count + threads - 1) / threads,
                threads, 0, stream>>>(
                workspace.d_active, active_count,
                workspace.d_pr_high_source_bits,
                workspace.d_touched, workspace.d_touched_count);
            gpuErrorcheck(cudaGetLastError());
        }
        pr_subway_residual_low_gpu<<<
            (active_count + threads - 1) / threads,
            threads, 0, stream>>>(
            graph.blocks, graph.nodes, graph.is_hot_block,
            workspace.d_pr_high_source_bits,
            workspace.d_active, active_count, n,
            config.damping, config.residual_accuracy,
            workspace.d_values, workspace.d_partial,
            workspace.d_changed, workspace.d_changed_count,
            workspace.d_changed_epoch, workspace.gpu_epoch);
        gpuErrorcheck(cudaGetLastError());
        if (workspace.pr_high_source_count != 0) {
            gpuErrorcheck(cudaMemcpyAsync(
                &active_high_count, workspace.d_touched_count,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            active_high_visits += active_high_count;
            if (active_high_count != 0) {
                const uint64_t warp_threads =
                    (uint64_t)active_high_count * 32ull;
                pr_subway_residual_high_gpu<<<
                    (warp_threads + threads - 1) / threads,
                    threads, 0, stream>>>(
                    graph.blocks, graph.nodes, graph.is_hot_block,
                    workspace.d_touched, active_high_count, n,
                    config.damping, config.residual_accuracy,
                    workspace.d_values, workspace.d_partial,
                    workspace.d_changed, workspace.d_changed_count,
                    workspace.d_changed_epoch, workspace.gpu_epoch);
                gpuErrorcheck(cudaGetLastError());
            }
        }
        gpuErrorcheck(cudaMemcpyAsync(
            &active_count, workspace.d_changed_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        std::swap(workspace.d_active, workspace.d_changed);
        workspace.next_gpu_epoch();
        ++steps;
    }
}

static void run_pr_subway_residual_hybrid(
    orion& cpu_graph, gpu_orion& gpu_graph, uint_t n,
    bool use_gpu, const PrConfig& config, AlgoWorkspace& workspace,
    std::vector<algo_value_t>& result)
{
    const int* gpu_owned = use_gpu ? gpu_graph.host_hot_data() : nullptr;
    result.assign(n, 0.0f);
    std::fill(workspace.cpu_partial.begin(),
              workspace.cpu_partial.end(), 0.0f);
    std::vector<uint_t> hot_vertices;
    std::vector<float> gpu_residual(n, 0.0f);
    workspace.cpu_active.clear();
    for (uint_t v = 0; v < n; ++v) {
        const bool hot = gpu_owned &&
            gpu_owned[cpu_graph.nodes[v].blockID] != 0;
        if (hot) {
            hot_vertices.push_back(v);
            gpu_residual[v] = config.teleport_mass;
        } else {
            workspace.cpu_active.push_back(v);
            workspace.cpu_partial[v] = config.teleport_mass;
        }
    }
    cudaStream_t stream = workspace.stream;
    if (use_gpu) {
        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_values, 0, n * sizeof(float), stream));
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_partial, gpu_residual.data(),
            n * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (!hot_vertices.empty())
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.d_active, hot_vertices.data(),
                hot_vertices.size() * sizeof(uint_t),
                cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
    }
    Timer timer;
    timer.Start();
    uint64_t cpu_steps = 0, gpu_steps = 0, active_high_visits = 0;
    uint32_t gpu_active_count = (uint32_t)hot_vertices.size();
    uint64_t phases = 0;
    double local_phase_ms = 0.0, sync_phase_ms = 0.0;
    while (true) {
        Timer local_timer;
        local_timer.Start();
        std::thread cpu_worker([&] {
            run_pr_residual_cpu_local(
                cpu_graph, workspace, result, gpu_owned,
                config, cpu_steps);
        });
        if (use_gpu)
            run_pr_residual_gpu_local(
                gpu_graph, n, config, workspace,
                gpu_active_count, gpu_steps, active_high_visits);
        cpu_worker.join();
        local_phase_ms += local_timer.Finish();
        ++phases;
        if (!use_gpu) break;
        Timer sync_timer;
        sync_timer.Start();
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.gpu_partial.data(), workspace.d_partial,
            n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        hot_vertices.clear();
        workspace.cpu_active.clear();
        for (uint_t v = 0; v < n; ++v) {
            const bool hot =
                gpu_owned[cpu_graph.nodes[v].blockID] != 0;
            const float combined =
                workspace.cpu_partial[v] +
                workspace.gpu_partial[v];
            if (hot) {
                gpu_residual[v] = combined;
                workspace.cpu_partial[v] = 0.0f;
                if (combined > config.residual_accuracy)
                    hot_vertices.push_back(v);
            } else {
                workspace.cpu_partial[v] = combined;
                gpu_residual[v] = 0.0f;
                if (combined > config.residual_accuracy)
                    workspace.cpu_active.push_back(v);
            }
        }
        if (hot_vertices.empty() && workspace.cpu_active.empty()) {
            sync_phase_ms += sync_timer.Finish();
            break;
        }
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_partial, gpu_residual.data(),
            n * sizeof(float), cudaMemcpyHostToDevice, stream));
        gpu_active_count = (uint32_t)hot_vertices.size();
        if (gpu_active_count != 0)
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.d_active, hot_vertices.data(),
                gpu_active_count * sizeof(uint_t),
                cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        sync_phase_ms += sync_timer.Finish();
    }
    const double compute_ms = timer.Finish();
    std::cout << "[PR] Subway-compatible processing="
              << compute_ms
              << " ms (excludes initialization and final result materialization)\n";
    if (use_gpu) {
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.gpu_values.data(), workspace.d_values,
            n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));
        for (uint_t v = 0; v < n; ++v)
            if (gpu_owned[cpu_graph.nodes[v].blockID])
                result[v] = workspace.gpu_values[v];
    }
    std::cout << "[PR subway-residual] cpu_steps=" << cpu_steps
              << " gpu_steps=" << gpu_steps
              << " sync_phases=" << phases
              << " active_high_visits=" << active_high_visits
              << " residual_threshold=" << config.residual_accuracy
              << " frontier=sparse converged=yes compute_ms="
              << compute_ms
              << " local_phase_ms=" << local_phase_ms
              << " sync_phase_ms=" << sync_phase_ms << "\n";
}

static void run_algorithm(orion& cpu_graph, gpu_orion& gpu_graph,
                          uint_t n, uint_t, bool use_cpu, bool use_gpu,
                          AlgoWorkspace& workspace,
                          std::vector<algo_value_t>& result)
{
    const PrConfig config = PrConfig::from_environment();
    const float teleport = config.teleport(n);
    const float epsilon = config.vertex_epsilon;
    std::cout << "[PR config] damping=" << config.damping
              << " teleport_mass=" << config.teleport_mass
              << " vertex_epsilon=" << config.vertex_epsilon
              << " l1_epsilon=" << config.l1_epsilon
              << " pull_ratio=" << config.pull_vertex_ratio
              << " high_vertex_budget="
              << config.residual_high_vertex_budget
              << " pull_index="
              << (workspace.pr_pull_index.valid ? "ready" : "unavailable")
              << " engine="
              << (config.subway_residual ? "subway-residual" : "delta")
              << "\n";
    if (config.subway_residual && use_gpu && !use_cpu) {
        run_pr_subway_residual_gpu(
            gpu_graph, n, config, workspace, result);
        return;
    }
    if (config.subway_residual) {
        run_pr_subway_residual_hybrid(
            cpu_graph, gpu_graph, n, use_gpu, config, workspace, result);
        return;
    }
    result.assign(n, teleport);
    std::fill(workspace.cpu_sent.begin(), workspace.cpu_sent.end(), 0.0f);
    std::fill(workspace.cpu_partial.begin(),
              workspace.cpu_partial.end(), 0.0f);
    std::fill(workspace.gpu_partial.begin(),
              workspace.gpu_partial.end(), 0.0f);
    workspace.cpu_active.resize(n);
    std::iota(workspace.cpu_active.begin(), workspace.cpu_active.end(), 0u);

    cudaStream_t stream = workspace.stream;
    if (use_gpu) {
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_values, result.data(), n * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_sent, 0, n * sizeof(float), stream));
        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_partial, 0, n * sizeof(float), stream));
        constexpr uint32_t threads = 256;
        fill_pr_vertex_ids<<<(n + threads - 1) / threads,
                             threads, 0, stream>>>(workspace.d_active, n);
        gpuErrorcheck(cudaGetLastError());
        gpuErrorcheck(cudaStreamSynchronize(stream));
    }

    Timer total_timer;
    Timer phase_timer;
    total_timer.Start();
    phase_timer.Start();
    std::cout << "[PR] Phase-1 local delta convergence...\n";

    uint32_t cpu_steps = 0;
    uint32_t gpu_steps = 0;
    uint32_t gpu_active_count = n;
    double cpu_last_l1_error = 0.0;
    float cpu_last_max_error = 0.0f;
    std::thread cpu_worker;
    if (use_cpu) {
        cpu_worker = std::thread([&] {
            while (!workspace.cpu_active.empty()) {
                const uint32_t touched_epoch =
                    workspace.next_cpu_touched_epoch();
                pr_push_cpu(
                    cpu_graph, workspace.cpu_active.data(),
                    workspace.cpu_active.size(), result.data(),
                    workspace.cpu_sent.data(),
                    workspace.cpu_partial.data(),
                    workspace.cpu_touched, workspace.touched_tls,
                    workspace.touched_seen, touched_epoch,
                    use_gpu ? gpu_graph.host_hot_data() : nullptr);
                workspace.cpu_changed.clear();
                double step_l1_error = 0.0;
                float step_max_error = 0.0f;
                for (uint_t v : workspace.cpu_touched) {
                    const float next =
                        teleport + config.damping * workspace.cpu_partial[v];
                    const float error = std::fabs(next - result[v]);
                    step_l1_error += error;
                    step_max_error = std::max(step_max_error, error);
                    if (error > epsilon)
                        workspace.cpu_changed.push_back(v);
                    result[v] = next;
                }
                cpu_last_l1_error = step_l1_error;
                cpu_last_max_error = step_max_error;
                workspace.cpu_active.swap(workspace.cpu_changed);
                ++cpu_steps;
            }
        });
    }
    if (use_gpu) {
        uint32_t pull_steps = 0;
        uint32_t push_steps = 0;
        double last_l1_error = 0.0;
        float last_max_error = 0.0f;
        while (gpu_active_count > 0) {
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_changed_count, 0,
                sizeof(uint32_t), stream));
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_pr_l1_error, 0, sizeof(double), stream));
            gpuErrorcheck(cudaMemsetAsync(
                workspace.d_pr_max_error_bits, 0,
                sizeof(uint32_t), stream));
            constexpr uint32_t threads = 256;
            const bool use_pull_step = config.enable_pull &&
                workspace.pr_pull_index.valid &&
                gpu_active_count >= (uint32_t)std::ceil(
                    config.pull_vertex_ratio * (double)n);
            if (use_pull_step) {
                mark_pr_active_vertices<<<
                    (gpu_active_count + threads - 1) / threads,
                    threads, 0, stream>>>(
                        workspace.d_active, gpu_active_count,
                        workspace.gpu_epoch, workspace.d_pr_active_epoch);
                gpuErrorcheck(cudaGetLastError());
                pr_pull_accumulate_low_gpu<<<
                    (n + threads - 1) / threads, threads, 0, stream>>>(
                        n, workspace.pr_pull_index.d_offsets,
                        workspace.pr_pull_index.d_sources,
                        workspace.pr_pull_index.d_delta_offsets,
                        workspace.pr_pull_index.d_delta_sources,
                        gpu_graph.nodes, workspace.d_values,
                        workspace.d_sent, workspace.gpu_epoch,
                        workspace.d_pr_active_epoch,
                        workspace.pr_pull_index.high_degree_threshold,
                        workspace.d_changed_values);
                gpuErrorcheck(cudaGetLastError());
                if (workspace.pr_pull_index.high_count != 0) {
                    const uint64_t high_threads =
                        (uint64_t)workspace.pr_pull_index.high_count * 32ull;
                    pr_pull_accumulate_high_gpu<<<
                        (high_threads + threads - 1) / threads,
                        threads, 0, stream>>>(
                            workspace.pr_pull_index.d_high_destinations,
                            workspace.pr_pull_index.high_count,
                            workspace.pr_pull_index.d_offsets,
                            workspace.pr_pull_index.d_sources,
                            workspace.pr_pull_index.d_delta_offsets,
                            workspace.pr_pull_index.d_delta_sources,
                            gpu_graph.nodes, workspace.d_values,
                            workspace.d_sent, workspace.gpu_epoch,
                            workspace.d_pr_active_epoch,
                            workspace.d_changed_values);
                    gpuErrorcheck(cudaGetLastError());
                }
                commit_pr_sent_gpu<<<
                    (gpu_active_count + threads - 1) / threads,
                    threads, 0, stream>>>(
                        workspace.d_active, gpu_active_count,
                        gpu_graph.nodes, gpu_graph.is_hot_block,
                        workspace.d_values, workspace.d_sent);
                gpuErrorcheck(cudaGetLastError());
                pr_finalize_pull_gpu<<<
                    (n + threads - 1) / threads, threads, 0, stream>>>(
                        n, teleport, config.damping, epsilon,
                        workspace.d_changed_values, workspace.d_partial,
                        workspace.d_values, workspace.gpu_epoch,
                        workspace.d_changed_epoch, workspace.d_changed,
                        workspace.d_changed_count,
                        workspace.d_pr_l1_error,
                        workspace.d_pr_max_error_bits);
                gpuErrorcheck(cudaGetLastError());
                ++pull_steps;
            } else {
                gpuErrorcheck(cudaMemsetAsync(
                    workspace.d_touched_count, 0,
                    sizeof(uint32_t), stream));
                launch_pr_push_gpu(
                    gpu_graph, n, workspace.d_active, gpu_active_count,
                    workspace.d_values, workspace.d_sent,
                    workspace.d_partial, workspace.gpu_epoch,
                    workspace.d_touched_epoch, workspace.d_touched,
                    workspace.d_touched_count, stream);
                uint32_t touched_count = 0;
                gpuErrorcheck(cudaMemcpyAsync(
                    &touched_count, workspace.d_touched_count,
                    sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                gpuErrorcheck(cudaStreamSynchronize(stream));
                if (touched_count > 0) {
                pr_finalize_local_gpu<<<
                    (touched_count + threads - 1) / threads,
                    threads, 0, stream>>>(
                        workspace.d_touched, touched_count,
                        teleport, config.damping, epsilon,
                        workspace.d_partial,
                        workspace.d_values, workspace.gpu_epoch,
                        workspace.d_changed_epoch, workspace.d_changed,
                        workspace.d_changed_count,
                        workspace.d_pr_l1_error,
                        workspace.d_pr_max_error_bits);
                    gpuErrorcheck(cudaGetLastError());
                }
                ++push_steps;
            }
            uint32_t max_error_bits = 0;
            gpuErrorcheck(cudaMemcpyAsync(
                &gpu_active_count, workspace.d_changed_count,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaMemcpyAsync(
                &last_l1_error, workspace.d_pr_l1_error,
                sizeof(double), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaMemcpyAsync(
                &max_error_bits, workspace.d_pr_max_error_bits,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            std::memcpy(&last_max_error, &max_error_bits,
                        sizeof(last_max_error));
            std::swap(workspace.d_active, workspace.d_changed);
            workspace.next_gpu_epoch();
            ++gpu_steps;
        }
        std::cout << "[PR GPU paths] pull_steps=" << pull_steps
                  << " push_steps=" << push_steps
                  << " final_l1_delta=" << last_l1_error
                  << " final_max_delta=" << last_max_error
                  << " quality="
                  << ((last_l1_error <= config.l1_epsilon &&
                       last_max_error <= config.vertex_epsilon)
                          ? "target-met" : "vertex-stop")
                  << "\n";
    }
    if (cpu_worker.joinable()) cpu_worker.join();
    if (use_cpu) {
        std::cout << "[PR CPU error] final_l1_delta="
                  << cpu_last_l1_error
                  << " final_max_delta=" << cpu_last_max_error << "\n";
    }
    std::cout << "[PR] Phase-1 done in " << phase_timer.Finish()
              << " ms cpu_steps=" << cpu_steps
              << " gpu_steps=" << gpu_steps << "\n";

    if (!use_cpu) {
        if (use_gpu) {
            gpuErrorcheck(cudaMemcpyAsync(
                result.data(), workspace.d_values,
                n * sizeof(float), cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
        }
        std::cout << "[PR] GPU-only mode: Phase-2 skipped\n";
        std::cout << "[PR] converged in " << gpu_steps
                  << " delta steps, " << total_timer.Finish() << " ms\n";
        return;
    }
    if (!use_gpu) {
        std::cout << "[PR] converged in " << cpu_steps
                  << " delta steps, " << total_timer.Finish() << " ms\n";
        return;
    }

    phase_timer.Start();
    gpuErrorcheck(cudaMemcpyAsync(
        workspace.gpu_values.data(), workspace.d_values,
        n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpuErrorcheck(cudaMemcpyAsync(
        workspace.gpu_partial.data(), workspace.d_partial,
        n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpuErrorcheck(cudaStreamSynchronize(stream));

    std::vector<uint_t> active;
    std::vector<std::vector<uint_t>> initial_tls(omp_get_max_threads());
    const int* gpu_owned = gpu_graph.host_hot_data();
#pragma omp parallel for schedule(static)
    for (int64_t raw = 0; raw < (int64_t)n; ++raw) {
        const uint_t v = (uint_t)raw;
        const float owner_rank =
            gpu_owned[cpu_graph.nodes[v].blockID]
                ? workspace.gpu_values[v] : result[v];
        const float merged = teleport + config.damping *
            (workspace.cpu_partial[v] + workspace.gpu_partial[v]);
        result[v] = merged;
        if (std::fabs(merged - owner_rank) > epsilon)
            initial_tls[omp_get_thread_num()].push_back(v);
    }
    size_t initial_count = 0;
    for (const auto& local : initial_tls) initial_count += local.size();
    active.reserve(initial_count);
    for (auto& local : initial_tls)
        active.insert(active.end(), local.begin(), local.end());

    gpuErrorcheck(cudaMemcpyAsync(
        workspace.d_values, result.data(), n * sizeof(float),
        cudaMemcpyHostToDevice, stream));
    if (!active.empty())
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_active, active.data(),
            active.size() * sizeof(uint_t), cudaMemcpyHostToDevice, stream));
    gpuErrorcheck(cudaStreamSynchronize(stream));

    uint32_t sync_steps = 0;
    uint64_t h2d_vertices = active.size();
    uint64_t d2h_vertices = 0;
    double sync_last_l1_error = 0.0;
    float sync_last_max_error = 0.0f;
    while (!active.empty()) {
        const uint32_t cpu_epoch = workspace.next_cpu_touched_epoch();
        std::thread sync_cpu([&] {
            pr_push_cpu(
                cpu_graph, active.data(), active.size(), result.data(),
                workspace.cpu_sent.data(), workspace.cpu_partial.data(),
                workspace.cpu_touched, workspace.touched_tls,
                workspace.touched_seen, cpu_epoch, gpu_owned);
        });

        gpuErrorcheck(cudaMemsetAsync(
            workspace.d_touched_count, 0, sizeof(uint32_t), stream));
        launch_pr_push_gpu(
            gpu_graph, n, workspace.d_active, (uint32_t)active.size(),
            workspace.d_values, workspace.d_sent, workspace.d_partial,
            workspace.gpu_epoch, workspace.d_touched_epoch,
            workspace.d_touched, workspace.d_touched_count, stream);
        uint32_t gpu_touched_count = 0;
        gpuErrorcheck(cudaMemcpyAsync(
            &gpu_touched_count, workspace.d_touched_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        gpuErrorcheck(cudaStreamSynchronize(stream));

        workspace.gpu_touched.resize(gpu_touched_count);
        workspace.gpu_touched_values.resize(gpu_touched_count);
        if (gpu_touched_count > 0) {
            constexpr uint32_t threads = 256;
            gather_pr_partial<<<
                (gpu_touched_count + threads - 1) / threads,
                threads, 0, stream>>>(
                    workspace.d_touched, gpu_touched_count,
                    workspace.d_partial, workspace.d_changed_values);
            gpuErrorcheck(cudaGetLastError());
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.gpu_touched.data(), workspace.d_touched,
                gpu_touched_count * sizeof(uint_t),
                cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaMemcpyAsync(
                workspace.gpu_touched_values.data(),
                workspace.d_changed_values,
                gpu_touched_count * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
            gpuErrorcheck(cudaStreamSynchronize(stream));
            d2h_vertices += gpu_touched_count;
        }
        sync_cpu.join();

        std::vector<uint_t> touched;
        const uint32_t union_epoch = workspace.next_host_epoch();
        touched.reserve(workspace.cpu_touched.size() + gpu_touched_count);
        for (uint_t v : workspace.cpu_touched) {
            if (workspace.host_seen[v] != union_epoch) {
                workspace.host_seen[v] = union_epoch;
                touched.push_back(v);
            }
        }
        for (uint32_t i = 0; i < gpu_touched_count; ++i) {
            const uint_t v = workspace.gpu_touched[i];
            workspace.gpu_partial[v] =
                workspace.gpu_touched_values[i];
            if (workspace.host_seen[v] != union_epoch) {
                workspace.host_seen[v] = union_epoch;
                touched.push_back(v);
            }
        }

        active.clear();
        double step_l1_error = 0.0;
        float step_max_error = 0.0f;
        for (uint_t v : touched) {
            const float next = teleport + config.damping *
                (workspace.cpu_partial[v] + workspace.gpu_partial[v]);
            const float error = std::fabs(next - result[v]);
            step_l1_error += error;
            step_max_error = std::max(step_max_error, error);
            if (error > epsilon)
                active.push_back(v);
            result[v] = next;
        }
        sync_last_l1_error = step_l1_error;
        sync_last_max_error = step_max_error;
        workspace.next_gpu_epoch();
        if (active.empty()) break;

        workspace.active_values.resize(active.size());
        for (size_t i = 0; i < active.size(); ++i)
            workspace.active_values[i] = result[active[i]];
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_active, active.data(),
            active.size() * sizeof(uint_t), cudaMemcpyHostToDevice, stream));
        gpuErrorcheck(cudaMemcpyAsync(
            workspace.d_changed_values, workspace.active_values.data(),
            active.size() * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        constexpr uint32_t threads = 256;
        apply_pr_ranks<<<(active.size() + threads - 1) / threads,
                         threads, 0, stream>>>(
            workspace.d_active, workspace.d_changed_values,
            (uint32_t)active.size(), workspace.d_values);
        gpuErrorcheck(cudaGetLastError());
        gpuErrorcheck(cudaStreamSynchronize(stream));
        h2d_vertices += active.size();
        ++sync_steps;
    }
    std::cout << "[PR] Phase-2 sparse contribution sync done in "
              << phase_timer.Finish() << " ms sync_steps=" << sync_steps
              << " initial_active=" << initial_count
              << " h2d_vertices=" << h2d_vertices
              << " d2h_vertices=" << d2h_vertices << "\n";
    std::cout << "[PR Phase-2 error] final_l1_delta="
              << sync_last_l1_error
              << " final_max_delta=" << sync_last_max_error
              << " quality="
              << ((sync_last_l1_error <= config.l1_epsilon &&
                   sync_last_max_error <= config.vertex_epsilon)
                      ? "target-met" : "vertex-stop")
              << "\n";
    const double processing_ms = total_timer.Finish();
    std::cout << "[PR] Subway-compatible processing="
              << processing_ms
              << " ms (excludes initialization and final result materialization)\n";
    std::cout << "[PR] converged in "
              << cpu_steps + gpu_steps + sync_steps
              << " local/sync steps, " << processing_ms << " ms\n";
}

#endif

static std::vector<uint32_t> choose_hot_blocks(
    const orion& graph, size_t budget, uint_t preferred_source,
    bool pin_source)
{
    struct Candidate {
        uint32_t id;
        uint64_t bytes;
        uint64_t edges;
        double benefit_per_byte;
    };
    struct Neighbor {
        uint32_t id;
        double estimated_edges;
    };

    const uint32_t num_blocks = (uint32_t)graph.blocks.size();
    std::vector<uint64_t> block_edges(num_blocks, 0);
    std::vector<uint_t> block_begin(num_blocks, graph.n);
    std::vector<uint_t> block_end(num_blocks, 0);
    for (uint_t vertex = 0; vertex < graph.n; ++vertex) {
        const uint32_t bid = graph.nodes[vertex].blockID;
        block_edges[bid] +=
            graph.nodes[vertex].degree.load(std::memory_order_relaxed);
        block_begin[bid] = std::min(block_begin[bid], vertex);
        block_end[bid] = vertex + 1;
    }

    constexpr double cpu_ns_per_edge = 5.0;
    constexpr double gpu_ns_per_edge = 1.0;
    std::vector<Candidate> candidates;
    candidates.reserve(num_blocks);
    std::vector<uint64_t> block_bytes(num_blocks, 0);
    for (uint32_t bid = 0; bid < num_blocks; ++bid) {
        const block_t* b = graph.blocks[bid];
        if (!b) continue;
        uint64_t bytes =
            b->capacity *
            (sizeof(uint_t) +
             (b->weights ? sizeof(uint32_t) : 0));
        for (const hash_t* hash : b->buffers) {
            if (!hash) continue;
            bytes += sizeof(gpu_hash_t) +
                     hash->capacity *
                         (sizeof(gpu_hash_slot_t) + sizeof(uint32_t) +
                          (hash->weights ? sizeof(uint32_t) : 0));
        }
        block_bytes[bid] = bytes;
        const double benefit =
            block_edges[bid] * (cpu_ns_per_edge - gpu_ns_per_edge);
        candidates.push_back(
            {bid, bytes, block_edges[bid],
             bytes ? benefit / (double)bytes : 0.0});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) {
                  if (a.benefit_per_byte != b.benefit_per_byte)
                      return a.benefit_per_byte > b.benefit_per_byte;
                  return a.edges > b.edges;
              });
    std::vector<uint32_t> selected;
    std::vector<uint8_t> is_hot(num_blocks, 0);
    uint64_t used = 0;
    for (const auto& c : candidates) {
        if (used + c.bytes > budget) continue;
        selected.push_back(c.id);
        is_hot[c.id] = 1;
        used += c.bytes;
    }

    bool source_pinned = false;
    uint32_t source_bid = num_blocks;
    if (pin_source && preferred_source < graph.n && !selected.empty()) {
        source_bid = graph.nodes[preferred_source].blockID;
        if (!is_hot[source_bid] && block_bytes[source_bid] <= budget) {
            std::vector<uint32_t> evictable(selected.begin(), selected.end());
            std::sort(evictable.begin(), evictable.end(),
                      [&](uint32_t a, uint32_t b) {
                          const double a_density = block_bytes[a]
                              ? (double)block_edges[a] / block_bytes[a] : 0.0;
                          const double b_density = block_bytes[b]
                              ? (double)block_edges[b] / block_bytes[b] : 0.0;
                          return a_density < b_density;
                      });
            for (uint32_t bid : evictable) {
                if (used + block_bytes[source_bid] <= budget) break;
                is_hot[bid] = 0;
                used -= block_bytes[bid];
            }
            if (used + block_bytes[source_bid] <= budget) {
                is_hot[source_bid] = 1;
                used += block_bytes[source_bid];
                source_pinned = true;
            }
        }
    }

    const char* cut_env = std::getenv("ORION_CUT_AWARE_PARTITION");
    const bool cut_aware =
        cut_env && std::strcmp(cut_env, "0") != 0;
    uint32_t sample_limit = 512;
    if (const char* env = std::getenv("ORION_PARTITION_SAMPLES"))
        sample_limit =
            std::max<uint32_t>(1, (uint32_t)std::strtoul(env, nullptr, 10));
    double boundary_ns_per_edge = 1.0;
    if (const char* env = std::getenv("ORION_PARTITION_BOUNDARY_NS"))
        boundary_ns_per_edge = std::max(0.0, std::atof(env));

    std::vector<std::vector<Neighbor>> adjacency(num_blocks);
    if (cut_aware && selected.size() != num_blocks && sample_limit != 0) {
        std::vector<std::vector<Neighbor>> outgoing(num_blocks);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t raw_bid = 0; raw_bid < (int64_t)num_blocks; ++raw_bid) {
            const uint32_t bid = (uint32_t)raw_bid;
            const uint64_t edges = block_edges[bid];
            if (edges == 0 || block_begin[bid] >= block_end[bid]) continue;
            const uint32_t sample_count =
                (uint32_t)std::min<uint64_t>(edges, sample_limit);
            std::vector<uint32_t> destinations;
            destinations.reserve(sample_count);
            uint_t vertex = block_begin[bid];
            uint64_t vertex_edge_begin = 0;
            for (uint32_t sample = 0; sample < sample_count; ++sample) {
                const uint64_t target = (uint64_t)(
                    ((long double)sample + 0.5L) * (long double)edges /
                    (long double)sample_count);
                while (vertex < block_end[bid]) {
                    const uint64_t degree =
                        graph.nodes[vertex].degree.load(
                            std::memory_order_relaxed);
                    if (target < vertex_edge_begin + degree) break;
                    vertex_edge_begin += degree;
                    ++vertex;
                }
                if (vertex >= block_end[bid]) break;
                const vertex_t& node = graph.nodes[vertex];
                const block_t* block = graph.blocks[bid];
                const uint64_t local = target - vertex_edge_begin;
                const uint_t dst =
                    block->dests[node.offset_this + 1 + local];
                if (dst < graph.n)
                    destinations.push_back(graph.nodes[dst].blockID);
            }
            if (destinations.empty()) continue;
            std::sort(destinations.begin(), destinations.end());
            const double scale =
                (double)edges / (double)destinations.size();
            for (size_t begin = 0; begin < destinations.size();) {
                size_t end = begin + 1;
                while (end < destinations.size() &&
                       destinations[end] == destinations[begin])
                    ++end;
                outgoing[bid].push_back(
                    {destinations[begin], (end - begin) * scale});
                begin = end;
            }
        }

        // Make the sampled directed cut graph symmetric. Each directed edge
        // contributes once to the cut regardless of which endpoint is flipped.
        for (uint32_t src = 0; src < num_blocks; ++src) {
            for (const Neighbor& edge : outgoing[src]) {
                if (edge.id == src) continue;
                adjacency[src].push_back(edge);
                adjacency[edge.id].push_back({src, edge.estimated_edges});
            }
        }
        for (auto& neighbors : adjacency) {
            std::sort(neighbors.begin(), neighbors.end(),
                      [](const Neighbor& a, const Neighbor& b) {
                          return a.id < b.id;
                      });
            size_t write = 0;
            for (size_t read = 0; read < neighbors.size();) {
                size_t end = read + 1;
                double edges = neighbors[read].estimated_edges;
                while (end < neighbors.size() &&
                       neighbors[end].id == neighbors[read].id) {
                    edges += neighbors[end].estimated_edges;
                    ++end;
                }
                neighbors[write++] = {neighbors[read].id, edges};
                read = end;
            }
            neighbors.resize(write);
        }
    }

    const uint64_t total_edges =
        std::accumulate(block_edges.begin(), block_edges.end(), uint64_t{0});
    uint64_t gpu_edges = 0;
    for (uint32_t bid = 0; bid < num_blocks; ++bid)
        if (is_hot[bid]) gpu_edges += block_edges[bid];
    const std::vector<uint8_t> baseline_hot = is_hot;
    const uint64_t baseline_used = used;
    const uint64_t baseline_gpu_edges = gpu_edges;

    auto cut_edges = [&]() {
        double cut = 0.0;
        for (uint32_t bid = 0; bid < num_blocks; ++bid) {
            for (const Neighbor& neighbor : adjacency[bid]) {
                if (bid < neighbor.id &&
                    is_hot[bid] != is_hot[neighbor.id])
                    cut += neighbor.estimated_edges;
            }
        }
        return cut;
    };
    auto objective_ms = [&](uint64_t hot_edges, double cut) {
        const double cpu_ms =
            (total_edges - hot_edges) * cpu_ns_per_edge / 1.0e6;
        const double gpu_ms = hot_edges * gpu_ns_per_edge / 1.0e6;
        return std::max(cpu_ms, gpu_ms) +
               cut * boundary_ns_per_edge / 1.0e6;
    };
    auto flip_cut_delta = [&](uint32_t bid) {
        double delta = 0.0;
        for (const Neighbor& neighbor : adjacency[bid]) {
            delta += (is_hot[bid] == is_hot[neighbor.id] ? 1.0 : -1.0) *
                     neighbor.estimated_edges;
        }
        return delta;
    };
    auto pair_edges = [&](uint32_t a, uint32_t b) {
        const auto& neighbors = adjacency[a];
        const auto it = std::lower_bound(
            neighbors.begin(), neighbors.end(), b,
            [](const Neighbor& edge, uint32_t id) {
                return edge.id < id;
            });
        return it != neighbors.end() && it->id == b
            ? it->estimated_edges : 0.0;
    };

    const double initial_cut = cut_edges();
    const double initial_objective = objective_ms(gpu_edges, initial_cut);
    double current_cut = initial_cut;
    double current_objective = initial_objective;
    uint32_t swaps = 0;
    if (cut_aware && !adjacency.empty() && selected.size() != num_blocks) {
        uint32_t max_swaps = 16;
        if (const char* env = std::getenv("ORION_PARTITION_MAX_SWAPS"))
            max_swaps = (uint32_t)std::strtoul(env, nullptr, 10);
        for (; swaps < max_swaps; ++swaps) {
            std::vector<uint32_t> hot_candidates;
            std::vector<uint32_t> cold_candidates;
            hot_candidates.reserve(num_blocks);
            cold_candidates.reserve(num_blocks);
            for (uint32_t bid = 0; bid < num_blocks; ++bid) {
                if (is_hot[bid])
                    hot_candidates.push_back(bid);
                else
                    cold_candidates.push_back(bid);
            }
            auto rank = [&](uint32_t bid) {
                const double density = block_bytes[bid]
                    ? (double)block_edges[bid] / block_bytes[bid] : 0.0;
                return flip_cut_delta(bid) / 1.0e6 - density;
            };
            constexpr size_t shortlist = 128;
            auto trim = [&](std::vector<uint32_t>& ids) {
                if (ids.size() <= shortlist) return;
                std::nth_element(
                    ids.begin(), ids.begin() + shortlist, ids.end(),
                    [&](uint32_t a, uint32_t b) {
                        return rank(a) < rank(b);
                    });
                ids.resize(shortlist);
            };
            trim(hot_candidates);
            trim(cold_candidates);

            double best_objective = current_objective;
            double best_cut = current_cut;
            uint64_t best_gpu_edges = gpu_edges;
            uint32_t best_hot = num_blocks;
            uint32_t best_cold = num_blocks;
            for (uint32_t hot_bid : hot_candidates) {
                const double hot_delta = flip_cut_delta(hot_bid);
                for (uint32_t cold_bid : cold_candidates) {
                    const uint64_t candidate_used =
                        used - block_bytes[hot_bid] + block_bytes[cold_bid];
                    if (candidate_used > budget) continue;
                    const uint64_t candidate_gpu_edges =
                        gpu_edges - block_edges[hot_bid] +
                        block_edges[cold_bid];
                    const double candidate_cut =
                        current_cut + hot_delta +
                        flip_cut_delta(cold_bid) +
                        2.0 * pair_edges(hot_bid, cold_bid);
                    const double candidate_objective =
                        objective_ms(candidate_gpu_edges, candidate_cut);
                    if (candidate_objective + 1.0e-6 < best_objective) {
                        best_objective = candidate_objective;
                        best_cut = candidate_cut;
                        best_gpu_edges = candidate_gpu_edges;
                        best_hot = hot_bid;
                        best_cold = cold_bid;
                    }
                }
            }
            if (best_hot == num_blocks) break;
            is_hot[best_hot] = 0;
            is_hot[best_cold] = 1;
            used = used - block_bytes[best_hot] + block_bytes[best_cold];
            gpu_edges = best_gpu_edges;
            current_cut = best_cut;
            current_objective = best_objective;
        }
    }

    uint32_t attempted_swaps = swaps;
    double min_gain_pct = 2.0;
    if (const char* env = std::getenv("ORION_PARTITION_MIN_GAIN_PCT"))
        min_gain_pct = std::max(0.0, std::atof(env));
    const double predicted_gain_pct = initial_objective > 0.0
        ? 100.0 * (initial_objective - current_objective) /
              initial_objective
        : 0.0;
    if (swaps != 0 && predicted_gain_pct < min_gain_pct) {
        is_hot = baseline_hot;
        used = baseline_used;
        gpu_edges = baseline_gpu_edges;
        current_cut = initial_cut;
        current_objective = initial_objective;
        swaps = 0;
    }

    selected.clear();
    for (uint32_t bid = 0; bid < num_blocks; ++bid)
        if (is_hot[bid]) selected.push_back(bid);
    std::cout << "[Hot-block] selected " << selected.size() << "/"
              << num_blocks << ", "
              << used / (1024.0 * 1024.0) << " MB"
              << " gpu_edges=" << gpu_edges << "/" << total_edges << "\n";
    if (source_pinned) {
        std::cout << "[Hot-block] pinned source=" << preferred_source
                  << " block=" << source_bid << " on GPU\n";
    }
    if (cut_aware && !adjacency.empty()) {
        std::cout << "[Hot-block cut model] samples/block=" << sample_limit
                  << " boundary_ns=" << boundary_ns_per_edge
                  << " swaps=" << swaps
                  << " attempted=" << attempted_swaps
                  << " min_gain=" << min_gain_pct << "%"
                  << " estimated_cut=" << initial_cut << "->"
                  << current_cut << " predicted_ms="
                  << initial_objective << "->" << current_objective << "\n";
    }
    return selected;
}

static bool apply_updates(orion& cpu_graph, gpu_orion& gpu_graph,
                          bool use_gpu,
                          const thrust::host_vector<Edge>& batch)
{
    std::vector<uint_t> cpu_src, cpu_dst, gpu_src, gpu_dst;
    for (const Edge& e : batch) {
        const uint_t src = (uint_t)e.source;
        const uint_t dst = (uint_t)e.end;
        const uint32_t bid = cpu_graph.nodes[src].blockID;
        if (use_gpu && gpu_graph.is_hot(bid)) {
            gpu_src.push_back(src);
            gpu_dst.push_back(dst);
        } else {
            cpu_src.push_back(src);
            cpu_dst.push_back(dst);
        }
    }
    uint_t* d_src = nullptr;
    uint_t* d_dst = nullptr;
    uint32_t* d_weights = nullptr;
    if (!gpu_src.empty())
        gpu_graph.upload_update_edges(gpu_src, gpu_dst, &d_src, &d_dst);
#if defined(ORION_ALGO_SSSP)
    if (!gpu_src.empty()) {
        std::vector<uint32_t> weights(gpu_src.size());
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = sssp_edge_weight(gpu_src[i], gpu_dst[i]);
        gpuErrorcheck(cudaMalloc(&d_weights, weights.size() * sizeof(uint32_t)));
        gpuErrorcheck(cudaMemcpy(d_weights, weights.data(),
                                 weights.size() * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice));
    }
#endif
    UpdateBatchResult cpu_result, gpu_result;
    std::thread gpu_worker;
    if (!gpu_src.empty()) {
        gpu_worker = std::thread([&] {
            gpu_result = gpu_graph.insert_edge_batch_gpu(
                d_src, d_dst, d_weights, gpu_src.size());
        });
    }
    if (!cpu_src.empty()) {
        std::vector<uint32_t> weights(cpu_src.size(), 1u);
#if defined(ORION_ALGO_SSSP)
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = sssp_edge_weight(cpu_src[i], cpu_dst[i]);
#endif
        cpu_result = cpu_graph.insert_edge_batch(
            cpu_src.data(), cpu_dst.data(), weights.data(), cpu_src.size());
    }
    if (gpu_worker.joinable()) gpu_worker.join();
    if (d_weights) gpuErrorcheck(cudaFree(d_weights));
    std::cout << "[Update] CPU=" << cpu_src.size()
              << " GPU=" << gpu_src.size()
              << " inserted=" << cpu_result.inserted + gpu_result.inserted
              << " updated=" << cpu_result.updated + gpu_result.updated
              << " rejected=" << cpu_result.rejected + gpu_result.rejected
              << "\n";
    return cpu_result.rejected + gpu_result.rejected == 0;
}

static void generate_algorithm_update_batch(
    uint64_t n, uint batch_size, thrust::host_vector<Edge>& batch,
    uint seed)
{
    size_t generator_n = 1ull << (log2_up(n) - 1);
    if (generator_n == 0) generator_n = 1;
    batch_generator((uint)generator_n, batch_size, batch, seed);
}

class AlgorithmReference {
public:
    void build(uint_t n, const thrust::host_vector<Edge>& edges) {
        adjacency_.assign(n, {});
        for (const Edge& edge : edges) {
            if (edge.source < n && edge.end < n)
                adjacency_[(uint_t)edge.source].push_back((uint_t)edge.end);
        }
        for (auto& neighbors : adjacency_) {
            std::sort(neighbors.begin(), neighbors.end());
            neighbors.erase(
                std::unique(neighbors.begin(), neighbors.end()),
                neighbors.end());
        }
    }

    void apply(const thrust::host_vector<Edge>& batch) {
        for (const Edge& edge : batch) {
            if (edge.source >= adjacency_.size() ||
                edge.end >= adjacency_.size()) {
                continue;
            }
            auto& neighbors = adjacency_[(uint_t)edge.source];
            const uint_t dst = (uint_t)edge.end;
            auto it = std::lower_bound(neighbors.begin(), neighbors.end(), dst);
            if (it == neighbors.end() || *it != dst)
                neighbors.insert(it, dst);
        }
    }

    bool verify(uint_t source, const std::vector<algo_value_t>& actual,
                const char* stage) const {
#if defined(ORION_ALGO_SSSP)
        std::vector<uint32_t> expected(adjacency_.size(), DIST_INFINITY);
        using Item = std::pair<uint32_t, uint_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
        expected[source] = 0;
        queue.push({0, source});
        while (!queue.empty()) {
            const uint32_t distance = queue.top().first;
            const uint_t src = queue.top().second;
            queue.pop();
            if (distance != expected[src]) continue;
            for (uint_t dst : adjacency_[src]) {
                const uint32_t weight = sssp_edge_weight(src, dst);
                const uint32_t candidate = distance > DIST_INFINITY - weight
                    ? DIST_INFINITY : distance + weight;
                if (candidate < expected[dst]) {
                    expected[dst] = candidate;
                    queue.push({candidate, dst});
                }
            }
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] != actual[i])
                return fail(stage, i, expected[i], actual[i]);
        }
#elif defined(ORION_ALGO_SSWP)
        std::vector<uint32_t> expected(adjacency_.size(), 0);
        using Item = std::pair<uint32_t, uint_t>;
        std::priority_queue<Item> queue;
        expected[source] = DIST_INFINITY;
        queue.push({DIST_INFINITY, source});
        while (!queue.empty()) {
            const uint32_t width = queue.top().first;
            const uint_t src = queue.top().second;
            queue.pop();
            if (width != expected[src]) continue;
            for (uint_t dst : adjacency_[src]) {
                const uint32_t candidate = std::min(width, 1u);
                if (candidate > expected[dst]) {
                    expected[dst] = candidate;
                    queue.push({candidate, dst});
                }
            }
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] != actual[i])
                return fail(stage, i, expected[i], actual[i]);
        }
#elif defined(ORION_ALGO_CC)
        std::vector<uint32_t> parent(adjacency_.size());
        std::iota(parent.begin(), parent.end(), 0u);
        auto root = [&](uint32_t v) {
            while (parent[v] != v) {
                parent[v] = parent[parent[v]];
                v = parent[v];
            }
            return v;
        };
        for (uint32_t src = 0; src < adjacency_.size(); ++src) {
            for (uint32_t dst : adjacency_[src]) {
                uint32_t a = root(src);
                uint32_t b = root(dst);
                if (a == b) continue;
                const uint32_t low = std::min(a, b);
                parent[a] = low;
                parent[b] = low;
            }
        }
        for (uint32_t i = 0; i < parent.size(); ++i)
            parent[i] = root(i);
        for (size_t i = 0; i < parent.size(); ++i) {
            if (parent[i] != actual[i])
                return fail(stage, i, parent[i], actual[i]);
        }
#else
        const size_t n = adjacency_.size();
        const PrConfig config = PrConfig::from_environment();
        const float teleport = config.teleport((uint_t)n);
        std::vector<float> expected(n, teleport);
        std::vector<float> next(n);
        double final_l1 = 0.0;
        double final_max = 0.0;
        for (uint32_t itr = 0; itr < config.reference_max_steps; ++itr) {
            std::fill(next.begin(), next.end(), 0.0f);
            for (size_t src = 0; src < n; ++src) {
                if (adjacency_[src].empty()) continue;
                const float contribution =
                    expected[src] / (float)adjacency_[src].size();
                for (uint_t dst : adjacency_[src])
                    next[dst] += contribution;
            }
            double error = 0.0;
            double max_error = 0.0;
            for (size_t i = 0; i < n; ++i) {
                next[i] = teleport + config.damping * next[i];
                const double delta =
                    std::fabs((double)next[i] - expected[i]);
                error += delta;
                max_error = std::max(max_error, delta);
            }
            expected.swap(next);
            final_l1 = error;
            final_max = max_error;
            if (error <= config.l1_epsilon &&
                max_error <= config.vertex_epsilon) break;
        }
        double actual_l1_error = 0.0;
        double actual_max_error = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float actual_value = config.subway_residual
                ? actual[i] / (float)std::max<size_t>(1, n)
                : actual[i];
            const double error = std::fabs(expected[i] - actual_value);
            actual_l1_error += error;
            actual_max_error = std::max(actual_max_error, error);
            if (error > 2e-5f *
                            std::max(1.0f, std::fabs(expected[i]))) {
                return fail(stage, i, expected[i], actual[i]);
            }
        }
        std::cout << "[PR correctness metrics] stage=" << stage
                  << " reference_l1_delta=" << final_l1
                  << " reference_max_delta=" << final_max
                  << " actual_vs_reference_l1=" << actual_l1_error
                  << " actual_vs_reference_max=" << actual_max_error
                  << "\n";
#endif
        std::cout << "[Correctness] " << kAlgorithmName
                  << " passed stage=" << stage
                  << " vertices=" << actual.size() << "\n";
        return true;
    }

private:
    template <typename Expected, typename Actual>
    bool fail(const char* stage, size_t vertex,
              Expected expected, Actual actual) const {
        std::cerr << "[Correctness] " << kAlgorithmName
                  << " FAILED stage=" << stage
                  << " vertex=" << vertex
                  << " expected=" << expected
                  << " actual=" << actual << "\n";
        return false;
    }
    std::vector<std::vector<uint_t>> adjacency_;
};

static int run_orion_algorithm(int argc, char** argv) {
    if (!std::getenv("OMP_WAIT_POLICY"))
        setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
    if (!std::getenv("GOMP_SPINCOUNT"))
        setenv("GOMP_SPINCOUNT", "0", 0);
    gpuErrorcheck(cudaFree(0));
    ArgumentParser arguments(
        argc, argv,
#if defined(ORION_ALGO_CC) || defined(ORION_ALGO_PR)
        false,
#else
        true,
#endif
        true);
    if (arguments.batchSize == 0)
        setenv("ORION_DISABLE_UPDATE_ARENA", "1", 0);

    thrust::host_vector<Edge> edges;
    uint64_t n64 = 0;
    ull edge_count_raw = 0;
    std::vector<uint64_t> vertex_map;
    load_data(arguments.input.c_str(), edges, n64, edge_count_raw,
              !arguments.isDirected, &vertex_map);
    if (n64 > std::numeric_limits<uint_t>::max()) {
        std::cerr << "Vertex count exceeds uint_t\n";
        return 1;
    }
    const uint_t n = (uint_t)n64;
    const uint64_t edge_count = (uint64_t)edge_count_raw;
    const bool verify =
        std::getenv("ORION_VERIFY_CORRECTNESS") &&
        std::strcmp(std::getenv("ORION_VERIFY_CORRECTNESS"), "0") != 0;
    AlgorithmReference reference;
    if (verify) reference.build(n, edges);
    bool store_edge_weights = false;
#if defined(ORION_ALGO_SSSP)
    store_edge_weights = true;
#endif
#if defined(ORION_ALGO_SSWP)
    if (const char* env = std::getenv("ORION_STORE_UNIT_WEIGHTS"))
        store_edge_weights = std::strcmp(env, "0") != 0;
#endif
    const size_t pool_bytes_per_edge = store_edge_weights ? 16ULL : 12ULL;
    configure_cpu_pool_size(std::max<size_t>(
        64ULL << 20,
        std::min<size_t>(edge_count * pool_bytes_per_edge, 48ULL << 30)));
    orion cpu_graph(n, 1024, 0, store_edge_weights);
    std::cout << "Orion base layout: "
#if defined(ORION_ALGO_SSSP)
              << "materialized endpoint-hash weights"
#else
              << (store_edge_weights ? "unit weights materialized" :
                                       "unit-weight compact (destinations only)")
#endif
              << "\n";
    cpu_graph.build_from_sorted_edges(edges.data(), edge_count);
#if defined(ORION_ALGO_SSSP)
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t src_i = 0; src_i < static_cast<int64_t>(n); ++src_i) {
        const uint_t src = static_cast<uint_t>(src_i);
        block_t* block = cpu_graph.blocks[cpu_graph.nodes[src].blockID];
        for (uint64_t i = cpu_graph.nodes[src].offset_this + 1;
             i < cpu_graph.base_end(src); ++i)
            block->weights[i] = sssp_edge_weight(src, block->dests[i]);
    }
#endif

    thrust::host_vector<Edge> first_update_batch;
    std::vector<uint32_t> first_update_counts(cpu_graph.blocks.size(), 0);
    if (arguments.batchSize > 0) {
        generate_algorithm_update_batch(n, arguments.batchSize,
                                        first_update_batch, 1);
        for (const Edge& edge : first_update_batch)
            ++first_update_counts[cpu_graph.nodes[(uint_t)edge.source].blockID];
    }
    size_t free_mem = 0, total_mem = 0;
    gpuErrorcheck(cudaMemGetInfo(&free_mem, &total_mem));
    // Budget graph blocks from the algorithm's actual persistent footprint,
    // rather than reserving an arbitrary half of VRAM. gpu_orion keeps one
    // compact vertex record for every vertex even when only some blocks are
    // hot; AlgoWorkspace allocations are listed in its constructor above.
    const size_t mib = 1ULL << 20;
    const size_t safety_mb = std::getenv("ORION_GPU_SAFETY_MB")
        ? (size_t)std::strtoull(std::getenv("ORION_GPU_SAFETY_MB"), nullptr, 10)
        : 768ULL;
    const size_t requested_arena_mb = std::getenv("ORION_UPDATE_ARENA_MB")
        ? (size_t)std::strtoull(std::getenv("ORION_UPDATE_ARENA_MB"), nullptr, 10)
        : 256ULL;
    const uint64_t arena_required = gpu_orion::first_update_arena_bytes(
        first_update_counts, store_edge_weights);
    const size_t arena_mb = arguments.batchSize ? std::max<size_t>(
        requested_arena_mb, (arena_required + mib - 1) / mib) : 0;
    const std::string planned_arena = std::to_string(arena_mb);
    setenv("ORION_UPDATE_ARENA_MB", planned_arena.c_str(), 1);
    const uint64_t update_scratch_bytes = (uint64_t)arguments.batchSize * 66ULL;
#if defined(ORION_ALGO_PR)
    const size_t workspace_per_vertex = 40ULL;
#else
    const size_t workspace_per_vertex = 20ULL;
#endif
    const uint64_t workspace_bytes = (uint64_t)n * workspace_per_vertex;
    const uint64_t node_bytes = (uint64_t)n * sizeof(gpu_vertex_t);
    const uint64_t fixed_reserve =
        (uint64_t)(safety_mb + arena_mb + 256ULL) * mib;
    const uint64_t non_graph_bytes =
        workspace_bytes + node_bytes + fixed_reserve + update_scratch_bytes;
    size_t budget = free_mem > non_graph_bytes
        ? (size_t)(free_mem - non_graph_bytes) : 0;
    if (const char* env = std::getenv("ORION_GPU_BUDGET_MB")) {
        const size_t requested =
            (size_t)std::strtoull(env, nullptr, 10) * mib;
        if (requested > 0) budget = std::min(budget, requested);
    }

    // The arena is allocated after block transfer. Keep the workspace and
    // safety margin genuinely free instead of letting the arena consume it.
    if (!std::getenv("ORION_UPDATE_ARENA_RESERVE_MB")) {
        // AlgoWorkspace is allocated before graph transfer and the arena.
        const uint64_t reserve_mb = safety_mb +
            (update_scratch_bytes + mib - 1) / mib;
        const std::string value = std::to_string(reserve_mb);
        setenv("ORION_UPDATE_ARENA_RESERVE_MB", value.c_str(), 0);
    }
    if (arguments.batchSize == 0)
        setenv("ORION_DISABLE_UPDATE_ARENA", "1", 0);
    std::cout << "[Adaptive GPU budget] free=" << free_mem / mib
              << " MB nodes=" << node_bytes / mib
              << " MB workspace=" << workspace_bytes / mib
              << " MB arena_target=" << arena_mb
              << " MB safety=" << safety_mb
              << " MB graph_budget=" << budget / mib << " MB\n";

    // Reserve persistent query state before the graph pool. Computing a
    // reservation was insufficient when hot-block fallback allocations could
    // consume it before AlgoWorkspace performed its cudaMalloc calls.
    const bool expect_gpu = budget > 0 && !cpu_graph.blocks.empty();
    AlgoWorkspace workspace(n, expect_gpu);

    // Bulk adjacency arrays use exact-size cudaMalloc allocations. The
    // managed pool now stores only block/hash metadata, so sizing it to the
    // graph budget would reserve the graph memory twice.
    const size_t metadata_pool_mb = std::getenv("ORION_GPU_METADATA_POOL_MB")
        ? (size_t)std::strtoull(
              std::getenv("ORION_GPU_METADATA_POOL_MB"), nullptr, 10)
        : 64ULL;
    const size_t metadata_pool_bytes =
        std::min(budget, metadata_pool_mb * mib);
    uint_t source = 0;
#if defined(ORION_ALGO_SSSP) || defined(ORION_ALGO_SSWP)
    source = (uint_t)arguments.sourceNode;
    if (!vertex_map.empty()) {
        const auto it =
            std::lower_bound(vertex_map.begin(), vertex_map.end(), source);
        if (it == vertex_map.end() || *it != source) {
            std::cerr << "Source vertex not found\n";
            return 2;
        }
        source = (uint_t)(it - vertex_map.begin());
    }
    const char* pin_source_env = std::getenv("ORION_PIN_SOURCE_BLOCK");
    const bool pin_source =
        pin_source_env && std::strcmp(pin_source_env, "0") != 0;
#else
    const bool pin_source = false;
#endif
    std::vector<uint32_t> hot =
        choose_hot_blocks(cpu_graph, budget, source, pin_source);
    uint64_t selected_base_bytes = 0;
    for (uint32_t bid : hot) {
        const block_t* block = cpu_graph.blocks[bid];
        selected_base_bytes += block->capacity *
            (sizeof(uint_t) + (block->weights ? sizeof(uint32_t) : 0));
    }
    const size_t base_arena_bytes = std::min<size_t>(
        budget, selected_base_bytes + (256ULL << 20));
    configure_gpu_pool_size(metadata_pool_bytes);
    configure_gpu_device_pool_size(base_arena_bytes);
    std::cout << "[GPU metadata pool] "
              << metadata_pool_bytes / mib << " MB"
              << " [base adjacency arena] "
              << base_arena_bytes / mib << " MB\n";
    gpu_orion gpu_graph(n, (uint32_t)cpu_graph.blocks.size(),
                        1024, 0, store_edge_weights);
    if (!hot.empty())
        gpu_graph.transfer_hot_blocks_from_cpu(cpu_graph, hot);
    const bool use_gpu = !hot.empty();
    const bool use_cpu = hot.size() < cpu_graph.blocks.size();
    g_materialize_full_result =
        use_cpu || verify || arguments.hasOutput;
    if (use_gpu) {
#if defined(ORION_ALGO_PR)
        // PR query state (and strict mode's incoming-edge CSC) uses the
        // remaining memory. Update buffers are created lazily from route
        // counts, avoiding eager per-hot-block allocation and fragmentation.
#else
        // A query-only run must not reserve one hash table for every hot
        // block. On large hybrid graphs those unused tables can consume the
        // workspace reserve and force a much smaller GPU partition.
        if (arguments.batchSize > 0)
            gpu_graph.prepare_update_buffers_for_counts(first_update_counts);
#endif
        gpu_graph.reserve_update_batch_capacity(arguments.batchSize, false);
    }

#if defined(ORION_ALGO_PR)
    const PrConfig pr_config = PrConfig::from_environment();
    if (use_gpu && pr_config.subway_residual)
        workspace.prepare_pr_high_sources(
            cpu_graph, gpu_graph, pr_config.residual_high_degree,
            pr_config.residual_high_vertex_budget, !use_cpu);
    if (use_gpu && pr_config.enable_pull && !pr_config.subway_residual)
        workspace.pr_pull_index.build(edges, cpu_graph, gpu_graph,
                                      workspace.stream);
#endif
    std::vector<algo_value_t> result;
    run_algorithm(cpu_graph, gpu_graph, n, source, use_cpu, use_gpu,
                  workspace, result);
    if (verify && !reference.verify(source, result, "initial")) return 3;

    const int rounds = std::max(1, arguments.numberOfRounds);
    for (int r = 0; r < rounds && arguments.batchSize > 0; ++r) {
        thrust::host_vector<Edge> batch;
        if (r == 0)
            batch.swap(first_update_batch);
        else
            generate_algorithm_update_batch(
                n, arguments.batchSize, batch, r + 1);
        const bool all_updates_applied =
            apply_updates(cpu_graph, gpu_graph, use_gpu, batch);
#if defined(ORION_ALGO_PR)
        if (use_gpu && workspace.pr_pull_index.valid) {
            workspace.pr_pull_index.apply_updates(
                batch, cpu_graph, gpu_graph, all_updates_applied,
                workspace.stream);
        }
#endif
        if (verify) reference.apply(batch);
        run_algorithm(cpu_graph, gpu_graph, n, source, use_cpu, use_gpu,
                      workspace, result);
        if (verify) {
            const std::string stage = "round-" + std::to_string(r + 1);
            if (!reference.verify(source, result, stage.c_str())) return 4;
        }
    }

    std::cout << kAlgorithmName << " results:";
    for (uint_t i = 0; i < std::min<uint_t>(30, n); ++i)
        std::cout << " [" << i << ":" << result[i] << "]";
    std::cout << "\n";
    if (arguments.hasOutput) {
        FILE* f = std::fopen(arguments.output.c_str(), "w");
        if (f) {
            for (uint_t i = 0; i < n; ++i)
                std::fprintf(f,
#if defined(ORION_ALGO_PR)
                             "%.9g\n",
#else
                             "%u\n",
#endif
                             result[i]);
            std::fclose(f);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    return run_orion_algorithm(argc, argv);
}
