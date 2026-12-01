#include "cpu_orion.hpp"
#include "gpu_orion.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <tuple>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::cerr << cudaGetErrorString(err__) << "\n"; \
        std::exit(1); \
    } \
} while (0)

using Key = std::pair<uint_t, uint_t>;

static bool is_power_of_two(uint64_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

static void add_reference(std::map<Key, uint32_t>& ref,
                          const std::vector<uint_t>& src,
                          const std::vector<uint_t>& dst,
                          const std::vector<uint32_t>& weight) {
    for (size_t i = 0; i < src.size(); ++i)
        ref[{src[i], dst[i]}] = weight[i];
}

static void remove_reference(std::map<Key, uint32_t>& ref,
                             const std::vector<uint_t>& src,
                             const std::vector<uint_t>& dst) {
    for (size_t i = 0; i < src.size(); ++i)
        ref.erase({src[i], dst[i]});
}

static std::map<Key, uint32_t> snapshot_mixed(orion& cpu,
                                               gpu_orion& gpu) {
    std::map<Key, uint32_t> result;
    std::map<Key, uint32_t> physical_counts;

    std::vector<gpu_vertex_t> gpu_nodes(cpu.n);
    CUDA_CHECK(cudaMemcpy(gpu_nodes.data(), gpu.nodes,
                          cpu.n * sizeof(gpu_vertex_t),
                          cudaMemcpyDeviceToHost));

    for (uint32_t bid = 0; bid < cpu.blocks.size(); ++bid) {
        if (gpu.is_hot(bid)) {
            gpu_block_t* b = gpu.blocks[bid];
            if (!is_power_of_two(b->capacity) || b->used > b->capacity) {
                std::cerr << "invalid GPU Base capacity block=" << bid
                          << " used=" << b->used
                          << " capacity=" << b->capacity << "\n";
                std::exit(24);
            }
            std::vector<uint_t> dests(b->capacity);
            std::vector<uint32_t> weights(b->capacity);
            CUDA_CHECK(cudaMemcpy(dests.data(), b->dests,
                                  b->capacity * sizeof(uint_t),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(weights.data(), b->weights,
                                  b->capacity * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));
            for (uint_t v = 0; v < cpu.n; ++v) {
                if (gpu_nodes[v].blockID != bid) continue;
                const uint64_t base_end =
                    v + 1 < cpu.n && gpu_nodes[v + 1].blockID == bid
                        ? gpu_nodes[v + 1].offset_this
                        : b->used;
                if (gpu_nodes[v].offset_this >= base_end ||
                    dests[gpu_nodes[v].offset_this] != SENTINEL ||
                    (b->weights && weights[gpu_nodes[v].offset_this] != v)) {
                    std::cerr << "invalid GPU vertex-ordered layout v=" << v
                              << " block=" << bid << "\n";
                    std::exit(19);
                }
                uint_t previous = 0;
                bool have_previous = false;
                for (uint64_t i = gpu_nodes[v].offset_this + 1;
                     i < base_end; ++i) {
                    if (dests[i] >= cpu.n) continue;
                    if (b->base_sorted && have_previous &&
                        dests[i] <= previous) {
                        std::cerr << "GPU base adjacency not strictly sorted v="
                                  << v << "\n";
                        std::exit(17);
                    }
                    previous = dests[i];
                    have_previous = true;
                    Key key{v, dests[i]};
                    physical_counts[key]++;
                    result[key] = weights[i];
                }
            }
            for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
                gpu_hash_t* h = b->buffers[bi];
                if (!h) continue;
                std::vector<gpu_hash_slot_t> slots(h->capacity);
                std::vector<uint32_t> hash_weights(h->capacity);
                std::vector<uint32_t> dense(h->count);
                CUDA_CHECK(cudaMemcpy(slots.data(), h->slots,
                                      h->capacity * sizeof(gpu_hash_slot_t),
                                      cudaMemcpyDeviceToHost));
                if (h->weights) {
                    CUDA_CHECK(cudaMemcpy(
                        hash_weights.data(), h->weights,
                        h->capacity * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
                }
                if (h->count) {
                    CUDA_CHECK(cudaMemcpy(dense.data(), h->dense_indices,
                                          h->count * sizeof(uint32_t),
                                          cudaMemcpyDeviceToHost));
                }
                std::vector<uint8_t> seen(h->capacity, 0);
                for (uint32_t idx : dense) {
                    if (idx >= h->capacity || seen[idx] ||
                        slots[idx].dest == EMPTY_KEY ||
                        slots[idx].dest == RESERVED_KEY) {
                        std::cerr << "invalid GPU dense hash metadata block="
                                  << bid << " index=" << idx << "\n";
                        std::exit(12);
                    }
                    seen[idx] = 1;
                }
                const uint64_t sorted_count = h->dense_sorted
                    ? h->count : h->dense_sorted_count;
                if (sorted_count > dense.size()) {
                    std::cerr << "invalid GPU Delta sorted prefix\n";
                    std::exit(34);
                }
                for (uint64_t i = 1; i < sorted_count; ++i) {
                    if (slots[dense[i - 1]].src > slots[dense[i]].src) {
                        std::cerr << "GPU Delta source index is not sorted block="
                                  << bid << "\n";
                        std::exit(35);
                    }
                }
                uint64_t occupied = 0;
                for (const auto& slot : slots)
                    if (slot.dest != EMPTY_KEY) ++occupied;
                if (occupied != h->count) {
                    std::cerr << "GPU dense hash count mismatch block=" << bid
                              << " count=" << h->count
                              << " occupied=" << occupied << "\n";
                    std::exit(13);
                }
                for (uint64_t i = 0; i < slots.size(); ++i) {
                    const auto& slot = slots[i];
                    if (slot.src >= cpu.n || slot.dest >= cpu.n) continue;
                    Key key{slot.src, slot.dest};
                    physical_counts[key]++;
                    result[key] = h->weights ? hash_weights[i] : 1u;
                }
            }
        } else {
            block_t* b = cpu.blocks[bid];
            if (!b || !b->dests) continue;
            if (!is_power_of_two(b->capacity) || b->used > b->capacity) {
                std::cerr << "invalid CPU Base capacity block=" << bid
                          << " used=" << b->used
                          << " capacity=" << b->capacity << "\n";
                std::exit(25);
            }
            for (uint_t v = 0; v < cpu.n; ++v) {
                const vertex_t& node = cpu.nodes[v];
                if (node.blockID != bid) continue;
                const uint64_t base_end = cpu.base_end(v);
                if (node.offset_this >= base_end ||
                    b->dests[node.offset_this] != SENTINEL ||
                    (b->weights && b->weights[node.offset_this] != v)) {
                    std::cerr << "invalid CPU vertex-ordered layout v=" << v
                              << " block=" << bid << "\n";
                    std::exit(20);
                }
                uint_t previous = 0;
                bool have_previous = false;
                for (uint64_t i = node.offset_this + 1;
                     i < base_end; ++i) {
                    if (b->dests[i] >= cpu.n) continue;
                    if (b->base_sorted && have_previous &&
                        b->dests[i] <= previous) {
                        std::cerr << "CPU base adjacency not strictly sorted v="
                                  << v << "\n";
                        std::exit(18);
                    }
                    previous = b->dests[i];
                    have_previous = true;
                    Key key{v, b->dests[i]};
                    physical_counts[key]++;
                    result[key] = b->weights[i];
                }
            }
            for (hash_t* h : b->buffers) {
                if (!h) continue;
                uint64_t count = h->count.load();
                std::vector<uint8_t> seen(h->capacity, 0);
                for (uint64_t i = 0; i < count; ++i) {
                    uint32_t idx = h->dense_indices[i];
                    uint_t d = idx < h->capacity
                        ? h->slots[idx].dest.load()
                        : EMPTY_KEY;
                    if (idx >= h->capacity || seen[idx] ||
                        d == EMPTY_KEY || d == RESERVED_KEY) {
                        std::cerr << "invalid CPU dense hash metadata block="
                                  << bid << " index=" << idx << "\n";
                        std::exit(14);
                    }
                    seen[idx] = 1;
                }
                uint64_t occupied = 0;
                for (uint64_t i = 0; i < h->capacity; ++i)
                    if (h->slots[i].dest.load() != EMPTY_KEY) ++occupied;
                if (occupied != count) {
                    std::cerr << "CPU dense hash count mismatch block=" << bid
                              << " count=" << count
                              << " occupied=" << occupied << "\n";
                    std::exit(15);
                }
                for (uint64_t i = 0; i < h->capacity; ++i) {
                    uint_t d = h->slots[i].dest.load();
                    uint_t s = h->slots[i].src;
                    if (s >= cpu.n || d >= cpu.n) continue;
                    Key key{s, d};
                    physical_counts[key]++;
                    result[key] = h->weights ? h->weights[i] : 1u;
                }
            }
        }
    }

    for (const auto& item : physical_counts) {
        if (item.second != 1) {
            std::cerr << "duplicate physical edge " << item.first.first
                      << "->" << item.first.second
                      << " count=" << item.second << "\n";
            std::exit(2);
        }
    }
    return result;
}

static void verify_degrees(orion& cpu, gpu_orion& gpu,
                           const std::map<Key, uint32_t>& ref) {
    std::vector<uint64_t> expected(cpu.n, 0);
    std::vector<uint64_t> expected_delta(cpu.n, 0);
    for (const auto& item : ref) expected[item.first.first]++;

    std::vector<gpu_vertex_t> gpu_nodes(cpu.n);
    CUDA_CHECK(cudaMemcpy(gpu_nodes.data(), gpu.nodes,
                          cpu.n * sizeof(gpu_vertex_t),
                          cudaMemcpyDeviceToHost));
    for (uint32_t bid = 0; bid < cpu.blocks.size(); ++bid) {
        if (gpu.is_hot(bid)) {
            gpu_block_t* b = gpu.blocks[bid];
            for (uint32_t bi = 0; bi < b->num_buffers; ++bi) {
                gpu_hash_t* h = b->buffers[bi];
                if (!h || h->count == 0) continue;
                std::vector<uint32_t> dense(h->count);
                std::vector<gpu_hash_slot_t> slots(h->capacity);
                CUDA_CHECK(cudaMemcpy(dense.data(), h->dense_indices,
                                      h->count * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(slots.data(), h->slots,
                                      h->capacity * sizeof(gpu_hash_slot_t),
                                      cudaMemcpyDeviceToHost));
                for (uint32_t idx : dense) {
                    if (idx < h->capacity && slots[idx].src < cpu.n &&
                        slots[idx].dest < cpu.n)
                        expected_delta[slots[idx].src]++;
                }
            }
        } else {
            block_t* b = cpu.blocks[bid];
            if (!b) continue;
            for (hash_t* h : b->buffers) {
                if (!h) continue;
                uint64_t count = h->count.load();
                for (uint64_t i = 0; i < count; ++i) {
                    uint32_t idx = h->dense_indices[i];
                    if (idx >= h->capacity) continue;
                    uint_t src = h->slots[idx].src;
                    uint_t dst = h->slots[idx].dest.load();
                    if (src < cpu.n && dst < cpu.n) expected_delta[src]++;
                }
            }
        }
    }
    for (uint_t v = 0; v < cpu.n; ++v) {
        uint32_t bid = cpu.nodes[v].blockID;
        uint64_t actual = gpu.is_hot(bid)
            ? gpu_nodes[v].degree
            : cpu.nodes[v].degree.load();
        if (actual != expected[v]) {
            std::cerr << "degree mismatch v=" << v
                      << " expected=" << expected[v]
                      << " actual=" << actual << "\n";
            std::exit(3);
        }
        uint64_t actual_delta = gpu.is_hot(bid)
            ? gpu_nodes[v].delta_degree
            : cpu.nodes[v].delta_degree.load();
        if (actual_delta != expected_delta[v]) {
            std::cerr << "delta degree mismatch v=" << v
                      << " expected=" << expected_delta[v]
                      << " actual=" << actual_delta << "\n";
            std::exit(16);
        }
    }
}

static void verify_forced_merge() {
    constexpr uint_t n = 32;
    std::vector<uint_t> init_src, init_dst;
    std::vector<uint32_t> init_weight;
    std::map<Key, uint32_t> reference;
    for (uint_t v = 0; v < n; ++v) {
        init_src.push_back(v);
        init_dst.push_back((v + 1) % n);
        init_weight.push_back(1);
    }
    add_reference(reference, init_src, init_dst, init_weight);

    orion cpu(n, 64, 4);
    cpu.build_from_edges(init_src.data(), init_dst.data(),
                         init_weight.data(), init_src.size());
    gpu_orion gpu(n, cpu.blocks.size(), 64, 8);
    std::vector<uint32_t> all_blocks(cpu.blocks.size());
    for (uint32_t i = 0; i < all_blocks.size(); ++i) all_blocks[i] = i;
    gpu.transfer_hot_blocks_from_cpu(cpu, all_blocks);

    uint_t *d_src = nullptr, *d_dst = nullptr;
    uint32_t* d_weight = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, 9 * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, 9 * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_weight, 9 * sizeof(uint32_t)));

    bool saw_merge = false;
    for (uint32_t batch = 0; batch < 4; ++batch) {
        std::cout << "forced GPU merge batch " << batch << " begin\n"
                  << std::flush;
        const uint32_t count = batch == 1 ? 9 : 4;
        std::vector<uint_t> src(count, 0);
        std::vector<uint_t> dst(count);
        std::vector<uint32_t> weight(count);
        const uint32_t first_dst = batch == 0 ? 2 : 6 + (batch - 1) * 9;
        for (uint32_t i = 0; i < count; ++i) {
            dst[i] = first_dst + i;
            weight[i] = 100 + first_dst + i;
        }
        add_reference(reference, src, dst, weight);
        CUDA_CHECK(cudaMemcpy(d_src, src.data(), count * sizeof(uint_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dst, dst.data(), count * sizeof(uint_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weight, weight.data(), count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        std::vector<unsigned int> block_counts(cpu.blocks.size(), 0);
        block_counts[cpu.nodes[0].blockID] = count;
        UpdateBatchResult result =
            gpu.insert_edge_batch_gpu(
                d_src, d_dst, d_weight, count, &block_counts);
        saw_merge = saw_merge || result.merges > 0;
        for (uint32_t bid : all_blocks) {
            if (gpu.blocks[bid] && gpu.blocks[bid]->num_buffers > 1) {
                std::cerr << "GPU block has more than one active buffer block="
                          << bid << " buffers="
                          << gpu.blocks[bid]->num_buffers << "\n";
                std::exit(22);
            }
        }
        std::cout << "forced GPU merge batch " << batch << " done\n"
                  << std::flush;
    }

    if (!saw_merge) {
        std::cerr << "forced merge test did not trigger a merge\n";
        std::exit(8);
    }
    for (uint32_t bid : all_blocks) {
        if (gpu.blocks[bid] && !gpu.blocks[bid]->base_sorted) {
            std::cerr << "forced GPU merge did not restore sorted base\n";
            std::exit(19);
        }
    }
    auto actual = snapshot_mixed(cpu, gpu);
    if (actual != reference) {
        std::cerr << "forced merge reference mismatch expected="
                  << reference.size() << " actual=" << actual.size() << "\n";
        std::exit(9);
    }
    verify_degrees(cpu, gpu, reference);
    std::cout << "forced merge verification passed edges="
              << actual.size() << "\n";

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_weight);
}

static void verify_medium_fast_path() {
    constexpr uint_t n = 1024;
    constexpr uint32_t count = 3000;
    std::vector<uint_t> init_src(n), init_dst(n);
    std::vector<uint32_t> init_weight(n, 1);
    for (uint_t v = 0; v < n; ++v) {
        init_src[v] = v;
        init_dst[v] = (v + 1) % n;
    }
    std::map<Key, uint32_t> reference;
    add_reference(reference, init_src, init_dst, init_weight);
    orion cpu(n, 64, 8192);
    cpu.build_from_edges(init_src.data(), init_dst.data(),
                         init_weight.data(), n);
    gpu_orion gpu(n, cpu.blocks.size(), 64, 8192);
    std::vector<uint32_t> all_blocks(cpu.blocks.size());
    for (uint32_t bid = 0; bid < all_blocks.size(); ++bid)
        all_blocks[bid] = bid;
    gpu.transfer_hot_blocks_from_cpu(cpu, all_blocks);

    std::vector<uint_t> src(count), dst(count);
    std::vector<uint32_t> weight(count);
    std::vector<unsigned int> block_counts(cpu.blocks.size(), 0);
    for (uint32_t i = 0; i < count; ++i) {
        src[i] = i / 100;
        dst[i] = 200 + i % 100;
        weight[i] = 10 + i;
        ++block_counts[cpu.nodes[src[i]].blockID];
    }
    add_reference(reference, src, dst, weight);
    gpu.prepare_update_buffers_for_counts(block_counts);
    uint_t *d_src = nullptr, *d_dst = nullptr;
    uint32_t* d_weight = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, count * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, count * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_weight, count * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_src, src.data(), count * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, dst.data(), count * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, weight.data(),
                          count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    const UpdateBatchResult first = gpu.insert_edge_batch_gpu(
        d_src, d_dst, d_weight, count, &block_counts);
    const UpdateBatchResult second = gpu.insert_edge_batch_gpu(
        d_src, d_dst, d_weight, count, &block_counts);
    if (first.inserted != count || first.updated != 0 ||
        second.inserted != 0 || second.updated != count) {
        std::cerr << "medium fast path accounting mismatch\n";
        std::exit(30);
    }
    auto actual = snapshot_mixed(cpu, gpu);
    if (actual != reference) {
        std::cerr << "medium fast path reference mismatch\n";
        std::exit(31);
    }
    verify_degrees(cpu, gpu, reference);
    // Fill the buffer near its usable limit with another disjoint batch.
    // Repeating that batch exceeds the conservative capacity bound, though
    // every edge is a duplicate. The general path must preserve accounting.
    for (uint32_t i = 0; i < count; ++i) {
        dst[i] += 100;
        weight[i] += 10000;
    }
    add_reference(reference, src, dst, weight);
    CUDA_CHECK(cudaMemcpy(d_dst, dst.data(), count * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, weight.data(),
                          count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    const UpdateBatchResult fill = gpu.insert_edge_batch_gpu(
        d_src, d_dst, d_weight, count, &block_counts);
    const UpdateBatchResult fallback = gpu.insert_edge_batch_gpu(
        d_src, d_dst, d_weight, count, &block_counts);
    if (fill.inserted != count || fill.updated != 0 ||
        fallback.inserted != 0 || fallback.updated != count ||
        snapshot_mixed(cpu, gpu) != reference) {
        std::cerr << "medium fast capacity fallback mismatch\n";
        std::exit(33);
    }
    verify_degrees(cpu, gpu, reference);
    std::cout << "medium fast path verification passed edges="
              << reference.size() << "\n";
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_weight));
}

static void verify_forced_cpu_merge() {
    constexpr uint_t n = 8192;
    std::vector<uint_t> init_src, init_dst;
    std::vector<uint32_t> init_weight;
    std::map<Key, uint32_t> reference;
    init_src.reserve(n);
    init_dst.reserve(n);
    init_weight.reserve(n);
    for (uint_t v = 0; v < n; ++v) {
        init_src.push_back(v);
        init_dst.push_back((v + 1) % n);
        init_weight.push_back(1);
    }
    add_reference(reference, init_src, init_dst, init_weight);

    orion cpu(n, 64, 256);
    cpu.build_from_edges(init_src.data(), init_dst.data(),
                         init_weight.data(), init_src.size());
    gpu_orion gpu(n, cpu.blocks.size(), 64, 256);

    bool saw_merge = false;
    for (uint32_t batch = 0; batch < 4; ++batch) {
        std::cout << "forced CPU merge batch " << batch << " begin\n"
                  << std::flush;
        std::vector<uint_t> src(1024, 0);
        std::vector<uint_t> dst(1024);
        std::vector<uint32_t> weight(1024);
        for (uint32_t i = 0; i < 1024; ++i) {
            dst[i] = 2 + batch * 1024 + i;
            weight[i] = 200 + batch * 1024 + i;
        }
        add_reference(reference, src, dst, weight);
        UpdateBatchResult result = cpu.insert_edge_batch(
            src.data(), dst.data(), weight.data(), src.size());
        saw_merge = saw_merge || result.merges > 0;
        for (uint32_t bid = 0; bid < cpu.blocks.size(); ++bid) {
            block_t* block = cpu.blocks[bid];
            if (block && block->buffers.size() > 1) {
                std::cerr << "CPU block has more than one active buffer block="
                          << bid << " buffers=" << block->buffers.size()
                          << "\n";
                std::exit(23);
            }
        }
        std::cout << "forced CPU merge batch " << batch << " done\n"
                  << std::flush;
    }

    if (!saw_merge) {
        std::cerr << "forced CPU merge test did not trigger a merge\n";
        std::exit(10);
    }
    for (block_t* block : cpu.blocks) {
        if (block && block->dests && !block->base_sorted) {
            std::cerr << "forced CPU merge did not restore sorted base\n";
            std::exit(20);
        }
    }
    auto actual = snapshot_mixed(cpu, gpu);
    if (actual != reference) {
        std::cerr << "forced CPU merge reference mismatch expected="
                  << reference.size() << " actual=" << actual.size() << "\n";
        std::exit(11);
    }
    verify_degrees(cpu, gpu, reference);
    std::cout << "forced CPU merge verification passed edges="
              << actual.size() << "\n";
}

int main() {
    setenv("ORION_UPDATE_ARENA_MB", "64", 1);
    setenv("ORION_GPU_HYBRID_BULK_MIN", "0", 1);
    setenv("ORION_EAGER_COMPACT_MIN", "1", 1);
    setenv("ORION_EAGER_COMPACT_FACTOR", "1000000", 1);
    configure_cpu_pool_size(64ull << 20);
    configure_gpu_pool_size(64ull << 20);
    configure_gpu_device_pool_size(64ull << 20);
    CUDA_CHECK(cudaFree(0));

    // Exact size-class reuse is the fast path on top of buddy split/coalesce.
    void* cpu_base_first = global_cpu_pool().allocate_base(4096);
    global_cpu_pool().deallocate_base(cpu_base_first);
    void* cpu_base_second = global_cpu_pool().allocate_base(4096);
    if (cpu_base_first != cpu_base_second) {
        std::cerr << "CPU Base buddy exact reuse failed\n";
        return 26;
    }
    global_cpu_pool().deallocate_base(cpu_base_second);
    void* cpu_left = global_cpu_pool().allocate_base(4096);
    void* cpu_right = global_cpu_pool().allocate_base(4096);
    global_cpu_pool().deallocate_base(cpu_left);
    global_cpu_pool().deallocate_base(cpu_right);
    void* cpu_merged = global_cpu_pool().allocate_base(8192);
    void* cpu_pair_begin = reinterpret_cast<void*>(std::min(
        reinterpret_cast<uintptr_t>(cpu_left),
        reinterpret_cast<uintptr_t>(cpu_right)));
    if (cpu_merged != cpu_pair_begin) {
        std::cerr << "CPU Base buddy coalescing failed\n";
        return 28;
    }
    global_cpu_pool().deallocate_base(cpu_merged);

    void* gpu_base_first = global_gpu_pool().allocate_device_base(4096);
    global_gpu_pool().deallocate_device_base(gpu_base_first);
    void* gpu_base_second = global_gpu_pool().allocate_device_base(4096);
    if (gpu_base_first != gpu_base_second) {
        std::cerr << "GPU Base buddy exact reuse failed\n";
        return 27;
    }
    global_gpu_pool().deallocate_device_base(gpu_base_second);
    void* gpu_left = global_gpu_pool().allocate_device_base(4096);
    void* gpu_right = global_gpu_pool().allocate_device_base(4096);
    global_gpu_pool().deallocate_device_base(gpu_left);
    global_gpu_pool().deallocate_device_base(gpu_right);
    void* gpu_merged = global_gpu_pool().allocate_device_base(8192);
    void* gpu_pair_begin = reinterpret_cast<void*>(std::min(
        reinterpret_cast<uintptr_t>(gpu_left),
        reinterpret_cast<uintptr_t>(gpu_right)));
    if (gpu_merged != gpu_pair_begin) {
        std::cerr << "GPU Base buddy coalescing failed\n";
        return 29;
    }
    global_gpu_pool().deallocate_device_base(gpu_merged);

    constexpr uint_t n = 64;
    std::vector<uint_t> init_src, init_dst;
    std::vector<uint32_t> init_weight;
    std::map<Key, uint32_t> reference;
    for (uint_t v = 0; v < n; ++v) {
        init_src.push_back(v);
        init_dst.push_back((v + 1) % n);
        init_weight.push_back(1);
    }
    add_reference(reference, init_src, init_dst, init_weight);

    orion cpu(n, 64, 8);
    cpu.build_from_edges(init_src.data(), init_dst.data(),
                         init_weight.data(), init_src.size());

    gpu_orion gpu(n, cpu.blocks.size(), 64, 8);
    std::vector<uint32_t> all_blocks(cpu.blocks.size());
    for (uint32_t i = 0; i < all_blocks.size(); ++i) all_blocks[i] = i;
    gpu.transfer_hot_blocks_from_cpu(cpu, all_blocks);

    std::vector<uint_t> src = {0,0,0,1,1,8,8,8,17,17,31,31};
    std::vector<uint_t> dst = {1,2,2,2,9,9,9,10,18,22,32,40};
    std::vector<uint32_t> weight(src.size(), 7u);
    add_reference(reference, src, dst, weight);

    uint_t *d_src = nullptr, *d_dst = nullptr;
    uint32_t* d_weight = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, src.size() * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, dst.size() * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_weight, weight.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, dst.data(), dst.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, weight.data(),
                          weight.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));

    std::vector<unsigned int> strict_block_counts(cpu.blocks.size(), 0);
    for (uint_t s : src)
        ++strict_block_counts[cpu.nodes[s].blockID];
    UpdateBatchResult first =
        gpu.insert_edge_batch_gpu(
            d_src, d_dst, d_weight, src.size(), &strict_block_counts);
    UpdateBatchResult second =
        gpu.insert_edge_batch_gpu(
            d_src, d_dst, d_weight, src.size(), &strict_block_counts);
    if (second.inserted != 0 || second.updated != src.size()) {
        std::cerr << "repeat batch accounting mismatch inserted="
                  << second.inserted << " updated=" << second.updated << "\n";
        return 4;
    }

    // An unsorted caller with block-count hints must automatically fall back
    // from hybrid direct classification to the strict hash path.
    std::vector<uint_t> unsorted_src = {31, 0, 17, 0};
    std::vector<uint_t> unsorted_dst = {41, 3, 23, 4};
    std::vector<uint32_t> unsorted_weight = {21, 22, 23, 24};
    std::vector<unsigned int> unsorted_counts(cpu.blocks.size(), 0);
    for (uint_t s : unsorted_src)
        ++unsorted_counts[cpu.nodes[s].blockID];
    CUDA_CHECK(cudaMemcpy(d_src, unsorted_src.data(),
                          unsorted_src.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, unsorted_dst.data(),
                          unsorted_dst.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, unsorted_weight.data(),
                          unsorted_weight.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    UpdateBatchResult unsorted_result = gpu.insert_edge_batch_gpu(
        d_src, d_dst, d_weight, unsorted_src.size(), &unsorted_counts);
    if (unsorted_result.inserted != 4 || unsorted_result.updated != 0) {
        std::cerr << "unsorted strict fallback accounting mismatch inserted="
                  << unsorted_result.inserted
                  << " updated=" << unsorted_result.updated << "\n";
        return 21;
    }
    add_reference(reference, unsorted_src, unsorted_dst, unsorted_weight);

    // Duplicate deletes must remove each physical edge and decrement degree
    // exactly once.
    std::vector<uint_t> gpu_remove_src = {8, 8, 17, 17};
    std::vector<uint_t> gpu_remove_dst = {10, 10, 22, 22};
    uint_t *d_remove_src = nullptr, *d_remove_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_remove_src,
                          gpu_remove_src.size() * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_remove_dst,
                          gpu_remove_dst.size() * sizeof(uint_t)));
    CUDA_CHECK(cudaMemcpy(d_remove_src, gpu_remove_src.data(),
                          gpu_remove_src.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_remove_dst, gpu_remove_dst.data(),
                          gpu_remove_dst.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    gpu.remove_edge_batch_gpu(d_remove_src, d_remove_dst,
                              gpu_remove_src.size());
    remove_reference(reference, gpu_remove_src, gpu_remove_dst);

    // Reinsert deleted GPU edges; each unique edge must be new exactly once.
    std::vector<uint_t> gpu_reinsert_src = {8, 17};
    std::vector<uint_t> gpu_reinsert_dst = {10, 22};
    std::vector<uint32_t> gpu_reinsert_weight = {31, 32};
    CUDA_CHECK(cudaMemcpy(d_src, gpu_reinsert_src.data(),
                          gpu_reinsert_src.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, gpu_reinsert_dst.data(),
                          gpu_reinsert_dst.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, gpu_reinsert_weight.data(),
                          gpu_reinsert_weight.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    UpdateBatchResult gpu_reinsert = gpu.insert_edge_batch_gpu(
        d_src, d_dst, d_weight, gpu_reinsert_src.size());
    if (gpu_reinsert.inserted != gpu_reinsert_src.size()) {
        std::cerr << "GPU delete/reinsert accounting mismatch\n";
        return 5;
    }
    add_reference(reference, gpu_reinsert_src, gpu_reinsert_dst,
                  gpu_reinsert_weight);

    cudaStream_t migration_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&migration_stream,
                                         cudaStreamNonBlocking));
    gpu.begin_block_migration(cpu, {0}, {}, migration_stream);
    gpu.finish_block_migration(cpu);

    std::vector<uint_t> cpu_src, cpu_dst;
    std::vector<uint32_t> cpu_weight;
    for (size_t i = 0; i < src.size(); ++i) {
        if (cpu.nodes[src[i]].blockID == 0) {
            cpu_src.push_back(src[i]);
            cpu_dst.push_back(dst[i]);
            cpu_weight.push_back(weight[i] + 100);
        }
    }
    add_reference(reference, cpu_src, cpu_dst, cpu_weight);
    UpdateBatchResult cpu_repeat = cpu.insert_edge_batch(
        cpu_src.data(), cpu_dst.data(), cpu_weight.data(), cpu_src.size());
    if (cpu_repeat.inserted != 0 || cpu_repeat.updated != cpu_src.size()) {
        std::cerr << "CPU repeat accounting mismatch\n";
        return 6;
    }

    // Exercise duplicate CPU deletion after migration, then reinsert.
    std::vector<uint_t> cpu_remove_src = {0, 0};
    std::vector<uint_t> cpu_remove_dst = {2, 2};
    cpu.remove_edge_batch(cpu_remove_src.data(), cpu_remove_dst.data(),
                          cpu_remove_src.size());
    remove_reference(reference, cpu_remove_src, cpu_remove_dst);
    std::vector<uint32_t> cpu_reinsert_weight = {55};
    cpu.insert_edge_batch(cpu_remove_src.data(), cpu_remove_dst.data(),
                          cpu_reinsert_weight.data(), 1);
    reference[{0, 2}] = 55;

    auto actual = snapshot_mixed(cpu, gpu);
    if (actual != reference) {
        std::cerr << "reference mismatch expected=" << reference.size()
                  << " actual=" << actual.size() << "\n";
        return 7;
    }
    verify_degrees(cpu, gpu, reference);
    verify_forced_merge();
    verify_forced_cpu_merge();
    verify_medium_fast_path();

    std::vector<uint32_t> remaining_hot;
    for (uint32_t bid : all_blocks)
        if (gpu.is_hot(bid)) remaining_hot.push_back(bid);
    gpu.begin_block_migration(cpu, remaining_hot, {}, migration_stream, true);
    if (snapshot_mixed(cpu, gpu) != reference) return 30;
    for (uint32_t bid : remaining_hot)
        if (!gpu.is_hot(bid)) return 31;
    gpu.finish_block_migration(cpu);
    if (snapshot_mixed(cpu, gpu) != reference) return 32;
    verify_degrees(cpu, gpu, reference);
    for (uint32_t bid : all_blocks)
        if (gpu.is_hot(bid)) return 33;
    gpu.begin_block_migration(cpu, {}, all_blocks, migration_stream, true);
    if (snapshot_mixed(cpu, gpu) != reference) return 34;
    for (uint32_t bid : all_blocks)
        if (gpu.is_hot(bid)) return 35;
    gpu.finish_block_migration(cpu);
    if (snapshot_mixed(cpu, gpu) != reference) return 36;
    verify_degrees(cpu, gpu, reference);
    for (uint32_t bid : all_blocks)
        if (!gpu.is_hot(bid)) return 37;
    const std::vector<uint32_t> migrated_weights(src.size(), 207u);
    CUDA_CHECK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, dst.data(), dst.size() * sizeof(uint_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, migrated_weights.data(),
                          migrated_weights.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    gpu.insert_edge_batch_gpu(d_src, d_dst, d_weight, src.size());
    add_reference(reference, src, dst, migrated_weights);
    if (snapshot_mixed(cpu, gpu) != reference) return 38;
    verify_degrees(cpu, gpu, reference);
    std::cout << "bidirectional multi-block migration reference passed\n";

    std::cout << "strict update verification passed"
              << " first_inserted=" << first.inserted
              << " first_updated=" << first.updated
              << " edges=" << actual.size() << "\n";

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_weight);
    cudaFree(d_remove_src);
    cudaFree(d_remove_dst);
    cudaStreamDestroy(migration_stream);
    return 0;
}
