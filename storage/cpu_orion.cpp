#include "cpu_orion.hpp"
#include "../shared/globals.hpp"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <tuple>
#include <chrono>
#include <cstdlib>
#include <sys/mman.h>
#include <unistd.h>
#include <omp.h>
#ifdef _OPENMP
#include <parallel/algorithm>
#endif

static inline double elapsed_ms(std::chrono::high_resolution_clock::time_point start) {
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

namespace {
constexpr uint64_t kBufferDensityNum = 3;
constexpr uint64_t kBufferDensityDen = 4;

uint64_t usable_hash_slots(uint64_t capacity) {
    return std::max<uint64_t>(1, capacity * kBufferDensityNum /
                                    kBufferDensityDen);
}

uint64_t base_capacity_for_used(uint64_t used) {
    uint64_t capacity = 1;
    used = std::max<uint64_t>(1, used);
    while (capacity < used) capacity <<= 1;
    return capacity;
}

uint64_t floor_power_of_two(uint64_t value) {
    uint64_t result = 1;
    while (result <= value / 2) result <<= 1;
    return result;
}

uint64_t cache_aware_cpu_hash_capacity(uint64_t requested,
                                       bool store_weights) {
    if (const char* env = std::getenv("ORION_CPU_HASH_BUFFER_SLOTS"))
        return std::max<uint64_t>(16, floor_power_of_two(
            std::max<uint64_t>(16, std::strtoull(env, nullptr, 10))));
    // Zero requests cache-aware sizing; every explicit capacity remains exact.
    if (requested != 0) return std::max<uint64_t>(4, requested);
    long l2_bytes = 0;
#ifdef _SC_LEVEL2_CACHE_SIZE
    l2_bytes = sysconf(_SC_LEVEL2_CACHE_SIZE);
#endif
    if (l2_bytes <= 0) l2_bytes = 1024 * 1024;
    const uint64_t bytes_per_slot = sizeof(hash_slot_t) + sizeof(uint32_t) +
        (store_weights ? sizeof(uint32_t) : 0);
    // Bound aggregate memory when many Blocks are active while keeping each
    // fixed Buffer small enough for cache-friendly probing.
    const uint64_t target_bytes = std::max<uint64_t>(64 * 1024, l2_bytes / 8);
    return std::max<uint64_t>(4096,
        floor_power_of_two(target_bytes / bytes_per_slot));
}
}  // namespace

// ---------------------------------------------------------
// 构造/析构
// ---------------------------------------------------------
orion::orion()
    : n(0), hash_buffer_size(256), initial_block_capacity(1024),
      store_weights(true) {}

orion::orion(uint_t num_vertices, uint64_t init_block_cap,
             uint64_t hash_buf_size, bool store_edge_weights)
    : n(num_vertices),
      hash_buffer_size(cache_aware_cpu_hash_capacity(
          hash_buf_size, store_edge_weights)),
      initial_block_capacity(init_block_cap),
      store_weights(store_edge_weights)
{
    nodes.resize(n);
    for (uint_t i = 0; i < n; ++i) {
        nodes[i].blockID = 0;
        nodes[i].offset_this = 0;
        nodes[i].degree.store(0);
        nodes[i].delta_degree.store(0);
        nodes[i].value = 0;
    }
}

orion::~orion() {
    for (auto* b : blocks) {
        if (!b) continue;
        free_block_storage(b);
        for (auto* h : b->buffers) free_hash_buffer(h);
        delete b;
    }
    blocks.clear();
    if (update_arena) {
        global_cpu_pool().deallocate(update_arena);
        update_arena = nullptr;
    }
}

// ---------------------------------------------------------
// 内存分配辅助
// ---------------------------------------------------------
void orion::init_hash_slots(hash_slot_t* slots, uint64_t cap) {
    if (!slots || cap == 0) return;
    #pragma omp parallel for schedule(static)
    for (uint64_t i = 0; i < cap; ++i) {
        slots[i].dest.store(EMPTY_KEY, std::memory_order_relaxed);
        slots[i].src = 0;
    }
}

void orion::reserve_update_arena(uint64_t preferred_slots) {
    if (update_arena || preferred_slots == 0) return;
    if (const char* disabled = std::getenv("ORION_DISABLE_UPDATE_ARENA")) {
        if (std::strcmp(disabled, "0") != 0) {
            std::cout << "[CPU update arena] disabled for query-only run\n";
            return;
        }
    }
    if (const char* env = std::getenv("ORION_CPU_UPDATE_ARENA_SLOTS")) {
        uint64_t requested = std::strtoull(env, nullptr, 10);
        if (requested > 0) preferred_slots = requested;
    }
    update_arena = static_cast<hash_slot_t*>(
        global_cpu_pool().allocate(preferred_slots * sizeof(hash_slot_t)));
    update_arena_cap = preferred_slots;
    update_arena_used = 0;
    init_hash_slots(update_arena, update_arena_cap);
    std::cout << "[CPU update arena] reserved and initialized "
              << (update_arena_cap * sizeof(hash_slot_t)) / (1024.0 * 1024.0)
              << " MB (" << update_arena_cap << " slots)\n";
}

hash_slot_t* orion::acquire_update_slice(uint64_t cap, bool* needs_init) {
    if (needs_init) *needs_init = false;
    auto it = update_free_slices.find(cap);
    if (it != update_free_slices.end() && !it->second.empty()) {
        hash_slot_t* p = it->second.back();
        it->second.pop_back();
        if (needs_init) *needs_init = true;
        return p;
    }
    if (update_arena && update_arena_used + cap <= update_arena_cap) {
        hash_slot_t* p = update_arena + update_arena_used;
        update_arena_used += cap;
        return p;
    }
    hash_slot_t* p = static_cast<hash_slot_t*>(
        global_cpu_pool().allocate(cap * sizeof(hash_slot_t)));
    if (needs_init) *needs_init = true;
    return p;
}

void orion::release_update_slice(hash_slot_t* slots, uint64_t cap) {
    if (!slots || cap == 0) return;
    update_free_slices[cap].push_back(slots);
}

hash_t* orion::allocate_hash_buffer(uint64_t cap) {
    hash_t* h = new hash_t();
    h->capacity = cap;
    h->count.store(0);
    h->dense_sorted.store(true, std::memory_order_relaxed);
    h->dense_sorted_count.store(0, std::memory_order_relaxed);
    bool needs_init = false;
    h->slots = acquire_update_slice(cap, &needs_init);
    h->weights = store_weights
        ? static_cast<uint32_t*>(
              global_cpu_pool().allocate(cap * sizeof(uint32_t)))
        : nullptr;
    h->dense_indices = static_cast<uint32_t*>(
        global_cpu_pool().allocate(cap * sizeof(uint32_t)));
    h->owns_slots = false;
    if (needs_init) init_hash_slots(h->slots, cap);
    return h;
}

void orion::free_hash_buffer(hash_t* h) {
    if (!h) return;
    if (h->weights) global_cpu_pool().deallocate(h->weights);
    if (h->dense_indices) global_cpu_pool().deallocate(h->dense_indices);
    if (h->slots) {
        if (h->owns_slots) {
            global_cpu_pool().deallocate(h->slots);
        } else {
            release_update_slice(h->slots, h->capacity);
        }
    }
    delete h;
}

void orion::allocate_block_storage(block_t* b, uint64_t cap) {
    cap = base_capacity_for_used(cap);
    b->capacity = cap;
    b->dests = static_cast<uint_t*>(
        global_cpu_pool().allocate_base(cap * sizeof(uint_t)));
    b->weights = store_weights
        ? static_cast<uint32_t*>(
              global_cpu_pool().allocate_base(cap * sizeof(uint32_t)))
        : nullptr;
}

void orion::free_block_storage(block_t* b) {
    if (b->dests)   global_cpu_pool().deallocate_base(b->dests);
    if (b->weights) global_cpu_pool().deallocate_base(b->weights);
    b->dests = nullptr;
    b->weights = nullptr;
}

// ---------------------------------------------------------
// 基本查询接口
// ---------------------------------------------------------
uint_t orion::get_vertex_num() { return n; }

uint64_t orion::get_edge_num() {
    uint64_t total = 0;
    #pragma omp parallel for reduction(+:total)
    for (int64_t i = 0; i < (int64_t)n; ++i)
        total += nodes[i].degree.load();
    return total;
}

uint_t orion::get_node_degree(uint_t v) {
    if (v >= n) return 0;
    return nodes[v].degree.load();
}

void orion::print_graph() {
    std::cout << "===== Orion Graph =====\n";
    std::cout << "Vertices: " << n << "  Edges: " << get_edge_num() << "\n";
    for (uint_t v = 0; v < n; ++v) {
        std::cout << "V " << v << " (deg=" << nodes[v].degree.load()
                  << ", block=" << nodes[v].blockID
                  << ", [" << nodes[v].offset_this
                  << "," << base_end(v) << ")): ";
        auto& vnode = nodes[v];
        block_t* b  = blocks[vnode.blockID];
        for (uint64_t i = vnode.offset_this; i < base_end(v); ++i) {
            if (b->dests[i] == SENTINEL) continue;
            if (b->dests[i] == TOMBSTONE) continue;
            std::cout << "(" << b->dests[i] << ","
                      << (b->weights ? b->weights[i] : 1u) << ") ";
        }
        for (auto* h : b->buffers) {
            for (uint64_t i = 0; i < h->capacity; ++i) {
                uint_t d = h->slots[i].dest.load();
                if (d == EMPTY_KEY || d == TOMBSTONE) continue;
                if (h->slots[i].src == v)
                    std::cout << "[" << d << ","
                              << (h->weights ? h->weights[i] : 1u) << "] ";
            }
        }
        std::cout << "\n";
    }
}

uint64_t orion::print_graph_size() {
    uint64_t sz = 0;
    sz += sizeof(orion);
    sz += nodes.size() * sizeof(vertex_t);
    for (auto* b : blocks) {
        sz += sizeof(block_t);
        sz += b->capacity *
              (sizeof(uint_t) + (b->weights ? sizeof(uint32_t) : 0));
        for (auto* h : b->buffers) {
            sz += sizeof(hash_t);
            sz += h->capacity *
                  (sizeof(hash_slot_t) + sizeof(uint32_t) +
                   (h->weights ? sizeof(uint32_t) : 0));
        }
    }
    std::cout << "Orion total size: " << sz << " bytes\n";
    return sz;
}

// ---------------------------------------------------------
// Hash 操作
// ---------------------------------------------------------
static inline uint64_t hash_key(uint_t src, uint_t dest, uint64_t cap) {
    uint64_t h = (uint64_t)src * 2654435761ULL ^ (uint64_t)dest * 40503ULL;
    return h & (cap - 1);
}

bool orion::insert_into_hash(block_t* b, hash_t* target, uint_t src, uint_t dest,
                             uint32_t weight, bool* inserted_new,
                             bool base_membership_checked) {
    if (inserted_new) *inserted_new = false;
    if (!b || !target || target->capacity == 0) return false;

#ifndef ORION_GPU_FAST_APPEND
    auto update_hash = [&](hash_t* h) -> bool {
        if (!h || h->capacity == 0) return false;
        uint64_t cap = h->capacity;
        uint64_t pos = hash_key(src, dest, cap);
        for (uint64_t i = 0; i < cap; ++i) {
            uint64_t idx = (pos + i) & (cap - 1);
            uint_t cur = h->slots[idx].dest.load(std::memory_order_acquire);
            if (cur == EMPTY_KEY) break;
            if (cur == RESERVED_KEY) continue;
            if (cur == dest && h->slots[idx].src == src) {
                if (h->weights) h->weights[idx] = weight;
                return true;
            }
        }
        return false;
    };

    if (!base_membership_checked) {
        vertex_t& vnode = nodes[src];
        const uint64_t end_offset = base_end(src);
        if (b->base_sorted) {
            uint_t* begin = b->dests + vnode.offset_this + 1;
            uint_t* end = b->dests + end_offset;
            uint_t* found = std::lower_bound(begin, end, dest);
            if (found != end && *found == dest) {
                if (b->weights) b->weights[found - b->dests] = weight;
                return true;
            }
        } else {
            for (uint64_t i = vnode.offset_this + 1;
                 i < end_offset; ++i) {
                if (b->dests[i] == dest) {
                    if (b->weights) b->weights[i] = weight;
                    return true;
                }
            }
        }
    }

    for (auto* h : b->buffers) {
        if (!h || h == target) continue;
        if (update_hash(h)) return true;
    }

    if (update_hash(target)) return true;
#endif

    uint64_t cap = target->capacity;
    uint64_t pos = hash_key(src, dest, cap);
    for (uint64_t i = 0; i < cap; ++i) {
        uint64_t idx = (pos + i) & (cap - 1);
        uint_t cur = target->slots[idx].dest.load(std::memory_order_acquire);

        if (cur == RESERVED_KEY) continue;

#ifndef ORION_GPU_FAST_APPEND
        if (cur == dest && target->slots[idx].src == src) {
            if (target->weights) target->weights[idx] = weight;
            return true;
        }
#endif

        if (cur == EMPTY_KEY) {
            uint_t expected = cur;
            if (target->slots[idx].dest.compare_exchange_strong(
                    expected, RESERVED_KEY,
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                target->slots[idx].src = src;
                if (target->weights) target->weights[idx] = weight;
                target->slots[idx].dest.store(dest, std::memory_order_release);
                target->dense_sorted.store(false, std::memory_order_release);
                uint64_t dense_pos =
                    target->count.fetch_add(1, std::memory_order_acq_rel);
                target->dense_indices[dense_pos] = static_cast<uint32_t>(idx);
                if (inserted_new) *inserted_new = true;
                return true;
            }

#ifndef ORION_GPU_FAST_APPEND
            uint_t newcur = target->slots[idx].dest.load(std::memory_order_acquire);
            if (newcur == dest && target->slots[idx].src == src) {
                if (target->weights) target->weights[idx] = weight;
                return true;
            }
#endif
        }
    }

    return false;
}

bool orion::remove_from_hash(block_t* b, uint_t src, uint_t dest) {
    for (auto* h : b->buffers) {
        if (!h || h->capacity == 0) continue;
        uint64_t cap = h->capacity;
        uint64_t pos = hash_key(src, dest, cap);
        for (uint64_t i = 0; i < cap; ++i) {
            uint64_t idx = (pos + i) & (cap - 1);
            uint_t cur = h->slots[idx].dest.load();
            if (cur == EMPTY_KEY) break;
            if (cur == dest && h->slots[idx].src == src) {
                uint_t expected = dest;
                if (h->slots[idx].dest.compare_exchange_strong(expected, TOMBSTONE))
                    return true;
            }
        }
    }
    return false;
}

bool orion::remove_from_dests(block_t* b, uint_t src, vertex_t& vnode,
                              uint_t dest) {
    const uint64_t end = base_end(src);
    for (uint64_t i = vnode.offset_this; i < end; ++i) {
        if (b->dests[i] == dest) {
            uint_t expected = dest;
            if (__atomic_compare_exchange_n(
                    &b->dests[i], &expected, TOMBSTONE, false,
                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------
// 顶点-block 分配
// ---------------------------------------------------------
void orion::assign_vertex_to_block(uint_t v, uint32_t blockID) {
    nodes[v].blockID = blockID;
}

void orion::build_from_edges(uint_t* src, uint_t* dest, uint32_t* weight,
                             uint64_t num_edges, bool input_sorted) {
    // 拷贝调用方传入的边数据。这里只是借用裸指针读数据——它们可能指向栈数组、
    // 全局数组或 vector::data()，所有权在调用方手里，本函数不能也不应释放它们。
    auto stage_start = std::chrono::high_resolution_clock::now();
    std::vector<edge_tuple> edges_v(num_edges);
    #pragma omp parallel for
    for (int64_t e = 0; e < (int64_t)num_edges; ++e) {
        uint32_t w = weight ? weight[e] : 1u;
        edges_v[(size_t)e] = edge_tuple(src[e], dest[e], w);
    }
    std::cout << "[CPU Orion build] materialize edge tuples done in "
              << elapsed_ms(stage_start) << " ms\n";

    build_blocks_from_edge_tuples(edges_v, num_edges, input_sorted);
}

void orion::build_from_edges(std::vector<uint_t>& src, std::vector<uint_t>& dest,
                             std::vector<uint32_t>* weight, uint64_t num_edges,
                             bool input_sorted) {
    // 调用方按引用让出 src/dest/weight 的所有权：拷贝进 edges_v 后立即用 vector
    // 自身的 swap-to-empty 释放底层堆内存，避免 caller 数组 + edges_v + block
    // 存储三份图数据同时驻留，将 CPU 端峰值内存控制在约两倍图数据大小。
    auto stage_start = std::chrono::high_resolution_clock::now();
    std::vector<edge_tuple> edges_v(num_edges);
    #pragma omp parallel for
    for (int64_t e = 0; e < (int64_t)num_edges; ++e) {
        uint32_t w = weight ? (*weight)[(size_t)e] : 1u;
        edges_v[(size_t)e] = edge_tuple(src[(size_t)e], dest[(size_t)e], w);
    }
    std::vector<uint_t>().swap(src);
    std::vector<uint_t>().swap(dest);
    if (weight) std::vector<uint32_t>().swap(*weight);
    std::cout << "[CPU Orion build] materialize edge tuples done in "
              << elapsed_ms(stage_start) << " ms\n";

    build_blocks_from_edge_tuples(edges_v, num_edges, input_sorted);
}

void orion::build_from_sorted_edges(const Edge* edges, uint64_t num_edges) {
    auto stage_start = std::chrono::high_resolution_clock::now();
    std::cout << "[CPU Orion build] scan sorted edge ranges...\n";

    std::vector<uint64_t> raw_begin((size_t)n + 1, num_edges);
    std::vector<uint64_t> deg_count(n, 0);

    uint_t current_src = 0;
    uint64_t unique_edges = 0;
    uint64_t read = 0;
    while (read < num_edges) {
        uint_t src = (uint_t)edges[read].source;
        while (current_src <= src && current_src < n) {
            raw_begin[(size_t)current_src] = read;
            ++current_src;
        }

        uint64_t vertex_unique = 0;
        uint64_t next = read;
        uint64_t last_dst = UINT64_MAX;
        while (next < num_edges && (uint_t)edges[next].source == src) {
            uint64_t dst = edges[next].end;
            if (vertex_unique == 0 || dst != last_dst) {
                ++vertex_unique;
                last_dst = dst;
            }
            ++next;
        }
        if (src < n) deg_count[(size_t)src] = vertex_unique;
        unique_edges += vertex_unique;
        read = next;
    }
    while (current_src <= n) {
        raw_begin[(size_t)current_src] = num_edges;
        ++current_src;
    }

    std::cout << "[CPU Orion build] scan done in " << elapsed_ms(stage_start)
              << " ms, unique edges=" << unique_edges << "\n";

    stage_start = std::chrono::high_resolution_clock::now();
    std::cout << "[CPU Orion build] allocate/layout blocks...\n";
    const uint32_t num_blocks = orion_block_count(n);
    const uint64_t vertices_per_block =
        orion_vertices_per_block(n, num_blocks);

    blocks.clear();
    blocks.resize(num_blocks);
    for (uint32_t i = 0; i < num_blocks; ++i) {
        blocks[i] = new block_t();
    }

    #pragma omp parallel for
    for (int64_t v = 0; v < (int64_t)n; ++v) {
        nodes[(size_t)v].blockID = std::min<uint32_t>((uint32_t)((uint64_t)v / vertices_per_block),
                                                      num_blocks - 1);
    }

    std::vector<uint64_t> block_cap(num_blocks, 0);
    std::vector<uint64_t> v_offset(n, 0);
    for (uint_t v = 0; v < n; ++v) {
        uint32_t bid = nodes[(size_t)v].blockID;
        v_offset[(size_t)v] = block_cap[bid];
        block_cap[bid] += 1 + deg_count[(size_t)v];
    }

    std::cout << "[CPU Orion build] allocation/layout done in "
              << elapsed_ms(stage_start) << " ms\n";

    stage_start = std::chrono::high_resolution_clock::now();
    std::cout << "[CPU Orion build] fill adjacency from sorted ranges...\n";
    // Fill a bounded block window and discard input pages once copied. This
    // keeps peak RSS near max(input, Orion storage), rather than their sum.
    constexpr uint32_t kBlockWindow = 64;
    const long page_size = sysconf(_SC_PAGESIZE);
    for (uint32_t block_first = 0; block_first < num_blocks;
         block_first += kBlockWindow) {
        const uint32_t block_last = std::min<uint32_t>(
            num_blocks, block_first + kBlockWindow);
        const uint64_t vertex_first =
            std::min<uint64_t>(n, (uint64_t)block_first * vertices_per_block);
        const uint64_t vertex_last =
            std::min<uint64_t>(n, (uint64_t)block_last * vertices_per_block);

        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t bid_i = block_first; bid_i < block_last; ++bid_i) {
            uint32_t bid = (uint32_t)bid_i;
            uint64_t cap = base_capacity_for_used(block_cap[bid]);
            allocate_block_storage(blocks[bid], cap);
            blocks[bid]->used = block_cap[bid];
            blocks[bid]->buffers.reserve(1);
        }

        #pragma omp parallel for schedule(dynamic, 64)
        for (int64_t v_i = (int64_t)vertex_first;
             v_i < (int64_t)vertex_last; ++v_i) {
            uint_t v = (uint_t)v_i;
            uint32_t bid = nodes[(size_t)v].blockID;
            uint64_t off = v_offset[(size_t)v];
            uint64_t degree = deg_count[(size_t)v];
            nodes[(size_t)v].offset_this = off;
        nodes[(size_t)v].degree.store((uint_t)degree);
            blocks[bid]->dests[off] = SENTINEL;
            if (blocks[bid]->weights) blocks[bid]->weights[off] = v;

            uint64_t out = off + 1;
            uint64_t begin = raw_begin[(size_t)v];
            uint64_t end = raw_begin[(size_t)v + 1];
            uint64_t last_dst = UINT64_MAX;
            bool have = false;
            for (uint64_t e = begin; e < end; ++e) {
                uint64_t dst = edges[e].end;
                if (!have || dst != last_dst) {
                    blocks[bid]->dests[out] = (uint_t)dst;
                    if (blocks[bid]->weights) blocks[bid]->weights[out] = 1u;
                    ++out;
                    last_dst = dst;
                    have = true;
                }
            }
        }

        if (page_size > 0 && vertex_last < n) {
            uintptr_t first_addr = reinterpret_cast<uintptr_t>(
                edges + raw_begin[(size_t)vertex_first]);
            uintptr_t last_addr = reinterpret_cast<uintptr_t>(
                edges + raw_begin[(size_t)vertex_last]);
            uintptr_t aligned_first =
                (first_addr + (uintptr_t)page_size - 1) &
                ~((uintptr_t)page_size - 1);
            uintptr_t aligned_last = last_addr & ~((uintptr_t)page_size - 1);
            if (aligned_last > aligned_first)
                madvise(reinterpret_cast<void*>(aligned_first),
                        aligned_last - aligned_first, MADV_DONTNEED);
        }
    }
    std::cout << "[CPU Orion build] fill done in " << elapsed_ms(stage_start) << " ms\n";

    reserve_update_arena(std::max<uint64_t>(1ull << 20, unique_edges / 4));
}

// ---------------------------------------------------------
// 排序/去重，并按 block 布局填充边数据
// ---------------------------------------------------------
void orion::build_blocks_from_edge_tuples(std::vector<edge_tuple>& edges_v, uint64_t num_edges,
                                          bool input_sorted) {
    auto cmp = [](const edge_tuple& a, const edge_tuple& b) {
        if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
        return std::get<1>(a) < std::get<1>(b);
    };
    auto stage_start = std::chrono::high_resolution_clock::now();
    if (input_sorted) {
        std::cout << "[CPU Orion build] input already sorted; skip sort for "
                  << edges_v.size() << " edges\n";
    } else {
        std::cout << "[CPU Orion build] sort " << edges_v.size() << " edges...\n";

        // Step 2: sort — parallel when OpenMP is available
#ifdef _OPENMP
        __gnu_parallel::sort(edges_v.begin(), edges_v.end(), cmp);
#else
        std::sort(edges_v.begin(), edges_v.end(), cmp);
#endif
        std::cout << "[CPU Orion build] sort done in " << elapsed_ms(stage_start) << " ms\n";
    }

    // Step 3: dedup in-place — avoids a full second copy (~N×12 bytes saved)
    stage_start = std::chrono::high_resolution_clock::now();
    std::cout << "[CPU Orion build] dedup...\n";
    std::vector<uint64_t> deg_count(n, 0);
    uint64_t write = 0;
    for (uint64_t read = 0; read < (uint64_t)edges_v.size(); ++read) {
        uint_t src = std::get<0>(edges_v[read]);
        if (write == 0 ||
            src != std::get<0>(edges_v[write - 1]) ||
            std::get<1>(edges_v[read]) != std::get<1>(edges_v[write - 1])) {
            if (read != write) edges_v[write] = edges_v[read];
            deg_count[(size_t)src]++;
            write++;
        } else {
            edges_v[write - 1] = edges_v[read];
        }
    }
    edges_v.resize(write);
    edges_v.shrink_to_fit();  // free excess capacity (≈50% for undirected input)

    num_edges = write;
    std::cout << "[CPU Orion build] dedup done in " << elapsed_ms(stage_start)
              << " ms, unique edges=" << num_edges << "\n";

    stage_start = std::chrono::high_resolution_clock::now();
    std::cout << "[CPU Orion build] allocate/layout blocks...\n";
    const uint32_t num_blocks = orion_block_count(n);
    const uint64_t vertices_per_block =
        orion_vertices_per_block(n, num_blocks);

    blocks.clear();
    blocks.resize(num_blocks);
    for (uint32_t i = 0; i < num_blocks; ++i) {
        blocks[i] = new block_t();
    }

    // 分配顶点
    #pragma omp parallel for
    for (int64_t v = 0; v < (int64_t)n; ++v) {
        nodes[v].blockID = std::min<uint32_t>((uint32_t)(v / vertices_per_block), num_blocks - 1);
    }

    std::vector<uint64_t> block_cap(num_blocks, 0);
    std::vector<uint64_t> v_offset(n, 0);
    std::vector<uint64_t> edge_begin((size_t)n + 1, 0);
    uint64_t edge_cursor = 0;
    for (uint_t v = 0; v < n; ++v) {
        uint32_t bid = nodes[v].blockID;
        v_offset[v] = block_cap[bid];
        edge_begin[(size_t)v] = edge_cursor;
        edge_cursor += deg_count[(size_t)v];
        block_cap[bid] += 1 + deg_count[(size_t)v];
    }
    edge_begin[(size_t)n] = edge_cursor;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t bid_i = 0; bid_i < (int64_t)num_blocks; ++bid_i) {
        uint32_t bid = (uint32_t)bid_i;
        uint64_t need = std::max<uint64_t>(block_cap[bid], 1);
        uint64_t cap = base_capacity_for_used(need);
        allocate_block_storage(blocks[bid], cap);
        blocks[bid]->used = block_cap[bid];
        // Allocate update buffers lazily.  Preallocating one tiny buffer per
        // block makes large streaming batches fragment into many full-buffer
        // merges before the update path has seen the batch's true size.
        blocks[bid]->buffers.reserve(1);
    }
    std::cout << "[CPU Orion build] allocation/layout done in "
              << elapsed_ms(stage_start) << " ms\n";

    // 哨兵
    stage_start = std::chrono::high_resolution_clock::now();
    std::cout << "[CPU Orion build] fill adjacency...\n";
    #pragma omp parallel for
    for (int64_t v = 0; v < (int64_t)n; ++v) {
        uint32_t bid = nodes[v].blockID;
        uint64_t off = v_offset[v];
        uint64_t degree = deg_count[(size_t)v];
        nodes[v].offset_this = off;
        nodes[v].degree.store((uint_t)degree);
        blocks[bid]->dests[off]   = SENTINEL;
        if (blocks[bid]->weights) blocks[bid]->weights[off] = v;
    }

    // 边已按 source 排序，edge_begin[src] 给出该顶点的连续边段起点；
    // 因此每条边的局部偏移可以直接由 e - edge_begin[src] 得到，无需原子计数器。
    #pragma omp parallel for
    for (int64_t e = 0; e < (int64_t)num_edges; ++e) {
        const auto& edge = edges_v[(size_t)e];
        uint_t u = std::get<0>(edge);
        uint_t w = std::get<1>(edge);
        uint32_t wt = std::get<2>(edge);
        uint32_t bid = nodes[u].blockID;
        uint64_t local = (uint64_t)e - edge_begin[(size_t)u];
        uint64_t off = nodes[u].offset_this + 1 + local;
        blocks[bid]->dests[off]   = w;
        if (blocks[bid]->weights) blocks[bid]->weights[off] = wt;
    }
    std::cout << "[CPU Orion build] fill done in " << elapsed_ms(stage_start) << " ms\n";

    reserve_update_arena(std::max<uint64_t>(1ull << 20, num_edges / 4));
}

// ---------------------------------------------------------
// 互斥获取目标 buffer
// ---------------------------------------------------------
hash_t* orion::acquire_target_buffer(block_t* b) {
    std::lock_guard<std::mutex> lk(b->mtx);

    if (b->buffers.empty()) {
        b->buffers.push_back(allocate_hash_buffer(hash_buffer_size));
    }

    hash_t* target = b->buffers.back();
    for (hash_t* candidate : b->buffers) {
        if (candidate && candidate->count.load(std::memory_order_acquire) <
                usable_hash_slots(candidate->capacity)) {
            target = candidate;
            break;
        }
    }
    if (target->count.load(std::memory_order_acquire) == 0 &&
        target->capacity != hash_buffer_size) {
        // If this is a leftover empty buffer from an earlier, smaller batch,
        // replace it with the currently tuned capacity instead of filling a
        // small table and immediately forcing a merge/retry cycle.
        b->buffers.pop_back();
        free_hash_buffer(target);
        b->buffers.push_back(allocate_hash_buffer(hash_buffer_size));
        target = b->buffers.back();
    }

    return target;
}

// ---------------------------------------------------------
// 单边插入/删除
// ---------------------------------------------------------
void orion::insert_edge(uint_t src, uint_t dest, uint32_t weight) {
    if (src >= n) return;

    vertex_t& vnode = nodes[src];
    block_t* b = blocks[vnode.blockID];
    if (!b) return;

    while (true) {
        hash_t* target = acquire_target_buffer(b);
        uint64_t before = target->count.load(std::memory_order_acquire);

        if (insert_into_hash(b, target, src, dest, weight)) {
            if (target->count.load(std::memory_order_acquire) > before) {
                vnode.degree.fetch_add(1, std::memory_order_relaxed);
                vnode.delta_degree.fetch_add(1, std::memory_order_relaxed);
            }

            if (target->count.load(std::memory_order_acquire) >=
                usable_hash_slots(target->capacity)) {
                b->need_merge.store(true, std::memory_order_relaxed);
            }

            if (b->need_merge.load(std::memory_order_relaxed)) {
                merge_buffer_to_dests(vnode.blockID, b);
            }
            return;
        }
    }
}

void orion::remove_edge(uint_t src, uint_t dest) {
    if (src >= n) return;
    vertex_t& vnode = nodes[src];
    block_t* b = blocks[vnode.blockID];

    if (remove_from_hash(b, src, dest)) {
        vnode.degree.fetch_sub(1);
        vnode.delta_degree.fetch_sub(1);
        return;
    }
    if (remove_from_dests(b, src, vnode, dest)) {
        // A tombstone in the base range invalidates binary search until the
        // next sorted compaction removes it.
        b->base_sorted = false;
        vnode.degree.fetch_sub(1);
        return;
    }
}

// ---------------------------------------------------------
// 批量操作 - OpenMP
// ---------------------------------------------------------
void orion::prepare_update_buffers_for_counts(
    const std::vector<uint32_t>& block_counts)
{
    for (uint32_t bid = 0;
         bid < blocks.size() && bid < block_counts.size(); ++bid) {
        const uint64_t count = block_counts[bid];
        block_t* b = blocks[bid];
        if (!count || !b) continue;
        const uint64_t desired = hash_buffer_size;
        if (count > desired) continue;
        std::lock_guard<std::mutex> lk(b->mtx);
        if (b->buffers.empty()) {
            b->buffers.push_back(allocate_hash_buffer(desired));
            continue;
        }
        hash_t* target = b->buffers.back();
        const uint64_t used = target->count.load(std::memory_order_acquire);
        if (used == 0 &&
            target->capacity != desired) {
            b->buffers.pop_back();
            free_hash_buffer(target);
            b->buffers.push_back(allocate_hash_buffer(desired));
        } else if (b->buffers.size() == 1) {
            const uint64_t usable = usable_hash_slots(target->capacity);
            const uint64_t remaining = used < usable ? usable - used : 0;
            if (count > remaining &&
                count <= remaining + usable_hash_slots(desired)) {
                b->buffers.push_back(allocate_hash_buffer(desired));
            }
        }
    }
    prepared_update_buffers_ready = true;
}

UpdateBatchResult orion::bulk_merge_sorted_updates(
    uint32_t bid, const uint_t* src, const uint_t* dest,
    const uint32_t* weight, uint64_t begin, uint64_t end)
{
    UpdateBatchResult result;
    result.requested = end - begin;
    result.strategy = UpdateStrategy::SortMerge;
    block_t* b = bid < blocks.size() ? blocks[bid] : nullptr;
    if (!b) {
        result.rejected = end - begin;
        return result;
    }

    struct MergeEdge {
        uint_t src;
        uint_t dest;
        uint32_t weight;
        uint64_t sequence;
        bool incoming;
    };
    std::vector<MergeEdge> edges;
    edges.reserve(b->used + (end - begin));

    const uint64_t vertices_per_block = orion_vertices_per_block(
        n, static_cast<uint32_t>(blocks.size()));
    const uint64_t begin_v =
        std::min<uint64_t>(n, (uint64_t)bid * vertices_per_block);
    const uint64_t end_v =
        std::min<uint64_t>(n, begin_v + vertices_per_block);

    bool has_live_delta_pre = false;
    for (hash_t* h : b->buffers) {
        if (!h) continue;
        const uint64_t count = h->count.load(std::memory_order_acquire);
        for (uint64_t i = 0; i < count; ++i) {
            const uint32_t slot_idx = h->dense_indices[i];
            const uint_t d =
                h->slots[slot_idx].dest.load(std::memory_order_acquire);
            if (d != EMPTY_KEY && d != TOMBSTONE && d != RESERVED_KEY) {
                has_live_delta_pre = true;
                break;
            }
        }
        if (has_live_delta_pre) break;
    }

    const char* stream_env = std::getenv("ORION_CPU_STREAM_MERGE");
    const bool stream_merge =
        b->base_sorted && !has_live_delta_pre &&
        (!stream_env || std::strcmp(stream_env, "0") != 0);
    if (stream_merge) {
        const size_t vertex_count = (size_t)(end_v - begin_v);
        uint64_t live_base = 0;
        for (uint64_t v = begin_v; v < end_v; ++v) {
            live_base += nodes[(size_t)v].degree.load(
                std::memory_order_relaxed);
        }

        auto next_pow2 = [](uint64_t x) {
            uint64_t p = 1;
            while (p < x) p <<= 1;
            return p;
        };
        const uint64_t upper_used =
            vertex_count + live_base + (end - begin);
        const uint64_t new_capacity = std::max<uint64_t>(
            b->capacity, next_pow2(std::max<uint64_t>(1, upper_used)));
        uint_t* new_dests = static_cast<uint_t*>(
            global_cpu_pool().allocate_base(new_capacity * sizeof(uint_t)));
        uint32_t* new_weights = store_weights
            ? static_cast<uint32_t*>(
                  global_cpu_pool().allocate_base(new_capacity * sizeof(uint32_t)))
            : nullptr;

        uint64_t incoming = begin;
        uint64_t out = 0;
        for (uint64_t v64 = begin_v; v64 < end_v; ++v64) {
            const uint_t v = (uint_t)v64;
            vertex_t& vnode = nodes[(size_t)v];
            const uint64_t old_begin = vnode.offset_this + 1;
            const uint64_t old_end = base_end(v);
            uint64_t base_pos = old_begin;

            vnode.offset_this = out;
            new_dests[out] = SENTINEL;
            if (new_weights) new_weights[out] = v;
            ++out;
            const uint64_t edge_begin = out;

            while (incoming < end && src[incoming] < v) {
                ++result.rejected;
                ++incoming;
            }

            for (;;) {
                while (base_pos < old_end &&
                       (b->dests[base_pos] == TOMBSTONE ||
                        b->dests[base_pos] == SENTINEL)) {
                    ++base_pos;
                }
                const bool have_base = base_pos < old_end;
                const bool have_incoming =
                    incoming < end && src[incoming] == v;
                if (!have_base && !have_incoming) break;

                if (!have_incoming ||
                    (have_base &&
                     b->dests[base_pos] < dest[incoming])) {
                    new_dests[out] = b->dests[base_pos];
                    if (new_weights)
                        new_weights[out] =
                            b->weights ? b->weights[base_pos] : 1u;
                    ++out;
                    ++base_pos;
                    continue;
                }

                const uint_t incoming_dest = dest[incoming];
                uint64_t group_end = incoming + 1;
                while (group_end < end &&
                       src[group_end] == v &&
                       dest[group_end] == incoming_dest) {
                    ++group_end;
                }
                const uint64_t incoming_count = group_end - incoming;
                const uint32_t final_weight =
                    weight ? weight[group_end - 1] : 1u;

                if (have_base &&
                    b->dests[base_pos] == incoming_dest) {
                    result.updated += incoming_count;
                    ++base_pos;
                } else {
                    ++result.inserted;
                    result.updated += incoming_count - 1;
                }
                new_dests[out] = incoming_dest;
                if (new_weights) new_weights[out] = final_weight;
                ++out;
                incoming = group_end;
            }

            vnode.degree.store((uint_t)(out - edge_begin),
                               std::memory_order_relaxed);
            vnode.delta_degree.store(0, std::memory_order_relaxed);
        }
        result.rejected += end - incoming;
        const uint64_t used = out;
        free_block_storage(b);
        for (hash_t* h : b->buffers) free_hash_buffer(h);
        b->buffers.clear();
        b->dests = new_dests;
        b->weights = new_weights;
        b->capacity = new_capacity;
        b->used = used;
        b->base_sorted = true;
        b->need_merge.store(false, std::memory_order_relaxed);
        result.merges = 1;
        return result;
    }

    for (uint64_t v = begin_v; v < end_v; ++v) {
        const vertex_t& vnode = nodes[(size_t)v];
        for (uint64_t i = vnode.offset_this + 1;
             i < base_end((uint_t)v); ++i) {
            const uint_t d = b->dests[i];
            if (d != TOMBSTONE && d != SENTINEL)
                edges.push_back(
                    {(uint_t)v, d, b->weights ? b->weights[i] : 1u,
                     0, false});
        }
    }
    const size_t sorted_base_end = edges.size();
    bool has_live_delta = false;
    for (hash_t* h : b->buffers) {
        if (!h) continue;
        const uint64_t count = h->count.load(std::memory_order_acquire);
        for (uint64_t i = 0; i < count; ++i) {
            const uint32_t slot_idx = h->dense_indices[i];
            const uint_t d =
                h->slots[slot_idx].dest.load(std::memory_order_acquire);
            if (d == EMPTY_KEY || d == TOMBSTONE || d == RESERVED_KEY)
                continue;
            has_live_delta = true;
            edges.push_back({h->slots[slot_idx].src, d,
                             h->weights ? h->weights[slot_idx] : 1u,
                             0, false});
        }
    }
    for (uint64_t i = begin; i < end; ++i) {
        if (src[i] < begin_v || src[i] >= end_v) {
            ++result.rejected;
            continue;
        }
        edges.push_back({src[i], dest[i], weight ? weight[i] : 1u,
                         i - begin, true});
    }

    const auto edge_less = [](const MergeEdge& a, const MergeEdge& b) {
        if (a.src != b.src) return a.src < b.src;
        if (a.dest != b.dest) return a.dest < b.dest;
        if (a.incoming != b.incoming) return a.incoming < b.incoming;
        return a.sequence < b.sequence;
    };
    if (b->base_sorted && !has_live_delta) {
        std::inplace_merge(edges.begin(), edges.begin() + sorted_base_end,
                           edges.end(), edge_less);
    } else {
        std::sort(edges.begin(), edges.end(), edge_less);
    }

    std::vector<MergeEdge> unique_edges;
    unique_edges.reserve(edges.size());
    for (size_t first = 0; first < edges.size();) {
        size_t last = first + 1;
        while (last < edges.size() &&
               edges[last].src == edges[first].src &&
               edges[last].dest == edges[first].dest)
            ++last;

        bool existed = false;
        uint64_t incoming_count = 0;
        MergeEdge final_edge = edges[first];
        for (size_t i = first; i < last; ++i) {
            if (edges[i].incoming) {
                ++incoming_count;
                final_edge = edges[i];
            } else if (!existed) {
                existed = true;
                final_edge = edges[i];
            }
        }
        if (incoming_count > 0) {
            if (existed) {
                result.updated += incoming_count;
            } else {
                ++result.inserted;
                result.updated += incoming_count - 1;
            }
        }
        final_edge.incoming = false;
        unique_edges.push_back(final_edge);
        first = last;
    }

    const size_t vertex_count = (size_t)(end_v - begin_v);
    std::vector<uint64_t> degrees(vertex_count, 0);
    for (const MergeEdge& edge : unique_edges)
        ++degrees[(size_t)(edge.src - begin_v)];

    uint64_t used = vertex_count + unique_edges.size();
    auto next_pow2 = [](uint64_t x) {
        uint64_t p = 1;
        while (p < x) p <<= 1;
        return p;
    };
    const uint64_t new_capacity = std::max<uint64_t>(
        b->capacity, next_pow2(std::max<uint64_t>(1, used)));
    uint_t* new_dests = static_cast<uint_t*>(
        global_cpu_pool().allocate_base(new_capacity * sizeof(uint_t)));
    uint32_t* new_weights = store_weights
        ? static_cast<uint32_t*>(
              global_cpu_pool().allocate_base(new_capacity * sizeof(uint32_t)))
        : nullptr;

    uint64_t edge_pos = 0;
    uint64_t out = 0;
    for (size_t local_v = 0; local_v < vertex_count; ++local_v) {
        const uint_t v = (uint_t)(begin_v + local_v);
        vertex_t& vnode = nodes[(size_t)v];
        vnode.offset_this = out;
        new_dests[out] = SENTINEL;
        if (new_weights) new_weights[out] = v;
        ++out;
        while (edge_pos < unique_edges.size() &&
               unique_edges[edge_pos].src == v) {
            new_dests[out] = unique_edges[edge_pos].dest;
            if (new_weights)
                new_weights[out] = unique_edges[edge_pos].weight;
            ++out;
            ++edge_pos;
        }
        vnode.degree.store((uint_t)degrees[local_v],
                           std::memory_order_relaxed);
        vnode.delta_degree.store(0, std::memory_order_relaxed);
    }
    free_block_storage(b);
    for (hash_t* h : b->buffers) free_hash_buffer(h);
    b->buffers.clear();
    b->dests = new_dests;
    b->weights = new_weights;
    b->capacity = new_capacity;
    b->used = used;
    b->base_sorted = true;
    b->need_merge.store(false, std::memory_order_relaxed);
    result.merges = 1;
    return result;
}

UpdateBatchResult orion::insert_edge_batch(
    uint_t* src, uint_t* dest, uint32_t* weight, uint64_t batch_size,
    const std::vector<uint32_t>* block_counts_hint,
    const std::vector<uint64_t>* block_offsets_hint) {
    NvtxRange batch_range("CPU update/insert batch", 0xFF59A14Fu);
    UpdateBatchResult result;
    result.requested = batch_size;
#ifdef ORION_GPU_FAST_APPEND
    result.strategy = UpdateStrategy::FastAppend;
#else
    result.strategy = UpdateStrategy::DirectHash;
#endif
    auto batch_t0 = std::chrono::high_resolution_clock::now();
    auto ensure_t0 = batch_t0;
    const bool use_prepared_buffers = prepared_update_buffers_ready;
    prepared_update_buffers_ready = false;
    int update_threads = omp_get_max_threads();
    if (const char* env = std::getenv("ORION_CPU_UPDATE_THREADS")) {
        update_threads = std::max(
            1, std::min(update_threads, std::atoi(env)));
    }

    std::vector<uint32_t> local_block_counts;
    const std::vector<uint32_t>* block_counts_ptr = block_counts_hint;
    if (!block_counts_ptr) {
        local_block_counts.assign(blocks.size(), 0);
        for (uint64_t i = 0; i < batch_size; ++i) {
            uint_t s = src[i];
            if (s >= n) continue;
            uint32_t bid = nodes[s].blockID;
            if (bid < local_block_counts.size() && blocks[bid]) local_block_counts[bid]++;
        }
        block_counts_ptr = &local_block_counts;
    }

    std::vector<uint32_t> touched_blocks;
    touched_blocks.reserve(std::min<size_t>(blocks.size(), batch_size));
    for (uint32_t bid = 0; bid < (uint32_t)blocks.size(); ++bid) {
        uint32_t cnt = (bid < block_counts_ptr->size()) ? (*block_counts_ptr)[bid] : 0;
        if (!cnt) continue;
        block_t* b = blocks[bid];
        if (!b) continue;
        touched_blocks.push_back(bid);
        if (use_prepared_buffers) continue;

        const uint64_t desired = hash_buffer_size;
        if ((uint64_t)cnt > desired) continue;
        std::lock_guard<std::mutex> lk(b->mtx);
        if (b->buffers.empty()) {
            b->buffers.push_back(allocate_hash_buffer(desired));
        } else {
            hash_t* target = b->buffers.back();
            const uint64_t used = target->count.load(std::memory_order_acquire);
            if (used == 0 && target->capacity != desired) {
                b->buffers.pop_back();
                free_hash_buffer(target);
                b->buffers.push_back(allocate_hash_buffer(desired));
            } else if (b->buffers.size() == 1) {
                const uint64_t usable = usable_hash_slots(target->capacity);
                const uint64_t remaining = used < usable ? usable - used : 0;
                if ((uint64_t)cnt > remaining &&
                    (uint64_t)cnt <= remaining + usable_hash_slots(desired)) {
                    b->buffers.push_back(allocate_hash_buffer(desired));
                }
            }
        }
    }

    auto ensure_t1 = std::chrono::high_resolution_clock::now();
    double t_ensure = std::chrono::duration<double, std::milli>(ensure_t1 - ensure_t0).count();
    uint64_t retry_count = 0;
    uint64_t fallback_acquire_count = 0;
    uint64_t inserted_count = 0;
    uint64_t updated_count = 0;
    uint64_t rejected_count = 0;
    double bulk_merge_ms = 0.0;
    uint64_t bulk_merge_count = 0;

    const bool has_block_offsets =
        block_offsets_hint &&
        block_offsets_hint->size() == blocks.size() + 1 &&
        block_offsets_hint->back() == batch_size;
    bool input_sorted = true;
    for (uint64_t i = 1; input_sorted && i < batch_size; ++i) {
        input_sorted = src[i - 1] < src[i] ||
            (src[i - 1] == src[i] && dest[i - 1] <= dest[i]);
    }
    std::vector<uint64_t> local_block_offsets;
    const std::vector<uint64_t>* block_offsets_ptr = block_offsets_hint;
    if (!has_block_offsets && input_sorted) {
        local_block_offsets.resize(blocks.size() + 1, 0);
        for (uint32_t bid = 0; bid < blocks.size(); ++bid) {
            local_block_offsets[bid + 1] = local_block_offsets[bid] +
                (bid < block_counts_ptr->size()
                     ? (*block_counts_ptr)[bid] : 0);
        }
        if (local_block_offsets.back() == batch_size)
            block_offsets_ptr = &local_block_offsets;
    }
    const bool block_ranges_available =
        block_offsets_ptr &&
        block_offsets_ptr->size() == blocks.size() + 1 &&
        block_offsets_ptr->back() == batch_size;
    const char* bulk_env = std::getenv("ORION_CPU_BULK_MERGE");
    const bool bulk_enabled =
        (!bulk_env || std::strcmp(bulk_env, "0") != 0) && input_sorted;
    std::vector<uint8_t> bulk_blocks(blocks.size(), 0);
    std::vector<uint32_t> bulk_candidates;
    for (uint32_t bid : touched_blocks) {
        block_t* b = blocks[bid];
        const uint64_t batch_edges = (*block_counts_ptr)[bid];
        const uint64_t active_count = b->buffers.empty() ? 0 :
            b->buffers.front()->count.load(std::memory_order_acquire);
        const uint64_t active_usable = b->buffers.empty()
            ? 0 : usable_hash_slots(b->buffers.front()->capacity);
        const uint64_t active_remaining = active_count < active_usable
            ? active_usable - active_count : 0;
        if (bulk_enabled &&
            (batch_edges > hash_buffer_size ||
             batch_edges > active_remaining +
                 usable_hash_slots(hash_buffer_size))) {
            bulk_blocks[bid] = 1;
            bulk_candidates.push_back(bid);
        }
    }

    auto insert_t0 = std::chrono::high_resolution_clock::now();
    {
    NvtxRange insert_range("CPU update/hash insert", 0xFF59A14Fu);
    struct InsertOutcome {
        uint64_t inserted = 0;
        uint64_t updated = 0;
        uint64_t rejected = 0;
        uint64_t retries = 0;
        uint64_t fallback = 0;
    };
    auto insert_one = [&](uint64_t i) {
        InsertOutcome outcome;
        uint_t s = src[i];
        if (s >= n) {
            outcome.rejected = 1;
            return outcome;
        }

        vertex_t& vnode = nodes[s];
        block_t* b = blocks[vnode.blockID];
        if (!b) {
            outcome.rejected = 1;
            return outcome;
        }

        bool committed = false;
        while (true) {
            hash_t* target = nullptr;
            for (hash_t* candidate : b->buffers) {
                if (candidate &&
                    candidate->count.load(std::memory_order_acquire) <
                        usable_hash_slots(candidate->capacity)) {
                    target = candidate;
                    break;
                }
            }
            if (!target) {
                target = acquire_target_buffer(b);
                outcome.fallback++;
            }
            if (!target) break;

            bool inserted_new = false;
            if (insert_into_hash(b, target, s, dest[i],
                                 weight ? weight[i] : 1u, &inserted_new)) {
                if (inserted_new) {
                    vnode.degree.fetch_add(1, std::memory_order_relaxed);
                    vnode.delta_degree.fetch_add(1, std::memory_order_relaxed);
                    outcome.inserted++;
                } else {
                    outcome.updated++;
                }
                committed = true;

                if (target->count.load(std::memory_order_acquire) >=
                    usable_hash_slots(target->capacity)) {
                    b->need_merge.store(true, std::memory_order_relaxed);
                }
                break;
            }
            acquire_target_buffer(b);
            outcome.retries++;
            outcome.fallback++;
        }
        if (!committed) outcome.rejected++;
        return outcome;
    };

    auto insert_sorted_source_run = [&](uint64_t begin, uint64_t end) {
        InsertOutcome outcome;
        const uint_t s = src[begin];
        if (s >= n) {
            outcome.rejected = end - begin;
            return outcome;
        }
        vertex_t& vnode = nodes[s];
        block_t* b = blocks[vnode.blockID];
        if (!b || !b->base_sorted) {
            for (uint64_t i = begin; i < end; ++i) {
                InsertOutcome one = insert_one(i);
                outcome.inserted += one.inserted;
                outcome.updated += one.updated;
                outcome.rejected += one.rejected;
                outcome.retries += one.retries;
                outcome.fallback += one.fallback;
            }
            return outcome;
        }

        uint_t* base_pos = b->dests + vnode.offset_this + 1;
        uint_t* base_end_ptr = b->dests + base_end(s);
        for (uint64_t first = begin; first < end;) {
            uint64_t last = first + 1;
            while (last < end && dest[last] == dest[first]) ++last;
            const uint64_t copies = last - first;
            const uint_t d = dest[first];
            const uint32_t w = weight ? weight[last - 1] : 1u;

            base_pos = std::lower_bound(base_pos, base_end_ptr, d);
            if (base_pos != base_end_ptr && *base_pos == d) {
                if (b->weights) b->weights[base_pos - b->dests] = w;
                outcome.updated += copies;
                first = last;
                continue;
            }

            bool committed = false;
            while (true) {
                hash_t* target = nullptr;
                for (hash_t* candidate : b->buffers) {
                    if (candidate &&
                        candidate->count.load(std::memory_order_acquire) <
                            usable_hash_slots(candidate->capacity)) {
                        target = candidate;
                        break;
                    }
                }
                if (!target) {
                    target = acquire_target_buffer(b);
                    ++outcome.fallback;
                }
                if (!target) break;

                bool inserted_new = false;
                if (insert_into_hash(b, target, s, d, w, &inserted_new,
                                     /*base_membership_checked=*/true)) {
                    if (inserted_new) {
                        vnode.degree.fetch_add(1, std::memory_order_relaxed);
                        vnode.delta_degree.fetch_add(
                            1, std::memory_order_relaxed);
                        ++outcome.inserted;
                        outcome.updated += copies - 1;
                    } else {
                        outcome.updated += copies;
                    }
                    if (target->count.load(std::memory_order_acquire) >=
                        usable_hash_slots(target->capacity)) {
                        b->need_merge.store(true,
                                            std::memory_order_relaxed);
                    }
                    committed = true;
                    break;
                }
                acquire_target_buffer(b);
                ++outcome.retries;
                ++outcome.fallback;
            }
            if (!committed) outcome.rejected += copies;
            first = last;
        }
        return outcome;
    };

    bool grouped_by_block = block_ranges_available;
    if (const char* mode = std::getenv("ORION_CPU_BLOCK_PARALLEL"))
        grouped_by_block = std::strcmp(mode, "0") != 0 && grouped_by_block;
    else
        grouped_by_block = grouped_by_block;
    if (!bulk_candidates.empty()) grouped_by_block = true;

    uint64_t parallel_min_edges = 100;
    if (const char* value = std::getenv("ORION_CPU_UPDATE_PARALLEL_MIN"))
        parallel_min_edges = std::max<uint64_t>(1, std::strtoull(value, nullptr, 10));
    if (grouped_by_block &&
        (batch_size >= parallel_min_edges || !bulk_candidates.empty())) {
        #pragma omp parallel for if(touched_blocks.size() >= 4) schedule(dynamic, 1) num_threads(update_threads) \
            reduction(+:inserted_count,updated_count,rejected_count,retry_count,fallback_acquire_count,bulk_merge_ms,bulk_merge_count)
        for (int64_t ti = 0; ti < (int64_t)touched_blocks.size(); ++ti) {
            const uint32_t bid = touched_blocks[ti];
            const uint64_t begin = (*block_offsets_ptr)[bid];
            const uint64_t end = (*block_offsets_ptr)[bid + 1];
            if (bulk_blocks[bid]) {
                const auto bulk_t0 =
                    std::chrono::high_resolution_clock::now();
                UpdateBatchResult bulk_result = bulk_merge_sorted_updates(
                    bid, src, dest, weight, begin, end);
                const auto bulk_t1 =
                    std::chrono::high_resolution_clock::now();
                inserted_count += bulk_result.inserted;
                updated_count += bulk_result.updated;
                rejected_count += bulk_result.rejected;
                bulk_merge_ms +=
                    std::chrono::duration<double, std::milli>(
                        bulk_t1 - bulk_t0).count();
                ++bulk_merge_count;
                continue;
            }
            for (uint64_t i = begin; i < end;) {
                uint64_t run_end = i + 1;
                while (run_end < end && src[run_end] == src[i]) ++run_end;
                InsertOutcome outcome =
                    input_sorted
                        ? insert_sorted_source_run(i, run_end)
                        : insert_one(i);
                inserted_count += outcome.inserted;
                updated_count += outcome.updated;
                rejected_count += outcome.rejected;
                retry_count += outcome.retries;
                fallback_acquire_count += outcome.fallback;
                i = input_sorted ? run_end : i + 1;
            }
        }
    } else {
        #pragma omp parallel for if(batch_size >= parallel_min_edges) schedule(static) num_threads(update_threads) \
            reduction(+:inserted_count,updated_count,rejected_count,retry_count,fallback_acquire_count)
        for (int64_t i = 0; i < (int64_t)batch_size; ++i) {
            InsertOutcome outcome = insert_one((uint64_t)i);
            inserted_count += outcome.inserted;
            updated_count += outcome.updated;
            rejected_count += outcome.rejected;
            retry_count += outcome.retries;
            fallback_acquire_count += outcome.fallback;
        }
    }
    }
    auto insert_t1 = std::chrono::high_resolution_clock::now();
    double t_insert =
        std::chrono::duration<double, std::milli>(insert_t1 - insert_t0).count();

    auto merge_scan_t0 = std::chrono::high_resolution_clock::now();
    double t_merge = bulk_merge_ms;
    uint64_t merge_count = bulk_merge_count;
    {
    NvtxRange merge_range("CPU update/merge", 0xFFE15759u);
    #pragma omp parallel for if(touched_blocks.size() >= 64) schedule(static) num_threads(update_threads) \
        reduction(+:t_merge,merge_count)
    for (int64_t i = 0; i < (int64_t)touched_blocks.size(); ++i) {
        if (bulk_blocks[touched_blocks[i]]) continue;
        block_t* b = blocks[touched_blocks[i]];
        if (!b) continue;
        if (b->need_merge.load(std::memory_order_relaxed)) {
            auto tm0 = std::chrono::high_resolution_clock::now();
            merge_buffer_to_dests(touched_blocks[i], b, false);
            auto tm1 = std::chrono::high_resolution_clock::now();
            t_merge += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            merge_count++;
        }
        if (b->buffers.size() == 2 && b->buffers.back() &&
            b->buffers.back()->count.load(std::memory_order_acquire) == 0) {
            hash_t* unused = b->buffers.back();
            b->buffers.pop_back();
            free_hash_buffer(unused);
        }
    }
    }
    const char* delta_index_env = std::getenv("ORION_DELTA_INDEX");
    const bool build_delta_index =
        !delta_index_env || std::strcmp(delta_index_env, "0") != 0;
    uint64_t delta_index_min = 4096;
    if (const char* env = std::getenv("ORION_DELTA_INDEX_MIN"))
        delta_index_min = std::max<uint64_t>(
            1, std::strtoull(env, nullptr, 10));
    uint64_t delta_index_total_min = 32768;
    if (const char* env = std::getenv("ORION_DELTA_INDEX_TOTAL_MIN"))
        delta_index_total_min = std::max<uint64_t>(
            1, std::strtoull(env, nullptr, 10));
    uint64_t unsorted_delta_entries = 0;
    for (uint32_t bid : touched_blocks) {
        block_t* b = blocks[bid];
        if (!build_delta_index || !b) continue;
        for (hash_t* h : b->buffers) {
            if (h && !h->dense_sorted.load(std::memory_order_acquire)) {
                const uint64_t count = h->count.load(
                    std::memory_order_acquire);
                const uint64_t prefix = std::min<uint64_t>(
                    h->dense_sorted_count.load(std::memory_order_acquire),
                    count);
                unsorted_delta_entries += count - prefix;
            }
        }
    }
    const bool index_large_working_set =
        unsorted_delta_entries >= delta_index_total_min;
    const auto delta_index_start = std::chrono::high_resolution_clock::now();
    uint64_t delta_index_buffers = 0;
    uint64_t delta_index_edges = 0;
    struct DeltaSourceIndex {
        uint_t src;
        uint32_t slot;
    };
    for (uint32_t bid : touched_blocks) {
        block_t* b = blocks[bid];
        if (!build_delta_index || !index_large_working_set || !b) continue;
        for (hash_t* h : b->buffers) {
            const uint64_t count = h
                ? h->count.load(std::memory_order_acquire) : 0;
            if (!h || h->dense_sorted.load(std::memory_order_acquire) ||
                count < delta_index_min) continue;
            const uint64_t prefix = std::min<uint64_t>(
                h->dense_sorted_count.load(std::memory_order_acquire), count);
            const uint64_t tail_count = count - prefix;
            std::vector<DeltaSourceIndex> source_index(tail_count);
#pragma omp parallel for schedule(static) if(tail_count >= 65536)
            for (uint64_t i = 0; i < tail_count; ++i) {
                const uint64_t dense_pos = prefix + i;
                const uint32_t slot = h->dense_indices[dense_pos];
                source_index[i] = {h->slots[slot].src, slot};
            }
            std::sort(source_index.begin(), source_index.end(),
                      [](const DeltaSourceIndex& a,
                         const DeltaSourceIndex& b) {
                          return a.src != b.src ? a.src < b.src
                                                : a.slot < b.slot;
                      });
            if (prefix == 0) {
#pragma omp parallel for schedule(static) if(tail_count >= 65536)
                for (uint64_t i = 0; i < tail_count; ++i)
                    h->dense_indices[i] = source_index[i].slot;
            } else {
                std::vector<uint32_t> merged(count);
                uint64_t old_pos = 0, tail_pos = 0, out = 0;
                while (old_pos < prefix && tail_pos < tail_count) {
                    const uint32_t old_slot = h->dense_indices[old_pos];
                    if (h->slots[old_slot].src <= source_index[tail_pos].src) {
                        merged[out++] = old_slot;
                        ++old_pos;
                    } else {
                        merged[out++] = source_index[tail_pos++].slot;
                    }
                }
                while (old_pos < prefix)
                    merged[out++] = h->dense_indices[old_pos++];
                while (tail_pos < tail_count)
                    merged[out++] = source_index[tail_pos++].slot;
                std::copy(merged.begin(), merged.end(), h->dense_indices);
            }
            h->dense_sorted_count.store(count, std::memory_order_release);
            h->dense_sorted.store(true, std::memory_order_release);
            ++delta_index_buffers;
            delta_index_edges += tail_count;
        }
    }
    const double delta_index_ms = delta_index_buffers == 0 ? 0.0 :
        std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - delta_index_start).count();
    if (delta_index_buffers != 0)
        std::cout << "[CPU delta index] buffers=" << delta_index_buffers
                  << " edges=" << delta_index_edges
                  << " time=" << delta_index_ms << "ms\n";
    auto batch_t1 = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(batch_t1 - batch_t0).count();
    double merge_scan_ms = std::max(
        0.0,
        std::chrono::duration<double, std::milli>(
            batch_t1 - merge_scan_t0).count() - t_merge);
    std::cout << "[CPU update PROF] total=" << total_ms
              << "ms ensure=" << t_ensure
              << "ms insert=" << t_insert
              << "ms direct_bulk=" << bulk_merge_ms
              << "ms delta_index=" << delta_index_ms
              << "ms merge_scan=" << merge_scan_ms
              << "ms merge=" << t_merge
              << "ms merges=" << merge_count
              << " retries=" << retry_count
              << " fallback_acquire=" << fallback_acquire_count
              << " inserted=" << inserted_count
              << " updated=" << updated_count
              << " rejected=" << rejected_count
              << " edges=" << batch_size << "\n";
    result.inserted = inserted_count;
    result.updated = updated_count;
    result.rejected = rejected_count;
    result.retries = retry_count;
    result.merges = merge_count;
    result.total_ms = total_ms;
    result.ensure_ms = t_ensure;
    result.kernel_ms = t_insert;
    result.merge_ms = t_merge;
    if (merge_count > 0) result.strategy = UpdateStrategy::SortMerge;
    return result;
}

void orion::remove_edge_batch(uint_t* src, uint_t* dest, uint64_t batch_size) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < (int64_t)batch_size; ++i) {
        remove_edge(src[i], dest[i]);
    }
}

// ---------------------------------------------------------
// Merge buffer -> dests
// ---------------------------------------------------------
void orion::merge_buffer_to_dests(uint32_t bid, block_t* b, bool force_all) {
    if (!b) return;

    std::vector<hash_t*> full_buffers;
    full_buffers.reserve(b->buffers.size());
    for (auto* h : b->buffers) {
        if (h && h->capacity > 0 &&
            (h->count.load(std::memory_order_acquire) >=
                 usable_hash_slots(h->capacity) ||
             (force_all && h->count.load(std::memory_order_acquire) > 0))) {
            full_buffers.push_back(h);
        }
    }

    if (full_buffers.empty()) return;

    struct DeltaEdge {
        uint_t src;
        uint_t dest;
        uint32_t weight;
    };
    uint64_t selected_count = 0;
    for (auto* h : full_buffers)
        selected_count += h->count.load(std::memory_order_acquire);

    std::vector<DeltaEdge> delta_edges;
    delta_edges.reserve(selected_count);
    for (auto* h : full_buffers) {
        uint64_t count = h->count.load(std::memory_order_acquire);
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t idx = h->dense_indices[i];
            uint_t d = h->slots[idx].dest.load(std::memory_order_acquire);
            if (d == EMPTY_KEY || d == TOMBSTONE) continue;
            delta_edges.push_back(
                {h->slots[idx].src, d,
                 h->weights ? h->weights[idx] : 1u});
        }
    }

    std::sort(delta_edges.begin(), delta_edges.end(),
              [](const DeltaEdge& a, const DeltaEdge& b) {
                  if (a.src != b.src) return a.src < b.src;
                  return a.dest < b.dest;
              });

    const uint64_t vertices_per_block = orion_vertices_per_block(
        n, static_cast<uint32_t>(blocks.size()));
    const uint64_t begin_v =
        std::min<uint64_t>(n, (uint64_t)bid * vertices_per_block);
    const uint64_t end_v =
        std::min<uint64_t>(n, begin_v + vertices_per_block);
    const size_t m = (size_t)(end_v - begin_v);
    std::vector<uint64_t> new_deg(m);
    std::vector<uint64_t> new_off(m);
    std::vector<uint64_t> delta_begin(m + 1);

    size_t delta_cursor = 0;
    uint64_t cur_off = 0;
    for (size_t i = 0; i < m; ++i) {
        const uint_t v = (uint_t)(begin_v + i);
        const vertex_t& vnode = nodes[v];
        uint64_t live_base = 0;
        for (uint64_t j = vnode.offset_this + 1; j < base_end(v); ++j) {
            uint_t d = b->dests[j];
            if (d != TOMBSTONE && d != SENTINEL)
                ++live_base;
        }
        while (delta_cursor < delta_edges.size() &&
               delta_edges[delta_cursor].src < v)
            ++delta_cursor;
        delta_begin[i] = delta_cursor;
        while (delta_cursor < delta_edges.size() &&
               delta_edges[delta_cursor].src == v)
            ++delta_cursor;
        const uint64_t delta_count = delta_cursor - delta_begin[i];
        new_deg[i] = live_base + delta_count;
        new_off[i] = cur_off;
        cur_off += 1 + new_deg[i];
    }
    delta_begin[m] = delta_cursor;

    auto next_pow2 = [](uint64_t x) {
        uint64_t p = 1;
        while (p < x) p <<= 1;
        return p;
    };

    uint64_t new_cap = b->capacity;
    if (cur_off > b->capacity) new_cap = next_pow2(cur_off);

    uint_t* new_dests = static_cast<uint_t*>(global_cpu_pool().allocate_base(new_cap * sizeof(uint_t)));
    uint32_t* new_weights = store_weights
        ? static_cast<uint32_t*>(
              global_cpu_pool().allocate_base(new_cap * sizeof(uint32_t)))
        : nullptr;

    for (size_t ii = 0; ii < m; ++ii) {
        const uint_t v = (uint_t)(begin_v + ii);
        uint64_t base = new_off[ii];
        vertex_t& vnode = nodes[v];

        new_dests[base] = SENTINEL;
        if (new_weights) new_weights[base] = v;

        uint64_t fill = base + 1;
        uint64_t old_pos = vnode.offset_this + 1;
        const uint64_t old_end = base_end(v);
        uint64_t delta_pos = delta_begin[ii];
        const uint64_t delta_end = delta_begin[ii + 1];
        while (old_pos < old_end || delta_pos < delta_end) {
            while (old_pos < old_end &&
                   (b->dests[old_pos] == TOMBSTONE ||
                    b->dests[old_pos] == SENTINEL))
                ++old_pos;
            const bool have_base = old_pos < old_end;
            const bool have_delta = delta_pos < delta_end;
            if (!have_base && !have_delta) break;

            if (have_base &&
                (!have_delta ||
                 b->dests[old_pos] < delta_edges[delta_pos].dest)) {
                new_dests[fill] = b->dests[old_pos];
                if (new_weights)
                    new_weights[fill] =
                        b->weights ? b->weights[old_pos] : 1u;
                ++old_pos;
            } else {
                new_dests[fill] = delta_edges[delta_pos].dest;
                if (new_weights)
                    new_weights[fill] = delta_edges[delta_pos].weight;
                ++delta_pos;
            }
            ++fill;
        }

        const uint_t merged_delta =
            (uint_t)(delta_begin[ii + 1] - delta_begin[ii]);
        if (merged_delta > 0) {
            vnode.delta_degree.fetch_sub(
                merged_delta,
                std::memory_order_relaxed);
        }

        vnode.offset_this = base;
    }

    free_block_storage(b);
    b->dests = new_dests;
    b->weights = new_weights;
    b->capacity = new_cap;
    b->used = cur_off;
    b->base_sorted = true;

    // 回收满缓冲并保留其余
    std::vector<hash_t*> keep_buffers;
    keep_buffers.reserve(b->buffers.size());
    for (auto* h : b->buffers) {
        if (h && h->capacity > 0 &&
            (h->count.load(std::memory_order_acquire) >=
                 usable_hash_slots(h->capacity) ||
             (force_all && h->count.load(std::memory_order_acquire) > 0))) {
            free_hash_buffer(h);
        } else {
            keep_buffers.push_back(h);
        }
    }
    b->buffers.swap(keep_buffers);

    // 重新检查并设置 need_merge
    bool still_need_merge = false;
    for (auto* h : b->buffers) {
        if (h && h->capacity > 0 &&
            h->count.load(std::memory_order_acquire) >=
                usable_hash_slots(h->capacity)) {
            still_need_merge = true;
            break;
        }
    }
    b->need_merge.store(still_need_merge, std::memory_order_relaxed);

    if (b->buffers.empty()) {
        b->buffers.push_back(allocate_hash_buffer(hash_buffer_size));
        b->need_merge.store(false, std::memory_order_relaxed);
    }
}

// 释放 CPU 端 hot block 的边数据，但保留 block 占位（以便顶点 blockID 查询）
// 也清空 buffers
void orion::cpu_remove_hot_block_storage(orion& g,
                                  const std::vector<uint32_t>& hot_ids)
{
    for (uint32_t bid : hot_ids) {
        if (bid >= g.blocks.size()) continue;
        block_t* b = g.blocks[bid];
        if (!b) continue;

        // 释放 dests / weights
        if (b->dests)   global_cpu_pool().deallocate_base(b->dests);
        if (b->weights) global_cpu_pool().deallocate_base(b->weights);
        b->dests = nullptr;
        b->weights = nullptr;
        b->capacity = 0;
        b->used = 0;

        // 释放 buffers
        for (auto* h : b->buffers) free_hash_buffer(h);
        b->buffers.clear();
        b->need_merge.store(false);
    }
}
