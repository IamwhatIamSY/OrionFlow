#ifndef GPU_MEMORY_POOL_CUH
#define GPU_MEMORY_POOL_CUH

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <vector>
#include <mutex>
#include <iostream>

inline size_t& gpu_device_pool_size_override() {
    static size_t bytes = 0;
    return bytes;
}

class GPUMemoryPool {
private:
    void* pool_base_;
    size_t pool_size_;
    size_t used_offset_;
    void* device_pool_base_;
    size_t device_pool_size_;
    size_t device_used_offset_;
    std::unordered_map<size_t, std::vector<void*>> free_lists_;
    std::unordered_map<void*, size_t> alloc_map_;
    // Separate bookkeeping for device-only (cudaMalloc) allocations.
    std::unordered_map<size_t, std::vector<void*>> free_lists_dev_;
    std::unordered_map<void*, size_t> alloc_map_dev_;
    std::map<size_t, std::unordered_set<size_t>> base_buddy_free_;
    std::unordered_map<void*, size_t> base_buddy_alloc_;
    std::unordered_map<size_t, std::vector<void*>> base_overflow_free_;
    std::unordered_set<void*> base_overflow_all_;
    std::mutex mtx_;

    static constexpr size_t kBaseMinBlock = 256;

    static size_t next_pow2(size_t x) {
        if (x == 0) return 1;
        size_t p = 1;
        while (p < x) p <<= 1;
        return p;
    }

    static size_t floor_pow2(size_t x) {
        if (x == 0) return 0;
        size_t p = 1;
        while (p <= x / 2) p <<= 1;
        return p;
    }

    void initialize_base_buddy() {
        size_t offset = 0;
        size_t remaining = device_pool_size_;
        while (remaining >= kBaseMinBlock) {
            size_t block = floor_pow2(remaining);
            while (block > kBaseMinBlock && (offset & (block - 1)) != 0)
                block >>= 1;
            base_buddy_free_[block].insert(offset);
            offset += block;
            remaining -= block;
        }
    }

public:
    GPUMemoryPool(size_t pool_size = (1ULL << 30))
        : pool_base_(nullptr), pool_size_(pool_size), used_offset_(0),
          device_pool_base_(nullptr),
          device_pool_size_(gpu_device_pool_size_override()),
          device_used_offset_(0)
    {
        cudaError_t err = cudaMallocManaged(&pool_base_, pool_size_);
        if (err != cudaSuccess) {
            std::cerr << "GPUMemoryPool: cudaMallocManaged failed: "
                      << cudaGetErrorString(err) << std::endl;
            pool_base_ = nullptr;
            pool_size_ = 0;
        }
        if (device_pool_size_ != 0) {
            err = cudaMalloc(&device_pool_base_, device_pool_size_);
            if (err != cudaSuccess) {
                std::cerr << "GPUMemoryPool: device arena allocation failed: "
                          << cudaGetErrorString(err) << std::endl;
                device_pool_base_ = nullptr;
                device_pool_size_ = 0;
            }
        }
        initialize_base_buddy();
        // Keep the device backing arena exclusively under buddy ownership.
        // Vertex tables and scratch allocations fall back to exact cudaMalloc
        // and cannot overlap Base blocks split from this arena.
        device_used_offset_ = device_pool_size_;
    }

    ~GPUMemoryPool() {
        for (void* p : base_overflow_all_) cudaFree(p);
        if (pool_base_) cudaFree(pool_base_);
        if (device_pool_base_) cudaFree(device_pool_base_);
    }

    void* allocate_device_base(size_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        const size_t real = std::max(kBaseMinBlock, next_pow2(bytes));

        auto overflow = base_overflow_free_.find(real);
        if (overflow != base_overflow_free_.end() && !overflow->second.empty()) {
            void* p = overflow->second.back();
            overflow->second.pop_back();
            base_buddy_alloc_[p] = real;
            return p;
        }

        auto it = base_buddy_free_.lower_bound(real);
        while (it != base_buddy_free_.end() && it->second.empty())
            it = base_buddy_free_.erase(it);
        if (it != base_buddy_free_.end()) {
            size_t block = it->first;
            const size_t offset = *it->second.begin();
            it->second.erase(it->second.begin());
            if (it->second.empty()) base_buddy_free_.erase(it);
            while (block > real) {
                block >>= 1;
                base_buddy_free_[block].insert(offset + block);
            }
            void* p = static_cast<char*>(device_pool_base_) + offset;
            base_buddy_alloc_[p] = real;
            return p;
        }

        void* p = nullptr;
        if (cudaMalloc(&p, real) == cudaSuccess) {
            base_overflow_all_.insert(p);
            base_buddy_alloc_[p] = real;
        }
        return p;
    }

    void deallocate_device_base(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mtx_);
        auto allocation = base_buddy_alloc_.find(p);
        if (allocation == base_buddy_alloc_.end()) return;
        size_t block = allocation->second;
        base_buddy_alloc_.erase(allocation);

        const uintptr_t address = reinterpret_cast<uintptr_t>(p);
        const uintptr_t arena = reinterpret_cast<uintptr_t>(device_pool_base_);
        if (!device_pool_base_ || address < arena ||
            address >= arena + device_pool_size_) {
            base_overflow_free_[block].push_back(p);
            return;
        }

        size_t offset = static_cast<size_t>(address - arena);
        while (block <= device_pool_size_ / 2) {
            const size_t buddy = offset ^ block;
            auto level = base_buddy_free_.find(block);
            if (level == base_buddy_free_.end()) break;
            auto peer = level->second.find(buddy);
            if (peer == level->second.end()) break;
            level->second.erase(peer);
            if (level->second.empty()) base_buddy_free_.erase(level);
            offset = std::min(offset, buddy);
            block <<= 1;
        }
        base_buddy_free_[block].insert(offset);
    }

    void* allocate(size_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        size_t real = next_pow2(bytes);
        auto it = free_lists_.find(real);
        if (it != free_lists_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            alloc_map_[p] = real;
            return p;
        }
        if (used_offset_ + real > pool_size_) {
            void* p = nullptr;
            cudaMallocManaged(&p, real);
            alloc_map_[p] = real;
            return p;
        }
        void* p = static_cast<char*>(pool_base_) + used_offset_;
        used_offset_ += real;
        alloc_map_[p] = real;
        return p;
    }

    void deallocate(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = alloc_map_.find(p);
        if (it == alloc_map_.end()) return;
        size_t sz = it->second;
        alloc_map_.erase(it);
        char* base = static_cast<char*>(pool_base_);
        if (p >= base && p < base + pool_size_) {
            free_lists_[sz].push_back(p);
        } else {
            cudaFree(p);
        }
    }

    // Device-only allocation (plain cudaMalloc). Used for the bulk graph
    // arrays (dests / weights / slots / nodes) so they reside solely in device
    // memory — never consuming host RAM and never page-migrating. Reuses freed
    // blocks by size class, mirroring allocate/deallocate.
    void* allocate_device(size_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        size_t real = next_pow2(bytes);
        auto it = free_lists_dev_.find(real);
        if (it != free_lists_dev_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            alloc_map_dev_[p] = real;
            return p;
        }
        void* p = nullptr;
        cudaMalloc(&p, real);
        alloc_map_dev_[p] = real;
        return p;
    }

    // Exact-size device allocation for large graph arrays. CUDA already
    // supplies suitable alignment; power-of-two rounding here only wastes
    // VRAM and turned Friendster's 4.65 GiB vertex table into an 8 GiB
    // allocation.
    void* allocate_device_exact(size_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        const size_t real = std::max<size_t>(bytes, 1);
        auto it = free_lists_dev_.find(real);
        if (it != free_lists_dev_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            alloc_map_dev_[p] = real;
            return p;
        }
        constexpr size_t alignment = 256;
        const size_t aligned_offset =
            (device_used_offset_ + alignment - 1) & ~(alignment - 1);
        if (device_pool_base_ &&
            aligned_offset <= device_pool_size_ &&
            real <= device_pool_size_ - aligned_offset) {
            void* p = static_cast<char*>(device_pool_base_) + aligned_offset;
            device_used_offset_ = aligned_offset + real;
            alloc_map_dev_[p] = real;
            return p;
        }
        void* p = nullptr;
        cudaMalloc(&p, real);
        if (p) alloc_map_dev_[p] = real;
        return p;
    }

    void* allocate_device_async(size_t bytes, cudaStream_t stream = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        size_t real = next_pow2(bytes);
        auto it = free_lists_dev_.find(real);
        if (it != free_lists_dev_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            alloc_map_dev_[p] = real;
            return p;
        }
        void* p = nullptr;
        cudaError_t status = cudaMallocAsync(&p, real, stream);
        if (status != cudaSuccess) return nullptr;
        alloc_map_dev_[p] = real;
        return p;
    }

    void deallocate_device(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = alloc_map_dev_.find(p);
        if (it == alloc_map_dev_.end()) return;
        size_t sz = it->second;
        alloc_map_dev_.erase(it);
        free_lists_dev_[sz].push_back(p);
    }

    size_t get_alloc_size(void* p) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = alloc_map_.find(p);
        if (it == alloc_map_.end()) return 0;
        return it->second;
    }

    // cudaMallocManaged only reserves a virtual range; pages stay on whichever
    // processor first touches them. Since every byte is written by the CPU
    // (transfer_hot_blocks_from_cpu's host-side copy loops), the data would
    // otherwise sit in system RAM until a GPU kernel faults it in one page at
    // a time. Migrate everything we own — the bulk pool plus pool-overflow
    // chunks — to `device` up front so "hot" blocks are actually GPU-resident
    // before BFS starts.
    void prefetch_to_device(int device, cudaStream_t stream = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        char* base = static_cast<char*>(pool_base_);
        if (pool_base_ && used_offset_ > 0) {
            cudaMemPrefetchAsync(pool_base_, used_offset_, device, stream);
        }
        for (auto& kv : alloc_map_) {
            void* p = kv.first;
            if (p < base || p >= base + pool_size_) {
                cudaMemPrefetchAsync(p, kv.second, device, stream);
            }
        }
    }
};

// Must be called (if at all) before the first global_gpu_pool() access —
// the pool is constructed lazily on first use and its size is fixed for
// the process lifetime. Lets main() size the pool from the actual graph /
// VRAM budget instead of the 1 GiB default.
inline size_t& gpu_pool_size_override() {
    static size_t bytes = 0;
    return bytes;
}
inline void configure_gpu_pool_size(size_t bytes) {
    gpu_pool_size_override() = bytes;
}
inline void configure_gpu_device_pool_size(size_t bytes) {
    gpu_device_pool_size_override() = bytes;
}

inline GPUMemoryPool& global_gpu_pool() {
    size_t requested = gpu_pool_size_override();
    static GPUMemoryPool pool(requested > 0 ? requested : (1ULL << 30));
    return pool;
}

#endif // GPU_MEMORY_POOL_CUH
