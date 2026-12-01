#ifndef CPU_MEMORY_POOL_HPP
#define CPU_MEMORY_POOL_HPP

#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <mutex>
#include <cstring>
#include <iostream>

class CPUMemoryPool {
private:
    void* pool_base_;
    size_t pool_size_;
    size_t used_offset_;
    std::unordered_map<size_t, std::vector<void*>> free_lists_;
    std::unordered_map<void*, size_t> alloc_map_;
    std::unordered_set<void*> external_all_;
    std::map<size_t, std::unordered_set<size_t>> base_buddy_free_;
    std::unordered_map<void*, size_t> base_buddy_alloc_;
    std::unordered_map<size_t, std::vector<void*>> base_overflow_free_;
    std::unordered_set<void*> base_overflow_all_;
    std::mutex mtx_;

    static constexpr size_t kBaseMinBlock = 64;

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
        size_t remaining = pool_size_;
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
    CPUMemoryPool(size_t pool_size = (1ULL << 30))
        : pool_size_(pool_size), used_offset_(0) {
        pool_base_ = std::malloc(pool_size_);
        if (!pool_base_) {
            std::cerr << "CPUMemoryPool: failed to allocate pool of size "
                      << pool_size_ << std::endl;
            pool_size_ = 0;
        }
        initialize_base_buddy();
        // The configured backing arena is reserved exclusively for Base
        // adjacency. Other allocations use their existing external path so a
        // bump allocation can never overlap a live buddy block.
        used_offset_ = pool_size_;
    }

    ~CPUMemoryPool() {
        for (void* p : external_all_) std::free(p);
        for (void* p : base_overflow_all_) std::free(p);
        if (pool_base_) std::free(pool_base_);
    }

    // Power-of-two Base storage managed by a buddy allocator. The logical
    // Orion capacity is already a power of two, so exact-size free lists have
    // high reuse while split/coalesce recovers adjacent free blocks.
    void* allocate_base(size_t bytes) {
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
            void* p = static_cast<char*>(pool_base_) + offset;
            base_buddy_alloc_[p] = real;
            return p;
        }

        void* p = std::malloc(real);
        if (p) {
            base_overflow_all_.insert(p);
            base_buddy_alloc_[p] = real;
        }
        return p;
    }

    void deallocate_base(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mtx_);
        auto allocation = base_buddy_alloc_.find(p);
        if (allocation == base_buddy_alloc_.end()) return;
        size_t block = allocation->second;
        base_buddy_alloc_.erase(allocation);

        const uintptr_t address = reinterpret_cast<uintptr_t>(p);
        const uintptr_t arena = reinterpret_cast<uintptr_t>(pool_base_);
        if (!pool_base_ || address < arena || address >= arena + pool_size_) {
            base_overflow_free_[block].push_back(p);
            return;
        }

        size_t offset = static_cast<size_t>(address - arena);
        while (block <= pool_size_ / 2) {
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
            void* p = std::malloc(real);
            if (p) {
                external_all_.insert(p);
                alloc_map_[p] = real;
            }
            return p;
        }
        void* p = static_cast<char*>(pool_base_) + used_offset_;
        used_offset_ += real;
        alloc_map_[p] = real;
        return p;
    }

    // Large immutable arrays do not benefit from size-class rounding. Keep
    // only cache-line alignment so block base storage tracks its logical size
    // instead of paying up to 2x internal fragmentation.
    void* allocate_exact(size_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        constexpr size_t alignment = 64;
        const size_t real =
            std::max<size_t>(alignment, (bytes + alignment - 1) &
                                           ~(alignment - 1));
        auto it = free_lists_.find(real);
        if (it != free_lists_.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            alloc_map_[p] = real;
            return p;
        }
        if (used_offset_ + real > pool_size_) {
            void* p = std::malloc(real);
            if (p) {
                external_all_.insert(p);
                alloc_map_[p] = real;
            }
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
        free_lists_[sz].push_back(p);
    }

    size_t get_alloc_size(void* p) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = alloc_map_.find(p);
        if (it == alloc_map_.end()) return 0;
        return it->second;
    }

    size_t total_used() const { return used_offset_; }
    size_t pool_size() const { return pool_size_; }
};

// Same configure-before-first-use contract as configure_gpu_pool_size():
// the pool is built lazily on first access and its size is then fixed.
inline size_t& cpu_pool_size_override() {
    static size_t bytes = 0;
    return bytes;
}
inline void configure_cpu_pool_size(size_t bytes) {
    cpu_pool_size_override() = bytes;
}

inline CPUMemoryPool& global_cpu_pool() {
    size_t requested = cpu_pool_size_override();
    static CPUMemoryPool pool(requested > 0 ? requested : (1ULL << 30));
    return pool;
}

#endif // CPU_MEMORY_POOL_HPP
