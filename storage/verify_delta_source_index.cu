#include "gpu_orion.cuh"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

extern __global__ void k_index_small_delta_sources(
    const gpu_hash_slot_t*, uint32_t*, uint32_t*, uint32_t, uint32_t, uint_t, gpu_hash_t*);

#define CHECK(call) do { const auto e = (call); if (e != cudaSuccess) { \
    std::cerr << cudaGetErrorString(e) << '\n'; std::exit(1); } } while (0)

int main() {
    // Nonzero source bases, partial blocks, highly skewed sources and both
    // ends of the supported count/range are significant for the CTA histogram.
    for (uint32_t range : {1u, 1754u, 2010u, 4096u}) {
        for (uint32_t count : {0u, 1u, 12221u, 32768u}) {
            constexpr uint_t base = 12345;
            const uint32_t capacity = std::max(1u, count);
            std::vector<gpu_hash_slot_t> slots(capacity);
            std::vector<uint32_t> indices(capacity);
            for (uint32_t i = 0; i < count; ++i) {
                slots[i].src = base + (i % 3 ? (i * 53) % range : range - 1);
                slots[i].dest = i;
                indices[i] = count - 1 - i;
            }
            gpu_hash_slot_t* d_slots = nullptr;
            uint32_t *d_indices = nullptr, *d_scratch = nullptr;
            gpu_hash_t* d_hash = nullptr;
            CHECK(cudaMalloc(&d_slots, capacity * sizeof(gpu_hash_slot_t)));
            CHECK(cudaMalloc(&d_indices, capacity * sizeof(uint32_t)));
            CHECK(cudaMalloc(&d_scratch, capacity * sizeof(uint32_t)));
            CHECK(cudaMalloc(&d_hash, sizeof(gpu_hash_t)));
            CHECK(cudaMemset(d_hash, 0, sizeof(gpu_hash_t)));
            CHECK(cudaMemcpy(d_slots, slots.data(), capacity * sizeof(gpu_hash_slot_t), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(d_indices, indices.data(), capacity * sizeof(uint32_t), cudaMemcpyHostToDevice));
            k_index_small_delta_sources<<<1, 256>>>(d_slots, d_indices, d_scratch, count, 0, base, d_hash);
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(indices.data(), d_indices, capacity * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            gpu_hash_t hash{};
            CHECK(cudaMemcpy(&hash, d_hash, sizeof(hash), cudaMemcpyDeviceToHost));
            if (!hash.dense_sorted || hash.dense_sorted_count != count) return 2;
            std::vector<bool> seen(count, false);
            for (uint32_t i = 0; i < count; ++i) {
                if (indices[i] >= count || seen[indices[i]]) return 3;
                seen[indices[i]] = true;
                if (i && slots[indices[i - 1]].src > slots[indices[i]].src) return 4;
            }
            CHECK(cudaFree(d_slots));
            CHECK(cudaFree(d_indices));
            CHECK(cudaFree(d_scratch));
            CHECK(cudaFree(d_hash));
        }
    }
    std::cout << "Delta source index: 16 boundary/skew/permutation cases passed\n";
}
