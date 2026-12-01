#pragma once

#include <stdint.h>

// Positive, reproducible weights for the existing two-column graph inputs.
// An arc's weight depends only on its directed endpoints, so graph storage
// order and update batches cannot change the shortest-path result.
#ifdef __CUDACC__
#define SSSP_HOST_DEVICE __host__ __device__
#else
#define SSSP_HOST_DEVICE
#endif
SSSP_HOST_DEVICE inline uint32_t sssp_edge_weight(uint32_t src,
                                                  uint32_t dst) {
    uint32_t x = src * 0x9e3779b9u ^ dst * 0x85ebca6bu;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return 1u + (x & 15u);
}
#undef SSSP_HOST_DEVICE
