#include "gpu_orion.cuh"
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cuda_runtime.h>

// 帮助宏：检查CUDA错误
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " : " << cudaGetErrorString(err) << std::endl;        \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

int main() {
    // 显示GPU信息
    int devcount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devcount));
    if (devcount == 0) {
        std::cerr << "No CUDA device found.\n";
        return -1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Using GPU: " << prop.name
              << ", SMs=" << prop.multiProcessorCount
              << ", Mem=" << (prop.totalGlobalMem >> 20) << " MB\n";

    // ============================================================
    // 1. 基本功能测试 - 小规模图
    // ============================================================
    std::cout << "\n========== Test 1: Small graph ==========\n";
    uint_t n = 16;
    gpu_orion g(n, /*init_block_cap=*/64, /*hash_buf_size=*/32, /*slab_pool_sz=*/256);

    uint_t   h_src[]  = {0, 0, 1, 2, 3, 4, 5, 6, 7, 8};
    uint_t   h_dst[]  = {1, 2, 2, 3, 4, 5, 6, 7, 8, 9};
    uint32_t h_wgt[]  = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    uint64_t num_edges = 10;

    g.build_from_edges(h_src, h_dst, h_wgt, num_edges);
    g.print_graph();
    std::cout << "Initial edges: " << g.get_edge_num() << std::endl;

    // ============================================================
    // 2. 单边插入/删除
    // ============================================================
    std::cout << "\n========== Test 2: Single insert/remove ==========\n";
    g.insert_edge(0, 5, 99);
    g.insert_edge(3, 7, 50);
    g.insert_edge(10, 11, 77);
    g.remove_edge(0, 1);
    g.remove_edge(5, 6);

    std::cout << "After single insert/remove:\n";
    g.print_graph();
    std::cout << "Total edges: " << g.get_edge_num() << std::endl;
    std::cout << "Degree(0)=" << g.get_node_degree(0)
              << " Degree(3)=" << g.get_node_degree(3)
              << " Degree(10)=" << g.get_node_degree(10) << std::endl;

    // ============================================================
    // 3. 批量插入
    // ============================================================
    std::cout << "\n========== Test 3: Batch insert ==========\n";
    uint_t   b_src[]  = {1, 2, 4, 5, 7, 8, 9};
    uint_t   b_dst[]  = {6, 7, 0, 3, 1, 2, 5};
    uint32_t b_wgt[]  = {11, 22, 33, 44, 55, 66, 77};
    uint64_t b_size   = 7;

    uint_t   *d_src, *d_dst;
    uint32_t *d_wgt;
    CUDA_CHECK(cudaMalloc(&d_src, b_size * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, b_size * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_wgt, b_size * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_src, b_src, b_size * sizeof(uint_t),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, b_dst, b_size * sizeof(uint_t),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgt, b_wgt, b_size * sizeof(uint32_t),  cudaMemcpyHostToDevice));

    g.insert_edge_batch(d_src, d_dst, d_wgt, b_size);
    std::cout << "After batch insert:\n";
    g.print_graph();
    std::cout << "Total edges: " << g.get_edge_num() << std::endl;

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_wgt);

    // ============================================================
    // 4. 批量删除
    // ============================================================
    std::cout << "\n========== Test 4: Batch remove ==========\n";
    uint_t r_src[] = {0, 3, 7, 1};
    uint_t r_dst[] = {2, 4, 1, 6};
    uint64_t r_size = 4;

    uint_t *dr_src, *dr_dst;
    CUDA_CHECK(cudaMalloc(&dr_src, r_size * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&dr_dst, r_size * sizeof(uint_t)));
    CUDA_CHECK(cudaMemcpy(dr_src, r_src, r_size * sizeof(uint_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dr_dst, r_dst, r_size * sizeof(uint_t), cudaMemcpyHostToDevice));

    g.remove_edge_batch(dr_src, dr_dst, r_size);
    std::cout << "After batch remove:\n";
    g.print_graph();
    std::cout << "Total edges: " << g.get_edge_num() << std::endl;

    cudaFree(dr_src); cudaFree(dr_dst);

    g.print_graph_size();

    // ============================================================
    // 5. 大规模性能测试
    // ============================================================
    std::cout << "\n========== Test 5: Performance ==========\n";
    const uint_t LARGE_N = 100000;
    const uint64_t BATCH = 1000000;

    gpu_orion big_g(LARGE_N, /*init_block_cap=*/1024,
                    /*hash_buf_size=*/512, /*slab_pool_sz=*/4096);

    // 用少量初始边建图
    std::vector<uint_t>   init_src(1000), init_dst(1000);
    std::vector<uint32_t> init_wgt(1000);
    std::mt19937 rng(123);
    std::uniform_int_distribution<uint_t> dist_v(0, LARGE_N - 1);
    for (int i = 0; i < 1000; ++i) {
        init_src[i] = dist_v(rng);
        init_dst[i] = dist_v(rng);
        init_wgt[i] = i;
    }
    big_g.build_from_edges(init_src.data(), init_dst.data(), init_wgt.data(), 1000);
    std::cout << "After build, edges=" << big_g.get_edge_num() << "\n";

    // 准备批量插入数据
    std::vector<uint_t>   ins_src(BATCH), ins_dst(BATCH);
    std::vector<uint32_t> ins_wgt(BATCH);
    for (uint64_t i = 0; i < BATCH; ++i) {
        ins_src[i] = dist_v(rng);
        ins_dst[i] = dist_v(rng);
        ins_wgt[i] = (uint32_t)i;
    }

    uint_t   *d_isrc, *d_idst;
    uint32_t *d_iwgt;
    CUDA_CHECK(cudaMalloc(&d_isrc, BATCH * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_idst, BATCH * sizeof(uint_t)));
    CUDA_CHECK(cudaMalloc(&d_iwgt, BATCH * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_isrc, ins_src.data(), BATCH * sizeof(uint_t),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idst, ins_dst.data(), BATCH * sizeof(uint_t),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iwgt, ins_wgt.data(), BATCH * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    cudaEventRecord(start);
    big_g.insert_edge_batch(d_isrc, d_idst, d_iwgt, BATCH);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << "Batch insert " << BATCH << " edges took: " << ms << " ms\n";
    std::cout << "Throughput: " << (BATCH / (ms / 1000.0) / 1e6) << " M edges/s\n";
    std::cout << "Total edges after batch: " << big_g.get_edge_num() << std::endl;

    // 测试批量删除
    cudaEventRecord(start);
    big_g.remove_edge_batch(d_isrc, d_idst, BATCH);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "Batch remove " << BATCH << " edges took: " << ms << " ms\n";
    std::cout << "Throughput: " << (BATCH / (ms / 1000.0) / 1e6) << " M edges/s\n";
    std::cout << "Total edges after remove: " << big_g.get_edge_num() << std::endl;

    cudaFree(d_isrc); cudaFree(d_idst); cudaFree(d_iwgt);
    cudaEventDestroy(start); cudaEventDestroy(stop);

    std::cout << "\nAll tests done.\n";
    return 0;
}