#include "cpu_orion.hpp"
#include <iostream>
#include <chrono>
#include <random>
#include <omp.h>

int main() {
    std::cout << "OpenMP threads: " << omp_get_max_threads() << std::endl;

    uint_t n = 16;
    orion g(n, 32, 16);

    uint_t  src[]    = {0,0,1,2,3,4,5,6,7,8};
    uint_t  dst[]    = {1,2,2,3,4,5,6,7,8,9};
    uint32_t wgt[]   = {1,2,3,4,5,6,7,8,9,10};
    g.build_from_edges(src, dst, wgt, 10);

    g.print_graph();

    g.insert_edge(0, 5, 99);
    g.insert_edge(3, 7, 50);
    g.remove_edge(0, 1);

    std::cout << "\n--- After single insert/remove ---\n";
    g.print_graph();

    uint_t  bsrc[]   = {1,2,4,5};
    uint_t  bdst[]   = {6,7,0,3};
    uint32_t bwgt[]  = {11,22,33,44};
    g.insert_edge_batch(bsrc, bdst, bwgt, 4);

    uint_t  rsrc[]   = {0,3};
    uint_t  rdst[]   = {2,4};
    g.remove_edge_batch(rsrc, rdst, 2);

    std::cout << "\n--- After batch insert/remove ---\n";
    g.print_graph();
    g.print_graph_size();

    std::cout << "\nTotal edges: " << g.get_edge_num() << std::endl;

    // 性能测试
    std::cout << "\n--- Performance test ---\n";
    const uint64_t BATCH = 100000;
    std::vector<uint_t> isrc(BATCH), idst(BATCH);
    std::vector<uint32_t> iwgt(BATCH);
    std::mt19937 rng(42);
    std::uniform_int_distribution<uint_t> dist(0, n-1);
    for (uint64_t i = 0; i < BATCH; ++i) {
        isrc[i] = dist(rng);
        idst[i] = dist(rng);
        iwgt[i] = i;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    g.insert_edge_batch(isrc.data(), idst.data(), iwgt.data(), BATCH);
    auto t2 = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    std::cout << "Inserted " << BATCH << " edges in " << ms << " ms\n";
    std::cout << "Edges after batch: " << g.get_edge_num() << std::endl;

    return 0;
}