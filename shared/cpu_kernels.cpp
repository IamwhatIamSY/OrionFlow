#include "cpu_kernels.h"
#include "globals.hpp"
#include "pma.h"
#include <vector>
#include <algorithm>
#include <atomic>
#include <omp.h>

void bfs_pma_cpu(PMA* cpu_pma, uint num_nodes, bool& finished, bool* frontier_in, bool* frontier_out, uint* h_distances_cpu) {
    bool found_new = false;
    
    // 使用 OpenMP 并行遍历所有节点，通过 reduction 子句来安全地更新标志
    #pragma omp parallel for reduction(||:finished)
    for (uint u = 0; u < num_nodes; ++u) {
        // 只处理在当前前沿中的节点
        if (frontier_in[u]) {
            uint my_dist = h_distances_cpu[u];
            
            // --- 直接访问 PMA 内部数据结构来遍历邻居 ---
            if (u < cpu_pma->nodes.size()) {
                uint64_t start_index = cpu_pma->nodes[u].beginning + 1;
                uint64_t end_index = cpu_pma->nodes[u].end;

                for (uint64_t j = start_index; j < end_index; ++j) {
                    uint32_t v = cpu_pma->edges.dests[j];

                    if (v != NULL_VAL) {
                        uint new_dist = my_dist + 1;
                        uint expected = h_distances_cpu[v];
                        // 当找到更短的路径时，通过 CAS 循环安全地更新距离
                        while (new_dist < expected) {
                            if (std::atomic_compare_exchange_weak(
                                reinterpret_cast<std::atomic<unsigned int>*>(&h_distances_cpu[v]),
                                &expected, 
                                new_dist
                            )) {
                                frontier_out[v] = true;
                                found_new = true;
                                break; // 更新成功，跳出 CAS 循环
                            }
                        }
                    }
                }
            }
        }
    }

    // 如果本层发现了新节点，则将外部传入的 finished 置为 false（代表尚未完结，继续 external 的 while(!finished) 大循环）
    if (found_new) {
        finished = false;
    }
}