#pragma once

#include "pma.h"
// 前向声明 PMA 类，避免在头文件中包含完整的 pma.h
class PMA;

void bfs_pma_cpu(PMA* cpu_pma, uint num_nodes, bool& finished, bool* frontier_in, bool* frontier_out, uint* h_distances_cpu);