#ifndef GRAPHIO_CUH
#define GRAPHIO_CUH

#include "globals.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <cstdio>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm> 
#include <thrust/host_vector.h>

// 极速解析正整数
inline void fast_parse(const char*& p, uint& out) {
    out = 0;
    while (*p >= '0' && *p <= '9') {
        out = out * 10 + (*p - '0');
        ++p;
    }
}

// 用于排序的比较函数
// 注意：Thrust 或 std::sort 需要知道如何比较 Edge
struct EdgeComparator {
    bool operator()(const Edge& a, const Edge& b) const {
        if (a.source != b.source) return a.source < b.source;
        return a.end < b.end;
    }
};

void load_data(const char *file_path, thrust::host_vector<Edge> &Edges,
        uint64_t &num_nodes, ull &num_edges, bool is_undirected = false,
        std::vector<uint64_t>* vertex_map = nullptr) {

    int fd = open(file_path, O_RDONLY);
    if (fd == -1) {
        printf("Open graph file failed.\n");
        exit(0);
    }

    struct stat sb;
    fstat(fd, &sb);
    size_t file_size = sb.st_size;

    // 将整个文件映射到物理内存
    const char *map_start = (const char *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map_start == MAP_FAILED) {
        printf("mmap failed.\n");
        close(fd);
        exit(0);
    }

    //修复小文件重复读图：如果文件过小，强制使用 1 个线程
    int max_threads = omp_get_max_threads();
    int num_threads = (file_size < max_threads * 64) ? 1 : max_threads;
    // std::cout << "Using " << num_threads << " threads to load graph data." << std::endl;

    // Count first, then parse directly into the final array.  Keeping a full
    // per-thread edge copy makes multi-billion-edge inputs exceed host memory.
    std::vector<uint64_t> thread_edge_counts(num_threads, 0);
    std::vector<uint> thread_max_node(num_threads, 0);

    // First pass: count valid edges and discover the vertex range.
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        size_t chunk_size = file_size / num_threads;
        size_t start_idx = tid * chunk_size;
        size_t end_idx = (tid == num_threads - 1) ? file_size : (tid + 1) * chunk_size;

        const char *p = map_start + start_idx;
        const char *end = map_start + end_idx;

        // 对齐行首：如果不是第一个块，跳过当前行剩余部分
        if (start_idx != 0) {
            while (p < map_start + file_size && *p != '\n') ++p;
            if (p < map_start + file_size) ++p;
        }
        
        // 对齐行尾：如果不是最后一个块，找到当前行的结尾
        if (tid != num_threads - 1) {
            while (end < map_start + file_size && *end != '\n') ++end;
            if (end < map_start + file_size) ++end;
        } else {
            end = map_start + file_size;
        }

        uint max_node_local = 0;
        uint64_t edge_count_local = 0;
        uint x, y;

        while (p < end) {
            // 跳过空白字符
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
            if (p >= end) break;

            // 跳过注释
            if (*p == '#' || *p == '%') {
                while (p < end && *p != '\n') ++p;
                continue;
            }

            // 解析源节点
            if (*p >= '0' && *p <= '9') {
                fast_parse(p, x);
                
                // 跳过中间分隔符
                while (p < end && (*p == ' ' || *p == '\t')) ++p;
                
                // 解析目标节点
                if (p < end && *p >= '0' && *p <= '9') {
                    fast_parse(p, y);
                    
                    edge_count_local += is_undirected ? 2 : 1;
                    if (x > max_node_local) max_node_local = x;
                    if (y > max_node_local) max_node_local = y;
                }
            }
            
            // 跳过行尾剩余字符直到换行
            while (p < end && *p != '\n') ++p;
        }
        thread_edge_counts[tid] = edge_count_local;
        thread_max_node[tid] = max_node_local;
    }

    // 计算全局最大节点号和总边数
    uint64_t global_max_node = 0;
    std::vector<uint64_t> offsets(num_threads + 1, 0);
    
    for (int t = 0; t < num_threads; ++t) {
        if (thread_max_node[t] > global_max_node) {
            global_max_node = thread_max_node[t];
        }
        offsets[t + 1] = offsets[t] + thread_edge_counts[t];
    }

    num_nodes = global_max_node + 1;
    num_edges = offsets.back();

    // 调整最终输出向量的大小
    Edges.resize(num_edges);

    // 获取底层指针以便快速拷贝
    Edge* raw_edges = thrust::raw_pointer_cast(Edges.data());

    // Second pass: every thread writes into its precomputed disjoint range.
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        size_t chunk_size = file_size / num_threads;
        size_t start_idx = tid * chunk_size;
        size_t end_idx = (tid == num_threads - 1) ? file_size : (tid + 1) * chunk_size;
        const char *p = map_start + start_idx;
        const char *end = map_start + end_idx;

        if (start_idx != 0) {
            while (p < map_start + file_size && *p != '\n') ++p;
            if (p < map_start + file_size) ++p;
        }
        if (tid != num_threads - 1) {
            while (end < map_start + file_size && *end != '\n') ++end;
            if (end < map_start + file_size) ++end;
        } else {
            end = map_start + file_size;
        }

        uint64_t write_pos = offsets[tid];
        uint x, y;
        while (p < end) {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
            if (p >= end) break;
            if (*p == '#' || *p == '%') {
                while (p < end && *p != '\n') ++p;
                continue;
            }
            if (*p >= '0' && *p <= '9') {
                fast_parse(p, x);
                while (p < end && (*p == ' ' || *p == '\t')) ++p;
                if (p < end && *p >= '0' && *p <= '9') {
                    fast_parse(p, y);
                    raw_edges[write_pos++] = {x, y};
                    if (is_undirected) raw_edges[write_pos++] = {y, x};
                }
            }
            while (p < end && *p != '\n') ++p;
        }
    }

    munmap((void *)map_start, file_size);
    close(fd);

    bool already_sorted = true;
    #pragma omp parallel for num_threads(num_threads) reduction(&&:already_sorted)
    for (uint64_t i = 1; i < num_edges; ++i) {
        already_sorted = already_sorted && !EdgeComparator()(raw_edges[i], raw_edges[i - 1]);
    }

    printf("Sorting %llu edges by source AND destination node (Parallel Merge Sort)...\n", num_edges);

    if (num_edges > 0 && !already_sorted) {
        // 2. OpenMP 并行分块排序
        // 注意：std::sort 不是线程安全的，所以必须对不相交的区间进行操作
        size_t chunk_size = (num_edges + num_threads - 1) / num_threads;
        
        #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
        for (int i = 0; i < num_threads; ++i) {
            size_t start = i * chunk_size;
            size_t end = std::min(start + chunk_size, (size_t)num_edges);
            if (start < end) {
                std::sort(raw_edges + start, raw_edges + end, EdgeComparator());
            }
        }

        // 3. OpenMP 并行归并已排序的块
        // 这种并行归并排序对于大规模数据非常有效
        size_t merge_step = chunk_size;
        while (merge_step < num_edges) {
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
            for (size_t i = 0; i < num_edges; i += 2 * merge_step) {
                size_t mid = std::min(i + merge_step, (size_t)num_edges);
                size_t end = std::min(i + 2 * merge_step, (size_t)num_edges);
                
                if (mid < end) {
                    // std::inplace_merge 需要双向迭代器，指针满足要求
                    std::inplace_merge(raw_edges + i, raw_edges + mid, raw_edges + end, EdgeComparator());
                }
            }
            merge_step *= 2;
        }
    }

    printf(already_sorted ? "Input already sorted; sorting skipped.\n" : "Sorting finished.\n");
    printf("Graph file is loaded. node_num: %llu, Total edges in memory: %llu\n",
           (unsigned long long)num_nodes, (unsigned long long)num_edges);
}

#endif	//	GRAPHIO_CUH
