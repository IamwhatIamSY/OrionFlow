#include "partitioner.cuh"
#include "gpu_error_check.cuh"
#include <vector>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <cstdio> // for printf
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

// 辅助宏：如果指针非空且需要重新分配大小，则释放并重置
#define REALLOC_PINNED(ptr, new_size, type) \
    do { \
        if (ptr != nullptr) { \
            /* 这里简单起见，如果大小变化较大则重新分配。实际生产中可保留大块内存避免频繁alloc */ \
            cudaFreeHost(ptr); \
            ptr = nullptr; \
        } \
        if (new_size > 0) { \
            gpuErrorcheck(cudaMallocHost((void**)&ptr, (new_size) * sizeof(type))); \
        } \
    } while(0)

#define REALLOC_DEVICE(ptr, new_size, type) \
    do { \
        if (ptr != nullptr) { \
            cudaFree(ptr); \
            ptr = nullptr; \
        } \
        if (new_size > 0) { \
            gpuErrorcheck(cudaMalloc((void**)&ptr, (new_size) * sizeof(type))); \
        } \
    } while(0)

Partitioner::Partitioner(uint total_num_nodes)
{
    this->num_nodes = total_num_nodes;
    this->use_CPU = false;
    this->use_GPU = false;
    this->num_coldUpdates = 0;
    this->num_hotUpdates = 0;
    this->d_hotBuffer_count = 0;
    this->d_coldBuffer_count = 0;
    this->hotBuffer_count = 0;
    this->coldBuffer_count = 0;
    this->max_hot_edges = 0;
    this->hot_edge_capacity = 0;

    // 初始化所有指针为空
    this->hotBuffer = nullptr;
    this->coldBuffer = nullptr;
    this->hotUpdateBuffer = nullptr;

    this->coldUpdateBuffer = nullptr;
    
    this->d_hotBuffer = nullptr;
    this->d_coldBuffer = nullptr;

    this->hotNodes = nullptr;
    this->d_hotNodes = nullptr;

    // 【关键】一次性分配最大可能的显存
    // 注意：1亿条 Edge，假设 Edge 是 8字节 (uint src, uint dst)，则需要 ~800MB 显存。
    size_t max_bytes = MAX_BUFFER_EDGES * sizeof(Edge);
    
    printf("Allocating max GPU hot buffer, GPU cold buffer, CPU hot pinned buffer, CPU cold pinned buffer for %llu edges (%.2f GB)...\n", 
           (unsigned long long)MAX_BUFFER_EDGES, max_bytes / (1024.0 * 1024.0 * 1024.0));
           
    gpuErrorcheck(cudaMalloc((void**)&this->d_hotBuffer, max_bytes));
    gpuErrorcheck(cudaMalloc((void**)&this->d_coldBuffer, max_bytes));
    gpuErrorcheck(cudaMallocHost((void**)&this->hotBuffer, max_bytes));
    gpuErrorcheck(cudaMallocHost((void**)&this->hotBuffer, max_bytes));

    // 初始化流
    gpuErrorcheck(cudaStreamCreate(&this->stream));

    // 预分配 hotNodes (主机锁页)，因为大小固定为 num_nodes
    gpuErrorcheck(cudaMallocHost((void**)&this->hotNodes, this->num_nodes * sizeof(bool)));
    
    // 预分配 d_hotNodes (设备), 大小固定
    gpuErrorcheck(cudaMalloc((void**)&this->d_hotNodes, this->num_nodes * sizeof(bool)));
}

Partitioner::~Partitioner()
{
    // --- 释放 Host 内存 ---
    
    // 1. 锁页内存 (Pinned Memory) -> 必须用 cudaFreeHost
    if (this->hotBuffer)       cudaFreeHost(this->hotBuffer);
    if (this->coldBuffer)      cudaFreeHost(this->coldBuffer);
    if (this->hotUpdateBuffer) cudaFreeHost(this->hotUpdateBuffer);
    if (this->hotNodes)        cudaFreeHost(this->hotNodes);

    // 2. 普通内存 (Pageable Memory) -> 用 free
    if (this->coldUpdateBuffer) free(this->coldUpdateBuffer);

    // --- 释放 Device 内存 ---
    if (this->d_hotBuffer)     cudaFree(this->d_hotBuffer);
    if (this->d_coldBuffer)    cudaFree(this->d_coldBuffer);
    if (this->d_hotNodes)      cudaFree(this->d_hotNodes);
}

// 在 Partitioner 类中的实现
void Partitioner::computeEdgeCapacity() {
    // 1. 获取GPU剩余显存大小
    size_t free_memory_bytes = getGPUFreememory();
    
    if (free_memory_bytes == 0) {
        printf("Warning: Failed to get GPU free memory, using default capacity\n");
        return;
    }
    
    // 2. 计算可用于存储边的显存大小（剩余显存 × 使用比例）
    size_t available_for_edges = static_cast<size_t>(free_memory_bytes * GPU_MEMORY_USAGE_RATIO * density_lower_root) / 2; // key和value各占一半
    size_t max_for_edges = static_cast<size_t>(free_memory_bytes * GPU_MEMORY_USAGE_RATIO * density_upper_root) / 2;

    // 3. 根据可用显存计算可以存储的边数
    hot_edge_capacity = available_for_edges / BYTES_PER_EDGE; 
    max_hot_edges = max_for_edges / BYTES_PER_EDGE;

    printf("GPU Memory Info: Free = %.2f MB, Computed edge capacity based on GPU memory: %llu edges (%.2f MB), max hot edges = %llu (%.2f MB)\n", 
           free_memory_bytes / 1024.0 / 1024.0, hot_edge_capacity, available_for_edges / (1024.0 * 1024.0), 
           max_hot_edges, max_for_edges / (1024.0 * 1024.0));
    
}

void Partitioner::get_hotNodes(const thrust::host_vector<Edge>& edges)
{
    if (edges.empty()) {
        // 如果没有边，所有节点都设为冷节点 (false)
        std::fill(this->hotNodes, this->hotNodes + this->num_nodes, false);
        gpuErrorcheck(cudaMemset(this->d_hotNodes, 0, this->num_nodes * sizeof(bool)));
    }

    // --- 步骤 1: 计算每个顶点的出度 ---
    std::vector<uint> out_degrees(this->num_nodes, 0);
    
    for (const auto& e : edges) {
        if (e.source < this->num_nodes) {
            out_degrees[e.source]++;
        }
    }

    // --- 步骤 2: 根据出度排序顶点 ---
    std::vector<uint> vertex_indices(this->num_nodes);
    std::iota(vertex_indices.begin(), vertex_indices.end(), 0);
    
    // 降序排列：出度大的优先放入 GPU (Hot)
    std::sort(vertex_indices.begin(), vertex_indices.end(),
              [&](uint a, uint b) { 
                  return out_degrees[a] > out_degrees[b]; 
              });

    // --- 步骤 3: 确定 Hot Nodes (GPU 节点) ---
    // 重置 hotNodes 数组，默认全为 false (Cold)
    std::fill(this->hotNodes, this->hotNodes + this->num_nodes, false);
    
    uint current_hot_edges = 0;

    computeEdgeCapacity();
    
    for (uint vid : vertex_indices) {
        // 如果当前顶点出度为0，后续顶点出度也为0，直接退出
        if (out_degrees[vid] == 0) break;

        // 贪心策略：如果加入该顶点的所有出边后不超过 GPU 容量限制
        if (current_hot_edges + out_degrees[vid] <= hot_edge_capacity) {
            this->hotNodes[vid] = true;
            current_hot_edges += out_degrees[vid];
        } else {
            // 一旦超过容量，停止添加新的热节点
            break; 
        }
    }

    // --- 步骤 4: 同步 d_hotNodes 到设备端 ---
    gpuErrorcheck(cudaMemcpy(this->d_hotNodes, 
                             this->hotNodes, 
                             this->num_nodes * sizeof(bool), 
                             cudaMemcpyHostToDevice));

    this->num_hotUpdates = current_hot_edges;
    this->num_coldUpdates = static_cast<uint>(edges.size()) - current_hot_edges;
}

void Partitioner::partition(const thrust::host_vector<Edge>& edges)
{
    uint total_edges = static_cast<uint>(edges.size());
    if (total_edges == 0) {
        printf("No edges to partition.\n");
        return;
    }
    
    get_hotNodes(edges);
    printf("Calculated %llu edges for GPU (Hot) and %llu edges for CPU (Cold) based on hotNodes.\n", this->num_hotUpdates, this->num_coldUpdates);

    // --- 步骤 4: 分流边到临时容器 ---
    std::vector<Edge> cpu_edges_temp;
    std::vector<Edge> gpu_edges_temp;
    
    cpu_edges_temp.reserve(this->num_coldUpdates);
    gpu_edges_temp.reserve(this->num_hotUpdates);

    for (const auto& e : edges) {
        if (this->hotNodes[e.source]) {
            gpu_edges_temp.push_back(e); // 热边
        } else {
            cpu_edges_temp.push_back(e); // 冷边
        }
    }

    uint cpu_edge_count = static_cast<uint>(cpu_edges_temp.size());
    uint gpu_edge_count = static_cast<uint>(gpu_edges_temp.size());

    printf("Partition Result: Hot Edges (GPU Target) = %u, Cold Edges (CPU) = %u\n", gpu_edge_count, cpu_edge_count);

    // --- 步骤 5: 分配内存并拷贝到 Update Buffers ---
    
    // 5.1 处理冷边 -> coldUpdateBuffer (普通主机内存)
    if (cpu_edge_count > 0) {
        this->use_CPU = true;
        // 释放旧内存
        if (this->coldUpdateBuffer) {
            free(this->coldUpdateBuffer);
            this->coldUpdateBuffer = nullptr;
        }
        
        // 分配普通内存
        this->coldUpdateBuffer = (Edge*)malloc(cpu_edge_count * sizeof(Edge));
        if (!this->coldUpdateBuffer) throw std::bad_alloc();
        
        // 拷贝数据
        memcpy(this->coldUpdateBuffer, cpu_edges_temp.data(), cpu_edge_count * sizeof(Edge));
    } else {
        if (this->coldUpdateBuffer) { free(this->coldUpdateBuffer); this->coldUpdateBuffer = nullptr; }
    }

    // 5.2 处理热边 -> hotUpdateBuffer (【关键】锁页内存 Pinned Memory)
    if (gpu_edge_count > 0) {
        this->use_GPU = true;
        // 释放旧的锁页内存
        if (this->hotUpdateBuffer) {
            cudaFreeHost(this->hotUpdateBuffer);
            this->hotUpdateBuffer = nullptr;
        }
        
        // 使用 cudaMallocHost 分配锁页内存,这样之后可以使用 cudaMemcpyAsync 直接从此缓冲区传输到 GPU
        gpuErrorcheck(cudaMallocHost((void**)&this->hotUpdateBuffer, gpu_edge_count * sizeof(Edge)));
        
        // 拷贝数据到锁页内存
        memcpy(this->hotUpdateBuffer, gpu_edges_temp.data(), gpu_edge_count * sizeof(Edge));

        // 注意：此时数据已在 Host 端的锁页内存中，尚未拷贝到 GPU Device 内存
        // d_hotBuffer 暂时不需要分配，直到你真正执行传输操作
    } else {
        if (this->hotUpdateBuffer) { 
            cudaFreeHost(this->hotUpdateBuffer); 
            this->hotUpdateBuffer = nullptr; 
        }
    }
    
    printf("Data stored in UpdateBuffers. Hot edges are in Pinned Memory, ready for async transfer.\n");
}

/**
 * @brief 将热边从 Host Pinned Memory 异步传输到 GPU Device Memory
 * @param edge_count 需要传输的边数 (通常由 get_hotNodes 返回)
 */
void Partitioner::transferHotEdgesToGPU(ull edge_count) {

    if (this->d_hotBuffer_count + edge_count > MAX_BUFFER_EDGES) {
        throw std::runtime_error("Error: Appending edges exceeds GPU buffer capacity!");
    }
    
    Edge* target_ptr = this->d_hotBuffer + this->d_hotBuffer_count;
    // 3. 执行异步拷贝
    // 从 host 的 hotUpdateBuffer 拷贝到 device 的 d_hotBuffer 的末尾
    gpuErrorcheck(cudaMemcpyAsync(target_ptr, 
                                  this->hotUpdateBuffer, 
                                  edge_count * sizeof(Edge), 
                                  cudaMemcpyHostToDevice, 
                                  this->stream));

    // 4. 更新计数器
    this->d_hotBuffer_count += edge_count;
}

/**
 * @brief 等待传输完成并同步
 * 在启动使用 d_hotBuffer 的 Kernel 之前调用，或者在 Kernel 启动时指定同一个 stream
 */
void Partitioner::syncTransfer() {
    gpuErrorcheck(cudaStreamSynchronize(this->stream));
}

/*
void Partitioner::update(const thrust::host_vector<Edge>& edges)
{
    // 2) 根据 hotNodes 分区
    std::vector<Edge> cpu_edges_temp;
    std::vector<Edge> gpu_edges_temp;
    
    cpu_edges_temp.reserve(edges.size());
    gpu_edges_temp.reserve(edges.size());

    for (const auto& e : edges) {
        if (this->hotNodes[e.source]) {
            gpu_edges_temp.push_back(e); // 热边
        } else {
            cpu_edges_temp.push_back(e); // 冷边
        }
    }

    uint cpu_edge_count = static_cast<uint>(cpu_edges_temp.size());
    uint gpu_edge_count = static_cast<uint>(gpu_edges_temp.size());
    this->num_hotUpdates = cpu_edge_count;
    this->num_coldUpdates = gpu_edge_count;

    printf("Allocating update memory: GPU Edges = %u, CPU Edges = %u\n", this->num_hotUpdates, this->num_coldUpdates);
    
    // 5.1 处理冷边 -> coldUpdateBuffer (普通主机内存)
    if (cpu_edge_count > 0) {
        // 释放旧内存
        if (this->coldUpdateBuffer) {
            free(this->coldUpdateBuffer);
            this->coldUpdateBuffer = nullptr;
        }
        
        // 分配普通内存
        this->coldUpdateBuffer = (Edge*)malloc(cpu_edge_count * sizeof(Edge));
        if (!this->coldUpdateBuffer) throw std::bad_alloc();
        
        // 拷贝数据
        memcpy(this->coldUpdateBuffer, cpu_edges_temp.data(), cpu_edge_count * sizeof(Edge));
    } else {
        if (this->coldUpdateBuffer) { free(this->coldUpdateBuffer); this->coldUpdateBuffer = nullptr; }
    }

    // 5.2 处理热边 -> hotUpdateBuffer (【关键】锁页内存 Pinned Memory)
    if (gpu_edge_count > 0) {
        // 释放旧的锁页内存
        if (this->hotUpdateBuffer) {
            cudaFreeHost(this->hotUpdateBuffer);
            this->hotUpdateBuffer = nullptr;
        }
        
        // 使用 cudaMallocHost 分配锁页内存,这样之后可以使用 cudaMemcpyAsync 直接从此缓冲区传输到 GPU
        gpuErrorcheck(cudaMallocHost((void**)&this->hotUpdateBuffer, gpu_edge_count * sizeof(Edge)));
        
        // 拷贝数据到锁页内存
        memcpy(this->hotUpdateBuffer, gpu_edges_temp.data(), gpu_edge_count * sizeof(Edge));

        // 注意：此时数据已在 Host 端的锁页内存中，尚未拷贝到 GPU Device 内存
        // d_hotBuffer 暂时不需要分配，直到你真正执行传输操作
    } else {
        if (this->hotUpdateBuffer) { 
            cudaFreeHost(this->hotUpdateBuffer); 
            this->hotUpdateBuffer = nullptr; 
        }
    }
    
    printf("Data stored in UpdateBuffers. Hot edges are in Pinned Memory, ready for async transfer.\n");
} */

__global__ void copyDemotedEdgesFromGPMAKernel(
    uint num_nodes,
    GPMA gpma, 
    const bool* __restrict__ d_demotedMask,
    Edge* d_coldBuffer,
    ull* d_coldBuffer_count,
    KEY_TYPE KEY_NONE,
    VALUE_TYPE VALUE_NONE
)
{
    uint u = blockDim.x * blockIdx.x + threadIdx.x;
    
    if (u >= num_nodes) return;
    if (!d_demotedMask[u]) return;
    
    SIZE_TYPE start_idx = gpma.row_offset[u];
    SIZE_TYPE end_idx = gpma.row_offset[u + 1];
    
    for (SIZE_TYPE idx = start_idx; idx < end_idx; ++idx) {
        KEY_TYPE key = gpma.keys[idx];
        VALUE_TYPE val = gpma.values[idx];
        
        if (key == KEY_NONE || val == VALUE_NONE) continue;
        
        uint v = (uint)(key & 0xFFFFFFFF);
        
        Edge e;
        e.source = u;
        e.end = v;
        
        uint write_idx = atomicAdd(d_coldBuffer_count, 1);
        
        if (write_idx < MAX_BUFFER_EDGES) {
            d_coldBuffer[write_idx] = e;
        }
    }
}

void Partitioner::copyGPMAEdgesToColdBuffer(
    GPMA &gpma, 
    uint num_nodes,
    const std::vector<bool>& nodes_to_demote
)
{
    // --- 2. 将降级掩码拷贝到设备 ---
    thrust::device_vector<bool> d_demotedMask(num_nodes);
    for (uint i = 0; i < num_nodes; i++) {
        d_demotedMask[i] = nodes_to_demote[i];
    }
    
    // --- 3. 分配临时设备计数器 ---
    // uint* d_migrated_count;
    // uint h_migrated_count = 0;
    // gpuErrorcheck(cudaMalloc(&d_migrated_count, sizeof(uint)));
    // gpuErrorcheck(cudaMemset(d_migrated_count, 0, sizeof(uint)));
    
    // --- 4. 启动Kernel ---
    int blockSize = 256;
    int gridSize = (num_nodes + blockSize - 1) / blockSize;
    gridSize = std::min(gridSize, 1024);
    
    copyDemotedEdgesFromGPMAKernel<<<gridSize, blockSize, 0, this->stream>>>(
        num_nodes,
        gpma, 
        thrust::raw_pointer_cast(d_demotedMask.data()),
        this->d_coldBuffer,
        &this->d_coldBuffer_count,
        KEY_NONE,
        VALUE_NONE
    );
    
    gpuErrorcheck(cudaStreamSynchronize(this->stream));
    // gpuErrorcheck(cudaMemcpy(&h_migrated_count, d_migrated_count, sizeof(uint), cudaMemcpyDeviceToHost));
    
    printf("[copyGPMAEdgesToColdBuffer] Migrated %llu GPMA edges to d_coldBuffer\n",
          this->d_coldBuffer_count);
    
    // --- 5. 清理 ---
    // gpuErrorcheck(cudaFree(d_migrated_count));
    
    // --- 6. 清零被降级顶点的 gpu_edge_count_per_node ---
}

void Partitioner::update(GPMA &gpma, uint num_nodes, const thrust::host_vector<Edge>& edges)
{
    // ========== 阶段 0: 根据当前 hotNodes 预分区新边流 ==========
    std::vector<Edge> cpu_edges_temp;
    std::vector<Edge> gpu_edges_temp;
    
    cpu_edges_temp.reserve(edges.size());
    gpu_edges_temp.reserve(edges.size());

    for (const auto& e : edges) {
        if (e.source < this->num_nodes && this->hotNodes[e.source]) {
            gpu_edges_temp.push_back(e);
        } else {
            cpu_edges_temp.push_back(e);
        }
    }

    uint proposed_gpu_new = static_cast<uint>(gpu_edges_temp.size());
    uint current_gpu_edges = this->d_hotBuffer_count;
    uint proposed_total_gpu = current_gpu_edges + proposed_gpu_new;

    printf("[Update Check] Current GPU edges: %u, New hot edges: %u, Proposed total: %u, Max allowed: %llu, Capacity target: %llu\n",
           current_gpu_edges, proposed_gpu_new, proposed_total_gpu, this->max_hot_edges, this->hot_edge_capacity);

    // ========== 阶段 1: 超限检查与回滚（仅基于现有GPMA边） ==========
    
    if (proposed_total_gpu > this->max_hot_edges) {
        printf("[Rollback] Proposed total (%u) exceeds max_hot_edges (%llu). Rolling back based on existing GPMA edges...\n", 
               proposed_total_gpu, this->max_hot_edges);
        
        // --- 1.1 收集当前热顶点及其在GPMA中的边数 ---
        std::vector<std::pair<uint, uint>> hot_nodes_with_count; // (vid, count)
        for (uint i = 0; i < this->num_nodes; i++) {
            if (this->hotNodes[i] && gpma.get_degree(i) > 0) {
                hot_nodes_with_count.push_back({i, gpma.get_degree(i)});
            }
        }
        
        // --- 1.2 按GPMA现有边数升序排列，贪心移除 ---
        std::sort(hot_nodes_with_count.begin(), hot_nodes_with_count.end(),
                  [](const auto& a, const auto& b) {
                      return a.second < b.second;
                  });
        
        // 目标：让 (current_gpu_edges - removed) + proposed_gpu_new <= hot_edge_capacity
        // 即 removed >= current_gpu_edges + proposed_gpu_new - hot_edge_capacity
        uint excess = (proposed_total_gpu > this->hot_edge_capacity) 
                      ? (proposed_total_gpu - this->hot_edge_capacity) 
                      : 0;
        uint removed_edges = 0;
        std::vector<bool> nodes_to_demote(this->num_nodes, false);
        
        for (const auto& [vid, count] : hot_nodes_with_count) {
            if (removed_edges >= excess) break;
            
            nodes_to_demote[vid] = true;
            removed_edges += count;
            
            printf("[Rollback] Demoting vertex %u (existing GPMA edges: %u). Cumulative removed: %u\n",
                   vid, count, removed_edges);
        }
        
        // --- 1.3 更新 hotNodes ---
        uint demoted_count = 0;
        for (uint i = 0; i < this->num_nodes; i++) {
            if (nodes_to_demote[i]) {
                this->hotNodes[i] = false;
                demoted_count++;
            }
        }
        printf("[Rollback] Demoted %u vertices. Removed %u existing edges from GPU.\n", demoted_count, removed_edges);
        
        // 同步到设备
        gpuErrorcheck(cudaMemcpy(this->d_hotNodes,
                                 this->hotNodes,
                                 this->num_nodes * sizeof(bool),
                                 cudaMemcpyHostToDevice));
        
        // --- 1.4 将GPMA中降级顶点的边拷贝到 d_coldBuffer ---
        copyGPMAEdgesToColdBuffer(gpma, num_nodes, nodes_to_demote);
        
        // --- 1.5 【关键】重新分类新边流（基于更新后的 hotNodes）---
        cpu_edges_temp.clear();
        gpu_edges_temp.clear();
        cpu_edges_temp.reserve(edges.size());
        gpu_edges_temp.reserve(edges.size());
        
        for (const auto& e : edges) {
            if (e.source < this->num_nodes && this->hotNodes[e.source]) {
                gpu_edges_temp.push_back(e);
            } else {
                cpu_edges_temp.push_back(e);
            }
        }
        
        uint final_gpu_new = static_cast<uint>(gpu_edges_temp.size());
        uint final_total = (current_gpu_edges - removed_edges) + final_gpu_new;
        printf("[Rollback] After rollback: GPU will have %u edges (existing: %u, new: %u, target <= %llu)\n",
               final_total, current_gpu_edges - removed_edges, final_gpu_new, this->hot_edge_capacity);
    }

    // ========== 阶段 2: 分配 Update Buffers ==========
    
    uint cpu_edge_count = static_cast<uint>(cpu_edges_temp.size());
    uint gpu_edge_count = static_cast<uint>(gpu_edges_temp.size());
    
    this->num_hotUpdates = gpu_edge_count;
    this->num_coldUpdates = cpu_edge_count;

    printf("Allocating update memory: GPU Edges = %llu, CPU Edges = %llu\n", 
           this->num_hotUpdates, this->num_coldUpdates);
    
    // 冷边 -> 普通内存
    if (cpu_edge_count > 0) {
        if (this->coldUpdateBuffer) {
            free(this->coldUpdateBuffer);
            this->coldUpdateBuffer = nullptr;
        }
        this->coldUpdateBuffer = (Edge*)malloc(cpu_edge_count * sizeof(Edge));
        if (!this->coldUpdateBuffer) throw std::bad_alloc();
        memcpy(this->coldUpdateBuffer, cpu_edges_temp.data(), cpu_edge_count * sizeof(Edge));
    } else {
        if (this->coldUpdateBuffer) { 
            free(this->coldUpdateBuffer); 
            this->coldUpdateBuffer = nullptr; 
        }
    }

    // 热边 -> 锁页内存
    if (gpu_edge_count > 0) {
        if (this->hotUpdateBuffer) {
            cudaFreeHost(this->hotUpdateBuffer);
            this->hotUpdateBuffer = nullptr;
        }
        gpuErrorcheck(cudaMallocHost((void**)&this->hotUpdateBuffer, gpu_edge_count * sizeof(Edge)));
        memcpy(this->hotUpdateBuffer, gpu_edges_temp.data(), gpu_edge_count * sizeof(Edge));
    } else {
        if (this->hotUpdateBuffer) { 
            cudaFreeHost(this->hotUpdateBuffer); 
            this->hotUpdateBuffer = nullptr; 
        }
    }
    
    printf("Data stored in UpdateBuffers. Hot edges are in Pinned Memory, ready for async transfer.\n");
}

void Partitioner::free_hotUpdateBuffer()
{
    printf("Releasing hotUpdateBuffer to free memory...\n");

    if (this->hotUpdateBuffer) {
        gpuErrorcheck(cudaFreeHost(this->hotUpdateBuffer));
        this->hotUpdateBuffer = nullptr;
    }
    printf("hotUpdateBuffer released successfully.\n");
}

void Partitioner::free_coldUpdateBuffer()
{
    printf("Releasing coldUpdateBuffer to free memory...\n");

    if (this->coldUpdateBuffer) {
        free(this->coldUpdateBuffer);
        this->coldUpdateBuffer = nullptr;
    }
    
    printf("coldUpdateBuffer released successfully.\n");
}

size_t Partitioner::get_cpu_size() {
    // 计算hotbuffer、coldbuffer、updatebuffers的总大小
    size_t hotbuffer_size = this->hotBuffer ? MAX_BUFFER_EDGES * sizeof(Edge) : 0;
    size_t coldbuffer_size = this->coldBuffer ? MAX_BUFFER_EDGES * sizeof(Edge) : 0;
    size_t hotUpdateBuffer_size = this->hotUpdateBuffer ? this->num_hotUpdates * sizeof(Edge) : 0;
    size_t coldUpdateBuffer_size = this->coldUpdateBuffer ? this->num_coldUpdates * sizeof(Edge) : 0;
    return hotbuffer_size + coldbuffer_size + hotUpdateBuffer_size + coldUpdateBuffer_size;
}
/*
void Partitioner::free_cpu_data()
{
    printf("Releasing CPU partitioner buffers to free memory...\n");

    // 1. 释放 CPU 端的锁页内存 (Pinned Memory)
    if (this->sources) {
        gpuErrorcheck(cudaFreeHost(this->sources));
        this->sources = nullptr;
    }
    if (this->dests) {
        gpuErrorcheck(cudaFreeHost(this->dests));
        this->dests = nullptr;
    }

    printf("CPU buffers released successfully.\n");
}
*/


// 必须显式实例化模板，否则链接器会找不到定义
class Partitioner; 
// 如果你还有其他Edge类型，也需要在这里实例化
// template class Partitioner<OutEdgeWeighted>;



