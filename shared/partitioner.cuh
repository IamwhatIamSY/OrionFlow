#ifndef SUBGRAPH_GENERATOR_HPP
#define SUBGRAPH_GENERATOR_HPP

#pragma once

#include "globals.hpp"
#include <thread>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>
#include <cstdint>
#include <cuda_runtime.h>
#include "../shared/gpu_error_check.cuh"
#include "../shared/gpma.cuh"

// generate the hotgraph on GPU using the graph on CPU

#define MAX_BUFFER_EDGES (1024UL * 1024UL * 16UL)

// GPU显存使用比例（可用于存储边的显存占总剩余显存的比例）
// 可以根据实际需求调整此值（0.0 - 1.0）
const float GPU_MEMORY_USAGE_RATIO = 0.3f; // 0.8是预留的安全边际

const double density_lower_root = 0.42; // GPMA的密度下限
const double density_upper_root = 0.84; // GPMA的密度上限

// 每条边占用的显存大小（源顶点+目的顶点，各4字节，共8字节）
const size_t BYTES_PER_EDGE = sizeof(uint) * 2;  // 8 bytes

class Partitioner
{
public:
    // --- 成员变量 ---
    uint num_nodes;
    bool use_CPU;
    bool use_GPU;
    ull num_hotUpdates; 
    ull num_coldUpdates;
    ull d_hotBuffer_count;
    ull d_coldBuffer_count;
    ull hotBuffer_count;
    ull coldBuffer_count;
    ull max_hot_edges;
    ull hot_edge_capacity;

    // (页锁定内存) 用于CPU-GPU数据传输，减少传输延迟
    Edge *hotBuffer;
    Edge *coldBuffer;
    Edge *hotUpdateBuffer;

    // 普通内存，不需要传输到GPU，供CPU使用
    Edge *coldUpdateBuffer;
    
    // GPU端（设备）的边流指针
    Edge *d_hotBuffer;
    Edge *d_coldBuffer;

    // 标记顶点位置的数组 (1: GPU, 0: CPU)
    bool *hotNodes;      // 主机端，页锁定内存
    bool *d_hotNodes;    // 设备端

    cudaStream_t stream;

    // --- 成员函数 ---
    Partitioner(uint total_num_nodes);

    ~Partitioner();

    // 根据显存大小计算可容纳的边数
    void computeEdgeCapacity();
    
    void get_hotNodes(const thrust::host_vector<Edge>& edges);
    
    void partition(const thrust::host_vector<Edge>& edges);

    void transferHotEdgesToGPU(ull edge_count);

    void syncTransfer();
    
    void update(GPMA &gpma, uint num_nodes,const thrust::host_vector<Edge>& edges);

    void copyGPMAEdgesToColdBuffer(GPMA &gpma, uint num_nodes,const std::vector<bool>& nodes_to_demote);

    void free_hotUpdateBuffer();

    void free_coldUpdateBuffer();

    // size_t get_gpu_size();

    size_t get_cpu_size();

    // void free_cpu_data();
};

#endif	//	SUBGRAPH_GENERATOR_HPP