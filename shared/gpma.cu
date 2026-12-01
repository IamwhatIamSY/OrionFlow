#include "gpma.cuh"
#include <iostream>

__host__
void recalculate_density(GPMA &gpma) {
    gpma.lower_element.resize(gpma.tree_height + 1);
    gpma.upper_element.resize(gpma.tree_height + 1);
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE level_length = gpma.segment_length;
    for (SIZE_TYPE i = 0; i <= gpma.tree_height; i++) {
        double density_lower = gpma.density_lower_thres_root
                + (gpma.density_lower_thres_leaf - gpma.density_lower_thres_root) * (gpma.tree_height - i)
                        / gpma.tree_height;
        double density_upper = gpma.density_upper_thres_root
                + (gpma.density_upper_thres_leaf - gpma.density_upper_thres_root) * (gpma.tree_height - i)
                        / gpma.tree_height;

        gpma.lower_element[i] = (SIZE_TYPE) ceil(density_lower * level_length);
        gpma.upper_element[i] = (SIZE_TYPE) floor(density_upper * level_length);

        // special trim for wrong threshold introduced by float-integer conversion
        if (0 < i) {
            gpma.lower_element[i] = max(gpma.lower_element[i], 2 * gpma.lower_element[i - 1]);
            gpma.upper_element[i] = min(gpma.upper_element[i], 2 * gpma.upper_element[i - 1]);
        }
        level_length <<= 1;
    }
}

// 改动 1: 将 cub_sort_key_value 从 __device__ 改为 __host__
// 原因: 此函数内部调用了 cub::DeviceRadixSort, cudaMalloc, cudaFree, 以及启动 kernel (<<<>>>), 这些都是只能在 host 端执行的操作。
__host__
void cub_sort_key_value(KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE size, KEY_TYPE *tmp_keys,
        VALUE_TYPE *tmp_values) {

    cub::DoubleBuffer<KEY_TYPE> d_keys(keys, tmp_keys);
    cub::DoubleBuffer<VALUE_TYPE> d_values(values, tmp_values);

    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;

    cErr(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, d_keys, d_values, size));
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, d_keys, d_values, size));

    SIZE_TYPE THREADS_NUM = 128;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
    memcpy_kernel<KEY_TYPE><<<BLOCKS_NUM, THREADS_NUM>>>(d_keys.Alternate(), d_keys.Current(), size);
    memcpy_kernel<VALUE_TYPE><<<BLOCKS_NUM, THREADS_NUM>>>(d_values.Alternate(), d_values.Current(), size);
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));
}

__host__
void locate_leaf_batch(KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE tree_size, SIZE_TYPE seg_length,
        SIZE_TYPE tree_height, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE update_size,
        SIZE_TYPE *leaf) {

    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_size);

    locate_leaf_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(keys, values, tree_size, seg_length, tree_height, update_keys,
            update_values, update_size, leaf);
    cErr(cudaDeviceSynchronize());
}

// 改动 2: 将 compact_kernel 从 __device__ 改为 __host__
// 原因: 此函数内部调用了 cub::DeviceScan, cudaMalloc, cudaFree, 以及启动 kernel (<<<>>>), 这些都是只能在 host 端执行的操作。
__host__
void compact_kernel(SIZE_TYPE size, KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE *compacted_size,
        KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, SIZE_TYPE *exscan, SIZE_TYPE *label) {

    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
    label_key_whether_none_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(label, keys, values, size);
    cErr(cudaDeviceSynchronize());

    // exscan
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size));
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size));
    cErr(cudaFree(d_temp_storage));

    // copy compacted kv to tmp, and set the original to none
    copy_compacted_kv<<<BLOCKS_NUM, THREADS_NUM>>>(exscan, keys, values, size, tmp_keys, tmp_values, compacted_size);
    cErr(cudaDeviceSynchronize());
}

// 改动 3: 将 rebalancing_kernel 从 __global__ 改为 __host__
// 原因: 此函数内部调用了 cudaMalloc, cudaFree, 以及 host 版本的 compact_kernel 和 cub_sort_key_value。这些都必须在 host 端执行。
//       同时，内部的循环逻辑也从 GPU 并行循环改为了 CPU 上的普通 for 循环。
__host__
void rebalancing_kernel(SIZE_TYPE unique_update_size, SIZE_TYPE seg_length, SIZE_TYPE level, KEY_TYPE *keys,
        VALUE_TYPE *values, SIZE_TYPE *update_nodes, KEY_TYPE *update_keys, VALUE_TYPE *update_values,
        SIZE_TYPE *unique_update_nodes, SIZE_TYPE *update_offset, SIZE_TYPE lower_bound, SIZE_TYPE upper_bound,
        SIZE_TYPE *row_offset) {

    // std::cout << "      [DEBUG] Entering host-side rebalancing_kernel..." << std::endl;
    SIZE_TYPE update_width = seg_length << level;
    // std::cout << "        - update_width: " << update_width << std::endl;

    // 在 Host 端为所有循环一次性分配临时缓冲区
    SIZE_TYPE *compacted_size;
    cErr(cudaMalloc(&compacted_size, sizeof(SIZE_TYPE)));

    KEY_TYPE *tmp_keys;
    VALUE_TYPE *tmp_values;
    SIZE_TYPE *tmp_exscan;
    SIZE_TYPE *tmp_label;

    cErr(cudaMalloc(&tmp_keys, update_width * sizeof(KEY_TYPE)));
    cErr(cudaMalloc(&tmp_values, update_width * sizeof(VALUE_TYPE)));
    cErr(cudaMalloc(&tmp_exscan, update_width * sizeof(SIZE_TYPE)));
    cErr(cudaMalloc(&tmp_label, update_width * sizeof(SIZE_TYPE)));
    cErr(cudaDeviceSynchronize());
    // std::cout << "        - Temporary buffers allocated." << std::endl;

    // --- 将 unique_update_nodes 和 update_offset 的内容复制到主机端以供循环使用 ---
    std::vector<SIZE_TYPE> h_unique_update_nodes(unique_update_size);
    std::vector<SIZE_TYPE> h_update_offset(unique_update_size + 1);
    cErr(cudaMemcpy(h_unique_update_nodes.data(), unique_update_nodes, unique_update_size * sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
    cErr(cudaMemcpy(h_update_offset.data(), update_offset, (unique_update_size + 1) * sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
    // std::cout << "        - Control arrays (unique_nodes, offset) copied to host." << std::endl;

    // 改动 3.1: 将 GPU 并行循环改为 CPU 上的 for 循环
    for (SIZE_TYPE i = 0; i < unique_update_size; i++) {
        // std::cout << "\n        [LOOP " << i << "/" << unique_update_size << "] Processing..." << std::endl;
        
        SIZE_TYPE update_node = h_unique_update_nodes[i];
        // std::cout << "          - update_node: " << update_node << std::endl;
        KEY_TYPE *key = keys + update_node;
        VALUE_TYPE *value = values + update_node;

        // compact
        // std::cout << "          - Step A: Compacting existing node data..." << std::endl;
        compact_kernel(update_width, key, value, compacted_size, tmp_keys, tmp_values, tmp_exscan, tmp_label);
        // std::cout << "          - Step A: Compaction finished." << std::endl;

        // judge whether fit the density threshold
        SIZE_TYPE h_compacted_size; // 需要从 GPU 读回 compacted_size 的值
        cErr(cudaMemcpy(&h_compacted_size, compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
        // std::cout << "          - h_compacted_size: " << h_compacted_size << std::endl;
        
        SIZE_TYPE interval_a = h_update_offset[i];
        SIZE_TYPE interval_b = h_update_offset[i + 1];
        SIZE_TYPE interval_size = interval_b - interval_a;
        SIZE_TYPE merge_size = h_compacted_size + interval_size;
        // std::cout << "          - interval_size: " << interval_size << ", merge_size: " << merge_size << std::endl;

        if (lower_bound <= merge_size && merge_size <= upper_bound) {
            // std::cout << "          - Condition MET: Density is within bounds. Merging..." << std::endl;
            SIZE_TYPE THREADS_NUM = 32;
            SIZE_TYPE BLOCKS_NUM;

            // move
            // std::cout << "            - Step B: Moving new data into temporary buffer..." << std::endl;
            BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, interval_size);
            memcpy_kernel<KEY_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(tmp_keys + h_compacted_size,
                    update_keys + interval_a, interval_size);
            memcpy_kernel<VALUE_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(tmp_values + h_compacted_size,
                    update_values + interval_a, interval_size);
            cErr(cudaDeviceSynchronize());
            // std::cout << "            - Step B: Move finished." << std::endl;

            // set SIZE_NONE for executed updates
            // std::cout << "            - Step C: Marking executed updates as NONE..." << std::endl;
            memset_kernel<SIZE_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(update_nodes + interval_a, SIZE_NONE, interval_size);
            cErr(cudaDeviceSynchronize());
            // std::cout << "            - Step C: Marking finished." << std::endl;

            // sort
            // std::cout << "            - Step D: Sorting merged data..." << std::endl;
            cub_sort_key_value(tmp_keys, tmp_values, merge_size, key, value);
            // std::cout << "            - Step D: Sorting finished." << std::endl;

            // re-dispatch
            // std::cout << "            - Step E: Clearing original node and re-dispatching..." << std::endl;
            BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_width);
            memset_kernel<KEY_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(key, KEY_NONE, update_width);
            cErr(cudaDeviceSynchronize());

            BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, merge_size);
            redispatch_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(tmp_keys, tmp_values, key, value, update_width, seg_length,
                    merge_size, row_offset, update_node);
            cErr(cudaDeviceSynchronize());
            // std::cout << "            - Step E: Re-dispatch finished." << std::endl;
        } else {
            // std::cout << "          - Condition NOT MET: Density out of bounds. Skipping merge." << std::endl;
        }
    }
    // std::cout << "        - Host-side for-loop finished." << std::endl;

    cErr(cudaFree(compacted_size));
    cErr(cudaFree(tmp_keys));
    cErr(cudaFree(tmp_values));
    cErr(cudaFree(tmp_exscan));
    cErr(cudaFree(tmp_label));
    // std::cout << "      [DEBUG] Exiting host-side rebalancing_kernel. Buffers freed." << std::endl;
}

__host__
void rebalance_batch(SIZE_TYPE level, SIZE_TYPE seg_length, KEY_TYPE *keys, VALUE_TYPE *values,
        SIZE_TYPE *update_nodes, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE update_size,
        SIZE_TYPE *unique_update_nodes, SIZE_TYPE *update_offset, SIZE_TYPE unique_update_size,
        SIZE_TYPE lower_bound, SIZE_TYPE upper_bound, SIZE_TYPE *row_offset) {

    // --- 调试打印：函数入口和参数 ---
    // std::cout << "    [DEBUG] Entering rebalance_batch for level " << level << "..." << std::endl;
    // std::cout << "      - seg_length: " << seg_length << std::endl;
    // std::cout << "      - update_size: " << update_size << std::endl;
    // std::cout << "      - unique_update_size: " << unique_update_size << std::endl;
    // std::cout << "      - lower_bound: " << lower_bound << std::endl;
    // std::cout << "      - upper_bound: " << upper_bound << std::endl;

    SIZE_TYPE update_width = seg_length << level;
    // std::cout << "      - Calculated update_width: " << update_width << std::endl;

    if (update_width <= 1024) {
        // std::cout << "    [DEBUG] Path: Small update_width (<= 1024). Using block_rebalancing_kernel." << std::endl;
        // func pointer for each template
        void (*func_arr[10])(SIZE_TYPE, SIZE_TYPE, KEY_TYPE*, VALUE_TYPE*, SIZE_TYPE*, KEY_TYPE*, VALUE_TYPE*,
                SIZE_TYPE*, SIZE_TYPE*, SIZE_TYPE, SIZE_TYPE, SIZE_TYPE*);
        func_arr[0] = block_rebalancing_kernel<2, 1>;
        func_arr[1] = block_rebalancing_kernel<4, 1>;
        func_arr[2] = block_rebalancing_kernel<8, 1>;
        func_arr[3] = block_rebalancing_kernel<16, 1>;
        func_arr[4] = block_rebalancing_kernel<32, 1>;
        func_arr[5] = block_rebalancing_kernel<32, 2>;
        func_arr[6] = block_rebalancing_kernel<32, 4>;
        func_arr[7] = block_rebalancing_kernel<32, 8>;
        func_arr[8] = block_rebalancing_kernel<32, 16>;
        func_arr[9] = block_rebalancing_kernel<32, 32>;

        // operate each tree node by cuda-block
        SIZE_TYPE THREADS_NUM = update_width > 32 ? 32 : update_width;
        SIZE_TYPE BLOCKS_NUM = unique_update_size;
        int func_index = fls(update_width) - 2;

        // std::cout << "      - THREADS_NUM: " << THREADS_NUM << std::endl;
        // std::cout << "      - BLOCKS_NUM: " << BLOCKS_NUM << std::endl;
        // std::cout << "      - Kernel function index: " << func_index << std::endl;
        
        if (func_index < 0 || func_index >= 10) {
            std::cerr << "      [FATAL ERROR] Kernel function index " << func_index << " is out of bounds for func_arr!" << std::endl;
            exit(1);
        }

        // std::cout << "    [DEBUG] Launching block_rebalancing_kernel..." << std::endl;
        func_arr[func_index]<<<BLOCKS_NUM, THREADS_NUM>>>(seg_length, level, keys, values, update_nodes,
                update_keys, update_values, unique_update_nodes, update_offset, lower_bound, upper_bound, row_offset);
        // std::cout << "    [DEBUG] block_rebalancing_kernel launched." << std::endl;

    } else {
        // std::cout << "    [DEBUG] Path: Large update_width (> 1024). Using host-side rebalancing_kernel." << std::endl;
        // 改动 4: 将 rebalancing_kernel 的调用方式从 kernel 启动 (<<<>>>) 改为普通的 host 函数调用
        rebalancing_kernel(unique_update_size, seg_length, level, keys, values, update_nodes,
                update_keys, update_values, unique_update_nodes, update_offset, lower_bound, upper_bound, row_offset);
        // std::cout << "    [DEBUG] Host-side rebalancing_kernel finished." << std::endl;
    }
    
    // std::cout << "    [DEBUG] Synchronizing device after rebalance_batch..." << std::endl;
    cErr(cudaDeviceSynchronize());
    // std::cout << "    [DEBUG] Exiting rebalance_batch successfully." << std::endl;
}

__host__
void compact_insertions(DEV_VEC_SIZE &update_nodes, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values,
        SIZE_TYPE &update_size) {

    auto zip_begin = thrust::make_zip_iterator(
            thrust::make_tuple(update_nodes.begin(), update_keys.begin(), update_values.begin()));
    auto zip_end = thrust::remove_if(zip_begin, zip_begin + update_size, three_tuple_first_none());
    cErr(cudaDeviceSynchronize());
    update_size = zip_end - zip_begin;
}

__host__ SIZE_TYPE group_insertion_by_node(SIZE_TYPE *update_nodes, SIZE_TYPE update_size,
        SIZE_TYPE *unique_update_nodes, SIZE_TYPE *update_offset) {

    // step1: encode
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    SIZE_TYPE *tmp_offset;
    cErr(cudaMalloc(&tmp_offset, sizeof(SIZE_TYPE) * update_size));

    SIZE_TYPE *num_runs_out;
    cErr(cudaMalloc(&num_runs_out, sizeof(SIZE_TYPE)));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, update_nodes,
        unique_update_nodes, tmp_offset, num_runs_out, update_size));
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, update_nodes,
        unique_update_nodes, tmp_offset, num_runs_out, update_size));
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE unique_node_size[1];
    cErr(cudaMemcpy(unique_node_size, num_runs_out, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(num_runs_out));
    cErr(cudaFree(d_temp_storage));

    // step2: exclusive scan
    d_temp_storage = NULL;
    temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, tmp_offset,
            update_offset, unique_node_size[0]));
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, tmp_offset,
            update_offset, unique_node_size[0]));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));

    cErr(cudaMemcpy(update_offset + unique_node_size[0], &update_size, sizeof(SIZE_TYPE), cudaMemcpyHostToDevice));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(tmp_offset));

    return unique_node_size[0];
}

__host__
void compress_insertions_by_node(DEV_VEC_SIZE &update_nodes, SIZE_TYPE update_size,
        DEV_VEC_SIZE &unique_update_nodes, DEV_VEC_SIZE &update_offset, SIZE_TYPE &unique_node_size) {
    unique_node_size = group_insertion_by_node(RAW_PTR(update_nodes), update_size, RAW_PTR(unique_update_nodes),
            RAW_PTR(update_offset));
    cErr(cudaDeviceSynchronize());
}

__host__
void up_level_batch(SIZE_TYPE *update_nodes, SIZE_TYPE update_size, SIZE_TYPE update_width) {
    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_size);
    up_level_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(update_nodes, update_size, update_width);
    cErr(cudaDeviceSynchronize());
}

__host__
int resize_gpma(GPMA &gpma, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values, SIZE_TYPE update_size) {
    auto zip_begin = thrust::make_zip_iterator(thrust::make_tuple(gpma.keys.begin(), gpma.values.begin()));
    auto zip_end = thrust::remove_if(zip_begin, zip_begin + gpma.keys.size(), kv_tuple_none());
    cErr(cudaDeviceSynchronize());
    SIZE_TYPE compacted_size = zip_end - zip_begin;
    thrust::fill(gpma.keys.begin() + compacted_size, gpma.keys.end(), KEY_NONE);
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE merge_size = compacted_size + update_size;
    SIZE_TYPE original_tree_size = gpma.keys.size();

    SIZE_TYPE tree_size = 4;
    while (floor(gpma.density_upper_thres_root * tree_size) < merge_size)
        tree_size <<= 1;
    gpma.segment_length = 1 << (fls(fls(tree_size)) - 1);
    gpma.tree_height = fls(tree_size / gpma.segment_length) - 1;

    gpma.keys.resize(tree_size, KEY_NONE);
    gpma.values.resize(tree_size);
    cErr(cudaDeviceSynchronize());
    recalculate_density(gpma);

    return compacted_size;
}

__host__
void significant_insert(GPMA &gpma, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values, int update_size) {
    int valid_size = resize_gpma(gpma, update_keys, update_values, update_size);
    thrust::copy(update_keys.begin(), update_keys.begin() + update_size, gpma.keys.begin() + valid_size);
    thrust::copy(update_values.begin(), update_values.begin() + update_size, gpma.values.begin() + valid_size);

    DEV_VEC_KEY tmp_update_keys(gpma.get_size());
    DEV_VEC_VALUE tmp_update_values(gpma.get_size());
    cErr(cudaDeviceSynchronize());

    int merge_size = valid_size + update_size;
    thrust::sort_by_key(gpma.keys.begin(), gpma.keys.begin() + merge_size, gpma.values.begin());
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM;
    BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, merge_size);
    redispatch_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(gpma.keys), RAW_PTR(gpma.values), RAW_PTR(tmp_update_keys),
            RAW_PTR(tmp_update_values), gpma.get_size(), gpma.segment_length, merge_size, RAW_PTR(gpma.row_offset), 0);
    cErr(cudaDeviceSynchronize());

    gpma.keys = tmp_update_keys;
    gpma.values = tmp_update_values;
    cErr(cudaDeviceSynchronize());
}

// 定义 Functor 用于从 Edge 数组中提取并拼接 Key
struct EdgeToKeyFunctor {
    const Edge* d_edges;

    // 构造函数
    __host__ __device__
    EdgeToKeyFunctor(const Edge* edges) : d_edges(edges) {}

    // 操作符：根据索引 idx 获取边，并拼接成 KEY_TYPE
    __host__ __device__
    KEY_TYPE operator()(uint idx) const {
        // 假设 Edge 结构体中有 src 和 dst 成员，且类型为 uint (unsigned int)
        // 按照你的逻辑: Key = (src << 32) | dst
        return ((KEY_TYPE)d_edges[idx].source << 32) + (KEY_TYPE)d_edges[idx].end;
    }
};

__global__
void recalculate_degree_kernel(KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE keys_size, SIZE_TYPE *degree, SIZE_TYPE row_num) {
    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < keys_size; i += block_offset) {
        KEY_TYPE key = keys[i];
        VALUE_TYPE value = values[i];
        
        // 确保是有效存活的数据位
        if (key != KEY_NONE && key != KEY_MAX && value != VALUE_NONE) {
            // 排除 Row Walls, Row Walls的特征为 低32位是 COL_IDX_NONE
            if ((key & COL_IDX_NONE) != COL_IDX_NONE) {
                SIZE_TYPE src = (SIZE_TYPE)(key >> 32);
                if (src < row_num) {
                    atomicAdd(&degree[src], 1);
                }
            }
        }
    }
}

__host__
void update_gpma(GPMA &gpma, Edge* d_edges, ull edge_count, bool is_insert) {
    if (edge_count == 0) return;
    
    // --- 0. 数据预处理：构建 update_keys 和 update_values ---
    
    DEV_VEC_KEY update_keys(edge_count);
    DEV_VEC_VALUE update_values(edge_count);

    // 1. 构建 Keys: 使用 transform 和 Functor
    thrust::transform(
        thrust::counting_iterator<ull>(0),          // 开始索引
        thrust::counting_iterator<ull>(edge_count), // 结束索引
        update_keys.begin(),                         // 输出位置
        EdgeToKeyFunctor(d_edges)                    // 变换规则
    );

    // 2. 构建 Values: 1.0 表示插入，0.0 表示删除
    VALUE_TYPE mark_value = is_insert ? static_cast<VALUE_TYPE>(1.0) : static_cast<VALUE_TYPE>(0.0);
    thrust::fill(update_values.begin(), update_values.end(), mark_value);

    // --- 初始状态检查 ---
    // std::cout << "[DEBUG] Entering update_gpma..." << std::endl;
    // std::cout << "  - Incoming update_keys size: " << update_keys.size() << std::endl;
    // std::cout << "  - GPMA initial keys size: " << gpma.keys.size() << std::endl;
    // std::cout << "  - GPMA tree height: " << gpma.tree_height << std::endl;
    // std::cout << "  - GPMA segment length: " << gpma.segment_length << std::endl;
    // std::cout << "  - GPMA row_offset size: " << gpma.row_offset.size() << std::endl;
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE ous = update_keys.size();

    // step1: sort update keys with values
    // std::cout << "[DEBUG] Step 1: Sorting update keys..." << std::endl;
    thrust::sort_by_key(update_keys.begin(), update_keys.end(), update_values.begin());
    cErr(cudaDeviceSynchronize());
    // std::cout << "[DEBUG] Step 1: Sorting finished." << std::endl;

    // step2: get leaf node of each update (execute del and mod)
    // std::cout << "[DEBUG] Step 2: Locating leaf nodes for updates..." << std::endl;
    DEV_VEC_SIZE update_nodes(update_keys.size());
    locate_leaf_batch(RAW_PTR(gpma.keys), RAW_PTR(gpma.values), gpma.keys.size(), gpma.segment_length, gpma.tree_height,
            RAW_PTR(update_keys), RAW_PTR(update_values), update_keys.size(), RAW_PTR(update_nodes));
    cErr(cudaDeviceSynchronize());
    // std::cout << "[DEBUG] Step 2: Leaf location finished." << std::endl;

    // step3: extract insertions
    // std::cout << "[DEBUG] Step 3: Compacting and compressing insertions..." << std::endl;
    DEV_VEC_SIZE unique_update_nodes(update_keys.size());
    DEV_VEC_SIZE update_offset(update_keys.size() + 1);
    SIZE_TYPE update_size = update_nodes.size();
    SIZE_TYPE unique_node_size = 0;
    compact_insertions(update_nodes, update_keys, update_values, update_size);
    compress_insertions_by_node(update_nodes, update_size, unique_update_nodes, update_offset, unique_node_size);
    cErr(cudaDeviceSynchronize());
    // std::cout << "[DEBUG] Step 3: Compaction finished. Effective update_size: " << update_size << std::endl;

    // step4: rebuild for significant update
    int threshold = 5 * 1000 * 1000;
    if (update_size >= threshold) {
        // std::cout << "[DEBUG] Step 4: Update size is large, performing significant insert..." << std::endl;
        significant_insert(gpma, update_keys, update_values, update_size);
        // std::cout << "[DEBUG] update_gpma finished after significant insert." << std::endl;
        return;
    }

    // step5: rebalance each tree level
    // std::cout << "[DEBUG] Step 5: Starting rebalance loop..." << std::endl;
    for (SIZE_TYPE level = 0; level <= gpma.tree_height && update_size; level++) {
        // std::cout << "  [DEBUG] Rebalancing level " << level << "..." << std::endl;
        SIZE_TYPE lower_bound = gpma.lower_element[level];
        SIZE_TYPE upper_bound = gpma.upper_element[level];

        // re-balance
        rebalance_batch(level, gpma.segment_length, RAW_PTR(gpma.keys), RAW_PTR(gpma.values), RAW_PTR(update_nodes),
                RAW_PTR(update_keys), RAW_PTR(update_values), update_size, RAW_PTR(unique_update_nodes),
                RAW_PTR(update_offset), unique_node_size, lower_bound, upper_bound, RAW_PTR(gpma.row_offset));
        cErr(cudaDeviceSynchronize());
        // std::cout << "    - Rebalance for level " << level << " finished." << std::endl;

        // compact
        compact_insertions(update_nodes, update_keys, update_values, update_size);
        // std::cout << "    - Compaction for level " << level << " finished. New update_size: " << update_size << std::endl;

        // up level
        up_level_batch(RAW_PTR(update_nodes), update_size, gpma.segment_length << level);
        // std::cout << "    - Up-level for level " << level << " finished." << std::endl;

        // re-compress
        compress_insertions_by_node(update_nodes, update_size, unique_update_nodes, update_offset,
                unique_node_size);
        // std::cout << "    - Re-compression for level " << level << " finished." << std::endl;
    }
    // std::cout << "[DEBUG] Step 5: Rebalance loop finished." << std::endl;

    // step6: rebalance the root node if necessary
    if (update_size > 0) {
        // std::cout << "[DEBUG] Step 6: Resizing GPMA and rebalancing root..." << std::endl;
        resize_gpma(gpma, update_keys, update_values, update_size);
        // std::cout << "  - GPMA resize finished." << std::endl;

        SIZE_TYPE level = gpma.tree_height;
        SIZE_TYPE lower_bound = gpma.lower_element[level];
        SIZE_TYPE upper_bound = gpma.upper_element[level];

        // re-balance
        rebalance_batch(level, gpma.segment_length, RAW_PTR(gpma.keys), RAW_PTR(gpma.values), RAW_PTR(update_nodes),
                RAW_PTR(update_keys), RAW_PTR(update_values), update_size, RAW_PTR(unique_update_nodes),
                RAW_PTR(update_offset), unique_node_size, lower_bound, upper_bound, RAW_PTR(gpma.row_offset));
        cErr(cudaDeviceSynchronize());
        // std::cout << "  - Root rebalance finished." << std::endl;
    }

    if (gpma.row_num > 0) {
        // 1. 将所有度数清零
        thrust::fill(gpma.degree.begin(), gpma.degree.end(), 0);
        cErr(cudaDeviceSynchronize());

        // 2. 扫描当下的 key 空间，重新累计度数
        SIZE_TYPE THREADS_NUM = 256;
        SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, gpma.keys.size());
        recalculate_degree_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(
            RAW_PTR(gpma.keys), 
            RAW_PTR(gpma.values), 
            gpma.keys.size(), 
            RAW_PTR(gpma.degree), 
            gpma.row_num
        );
        cErr(cudaDeviceSynchronize());
    }

    // std::cout << "[DEBUG] Exiting update_gpma successfully." << std::endl;
    cErr(cudaDeviceSynchronize());
}


__host__
void init_gpma(GPMA &gpma) {
    gpma.keys.resize(4, KEY_NONE);
    gpma.values.resize(4);
    cErr(cudaDeviceSynchronize());
    gpma.segment_length = 2;
    gpma.tree_height = 1;

    // the minimal tree structure has 2 levels with 4 elements' space, and the leaf segment's length is 2
    // put two MAX_KEY to keep minimal valid structure
    gpma.keys[0] = gpma.keys[2] = KEY_MAX;
    gpma.values[0] = gpma.values[2] = 1;

    recalculate_density(gpma);
}


// 新增的 functor，用于生成边界边 (Row Walls)
struct make_row_wall_edge {
    __host__ __device__
    Edge operator()(SIZE_TYPE row_idx) const {
        Edge e;
        // 注意：如果你的 Edge 结构体字段名不是 src 和 dst，请在此处修改
        e.source = row_idx;
        e.end = COL_IDX_NONE;
        return e;
    }
};

/*
__host__
void init_csr_gpma(GPMA &gpma, SIZE_TYPE row_num) {
    printGpuMemory("Before GPMA init");

    gpma.row_num = row_num;
    printf("Attempting to allocate gpma.row_offset with size %llu\n", (unsigned long long)row_num + 1);
    gpma.row_offset.resize(row_num + 1, 0);
    gpma.degree.resize(row_num, 0);
    cErr(cudaDeviceSynchronize()); // 确保分配完成
    printGpuMemory("After row_offset.resize and degree.resize");

    printf("Attempting to allocate row_wall edges with size %llu\n", (unsigned long long)row_num);
    thrust::device_vector<Edge> d_row_walls(row_num);
    cErr(cudaDeviceSynchronize());
    printGpuMemory("After d_row_walls allocation");

    printf("Initializing row_wall edges with COL_IDX_NONE...\n");
    thrust::tabulate(d_row_walls.begin(), d_row_walls.end(), make_row_wall_edge());
    printGpuMemory("After row_wall edges initialization");

    printf("Initializing GPMA structure...\n");
    init_gpma(gpma);
    cErr(cudaDeviceSynchronize());
    printGpuMemory("After GPMA init");

    printf("Updating GPMA with initial row_wall edges...\n");
    // 成功调用新的 update_gpma 签名
    update_gpma(gpma, thrust::raw_pointer_cast(d_row_walls.data()), row_num, true);
    printGpuMemory("After initial GPMA update");
}*/

__host__
void init_csr_gpma(GPMA &gpma, SIZE_TYPE row_num) {
    printGpuMemory("Before GPMA init");
    gpma.row_num = row_num;
    printf("Attempting to allocate gpma.row_offset and degree with size %llu\n", (unsigned long long)row_num + 1);
    gpma.row_offset.resize(row_num + 1, 0);
    gpma.degree.resize(row_num, 0);
    cErr(cudaDeviceSynchronize()); // 确保分配完成

    printf("Initializing GPMA structure...\n");
    init_gpma(gpma);
    cErr(cudaDeviceSynchronize());
    printGpuMemory("After GPMA init");
}

__host__
void reserve_gpma(GPMA &gpma, SIZE_TYPE row_num, SIZE_TYPE expected_edge_count) {
    // --- 新增: 根据预期元素总数量，提前拉爆其 Thrust 底层的 Capacity ---
    unsigned long long total_expected_elements = (unsigned long long)row_num + expected_edge_count;
    unsigned long long expected_tree_size = 4;
    while (floor(gpma.density_upper_thres_root * expected_tree_size) < total_expected_elements) {
        expected_tree_size <<= 1; // 寻找最匹配的 2 的幂次几何大小
    }
    printf("Pre-reserving GPMA capacities to tree_size = %llu to avoid future OOM peaks...\n", expected_tree_size);
    gpma.keys.reserve(expected_tree_size);
    gpma.values.reserve(expected_tree_size);
    // ----------------------------------------------------------------------

    cErr(cudaDeviceSynchronize()); // 确保分配完成
    printGpuMemory("After PMA pre-reserve");

    printf("Attempting to allocate row_wall edges with size %llu\n", (unsigned long long)row_num);
    thrust::device_vector<Edge> d_row_walls(row_num);
    cErr(cudaDeviceSynchronize());
    printGpuMemory("After d_row_walls allocation");

    printf("Initializing row_wall edges with COL_IDX_NONE...\n");
    thrust::tabulate(d_row_walls.begin(), d_row_walls.end(), make_row_wall_edge());
    printGpuMemory("After row_wall edges initialization");

    printf("Initializing GPMA structure...\n");
    init_gpma(gpma);
    cErr(cudaDeviceSynchronize());
    printGpuMemory("After GPMA init");

    printf("Updating GPMA with initial row_wall edges...\n");
    // 成功调用新的 update_gpma 签名
    update_gpma(gpma, thrust::raw_pointer_cast(d_row_walls.data()), row_num, true);
    printGpuMemory("After initial GPMA update");
}
// ...existing code...
