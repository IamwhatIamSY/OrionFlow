#ifndef ORION_PROFILE_HPP
#define ORION_PROFILE_HPP

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#ifdef ORION_ENABLE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

enum class UpdateStrategy : uint8_t {
    DirectHash = 0,
    SortMerge = 1,
    FastAppend = 2
};

inline const char* update_strategy_name(UpdateStrategy strategy) {
    switch (strategy) {
        case UpdateStrategy::DirectHash: return "direct_hash";
        case UpdateStrategy::SortMerge: return "sort_merge";
        case UpdateStrategy::FastAppend: return "fast_append";
    }
    return "unknown";
}

struct UpdateBatchResult {
    uint64_t requested = 0;
    uint64_t inserted = 0;
    uint64_t updated = 0;
    uint64_t deleted = 0;
    uint64_t rejected = 0;
    uint64_t retries = 0;
    uint64_t merges = 0;
    double total_ms = 0.0;
    double ensure_ms = 0.0;
    double kernel_ms = 0.0;
    double merge_ms = 0.0;
    UpdateStrategy strategy = UpdateStrategy::DirectHash;
};

struct BlockRuntimeStats {
    uint64_t live_edges = 0;
    uint64_t storage_bytes = 0;
    uint64_t delta_slots = 0;
    uint64_t tombstones = 0;
    uint64_t update_inserts = 0;
    uint64_t update_deletes = 0;
    double recent_update_edges = 0.0;
    uint64_t bfs_active_vertices = 0;
    uint64_t bfs_active_edges = 0;
    double cpu_ns_per_edge = 0.0;
    double gpu_ns_per_edge = 0.0;
    double migration_ms = 0.0;
    int64_t last_migration_round = -1;
};

struct ResidencyDecision {
    std::vector<uint32_t> to_cpu;
    std::vector<uint32_t> to_gpu;
    double predicted_cpu_ms = 0.0;
    double predicted_gpu_ms = 0.0;
    double predicted_sync_ms = 0.0;
    double predicted_gain_ms = 0.0;
    uint64_t migration_bytes = 0;
};

struct BatchProfile {
    uint64_t batch_size = 0;
    uint64_t gpu_edges = 0;
    uint64_t cpu_edges = 0;
    UpdateBatchResult cpu_update;
    UpdateBatchResult gpu_update;
    double route_ms = 0.0;
    double upload_ms = 0.0;
    double update_ms = 0.0;
    double compute_ms = 0.0;
    double end_to_end_ms = 0.0;
    double cpu_wait_ms = 0.0;
    double gpu_wait_ms = 0.0;
    double pcie_mb = 0.0;
    double migration_hidden_ratio = 0.0;
};

class NvtxRange {
public:
    explicit NvtxRange(const char* name, uint32_t color = 0xFF4E79A7u) {
#ifdef ORION_ENABLE_NVTX
        nvtxEventAttributes_t attr{};
        attr.version = NVTX_VERSION;
        attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        attr.colorType = NVTX_COLOR_ARGB;
        attr.color = color;
        attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
        attr.message.ascii = name;
        nvtxRangePushEx(&attr);
#else
        (void)name;
        (void)color;
#endif
    }

    ~NvtxRange() {
#ifdef ORION_ENABLE_NVTX
        nvtxRangePop();
#endif
    }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

inline void orion_nvtx_push(const char* name) {
#ifdef ORION_ENABLE_NVTX
    nvtxRangePushA(name);
#else
    (void)name;
#endif
}

inline void orion_nvtx_pop() {
#ifdef ORION_ENABLE_NVTX
    nvtxRangePop();
#endif
}

inline void write_batch_profile_csv_header(FILE* out) {
    std::fprintf(out,
        "batch,cpu_edges,gpu_edges,route_ms,upload_ms,update_ms,compute_ms,"
        "end_to_end_ms,cpu_wait_ms,gpu_wait_ms,cpu_inserted,cpu_updated,"
        "gpu_inserted,gpu_updated,cpu_strategy,gpu_strategy,pcie_mb,"
        "migration_hidden_ratio\n");
}

inline void write_batch_profile_csv(FILE* out, const BatchProfile& p) {
    std::fprintf(out,
        "%llu,%llu,%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%llu,%llu,%llu,%llu,%s,%s,%.6f,%.6f\n",
        (unsigned long long)p.batch_size,
        (unsigned long long)p.cpu_edges,
        (unsigned long long)p.gpu_edges,
        p.route_ms, p.upload_ms, p.update_ms, p.compute_ms, p.end_to_end_ms,
        p.cpu_wait_ms, p.gpu_wait_ms,
        (unsigned long long)p.cpu_update.inserted,
        (unsigned long long)p.cpu_update.updated,
        (unsigned long long)p.gpu_update.inserted,
        (unsigned long long)p.gpu_update.updated,
        update_strategy_name(p.cpu_update.strategy),
        update_strategy_name(p.gpu_update.strategy),
        p.pcie_mb, p.migration_hidden_ratio);
}

#endif
