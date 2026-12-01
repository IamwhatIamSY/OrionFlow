# OrionFlow

OrionFlow is a heterogeneous CPU–GPU system for dynamic graph processing. It combines Orion, a shared block-partitioned graph representation, with coordinated updates, graph computation, block migration, and cross-query pipelining. Graphs that exceed GPU memory capacity can be distributed across host and device memory.

This repository contains source code, build files, correctness checks, and this README. Paper documents, benchmark datasets, experimental results, logs, compiled binaries, and historical source backups are not included.

## Design

- **Dynamic graph storage:** ordered block-local base arrays and indexed hash buffers support adjacency traversal and batched edge insertion.
- **Batch-dependent updates:** small batches use hash buffering, while larger block-local batches can merge directly into base arrays.
- **Memory management:** separate allocation mechanisms manage base arrays, update buffers, and temporary workspace. Memory-aware placement and watermark-based migration accommodate graph growth.
- **Heterogeneous execution:** CPU and GPU computation operates on their respective graph partitions, with algorithm-specific coordination for global results.
- **Pipelining:** preparation and upload of the next update batch overlap current graph computation. Migration copies can overlap BFS, and ownership changes are committed after the current computation completes.

## Requirements

- Linux and an NVIDIA GPU supported by the installed CUDA Toolkit.
- CUDA Toolkit with NVCC and the NVTX library (`libnvToolsExt`).
- A compatible C++ compiler with C++14 and OpenMP support.
- GNU Make and zlib development headers/libraries.
- Sufficient host memory to construct the input graph and retain CPU-resident blocks.

The current development environment uses CUDA Toolkit 12.4, GCC/G++ 11.4, and an NVIDIA Tesla V100. Other hardware and toolchain combinations require validation.

## Build

```bash
git clone https://github.com/IamwhatIamSY/orionFlow.git
cd orionFlow
make all GPU_ARCH=sm_70
```

`sm_70` targets V100 GPUs. Set `GPU_ARCH` to the appropriate architecture for your GPU, or use `GPU_ARCH=native` when supported by NVCC. The Makefiles currently expect CUDA headers under `/usr/local/cuda/include`, with `nvcc` on `PATH` and CUDA libraries available to the linker and runtime loader.

Use the serial `make all` command above for the existing recursive build. It creates these executables:

| Executable | Algorithm |
| --- | --- |
| `bfs-async` | Breadth-first search |
| `sssp-async` | Single-source shortest paths |
| `cc-async` | Weakly connected components |
| `pr-async` | PageRank |
| `sswp-async` | Single-source widest paths |

To remove generated build products:

```bash
make clean
```

## Input format

The graph loader accepts a text edge list with nonnegative integer vertex identifiers:

```text
0 1
1 2
2 3
3 0
```

Use `--direct true` to retain the input arcs, or `--direct false` to insert reverse arcs during loading. Weighted inputs and synthetic edge-weight handling depend on the build options and algorithm. The default SSSP driver assigns synthetic positive weights when input weights are not enabled.

Datasets are supplied separately. A small example can be generated locally:

```bash
printf '0 1\n1 2\n2 3\n3 4\n4 5\n5 6\n6 7\n7 0\n' > /tmp/orionflow-example.el
```

## Run BFS

### Graph computation without updates

```bash
OMP_NUM_THREADS=32 ./bfs-async \
  --input /tmp/orionflow-example.el \
  --direct true --source 0 --batch 0 --round 0
```

### Consecutive updates and computation

```bash
OMP_NUM_THREADS=32 ./bfs-async \
  --input /tmp/orionflow-example.el \
  --direct true --source 0 --batch 4 --round 2
```

The BFS driver first evaluates the initial graph. Each subsequent round applies a synthetic R-MAT insertion batch and recomputes BFS on the resulting snapshot. Update streams are generated internally rather than read from a user-supplied update file. Choose a batch size appropriate for the number of distinct candidate edges in the generated stream.

Cross-query pipelining is enabled by default. To disable it for a comparison:

```bash
ORION_DISABLE_QUERY_PIPELINE=1 OMP_NUM_THREADS=32 ./bfs-async \
  --input /tmp/orionflow-example.el \
  --direct true --source 0 --batch 4 --round 2
```

### Update capacity and reproducibility

The canonical BFS driver uses the corrected joint graph/hash-budget planner, reported as `stable-joint-capacity-v1`. Maximum update capacity is derived from the declared workload batch sizes. If comparing different batch sizes within one workload, set the same capacity for every dataset and run:

```bash
ORION_MAX_UPDATE_BATCH=100000000 OMP_NUM_THREADS=32 ./bfs-async \
  --input /path/to/graph.el \
  --direct true --source 0 --batch 10000 --round 10
```

Capacity is a workload property, not a dataset-specific tuning parameter. Reserving a larger maximum capacity changes memory budgets and may change graph placement. Preserve the executable SHA256, planner revision, placement signature, and CPU/GPU update counts when recording benchmark results.

Set `ORION_UPDATE_STREAM_CACHE` to an existing directory to reuse generated update streams. Cache files are runtime data and should remain outside the repository.

### GPU BFS row scheduling

The default BFS scheduler uses four warps for long adjacency lists when GPU-only execution has at least 33,554,432 vertices. Smaller graphs and heterogeneous execution retain the one-warp path. This vertex-count threshold is an empirical heuristic. An explicit override is available for comparisons:

```bash
ORION_BFS_ROW_WARPS=1 ./bfs-async --input /path/to/graph.el --batch 0 --round 0
ORION_BFS_ROW_WARPS=4 ./bfs-async --input /path/to/graph.el --batch 0 --round 0
```

## Other algorithms

Query-only execution uses the corresponding executable with updates disabled:

```bash
./sssp-async --input /path/to/graph.el --direct true --source 0 --batch 0 --round 0
./cc-async   --input /path/to/graph.el --direct true --batch 0 --round 0
./pr-async   --input /path/to/graph.el --direct true --batch 0 --round 0
./sswp-async --input /path/to/graph.el --direct true --source 0 --batch 0 --round 0
```

Algorithm-specific drivers use separate query-state models. Their online-update paths must be validated against the corrected BFS update-budget contract before producing new benchmark results. Do not assume all drivers share the same update-memory policy or execution model.

## Correctness checks

Enable the BFS reference verifier to compare every vertex distance on the initial graph and each updated snapshot:

```bash
ORION_VERIFY_CORRECTNESS=1 OMP_NUM_THREADS=4 ./bfs-async \
  --input /tmp/orionflow-example.el \
  --direct true --source 0 --batch 4 --round 2
```

The verifier retains an independent reference graph and requires additional host memory. Its default vertex limit is two million. Set `ORION_VERIFY_MAX_N` explicitly for larger correctness checks. Do not use verification-enabled executions as unqualified performance measurements.

Storage checks cover edge updates, indexed buffers, and migration ownership:

```bash
make -C storage verify_strict_updates GPU_ARCH=sm_70
./storage/verify_strict_updates
```

The combined check script accepts a separately supplied graph:

```bash
GRAPH=/tmp/orionflow-example.el BATCH=4 ROUNDS=2 make correctness
```

## Source layout

```text
orionflow/  Algorithm drivers and heterogeneous execution
storage/    CPU/GPU Orion storage, allocators, migration, and storage checks
shared/     Graph input, update generation, memory budgeting, and shared utilities
tools/      Graph conversion and correctness-check scripts
Makefile    Top-level build targets
```

Some shared compatibility helpers remain linked by the existing build. External baseline repositories and their datasets are not distributed here.

## License

See [LICENSE.md](LICENSE.md). Existing copyright notices are retained.
