
# Enable this if the input graph has weights. Disable this if you want to use synthetically generated weights.
OPENMP ?= 1
GPU_ARCH ?= native

ifdef WEIGHTED
EDGEDATA = -DEDGEDATA
endif

# Enable this if number of vertices > 2^32 
ifdef LONG
INTT = -DLONG
endif

# Enable this if number of edges > 2^32
ifdef EDGELONG
INTE = -DEDGELONG
endif

# Enable this if vertex count exceeds uint32 (4 billion)
ifdef UINT64
INTU = -DORION_USE_ULL_UINT_T
endif

#compilers
ifdef OPENMP
CC=g++
NC=nvcc
CFLAGS=-std=c++14 -Xcompiler=-fopenmp -DOPENMP -DORION_ENABLE_NVTX -I/usr/local/cuda/include -O3 $(INTV) $(INTE) $(EDGEDATA) $(INTU)
NFLAGS=-arch=$(GPU_ARCH) -lineinfo

else
CC=g++
NC=nvcc
CFLAGS=-std=c++14 -DORION_ENABLE_NVTX -I/usr/local/cuda/include -O3 $(INTV) $(INTE) $(EDGEDATA) $(INTU)
NFLAGS=-arch=$(GPU_ARCH) -lineinfo
endif

SHARED=../shared
STORAGE=../storage

#all: bfs-sync.o cc-sync.o sssp-sync.o sswp-sync.o pr-sync.o bfs-async.o cc-async.o sssp-async.o sswp-async.o pr-async.o
all: bfs-async.o cc-async.o sssp-async.o sswp-async.o pr-async.o

bfs-sync.o: bfs-sync.cu
	$(NC) -c bfs-sync.cu $(CFLAGS) $(NFLAGS)

cc-sync.o: cc-sync.cu
	$(NC) -c cc-sync.cu $(CFLAGS) $(NFLAGS)

sssp-sync.o: sssp-sync.cu
	$(NC) -c sssp-sync.cu $(CFLAGS) $(NFLAGS)

sswp-sync.o: sswp-sync.cu
	$(NC) -c sswp-sync.cu $(CFLAGS) $(NFLAGS)

pr-sync.o: pr-sync.cu
	$(NC) -c pr-sync.cu $(CFLAGS) $(NFLAGS)

# 注意：bfs-async.cu 通过 gpu_orion.cuh 使用 gpu_hash_slot_t/gpu_block_t 等结构体，
# 必须与 storage/gpu_orion.cu 看到同一份布局。把头文件列为依赖，避免改了结构体
# （如 slot 对齐）却复用旧 .o 导致跨 TU 结构体布局不一致、读到错位数据。
bfs-async.o: bfs-async.cu $(SHARED)/update_memory_budget.hpp $(SHARED)/update_generator.h $(SHARED)/update_stream_cache.hpp $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/cpu_orion.hpp
	$(NC) -c bfs-async.cu -I$(STORAGE) $(CFLAGS) $(NFLAGS)

cc-async.o: cc-async.cu orion-algorithm-async.cuh $(SHARED)/update_generator.h $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/cpu_orion.hpp
	$(NC) -c cc-async.cu -I$(STORAGE) $(CFLAGS) $(NFLAGS)
		
sssp-async.o: sssp-async.cu orion-algorithm-async.cuh $(SHARED)/update_generator.h $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/cpu_orion.hpp
	$(NC) -c sssp-async.cu -I$(STORAGE) $(CFLAGS) $(NFLAGS)

sswp-async.o: sswp-async.cu orion-algorithm-async.cuh $(SHARED)/update_generator.h $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/cpu_orion.hpp
	$(NC) -c sswp-async.cu -I$(STORAGE) $(CFLAGS) $(NFLAGS)
	
pr-async.o: pr-async.cu orion-algorithm-async.cuh $(SHARED)/update_generator.h $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/cpu_orion.hpp
	$(NC) -c pr-async.cu -I$(STORAGE) $(CFLAGS) $(NFLAGS)
			
clean:
	rm  *.o 
