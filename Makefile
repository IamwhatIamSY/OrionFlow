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

SHARED=shared
ORION=orionflow
TOOLS=tools
STORAGE=storage

DEP=$(SHARED)/timer.o $(SHARED)/argument_parsing.o $(SHARED)/partitioner.o $(SHARED)/gpu_kernels.o $(SHARED)/subway_utilities.o $(SHARED)/test.o  $(SHARED)/cpu_kernels.o $(SHARED)/pma.o $(SHARED)/gpma.o $(STORAGE)/cpu_orion.o $(STORAGE)/gpu_orion.o

$(ORION)/bfs-async.o: $(ORION)/bfs-async.cu $(SHARED)/update_memory_budget.hpp $(SHARED)/update_generator.h $(SHARED)/update_stream_cache.hpp $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/gpu_memory_pool.cuh $(STORAGE)/cpu_orion.hpp
	$(MAKE) -C $(ORION) GPU_ARCH=$(GPU_ARCH) bfs-async.o
$(ORION)/cc-async.o $(ORION)/sssp-async.o $(ORION)/sswp-async.o $(ORION)/pr-async.o: $(ORION)/orion-algorithm-async.cuh $(SHARED)/update_generator.h $(SHARED)/graphIO.cuh $(STORAGE)/gpu_orion.cuh $(STORAGE)/gpu_memory_pool.cuh $(STORAGE)/cpu_orion.hpp
	$(MAKE) -C $(ORION) GPU_ARCH=$(GPU_ARCH) $(notdir $@)

$(STORAGE)/cpu_orion.o: $(STORAGE)/cpu_orion.cpp $(STORAGE)/cpu_orion.hpp $(STORAGE)/cpu_memory_pool.hpp
	$(MAKE) -C $(STORAGE) GPU_ARCH=$(GPU_ARCH) UINT64=$(UINT64) cpu_orion.o

$(STORAGE)/gpu_orion.o: $(STORAGE)/gpu_orion.cu $(SHARED)/update_memory_budget.hpp $(STORAGE)/gpu_orion.cuh $(STORAGE)/gpu_memory_pool.cuh $(STORAGE)/cpu_orion.hpp
	$(MAKE) -C $(STORAGE) GPU_ARCH=$(GPU_ARCH) UINT64=$(UINT64) gpu_orion.o

#all: make1 make2 make3 make4 bfs-sync cc-sync sssp-sync sswp-sync pr-sync bfs-async cc-async sssp-async sswp-async pr-async

all: make1 make2 make3 make4 bfs-async cc-async sssp-async sswp-async pr-async

correctness:
	./tools/run_correctness.sh

make1:
	make -C $(SHARED) OPENMP=$(OPENMP)

make2:
	make -C $(ORION) OPENMP=$(OPENMP) UINT64=$(UINT64)

make3:
	make -C $(TOOLS) OPENMP=$(OPENMP)

make4:
	make -C $(STORAGE) objects UINT64=$(UINT64)


bfs-sync: $(ORION)/bfs-sync.o $(DEP)
	$(NC) $(ORION)/bfs-sync.o $(DEP) -o bfs-sync $(CFLAGS) $(NFLAGS)
	
cc-sync: $(ORION)/cc-sync.o $(DEP)
	$(NC) $(ORION)/cc-sync.o $(DEP) -o cc-sync $(CFLAGS) $(NFLAGS)

sssp-sync: $(ORION)/sssp-sync.o $(DEP)
	$(NC) $(ORION)/sssp-sync.o $(DEP) -o sssp-sync $(CFLAGS) $(NFLAGS)

sswp-sync: $(ORION)/sswp-sync.o $(DEP)
	$(NC) $(ORION)/sswp-sync.o $(DEP) -o sswp-sync $(CFLAGS) $(NFLAGS)
	
pr-sync: $(ORION)/pr-sync.o $(DEP)
	$(NC) $(ORION)/pr-sync.o $(DEP) -o pr-sync $(CFLAGS) $(NFLAGS)	
	
bfs-async: $(ORION)/bfs-async.o $(DEP)
	$(NC) $(ORION)/bfs-async.o $(DEP) -o bfs-async $(CFLAGS) $(NFLAGS) -lnvToolsExt -lz
	
cc-async: $(ORION)/cc-async.o $(DEP)
	$(NC) $(ORION)/cc-async.o $(DEP) -o cc-async $(CFLAGS) $(NFLAGS) -lnvToolsExt
	
sssp-async: $(ORION)/sssp-async.o $(DEP)
	$(NC) $(ORION)/sssp-async.o $(DEP) -o sssp-async $(CFLAGS) $(NFLAGS) -lnvToolsExt

sswp-async: $(ORION)/sswp-async.o $(DEP)
	$(NC) $(ORION)/sswp-async.o $(DEP) -o sswp-async $(CFLAGS) $(NFLAGS) -lnvToolsExt
	
pr-async: $(ORION)/pr-async.o $(DEP)
	$(NC) $(ORION)/pr-async.o $(DEP) -o pr-async $(CFLAGS) $(NFLAGS) -lnvToolsExt
	
clean:
	make -C $(SHARED) clean
	make -C $(ORION) clean
	make -C $(TOOLS) clean
	make -C $(STORAGE) clean
	rm -f bfs-sync cc-sync sssp-sync sswp-sync pr-sync bfs-async cc-async sssp-async sswp-async pr-async
