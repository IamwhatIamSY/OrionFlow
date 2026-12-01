# Enable this if the input graph has weights. Disable this if you want to use synthetically generated weights.
OPENMP ?= 1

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

#compilers
GPU_ARCH ?= native
ifdef OPENMP
CC=g++
NC=nvcc
CFLAGS=-std=c++14 -Xcompiler=-fopenmp -DOPENMP -O3 $(INTV) $(INTE) $(EDGEDATA)
NFLAGS=-arch=$(GPU_ARCH) -lineinfo -rdc=true

else
CC=g++
NC=nvcc
CFLAGS=-std=c++14 -O3 $(INTV) $(INTE) $(EDGEDATA)
NFLAGS=-arch=$(GPU_ARCH) -lineinfo -rdc=true
endif

# make
all: timer.o argument_parsing.o partitioner.o gpu_kernels.o subway_utilities.o test.o cpu_kernels.o pma.o gpma.o


timer.o: timer.cpp
	$(CC) -c timer.cpp -o timer.o -std=c++14 -fopenmp -DOPENMP -O3 $(INTV) $(INTE) $(EDGEDATA)
	
argument_parsing.o: argument_parsing.cu
	$(NC) -c argument_parsing.cu -o argument_parsing.o $(CFLAGS) $(NFLAGS)

graph.o: graph.cu
	$(NC) -c graph.cu -o graph.o $(CFLAGS) $(NFLAGS)

subgraph.o: subgraph.cu
	$(NC) -c subgraph.cu -o subgraph.o $(CFLAGS) $(NFLAGS)

partitioner.o: partitioner.cu
	$(NC) -c partitioner.cu -o partitioner.o $(CFLAGS) $(NFLAGS)

gpma.o: gpma.cu
	$(NC) -c gpma.cu -o gpma.o $(CFLAGS) $(NFLAGS)

subgraph_generator.o: subgraph_generator.cu
	$(NC) -c subgraph_generator.cu -o subgraph_generator.o $(CFLAGS) $(NFLAGS)
	
gpu_kernels.o: gpu_kernels.cu
	$(NC) -c gpu_kernels.cu -o gpu_kernels.o $(CFLAGS) $(NFLAGS)

subway_utilities.o: subway_utilities.cpp
	$(CC) -c subway_utilities.cpp -o subway_utilities.o -std=c++14 -fopenmp -DOPENMP -O3 $(INTV) $(INTE) $(EDGEDATA)

cpu_kernels.o: cpu_kernels.cpp
	$(CC) -c cpu_kernels.cpp -o cpu_kernels.o -std=c++14 -fopenmp -DOPENMP -O3 $(INTV) $(INTE) $(EDGEDATA)

test.o: test.cu
	$(NC) -c test.cu -o test.o $(CFLAGS) $(NFLAGS)

pma.o: pma.cpp
	$(CC) -c pma.cpp -o pma.o -std=c++14 -fopenmp -DOPENMP -O3 $(INTV) $(INTE) $(EDGEDATA)


clean:
	rm *.o
