# Makefile for Orion

CXX      = g++
NVCC     = nvcc
GPU_ARCH ?= native
CXXFLAGS = -O3 -std=c++14 -fopenmp -Wall -DORION_ENABLE_NVTX -I/usr/local/cuda/include
NVCCFLAGS= -O3 -std=c++14 -lineinfo -Xcompiler=-fopenmp -DOPENMP -DORION_ENABLE_NVTX -arch=$(GPU_ARCH)

ifdef FAST_APPEND
CXXFLAGS += -DORION_GPU_FAST_APPEND
NVCCFLAGS += -DORION_GPU_FAST_APPEND
endif

ifdef UINT64
CXXFLAGS  += -DORION_USE_ULL_UINT_T
NVCCFLAGS += -DORION_USE_ULL_UINT_T
endif

# Standalone executables
cpu_orion: cpu_orion.cpp main_cpu.cpp cpu_orion.hpp cpu_memory_pool.hpp
	$(CXX) -O2 -std=c++17 -fopenmp -Wall cpu_orion.cpp main_cpu.cpp -o cpu_orion

gpu_orion: gpu_orion.cu main_gpu.cu gpu_orion.cuh gpu_memory_pool.cuh
	$(NVCC) -O2 -std=c++17 -Xcompiler -fopenmp -arch=$(GPU_ARCH) gpu_orion.cu main_gpu.cu -o gpu_orion

# Object files for linking into orionflow binaries
cpu_orion.o: cpu_orion.cpp cpu_orion.hpp cpu_memory_pool.hpp
	$(CXX) $(CXXFLAGS) -c cpu_orion.cpp -o cpu_orion.o

gpu_orion.o: gpu_orion.cu gpu_orion.cuh gpu_memory_pool.cuh cpu_orion.hpp ../shared/update_memory_budget.hpp
	$(NVCC) $(NVCCFLAGS) -c gpu_orion.cu -o gpu_orion.o

objects: cpu_orion.o gpu_orion.o

all: cpu_orion gpu_orion

verify_strict_updates: verify_strict_updates.cu cpu_orion.o gpu_orion.o
	$(NVCC) $(NVCCFLAGS) verify_strict_updates.cu cpu_orion.o gpu_orion.o \
		-I. -I.. -o verify_strict_updates -lnvToolsExt

verify_delta_source_index: verify_delta_source_index.cu cpu_orion.o gpu_orion.o
	$(NVCC) $(NVCCFLAGS) verify_delta_source_index.cu cpu_orion.o gpu_orion.o \
		-I. -I.. -o verify_delta_source_index -lnvToolsExt

clean:
	rm -f cpu_orion gpu_orion cpu_orion.o gpu_orion.o verify_strict_updates verify_delta_source_index
