#ifndef	GPU_ERROR_CHECK_CUH
#define	GPU_ERROR_CHECK_CUH

//#include <string>
//#include <sstream>
//#include <stdexcept>
#include <cuda_runtime.h>

inline size_t getGPUFreememory() {
    size_t free_bytes, total_bytes;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err == cudaSuccess) {
        return free_bytes;
    } else {
        printf("Failed to get GPU memory info: %s\n", cudaGetErrorString(err));
        return 0;  // 返回0表示获取失败
    }
}

inline void printGpuMemory(const std::string& label) {
    size_t free_bytes, total_bytes;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err == cudaSuccess) {
        double free_gb = free_bytes / 1024.0 / 1024.0 / 1024.0;
        double total_gb = total_bytes / 1024.0 / 1024.0 / 1024.0;
        printf("[%s] GPU Memory: Free %.2f GB / Total %.2f GB\n", label.c_str(), free_gb, total_gb);
    } else {
        printf("[%s] Failed to get GPU memory info: %s\n", label.c_str(), cudaGetErrorString(err));
    }
}

#define gpuErrorcheck(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

#endif	//	GPU_ERROR_CHECK_CUH
