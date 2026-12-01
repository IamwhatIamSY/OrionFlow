#pragma once
#include <cuda_runtime.h>
#include <cstdint>
// WCC on the original directed arcs: each arc unions its endpoints.
// Parent links strictly decrease. CAS retries if a representative changed.
template<class T> __device__ unsigned wcc_root(T* parent,unsigned v) {
 auto p=reinterpret_cast<unsigned*>(parent);
 unsigned next=atomicAdd(p+v,0u);
 while(next!=v){v=next;next=atomicAdd(p+v,0u);}return v;
}
template<class T> __device__ bool wcc_join(T* parent,unsigned u,unsigned v) {
 auto p=reinterpret_cast<unsigned*>(parent);bool changed=false;
 for(;;){u=wcc_root(parent,u);v=wcc_root(parent,v);if(u==v)return changed;
  unsigned hi=u>v?u:v,lo=u<v?u:v;
  if(atomicCAS(p+hi,hi,lo)==hi)return true;
 }
}
template<class T> __global__ void wcc_compress(T* parent,unsigned n) {
 for(unsigned v=blockIdx.x*blockDim.x+threadIdx.x;v<n;v+=blockDim.x*gridDim.x){unsigned root=wcc_root(parent,v);atomicExch(reinterpret_cast<unsigned*>(parent)+v,root);}
}
