#ifndef UPDATE_GENERATOR_H
#define UPDATE_GENERATOR_H

#pragma once

#include <omp.h>
#include <iostream>
#include <thrust/host_vector.h>
#include <vector>
#include <unordered_set>
#include <algorithm>
#include <cstdint>
#include <utility>
#include <limits>
#include <cstdlib>
#include <parallel/algorithm>

// 如果工程里没有统一定义 uint，可启用这一行
// using uint = unsigned int;

// from numerical recipes
inline uint64_t hash64(uint64_t u) {
  uint64_t v = u * 3935559000370003845ull + 2691343689449507681ull;
  v ^= v >> 21;
  v ^= v << 37;
  v ^= v >> 4;
  v *= 4768777513237032717ull;
  v ^= v << 20;
  v ^= v >> 41;
  v ^= v << 5;
  return v;
}

// 避免与系统 random 符号冲突，改名 RandState
struct RandState {
public:
  RandState(size_t seed) : state(seed) {}
  RandState() : state(0) {}
  RandState fork(uint64_t i) const { return RandState(hash64(hash64(i + state))); }
  RandState next() const { return fork(0); }
  size_t ith_rand(uint64_t i) const { return hash64(i + state); }
  size_t operator[](size_t i) const { return ith_rand(i); }
  size_t rand() { return ith_rand(0); }

private:
  uint64_t state = 0;
};

// a 32-bit hash function
inline uint32_t hash32(uint32_t a) {
  a = (a + 0x7ed55d16) + (a << 12);
  a = (a ^ 0xc761c23c) ^ (a >> 19);
  a = (a + 0x165667b1) + (a << 5);
  a = (a + 0xd3a2646c) ^ (a << 9);
  a = (a + 0xfd7046c5) + (a << 3);
  a = (a ^ 0xb55a4f09) ^ (a >> 16);
  return a;
}

template <class intT>
struct rMat {
  double a, ab, abc;
  intT n;
  intT h;

  rMat(intT _n, intT _seed, double _a, double _b, double _c) {
    n = _n;
    a = _a;
    ab = _a + _b;
    abc = _a + _b + _c;
    h = hash32((uint32_t)_seed);

    if (abc > 1.0) {
      std::cout << "in rMat: a + b + c add to more than 1\n";
      std::abort();
    }

    // n 必须是2的幂（去掉对 parlay 的依赖）
    if (n == 0 || (n & (n - 1)) != 0) {
      std::cout << "in rMat: n not a power of 2\n";
      std::abort();
    }
  }

  double hashDouble(intT i) const {
    return (double)hash32((uint32_t)i) /
           (double)std::numeric_limits<uint32_t>::max();
  }

  std::pair<intT, intT> rMatRec(intT nn, intT randStart, intT randStride) const {
    if (nn == 1) {
      return std::make_pair((intT)0, (intT)0);
    } else {
      std::pair<intT, intT> x = rMatRec(nn / 2, randStart + randStride, randStride);
      double r = hashDouble(randStart);

      if (r < a) {
        return x;
      } else if (r < ab) {
        return std::make_pair(x.first, (intT)(x.second + nn / 2));
      } else if (r < abc) {
        return std::make_pair((intT)(x.first + nn / 2), x.second);
      } else {
        return std::make_pair((intT)(x.first + nn / 2), (intT)(x.second + nn / 2));
      }
    }
  }

  std::pair<intT, intT> operator()(intT i) const {
    intT randStart  = (intT)hash32((uint32_t)((intT)(2 * i) * h));
    intT randStride = (intT)hash32((uint32_t)((intT)(2 * i + 1) * h));
    return rMatRec(n, randStart, randStride);
  }
};

// 无向边规范化打包：key(min(u,v), max(u,v))
inline uint64_t pack_undirected_edge(uint32_t u, uint32_t v) {
  uint32_t a = std::min(u, v);
  uint32_t b = std::max(u, v);
  return ((uint64_t)a << 32) | (uint64_t)b;
}

// 放在头文件里要 inline，避免多重定义
inline void batch_generator(
    uint n,
    uint m,
    thrust::host_vector<Edge>& edges,
    uint seed = 1,
    double a = 0.57,
    double b = 0.19,
    double c = 0.19,
    bool sort_edges = true)  // 新增参数：是否排序
{
  edges.clear();
  edges.reserve(m);

  // 无向简单图最大边数检查
  uint64_t max_undirected = (uint64_t)n * (uint64_t)(n - 1) / 2ull;
  if ((uint64_t)m > max_undirected) {
    std::cerr << "[batch_generator] warning: requested m=" << m
              << " exceeds max unique undirected edges=" << max_undirected
              << ", truncate to max.\n";
    m = (uint)max_undirected;
  }

  rMat<uint> gen(n, seed, a, b, c);
  // Candidate indices use 2*i*h modulo 2^32. An even h shortens the
  // sequence; e.g. seed 7 repeats after 2^26 candidates and cannot supply
  // 10^8 distinct edges. Preserve legacy streams whenever their period is
  // sufficient, and use an odd multiplier only for impossible requests.
  const uint32_t step = uint32_t(2u * gen.h);
  const uint64_t divisor = step ? uint64_t(step & (0u - step)) : (1ull << 32);
  const uint64_t period = (1ull << 32) / divisor;
  if (uint64_t(m) >= period) {
    gen.h |= 1u;
    std::cout << "[R-MAT period repair] candidate_period=" << period
              << " requested=" << m << " multiplier made odd\n";
  }

  std::unordered_set<uint64_t> seen;
  seen.reserve((size_t)(m * 1.3));

  uint64_t idx_base = 0;
  const uint batch_size = std::max<uint>(m, 1u << 20);
  const int max_rounds = 30;

  for (int round = 0; round < max_rounds && edges.size() < m; ++round) {
    // Keep candidate index order until the requested sample is complete.
    // Sorting candidates before truncation preferentially selected low vertex
    // IDs (e.g. a 10k LJ batch contained only four source vertices).
    // Indexed output is deterministic across OpenMP thread counts.
    std::vector<uint64_t> candidates(batch_size);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)batch_size; ++i) {
      auto e = gen((uint)(idx_base + (uint64_t)i));
      candidates[i] = pack_undirected_edge(e.first, e.second);
    }

    // Take the first m distinct, non-self-loop R-MAT samples in generation
    // order. Sort only the completed batch below, without changing its set.
    for (uint64_t k : candidates) {
      uint uu = (uint)(k >> 32);
      uint vv = (uint)(k & 0xFFFFFFFFu);
      if (uu == vv) continue;
      if (seen.insert(k).second) {
        Edge e = {uu, vv};
        edges.push_back(e);
        if (edges.size() == m) break;
      }
    }

    idx_base += batch_size;
  }

  if (edges.size() < m) {
    std::cerr << "[batch_generator] warning: only generated "
              << edges.size() << " unique undirected non-self-loop edges, less than requested "
              << m << ". Try increasing max_rounds or adjusting RMAT params.\n";
  }

  // 4) 并行排序（如果需要）
  if (sort_edges && edges.size() > 1) {
    // 使用 lambda 函数定义比较规则：先按源顶点，再按目的顶点
    auto edge_cmp = [](const Edge& a, const Edge& b) {
      if (a.source != b.source) return a.source < b.source;
      return a.end < b.end;
    };
    
    // 获取可用线程数
    int num_threads = 1;
    #pragma omp parallel
    {
      #pragma omp single
      num_threads = omp_get_num_threads();
    }
    
    // 对于小数组，使用串行排序可能更优
    const size_t serial_threshold = 100000;  // 10万条边以下使用串行排序
    if (edges.size() < serial_threshold) {
      std::sort(edges.begin(), edges.end(), edge_cmp);
    } else {
      // 使用 OpenMP 并行排序
      // 方法1: 使用 __gnu_parallel::sort (GNU extension)
      #ifdef _OPENMP
      __gnu_parallel::sort(edges.begin(), edges.end(), edge_cmp);
      #else
      // 方法2: 手动实现并行排序（分区+归并）
      // 将数据分块，各线程独立排序，然后归并
      std::vector<Edge> temp(edges.size());
      
      #pragma omp parallel
      {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        
        size_t chunk_size = (edges.size() + nth - 1) / nth;
        size_t start = tid * chunk_size;
        size_t end = std::min(start + chunk_size, edges.size());
        
        if (start < edges.size()) {
          std::sort(edges.begin() + start, edges.begin() + end, edge_cmp);
        }
        
        #pragma omp barrier
        
        // 多路归并（简单实现：使用二分归并层级）
        for (int step = 1; step < nth; step *= 2) {
          if (tid % (step * 2) == 0 && tid + step < nth) {
            size_t left_start = tid * chunk_size;
            size_t left_end = std::min(left_start + chunk_size * step, edges.size());
            size_t right_start = (tid + step) * chunk_size;
            size_t right_end = std::min(right_start + chunk_size * step, edges.size());
            
            if (right_start < edges.size()) {
              std::merge(edges.begin() + left_start, 
                        edges.begin() + left_end,
                        edges.begin() + right_start,
                        edges.begin() + right_end,
                        temp.begin() + left_start,
                        edge_cmp);
              
              // 复制回原数组
              std::copy(temp.begin() + left_start, 
                       temp.begin() + (left_end + (right_end - right_start)),
                       edges.begin() + left_start);
            }
          }
          #pragma omp barrier
        }
      }
      #endif
    }
  }
  // Workload identity is emitted before every caller's update timer. All
  // systems use the sorted shared stream, so this deterministic fingerprint
  // detects stale binaries or mismatched generator parameters.
  uint64_t stream_hash = 14695981039346656037ull;
  for (const auto& edge : edges) {
    uint64_t key = ((uint64_t)edge.source << 32) | (uint64_t)edge.end;
    for (unsigned byte = 0; byte < 8; ++byte) {
      stream_hash ^= (key >> (8 * byte)) & 0xffull;
      stream_hash *= 1099511628211ull;
    }
  }
  std::cout << "UPDATE_STREAM protocol=rmat-generation-order-v2 vertices="
            << n << " batch=" << edges.size() << " seed=" << seed
            << " hash=" << stream_hash << std::endl;
}

#endif // UPDATE_GENERATOR_H
