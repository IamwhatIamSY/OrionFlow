#pragma once

#include <stdio.h>
#include <assert.h>
#include <stdlib.h>
#include <vector>
#include <tuple>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <immintrin.h>
#include <atomic>
#include <unistd.h>
#include <stdint.h>
#include <queue>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <iomanip>
#include "../shared/globals.hpp"

// OpenMP for parallelism
#include <omp.h>

#include "lock.h"

#define temp_pfor for

#if defined(LONG)
typedef ull uint_t;
typedef int64_t int_t;
#else
typedef ull uint_t;
typedef int32_t int_t;
#endif

#define NULL_VAL (UINT32_MAX)
#define SENT_VAL (UINT32_MAX - 1)

typedef struct _edge {
  uint32_t dest;
  uint32_t value;
} edge_t;

// typedef struct _pair_double {
  // double x;
  // double y;
// } pair_double;

typedef struct _pair_loc {
  uint_t loc;
  uint32_t dest;
  uint32_t value;
} pair_loc;

typedef struct _node {
  uint_t beginning;
  uint_t end;
  uint32_t num_neighbors;
} node_t;

typedef struct edge_list {
  uint_t N;
  uint_t non_null;
  uint32_t H;
  uint32_t logN;
  uint32_t loglogN;
  uint32_t mask_for_leaf;
  uint32_t leaf_num;
  uint32_t * vals;
  uint32_t * dests;
  std::vector<std::vector<pair_loc>> temp_edges;
  LOCK *leaf_locks;
  bool *dist_flag;
  double density_limit;
} edge_list_t;

class PMA {
public:
  edge_list_t edges;
  std::vector<node_t> nodes;
  uint_t full_num;

  double upper_density_bound[32];
  double lower_density_bound[32];

  PMA(uint32_t init_n = 32);
  PMA(PMA &other);
  ~PMA();
  void double_list();
  void half_list();

  void slide_right(uint_t index, uint32_t *vals, uint32_t *dests);
  void slide_left(uint_t index, uint32_t *vals, uint32_t *dests);
  void redistribute(uint_t index, ull len);
  void redistribute_par(uint_t index, ull len);
  void redistribute_with_temp(uint_t index, ull len);
  uint_t fix_sentinel(uint32_t node_index, uint_t in);
  void print_array(uint_t index, uint32_t len);
  uint32_t find_value(uint32_t src, uint32_t dest);
  void print_graph();
  void add_node();

  void build_from_edges(Edge* udpateEdges, ull vertex_count, ull edge_count);
  void build_from_csr(uint_t *node_pointers, uint32_t *edge_list, ull vertex_count, ull edge_count);
  uint32_t binary_find_leaf(uint32_t begin_id, uint32_t end_id, uint32_t dest);
  uint_t binary_find_elem(uint_t begin_idx, uint_t end_idx, uint32_t dest);

  void add_edge_batch_wrapper(Edge* updates, ull edge_count);
  bool add_edge_once(uint32_t src, uint32_t dest, uint32_t value);
  int add_edge_lock(uint32_t src, uint32_t dest, uint32_t value,  uint32_t leaf_begin, uint32_t leaf_end, uint32_t leaf_id);
  bool add_edge_serial(uint32_t src, uint32_t dest, uint32_t value);

  void remove_edge_batch_wrapper(uint32_t *sources, uint32_t *dests, ull edge_count);
  void remove_edge_fast(uint32_t src, uint32_t dest);
  bool remove_edge_once(uint32_t src, uint32_t loc_to_remove);
  int remove_edge_lock(uint32_t src, uint32_t dest, uint32_t value, uint32_t leaf_begin, uint32_t leaf_end, uint32_t leaf_id);
  bool remove_edge_serial(uint32_t src, uint32_t dest, uint32_t value);

  void insert(uint_t index, uint32_t elem_dest, uint32_t elem_value, uint32_t src);
  bool insert_dist(uint_t leaf_index);
  bool insert_dist_serial(uint_t leaf_index);
  bool insert_dist_batch(uint32_t leaf_id);

  void remove(uint_t index, uint32_t elem_dest, uint32_t src);
  bool remove_dist_lock(uint_t leaf_index);
  bool remove_dist_batch(uint_t leaf_index);
  bool remove_dist_serial(uint_t leaf_index);
  
  void grab_locks_range(uint_t begin, uint_t len);
  void release_locks_range(uint_t begin, uint_t len);

  ull get_size();
  ull get_n();
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> get_edges();
  void clear();
  uint32_t find_contaning_node(uint_t index);

  uint32_t num_neighbors(uint32_t node) {
    return nodes[node].num_neighbors;
  }

  ull num_edges() {
    ull num = 0;
    for (ull i = 0; i < get_n(); i++) {
      num += num_neighbors(i);
    }
    return num;
  }
};



