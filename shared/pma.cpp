#include "pma.h"

static inline uint_t find_node(uint_t index, uint_t len) { return (index / len) * len; }

static uint_t find_leaf(edge_list_t *list, uint_t index) {
  return index & list->mask_for_leaf;
}

static uint_t find_prev_valid(uint32_t volatile  * volatile dests, uint_t start) {
  while (dests[start] == NULL_VAL) {
    start--;
  }
  return start;
}

uint_t inline next_leaf(uint_t index, int loglogN) {
  return ((index >> loglogN) + 1) << (loglogN);
}

void PMA::clear() {
  printf("clear called\n");
  uint_t n = 0;
  
  free((void*)edges.vals);
  free((void*)edges.dests);
  free((void*)edges.leaf_locks);
  free((void*)edges.dist_flag);
  edges.N = 2UL << bsr_word(n);
  edges.loglogN = bsr_word(bsr_word(edges.N) + 1);
  edges.logN = (1 << edges.loglogN);
  edges.leaf_num = edges.N / edges.logN;
  edges.H = bsr_word(edges.leaf_num);
}

std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> PMA::get_edges() {
  ull n = get_n();
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> output;

  for (uint_t i = 0; i < n; i++) {
    uint_t start = nodes[i].beginning;
    uint_t end = nodes[i].end;
    for (uint_t j = start + 1; j < end; j++) {
      if (edges.dests[j]!=NULL_VAL) {
        output.push_back(
            std::make_tuple(i, edges.dests[j], edges.vals[j]));
      }
    }
  }
  return output;
}

ull PMA::get_n() {
  ull size = nodes.size();
  return size;
}

ull PMA::get_size() {
  ull size = nodes.capacity() * sizeof(node_t);
  size += sizeof(PMA);
  std::cout << "Current CPU PMA array size (GB): " << (ull)edges.N * sizeof(edge_t) / (1024.0 * 1024.0 * 1024.0) << std::endl;
  size += (ull)edges.N * sizeof(edge_t);
  size += sizeof(LOCK) * edges.leaf_num;
  size += sizeof(bool) * edges.leaf_num;
  return size;
}

void PMA::print_array(uint_t index, uint32_t len) {
  for (uint_t i = index; i < index + len; i++) {
#if defined(LONG)
    printf("(%lu, %u) ", i, edges.dests[i]);
#else
    printf("(%u, %u) ", i, edges.dests[i]);
#endif
  }
  printf("\n");
}

uint_t get_density_count(edge_list_t *list, uint_t index, uint_t len) {
  uint32_t * dests = (uint32_t *) list->dests;
  uint_t full = 0;
#ifdef  __AVX__
  if (len >= 8) {
    uint_t null_count = 0;
    for (uint_t i = index; i < index+len; i+=8) {
      __m256i a = _mm256_loadu_si256((__m256i *)& dests[i]);
      __m256i b =  _mm256_set1_epi32(NULL_VAL);
      uint32_t add = __builtin_popcount(_mm256_movemask_ps((__m256)_mm256_cmpeq_epi32(a, b)));
      null_count += add;
    }
    full = len - null_count;
    return full;
  }
#endif
  for (uint_t i = index; i < index+len; i+=4) {
      uint32_t add = (dests[i]!=NULL_VAL) + (dests[i+1]!=NULL_VAL) + (dests[i+2]!=NULL_VAL) + (dests[i+3]!=NULL_VAL);
      full+=add;
  }
  return full;
}

double get_density(edge_list_t *list, uint_t index, uint_t len) {
  double full_d = (double)get_density_count(list, index, len);
  return full_d / len;
}

double get_density_with_temp(edge_list_t *list, uint_t index, uint_t len) {
    uint_t main_count = get_density_count(list, index, len);
    uint_t temp_count = 0;
    uint_t leaf_start = index / list->logN;
    uint_t leaf_end = (index + len - 1) / list->logN;
    for (uint_t leaf_id = leaf_start; leaf_id <= leaf_end; ++leaf_id) {
        temp_count += list->temp_edges[leaf_id].size();
    }

    return double(main_count + temp_count) / double(len);
}

bool check_no_full_leaves(edge_list_t *list, uint_t index, uint_t len) {
  for (uint_t i = index; i < index + len; i+= list->logN) {
    bool full = true;
    for (uint_t j = i; j < i + list->logN; j++) {
       if (list->dests[j]==NULL_VAL) {
        full = false;
      }
    }
    if (full) {
      return false;
    }
  }
  return true;
}

int get_depth(edge_list_t *list, uint_t len) { return bsr_word(list->N / len); }

pair_double density_bound(edge_list_t *list, int depth) {
  pair_double pair;
  pair.x = 1.0 / 4.0 - ((.125 * depth) / list->H);
  pair.y = 3.0 / 4.0 + ((.25 * depth) / list->H);
  if (pair.y > list->density_limit) {
    pair.y = list->density_limit-.001;
  }
  return pair;
}

uint_t PMA::fix_sentinel(uint32_t node_index, uint_t in) {
  nodes[node_index - 1].end = in;
  nodes[node_index].beginning = in;
  if (node_index == nodes.size() - 1) {
    nodes[node_index].end = edges.N - 1;
  }
  return nodes[node_index].beginning + nodes[node_index].num_neighbors;
}

void PMA::redistribute(uint_t index, ull len) {
  uint32_t *space_vals;
  uint32_t *space_dests;
  uint32_t * vals = (uint32_t *) edges.vals;
  uint32_t  * dests = (uint32_t *) edges.dests;
  uint_t j = 0;
  space_vals = (uint32_t *)malloc(len * sizeof(*(edges.vals)));
  space_dests = (uint32_t *)malloc(len * sizeof(*(edges.dests)));

  for (uint_t i = index; i < index + len; i+=8) {
    for (uint_t k = i; k < i+8; k++) {
      space_vals[j] = vals[k];
      space_dests[j] = dests[k];
      j += (space_dests[j]!=NULL_VAL);
    }
    memset (__builtin_assume_aligned((void*)&vals[i], 32), 0, 8*sizeof(uint32_t));
    memset (__builtin_assume_aligned((void*)&dests[i], 32), NULL_VAL, 8*sizeof(uint32_t));
  }
  
  uint_t num_leaves = len >> edges.loglogN;
  uint_t count_per_leaf = j / num_leaves;
  uint_t extra = j % num_leaves;
  __builtin_prefetch ((void *)&nodes, 0, 3);

  uint_t end_sentinel = 0;
  for (uint_t i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = index + (edges.logN * (i));
    uint_t j2 = count_per_leaf*i + std::min(i,extra);
    uint_t j3 = j2;
    memcpy(__builtin_assume_aligned((void*)&vals[in],16), (void*)&space_vals[j2], count_for_leaf*sizeof(uint32_t));
    if (end_sentinel > in + count_for_leaf) {
      memcpy(__builtin_assume_aligned((void*)&dests[in], 16), (void*)&space_dests[j2], count_for_leaf*sizeof(uint32_t));
    } else { 
      for (uint_t k = in; k < count_for_leaf+in; k++) {
        dests[k] = space_dests[j3];
        if (dests[k]==SENT_VAL) {
          uint32_t node_index = vals[k];
          end_sentinel = fix_sentinel(node_index, k);
        }
        j3++;
      }
    }
  }
  free(space_dests);
  free(space_vals);
}

void PMA::redistribute_with_temp(uint_t index, ull len) {
  uint32_t *space_vals = (uint32_t *)malloc(len * sizeof(*(edges.vals)));
  uint32_t *space_dests = (uint32_t *)malloc(len * sizeof(*(edges.dests)));
  uint32_t *vals = (uint32_t *) edges.vals;
  uint32_t  *dests = (uint32_t *) edges.dests;
  uint_t j = 0;

  for (uint_t i = index; i < index + len; i += edges.logN) {
    uint32_t leaf_id = i / edges.logN;
    if (!edges.temp_edges[leaf_id].empty()) {
      uint_t size = edges.temp_edges[leaf_id].size() + edges.logN;
      pair_loc *merge = new pair_loc[size];
      for (uint_t k = 0; k < edges.logN; k++) {
        merge[k] = {i + k, dests[i + k], vals[i + k]};
      }
      for (uint_t k = 0; k < edges.temp_edges[leaf_id].size(); k++) {
        merge[k + edges.logN] = edges.temp_edges[leaf_id][k];
      }
      std::sort(merge, merge + size,
          [](const pair_loc& a, const pair_loc& b) {
          if (a.loc != b.loc) return a.loc < b.loc;
            return a.dest < b.dest;
      });

      for (uint_t k = 0; k < size; k++) {
        space_vals[j] = merge[k].value;
        space_dests[j] = merge[k].dest;
        j += (space_dests[j]!=NULL_VAL);
      }
      free((void*)merge);
      edges.temp_edges[leaf_id].clear();
    } else {
      for (uint_t k = i; k < i + edges.logN; k++) {
        space_vals[j] = vals[k];
        space_dests[j] = dests[k];
        j += (space_dests[j]!=NULL_VAL);
      }
    }
    memset (__builtin_assume_aligned((void*)&vals[i], 32), 0, edges.logN*sizeof(uint32_t));
    memset (__builtin_assume_aligned((void*)&dests[i], 32), NULL_VAL, edges.logN*sizeof(uint32_t));
  }
  
  uint_t num_leaves = len >> edges.loglogN;
  uint_t count_per_leaf = j / num_leaves;
  uint_t extra = j % num_leaves;
  __builtin_prefetch ((void *)&nodes, 0, 3);

  uint_t end_sentinel = 0;
  for (uint_t i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = index + (edges.logN * (i));
    uint_t j2 = count_per_leaf*i + std::min(i,extra);
    uint_t j3 = j2;
    memcpy(__builtin_assume_aligned((void*)&vals[in], 32), (void*)&space_vals[j2], count_for_leaf*sizeof(uint32_t));
    if (end_sentinel > in + count_for_leaf) {
      memcpy(__builtin_assume_aligned((void*)&dests[in], 32), (void*)&space_dests[j2], count_for_leaf*sizeof(uint32_t));
    } else { 
      for (uint_t k = in; k < count_for_leaf+in; k++) {
        dests[k] = space_dests[j3];
        if (dests[k]==SENT_VAL) {
          uint32_t node_index = vals[k];
          end_sentinel = fix_sentinel(node_index, k);
        }
        j3++;
      }
    }
  }
  free(space_dests);
  free(space_vals);
}

void PMA::redistribute_par(uint_t index, ull len) {
  uint32_t *space_vals;
  uint32_t *space_dests;
  uint32_t * vals = (uint32_t *) edges.vals;
  uint32_t  * dests = (uint32_t *) edges.dests;
  uint_t j = 0;
  
  space_vals = (uint32_t *)malloc(len * sizeof(*(edges.vals)));
  space_dests = (uint32_t *)malloc(len * sizeof(*(edges.dests)));

  for (uint_t i = index; i < index + len; i+=8) {
    for (uint_t k = i; k < i+8; k++) {
      space_vals[j] = vals[k];
      space_dests[j] = dests[k];
      j += (space_dests[j]!=NULL_VAL);
    }
    memset (__builtin_assume_aligned((void*)&vals[i], 32), 0, 8*sizeof(uint32_t));
    memset (__builtin_assume_aligned((void*)&dests[i], 32), NULL_VAL, 8*sizeof(uint32_t));
  }

  uint_t num_leaves = len >> edges.loglogN;
  uint_t count_per_leaf = j / num_leaves;
  uint_t extra = j % num_leaves;
  __builtin_prefetch ((void *)&nodes, 0, 3);

  uint_t end_sentinel = 0;
  #pragma omp parallel for
  for (ull i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = index + (edges.logN * (i));
    uint_t j2 = count_per_leaf*i + std::min(i, (ull)extra);
    uint_t j3 = j2;
    memcpy(__builtin_assume_aligned((void*)&vals[in],16), (void*)&space_vals[j2], count_for_leaf*sizeof(uint32_t));
    if (end_sentinel > in + count_for_leaf) {
      memcpy(__builtin_assume_aligned((void*)&dests[in], 16), (void*)&space_dests[j2], count_for_leaf*sizeof(uint32_t));
    } else { 
      for (uint_t k = in; k < count_for_leaf+in; k++) {
        dests[k] = space_dests[j3];
        if (dests[k]==SENT_VAL) {
          // fixing pointer of node that goes to this sentinel
          uint32_t node_index = vals[k];
          end_sentinel = fix_sentinel(node_index, k);
        }
        j3++;
      }
    }
  }
  
  free(space_dests);
  free(space_vals);
}

void PMA::double_list() {
  printf("Double list \n");
  edges.N = edges.N * 2;
  edges.loglogN = bsr_word(bsr_word(edges.N) + 1);
  edges.logN = (1 << edges.loglogN);
  edges.mask_for_leaf = ~(edges.logN - 1);
  edges.density_limit = ((double) edges.logN - 1)/edges.logN;
  edges.leaf_num = edges.N / edges.logN;
  edges.H = bsr_word(edges.leaf_num);
  for (uint32_t i = 0; i <= edges.H; i++) {
    upper_density_bound[i] = density_bound(&edges, i).y;
    lower_density_bound[i] = density_bound(&edges, i).x;
  }
  
  uint32_t * vals = (uint32_t *)edges.vals;
  uint32_t * dests = (uint32_t *)edges.dests;
  uint32_t *space_vals = (uint32_t *)malloc(edges.N / 2 * sizeof(*(edges.vals)));
  uint32_t *space_dests = (uint32_t *)malloc(edges.N / 2 * sizeof(*(edges.dests)));
  
  uint_t j = 0;
  for (uint_t i = 0; i < edges.N / 2; i+=8) {
    for (uint_t k = i; k < i+8; k++) {
      space_vals[j] = vals[k];
      space_dests[j] = dests[k];
      j += (space_dests[j]!=NULL_VAL);
    }
  }
  
  uint_t num_leaves = edges.leaf_num;
  uint_t count_per_leaf = j / num_leaves;
  uint_t extra = j % num_leaves;
  
  uint32_t *new_dests = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.dests)));
  uint32_t *new_vals = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.vals)));
  LOCK *new_leaf_locks = (LOCK *)aligned_alloc(32, num_leaves * sizeof(*(edges.leaf_locks)));
  bool *new_dist_flag = (bool *)aligned_alloc(32, num_leaves * sizeof(*(edges.dist_flag)));
  edges.temp_edges.resize(num_leaves);  

  #pragma omp parallel for
  for (ull i = 0; i < edges.N; i++) {
    new_vals[i] = 0;
    new_dests[i] = NULL_VAL;
  }

  #pragma omp parallel for
  for (ull i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = ((i) << edges.loglogN);
    uint_t j2 = count_per_leaf*i +std::min(i, (ull)extra);
    uint_t j3 = j2;
    for(uint_t k = in; k < count_for_leaf+in; k++) {
      new_vals[k] = space_vals[j2];
      j2++;
    }
    for (uint_t k = in; k < count_for_leaf+in; k++) {
      new_dests[k] = space_dests[j3];
      if (new_dests[k]==SENT_VAL) {
        uint32_t node_index = space_vals[j3];
        fix_sentinel(node_index, k);
      }
      j3++;
    }
    new_leaf_locks[i].init();
    new_dist_flag[i] = false;
  }

  free(space_dests);
  free(space_vals);

  free((void*)edges.vals);
  edges.vals = new_vals;
  free((void*)edges.dests);
  edges.dests = new_dests;
  free((void*)edges.leaf_locks);
  edges.leaf_locks = new_leaf_locks;
  free((void*)edges.dist_flag);
  edges.dist_flag = new_dist_flag;
}

void PMA::half_list() {
  printf("Half list \n");
  edges.N = edges.N / 2;
  edges.loglogN = bsr_word(bsr_word(edges.N) - 1);
  edges.logN = (1 << edges.loglogN);
  edges.mask_for_leaf = ~(edges.logN - 1);
  edges.density_limit = ((double) edges.logN - 1)/edges.logN;
  edges.leaf_num = edges.N / edges.logN;
  edges.H = bsr_word(edges.leaf_num);
  for (uint32_t i = 0; i <= edges.H; i++) {
    upper_density_bound[i] = density_bound(&edges, i).y;
    lower_density_bound[i] = density_bound(&edges, i).x;
  }

  uint32_t * vals = (uint32_t *)edges.vals;
  uint32_t * dests = (uint32_t *)edges.dests;
  uint32_t *space_vals = (uint32_t *)malloc(edges.N * sizeof(*(edges.vals)));
  uint32_t *space_dests = (uint32_t *)malloc(edges.N * sizeof(*(edges.dests)));

  uint_t j = 0;
  for (uint_t i = 0; i < edges.N * 2; i+=8) {
    for (uint_t k = i; k < i+8; k++) {
      space_vals[j] = vals[k];
      space_dests[j] = dests[k];
      j += (space_dests[j]!=NULL_VAL);
    }
  }

  uint_t num_leaves = edges.leaf_num;
  uint_t count_per_leaf = j / num_leaves;
  uint_t extra = j % num_leaves;
  
  uint32_t *new_dests = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.dests)));
  uint32_t *new_vals = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.vals)));
  LOCK *new_leaf_locks = (LOCK *)aligned_alloc(32, num_leaves * sizeof(*(edges.leaf_locks)));
  bool *new_dist_flag = (bool *)aligned_alloc(32, num_leaves * sizeof(*(edges.dist_flag)));
  edges.temp_edges.resize(num_leaves);  

  #pragma omp parallel for
  for (ull i = 0; i < edges.N; i++) {
    new_vals[i] = 0;
    new_dests[i] = NULL_VAL;
  }

  #pragma omp parallel for
  for (ull i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = ((i) << edges.loglogN);
    uint_t j2 = count_per_leaf*i + std::min(i, (ull)extra);
    uint_t j3 = j2;
    for(uint_t k = in; k < count_for_leaf+in; k++) {
      new_vals[k] = space_vals[j2];
      j2++;
    }
    for (uint_t k = in; k < count_for_leaf+in; k++) {
      new_dests[k] = space_dests[j3];
      if (new_dests[k]==SENT_VAL) {
        uint32_t node_index = space_vals[j3];
        fix_sentinel(node_index, k);
      }
      j3++;
    }
    new_leaf_locks[i].init();
    new_dist_flag[i] = false;
  }

  free(space_dests);
  free(space_vals);

  free((void*)edges.vals);
  edges.vals = new_vals;
  free((void*)edges.dests);
  edges.dests = new_dests;
  free((void*)edges.leaf_locks);
  edges.leaf_locks = new_leaf_locks;
  free((void*)edges.dist_flag);
  edges.dist_flag = new_dist_flag;
}

void PMA::slide_right(uint_t index, uint32_t *vals, uint32_t *dests) {
  uint32_t next_leaf = find_leaf(&edges, index) + edges.logN;
  uint32_t el_val = vals[index];
  uint32_t el_dest = dests[index];
  dests[index] = NULL_VAL;
  vals[index] = 0;

  index++;

  while (index < next_leaf && (dests[index]!=NULL_VAL)) {
    uint32_t temp_val = vals[index];
    uint32_t temp_dest = dests[index];
    vals[index] = el_val;
    dests[index] = el_dest;
    if (el_dest == SENT_VAL) {
      uint32_t node_index = el_val;
      fix_sentinel(node_index, index);
    }
    el_val = temp_val;
    el_dest = temp_dest;
    index++;
  }

  if (el_dest == SENT_VAL) {
    uint32_t node_index = el_val;
    fix_sentinel(node_index, index);
  }

  vals[index] = el_val;
  dests[index] = el_dest;
}

void PMA::slide_left(uint_t index, uint32_t *vals, uint32_t *dests) {
  uint32_t next_leaf = find_leaf(&edges, index) + edges.logN;
  while (index + 1 < next_leaf) {
    uint32_t temp_val = vals[index+1];
    uint32_t temp_dest = dests[index+1];
    vals[index] = temp_val;
    dests[index] = temp_dest;
    if (temp_dest == SENT_VAL) {
      uint32_t node_index = temp_val;
      fix_sentinel(node_index, index);
    }
    if (dests[index] == NULL_VAL) {
      break;
    }
    index++;
  }

  if (index + 1 == next_leaf) {
    vals[index] = 0;
    dests[index] = NULL_VAL;
  }
}

uint_t binary_search(const edge_list_t *list, uint32_t elem_dest, uint32_t elem_val, uint_t start, uint_t end) {
  uint32_t *dests = (uint32_t *) list->dests;
  uint_t mid = (start + end) / 2;
  while (start + 1 < end) {
    __builtin_prefetch ((void *)&dests[(mid+end)/2], 0, 3);
    __builtin_prefetch ((void *)&dests[(start + mid)/2], 0, 3);
    uint32_t item_dest = dests[mid];

    if (item_dest==NULL_VAL) {
      uint_t check = next_leaf(mid, list->loglogN);
      if (check > end) {
        end = mid;
        mid = (start + end) / 2;
        __builtin_prefetch ((void *)&dests[mid], 0, 3);
        continue;
      }
      if (dests[check]==NULL_VAL) {
        uint_t early_check = find_prev_valid(dests, mid);
        if (dests[early_check] == SENT_VAL) {
          return early_check + 1;
        }
        if (early_check < start) {
          start = mid;
          mid = (start + end) / 2;
          __builtin_prefetch ((void *)&dests[mid], 0, 3);
          continue;
        }  
        check = early_check;
      } 
      uint32_t dest = dests[check];
      if (elem_dest == dest) {
        return check;
      } else if (elem_dest < dest) {
        end = find_prev_valid(dests, mid) + 1;
      } else {
        if (check == start) {
          start = check + 1;
        } else {
          start = check;
        }
      }
      mid = (start + end) / 2;
      __builtin_prefetch ((void *)&dests[mid], 0, 3);
      continue;
    }

    if (elem_dest < item_dest) {
      end = mid;
      mid = (start + end) / 2;
    } else if (elem_dest > item_dest) {
      start = mid;
      mid = (start + end) / 2;
    } else if (elem_dest == item_dest) {
      return mid;
    }
  }
  if (end < start) {
    start = end;
  }

  if ((dests[start]==NULL_VAL) && (dests[end]==NULL_VAL)) {
    end = start;
  }

  if (elem_dest <= dests[start] && (dests[start]!=NULL_VAL)) {
    end = start;
  }
  return end;
}

uint_t sequential_search(const edge_list_t *list, uint32_t dest, uint_t start, uint_t end) {
  uint32_t *dests = (uint32_t *) list->dests;
  for (uint32_t i = start; i < end; ++i) {
    if (dests[i] >= dest) {
      return i;
    }
  }
  return end; // Return end if not found
}

uint32_t PMA::find_value(uint32_t src, uint32_t dest) {
  uint32_t e_value = 0;
  uint32_t e_dest = dest;
  uint_t loc = binary_search(&edges, e_dest, e_value, nodes[src].beginning + 1, nodes[src].end);
  e_dest = edges.dests[loc];
  e_value = edges.vals[loc];

  if ((e_dest != NULL_VAL) && e_dest == dest) {
    return e_value;
  } else {
    return 0;
  }
}

uint32_t PMA::find_contaning_node(uint_t index) {
  uint32_t start = 0; 
  uint32_t end = nodes.size()-1;
  while (end - start > 1) {
    uint32_t middle = (end + start) / 2;
    uint_t node_start = nodes[middle].beginning;
    uint_t node_end = nodes[middle].end;
    if ( index >= node_start && index < node_end){
      return middle;
    } else if (index < node_start) {
      end = middle;
    } else if (index >= node_end) {
      start = middle;
    } else {
      printf("should not happen\n");
    }
  }
  if ( index >= nodes[start].beginning && index < nodes[start].end){
    return start;
  } else if ( index >= nodes[end].beginning && index < nodes[end].end) {
    return end;
  } else if (index >= nodes[nodes.size() - 1].end) {
      return nodes.size() - 1;
  } else {
    return find_contaning_node(index);
  }
}

void PMA::insert(uint_t index, uint32_t elem_dest, uint32_t elem_val, uint32_t src) {
  uint32_t * vals = (uint32_t *) edges.vals;
  uint32_t * dests = (uint32_t *) edges.dests;
  if (dests[index] == NULL_VAL) {
    vals[index] = elem_val;
    dests[index] = elem_dest;
  } else {
    slide_right(index, vals, dests);
    vals[index] = elem_val;
    dests[index] = elem_dest;
  }
}

bool PMA::insert_dist(uint_t leaf_index) {
  uint32_t level = edges.H - 1;
  uint_t len = edges.logN * 2;
  uint_t node_index = find_node(leaf_index, len);
  double density_b = upper_density_bound[level];

  grab_locks_range(node_index, len);
  double density = get_density(&edges, node_index, len);

  while (density >= density_b) {
    len *= 2;
    if (len <= edges.N) {
      level--;
      density_b = upper_density_bound[level];
      release_locks_range(node_index, len/2);
      node_index = find_node(node_index, len);
      grab_locks_range(node_index, len);
      density = get_density(&edges, node_index, len);
    } else {
      printf("error double listed when it shouldn't have \n");
      return false;
    }
  }

  redistribute(node_index, len);
  release_locks_range(node_index, len);
  return true;
}

bool PMA::insert_dist_serial(uint_t leaf_index) {
  uint32_t level = edges.H - 1;
  uint_t len = edges.logN * 2;
  uint_t node_index = find_node(leaf_index, len);
  double density_b = upper_density_bound[level];
  double density = get_density(&edges, node_index, len);

  while (density >= density_b) {
    len *= 2;
    if (len <= edges.N) {
      level--;
      density_b = upper_density_bound[level];
      node_index = find_node(node_index, len);
      density = get_density(&edges, node_index, len);
    } else {
      printf("error double listed when it shouldn't have \n");
      return false;
    }
  }

  redistribute(node_index, len);
  return true;
}

bool PMA::insert_dist_batch(uint32_t leaf_id) {
  uint_t len = edges.logN * 2;
  uint_t leaf_index = leaf_id * edges.logN;
  uint_t node_index = find_node(leaf_index, len);
  
  if (!edges.dist_flag[leaf_id]) {
    return true;
  }

  grab_locks_range(node_index, len);

  if (!edges.dist_flag[leaf_id]) {
    release_locks_range(node_index, len);
    return true;
  }

  uint32_t level = edges.H - 1;
  double density_b = upper_density_bound[level];
  double density = get_density_with_temp(&edges, node_index, len);

  while (density >= density_b) {
    len *= 2;
    if (len <= edges.N) {
      release_locks_range(node_index, len/2);
      level--;
      density_b = upper_density_bound[level];
      node_index = find_node(node_index, len);
      grab_locks_range(node_index, len);
      density = get_density_with_temp(&edges, node_index, len);
    } else {
      printf("error doubel listed when it shouldn't have \n");
      return false;
    }
  }
  redistribute_with_temp(node_index, len);
  for (uint_t i = node_index / edges.logN; i < (node_index + len) / edges.logN; ++i) {
    edges.dist_flag[i] = false;
  }
  release_locks_range(node_index, len);
  return true;
}

bool PMA::remove_dist_lock(uint_t leaf_index) {
  uint32_t level = edges.H - 1;
  uint_t len = edges.logN * 2;
  uint_t node_index = find_node(leaf_index, len);
  double density_b = lower_density_bound[level];

  grab_locks_range(node_index, len);
  double density = get_density(&edges, node_index, len);

  while (density <= density_b) {
    len *= 2;
    if (len <= edges.N) {
      release_locks_range(node_index, len/2);
      level--;
      density_b = lower_density_bound[level];
      node_index = find_node(node_index, len);
      grab_locks_range(node_index, len);
      density = get_density(&edges, node_index, len);
    } else {
      printf("error half listed when it shouldn't have \n");
      return false;
    }
  }

  redistribute(node_index, len);
  release_locks_range(node_index, len);
  return true;
}

bool PMA::remove_dist_batch(uint_t leaf_index) {
  uint32_t level = edges.H;
  uint_t len = edges.logN;
  uint_t node_index = find_node(leaf_index, len);
  double density_b = lower_density_bound[level];

  grab_locks_range(node_index, len);
  double density = get_density(&edges, node_index, len);

  while (density <= density_b) {
    len *= 2;
    if (len <= edges.N) {
      release_locks_range(node_index, len/2);
      level--;
      density_b = lower_density_bound[level];
      node_index = find_node(node_index, len);
      grab_locks_range(node_index, len);
      density = get_density(&edges, node_index, len);
    } else {
      release_locks_range(node_index, len);
      return false;
    }
  }
  
  redistribute(node_index, len);
  release_locks_range(node_index, len);
  return true;
}

bool PMA::remove_dist_serial(uint_t leaf_index) {
  uint32_t level = edges.H - 1;
  uint_t len = edges.logN * 2;
  uint_t node_index = find_node(leaf_index, len);
  double density_b = lower_density_bound[level];
  double density = get_density(&edges, node_index, len);

  while (density <= density_b) {
    len *= 2;
    if (len <= edges.N) {
      release_locks_range(node_index, len/2);
      level--;
      density_b = lower_density_bound[level];
      node_index = find_node(node_index, len);
      density = get_density(&edges, node_index, len);
    } else {
      return false;
    }
  }

  redistribute(node_index, len);
  return true;
}

void PMA::remove(uint_t index, uint32_t elem_dest, uint32_t src) {
  slide_left(index, edges.vals, edges.dests);
  return;
}

void PMA::print_graph() {
  uint32_t num_vertices = nodes.size();
  for (uint32_t i = 0; i < num_vertices; i++) {
    printf("%u \n", nodes[i].num_neighbors);
    for (uint_t j = nodes[i].beginning + 1; j < nodes[i].end; j++) {
      if (edges.dests[j]!=NULL_VAL) {
        printf("%03d ", edges.dests[j]);
      }
    }
    printf("\n");
  }
}

void PMA::add_node() {
  node_t node;
  uint32_t len = nodes.size();
  edge_t sentinel;
  sentinel.dest = SENT_VAL;
  sentinel.value = len;

  if (len > 0) {
    node.beginning = nodes[len - 1].end;
    if(node.beginning == edges.N - 1) {
      uint32_t volatile  * volatile dests = edges.dests;
      uint_t leaf = find_leaf(&edges, node.beginning);
      if (nodes[len-1].num_neighbors == 0) {
        node.beginning = nodes[len - 1].beginning + 1;
      } else {
        while(dests[node.beginning - 1] == NULL_VAL && node.beginning != leaf) {
          node.beginning -= 1;
        }
      }
    }
    node.end = node.beginning + 1;
    nodes[len - 1].end = node.beginning;
  } else {
    node.beginning = 0;
    node.end = 1;
    sentinel.value = NULL_VAL;
    sentinel.dest = 0;
  }
  node.num_neighbors = 0;
  nodes.push_back(node);
  uint_t loc = node.beginning;
  insert(loc, sentinel.dest, sentinel.value, nodes.size() - 1);
}

uint32_t PMA::binary_find_leaf(uint32_t begin_id, uint32_t end_id, uint32_t dest) {
    uint32_t *dests = edges.dests;
    uint32_t step = edges.logN;
    uint32_t l = begin_id + 1, r = end_id, ans = end_id + 1;
    uint32_t mid = l + (r - l) / 2;
    __builtin_prefetch ((void *)&dests[mid * step], 0, 3);
    while (l <= r) {
        uint32_t x = dests[mid * step];
        if (x > dest) {
            ans = mid;
            r = mid - 1;
        } else {
            l = mid + 1;
        }
        mid = l + (r - l) / 2;
        __builtin_prefetch ((void *)&dests[mid * step], 0, 3);
    }
    if (ans <= end_id)
        return ans - 1;
    else
        return end_id;
}

uint_t PMA::binary_find_elem(uint_t begin_idx, uint_t end_idx, uint32_t dest) {
    uint32_t *dests = edges.dests;
    uint_t l = begin_idx, r = end_idx - 1, ans = end_idx;
    uint_t mid = l + (r - l) / 2;
    __builtin_prefetch ((void *)&dests[mid], 0, 3);
    while (l <= r) {
        if (dests[mid] >= dest) {
            ans = mid;
            r = mid - 1;
        } else {
            l = mid + 1;
        }
        mid = l + (r - l) / 2;
        __builtin_prefetch ((void *)&dests[mid], 0, 3);
    }
    return ans;
}

void PMA::build_from_csr(uint_t *node_pointers, uint32_t *edge_list, ull vertex_count, ull edge_count) {
  uint32_t* additional_degrees = (uint32_t*)calloc(vertex_count, sizeof(uint32_t));
  for(ull i = 0; i < vertex_count; i++) {
    additional_degrees[i] = node_pointers[i+1] - node_pointers[i];
    nodes[i].num_neighbors = additional_degrees[i];
  }

  ull pma_size = vertex_count + edge_count;
  ull new_N = 1;
  while (new_N < pma_size) { new_N *= 2; }

  edges.N = new_N;
  edges.non_null = pma_size;
  edges.loglogN = bsr_word(bsr_word(edges.N) + 1);
  edges.logN = (1 << edges.loglogN);
  edges.mask_for_leaf = ~(edges.logN - 1);
  edges.leaf_num = new_N / edges.logN;
  edges.density_limit = ((double) edges.logN - 1)/edges.logN;
  edges.H = bsr_word(edges.leaf_num);
  for (uint32_t i = 0; i <= edges.H; i++) {
    upper_density_bound[i] = density_bound(&edges, i).y;
    lower_density_bound[i] = density_bound(&edges, i).x;
  }

  printf("PMA initial size = %u, logN = %u, leaf num = %u\n", edges.N, edges.logN, edges.leaf_num);

  uint_t num_elts = vertex_count + edge_count;
  uint32_t *space_vals = (uint32_t *)aligned_alloc(32, num_elts * sizeof(*(edges.vals)));
  uint32_t *space_dests = (uint32_t *)aligned_alloc(32, num_elts * sizeof(*(edges.dests)));

  ull position_so_far = 0;
  for(ull i = 0; i < vertex_count; i++) {
    if (i == 0) {
      space_dests[position_so_far] = 0;
      space_vals[position_so_far] = NULL_VAL;
    } else {
      space_dests[position_so_far] = SENT_VAL;
      space_vals[position_so_far] = i;
    }
    position_so_far++;
    ull degree = additional_degrees[i];
    ull offset = node_pointers[i];
    for(ull j = 0; j < degree; j++) {
      space_dests[position_so_far] = edge_list[offset + j];
      space_vals[position_so_far] = 1;
      position_so_far++;
    }
  }

  printf("starting copy into PMA\n");
  uint_t num_leaves = new_N >> edges.loglogN;
  uint_t count_per_leaf = num_elts / num_leaves;
  uint_t extra = num_elts % num_leaves;

  edges.temp_edges.resize(num_leaves);
  uint32_t *new_dests = (uint32_t *)aligned_alloc(32, new_N * sizeof(*(edges.dests)));
  uint32_t *new_vals = (uint32_t *)aligned_alloc(32, new_N * sizeof(*(edges.vals)));
  LOCK *new_leaf_locks = (LOCK *)aligned_alloc(32, num_leaves * sizeof(*(edges.leaf_locks)));
  bool *new_dist_flag = (bool *)aligned_alloc(32, num_leaves * sizeof(*(edges.dist_flag)));

  #pragma omp parallel for
  for (ull i = 0; i < new_N; i++) {
    new_vals[i] = 0;
    new_dests[i] = NULL_VAL;
  }

  #pragma omp parallel for
  for (ull i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = ((i) << edges.loglogN);
    uint_t j2 = count_per_leaf*i + std::min(i, (ull)extra);
    uint_t j3 = j2;
    for(uint_t k = in; k < count_for_leaf+in; k++) {
      new_vals[k] = space_vals[j2];
      j2++;
    }
    for (uint_t k = in; k < count_for_leaf+in; k++) {
      new_dests[k] = space_dests[j3];
      if (new_dests[k]==SENT_VAL) {
        uint32_t node_index = space_vals[j3];
        fix_sentinel(node_index, k);
      }
      j3++;
    } 
    new_leaf_locks[i].init();
    new_dist_flag[i] = false;
  }

  free(space_dests);
  free(space_vals);
  free(additional_degrees);

  free((void*)edges.vals);
  edges.vals = new_vals;
  free((void*)edges.dests);
  edges.dests = new_dests;
  free((void*)edges.leaf_locks);
  edges.leaf_locks = new_leaf_locks;
  free((void*)edges.dist_flag);
  edges.dist_flag = new_dist_flag;
}

void PMA::build_from_edges(Edge* udpateEdges, ull vertex_count, ull edge_count) {
  uint_t* vertex_array = (uint_t*)calloc(vertex_count, sizeof(uint_t)); 
  uint32_t* additional_degrees = (uint32_t*)calloc(vertex_count, sizeof(uint32_t));
  ull edges_for_pma = 0;
  for(ull i = 0; i < edge_count; i++) {
    uint32_t s = udpateEdges[i].source;
    additional_degrees[s]++;
    vertex_array[s]++;
    edges_for_pma++;
  }

  printf("build from edges: edges for pma = %lu\n", (unsigned long)edges_for_pma);
  nodes[0].num_neighbors = additional_degrees[0];

  for(uint32_t i = 1; i < vertex_count; i++) {
    vertex_array[i] += vertex_array[i-1];
    nodes[i].num_neighbors = additional_degrees[i];
  }

  uint32_t* pma_edge_array = (uint32_t*)malloc(edges_for_pma * sizeof(uint32_t));
  ull pma_edges_so_far = 0;
  for(ull i = 0; i < edge_count; i++) {
    pma_edge_array[pma_edges_so_far] = udpateEdges[i].end;
    pma_edges_so_far++;
  } 
  
  ull pma_size = vertex_count + pma_edges_so_far;
  ull new_N = 1;
  while (new_N < pma_size) { new_N *= 2; }

  edges.N = new_N;
  edges.non_null = pma_size;
  edges.loglogN = bsr_word(bsr_word(edges.N) + 1);
  edges.logN = (1 << edges.loglogN);
  edges.mask_for_leaf = ~(edges.logN - 1);
  edges.leaf_num = new_N / edges.logN;
  edges.density_limit = ((double) edges.logN - 1)/edges.logN;
  edges.H = bsr_word(edges.leaf_num);
  for (uint32_t i = 0; i <= edges.H; i++) {
    upper_density_bound[i] = density_bound(&edges, i).y;
    lower_density_bound[i] = density_bound(&edges, i).x;
  }

  printf("PMA initial size = %u, logN = %u, leaf num = %u\n", edges.N, edges.logN, edges.leaf_num);

  uint_t num_elts = vertex_count + pma_edges_so_far;
  uint32_t *space_vals = (uint32_t *)malloc(num_elts * sizeof(*(edges.vals)));
  uint32_t *space_dests = (uint32_t *)malloc(num_elts * sizeof(*(edges.dests)));

  printf("starting to fill space arrays\n");
  ull position_so_far = 0;
  for(ull i = 0; i < vertex_count; i++) {
    if (i == 0) {
      space_dests[position_so_far] = 0;
      space_vals[position_so_far] = NULL_VAL;
    } else {
      space_dests[position_so_far] = SENT_VAL;
      space_vals[position_so_far] = i;
    }
    position_so_far++;
    for(ull j = 0; j < additional_degrees[i]; j++) {
      if (i == 0) {
        space_dests[position_so_far] = pma_edge_array[j];
      } else {
        space_dests[position_so_far] = pma_edge_array[vertex_array[i - 1] + j];
      }
      space_vals[position_so_far] = 1;
      position_so_far++;
    }
  }

  printf("starting copy into PMA\n");
  uint_t num_leaves = new_N >> edges.loglogN;
  uint_t count_per_leaf = num_elts / num_leaves;
  uint_t extra = num_elts % num_leaves;

  edges.temp_edges.resize(num_leaves);
  uint32_t *new_dests = (uint32_t *)aligned_alloc(32, new_N * sizeof(*(edges.dests)));
  uint32_t *new_vals = (uint32_t *)aligned_alloc(32, new_N * sizeof(*(edges.vals)));
  LOCK *new_leaf_locks = (LOCK *)malloc(num_leaves * sizeof(*(edges.leaf_locks)));
  bool *new_dist_flag = (bool *)malloc(num_leaves * sizeof(*(edges.dist_flag)));

  #pragma omp parallel for
  for (ull i = 0; i < new_N; i++) {
    new_vals[i] = 0;
    new_dests[i] = NULL_VAL;
  }

  #pragma omp parallel for
  for(ull i = 0; i < num_leaves; i++) {
    uint_t count_for_leaf = count_per_leaf + (i < extra);
    uint_t in = ((i) << edges.loglogN);
    uint_t j2 = count_per_leaf*i + std::min(i, (ull)extra);
    uint_t j3 = j2;
    for(uint_t k = in; k < count_for_leaf+in; k++) {
      new_vals[k] = space_vals[j2];
      j2++;
    }
    for (uint_t k = in; k < count_for_leaf+in; k++) {
      new_dests[k] = space_dests[j3];
      if (new_dests[k]==SENT_VAL) {
        uint32_t node_index = space_vals[j3];
        fix_sentinel(node_index, k);
      }
      j3++;
    } 
    new_leaf_locks[i].init();
    new_dist_flag[i] = false;
  }

  free(space_dests);
  free(space_vals);
  free(vertex_array);
  free(additional_degrees);

  free((void*)edges.vals);
  edges.vals = new_vals;
  free((void*)edges.dests);
  edges.dests = new_dests;
  free((void*)edges.leaf_locks);
  edges.leaf_locks = new_leaf_locks;
  free((void*)edges.dist_flag);
  edges.dist_flag = new_dist_flag;
}

int PMA::add_edge_lock(uint32_t src, uint32_t dest, uint32_t value, uint32_t leaf_begin, uint32_t leaf_end, uint32_t leaf_id) {
  edges.leaf_locks[leaf_id].lock();

  uint_t left = (leaf_id == leaf_begin) ? nodes[src].beginning + 1 : leaf_id * edges.logN;
  uint_t right = (leaf_id == leaf_end) ? nodes[src].end : (leaf_id + 1) * edges.logN;
  uint_t loc_to_add = binary_find_elem(left, right, dest);

  if (edges.dests[loc_to_add] == dest) {
    edges.vals[loc_to_add] = value;
    edges.leaf_locks[leaf_id].unlock();
    return 0;
  }
  
  for (auto & e : edges.temp_edges[leaf_id]) {
    if (e.loc == loc_to_add && e.dest == dest) {
      e.value = value;
      edges.leaf_locks[leaf_id].unlock();
      return 0;
    }
  }
        
  __sync_fetch_and_add(&nodes[src].num_neighbors, 1);

  uint32_t last_id = ((leaf_id + 1) << edges.loglogN) - 1;

  if (edges.dests[last_id] == NULL_VAL) {
    insert(loc_to_add, dest, 1, src);
    edges.leaf_locks[leaf_id].unlock();
    return 1;
  } else {
    edges.temp_edges[leaf_id].push_back({loc_to_add, dest, value}); 
    if (!edges.dist_flag[leaf_id]) {
      edges.dist_flag[leaf_id] = true;
      edges.leaf_locks[leaf_id].unlock();
      return -2;
    }
    edges.leaf_locks[leaf_id].unlock();
    return -1;
  } 
}

bool PMA::add_edge_serial(uint32_t src, uint32_t dest, uint32_t value) {
  while (true) {
    __builtin_prefetch(&nodes[src]);
      
    uint32_t leaf_begin = (nodes[src].beginning + 1) >> edges.loglogN;
    uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
    uint32_t leaf_id = (leaf_end != leaf_begin)
                      ? binary_find_leaf(leaf_begin, leaf_end, dest)
                      : leaf_begin;

    uint_t left = (leaf_id == leaf_begin) ? nodes[src].beginning + 1 : leaf_id * edges.logN;
    uint_t right = (leaf_id == leaf_end) ? nodes[src].end : (leaf_id + 1) * edges.logN;
    uint_t loc_to_add = binary_find_elem(left, right, dest);

    if (edges.dests[loc_to_add] == dest) {
      edges.vals[loc_to_add] = value;
      return false;
    }
        
    uint32_t count = get_density_count(&edges, leaf_id * edges.logN, edges.logN);
        
    if (count < edges.logN) {
      nodes[src].num_neighbors++;
      insert(loc_to_add, dest, 1, src);
      return true;
    } else {
      if (!insert_dist_serial(leaf_id * edges.logN)) {
        exit(1);
      }
      continue;
    }  
  }
}

bool PMA::add_edge_once(uint32_t src, uint32_t dest, uint32_t value) {
  __builtin_prefetch(&nodes[src]);

  uint32_t leaf_begin = (nodes[src].beginning + 1) >> edges.loglogN;
  uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
  uint32_t leaf_id = (leaf_end != leaf_begin)
                      ? binary_find_leaf(leaf_begin, leaf_end, dest)
                      : leaf_begin;

  edges.leaf_locks[leaf_id].lock();
  uint_t left = (leaf_id == leaf_begin) ? nodes[src].beginning + 1 : leaf_id * edges.logN;
  uint_t right = (leaf_id == leaf_end) ? nodes[src].end : (leaf_id + 1) * edges.logN;
  uint_t loc_to_add = binary_find_elem(left, right, dest);

  if (edges.dests[loc_to_add] == dest) {
    edges.vals[loc_to_add] = value;
    edges.leaf_locks[leaf_id].unlock();
    return false;
  }

  for (auto & e : edges.temp_edges[leaf_id]) {
    if (e.dest == dest) {
      e.value = value;
      edges.leaf_locks[leaf_id].unlock();
      return false;
    }
  }
        
  uint32_t count = get_density_count(&edges, leaf_id * edges.logN, edges.logN);
  if (count < edges.logN) {
    __sync_fetch_and_add(&nodes[src].num_neighbors, 1);
    insert(loc_to_add, dest, 1, src);
    edges.leaf_locks[leaf_id].unlock();
    return true;
  } else {
    edges.temp_edges[leaf_id].push_back({loc_to_add, dest, value});
    edges.dist_flag[leaf_id] = true;
    edges.leaf_locks[leaf_id].unlock();
    return true;
  }
}

void PMA::add_edge_batch_wrapper(Edge* updates, ull edge_count) {
    __builtin_prefetch(&edges, 0, 3);
    std::cout << "non null before batch insert = " << edges.non_null << std::endl;
    std::cout << "add_edge_batch = " << edge_count << std::endl;
    std::cout << "edges.N = " << edges.N << std::endl;
    ull max_non_null = edges.non_null + edge_count;
    while (max_non_null >= edges.N * upper_density_bound[0]) {
      std::cout << "max non null = " << max_non_null << " N * upper density = " << edges.N * upper_density_bound[0] << std::endl;
      double_list();
    }
    
    std::cout << "starting batch insert of " << edge_count << " edges\n";
    if (edge_count <= 100) {
      for (uint32_t i = 0; i < edge_count; i++) {
        uint32_t src = updates[i].source;
        uint32_t dest = updates[i].end;
        edges.non_null += add_edge_serial(src, dest, 1);
      }
      return;
    }

    uint_t threshold = std::min((uint_t)edges.leaf_num / 8, (uint_t)1000000);
    int num_workers = omp_get_max_threads();

    if (edge_count < threshold) {
      uint_t true_count = 0;
      std::vector<std::vector<uint32_t>> failed_leaf_ids(num_workers);
      bool dist = false;

      #pragma omp parallel for reduction(+:true_count)
      for (size_t i = 0; i < edge_count; i++) {
        uint32_t src = updates[i].source;
        __builtin_prefetch(&nodes[src], 0, 3);
        uint32_t dest = updates[i].end;
        uint32_t leaf_begin = (nodes[src].beginning) >> edges.loglogN;
        uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
        uint32_t leaf_id = (leaf_end != leaf_begin)
                        ? binary_find_leaf(leaf_begin, leaf_end, dest)
                        : leaf_begin;
        int ret = add_edge_lock(src, dest, 1, leaf_begin, leaf_end, leaf_id);
        if (ret != 0) {
          true_count++;
          if (ret == -2) {
            dist = true;
            failed_leaf_ids[omp_get_thread_num()].push_back(leaf_id);
          }
        }
      }
      edges.non_null += true_count;

      if (dist == true) {
        #pragma omp parallel for
        for (int i = 0; i < num_workers; i++) {
          for (auto & leaf_id : failed_leaf_ids[i]) {
            if (!insert_dist_batch(leaf_id)) {
              exit(1);
            }
          }
        }
      }
    } else {
      printf("large batch inserting\n");
      uint_t true_count = 0;
      #pragma omp parallel for reduction(+:true_count)
      for (size_t i = 0; i < edge_count; i++) {
        uint32_t src = updates[i].source;
        __builtin_prefetch(&nodes[src]);
        uint32_t dest = updates[i].end;
        uint32_t leaf_begin = (nodes[src].beginning) >> edges.loglogN;
        uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
        uint32_t leaf_id = (leaf_end != leaf_begin)
                        ? binary_find_leaf(leaf_begin, leaf_end, dest)
                        : leaf_begin;
        int ret = add_edge_lock(src, dest, 1, leaf_begin, leaf_end, leaf_id);
        if (ret != 0) {
          true_count++;
        }
      }
      edges.non_null += true_count;

      #pragma omp parallel for
      for (size_t i = 0; i < edges.leaf_num; i++) {
        if (edges.dist_flag[i]) {
          if (!insert_dist_batch(i)) {
            exit(1);
          }
        }
      }
      printf("done redistributing\n");
    }
}

void PMA::remove_edge_batch_wrapper(uint32_t *sources, uint32_t *dests, ull edge_count) {
    __builtin_prefetch(&edges, 0, 3);

    if (edge_count <= 100) {
      for (uint32_t i = 0; i < edge_count; i++) {
        uint32_t src = sources[i];
        uint32_t dest = dests[i];
        edges.non_null -= remove_edge_serial(src, dest, 1);
      }
      while (edges.non_null <= edges.N * lower_density_bound[0]) {
        half_list();
      }
      return;
    }

    uint_t threshold = 1000000000;
    int num_workers = omp_get_max_threads();
    
    if (edge_count < threshold) {
        uint_t true_count = 0;
        std::vector<std::vector<uint32_t>> empty_leaf_ids(num_workers);
        bool dist = false;

        #pragma omp parallel for reduction(+:true_count)
        for (size_t i = 0; i < edge_count; i++) {
          uint32_t src = sources[i];
          __builtin_prefetch(&nodes[src]);
          uint32_t dest = dests[i];
          uint32_t leaf_begin = (nodes[src].beginning) >> edges.loglogN;
          uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
          uint32_t leaf_id = (leaf_end != leaf_begin)
                          ? binary_find_leaf(leaf_begin, leaf_end, dest)
                          : leaf_begin;
          int ret = remove_edge_lock(src, dest, 1, leaf_begin, leaf_end, leaf_id);
          if (ret != 0) {
            true_count++;
            if (ret == -1) {
              dist = true;
              empty_leaf_ids[omp_get_thread_num()].push_back(leaf_id);
            }
          }
        }
        edges.non_null -= true_count;
        
        #pragma omp parallel for
        for (int i = 0; i < num_workers; i++) {
          for (auto & leaf_id : empty_leaf_ids[i]) {
            edges.dests[leaf_id * edges.logN] = NULL_VAL;
            edges.vals[leaf_id * edges.logN] = 0;
          }
        }

        bool half = false;
        while (edges.non_null <= edges.N * lower_density_bound[0]) {
          half = true;
          half_list();
        }
        
        if (half) return;
        
        if (dist == true) {
          #pragma omp parallel for
          for (int i = 0; i < num_workers; i++) {
            for (auto & leaf_id : empty_leaf_ids[i]) {
              if (!remove_dist_batch(leaf_id)) {
                exit(1);
              }
            }
          }
        }
    } else {
        printf("large batch removing\n");
        std::vector<uint32_t> loc_to_remove(edge_count);
        uint_t true_count = 0;

        #pragma omp parallel for
        for (size_t i = 0; i < edge_count; i++) {
          uint32_t src  = sources[i];
          uint32_t dest = dests[i];
          uint32_t leaf_begin = (nodes[src].beginning) >> edges.loglogN;
          uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
          uint32_t leaf_id = (leaf_end != leaf_begin)
                          ? binary_find_leaf(leaf_begin, leaf_end, dest)
                          : leaf_begin;
          uint_t left = (leaf_id == leaf_begin) ? nodes[src].beginning + 1 : leaf_id * edges.logN;
          uint_t right = (leaf_id == leaf_end) ? nodes[src].end : (leaf_id + 1) * edges.logN;
          loc_to_remove[i] = binary_find_elem(left, right, dest);
          if (edges.dests[loc_to_remove[i]] != dest) {
            loc_to_remove[i] = NULL_VAL;
          }
        }
        
        #pragma omp parallel for reduction(+:true_count)
        for (size_t i = 0; i < edge_count; i++) {
          uint32_t src = sources[i];
          if (remove_edge_once(src, loc_to_remove[i])) {
              true_count++;
          }
        }
        
        edges.non_null -= true_count;

        bool half = false;
        while (edges.non_null <= edges.N * lower_density_bound[0]) {
          half = true;
          half_list();
        }
        
        if (half) return;

        #pragma omp parallel for
        for (size_t i = 0; i < edges.leaf_num; i++) {
          if (edges.dist_flag[i]) {
            remove_dist_batch(i * edges.logN);
            edges.dist_flag[i] = false;
          }
        }
        printf("done redistributing\n");
    }
}

bool PMA::remove_edge_once(uint32_t src, uint32_t loc_to_remove) {
  if (loc_to_remove == NULL_VAL) {
    return false;
  }
  uint32_t old_dest = edges.dests[loc_to_remove];
  if (old_dest != NULL_VAL) {
    bool success = __sync_bool_compare_and_swap(&edges.dests[loc_to_remove], old_dest, NULL_VAL);
    if (success) {
      edges.dests[loc_to_remove] = NULL_VAL;
      edges.vals[loc_to_remove] = 0;
      __sync_fetch_and_add(&nodes[src].num_neighbors, -1);
      edges.dist_flag[loc_to_remove >> edges.loglogN] = true;
      return true;
    } else {
      return false;
    }
  }
  return false;
}

bool PMA::remove_edge_serial(uint32_t src, uint32_t dest, uint32_t value) {
  __builtin_prefetch(&nodes[src]);
      
  uint32_t leaf_begin = (nodes[src].beginning + 1) >> edges.loglogN;
  uint32_t leaf_end = (nodes[src].end) >> edges.loglogN;
  uint32_t leaf_id = (leaf_end != leaf_begin)
                      ? binary_find_leaf(leaf_begin, leaf_end, dest)
                      : leaf_begin;

  uint_t left = (leaf_id == leaf_begin) ? nodes[src].beginning + 1 : leaf_id * edges.logN;
  uint_t right = (leaf_id == leaf_end) ? nodes[src].end : (leaf_id + 1) * edges.logN;
  uint_t loc_to_remove = binary_find_elem(left, right, dest);

  if (edges.dests[loc_to_remove] != dest) {
    return false;
  }
      
  nodes[src].num_neighbors--;
  remove(loc_to_remove, dest, src);

  uint32_t count = get_density_count(&edges, leaf_id * edges.logN, edges.logN);
        
  if (count == 0) {
    if (!remove_dist_serial(leaf_id * edges.logN)) {
      // exit(1);
    }
    return true;
  }
  return true;
}

int PMA::remove_edge_lock(uint32_t src, uint32_t dest, uint32_t value, uint32_t leaf_begin, uint32_t leaf_end, uint32_t leaf_id) {
    edges.leaf_locks[leaf_id].lock();
    uint_t left = (leaf_id == leaf_begin) ? nodes[src].beginning + 1 : leaf_id * edges.logN;
    uint_t right = (leaf_id == leaf_end) ? nodes[src].end : (leaf_id + 1) * edges.logN;
    uint_t loc_to_remove = binary_find_elem(left, right, dest);

    if (edges.dests[loc_to_remove] != dest || edges.vals[loc_to_remove] == NULL_VAL) {
      edges.leaf_locks[leaf_id].unlock();
      return 0;
    }
      
    __sync_fetch_and_add(&nodes[src].num_neighbors, -1);
    
    uint32_t second_id = (leaf_id << edges.loglogN) + 1;

    if (edges.dests[second_id] != NULL_VAL) {
      remove(loc_to_remove, dest, src);
      edges.leaf_locks[leaf_id].unlock();
      return 1; 
    } else {
      edges.vals[loc_to_remove] = NULL_VAL;
      edges.leaf_locks[leaf_id].unlock();
      return -1;
    } 
}

void PMA::remove_edge_fast(uint32_t src, uint32_t dest) {
  __builtin_prefetch(&nodes[src], 0, 3);
  node_t node = nodes[src];
  uint_t loc_to_remove;
  uint32_t leaf_begin = find_leaf(&edges, node.beginning + 1) / edges.logN;
  uint32_t leaf_end = find_leaf(&edges, node.end) / edges.logN;
  uint32_t leaf_id;

  if (leaf_end != leaf_begin) {
    leaf_id = binary_find_leaf(leaf_begin, leaf_end, dest);
    uint32_t left = (leaf_id == leaf_begin) ? node.beginning + 1 : leaf_id * edges.logN;
    uint32_t right = (leaf_id == leaf_end) ? node.end : (leaf_id + 1) * edges.logN;
    loc_to_remove = binary_find_elem(left, right, dest);
  } else {
    loc_to_remove = binary_find_elem(node.beginning + 1, node.end, dest);
  }
  
  if (edges.dests[loc_to_remove] != dest) {
    return;
  }
  __sync_fetch_and_add(&nodes[src].num_neighbors, -1);
  remove(loc_to_remove, dest, src);
}

PMA::PMA(uint32_t init_n) {
  std::cout << "initializing PMA with " << init_n << " nodes" << std::endl;
  full_num = init_n*(init_n - 1)/2 + init_n;
  edges.N = std::max(2UL << bsr_word(init_n*2), 32UL);
  edges.non_null = 0;
  edges.loglogN = bsr_word(bsr_word(edges.N) + 1);
  edges.logN = (1 << edges.loglogN);
  edges.mask_for_leaf = ~(edges.logN - 1);
  edges.leaf_num = edges.N / edges.logN;
  edges.temp_edges.resize(edges.leaf_num);

  edges.density_limit = ((double) edges.logN - 1)/edges.logN;
  edges.H = bsr_word(edges.leaf_num);
  for (uint32_t i = 0; i <= edges.H; i++) {
    upper_density_bound[i] = density_bound(&edges, i).y;
    lower_density_bound[i] = density_bound(&edges, i).x;
  }

  edges.vals = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.vals)));
  if (edges.vals == nullptr) {
      std::cerr << "FATAL: aligned_alloc for edges.vals failed!" << std::endl;
      exit(1);
  }

  edges.dests = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.dests)));
  if (edges.dests == nullptr) {
      std::cerr << "FATAL: aligned_alloc for edges.dests failed!" << std::endl;
      exit(1);
  }
  
  int ret = posix_memalign((void**)&edges.leaf_locks, 32, edges.leaf_num * sizeof(*(edges.leaf_locks)));
  if (ret != 0) {
      std::cerr << "FATAL: posix_memalign for edges.leaf_locks failed with error " << ret << std::endl;
      exit(1);
  }

  ret = posix_memalign((void**)&edges.dist_flag, 32, edges.leaf_num * sizeof(*(edges.dist_flag)));
  if (ret != 0) {
      std::cerr << "FATAL: posix_memalign for edges.dist_flag failed with error " << ret << std::endl;
      exit(1);
  }

  #pragma omp parallel for
  for (uint_t i = 0; i < edges.N; i++) {
    edges.vals[i] = 0;
    edges.dests[i] = NULL_VAL;
  }

  #pragma omp parallel for
  for (uint_t i = 0; i < edges.leaf_num; i++) {
    edges.leaf_locks[i].init();
    edges.dist_flag[i] = false;
  }

  nodes.reserve(init_n);
  for (uint32_t i = 0; i < init_n; i++) {
    add_node();
  }
}

PMA::PMA(PMA &other) {
  nodes = other.nodes;
  edges.temp_edges = other.edges.temp_edges;
  edges.N = other.edges.N;
  edges.non_null = other.edges.non_null;
  edges.loglogN = other.edges.loglogN;
  edges.logN = other.edges.logN;
  edges.mask_for_leaf = other.edges.mask_for_leaf;
  edges.density_limit = other.edges.density_limit;
  edges.H = other.edges.H;
  edges.leaf_num = other.edges.leaf_num;
  for (uint32_t i = 0; i <= edges.H; i++) {
    upper_density_bound[i] = other.upper_density_bound[i];
    lower_density_bound[i] = other.lower_density_bound[i];
  }

  edges.vals = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.vals)));
  memcpy(__builtin_assume_aligned((void *)edges.vals,32), __builtin_assume_aligned((void *)other.edges.vals, 32), edges.N * sizeof(*(edges.vals)));

  edges.dests = (uint32_t *)aligned_alloc(32, edges.N * sizeof(*(edges.dests)));
  memcpy(__builtin_assume_aligned((void *)edges.dests, 32), __builtin_assume_aligned((void *)other.edges.dests, 32), edges.N * sizeof(*(edges.dests)));
}

PMA::~PMA() { 
  free((void*)edges.vals);
  free((void*)edges.dests);
  free((void*)edges.leaf_locks);
  free((void*)edges.dist_flag);
}

void PMA::grab_locks_range(uint_t begin, uint_t len) {
  bool success = false;
  while (!success) {
    uint32_t locks_num = 0;
    if (len > edges.N) {
      printf("error grab locks range too big\n");
    }
    for (uint_t i = begin; i < begin + len; i += edges.logN) {
      uint32_t leaf_id = i / edges.logN;
      if (!edges.leaf_locks[leaf_id].try_lock()) {
        release_locks_range(begin, i - begin);
        usleep(1);
        break;
      } else {
        locks_num++;
      }
    }

    if (locks_num == len / edges.logN) {
      success = true;
    }
  }
}

void PMA::release_locks_range(uint_t begin, uint_t len) {
  for (uint_t i = begin; i < begin + len; i += edges.logN) {
    uint32_t leaf_id = i / edges.logN;
    edges.leaf_locks[leaf_id].unlock();
  }
}