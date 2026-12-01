#ifndef SUBGRAPH_HPP
#define SUBGRAPH_HPP


#include "globals.hpp"
#include "pma.h"
#include "gpma.cuh"

// TODO: graph on GPU

template <class E>
class Subgraph
{
private:

public:
	uint num_nodes;
	uint num_edges;
	uint numActiveNodes; // TODO: remove if not used
	
	// TODO: PMA IN GPU
	GPMA hotGraph;
	
	ull max_partition_size;
	
	Subgraph(uint num_nodes, uint num_edges);
};

#endif	//	SUBGRAPH_HPP



