#include "graph.cuh"
#include "gpu_error_check.cuh"

// graph on CPU

template <class E>
Graph<E>::Graph(string graphFilePath, bool isWeighted)
{
	this->graphFilePath = graphFilePath;
	this->isWeighted = isWeighted;
}

template <class E>
string Graph<E>::GetFileExtension(string fileName)
{
    if(fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".")+1);
    return "";
}

template <>
void Graph<OutEdgeWeighted>::AssignW8(uint w8, uint index)
{
    edgeList[index].w8 = w8;
}

template <>
void Graph<OutEdge>::AssignW8(uint w8, uint index)
{
    edgeList[index].end = edgeList[index].end; // do nothing
}

template <class E>
void Graph<E>::ReadGraph()
{

	cout << "Reading the input graph from the following file:\n>> " << graphFilePath << endl;
	
	this->graphFormat = GetFileExtension(graphFilePath);
	
	if(graphFormat == "bcsr") 
    {
      	ifstream infile (graphFilePath, ios::in | ios::binary);

    	infile.read ((char*)&num_nodes, sizeof(uint));
    	infile.read ((char*)&num_edges, sizeof(uint));
    
    	uint *nodePointer = new uint[num_nodes+1];
    	// 明确使用无权图的边类型来读取
    	uint32_t *edgeList = new uint32_t[num_edges]; 
    
    	infile.read ((char*)nodePointer, sizeof(uint)*num_nodes);
    	infile.read ((char*)edgeList, sizeof(uint32_t)*num_edges);
    	nodePointer[num_nodes] = num_edges;

    	// Instantiate and build PMA from CSR
    	initialGraph = new PMA();
    	// 显式调用处理无权图的版本
    	initialGraph->build_from_csr(nodePointer, edgeList, num_nodes, num_edges);

    	// Cleanup temporary CSR arrays
    	delete[] nodePointer;
    	delete[] edgeList;
	}
	else if (graphFormat == "bwcsr")
	{
    	cout << "The weighted graph format 'bwcsr' is not yet supported with PMA. This is a pending task." << endl;
    	exit(-1);
	}
    else if(graphFormat == "el")
    {
        ifstream infile;
        infile.open(graphFilePath);
        stringstream ss;
        uint32_t max_node_id = 0;
        string line;
        
        // Step 1: Read all edges into temporary source and destination vectors
        vector<uint32_t> srcs_vec, dests_vec;
        uint32_t src, dest;
        while(getline( infile, line ))
        {
            ss.str("");
            ss.clear();
            ss << line;
            
            ss >> src;
            ss >> dest;
            
            srcs_vec.push_back(src);
            dests_vec.push_back(dest);
            
            if(max_node_id < src) max_node_id = src;
            if(max_node_id < dest) max_node_id = dest;				
        }
        infile.close();
        num_nodes = max_node_id + 1;
        num_edges = srcs_vec.size();

        // Step 2: Instantiate and build the PMA using build_from_edges
        initialGraph = new PMA();
        initialGraph->build_from_edges(srcs_vec.data(), dests_vec.data(), num_nodes, num_edges);
    }
    else if(graphFormat == "wel")
    {
        cout << "The graph format '" << graphFormat << "' is not supported. Please use 'el' format." << endl;
        exit(-1);
    }
	else
	{
		cout << "The graph format is not supported!\n";
		exit(-1);
	}
    
    // Step 3: Allocate and fill outDegree array
    outDegree  = new unsigned int[num_nodes](); // Initialize with zeros
    for (uint32_t i = 0; i < num_nodes; ++i) {
        outDegree[i] = initialGraph->num_neighbors(i);
    }
    // Step 4: Allocate other host and device arrays
    label1 = new bool[num_nodes];
    label2 = new bool[num_nodes];
    value  = new unsigned int[num_nodes];
    
    gpuErrorcheck(cudaMalloc(&d_outDegree, num_nodes * sizeof(unsigned int)));
    gpuErrorcheck(cudaMalloc(&d_value, num_nodes * sizeof(unsigned int)));
    gpuErrorcheck(cudaMalloc(&d_label1, num_nodes * sizeof(bool)));
    gpuErrorcheck(cudaMalloc(&d_label2, num_nodes * sizeof(bool)));
    
    cout << "Done reading.\n";
    cout << "Number of nodes = " << num_nodes << endl;
    cout << "Number of edges = " << num_edges << endl;
}

//--------------------------------------

template <class E>
GraphPR<E>::GraphPR(string graphFilePath, bool isWeighted)
{
	this->graphFilePath = graphFilePath;
	this->isWeighted = isWeighted;
}

template <class E>
string GraphPR<E>::GetFileExtension(string fileName)
{
    if(fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".")+1);
    return "";
}

template <>
void GraphPR<OutEdgeWeighted>::AssignW8(uint w8, uint index)
{
    edgeList[index].w8 = w8;
}

template <>
void GraphPR<OutEdge>::AssignW8(uint w8, uint index)
{
    edgeList[index].end = edgeList[index].end; // do nothing
}

template <class E>
void GraphPR<E>::ReadGraph()
{
    cout << "Reading the input graph from the following file:\n>> " << graphFilePath << endl;
    
    this->graphFormat = GetFileExtension(graphFilePath);
    
    if(graphFormat == "bcsr") 
    {
          ifstream infile (graphFilePath, ios::in | ios::binary);

        infile.read ((char*)&num_nodes, sizeof(uint));
        infile.read ((char*)&num_edges, sizeof(uint));
    
        uint *nodePointer = new uint[num_nodes+1];
        uint32_t *edgeList = new uint32_t[num_edges]; 
    
        infile.read ((char*)nodePointer, sizeof(uint)*num_nodes);
        infile.read ((char*)edgeList, sizeof(uint32_t)*num_edges);
        nodePointer[num_nodes] = num_edges;

        initialGraph = new PMA();
        initialGraph->build_from_csr(nodePointer, edgeList, num_nodes, num_edges);

        delete[] nodePointer;
        delete[] edgeList;
    }
    else if (graphFormat == "bwcsr")
    {
        cout << "The weighted graph format 'bwcsr' is not yet supported with PMA. This is a pending task." << endl;
        exit(-1);
    }
    else if(graphFormat == "el")
    {
        ifstream infile;
        infile.open(graphFilePath);
        stringstream ss;
        uint32_t max_node_id = 0;
        string line;
        
        vector<uint32_t> srcs_vec, dests_vec;
        uint32_t src, dest;
        while(getline( infile, line ))
        {
            ss.str("");
            ss.clear();
            ss << line;
            
            ss >> src;
            ss >> dest;
            
            srcs_vec.push_back(src);
            dests_vec.push_back(dest);
            
            if(max_node_id < src) max_node_id = src;
            if(max_node_id < dest) max_node_id = dest;				
        }
        infile.close();
        num_nodes = max_node_id + 1;
        num_edges = srcs_vec.size();

        initialGraph = new PMA();
        initialGraph->build_from_edges(srcs_vec.data(), dests_vec.data(), num_nodes, num_edges);
    }
    else if(graphFormat == "wel")
    {
        cout << "The graph format '" << graphFormat << "' is not supported. Please use 'el' format." << endl;
        exit(-1);
    }
    else
    {
        cout << "The graph format is not supported!\n";
        exit(-1);
    }
    
    // Step 3: Allocate and fill outDegree array
    outDegree  = new unsigned int[num_nodes]();
    for (uint32_t i = 0; i < num_nodes; ++i) {
        outDegree[i] = initialGraph->num_neighbors(i);
    }

    // Step 4: Allocate PageRank-specific host and device arrays
    value  = new float[num_nodes];
    delta  = new float[num_nodes];
    
    gpuErrorcheck(cudaMalloc(&d_outDegree, num_nodes * sizeof(unsigned int)));
    gpuErrorcheck(cudaMalloc(&d_value, num_nodes * sizeof(float)));
    gpuErrorcheck(cudaMalloc(&d_delta, num_nodes * sizeof(float)));
    
    cout << "Done reading.\n";
    cout << "Number of nodes = " << num_nodes << endl;
    cout << "Number of edges = " << num_edges << endl;
}

template class Graph<OutEdge>;
template class Graph<OutEdgeWeighted>;

template class GraphPR<OutEdge>;
template class GraphPR<OutEdgeWeighted>;
