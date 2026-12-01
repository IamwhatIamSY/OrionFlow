#include "../shared/globals.hpp"
#include <cstdint>

bool IsWeightedFormat(string format)
{
    if((format == "bwcsr") ||
        (format == "wcsr") ||
        (format == "wel"))
            return true;
    return false;
}

string GetFileExtension(string fileName)
{
    if(fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".")+1);
    return "";
}

int main(int argc, char** argv)
{
    if(argc!= 2)
    {
        cout << "\nThere was an error parsing command line arguments\n";
        exit(0);
    }

    string input = string(argv[1]);

    if(GetFileExtension(input) == "el")
    {
        ifstream infile;
        infile.open(input);
        uint64_t max = 0;
        string line;
        uint64_t edgeCounter = 0;

        vector<Edge> edges;
        Edge newEdge;
        while(getline( infile, line ))
        {
            std::istringstream ss(line);
            ss >> newEdge.source;
            ss >> newEdge.end;

            edges.push_back(newEdge);
            edgeCounter++;

            if(max < newEdge.source)
                max = newEdge.source;
            if(max < newEdge.end)
                max = newEdge.end;
        }
        infile.close();

        uint64_t num_nodes = max + 1;
        uint64_t num_edges = edgeCounter;
        uint64_t *nodePointer = new uint64_t[num_nodes+1];
        OutEdge *edgeList = new OutEdge[num_edges];
        uint64_t *degree = new uint64_t[num_nodes];
        for(uint64_t i=0; i<num_nodes; i++)
            degree[i] = 0;
        for(uint64_t i=0; i<num_edges; i++)
            degree[edges[i].source]++;

        uint64_t counter=0;
        for(uint64_t i=0; i<num_nodes; i++)
        {
            nodePointer[i] = counter;
            counter = counter + degree[i];
        }
        uint64_t *outDegreeCounter  = new uint64_t[num_nodes];
        for(uint64_t i=0; i<num_nodes; i++)
            outDegreeCounter[i] = 0;

        for(uint64_t i=0; i<num_edges; i++)
        {
            uint64_t location = nodePointer[edges[i].source] + outDegreeCounter[edges[i].source];
            edgeList[location].end = edges[i].end;
            outDegreeCounter[edges[i].source]++;
        }
        edges.clear();
        delete[] degree;
        delete[] outDegreeCounter;

        std::ofstream outfile(input.substr(0, input.length()-2)+"bcsr", std::ofstream::binary);

        outfile.write((char*)&num_nodes, sizeof(uint64_t));
        outfile.write((char*)&num_edges, sizeof(uint64_t));
        outfile.write ((char*)nodePointer, sizeof(uint64_t)*num_nodes);
        outfile.write ((char*)edgeList, sizeof(OutEdge)*num_edges);

        outfile.close();
        delete[] nodePointer;
        delete[] edgeList;
    }
    else if(GetFileExtension(input) == "wel")
    {
        ifstream infile;
        infile.open(input);
        uint64_t max = 0;
        string line;
        uint64_t edgeCounter = 0;

        vector<EdgeWeighted> edges;
        EdgeWeighted newEdge;
        while(getline( infile, line ))
        {
            std::istringstream ss(line);
            ss >> newEdge.source;
            ss >> newEdge.end;
            ss >> newEdge.w8;

            edges.push_back(newEdge);
            edgeCounter++;

            if(max < newEdge.source)
                max = newEdge.source;
            if(max < newEdge.end)
                max = newEdge.end;
        }
        infile.close();

        uint64_t num_nodes = max + 1;
        uint64_t num_edges = edgeCounter;
        uint64_t *nodePointer = new uint64_t[num_nodes+1];
        OutEdgeWeighted *edgeList = new OutEdgeWeighted[num_edges];
        uint64_t *degree = new uint64_t[num_nodes];
        for(uint64_t i=0; i<num_nodes; i++)
            degree[i] = 0;
        for(uint64_t i=0; i<num_edges; i++)
            degree[edges[i].source]++;

        uint64_t counter=0;
        for(uint64_t i=0; i<num_nodes; i++)
        {
            nodePointer[i] = counter;
            counter = counter + degree[i];
        }
        uint64_t *outDegreeCounter  = new uint64_t[num_nodes];
        for(uint64_t i=0; i<num_nodes; i++)
            outDegreeCounter[i] = 0;

        for(uint64_t i=0; i<num_edges; i++)
        {
            uint64_t location = nodePointer[edges[i].source] + outDegreeCounter[edges[i].source];
            edgeList[location].end = edges[i].end;
            edgeList[location].w8 = edges[i].w8;
            outDegreeCounter[edges[i].source]++;
        }
        edges.clear();
        delete[] degree;
        delete[] outDegreeCounter;

        std::ofstream outfile(input.substr(0, input.length()-3)+"bwcsr", std::ofstream::binary);

        outfile.write((char*)&num_nodes, sizeof(uint64_t));
        outfile.write((char*)&num_edges, sizeof(uint64_t));
        outfile.write ((char*)nodePointer, sizeof(uint64_t)*num_nodes);
        outfile.write ((char*)edgeList, sizeof(OutEdgeWeighted)*num_edges);

        outfile.close();
        delete[] nodePointer;
        delete[] edgeList;
    }
    else
    {
        cout << "\nInput file format is not supported.\n";
        exit(0);
    }
}