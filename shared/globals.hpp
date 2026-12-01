#ifndef GLOBALS_HPP
#define GLOBALS_HPP

#include <iostream>
#include <stdlib.h>
#include <ctime>
#include <fstream>
#include <string>
#include <ctime>
#include <random>
#include <stdio.h>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <cstring>
#include <vector>
#include <cstdlib>
#include <math.h>
#include <chrono>
#include <stdexcept>
#include <iostream>
#include <sstream> 
#include <cstddef>
#include <cstdint>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

using namespace std;

const unsigned int DIST_INFINITY = std::numeric_limits<unsigned int>::max();

typedef unsigned int uint;
typedef unsigned long long ull;


struct OutEdge{
    uint64_t end;
};

struct OutEdgeWeighted{
    uint64_t end;
    uint w8;
};

struct Edge{
    // Orion's runtime vertex type is uint32_t (graphs with more vertices use
    // the separate UINT64 build). Keeping initial/update edges packed avoids
    // doubling host memory for multi-billion-edge snapshots.
    uint32_t source;
    uint32_t end;
};

struct EdgeWeighted{
    uint64_t source;
    uint64_t end;
    uint w8;
};


inline size_t log2_up(size_t n) {
    if (n <= 1) return 0;
    size_t k = 0;
    size_t x = 1;
    while (x < n) {
        x <<= 1;
        ++k;
    }
    return k;
}

#endif 	//	GLOBALS_HPP
