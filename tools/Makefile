# Enable this if the input graph has weights. Disable this if you want to use synthetically generated weights.
ifdef WEIGHTED
EDGEDATA = -DEDGEDATA
endif

# Enable this if number of vertices > 2^32 
ifdef LONG
INTT = -DLONG
endif

# Enable this if number of edges > 2^32 
ifdef EDGELONG
INTE = -DEDGELONG
endif

#compilers
ifdef OPENMP
CC=g++
NC=nvcc
CFLAGS=-std=c++14 -DOPENMP -O3 $(INTV) $(INTE) $(EDGEDATA)
NFLAGS=-arch=sm_60

else
CC=g++
NC=nvcc
CFLAGS=-std=c++14 -O3 $(INTV) $(INTE) $(EDGEDATA)
NFLAGS=-arch=sm_60
endif

SHARED=../shared

all: converter

converter: converter.cpp
	$(CC) converter.cpp -o converter $(CFLAGS)
	$(CC) converter_long.cpp -o converter_long $(CFLAGS)
			
clean:
	rm -f converter
	rm -f converter_long
