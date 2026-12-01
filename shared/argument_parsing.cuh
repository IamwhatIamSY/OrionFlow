#ifndef ARGUMENT_PARSING_HPP
#define ARGUMENT_PARSING_HPP

#include "globals.hpp"


class ArgumentParser
{
private:

public:
	int argc;
	char** argv;
	
	bool canHaveSource;
	bool canHaveRounds;
	
	bool hasInput;
	bool hasSourceNode;
	bool hasOutput;
	bool hasDeviceID;
	bool hasNumberOfRounds;
	bool hasIsDirected;
	bool hasBatchSize;

	string input;
	int sourceNode;
	uint batchSize;
	string output;
	int deviceID;
	int numberOfRounds;
	bool isDirected;
	
	
	ArgumentParser(int argc, char **argv, bool canHaveSource, bool canHaveRounds);
	
	bool Parse();
	
	string GenerateHelpString();
	
};


#endif	//	ARGUMENT_PARSING_HPP
