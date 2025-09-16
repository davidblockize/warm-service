#!/bin/bash

# GPU Warming Server Startup Script

# Configuration
HOST="0.0.0.0"
PORT="8080"
CONFIG_FILE="gpu_warmer_config.json"
LOG_FILE="gpu_warmer.log"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}GPU Warming Server Startup Script${NC}"
echo "=================================="

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python3 is not installed${NC}"
    exit 1
fi

# Check if required packages are installed
echo -e "${YELLOW}Checking dependencies...${NC}"
python3 -c "import torch, pynvml, fastapi, uvicorn" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${RED}Error: Required packages not installed${NC}"
    echo "Please run: pip install -r requirements.txt"
    exit 1
fi

# Check if CUDA is available
echo -e "${YELLOW}Checking CUDA availability...${NC}"
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"
if [ $? -ne 0 ]; then
    echo -e "${RED}Error: Failed to check CUDA availability${NC}"
    exit 1
fi

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${YELLOW}Warning: Config file $CONFIG_FILE not found, using defaults${NC}"
fi

# Create log directory if it doesn't exist
mkdir -p logs

echo -e "${GREEN}Starting GPU Warming Server...${NC}"
echo "Host: $HOST"
echo "Port: $PORT"
echo "Config: $CONFIG_FILE"
echo "Log: $LOG_FILE"
echo ""

# Start the server
python3 gpu_warmer_server.py --host $HOST --port $PORT --config $CONFIG_FILE
