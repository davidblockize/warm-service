# GPU Warming Server

A standalone server for pre-warming GPU devices to maintain optimal performance for continuous computing workloads.

## Features

- **Adaptive GPU Warming**: Automatically adjusts warming intensity based on GPU temperature
- **Temperature Monitoring**: Real-time GPU temperature, power usage, and utilization tracking
- **REST API**: HTTP endpoints for controlling and monitoring the warming service
- **Safety Controls**: Automatic temperature limits and safety shutdowns
- **Comprehensive Logging**: Detailed logs for monitoring and debugging
- **Configurable**: JSON configuration file for customizing behavior

## Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify GPU Setup**:
   - Ensure NVIDIA GPU with CUDA support
   - Install NVIDIA drivers and CUDA toolkit
   - Verify PyTorch can access GPU: `python -c "import torch; print(torch.cuda.is_available())"`

## Configuration

Edit `gpu_warmer_config.json` to customize behavior:

```json
{
  "target_temperature": "auto", // Auto-detect optimal temperature or set manually
  "max_temperature": "auto",    // Auto-detect max temperature or set manually
  "monitor_interval": 30,       // Status logging interval (seconds)
  "warm_intensity": "adaptive", // Warming intensity mode
  "temperature_ranges": {
    "gaming": {
      "target": 75,             // Gaming GPU target temperature
      "max": 83                 // Gaming GPU max temperature
    },
    "professional": {
      "target": 70,             // Professional GPU target temperature
      "max": 80                 // Professional GPU max temperature
    },
    "datacenter": {
      "target": 65,             // Data center GPU target temperature
      "max": 75                 // Data center GPU max temperature
    }
  }
}
```

### Temperature Auto-Detection

The server automatically detects your GPU type and sets optimal temperatures:

- **Gaming GPUs** (RTX, GTX, RX series): 75°C target, 83°C max
- **Professional GPUs** (Quadro, RTX A, Radeon Pro): 70°C target, 80°C max  
- **Data Center GPUs** (Tesla, A100, H100, Instinct): 65°C target, 75°C max

You can override auto-detection by setting specific values in the config file.

## Usage

### Start the Server

```bash
# Basic startup
python gpu_warmer_server.py

# Custom host and port
python gpu_warmer_server.py --host 0.0.0.0 --port 8080

# Auto-start warming on server startup
python gpu_warmer_server.py --auto-start

# Custom config file
python gpu_warmer_server.py --config my_config.json
```

### API Endpoints

#### Get Server Status
```bash
curl http://localhost:8000/status
```

#### Start GPU Warming
```bash
curl -X POST http://localhost:8000/start
```

#### Stop GPU Warming
```bash
curl -X POST http://localhost:8000/stop
```

#### Get GPU Information
```bash
curl http://localhost:8000/gpu/info
```

### Example API Responses

**Status Response**:
```json
{
  "warming_active": true,
  "gpu_info": {
    "device_id": 0,
    "name": "NVIDIA GeForce RTX 4090",
    "temperature": 72,
    "power_usage": 320.5,
    "gpu_utilization": 85,
    "memory_utilization": 45
  },
  "stats": {
    "start_time": "2024-01-15T10:30:00",
    "total_warm_time": 3600,
    "current_temp": 72,
    "max_temp": 78,
    "min_temp": 45,
    "warm_cycles": 1250
  }
}
```

## Warming Modes

### Adaptive Warming
The server automatically adjusts warming intensity based on GPU temperature:

- **Too Cold** (< target - 10°C): Intensive warming with heavy compute operations
- **Good Temperature** (target ± 10°C): Moderate warming to maintain temperature
- **Too Hot** (> max temperature): Light warming to prevent overheating

### Warming Operations
- **Matrix Operations**: Large matrix multiplications for compute warming
- **FFT Operations**: Fast Fourier Transform for mixed workload
- **Memory Operations**: Large tensor operations for memory subsystem warming

## Safety Features

- **Temperature Limits**: Automatic reduction of warming intensity when approaching max temperature
- **Error Handling**: Graceful handling of GPU errors and CUDA exceptions
- **Signal Handling**: Proper shutdown on SIGINT/SIGTERM signals
- **Resource Monitoring**: Continuous monitoring of GPU utilization and memory usage

## Logging

Logs are written to both console and `gpu_warmer.log` file:

```
2024-01-15 10:30:15 - GPUWarmer - INFO - GPU warming started successfully
2024-01-15 10:30:45 - GPUWarmer - INFO - GPU Status - Temp: 72°C, Power: 320.5W, GPU Util: 85%, Memory: 8.5GB/24.0GB
```

## Integration with Your Service

### Python Integration
```python
import requests

# Start warming before your main computation
response = requests.post("http://localhost:8000/start")
if response.status_code == 200:
    print("GPU warming started")

# Check status
status = requests.get("http://localhost:8000/status").json()
print(f"GPU Temperature: {status['gpu_info']['temperature']}°C")

# Your main computation here
# ...

# Stop warming when done (optional)
requests.post("http://localhost:8000/stop")
```

### Shell Script Integration
```bash
#!/bin/bash

# Start GPU warming
curl -X POST http://localhost:8000/start

# Wait for optimal temperature
while true; do
    temp=$(curl -s http://localhost:8000/status | jq '.gpu_info.temperature')
    if [ "$temp" -ge 65 ]; then
        echo "GPU warmed to optimal temperature: ${temp}°C"
        break
    fi
    sleep 5
done

# Run your main application
./your_main_application

# Stop warming
curl -X POST http://localhost:8000/stop
```

## Performance Benefits

- **Consistent Performance**: Eliminates cold start performance penalties
- **Optimal Temperature**: Maintains GPU at optimal operating temperature
- **Reduced Latency**: No waiting for GPU to warm up during computation
- **Better Throughput**: Sustained high performance for continuous workloads

## Troubleshooting

### Common Issues

1. **CUDA Not Available**:
   ```
   RuntimeError: CUDA is not available
   ```
   - Verify NVIDIA drivers are installed
   - Check CUDA toolkit installation
   - Ensure PyTorch was installed with CUDA support

2. **Permission Denied**:
   ```
   PermissionError: [Errno 13] Permission denied
   ```
   - Run with appropriate permissions
   - Check file permissions for config and log files

3. **GPU Not Found**:
   ```
   Failed to initialize NVIDIA management library
   ```
   - Verify GPU is properly installed
   - Check NVIDIA driver installation
   - Ensure GPU is not being used by another process

### Monitoring

Monitor the service using:
- **Logs**: Check `gpu_warmer.log` for detailed information
- **API Status**: Use `/status` endpoint for real-time monitoring
- **System Monitoring**: Use `nvidia-smi` to verify GPU usage

## License

This project is provided as-is for educational and development purposes.
