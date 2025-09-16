#!/usr/bin/env python3
"""
GPU Warming Server
A standalone server for pre-warming GPU devices to maintain optimal performance.
"""

import asyncio
import json
import logging
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional
import argparse
import signal
import sys

try:
    import torch
    import pynvml
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    import uvicorn
except ImportError as e:
    print(f"Missing required package: {e}")
    print("Please install requirements: pip install torch pynvml fastapi uvicorn")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('gpu_warmer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class GPUWarmer:
    """GPU warming service with temperature monitoring and adaptive control"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.warming_active = False
        self.warm_thread = None
        self.monitor_thread = None
        self.stop_event = threading.Event()
        self.stats = {
            'start_time': None,
            'total_warm_time': 0,
            'current_temp': 0,
            'max_temp': 0,
            'min_temp': 1000,
            'power_usage': 0,
            'warm_cycles': 0
        }
        
        # Initialize NVIDIA management library first
        try:
            pynvml.nvmlInit()
            self.device_count = pynvml.nvmlDeviceGetCount()
            logger.info(f"Found {self.device_count} GPU device(s)")
        except Exception as e:
            logger.error(f"Failed to initialize NVIDIA management library: {e}")
            raise
        
        # Auto-detect optimal temperature settings after NVIDIA library is initialized
        self.target_temp, self.max_temp = self._detect_optimal_temperatures()
    
    def _detect_optimal_temperatures(self) -> tuple:
        """Auto-detect optimal temperature settings based on GPU type"""
        try:
            # Get GPU info to determine type
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name_raw = pynvml.nvmlDeviceGetName(handle)
            name = (name_raw.decode('utf-8') if isinstance(name_raw, bytes) else name_raw).lower()
            
            # Check if auto-detection is enabled
            if self.config.get('target_temperature') != 'auto':
                target = self.config.get('target_temperature', 70)
                max_temp = self.config.get('max_temperature', 85)
                logger.info(f"Using manual temperature settings: target={target}°C, max={max_temp}°C")
                return target, max_temp
            
            # Auto-detect based on GPU name
            if any(keyword in name for keyword in ['tesla', 'a100', 'h100', 'v100', 't4', 'instinct']):
                # Data center GPU
                target = 65
                max_temp = 75
                gpu_type = "datacenter"
            elif any(keyword in name for keyword in ['quadro', 'rtx a', 'radeon pro']):
                # Professional GPU
                target = 70
                max_temp = 80
                gpu_type = "professional"
            else:
                # Gaming/Consumer GPU
                target = 75
                max_temp = 83
                gpu_type = "gaming"
            
            # Check if custom ranges are defined in config
            temp_ranges = self.config.get('temperature_ranges', {})
            if gpu_type in temp_ranges:
                target = temp_ranges[gpu_type].get('target', target)
                max_temp = temp_ranges[gpu_type].get('max', max_temp)
            
            logger.info(f"Auto-detected {gpu_type} GPU '{name}': target={target}°C, max={max_temp}°C")
            return target, max_temp
            
        except Exception as e:
            logger.warning(f"Failed to auto-detect GPU type: {e}, using defaults")
            return 70, 85
    
    def get_gpu_info(self, device_id: int = 0) -> Dict:
        """Get GPU information and current status"""
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
            
            # Get basic info
            name_raw = pynvml.nvmlDeviceGetName(handle)
            name = name_raw.decode('utf-8') if isinstance(name_raw, bytes) else name_raw
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            
            # Get current status
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000  # Convert to watts
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            
            return {
                'device_id': device_id,
                'name': name,
                'memory_total': memory_info.total,
                'memory_used': memory_info.used,
                'memory_free': memory_info.free,
                'temperature': temp,
                'power_usage': power,
                'gpu_utilization': utilization.gpu,
                'memory_utilization': utilization.memory
            }
        except Exception as e:
            logger.error(f"Failed to get GPU info: {e}")
            return {}
    
    def _light_warm(self, device: torch.device, duration: float = 2.0):
        """Light warming operations"""
        start_time = time.time()
        while time.time() - start_time < duration and not self.stop_event.is_set():
            try:
                a = torch.randn(300, 300, device=device)
                b = torch.randn(300, 300, device=device)
                c = torch.matmul(a, b)
                torch.cuda.synchronize()
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Light warm error: {e}")
                break
    
    def _active_warm(self, device: torch.device, duration: float = 0.2):
        """Active warming operations"""
        start_time = time.time()
        while time.time() - start_time < duration and not self.stop_event.is_set():
            try:
                # Larger matrices for more heat
                a = torch.randn(1500, 1500, device=device)
                b = torch.randn(1500, 1500, device=device)
                c = torch.matmul(a, b)
                
                # Additional operations
                d = torch.randn(1200, 1200, device=device)
                e = torch.randn(1200, 1200, device=device)
                f = torch.matmul(d, e)
                
                torch.cuda.synchronize()
                time.sleep(0.02)  # Reduced sleep for more intensity
            except Exception as e:
                logger.error(f"Active warm error: {e}")
                break
    
    def _intensive_warm(self, device: torch.device, duration: float = 0.1):
        """Intensive warming operations"""
        start_time = time.time()
        while time.time() - start_time < duration and not self.stop_event.is_set():
            try:
                # Multiple large matrix operations for maximum heat generation
                a = torch.randn(3000, 3000, device=device)
                b = torch.randn(3000, 3000, device=device)
                c = torch.matmul(a, b)
                
                # More matrix operations
                d = torch.randn(2500, 2500, device=device)
                e = torch.randn(2500, 2500, device=device)
                f = torch.matmul(d, e)
                
                # FFT operations on large arrays
                signal = torch.randn(4096, 4096, device=device)
                fft_result = torch.fft.fft2(signal)
                
                # Additional compute operations
                g = torch.randn(2000, 2000, device=device)
                h = torch.randn(2000, 2000, device=device)
                i = torch.matmul(g, h)
                
                # Memory intensive operations
                data = torch.randn(50000, device=device)
                sorted_data = torch.sort(data)
                
                # More matrix multiplications
                j = torch.randn(1800, 1800, device=device)
                k = torch.randn(1800, 1800, device=device)
                l = torch.matmul(j, k)
                
                torch.cuda.synchronize()
                # No sleep for maximum intensity
            except Exception as e:
                logger.error(f"Intensive warm error: {e}")
                break
    
    def _warm_loop(self):
        """Main warming loop with adaptive intensity"""
        device = torch.device('cuda')
        logger.info("GPU warming loop started")
        
        while not self.stop_event.is_set():
            try:
                # Get current GPU temperature
                gpu_info = self.get_gpu_info()
                current_temp = gpu_info.get('temperature', 0)
                
                # Update stats
                self.stats['current_temp'] = current_temp
                self.stats['max_temp'] = max(self.stats['max_temp'], current_temp)
                self.stats['min_temp'] = min(self.stats['min_temp'], current_temp)
                self.stats['power_usage'] = gpu_info.get('power_usage', 0)
                
                # Use auto-detected or configured temperatures
                target_temp = self.target_temp
                max_temp = self.max_temp
                
                if current_temp >= max_temp:
                    # Too hot, reduce intensity
                    logger.warning(f"GPU temperature {current_temp}°C exceeds max {max_temp}°C, reducing intensity")
                    self._light_warm(device, 3.0)
                elif current_temp >= target_temp:
                    # Good temperature, maintain with light warming
                    self._light_warm(device, 1.0)
                elif current_temp < target_temp - 2:
                    # Too cold, intensive warming
                    self._intensive_warm(device, 2.0)
                else:
                    # Moderate warming
                    self._active_warm(device, 1.0)
                
                self.stats['warm_cycles'] += 1
                
            except Exception as e:
                logger.error(f"Warming loop error: {e}")
                time.sleep(1)
        
        logger.info("GPU warming loop stopped")
    
    def _monitor_loop(self):
        """Monitor GPU status and log statistics"""
        while not self.stop_event.is_set():
            try:
                gpu_info = self.get_gpu_info()
                if gpu_info:
                    logger.info(
                        f"GPU Status - Temp: {gpu_info['temperature']}°C, "
                        f"Power: {gpu_info['power_usage']:.1f}W, "
                        f"GPU Util: {gpu_info['gpu_utilization']}%, "
                        f"Memory: {gpu_info['memory_used']/1024**3:.1f}GB/{gpu_info['memory_total']/1024**3:.1f}GB"
                    )
                time.sleep(self.config.get('monitor_interval', 30))
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
                time.sleep(5)
    
    def start_warming(self):
        """Start GPU warming"""
        if self.warming_active:
            logger.warning("GPU warming is already active")
            return False
        
        try:
            # Check if CUDA is available
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available")
            
            self.warming_active = True
            self.stop_event.clear()
            self.stats['start_time'] = datetime.now()
            
            # Start warming thread
            self.warm_thread = threading.Thread(target=self._warm_loop, daemon=True)
            self.warm_thread.start()
            
            # Start monitoring thread
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            
            logger.info("GPU warming started successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start GPU warming: {e}")
            self.warming_active = False
            return False
    
    def stop_warming(self):
        """Stop GPU warming"""
        if not self.warming_active:
            logger.warning("GPU warming is not active")
            return False
        
        logger.info("Stopping GPU warming...")
        self.warming_active = False
        self.stop_event.set()
        
        # Wait for threads to finish
        if self.warm_thread and self.warm_thread.is_alive():
            self.warm_thread.join(timeout=5)
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=5)
        
        # Update total warm time
        if self.stats['start_time']:
            self.stats['total_warm_time'] += (datetime.now() - self.stats['start_time']).total_seconds()
        
        logger.info("GPU warming stopped")
        return True
    
    def get_status(self) -> Dict:
        """Get current warming status and statistics"""
        gpu_info = self.get_gpu_info()
        
        return {
            'warming_active': self.warming_active,
            'gpu_info': gpu_info,
            'stats': self.stats.copy(),
            'config': self.config
        }

# FastAPI application
app = FastAPI(title="GPU Warming Server", version="1.0.0")
warmer = None

@app.on_event("startup")
async def startup_event():
    """Initialize the GPU warmer on startup"""
    global warmer
    config = load_config()
    warmer = GPUWarmer(config)
    logger.info("GPU Warming Server started")

@app.on_event("shutdown")
async def shutdown_event():
    """Clean shutdown"""
    global warmer
    if warmer and warmer.warming_active:
        warmer.stop_warming()
    logger.info("GPU Warming Server stopped")

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "GPU Warming Server", "version": "1.0.0"}

@app.get("/status")
async def get_status():
    """Get current GPU warming status"""
    if not warmer:
        raise HTTPException(status_code=503, detail="GPU warmer not initialized")
    
    return warmer.get_status()

@app.post("/start")
async def start_warming():
    """Start GPU warming"""
    if not warmer:
        raise HTTPException(status_code=503, detail="GPU warmer not initialized")
    
    if warmer.start_warming():
        return {"message": "GPU warming started", "status": "success"}
    else:
        raise HTTPException(status_code=500, detail="Failed to start GPU warming")

@app.post("/stop")
async def stop_warming():
    """Stop GPU warming"""
    if not warmer:
        raise HTTPException(status_code=503, detail="GPU warmer not initialized")
    
    if warmer.stop_warming():
        return {"message": "GPU warming stopped", "status": "success"}
    else:
        raise HTTPException(status_code=500, detail="Failed to stop GPU warming")

@app.get("/gpu/info")
async def get_gpu_info():
    """Get detailed GPU information"""
    if not warmer:
        raise HTTPException(status_code=503, detail="GPU warmer not initialized")
    
    gpu_info = warmer.get_gpu_info()
    if not gpu_info:
        raise HTTPException(status_code=500, detail="Failed to get GPU information")
    
    return gpu_info

def load_config() -> Dict:
    """Load configuration from file or use defaults"""
    default_config = {
        'target_temperature': 'auto',
        'max_temperature': 'auto',
        'monitor_interval': 30,
        'warm_intensity': 'adaptive',
        'temperature_ranges': {
            'gaming': {'target': 75, 'max': 83},
            'professional': {'target': 70, 'max': 80},
            'datacenter': {'target': 65, 'max': 75}
        }
    }
    
    try:
        with open('gpu_warmer_config.json', 'r') as f:
            config = json.load(f)
            # Merge with defaults
            for key, value in default_config.items():
                if key not in config:
                    config[key] = value
            return config
    except FileNotFoundError:
        logger.info("No config file found, using defaults")
        return default_config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return default_config

def signal_handler(signum, frame):
    """Handle shutdown signals"""
    logger.info(f"Received signal {signum}, shutting down...")
    if warmer and warmer.warming_active:
        warmer.stop_warming()
    sys.exit(0)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="GPU Warming Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--auto-start", action="store_true", help="Auto-start warming on server start")
    parser.add_argument("--config", default="gpu_warmer_config.json", help="Config file path")
    
    args = parser.parse_args()
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info(f"Starting GPU Warming Server on {args.host}:{args.port}")
    
    # Start the server
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info"
    )

if __name__ == "__main__":
    main()
