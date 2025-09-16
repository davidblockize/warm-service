#!/usr/bin/env python3
"""
GPU Warming Server Client Example
Demonstrates how to interact with the GPU warming server from your application.
"""

import requests
import time
import json
from typing import Dict, Optional

class GPUWarmerClient:
    """Client for interacting with the GPU warming server"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
        
    def get_status(self) -> Optional[Dict]:
        """Get current GPU warming status"""
        try:
            response = requests.get(f"{self.base_url}/status")
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            print(f"Error getting status: {e}")
            return None
    
    def start_warming(self) -> bool:
        """Start GPU warming"""
        try:
            response = requests.post(f"{self.base_url}/start")
            response.raise_for_status()
            result = response.json()
            print(f"Start warming: {result.get('message', 'Unknown')}")
            return result.get('status') == 'success'
        except requests.RequestException as e:
            print(f"Error starting warming: {e}")
            return False
    
    def stop_warming(self) -> bool:
        """Stop GPU warming"""
        try:
            response = requests.post(f"{self.base_url}/stop")
            response.raise_for_status()
            result = response.json()
            print(f"Stop warming: {result.get('message', 'Unknown')}")
            return result.get('status') == 'success'
        except requests.RequestException as e:
            print(f"Error stopping warming: {e}")
            return False
    
    def get_gpu_info(self) -> Optional[Dict]:
        """Get detailed GPU information"""
        try:
            response = requests.get(f"{self.base_url}/gpu/info")
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            print(f"Error getting GPU info: {e}")
            return None
    
    def wait_for_temperature(self, target_temp: int = 65, timeout: int = 300) -> bool:
        """Wait for GPU to reach target temperature"""
        print(f"Waiting for GPU to reach {target_temp}°C...")
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            status = self.get_status()
            if status and 'gpu_info' in status:
                current_temp = status['gpu_info'].get('temperature', 0)
                print(f"Current temperature: {current_temp}°C")
                
                if current_temp >= target_temp:
                    print(f"Target temperature reached: {current_temp}°C")
                    return True
            
            time.sleep(5)
        
        print(f"Timeout reached waiting for temperature")
        return False
    
    def monitor_warming(self, duration: int = 60):
        """Monitor warming process for specified duration"""
        print(f"Monitoring GPU warming for {duration} seconds...")
        start_time = time.time()
        
        while time.time() - start_time < duration:
            status = self.get_status()
            if status:
                gpu_info = status.get('gpu_info', {})
                stats = status.get('stats', {})
                
                print(f"Temp: {gpu_info.get('temperature', 0)}°C | "
                      f"Power: {gpu_info.get('power_usage', 0):.1f}W | "
                      f"GPU Util: {gpu_info.get('gpu_utilization', 0)}% | "
                      f"Cycles: {stats.get('warm_cycles', 0)}")
            
            time.sleep(10)

def main():
    """Example usage of the GPU warming client"""
    client = GPUWarmerClient()
    
    print("GPU Warming Client Example")
    print("=" * 30)
    
    # Check initial status
    print("\n1. Checking initial status...")
    status = client.get_status()
    if status:
        print(f"Warming active: {status.get('warming_active', False)}")
        gpu_info = status.get('gpu_info', {})
        print(f"GPU: {gpu_info.get('name', 'Unknown')}")
        print(f"Temperature: {gpu_info.get('temperature', 0)}°C")
    
    # Start warming
    print("\n2. Starting GPU warming...")
    if client.start_warming():
        print("GPU warming started successfully")
        
        # Wait for target temperature
        print("\n3. Waiting for optimal temperature...")
        if client.wait_for_temperature(target_temp=65, timeout=120):
            print("GPU is now at optimal temperature!")
            
            # Monitor for a while
            print("\n4. Monitoring warming process...")
            client.monitor_warming(duration=30)
        else:
            print("Failed to reach target temperature within timeout")
    
    # Get final status
    print("\n5. Final status...")
    status = client.get_status()
    if status:
        gpu_info = status.get('gpu_info', {})
        stats = status.get('stats', {})
        print(f"Final temperature: {gpu_info.get('temperature', 0)}°C")
        print(f"Total warm time: {stats.get('total_warm_time', 0):.1f} seconds")
        print(f"Warm cycles: {stats.get('warm_cycles', 0)}")
    
    # Stop warming (optional)
    print("\n6. Stopping GPU warming...")
    client.stop_warming()

if __name__ == "__main__":
    main()
