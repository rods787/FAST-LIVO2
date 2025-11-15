/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

GPU utilities implementation.
*/

#include "gpu/gpu_common.h"
#include <iostream>
#include <vector>

namespace gpu {

// Global GPU configuration
GPUConfig g_gpu_config;

GPUInfo getGPUInfo() {
    GPUInfo info;

    CUDA_CHECK(cudaGetDeviceCount(&info.device_count));
    CUDA_CHECK(cudaGetDevice(&info.current_device));

    if (info.device_count > 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, info.current_device));

        info.device_name = std::string(prop.name);
        info.total_memory = prop.totalGlobalMem;
        info.compute_capability_major = prop.major;
        info.compute_capability_minor = prop.minor;

        size_t free_mem, total_mem;
        CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
        info.free_memory = free_mem;
    }

    return info;
}

void printGPUInfo(const GPUInfo& info) {
    std::cout << "=== GPU Information ===" << std::endl;
    std::cout << "Device count: " << info.device_count << std::endl;
    std::cout << "Current device: " << info.current_device << std::endl;
    std::cout << "Device name: " << info.device_name << std::endl;
    std::cout << "Total memory: " << (info.total_memory / (1024*1024)) << " MB" << std::endl;
    std::cout << "Free memory: " << (info.free_memory / (1024*1024)) << " MB" << std::endl;
    std::cout << "Compute capability: " << info.compute_capability_major
              << "." << info.compute_capability_minor << std::endl;
    std::cout << "======================" << std::endl;
}

bool isGPUAvailable() {
    int device_count = 0;
    cudaError_t error = cudaGetDeviceCount(&device_count);

    if (error != cudaSuccess || device_count == 0) {
        return false;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // Require compute capability 7.5+ (Turing or newer)
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        std::cerr << "Warning: GPU compute capability " << prop.major << "."
                  << prop.minor << " is below recommended 7.5" << std::endl;
        return false;
    }

    return true;
}

void initializeGPU(const GPUConfig& config) {
    g_gpu_config = config;

    if (!config.use_gpu) {
        std::cout << "GPU acceleration disabled by configuration" << std::endl;
        return;
    }

    if (!isGPUAvailable()) {
        std::cerr << "Warning: No suitable GPU found. Falling back to CPU." << std::endl;
        g_gpu_config.use_gpu = false;
        return;
    }

    CUDA_CHECK(cudaSetDevice(config.device_id));

    // Enable peer access if requested and multiple GPUs are available
    if (config.enable_peer_access) {
        int device_count;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        for (int i = 0; i < device_count; i++) {
            if (i != config.device_id) {
                int can_access;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, config.device_id, i));
                if (can_access) {
                    cudaDeviceEnablePeerAccess(i, 0);
                }
            }
        }
    }

    GPUInfo info = getGPUInfo();
    printGPUInfo(info);

    std::cout << "GPU initialized successfully!" << std::endl;
}

void cleanupGPU() {
    if (g_gpu_config.use_gpu) {
        CUDA_CHECK(cudaDeviceReset());
        std::cout << "GPU cleanup complete" << std::endl;
    }
}

// StreamManager implementation
StreamManager::StreamManager(int num_streams) {
    streams_.resize(num_streams);
    for (int i = 0; i < num_streams; i++) {
        CUDA_CHECK(cudaStreamCreate(&streams_[i]));
    }
}

StreamManager::~StreamManager() {
    for (auto& stream : streams_) {
        cudaStreamDestroy(stream);
    }
}

cudaStream_t StreamManager::getStream(int idx) {
    return streams_[idx % streams_.size()];
}

void StreamManager::synchronizeAll() {
    for (auto& stream : streams_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

// GPUTimer implementation
GPUTimer::GPUTimer(const std::string& name)
    : name_(name), started_(false) {
    CUDA_CHECK(cudaEventCreate(&start_event_));
    CUDA_CHECK(cudaEventCreate(&stop_event_));
}

GPUTimer::~GPUTimer() {
    cudaEventDestroy(start_event_);
    cudaEventDestroy(stop_event_);
}

void GPUTimer::start() {
    CUDA_CHECK(cudaEventRecord(start_event_));
    started_ = true;
}

float GPUTimer::stop() {
    if (!started_) {
        std::cerr << "Timer " << name_ << " was not started!" << std::endl;
        return 0.0f;
    }

    CUDA_CHECK(cudaEventRecord(stop_event_));
    CUDA_CHECK(cudaEventSynchronize(stop_event_));

    float elapsed_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event_, stop_event_));

    if (!name_.empty()) {
        std::cout << "GPU Timer [" << name_ << "]: " << elapsed_ms << " ms" << std::endl;
    }

    started_ = false;
    return elapsed_ms;
}

} // namespace gpu
