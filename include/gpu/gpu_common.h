/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

This file contains common GPU utilities and error checking macros.
*/

#ifndef GPU_COMMON_H_
#define GPU_COMMON_H_

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <Eigen/Dense>
#include <iostream>
#include <stdexcept>

// CUDA error checking macro
#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error in " << __FILE__ << " at line " << __LINE__ << ": " \
                  << cudaGetErrorString(err) << std::endl; \
        throw std::runtime_error(cudaGetErrorString(err)); \
    } \
} while(0)

// cuBLAS error checking macro
#define CUBLAS_CHECK(call) \
do { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error in " << __FILE__ << " at line " << __LINE__ << std::endl; \
        throw std::runtime_error("cuBLAS error"); \
    } \
} while(0)

// cuSOLVER error checking macro
#define CUSOLVER_CHECK(call) \
do { \
    cusolverStatus_t status = call; \
    if (status != CUSOLVER_STATUS_SUCCESS) { \
        std::cerr << "cuSOLVER error in " << __FILE__ << " at line " << __LINE__ << std::endl; \
        throw std::runtime_error("cuSOLVER error"); \
    } \
} while(0)

namespace gpu {

// GPU device info
struct GPUInfo {
    int device_count;
    int current_device;
    size_t total_memory;
    size_t free_memory;
    int compute_capability_major;
    int compute_capability_minor;
    std::string device_name;
};

// Get GPU device information
GPUInfo getGPUInfo();

// Print GPU information
void printGPUInfo(const GPUInfo& info);

// Check if GPU is available and suitable
bool isGPUAvailable();

// GPU performance settings
struct GPUConfig {
    bool use_gpu = true;
    int device_id = 0;
    int num_streams = 4;
    bool use_unified_memory = false;
    bool enable_peer_access = false;

    // Performance thresholds
    int min_points_for_gpu = 1000;  // Minimum points to use GPU
    int batch_size = 1024;

    GPUConfig() = default;
};

// Global GPU configuration
extern GPUConfig g_gpu_config;

// Initialize GPU subsystem
void initializeGPU(const GPUConfig& config = GPUConfig());

// Cleanup GPU resources
void cleanupGPU();

// CUDA stream management
class StreamManager {
public:
    StreamManager(int num_streams = 4);
    ~StreamManager();

    cudaStream_t getStream(int idx);
    void synchronizeAll();

private:
    std::vector<cudaStream_t> streams_;
};

// GPU timer for profiling
class GPUTimer {
public:
    GPUTimer(const std::string& name = "");
    ~GPUTimer();

    void start();
    float stop();  // Returns elapsed time in ms

private:
    std::string name_;
    cudaEvent_t start_event_;
    cudaEvent_t stop_event_;
    bool started_;
};

} // namespace gpu

#endif // GPU_COMMON_H_
