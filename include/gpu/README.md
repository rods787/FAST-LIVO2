# FAST-LIVO2 GPU Implementation Headers

This directory contains the GPU acceleration headers for FAST-LIVO2.

## File Structure

```
include/gpu/
├── gpu_common.h          # Common GPU utilities and error checking
├── gpu_memory.h          # GPU memory management (DeviceArray, PinnedArray)
├── spatial_hash.h        # GPU-friendly spatial hash table for voxel map
├── point_cloud_kernels.h # Point cloud processing kernel interfaces
├── vio_kernels.h         # Visual-Inertial Odometry kernel interfaces
├── ekf_kernels.h         # Extended Kalman Filter kernel interfaces
└── gpu_livo.h            # Main GPU integration interface
```

## Quick Start

### Basic Usage

```cpp
#include "gpu/gpu_livo.h"

// Initialize GPU
gpu::GPUFastLIVO::getInstance().initialize();

// Check if GPU is available
if (gpu::GPUFastLIVO::getInstance().isGPUEnabled()) {
    std::cout << "GPU acceleration enabled!" << std::endl;
}

// Process LiDAR frame on GPU
gpu::GPUFastLIVO::getInstance().processLiDARFrame(
    point_cloud, state, voxel_manager
);
```

### Manual GPU Memory Management

```cpp
#include "gpu/gpu_memory.h"

// Allocate device memory
gpu::DeviceArray<float> d_points(num_points * 3);

// Upload data
d_points.upload(host_points, num_points * 3);

// Download results
d_points.download(host_points, num_points * 3);
```

### Spatial Hash Table

```cpp
#include "gpu/spatial_hash.h"

// Create spatial hash table
gpu::SpatialHashTable spatial_hash(1000000);  // 1M capacity

// Query nearest voxels
spatial_hash.queryNearest(
    points, num_points,
    voxel_locs, voxel_planes, found,
    voxel_size
);
```

## Key Features

### 1. Automatic Memory Management
- RAII-based device arrays
- Automatic cleanup on destruction
- Move semantics for efficient transfers

### 2. Stream Management
```cpp
gpu::StreamManager streams(4);
cudaStream_t stream = streams.getStream(0);
// ... async operations ...
streams.synchronizeAll();
```

### 3. GPU Timers
```cpp
gpu::GPUTimer timer("MyOperation");
timer.start();
// ... GPU operations ...
float elapsed_ms = timer.stop();
```

### 4. Error Checking
All CUDA calls are wrapped with error checking:
```cpp
CUDA_CHECK(cudaMalloc(&ptr, size));
CUBLAS_CHECK(cublasSgemm(...));
CUSOLVER_CHECK(cusolverDnSgetrf(...));
```

## Performance Tips

1. **Minimize CPU-GPU Transfers**
   - Use pinned memory: `gpu::PinnedArray<T>`
   - Batch operations when possible

2. **Use Streams for Concurrency**
   - Overlap data transfers with computation
   - Process multiple frames in parallel

3. **Memory Pooling**
   - Reuse device memory across frames
   - Reduce allocation overhead

4. **Choose Right Precision**
   - Use `float` for most operations (faster on GPU)
   - Use `double` only when necessary

## Dependencies

- CUDA Toolkit 11.0+ (12.x recommended)
- cuBLAS
- cuSOLVER
- Thrust (included with CUDA)

## Compilation

These headers require CUDA-enabled compilation:
- Use `.cu` extension for implementation files
- Set `CMAKE_CUDA_STANDARD 17` or higher
- Enable separable compilation for device code

## Architecture Support

Minimum compute capability: **7.5** (Turing)

Supported architectures:
- Turing (RTX 20 series, T4)
- Ampere (RTX 30 series, A100, Jetson Orin)
- Ada Lovelace (RTX 40 series)
- Hopper (H100)

## See Also

- [GPU_IMPLEMENTATION.md](../../GPU_IMPLEMENTATION.md) - Detailed implementation guide
- [config/gpu_config.yaml](../../config/gpu_config.yaml) - GPU configuration example
