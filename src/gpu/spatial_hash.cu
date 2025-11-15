/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

Spatial hash table implementation for GPU voxel map.
*/

#include "gpu/spatial_hash.h"
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

namespace gpu {

// Kernel to insert voxels into hash table
__global__ void insertVoxelsKernel(
    const VoxelLoc* locs,
    const GPUPlane* planes,
    int num_voxels,
    VoxelLoc* d_keys,
    GPUPlane* d_values,
    int* d_occupied,
    size_t capacity
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_voxels) return;

    VoxelLoc loc = locs[idx];
    GPUPlane plane = planes[idx];

    uint64_t hash = loc.hash();
    size_t slot = hash % capacity;

    // Linear probing for collision resolution
    for (int probe = 0; probe < 32; probe++) {
        size_t current_slot = (slot + probe) % capacity;
        int old = atomicCAS(&d_occupied[current_slot], 0, 1);

        if (old == 0) {
            // Empty slot found, insert
            d_keys[current_slot] = loc;
            d_values[current_slot] = plane;
            return;
        } else if (d_keys[current_slot] == loc) {
            // Key already exists, update
            d_values[current_slot] = plane;
            return;
        }
    }
    // Hash table is full or too many collisions
}

// Kernel to query nearest voxels for points
__global__ void queryNearestKernel(
    const float* points,
    int num_points,
    const VoxelLoc* d_keys,
    const GPUPlane* d_values,
    const int* d_occupied,
    size_t capacity,
    float voxel_size,
    VoxelLoc* nearest_voxels,
    GPUPlane* nearest_planes,
    bool* found
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float px = points[idx * 3 + 0];
    float py = points[idx * 3 + 1];
    float pz = points[idx * 3 + 2];

    // Compute voxel location
    int vx = static_cast<int>(floorf(px / voxel_size));
    int vy = static_cast<int>(floorf(py / voxel_size));
    int vz = static_cast<int>(floorf(pz / voxel_size));

    VoxelLoc query_loc(vx, vy, vz);
    uint64_t hash = query_loc.hash();
    size_t slot = hash % capacity;

    found[idx] = false;

    // Linear probing to find the key
    for (int probe = 0; probe < 32; probe++) {
        size_t current_slot = (slot + probe) % capacity;

        if (d_occupied[current_slot] == 0) {
            // Empty slot, key not found
            return;
        }

        if (d_keys[current_slot] == query_loc) {
            // Found the voxel
            nearest_voxels[idx] = d_keys[current_slot];
            nearest_planes[idx] = d_values[current_slot];
            found[idx] = true;
            return;
        }
    }
}

// Kernel to clear hash table
__global__ void clearHashTableKernel(
    int* d_occupied,
    size_t capacity
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;
    d_occupied[idx] = 0;
}

// SpatialHashTable implementation

SpatialHashTable::SpatialHashTable(size_t capacity)
    : capacity_(capacity), size_(0), is_initialized_(false) {

    // Allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_keys_, capacity_ * sizeof(VoxelLoc)));
    CUDA_CHECK(cudaMalloc(&d_values_, capacity_ * sizeof(GPUPlane)));
    CUDA_CHECK(cudaMalloc(&d_occupied_, capacity_ * sizeof(int)));

    // Initialize occupied array to 0
    CUDA_CHECK(cudaMemset(d_occupied_, 0, capacity_ * sizeof(int)));

    is_initialized_ = true;
}

SpatialHashTable::~SpatialHashTable() {
    if (is_initialized_) {
        cudaFree(d_keys_);
        cudaFree(d_values_);
        cudaFree(d_occupied_);
    }
}

void SpatialHashTable::insertOrUpdate(const VoxelLoc& loc, const GPUPlane& plane, cudaStream_t stream) {
    batchInsert(&loc, &plane, 1, stream);
}

void SpatialHashTable::batchInsert(const VoxelLoc* locs, const GPUPlane* planes, size_t count, cudaStream_t stream) {
    if (count == 0) return;

    // Allocate temporary device memory
    VoxelLoc* d_locs;
    GPUPlane* d_planes;

    CUDA_CHECK(cudaMalloc(&d_locs, count * sizeof(VoxelLoc)));
    CUDA_CHECK(cudaMalloc(&d_planes, count * sizeof(GPUPlane)));

    // Copy data to device
    if (stream) {
        CUDA_CHECK(cudaMemcpyAsync(d_locs, locs, count * sizeof(VoxelLoc), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_planes, planes, count * sizeof(GPUPlane), cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpy(d_locs, locs, count * sizeof(VoxelLoc), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_planes, planes, count * sizeof(GPUPlane), cudaMemcpyHostToDevice));
    }

    // Launch kernel
    int threads = 256;
    int blocks = (count + threads - 1) / threads;

    if (stream) {
        insertVoxelsKernel<<<blocks, threads, 0, stream>>>(
            d_locs, d_planes, count, d_keys_, d_values_, d_occupied_, capacity_
        );
    } else {
        insertVoxelsKernel<<<blocks, threads>>>(
            d_locs, d_planes, count, d_keys_, d_values_, d_occupied_, capacity_
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Cleanup temporary memory
    cudaFree(d_locs);
    cudaFree(d_planes);

    size_ += count;
}

void SpatialHashTable::queryNearest(
    const float* points,
    int num_points,
    VoxelLoc* nearest_voxels,
    GPUPlane* nearest_planes,
    bool* found,
    float voxel_size,
    cudaStream_t stream
) {
    if (num_points == 0) return;

    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;

    if (stream) {
        queryNearestKernel<<<blocks, threads, 0, stream>>>(
            points, num_points, d_keys_, d_values_, d_occupied_,
            capacity_, voxel_size, nearest_voxels, nearest_planes, found
        );
    } else {
        queryNearestKernel<<<blocks, threads>>>(
            points, num_points, d_keys_, d_values_, d_occupied_,
            capacity_, voxel_size, nearest_voxels, nearest_planes, found
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

void SpatialHashTable::clear(cudaStream_t stream) {
    int threads = 256;
    int blocks = (capacity_ + threads - 1) / threads;

    if (stream) {
        clearHashTableKernel<<<blocks, threads, 0, stream>>>(d_occupied_, capacity_);
    } else {
        clearHashTableKernel<<<blocks, threads>>>(d_occupied_, capacity_);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    size_ = 0;
}

} // namespace gpu
