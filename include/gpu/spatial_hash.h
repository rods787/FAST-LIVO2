/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

GPU-friendly spatial hash for voxel map operations.
*/

#ifndef SPATIAL_HASH_H_
#define SPATIAL_HASH_H_

#include "gpu_common.h"
#include "gpu_memory.h"
#include <Eigen/Dense>

namespace gpu {

// GPU-compatible voxel location
struct VoxelLoc {
    int x, y, z;

    __host__ __device__ VoxelLoc() : x(0), y(0), z(0) {}
    __host__ __device__ VoxelLoc(int _x, int _y, int _z) : x(_x), y(_y), z(_z) {}

    __host__ __device__ bool operator==(const VoxelLoc& other) const {
        return x == other.x && y == other.y && z == other.z;
    }

    __host__ __device__ uint64_t hash() const {
        // Spatial hash function optimized for GPU
        constexpr uint64_t P1 = 73856093;
        constexpr uint64_t P2 = 19349663;
        constexpr uint64_t P3 = 83492791;
        return (x * P1) ^ (y * P2) ^ (z * P3);
    }
};

// GPU plane data
struct GPUPlane {
    float center[3];      // Plane center
    float normal[3];      // Plane normal
    float d;              // Plane offset
    float radius;         // Plane radius
    float min_eigen;      // Minimum eigenvalue
    float mid_eigen;      // Middle eigenvalue
    float max_eigen;      // Maximum eigenvalue
    int points_count;     // Number of points
    bool is_valid;        // Plane validity flag

    // Covariance matrix (6x6, stored in column-major)
    float plane_var[36];

    __host__ __device__ GPUPlane() : d(0), radius(0), min_eigen(0),
                                     mid_eigen(0), max_eigen(0),
                                     points_count(0), is_valid(false) {
        for (int i = 0; i < 3; i++) {
            center[i] = 0;
            normal[i] = 0;
        }
        for (int i = 0; i < 36; i++) {
            plane_var[i] = 0;
        }
    }
};

// GPU point with variance
struct GPUPointWithVar {
    float point[3];       // Point coordinates
    float point_world[3]; // World coordinates
    float cov[9];         // 3x3 covariance (row-major)

    __host__ __device__ GPUPointWithVar() {
        for (int i = 0; i < 3; i++) {
            point[i] = 0;
            point_world[i] = 0;
        }
        for (int i = 0; i < 9; i++) {
            cov[i] = 0;
        }
    }
};

// GPU point-to-plane residual
struct GPUPointToPlane {
    float point_body[3];
    float point_world[3];
    float normal[3];
    float center[3];
    float plane_var[36];  // 6x6 plane variance
    float body_cov[9];    // 3x3 body covariance
    float d;
    float eigen_value;
    float dis_to_plane;
    int layer;
    bool is_valid;

    __host__ __device__ GPUPointToPlane() : d(0), eigen_value(0),
                                            dis_to_plane(0), layer(0),
                                            is_valid(false) {
        for (int i = 0; i < 3; i++) {
            point_body[i] = 0;
            point_world[i] = 0;
            normal[i] = 0;
            center[i] = 0;
        }
        for (int i = 0; i < 36; i++) plane_var[i] = 0;
        for (int i = 0; i < 9; i++) body_cov[i] = 0;
    }
};

// Spatial hash table for GPU
class SpatialHashTable {
public:
    SpatialHashTable(size_t capacity = 1000000);
    ~SpatialHashTable();

    // Insert or update a voxel plane
    void insertOrUpdate(const VoxelLoc& loc, const GPUPlane& plane, cudaStream_t stream = 0);

    // Batch insert
    void batchInsert(const VoxelLoc* locs, const GPUPlane* planes, size_t count, cudaStream_t stream = 0);

    // Query nearest voxel for points
    void queryNearest(const float* points, int num_points, VoxelLoc* nearest_voxels,
                     GPUPlane* nearest_planes, bool* found, float voxel_size,
                     cudaStream_t stream = 0);

    // Clear the hash table
    void clear(cudaStream_t stream = 0);

    // Get statistics
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }

private:
    size_t capacity_;
    size_t size_;

    // Hash table data on GPU
    VoxelLoc* d_keys_;
    GPUPlane* d_values_;
    int* d_occupied_;  // 0 = empty, 1 = occupied

    // Host-side tracking
    bool is_initialized_;
};

} // namespace gpu

#endif // SPATIAL_HASH_H_
