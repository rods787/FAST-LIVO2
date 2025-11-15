/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

Point cloud processing kernels for GPU acceleration.
*/

#ifndef POINT_CLOUD_KERNELS_H_
#define POINT_CLOUD_KERNELS_H_

#include "gpu_common.h"
#include "gpu_memory.h"
#include "spatial_hash.h"

namespace gpu {

// Point cloud transformation
void transformPointCloud(
    const float* input_points,
    int num_points,
    const float* rotation_matrix,  // 3x3 rotation (row-major)
    const float* translation,       // 3x1 translation
    float* output_points,
    cudaStream_t stream = 0
);

// Compute point-to-plane residuals
void computePointToPlaneResiduals(
    const GPUPointWithVar* points,
    int num_points,
    const VoxelLoc* voxel_locs,
    const GPUPlane* voxel_planes,
    const bool* voxel_found,
    const float* rotation_matrix,   // 3x3 (row-major)
    const float* translation,       // 3x1
    float voxel_size,
    float planer_threshold,
    GPUPointToPlane* residuals,
    int* valid_count,
    cudaStream_t stream = 0
);

// Build residual list (complete pipeline)
void buildResidualList(
    const float* points_body,       // Nx3 points in body frame
    const float* points_world,      // Nx3 points in world frame
    const float* body_covs,         // Nx9 body covariances
    int num_points,
    const float* rotation,          // 3x3
    const float* translation,       // 3x1
    float voxel_size,
    float planer_threshold,
    SpatialHashTable& spatial_hash,
    GPUPointToPlane* residuals,
    int* num_valid,
    cudaStream_t stream = 0
);

// Compute plane covariance from point cloud
void computePlaneCovariance(
    const float* points,            // Nx3 points
    int num_points,
    float* center,                  // 3x1 output
    float* covariance,              // 3x3 output (row-major)
    float* eigenvalues,             // 3x1 output
    float* eigenvectors,            // 3x3 output (row-major)
    cudaStream_t stream = 0
);

// Batch compute plane covariances for multiple voxels
void batchComputePlaneCovariances(
    const float** point_arrays,     // Array of point cloud pointers
    const int* point_counts,        // Number of points per voxel
    int num_voxels,
    GPUPlane* planes,               // Output planes
    cudaStream_t stream = 0
);

// Voxel downsampling
void voxelDownsample(
    const float* input_points,
    int num_input_points,
    float voxel_size,
    float* output_points,
    int* num_output_points,
    int max_output_points,
    cudaStream_t stream = 0
);

// Compute distance to plane
__device__ inline float distanceToPlane(
    const float* point,
    const float* plane_normal,
    float plane_d
) {
    return fabsf(point[0] * plane_normal[0] +
                 point[1] * plane_normal[1] +
                 point[2] * plane_normal[2] + plane_d);
}

// Compute squared distance between two 3D points
__device__ inline float squaredDistance(
    const float* p1,
    const float* p2
) {
    float dx = p1[0] - p2[0];
    float dy = p1[1] - p2[1];
    float dz = p1[2] - p2[2];
    return dx*dx + dy*dy + dz*dz;
}

// Matrix-vector multiplication (3x3 * 3x1)
__device__ inline void matVecMul3x3(
    const float* mat,  // 3x3 row-major
    const float* vec,  // 3x1
    float* result      // 3x1 output
) {
    result[0] = mat[0]*vec[0] + mat[1]*vec[1] + mat[2]*vec[2];
    result[1] = mat[3]*vec[0] + mat[4]*vec[1] + mat[5]*vec[2];
    result[2] = mat[6]*vec[0] + mat[7]*vec[1] + mat[8]*vec[2];
}

} // namespace gpu

#endif // POINT_CLOUD_KERNELS_H_
