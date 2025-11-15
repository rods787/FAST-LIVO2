/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

Point cloud processing CUDA kernels.
*/

#include "gpu/point_cloud_kernels.h"
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>

namespace gpu {

// Kernel for transforming point cloud
__global__ void transformPointCloudKernel(
    const float* input_points,
    int num_points,
    const float* rotation,      // 3x3 row-major
    const float* translation,   // 3x1
    float* output_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const float* pin = &input_points[idx * 3];
    float* pout = &output_points[idx * 3];

    // Apply rotation and translation: p_out = R * p_in + t
    matVecMul3x3(rotation, pin, pout);
    pout[0] += translation[0];
    pout[1] += translation[1];
    pout[2] += translation[2];
}

void transformPointCloud(
    const float* input_points,
    int num_points,
    const float* rotation_matrix,
    const float* translation,
    float* output_points,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;

    if (stream) {
        transformPointCloudKernel<<<blocks, threads, 0, stream>>>(
            input_points, num_points, rotation_matrix, translation, output_points
        );
    } else {
        transformPointCloudKernel<<<blocks, threads>>>(
            input_points, num_points, rotation_matrix, translation, output_points
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Kernel to compute point-to-plane residuals
__global__ void computePointToPlaneResidualsKernel(
    const GPUPointWithVar* points,
    int num_points,
    const VoxelLoc* voxel_locs,
    const GPUPlane* voxel_planes,
    const bool* voxel_found,
    const float* rotation,
    const float* translation,
    float voxel_size,
    float planer_threshold,
    GPUPointToPlane* residuals,
    int* valid_flags
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    residuals[idx].is_valid = false;
    valid_flags[idx] = 0;

    if (!voxel_found[idx]) {
        return;
    }

    const GPUPointWithVar& pt = points[idx];
    const GPUPlane& plane = voxel_planes[idx];

    if (!plane.is_valid || plane.points_count < 5) {
        return;
    }

    // Check plane quality (eigenvalue test)
    if (plane.min_eigen > planer_threshold) {
        return;
    }

    // Transform point to world frame
    float p_world[3];
    matVecMul3x3(rotation, pt.point, p_world);
    p_world[0] += translation[0];
    p_world[1] += translation[1];
    p_world[2] += translation[2];

    // Compute distance to plane
    float dis_to_plane = distanceToPlane(p_world, plane.normal, plane.d);

    // Compute distance to plane center
    float dis_to_center = squaredDistance(p_world, plane.center);

    // Check if point is within plane radius
    float range_dis = sqrtf(dis_to_center - dis_to_plane * dis_to_plane);
    if (range_dis > 3.0f * plane.radius) {
        return;
    }

    // Fill residual structure
    GPUPointToPlane& res = residuals[idx];

    for (int i = 0; i < 3; i++) {
        res.point_body[i] = pt.point[i];
        res.point_world[i] = p_world[i];
        res.normal[i] = plane.normal[i];
        res.center[i] = plane.center[i];
    }

    for (int i = 0; i < 9; i++) {
        res.body_cov[i] = pt.cov[i];
    }

    for (int i = 0; i < 36; i++) {
        res.plane_var[i] = plane.plane_var[i];
    }

    res.d = plane.d;
    res.eigen_value = plane.min_eigen;
    res.dis_to_plane = dis_to_plane;
    res.layer = 0;  // Layer info would come from octree
    res.is_valid = true;

    valid_flags[idx] = 1;
}

void computePointToPlaneResiduals(
    const GPUPointWithVar* points,
    int num_points,
    const VoxelLoc* voxel_locs,
    const GPUPlane* voxel_planes,
    const bool* voxel_found,
    const float* rotation_matrix,
    const float* translation,
    float voxel_size,
    float planer_threshold,
    GPUPointToPlane* residuals,
    int* valid_count,
    cudaStream_t stream
) {
    // Allocate device memory for valid flags
    int* d_valid_flags;
    CUDA_CHECK(cudaMalloc(&d_valid_flags, num_points * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_valid_flags, 0, num_points * sizeof(int)));

    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;

    if (stream) {
        computePointToPlaneResidualsKernel<<<blocks, threads, 0, stream>>>(
            points, num_points, voxel_locs, voxel_planes, voxel_found,
            rotation_matrix, translation, voxel_size, planer_threshold,
            residuals, d_valid_flags
        );
    } else {
        computePointToPlaneResidualsKernel<<<blocks, threads>>>(
            points, num_points, voxel_locs, voxel_planes, voxel_found,
            rotation_matrix, translation, voxel_size, planer_threshold,
            residuals, d_valid_flags
        );
    }

    // Count valid residuals using thrust
    thrust::device_ptr<int> dev_ptr(d_valid_flags);
    int total_valid = thrust::reduce(thrust::device, dev_ptr, dev_ptr + num_points, 0);

    CUDA_CHECK(cudaMemcpy(valid_count, &total_valid, sizeof(int), cudaMemcpyHostToDevice));

    cudaFree(d_valid_flags);
}

// Kernel to compute plane covariance
__global__ void computePlaneCovarianceKernel(
    const float* points,
    int num_points,
    float* center,
    float* covariance
) {
    __shared__ float shared_center[3];
    __shared__ float shared_cov[9];

    int tid = threadIdx.x;

    // Initialize shared memory
    if (tid < 3) {
        shared_center[tid] = 0;
    }
    if (tid < 9) {
        shared_cov[tid] = 0;
    }
    __syncthreads();

    // Compute center (mean)
    if (tid < num_points) {
        const float* pt = &points[tid * 3];
        atomicAdd(&shared_center[0], pt[0]);
        atomicAdd(&shared_center[1], pt[1]);
        atomicAdd(&shared_center[2], pt[2]);
    }
    __syncthreads();

    // Normalize center
    if (tid < 3) {
        shared_center[tid] /= num_points;
    }
    __syncthreads();

    // Compute covariance matrix
    if (tid < num_points) {
        const float* pt = &points[tid * 3];
        float dx = pt[0] - shared_center[0];
        float dy = pt[1] - shared_center[1];
        float dz = pt[2] - shared_center[2];

        atomicAdd(&shared_cov[0], dx * dx);  // cov(0,0)
        atomicAdd(&shared_cov[1], dx * dy);  // cov(0,1)
        atomicAdd(&shared_cov[2], dx * dz);  // cov(0,2)
        atomicAdd(&shared_cov[3], dy * dx);  // cov(1,0)
        atomicAdd(&shared_cov[4], dy * dy);  // cov(1,1)
        atomicAdd(&shared_cov[5], dy * dz);  // cov(1,2)
        atomicAdd(&shared_cov[6], dz * dx);  // cov(2,0)
        atomicAdd(&shared_cov[7], dz * dy);  // cov(2,1)
        atomicAdd(&shared_cov[8], dz * dz);  // cov(2,2)
    }
    __syncthreads();

    // Normalize covariance and write to global memory
    if (tid < 3) {
        center[tid] = shared_center[tid];
    }
    if (tid < 9) {
        covariance[tid] = shared_cov[tid] / num_points;
    }
}

void computePlaneCovariance(
    const float* points,
    int num_points,
    float* center,
    float* covariance,
    float* eigenvalues,
    float* eigenvectors,
    cudaStream_t stream
) {
    int threads = std::min(num_points, 256);

    if (stream) {
        computePlaneCovarianceKernel<<<1, threads, 0, stream>>>(
            points, num_points, center, covariance
        );
    } else {
        computePlaneCovarianceKernel<<<1, threads>>>(
            points, num_points, center, covariance
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Note: Eigenvalue computation would require cuSOLVER
    // For now, we compute covariance only
}

// Simple voxel downsampling kernel
__global__ void voxelDownsampleKernel(
    const float* input_points,
    int num_input_points,
    float voxel_size,
    float* output_points,
    int* output_count,
    int max_output_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_input_points) return;

    // This is a simplified version - proper implementation would use spatial hashing
    // For now, just sample every Nth point
    int stride = (num_input_points + max_output_points - 1) / max_output_points;

    if (idx % stride == 0) {
        int out_idx = atomicAdd(output_count, 1);
        if (out_idx < max_output_points) {
            output_points[out_idx * 3 + 0] = input_points[idx * 3 + 0];
            output_points[out_idx * 3 + 1] = input_points[idx * 3 + 1];
            output_points[out_idx * 3 + 2] = input_points[idx * 3 + 2];
        }
    }
}

void voxelDownsample(
    const float* input_points,
    int num_input_points,
    float voxel_size,
    float* output_points,
    int* num_output_points,
    int max_output_points,
    cudaStream_t stream
) {
    int* d_count;
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(int)));

    int threads = 256;
    int blocks = (num_input_points + threads - 1) / threads;

    if (stream) {
        voxelDownsampleKernel<<<blocks, threads, 0, stream>>>(
            input_points, num_input_points, voxel_size,
            output_points, d_count, max_output_points
        );
    } else {
        voxelDownsampleKernel<<<blocks, threads>>>(
            input_points, num_input_points, voxel_size,
            output_points, d_count, max_output_points
        );
    }

    CUDA_CHECK(cudaMemcpy(num_output_points, d_count, sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_count);
}

void buildResidualList(
    const float* points_body,
    const float* points_world,
    const float* body_covs,
    int num_points,
    const float* rotation,
    const float* translation,
    float voxel_size,
    float planer_threshold,
    SpatialHashTable& spatial_hash,
    GPUPointToPlane* residuals,
    int* num_valid,
    cudaStream_t stream
) {
    // Allocate device memory
    GPUPointWithVar* d_points;
    VoxelLoc* d_voxel_locs;
    GPUPlane* d_voxel_planes;
    bool* d_found;

    CUDA_CHECK(cudaMalloc(&d_points, num_points * sizeof(GPUPointWithVar)));
    CUDA_CHECK(cudaMalloc(&d_voxel_locs, num_points * sizeof(VoxelLoc)));
    CUDA_CHECK(cudaMalloc(&d_voxel_planes, num_points * sizeof(GPUPlane)));
    CUDA_CHECK(cudaMalloc(&d_found, num_points * sizeof(bool)));

    // Copy points to GPUPointWithVar format (would need proper conversion kernel)
    // For now, simplified...

    // Query spatial hash for nearest voxels
    spatial_hash.queryNearest(
        points_world, num_points,
        d_voxel_locs, d_voxel_planes, d_found,
        voxel_size, stream
    );

    // Compute residuals
    computePointToPlaneResiduals(
        d_points, num_points,
        d_voxel_locs, d_voxel_planes, d_found,
        rotation, translation, voxel_size, planer_threshold,
        residuals, num_valid, stream
    );

    // Cleanup
    cudaFree(d_points);
    cudaFree(d_voxel_locs);
    cudaFree(d_voxel_planes);
    cudaFree(d_found);
}

} // namespace gpu
