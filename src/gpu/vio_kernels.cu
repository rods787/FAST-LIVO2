/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

VIO (Visual-Inertial Odometry) CUDA kernels.
*/

#include "gpu/vio_kernels.h"
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

namespace gpu {

// Kernel to compute image gradients using Sobel operator
__global__ void computeImageGradientsKernel(
    const uint8_t* image,
    int width,
    int height,
    float* gradient_x,
    float* gradient_y
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        if (x < width && y < height) {
            gradient_x[y * width + x] = 0;
            gradient_y[y * width + x] = 0;
        }
        return;
    }

    int idx = y * width + x;

    // Sobel operator for gradient_x
    float gx = -1.0f * image[(y-1)*width + (x-1)]
               +1.0f * image[(y-1)*width + (x+1)]
               -2.0f * image[y*width + (x-1)]
               +2.0f * image[y*width + (x+1)]
               -1.0f * image[(y+1)*width + (x-1)]
               +1.0f * image[(y+1)*width + (x+1)];

    // Sobel operator for gradient_y
    float gy = -1.0f * image[(y-1)*width + (x-1)]
               -2.0f * image[(y-1)*width + x]
               -1.0f * image[(y-1)*width + (x+1)]
               +1.0f * image[(y+1)*width + (x-1)]
               +2.0f * image[(y+1)*width + x]
               +1.0f * image[(y+1)*width + (x+1)];

    gradient_x[idx] = gx / 8.0f;
    gradient_y[idx] = gy / 8.0f;
}

void computeImageGradients(
    const uint8_t* image,
    int width,
    int height,
    float* gradient_x,
    float* gradient_y,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks((width + threads.x - 1) / threads.x,
                (height + threads.y - 1) / threads.y);

    if (stream) {
        computeImageGradientsKernel<<<blocks, threads, 0, stream>>>(
            image, width, height, gradient_x, gradient_y
        );
    } else {
        computeImageGradientsKernel<<<blocks, threads>>>(
            image, width, height, gradient_x, gradient_y
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Kernel to extract patches and compute Jacobians
__global__ void extractPatchesWithJacobianKernel(
    const GPUVisualPoint* visual_points,
    int num_points,
    const uint8_t* current_image,
    int image_width,
    int image_height,
    const float* rotation,
    const float* translation,
    const float* intrinsics,  // fx, fy, cx, cy
    int patch_size,
    int patch_half_size,
    PatchJacobian* jacobians,
    int* valid_flags
) {
    int point_idx = blockIdx.x;
    int patch_idx = threadIdx.x;  // 0 to 63 for 8x8 patch

    if (point_idx >= num_points || patch_idx >= patch_size * patch_size) {
        return;
    }

    const GPUVisualPoint& vp = visual_points[point_idx];

    if (!vp.is_valid) {
        return;
    }

    int patch_x = patch_idx % patch_size;
    int patch_y = patch_idx / patch_size;

    // Transform 3D point to camera frame
    float p_cam[3];
    matVecMul3x3(rotation, vp.position_world, p_cam);
    p_cam[0] += translation[0];
    p_cam[1] += translation[1];
    p_cam[2] += translation[2];

    // Project to image
    float uv[2];
    projectPoint(p_cam, intrinsics, uv);

    // Patch pixel location
    float patch_u = uv[0] + (patch_x - patch_half_size);
    float patch_v = uv[1] + (patch_y - patch_half_size);

    // Check bounds
    if (patch_u < 1 || patch_u >= image_width - 1 ||
        patch_v < 1 || patch_v >= image_height - 1) {
        valid_flags[point_idx * patch_size * patch_size + patch_idx] = 0;
        return;
    }

    // Bilinear interpolation
    float intensity_current = bilinearInterpolate(
        current_image, image_width, image_height, patch_u, patch_v
    );

    // Reference patch intensity
    float intensity_ref = vp.patch_ref[patch_idx];

    // Photometric residual
    float residual = intensity_current - intensity_ref;

    // Compute image Jacobian (2x3)
    float J_img[6];  // 2x3 matrix
    computeImageJacobian(p_cam, intrinsics, J_img);

    // Compute intensity gradients
    float grad_u = 0.5f * (
        bilinearInterpolate(current_image, image_width, image_height, patch_u + 1, patch_v) -
        bilinearInterpolate(current_image, image_width, image_height, patch_u - 1, patch_v)
    );

    float grad_v = 0.5f * (
        bilinearInterpolate(current_image, image_width, image_height, patch_u, patch_v + 1) -
        bilinearInterpolate(current_image, image_width, image_height, patch_u, patch_v - 1)
    );

    // Jacobian of residual w.r.t. camera pose (6-DOF)
    // J = [grad_I] * J_img * [Jdphi_dR, Jdp_dt]
    // Simplified: J_rotation (3x1) and J_translation (3x1)

    PatchJacobian& jac = jacobians[point_idx * patch_size * patch_size + patch_idx];

    // Compute pose Jacobian (simplified version)
    // Full implementation would include proper SO(3) derivative
    float J_proj_u = grad_u * J_img[0] + grad_v * J_img[3];  // du/dx contribution
    float J_proj_v = grad_u * J_img[1] + grad_v * J_img[4];  // du/dy contribution
    float J_proj_z = grad_u * J_img[2] + grad_v * J_img[5];  // du/dz contribution

    // Rotation part (skew-symmetric derivative)
    float p_skew[3] = {
        -p_cam[1] * J_proj_z + p_cam[2] * J_proj_v,
        p_cam[0] * J_proj_z - p_cam[2] * J_proj_u,
        -p_cam[0] * J_proj_v + p_cam[1] * J_proj_u
    };

    jac.H_row[0] = p_skew[0];
    jac.H_row[1] = p_skew[1];
    jac.H_row[2] = p_skew[2];

    // Translation part
    jac.H_row[3] = J_proj_u;
    jac.H_row[4] = J_proj_v;
    jac.H_row[5] = J_proj_z;

    jac.residual = residual;
    jac.weight = huberWeight(residual, 10.0f);
    jac.is_valid = true;

    valid_flags[point_idx * patch_size * patch_size + patch_idx] = 1;
}

void extractPatchesWithJacobian(
    const GPUVisualPoint* visual_points,
    int num_points,
    const uint8_t* current_image,
    int image_width,
    int image_height,
    const float* rotation,
    const float* translation,
    const float* camera_intrinsics,
    const PatchConfig& config,
    PatchJacobian* jacobians,
    int* valid_count,
    cudaStream_t stream
) {
    int patch_size_sq = config.patch_size * config.patch_size;

    // Allocate device memory for valid flags
    int* d_valid_flags;
    CUDA_CHECK(cudaMalloc(&d_valid_flags, num_points * patch_size_sq * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_valid_flags, 0, num_points * patch_size_sq * sizeof(int)));

    // Each block processes one point, each thread processes one patch pixel
    int threads = patch_size_sq;  // 64 threads for 8x8 patch
    int blocks = num_points;

    if (stream) {
        extractPatchesWithJacobianKernel<<<blocks, threads, 0, stream>>>(
            visual_points, num_points, current_image, image_width, image_height,
            rotation, translation, camera_intrinsics,
            config.patch_size, config.patch_half_size,
            jacobians, d_valid_flags
        );
    } else {
        extractPatchesWithJacobianKernel<<<blocks, threads>>>(
            visual_points, num_points, current_image, image_width, image_height,
            rotation, translation, camera_intrinsics,
            config.patch_size, config.patch_half_size,
            jacobians, d_valid_flags
        );
    }

    // Count valid Jacobians
    thrust::device_ptr<int> dev_ptr(d_valid_flags);
    int total_valid = thrust::reduce(thrust::device, dev_ptr,
                                     dev_ptr + num_points * patch_size_sq, 0);

    CUDA_CHECK(cudaMemcpy(valid_count, &total_valid, sizeof(int), cudaMemcpyHostToDevice));

    cudaFree(d_valid_flags);
}

// Kernel to compute photometric residuals
__global__ void computePhotometricResidualsKernel(
    const GPUVisualPoint* visual_points,
    int num_points,
    const uint8_t* current_image,
    const uint8_t* reference_image,
    int image_width,
    int image_height,
    const float* rotation,
    const float* translation,
    const float* intrinsics,
    int patch_size,
    int patch_half_size,
    float* residuals,
    float* weights
) {
    int point_idx = blockIdx.x;
    int patch_idx = threadIdx.x;

    if (point_idx >= num_points || patch_idx >= patch_size * patch_size) {
        return;
    }

    const GPUVisualPoint& vp = visual_points[point_idx];

    if (!vp.is_valid) {
        residuals[point_idx * patch_size * patch_size + patch_idx] = 0;
        weights[point_idx * patch_size * patch_size + patch_idx] = 0;
        return;
    }

    int patch_x = patch_idx % patch_size;
    int patch_y = patch_idx / patch_size;

    // Transform point to camera frame
    float p_cam[3];
    matVecMul3x3(rotation, vp.position_world, p_cam);
    p_cam[0] += translation[0];
    p_cam[1] += translation[1];
    p_cam[2] += translation[2];

    // Project to image
    float uv[2];
    projectPoint(p_cam, intrinsics, uv);

    float patch_u = uv[0] + (patch_x - patch_half_size);
    float patch_v = uv[1] + (patch_y - patch_half_size);

    if (patch_u < 0 || patch_u >= image_width ||
        patch_v < 0 || patch_v >= image_height) {
        residuals[point_idx * patch_size * patch_size + patch_idx] = 0;
        weights[point_idx * patch_size * patch_size + patch_idx] = 0;
        return;
    }

    float intensity_current = bilinearInterpolate(
        current_image, image_width, image_height, patch_u, patch_v
    );

    float intensity_ref = vp.patch_ref[patch_idx];

    float residual = intensity_current - intensity_ref;

    residuals[point_idx * patch_size * patch_size + patch_idx] = residual;
    weights[point_idx * patch_size * patch_size + patch_idx] = huberWeight(residual, 10.0f);
}

void computePhotometricResiduals(
    const GPUVisualPoint* visual_points,
    int num_points,
    const uint8_t* current_image,
    const uint8_t* reference_image,
    int image_width,
    int image_height,
    const float* rotation,
    const float* translation,
    const float* camera_intrinsics,
    const PatchConfig& config,
    float* residuals,
    float* weights,
    cudaStream_t stream
) {
    int patch_size_sq = config.patch_size * config.patch_size;
    int threads = patch_size_sq;
    int blocks = num_points;

    if (stream) {
        computePhotometricResidualsKernel<<<blocks, threads, 0, stream>>>(
            visual_points, num_points, current_image, reference_image,
            image_width, image_height, rotation, translation, camera_intrinsics,
            config.patch_size, config.patch_half_size, residuals, weights
        );
    } else {
        computePhotometricResidualsKernel<<<blocks, threads>>>(
            visual_points, num_points, current_image, reference_image,
            image_width, image_height, rotation, translation, camera_intrinsics,
            config.patch_size, config.patch_half_size, residuals, weights
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

} // namespace gpu
