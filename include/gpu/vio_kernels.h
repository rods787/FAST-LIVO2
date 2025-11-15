/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

VIO (Visual-Inertial Odometry) processing kernels.
*/

#ifndef VIO_KERNELS_H_
#define VIO_KERNELS_H_

#include "gpu_common.h"
#include "gpu_memory.h"

namespace gpu {

// Image patch configuration
struct PatchConfig {
    int patch_size = 8;
    int patch_half_size = 4;
    int pyramid_levels = 4;
    float min_gradient = 5.0f;
};

// Visual point on GPU
struct GPUVisualPoint {
    float position_world[3];    // 3D position in world frame
    float position_camera[3];   // 3D position in camera frame
    float uv[2];               // Image coordinates
    float depth;               // Depth
    uint8_t patch_ref[64];     // Reference patch (8x8)
    float gradient[2];         // Image gradient at point
    bool is_valid;

    __host__ __device__ GPUVisualPoint() : depth(0), is_valid(false) {
        for (int i = 0; i < 3; i++) {
            position_world[i] = 0;
            position_camera[i] = 0;
        }
        uv[0] = uv[1] = 0;
        gradient[0] = gradient[1] = 0;
        for (int i = 0; i < 64; i++) patch_ref[i] = 0;
    }
};

// Image patch Jacobian structure
struct PatchJacobian {
    float H_row[6];            // Single row of H matrix (rotation + translation)
    float residual;            // Photometric residual
    float weight;              // Huber weight
    bool is_valid;

    __host__ __device__ PatchJacobian() : residual(0), weight(1.0f), is_valid(false) {
        for (int i = 0; i < 6; i++) H_row[i] = 0;
    }
};

// Compute image gradients
void computeImageGradients(
    const uint8_t* image,
    int width,
    int height,
    float* gradient_x,
    float* gradient_y,
    cudaStream_t stream = 0
);

// Extract and warp image patches with Jacobian computation
void extractPatchesWithJacobian(
    const GPUVisualPoint* visual_points,
    int num_points,
    const uint8_t* current_image,
    int image_width,
    int image_height,
    const float* rotation,          // 3x3 camera rotation
    const float* translation,       // 3x1 camera translation
    const float* camera_intrinsics, // fx, fy, cx, cy
    const PatchConfig& config,
    PatchJacobian* jacobians,       // Output: num_points * patch_size^2
    int* valid_count,
    cudaStream_t stream = 0
);

// Compute photometric residuals for all patches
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
    float* residuals,               // Output: num_points * patch_size^2
    float* weights,                 // Output: Huber weights
    cudaStream_t stream = 0
);

// Bilinear interpolation on GPU
__device__ inline float bilinearInterpolate(
    const uint8_t* image,
    int width,
    int height,
    float x,
    float y
) {
    int x0 = static_cast<int>(floorf(x));
    int y0 = static_cast<int>(floorf(y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    if (x0 < 0 || x1 >= width || y0 < 0 || y1 >= height) {
        return 0.0f;
    }

    float fx = x - x0;
    float fy = y - y0;

    float v00 = image[y0 * width + x0];
    float v10 = image[y0 * width + x1];
    float v01 = image[y1 * width + x0];
    float v11 = image[y1 * width + x1];

    float v0 = v00 * (1.0f - fx) + v10 * fx;
    float v1 = v01 * (1.0f - fx) + v11 * fx;

    return v0 * (1.0f - fy) + v1 * fy;
}

// Project 3D point to image coordinates
__device__ inline void projectPoint(
    const float* point_3d,
    const float* intrinsics,  // fx, fy, cx, cy
    float* uv
) {
    float z_inv = 1.0f / point_3d[2];
    uv[0] = intrinsics[0] * point_3d[0] * z_inv + intrinsics[2];
    uv[1] = intrinsics[1] * point_3d[1] * z_inv + intrinsics[3];
}

// Compute image Jacobian (derivative of projection)
__device__ inline void computeImageJacobian(
    const float* point_camera,
    const float* intrinsics,
    float* J_img  // 2x3 output (u,v derivatives w.r.t. x,y,z)
) {
    float x = point_camera[0];
    float y = point_camera[1];
    float z = point_camera[2];
    float z_inv = 1.0f / z;
    float z_inv2 = z_inv * z_inv;

    float fx = intrinsics[0];
    float fy = intrinsics[1];

    // du/d(x,y,z)
    J_img[0] = fx * z_inv;
    J_img[1] = 0;
    J_img[2] = -fx * x * z_inv2;

    // dv/d(x,y,z)
    J_img[3] = 0;
    J_img[4] = fy * z_inv;
    J_img[5] = -fy * y * z_inv2;
}

// Huber loss weight
__device__ inline float huberWeight(float residual, float delta = 1.0f) {
    float abs_r = fabsf(residual);
    return abs_r < delta ? 1.0f : delta / abs_r;
}

} // namespace gpu

#endif // VIO_KERNELS_H_
