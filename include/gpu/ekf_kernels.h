/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

EKF (Extended Kalman Filter) computation kernels.
*/

#ifndef EKF_KERNELS_H_
#define EKF_KERNELS_H_

#include "gpu_common.h"
#include "gpu_memory.h"
#include "point_cloud_kernels.h"

namespace gpu {

constexpr int DIM_STATE = 19;  // State dimension for FAST-LIVO

// EKF state on GPU
struct GPUEKFState {
    float rotation[9];        // 3x3 rotation matrix (SO(3))
    float position[3];        // 3x1 position
    float velocity[3];        // 3x1 velocity
    float bg[3];              // 3x1 gyroscope bias
    float ba[3];              // 3x1 accelerometer bias
    float gravity[3];         // 3x1 gravity vector
    float covariance[DIM_STATE * DIM_STATE];  // 19x19 covariance

    __host__ __device__ GPUEKFState() {
        // Initialize to identity/zero
        for (int i = 0; i < 9; i++) rotation[i] = 0;
        rotation[0] = rotation[4] = rotation[8] = 1.0f;  // Identity

        for (int i = 0; i < 3; i++) {
            position[i] = 0;
            velocity[i] = 0;
            bg[i] = 0;
            ba[i] = 0;
            gravity[i] = 0;
        }
        gravity[2] = -9.81f;  // Default gravity

        for (int i = 0; i < DIM_STATE * DIM_STATE; i++) {
            covariance[i] = 0;
        }
        // Initialize covariance to small identity
        for (int i = 0; i < DIM_STATE; i++) {
            covariance[i * DIM_STATE + i] = 0.01f;
        }
    }
};

// Build H matrix (observation Jacobian) for LiDAR point-to-plane
void buildLiDARJacobian(
    const GPUPointToPlane* residuals,
    int num_residuals,
    const float* state_rotation,    // 3x3
    float* H_matrix,                // num_residuals x 6 (only pose part)
    float* residual_vector,         // num_residuals x 1
    cudaStream_t stream = 0
);

// Build H matrix for VIO
void buildVIOJacobian(
    const PatchJacobian* patch_jacobians,
    int num_jacobians,
    float* H_matrix,                // num_jacobians x 6
    float* residual_vector,         // num_jacobians x 1
    cudaStream_t stream = 0
);

// Compute H^T * H and H^T * residuals for normal equations
void computeNormalEquations(
    const float* H_matrix,          // M x N
    const float* residuals,         // M x 1
    const float* weights,           // M x 1 (optional, can be nullptr)
    int M,                          // Number of measurements
    int N,                          // State dimension
    float* HTH,                     // N x N output
    float* HTr,                     // N x 1 output
    cudaStream_t stream = 0
);

// EKF update step (using cuBLAS for matrix operations)
void ekfUpdate(
    GPUEKFState& state,
    const float* H_matrix,          // M x DIM_STATE
    const float* residuals,         // M x 1
    const float* R_inv,             // M x M inverse measurement covariance
    int num_measurements,
    cublasHandle_t cublas_handle,
    cusolverDnHandle_t cusolver_handle,
    cudaStream_t stream = 0
);

// Simplified EKF update for large systems (uses only pose part)
void ekfUpdatePoseOnly(
    GPUEKFState& state,
    const float* HTH,               // 6 x 6
    const float* HTr,               // 6 x 1
    const float* process_noise,     // 6 x 6
    cublasHandle_t cublas_handle,
    cudaStream_t stream = 0
);

// Matrix operations using cuBLAS

// Matrix multiplication: C = alpha * A * B + beta * C
void matrixMultiply(
    cublasHandle_t handle,
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    float alpha = 1.0f,
    float beta = 0.0f,
    bool transpose_A = false,
    bool transpose_B = false
);

// Matrix inversion using cuSOLVER
void matrixInverse(
    cusolverDnHandle_t handle,
    const float* A,
    float* A_inv,
    int N,
    float* workspace = nullptr,
    int* devInfo = nullptr
);

// Cholesky decomposition for positive definite matrices
void choleskyDecomposition(
    cusolverDnHandle_t handle,
    const float* A,
    float* L,
    int N
);

// Parallel reduction operations

// Sum reduction
void parallelSum(
    const float* input,
    int size,
    float* output,
    cudaStream_t stream = 0
);

// Compute residual norm (for convergence checking)
void computeResidualNorm(
    const float* residuals,
    const float* weights,
    int size,
    float* norm_output,
    cudaStream_t stream = 0
);

// Matrix utilities

// Matrix transpose
__device__ inline void transpose3x3(const float* A, float* AT) {
    AT[0] = A[0]; AT[1] = A[3]; AT[2] = A[6];
    AT[3] = A[1]; AT[4] = A[4]; AT[5] = A[7];
    AT[6] = A[2]; AT[7] = A[5]; AT[8] = A[8];
}

// 3x3 matrix multiplication
__device__ inline void matMul3x3(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i*3 + j] = 0;
            for (int k = 0; k < 3; k++) {
                C[i*3 + j] += A[i*3 + k] * B[k*3 + j];
            }
        }
    }
}

// Skew-symmetric matrix from vector
__device__ inline void skewSymmetric(const float* v, float* S) {
    S[0] = 0;      S[1] = -v[2];  S[2] = v[1];
    S[3] = v[2];   S[4] = 0;      S[5] = -v[0];
    S[6] = -v[1];  S[7] = v[0];   S[8] = 0;
}

// Small matrix determinant (3x3)
__device__ inline float det3x3(const float* A) {
    return A[0] * (A[4]*A[8] - A[5]*A[7])
         - A[1] * (A[3]*A[8] - A[5]*A[6])
         + A[2] * (A[3]*A[7] - A[4]*A[6]);
}

} // namespace gpu

#endif // EKF_KERNELS_H_
