/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

EKF (Extended Kalman Filter) CUDA kernels.
*/

#include "gpu/ekf_kernels.h"
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

namespace gpu {

// Kernel to build LiDAR Jacobian (H matrix)
__global__ void buildLiDARJacobianKernel(
    const GPUPointToPlane* residuals,
    int num_residuals,
    const float* state_rotation,  // 3x3
    float* H_matrix,              // num_residuals x 6
    float* residual_vector        // num_residuals x 1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_residuals) return;

    const GPUPointToPlane& res = residuals[idx];

    if (!res.is_valid) {
        for (int i = 0; i < 6; i++) {
            H_matrix[idx * 6 + i] = 0;
        }
        residual_vector[idx] = 0;
        return;
    }

    // Point in body frame
    float p_body[3] = {res.point_body[0], res.point_body[1], res.point_body[2]};

    // Transform point to world frame using current rotation
    float p_world[3];
    matVecMul3x3(state_rotation, p_body, p_world);

    // Plane normal
    float normal[3] = {res.normal[0], res.normal[1], res.normal[2]};

    // Jacobian w.r.t. rotation (SO(3) derivative)
    // J_R = -n^T * R * [p]_x where [p]_x is skew-symmetric
    float p_skew[9];
    skewSymmetric(p_body, p_skew);

    float R_p_skew[9];
    matMul3x3(state_rotation, p_skew, R_p_skew);

    // J_rotation = -normal^T * R * [p]_x
    H_matrix[idx * 6 + 0] = -(normal[0] * R_p_skew[0] + normal[1] * R_p_skew[3] + normal[2] * R_p_skew[6]);
    H_matrix[idx * 6 + 1] = -(normal[0] * R_p_skew[1] + normal[1] * R_p_skew[4] + normal[2] * R_p_skew[7]);
    H_matrix[idx * 6 + 2] = -(normal[0] * R_p_skew[2] + normal[1] * R_p_skew[5] + normal[2] * R_p_skew[8]);

    // Jacobian w.r.t. translation
    // J_t = n^T
    H_matrix[idx * 6 + 3] = normal[0];
    H_matrix[idx * 6 + 4] = normal[1];
    H_matrix[idx * 6 + 5] = normal[2];

    // Residual is the signed distance to plane
    residual_vector[idx] = res.dis_to_plane;
}

void buildLiDARJacobian(
    const GPUPointToPlane* residuals,
    int num_residuals,
    const float* state_rotation,
    float* H_matrix,
    float* residual_vector,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_residuals + threads - 1) / threads;

    if (stream) {
        buildLiDARJacobianKernel<<<blocks, threads, 0, stream>>>(
            residuals, num_residuals, state_rotation, H_matrix, residual_vector
        );
    } else {
        buildLiDARJacobianKernel<<<blocks, threads>>>(
            residuals, num_residuals, state_rotation, H_matrix, residual_vector
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Kernel to build VIO Jacobian
__global__ void buildVIOJacobianKernel(
    const PatchJacobian* patch_jacobians,
    int num_jacobians,
    float* H_matrix,
    float* residual_vector
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_jacobians) return;

    const PatchJacobian& jac = patch_jacobians[idx];

    if (!jac.is_valid) {
        for (int i = 0; i < 6; i++) {
            H_matrix[idx * 6 + i] = 0;
        }
        residual_vector[idx] = 0;
        return;
    }

    // Copy Jacobian row
    for (int i = 0; i < 6; i++) {
        H_matrix[idx * 6 + i] = jac.H_row[i] * jac.weight;
    }

    residual_vector[idx] = jac.residual * jac.weight;
}

void buildVIOJacobian(
    const PatchJacobian* patch_jacobians,
    int num_jacobians,
    float* H_matrix,
    float* residual_vector,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_jacobians + threads - 1) / threads;

    if (stream) {
        buildVIOJacobianKernel<<<blocks, threads, 0, stream>>>(
            patch_jacobians, num_jacobians, H_matrix, residual_vector
        );
    } else {
        buildVIOJacobianKernel<<<blocks, threads>>>(
            patch_jacobians, num_jacobians, H_matrix, residual_vector
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Kernel to compute normal equations: H^T * H and H^T * r
__global__ void computeNormalEquationsKernel(
    const float* H_matrix,     // M x N
    const float* residuals,    // M x 1
    const float* weights,      // M x 1 (optional)
    int M,
    int N,
    float* HTH,                // N x N
    float* HTr                 // N x 1
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    // Compute HTH[i,j] = sum_k (H[k,i] * H[k,j] * weight[k])
    float sum = 0.0f;
    for (int k = 0; k < M; k++) {
        float w = weights ? weights[k] : 1.0f;
        sum += H_matrix[k * N + i] * H_matrix[k * N + j] * w;
    }

    HTH[i * N + j] = sum;

    // Compute HTr (only once per i)
    if (j == 0) {
        float sum_r = 0.0f;
        for (int k = 0; k < M; k++) {
            float w = weights ? weights[k] : 1.0f;
            sum_r += H_matrix[k * N + i] * residuals[k] * w;
        }
        HTr[i] = sum_r;
    }
}

void computeNormalEquations(
    const float* H_matrix,
    const float* residuals,
    const float* weights,
    int M,
    int N,
    float* HTH,
    float* HTr,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x,
                (N + threads.y - 1) / threads.y);

    if (stream) {
        computeNormalEquationsKernel<<<blocks, threads, 0, stream>>>(
            H_matrix, residuals, weights, M, N, HTH, HTr
        );
    } else {
        computeNormalEquationsKernel<<<blocks, threads>>>(
            H_matrix, residuals, weights, M, N, HTH, HTr
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Matrix multiplication using cuBLAS
void matrixMultiply(
    cublasHandle_t handle,
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    float alpha,
    float beta,
    bool transpose_A,
    bool transpose_B
) {
    cublasOperation_t op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_B = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N;

    int lda = transpose_A ? K : M;
    int ldb = transpose_B ? N : K;

    CUBLAS_CHECK(cublasSgemm(
        handle, op_A, op_B,
        M, N, K,
        &alpha,
        A, lda,
        B, ldb,
        &beta,
        C, M
    ));
}

// Matrix inversion using cuSOLVER (for small matrices)
void matrixInverse(
    cusolverDnHandle_t handle,
    const float* A,
    float* A_inv,
    int N,
    float* workspace,
    int* devInfo
) {
    // For small matrices, use LU decomposition
    int* d_pivot = nullptr;
    int* d_info = devInfo;
    bool allocated_info = false;

    if (!d_info) {
        CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
        allocated_info = true;
    }

    CUDA_CHECK(cudaMalloc(&d_pivot, N * sizeof(int)));

    // Get workspace size
    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSgetrf_bufferSize(handle, N, N, (float*)A, N, &lwork));

    if (!workspace) {
        CUDA_CHECK(cudaMalloc(&workspace, lwork * sizeof(float)));
    }

    // Copy A to A_inv (LU decomposition is done in-place)
    CUDA_CHECK(cudaMemcpy(A_inv, A, N * N * sizeof(float), cudaMemcpyDeviceToDevice));

    // LU factorization
    CUSOLVER_CHECK(cusolverDnSgetrf(handle, N, N, A_inv, N, workspace, d_pivot, d_info));

    // Compute inverse using LU factors
    CUSOLVER_CHECK(cusolverDnSgetrs(handle, CUBLAS_OP_N, N, N,
                                   A_inv, N, d_pivot, A_inv, N, d_info));

    cudaFree(d_pivot);
    if (allocated_info) {
        cudaFree(d_info);
    }
}

// Cholesky decomposition
void choleskyDecomposition(
    cusolverDnHandle_t handle,
    const float* A,
    float* L,
    int N
) {
    int* d_info;
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));

    // Copy A to L
    CUDA_CHECK(cudaMemcpy(L, A, N * N * sizeof(float), cudaMemcpyDeviceToDevice));

    // Compute Cholesky
    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, N, L, N, &lwork));

    float* workspace;
    CUDA_CHECK(cudaMalloc(&workspace, lwork * sizeof(float)));

    CUSOLVER_CHECK(cusolverDnSpotrf(handle, CUBLAS_FILL_MODE_LOWER, N, L, N, workspace, lwork, d_info));

    cudaFree(workspace);
    cudaFree(d_info);
}

// EKF update (simplified for pose only)
void ekfUpdatePoseOnly(
    GPUEKFState& state,
    const float* HTH,        // 6 x 6
    const float* HTr,        // 6 x 1
    const float* process_noise,
    cublasHandle_t cublas_handle,
    cudaStream_t stream
) {
    const int pose_dim = 6;

    // Allocate device memory
    float* d_HTH;
    float* d_HTr;
    float* d_P_inv;
    float* d_K;
    float* d_solution;

    CUDA_CHECK(cudaMalloc(&d_HTH, pose_dim * pose_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_HTr, pose_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_P_inv, pose_dim * pose_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, pose_dim * pose_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_solution, pose_dim * sizeof(float)));

    // Copy HTH and HTr to device
    CUDA_CHECK(cudaMemcpy(d_HTH, HTH, pose_dim * pose_dim * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_HTr, HTr, pose_dim * sizeof(float), cudaMemcpyHostToDevice));

    // Extract pose part of covariance (6x6 from 19x19)
    float h_P_pose[36];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            h_P_pose[i * 6 + j] = state.covariance[i * DIM_STATE + j];
        }
    }
    CUDA_CHECK(cudaMemcpy(d_P_inv, h_P_pose, pose_dim * pose_dim * sizeof(float), cudaMemcpyHostToDevice));

    // Compute K = (H^T*H + P^{-1})^{-1}
    // For simplicity, we're using a regularized version
    // TODO: Proper matrix inversion using cuSOLVER

    // Compute solution = K * H^T * r
    // Simplified: solution = (H^T*H)^{-1} * H^T * r (Gauss-Newton step)

    // For now, use a simple gradient descent step (would need proper solver)
    float step_size = 0.1f;
    CUDA_CHECK(cudaMemcpy(d_solution, HTr, pose_dim * sizeof(float), cudaMemcpyDeviceToDevice));

    // Scale solution
    // TODO: Implement proper matrix solve

    // Copy solution back
    float h_solution[6];
    CUDA_CHECK(cudaMemcpy(h_solution, d_solution, pose_dim * sizeof(float), cudaMemcpyDeviceToHost));

    // Update state (simplified - would need proper SO(3) update)
    // state.rotation += delta_rotation
    // state.position += delta_position

    // Cleanup
    cudaFree(d_HTH);
    cudaFree(d_HTr);
    cudaFree(d_P_inv);
    cudaFree(d_K);
    cudaFree(d_solution);
}

// Parallel sum reduction
__global__ void parallelSumKernel(
    const float* input,
    int size,
    float* output
) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    sdata[tid] = (idx < size) ? input[idx] : 0.0f;
    __syncthreads();

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result
    if (tid == 0) {
        atomicAdd(output, sdata[0]);
    }
}

void parallelSum(
    const float* input,
    int size,
    float* output,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    // Zero output
    CUDA_CHECK(cudaMemset(output, 0, sizeof(float)));

    if (stream) {
        parallelSumKernel<<<blocks, threads, threads * sizeof(float), stream>>>(
            input, size, output
        );
    } else {
        parallelSumKernel<<<blocks, threads, threads * sizeof(float)>>>(
            input, size, output
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Compute residual norm
void computeResidualNorm(
    const float* residuals,
    const float* weights,
    int size,
    float* norm_output,
    cudaStream_t stream
) {
    // Compute weighted squared residuals
    float* d_squared;
    CUDA_CHECK(cudaMalloc(&d_squared, size * sizeof(float)));

    // TODO: kernel to compute weighted squared residuals

    // Sum using parallel reduction
    parallelSum(d_squared, size, norm_output, stream);

    cudaFree(d_squared);
}

} // namespace gpu
