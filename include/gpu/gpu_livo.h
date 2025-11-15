/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

Main GPU integration interface for FAST-LIVO2.
*/

#ifndef GPU_LIVO_H_
#define GPU_LIVO_H_

#include "gpu_common.h"
#include "gpu_memory.h"
#include "spatial_hash.h"
#include "point_cloud_kernels.h"
#include "vio_kernels.h"
#include "ekf_kernels.h"
#include "../common_lib.h"
#include "../voxel_map.h"

namespace gpu {

// GPU-accelerated voxel map manager
class GPUVoxelMapManager {
public:
    GPUVoxelMapManager(const VoxelMapConfig& config);
    ~GPUVoxelMapManager();

    // Build residual list using GPU
    void buildResidualListGPU(
        const std::vector<pointWithVar>& pv_list,
        const Eigen::Matrix3d& rotation,
        const Eigen::Vector3d& translation,
        std::vector<PointToPlane>& ptpl_list,
        int& num_valid
    );

    // Update voxel map with new points
    void updateVoxelMapGPU(
        const std::vector<pointWithVar>& input_points
    );

    // State estimation using GPU-accelerated EKF
    void stateEstimationGPU(
        StatesGroup& state,
        const std::vector<pointWithVar>& pv_list
    );

    // Clear GPU resources
    void clear();

    // Get spatial hash table
    SpatialHashTable& getSpatialHash() { return *spatial_hash_; }

private:
    VoxelMapConfig config_;
    std::unique_ptr<SpatialHashTable> spatial_hash_;

    // GPU memory buffers
    DeviceArray<float> d_points_body_;
    DeviceArray<float> d_points_world_;
    DeviceArray<float> d_body_covs_;
    DeviceArray<GPUPointToPlane> d_residuals_;
    DeviceArray<float> d_rotation_;
    DeviceArray<float> d_translation_;

    // cuBLAS and cuSOLVER handles
    cublasHandle_t cublas_handle_;
    cusolverDnHandle_t cusolver_handle_;

    // Stream for async operations
    StreamManager stream_manager_;

    bool is_initialized_;
};

// GPU-accelerated VIO processor
class GPUVIOProcessor {
public:
    GPUVIOProcessor(const PatchConfig& config);
    ~GPUVIOProcessor();

    // Compute visual Jacobians on GPU
    void computeVisualJacobiansGPU(
        const std::vector<Eigen::Vector3d>& visual_points,
        const cv::Mat& current_image,
        const Eigen::Matrix3d& rotation,
        const Eigen::Vector3d& translation,
        const Eigen::Matrix3d& camera_intrinsics,
        std::vector<Eigen::Matrix<double, 1, 6>>& jacobians,
        std::vector<double>& residuals,
        int& num_valid
    );

    // Update state with visual measurements
    void updateStateGPU(
        StatesGroup& state,
        const std::vector<Eigen::Vector3d>& visual_points,
        const cv::Mat& current_image
    );

private:
    PatchConfig config_;

    // GPU memory buffers
    DeviceArray<GPUVisualPoint> d_visual_points_;
    DeviceArray<uint8_t> d_current_image_;
    DeviceArray<PatchJacobian> d_jacobians_;
    DeviceArray<float> d_rotation_;
    DeviceArray<float> d_translation_;
    DeviceArray<float> d_intrinsics_;

    // cuBLAS handle
    cublasHandle_t cublas_handle_;

    StreamManager stream_manager_;

    bool is_initialized_;
};

// Main GPU-accelerated FAST-LIVO interface
class GPUFastLIVO {
public:
    static GPUFastLIVO& getInstance();

    // Initialize GPU subsystem
    void initialize(const GPUConfig& config = GPUConfig());

    // Cleanup GPU resources
    void cleanup();

    // Check if GPU is enabled and available
    bool isGPUEnabled() const { return gpu_enabled_; }

    // Process LiDAR frame on GPU
    void processLiDARFrame(
        const PointCloudXYZI::Ptr& point_cloud,
        StatesGroup& state,
        VoxelMapManager& voxel_manager
    );

    // Process visual frame on GPU
    void processVisualFrame(
        const cv::Mat& image,
        StatesGroup& state,
        const std::vector<Eigen::Vector3d>& visual_points
    );

    // Get performance statistics
    struct PerformanceStats {
        float lidar_processing_time_ms = 0;
        float vio_processing_time_ms = 0;
        float ekf_update_time_ms = 0;
        float total_time_ms = 0;
        int frames_processed = 0;

        void reset() {
            lidar_processing_time_ms = 0;
            vio_processing_time_ms = 0;
            ekf_update_time_ms = 0;
            total_time_ms = 0;
            frames_processed = 0;
        }

        void print() const {
            std::cout << "=== GPU Performance Statistics ===" << std::endl;
            std::cout << "Frames processed: " << frames_processed << std::endl;
            std::cout << "Avg LiDAR processing: " << lidar_processing_time_ms / frames_processed << " ms" << std::endl;
            std::cout << "Avg VIO processing: " << vio_processing_time_ms / frames_processed << " ms" << std::endl;
            std::cout << "Avg EKF update: " << ekf_update_time_ms / frames_processed << " ms" << std::endl;
            std::cout << "Avg total time: " << total_time_ms / frames_processed << " ms" << std::endl;
            std::cout << "===================================" << std::endl;
        }
    };

    const PerformanceStats& getStats() const { return stats_; }
    void resetStats() { stats_.reset(); }

private:
    GPUFastLIVO() : gpu_enabled_(false) {}
    ~GPUFastLIVO() { cleanup(); }

    // Singleton - delete copy/move
    GPUFastLIVO(const GPUFastLIVO&) = delete;
    GPUFastLIVO& operator=(const GPUFastLIVO&) = delete;

    bool gpu_enabled_;
    PerformanceStats stats_;

    std::unique_ptr<GPUVoxelMapManager> voxel_manager_gpu_;
    std::unique_ptr<GPUVIOProcessor> vio_processor_gpu_;
};

// Utility functions for CPU-GPU data conversion

// Convert Eigen matrix to row-major float array
inline void eigenToFloatArray(const Eigen::Matrix3d& mat, float* array) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            array[i * 3 + j] = static_cast<float>(mat(i, j));
        }
    }
}

// Convert Eigen vector to float array
inline void eigenToFloatArray(const Eigen::Vector3d& vec, float* array) {
    array[0] = static_cast<float>(vec(0));
    array[1] = static_cast<float>(vec(1));
    array[2] = static_cast<float>(vec(2));
}

// Convert pointWithVar to GPU format
inline GPUPointWithVar pointWithVarToGPU(const pointWithVar& pv) {
    GPUPointWithVar gpu_pv;

    gpu_pv.point[0] = pv.point_b(0);
    gpu_pv.point[1] = pv.point_b(1);
    gpu_pv.point[2] = pv.point_b(2);

    gpu_pv.point_world[0] = pv.point_w(0);
    gpu_pv.point_world[1] = pv.point_w(1);
    gpu_pv.point_world[2] = pv.point_w(2);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            gpu_pv.cov[i * 3 + j] = pv.body_cov(i, j);
        }
    }

    return gpu_pv;
}

// Convert GPU point-to-plane back to CPU format
inline PointToPlane gpuToCPUPointToPlane(const GPUPointToPlane& gpu_ptpl) {
    PointToPlane ptpl;

    ptpl.point_b_ = Eigen::Vector3d(gpu_ptpl.point_body[0],
                                     gpu_ptpl.point_body[1],
                                     gpu_ptpl.point_body[2]);

    ptpl.point_w_ = Eigen::Vector3d(gpu_ptpl.point_world[0],
                                     gpu_ptpl.point_world[1],
                                     gpu_ptpl.point_world[2]);

    ptpl.normal_ = Eigen::Vector3d(gpu_ptpl.normal[0],
                                    gpu_ptpl.normal[1],
                                    gpu_ptpl.normal[2]);

    ptpl.center_ = Eigen::Vector3d(gpu_ptpl.center[0],
                                    gpu_ptpl.center[1],
                                    gpu_ptpl.center[2]);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            ptpl.body_cov_(i, j) = gpu_ptpl.body_cov[i * 3 + j];
        }
    }

    // Convert 6x6 plane variance
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            ptpl.plane_var_(i, j) = gpu_ptpl.plane_var[i * 6 + j];
        }
    }

    ptpl.d_ = gpu_ptpl.d;
    ptpl.eigen_value_ = gpu_ptpl.eigen_value;
    ptpl.dis_to_plane_ = gpu_ptpl.dis_to_plane;
    ptpl.layer_ = gpu_ptpl.layer;
    ptpl.is_valid_ = gpu_ptpl.is_valid;

    return ptpl;
}

} // namespace gpu

#endif // GPU_LIVO_H_
