/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

This file contains GPU memory management utilities.
*/

#ifndef GPU_MEMORY_H_
#define GPU_MEMORY_H_

#include "gpu_common.h"
#include <memory>
#include <vector>

namespace gpu {

// Smart pointer for GPU memory with automatic cleanup
template<typename T>
class DeviceArray {
public:
    DeviceArray() : data_(nullptr), size_(0), capacity_(0) {}

    explicit DeviceArray(size_t size) : size_(size), capacity_(size) {
        if (size > 0) {
            CUDA_CHECK(cudaMalloc(&data_, size * sizeof(T)));
        }
    }

    ~DeviceArray() {
        if (data_) {
            cudaFree(data_);
        }
    }

    // Disable copy, enable move
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    DeviceArray(DeviceArray&& other) noexcept
        : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    DeviceArray& operator=(DeviceArray&& other) noexcept {
        if (this != &other) {
            if (data_) cudaFree(data_);
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    // Resize the array
    void resize(size_t new_size) {
        if (new_size > capacity_) {
            if (data_) cudaFree(data_);
            CUDA_CHECK(cudaMalloc(&data_, new_size * sizeof(T)));
            capacity_ = new_size;
        }
        size_ = new_size;
    }

    // Upload data from host
    void upload(const T* host_data, size_t count, cudaStream_t stream = 0) {
        if (count > capacity_) {
            resize(count);
        }
        size_ = count;
        if (stream) {
            CUDA_CHECK(cudaMemcpyAsync(data_, host_data, count * sizeof(T),
                                      cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy(data_, host_data, count * sizeof(T),
                                 cudaMemcpyHostToDevice));
        }
    }

    // Download data to host
    void download(T* host_data, size_t count, cudaStream_t stream = 0) const {
        count = std::min(count, size_);
        if (stream) {
            CUDA_CHECK(cudaMemcpyAsync(host_data, data_, count * sizeof(T),
                                      cudaMemcpyDeviceToHost, stream));
        } else {
            CUDA_CHECK(cudaMemcpy(host_data, data_, count * sizeof(T),
                                 cudaMemcpyDeviceToHost));
        }
    }

    // Zero out the memory
    void zero(cudaStream_t stream = 0) {
        if (stream) {
            CUDA_CHECK(cudaMemsetAsync(data_, 0, size_ * sizeof(T), stream));
        } else {
            CUDA_CHECK(cudaMemset(data_, 0, size_ * sizeof(T)));
        }
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }

private:
    T* data_;
    size_t size_;
    size_t capacity_;
};

// Pinned host memory for faster CPU-GPU transfers
template<typename T>
class PinnedArray {
public:
    PinnedArray() : data_(nullptr), size_(0) {}

    explicit PinnedArray(size_t size) : size_(size) {
        if (size > 0) {
            CUDA_CHECK(cudaMallocHost(&data_, size * sizeof(T)));
        }
    }

    ~PinnedArray() {
        if (data_) {
            cudaFreeHost(data_);
        }
    }

    // Disable copy, enable move
    PinnedArray(const PinnedArray&) = delete;
    PinnedArray& operator=(const PinnedArray&) = delete;

    PinnedArray(PinnedArray&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    PinnedArray& operator=(PinnedArray&& other) noexcept {
        if (this != &other) {
            if (data_) cudaFreeHost(data_);
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }

private:
    T* data_;
    size_t size_;
};

// Memory pool for efficient allocation/deallocation
template<typename T>
class MemoryPool {
public:
    MemoryPool(size_t initial_capacity = 1024 * 1024) {
        pools_.emplace_back(initial_capacity);
    }

    DeviceArray<T>& acquire(size_t size) {
        for (auto& pool : pools_) {
            if (pool.capacity() >= size && !in_use_[&pool]) {
                pool.resize(size);
                in_use_[&pool] = true;
                return pool;
            }
        }
        // No suitable pool found, create new one
        pools_.emplace_back(size);
        in_use_[&pools_.back()] = true;
        return pools_.back();
    }

    void release(DeviceArray<T>& array) {
        in_use_[&array] = false;
    }

private:
    std::vector<DeviceArray<T>> pools_;
    std::unordered_map<DeviceArray<T>*, bool> in_use_;
};

} // namespace gpu

#endif // GPU_MEMORY_H_
