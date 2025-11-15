/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.
GPU-accelerated version

GPU memory management implementation.
*/

#include "gpu/gpu_memory.h"

namespace gpu {

// Memory management utilities are implemented as template classes in the header.
// This file contains any non-template helper functions if needed.

// Global memory statistics tracking (optional)
struct MemoryStats {
    size_t total_allocated = 0;
    size_t total_freed = 0;
    size_t current_usage = 0;
    size_t peak_usage = 0;
};

static MemoryStats g_memory_stats;

void updateMemoryStats(size_t allocated, bool is_allocation) {
    if (is_allocation) {
        g_memory_stats.total_allocated += allocated;
        g_memory_stats.current_usage += allocated;
        if (g_memory_stats.current_usage > g_memory_stats.peak_usage) {
            g_memory_stats.peak_usage = g_memory_stats.current_usage;
        }
    } else {
        g_memory_stats.total_freed += allocated;
        g_memory_stats.current_usage -= allocated;
    }
}

void printMemoryStats() {
    std::cout << "=== GPU Memory Statistics ===" << std::endl;
    std::cout << "Total allocated: " << (g_memory_stats.total_allocated / (1024*1024)) << " MB" << std::endl;
    std::cout << "Total freed: " << (g_memory_stats.total_freed / (1024*1024)) << " MB" << std::endl;
    std::cout << "Current usage: " << (g_memory_stats.current_usage / (1024*1024)) << " MB" << std::endl;
    std::cout << "Peak usage: " << (g_memory_stats.peak_usage / (1024*1024)) << " MB" << std::endl;
    std::cout << "=============================" << std::endl;
}

void resetMemoryStats() {
    g_memory_stats = MemoryStats();
}

} // namespace gpu
