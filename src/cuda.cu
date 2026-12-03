#include "gravity.h"
#include <cuda_runtime.h>
#include <chrono>
#include <iostream>
#include <cstdlib>

/*
CUDA - GPU parallelization

Ubuntu terminal on lab computer - 
nvcc -O2 -std=c++17 cuda.cu -o cuda_sim
./cuda_sim

-Assigns one particle to each GPU thread (basic 1D kernel)
-Compares CPU and GPU results and times, including memory transfers, not just pure kernel

Main ref- Activity 1 / test_cuda_comm.cu (vector addition)
also using ideas from Activities 2 and 3
*/

// Error checking
// CHECK_CUDA_ERROR from Act 1 but as function
// Bascially just stop if a CUDA call fails and print the error
void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        std::cerr << cudaGetErrorString(error) << '\n';
        std::exit(1);
    }
}

// BASIC 1D CUDA KERNEL 
// Act1's vectorAddKernel
// __global__  -means this function runs on the GPU but is launched by the CPU
__global__ void gravityKernel(const Particle* stars, Acceleration* results, int n) {

    //  get a unique index for each GPU thread
    // blockIdx = which block, blockDim = block size, threadIdx = index in block.
    // i is particle this thread is responsible for
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // BOUNDRY GUARD (Act 1, experiment 4)
    // Extra threads must not access outside the array bc corruption/inaccessible 
    // usign early return form from the ray tracing lab from act3
    if (i >= n) return;

    // Same gravity math as gravityOn() in gravity.h.
    // Rewritten here to use the GPU   ARRAY   instead of a CPU std::vector.
    const double softeningSquared = 0.01 * 0.01;
    Acceleration total{0.0, 0.0, 0.0}; // private running total for each thread

    // Parallelizing OUTER loop from sequential.cpp
    // The inner loop stays sequential within each thread
    // because we need to sum the gravitational effects of all other particles.
    for (int j = 0; j < n; ++j) {
        if (i == j) continue; // no gravitational pull on itself

        // Diffe in position (including direction)
        double dx = stars[j].x - stars[i].x;
        double dy = stars[j].y - stars[i].y;
        double dz = stars[j].z - stars[i].z;

        // Plummer softening and Newton's gravity (same as gravity.h).
        double distanceSquared = dx * dx + dy * dy + dz * dz
                               + softeningSquared;
        double distance = sqrt(distanceSquared);
        double scale = stars[j].mass / (distanceSquared * distance);

        // add particle j's effect to the total acceleration on particle i
        total.x += dx * scale;
        total.y += dy * scale;
        total.z += dz * scale;
    }

    // each thread calculates the acceleration of one particle and stores it in results[i]
    // So, no two threads write to the same location, so there is
    // NO race condition, NO need for locks.
    results[i] = total;
}

// MAIN manages GPU memory and launches the kernel.
int main() {

    const int n = 1024; // same as sequential.cpp and openmp.cpp

    // Act1.2: 256 threads = 8 warps of 32.
    // starting with the lab's baseline block size, not necessarily optimal....
    const int threadsPerBlock = 256;

    // 1.4: round up block size to cover every particle
    // 1024 particles / 256 threads = 4 blocks in this case
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    // DONE - set up how particles are divided among GPU threads

    // next...
    // understand the memory better and set up GPU memory and data transfers like in Act 1...
    // execution and recording of the times like in the sequ and openmp...
    
    return success ? 0 : 1;
}
