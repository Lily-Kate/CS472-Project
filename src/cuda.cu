
#include "gravity.h"
#include <cuda_runtime.h>
#include <iostream>

/*
CURRENTLY WORKING ON: 

REFERENCE LAB ACT 1 VERY SIMIALR

 CUDA
 GPU parallelization (Instead of distributing particles among CPU threads,
assign each particle to a GPU thread like in lab activities.)

Per solo project instructions- just doing a basic 1D kernel

 Compare results and time against sequential and OpenMP.

nvcc -O2 -std=c++17 cuda.cu -o cuda_sim
run: ./cuda_sim
 */


// BASIC 1D CUDA KERNEL

// Activity 1 lab note-
// Each thread gets one particle i using this form for index:
// int i = blockIdx.x * blockDim.x + threadIdx.x; 
// Need boundary check (i < n),
// so extra threads don't access outside the particle array.
//
//


int main() {

    const int n = 1024;
    const int threadsPerBlock = 256;

    std::vector<Particle> stars = initializeParticles(n);
    std::vector<Acceleration> parallel(n);

    // calculate how many blocks we need (round up)
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;


    // allocate memory on GPU
    // copy stars from host (CPU) to device (GPU)
    // cudaMemcpy
    // start timer
    // launch kernel with blocks and threadsPerBlock
    // cudaDeviceSynchronize() -  makes the CPU wait
    //   until the GPU finishes its calculations before continuing
    // copy acceleration results back to CPU
    // end timer
    // compare against sequential results
    // free GPU memory (cudaFree)
    // look at time with aand without copying memory over
    //   since sending data to GPU also adds overhead (pure kernel time vs total w/ transfers)

    std::cout << "CUDA not implemented yet\n";
    std::cout << "Particles: " << n << '\n';
    std::cout << "Blocks: " << blocks << '\n';
    std::cout << "Threads per block: " << threadsPerBlock << '\n';

    return 0;
}
