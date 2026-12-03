
#include "gravity.h"
#include <chrono>
#include <iostream>
#include <omp.h>

/*
OpenMP (shared memory parallelization)

Use multiple CPU threads to calculate gravity on different particles at the same time.

g++ -O2 -std=c++17 -fopenmp openmp.cpp -o openmp
OMP_NUM_THREADS=4 ./openmp
 */

int main() {

    const int n = 1024;

    std::vector<Particle> stars = initializeParticles(n);

   // separate storage for sequential and parallel accelerations
    std::vector<Acceleration> sequential(n), parallel(n);


    // sequential reference
    auto start = std::chrono::steady_clock::now(); //time recording start

    for (int i = 0; i < n; ++i) {
        sequential[i] = gravityOn(i, stars);
    }

    auto middle = std::chrono::steady_clock::now(); //note time but continue


    // SHARED MEMORY
    // OpenMP distributes iterations of the loop between threads.
    // All threads can read the same stars vector.
    // Each thread calculates acceleration on different particles.

    #pragma omp parallel for            //OPENMP 
    for (int i = 0; i < n; ++i) {

        // PRIVATIZATION / RACE COND PREVENTION
        // i is private, gravityOn() has its own local variables,
        // and threads write to separate spots in the results vector.

        parallel[i] = gravityOn(i, stars);
    }
    // implicit barrier: threads finish before we continue

    auto end = std::chrono::steady_clock::now();  //time recording end


    using Milliseconds = std::chrono::duration<double, std::milli>;

    double sequentialTime = Milliseconds(middle - start).count(); 
    double parallelTime = Milliseconds(end - middle).count();

    std::cout << "Particles: " << n << '\n';
    std::cout << "Max threads: " << omp_get_max_threads() << '\n';
    std::cout << "Sequential: " << sequentialTime << " ms\n";
    std::cout << "OpenMP: " << parallelTime << " ms\n";

    // SPEEDUP = original time / parallel time
    std::cout << "Speedup: " << sequentialTime / parallelTime << "x\n";

    return 0;
}
