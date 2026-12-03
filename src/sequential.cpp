
#include "gravity.h"
#include <chrono>
#include <iostream>

/*
Sequential baseline

Calculate gravity on every particle using one thread
Record the time and use the results as for the baseline

build: g++ -O2 -std=c++17 sequential.cpp -o sequential
run: ./sequential
 */

int main() {

    const int n = 1024;  // accoridng to solo project instructions

    std::vector<Particle> stars = initializeParticles(n);

    // storage for calculated accelerations
    std::vector<Acceleration> sequential(n);

    auto start = std::chrono::steady_clock::now();


    // ALL-PAIRS DIRECT SUMMATION O(N^2)
    // This loop goes through every particle, and gravityOn()
    // has another loop that goes through all the other particles.
    // This outer loop is what will be parallelized

    for (int i = 0; i < n; ++i) {
        sequential[i] = gravityOn(i, stars);
    }


    auto end = std::chrono::steady_clock::now();

    // get elapsed time in milliseconds
    double time = std::chrono::duration<double, std::milli>
                  (end - start).count();

    // use all calculated results so they aren't unused due to -02 flag *QUESTION*
    double checksum = 0;
    for (const auto& a : sequential) {
        checksum += std::abs(a.x) + std::abs(a.y) + std::abs(a.z);
    }

    std::cout << "Particles: " << n << '\n';
    std::cout << "Sequential: " << time << " ms\n";
    std::cout << "Checksum: " << checksum << '\n';

    return 0;
}
