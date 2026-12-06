#include "gravity.h"
#include <mpi.h>
#include <iostream>

/*
MPI (Message Passing Interface)

mpicxx -O2 -std=c++17 mpi.cpp -o mpi_sim
mpirun -np 4 ./mpi_sim

- Each process (rank) gets its own chunk of the outer loop.
- All ranks need all star positions to calculate gravity.
- Rank 0 gathers the results and checks them against sequential.
 */

int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int n = 1024;

    // positions come from the same grid on every rank
    // so we can make a local copy instead of sending it from rank 0
    std::vector<Particle> stars = initializeParticles(n);

    // divide the work into chunks, give out leftover particles one at a time
    // counts and offsets are in doubles (3 per acceleration)
    std::vector<int> counts(size), offsets(size);
    int nextOffset = 0;
    for (int r = 0; r < size; ++r) {
        int particles = n / size + (r < n % size ? 1 : 0);
        counts[r] = particles * 3;
        offsets[r] = nextOffset;
        nextOffset += counts[r];
    }

    int firstParticle = offsets[rank] / 3;
    int localParticles = counts[rank] / 3;
    std::vector<double> local(counts[rank]);
    std::vector<double> gathered(rank == 0 ? n * 3 : 0);

    // same starting point for timing as the MPI scaling activity
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (int i = 0; i < localParticles; ++i) {
        Acceleration a = gravityOn(firstParticle + i, stars);
        local[3 * i] = a.x;
        local[3 * i + 1] = a.y;
        local[3 * i + 2] = a.z;
    }

    // Gatherv allows chunks of different sizes and puts them back in order
    MPI_Gatherv(local.data(), counts[rank], MPI_DOUBLE,
                gathered.data(), counts.data(), offsets.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    double elapsed = MPI_Wtime() - start;
    double slowest = 0;
    MPI_Reduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int matches = 1;
    if (rank == 0) {
        double maxDifference = 0;
        double checksum = 0;
        const double tolerance = 1e-8;

        // check the results outside the timed part
        for (int i = 0; i < n; ++i) {
            Acceleration expected = gravityOn(i, stars);
            double dx = std::abs(expected.x - gathered[3 * i]);
            double dy = std::abs(expected.y - gathered[3 * i + 1]);
            double dz = std::abs(expected.z - gathered[3 * i + 2]);
            maxDifference = std::max({maxDifference, dx, dy, dz});
            if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) {
                matches = 0;
            }
            checksum += std::abs(gathered[3 * i]) + std::abs(gathered[3 * i + 1])
                      + std::abs(gathered[3 * i + 2]);
        }
        if (maxDifference > tolerance) matches = 0;

        std::cout << "Particles: " << n << '\n';
        std::cout << "MPI ranks: " << size << '\n';
        std::cout << "MPI with gather: " << slowest * 1000 << " ms\n";
        std::cout << "Checksum: " << checksum << '\n';
        std::cout << "Max difference: " << maxDifference << '\n';
        std::cout << "Matches sequential: " << (matches ? "yes" : "no") << '\n';
    }

    MPI_Bcast(&matches, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();

    return matches ? 0 : 1;
}
