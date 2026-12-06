# CS 472 Project 1 — N-Body Gravity

Individual Project by Lily Kate McConnell

## What it does

- Solo project scope — sequential baseline, OpenMP loop, basic 1D CUDA kernel, and simple MPI run.
- All four versions use **1,024 stars**, within the solo range of 1,000–2,048. Each run starts with the same 3D grid, spacing of 0.1, and mass of 1 per star.
- For each star, add up the gravitational pull from every other star. The result is its total acceleration in the x, y, and z directions.
- There are two loops. The outer loop picks the star to work on. The inner loop goes through all the stars that could pull on it. Work grows as **O(N²)**, so doubling the number of stars gives about four times the work.
- This program computes one set of accelerations from fixed positions. A moving simulation would use those accelerations to update velocities and positions and then repeat.

## Files in `src/`

| File | What it does |
| --- | --- |
| `gravity.h` | Defines a particle (position and mass) and an acceleration (x, y, z). `initializeParticles()` makes the grid. `gravityOn()` calculates the acceleration of one particle on the CPU. |
| `sequential.cpp` | Runs the outer loop on one CPU thread. Prints the loop time and a checksum of the results. |
| `openmp.cpp` | Runs the same loop with several CPU threads sharing the stars vector. Each thread writes to its own result slots. Prints both loop times and checks the results against the sequential loop. |
| `cuda.cu` | Sends the stars to the GPU and launches one thread per particle. Each thread adds up the pulls for its particle. The CPU copies the results back and checks them against the sequential loop. |
| `mpi.cpp` | Splits the outer loop into chunks across separate processes called ranks. Each rank makes its own copy of the same grid. Rank 0 gathers the computed accelerations in particle order and checks them. |

## Gravity math

- Subtract the positions to get the direction from one star to another. Skip the star itself.
- Use Newton's gravity with **G = 1**. We're computing acceleration, so the mass of the star being pulled cancels out. The mass of the star doing the pulling still matters.
- Add **0.01²** to the squared distance (Plummer softening). This keeps the calculation from dividing by zero or getting extremely large when stars are close together.
- The CPU versions call `gravityOn()`. The CUDA kernel uses the same math with GPU arrays.

## Build and run

Run the commands from the repo root, starting with:

```bash
cd src
```

### Sequential

```bash
g++ -O2 -std=c++17 sequential.cpp -o sequential
./sequential
```

- Prints the number of particles, time in milliseconds, and checksum.
- The checksum adds up the absolute values of all x, y, and z results. The MPI version prints the same kind of checksum.

### OpenMP

Use a compiler with OpenMP support, such as `g++` on the Ubuntu lab machine.

```bash
g++ -O2 -std=c++17 -fopenmp openmp.cpp -o openmp
OMP_NUM_THREADS=4 ./openmp
```

- Change `4` to `1` or `2` to try different thread counts. The output shows the maximum thread count set for the run.
- The `parallel for` divides up the outer loop. Each loop iteration gets its own running total. All threads finish before the program reads the results.

### CUDA

Uses lab Ubuntu/WSL terminal with `nvcc` and an NVIDIA GPU.
`nvidia-smi` checks that the GPU is visible there.

```bash
nvcc -O2 -std=c++17 cuda.cu -o cuda_sim
./cuda_sim
```

- Uses 256 threads per block, so 1,024 stars launch 4 blocks. The guard at the start of the kernel skips any extra threads if the count changes.
- Prints the CPU time, GPU kernel time, and GPU time including both copies. The GPU timing starts after memory and event setup.
- The kernel indexing and memory copies follow the vector-add lab. The early return is also like the guard in the ray-tracing lab.

### MPI

Use an MPI install with `mpicxx` and `mpirun`. This example runs all ranks on the same machine.

```bash
mpicxx -O2 -std=c++17 mpi.cpp -o mpi_sim
mpirun -np 4 ./mpi_sim
```

- `-np 4` starts four processes. That gives each rank 256 stars to compute, with all 1,024 available to read.
- If the count doesn't divide evenly, the first few ranks each get one extra particle. Try `mpirun -np 3 ./mpi_sim` to see that setup run.
- `MPI_Gatherv` puts x, y, and z values back together on rank 0 in the original particle order. Only rank 0 prints.
- MPI timing starts after the ranks line up at a barrier. It reports the slowest rank's time through its calculation and gather call. Startup, grid setup, and the sequential check are outside that time.

## Comparing runs

- Look for `Matches sequential: yes`. The three parallel versions compare all three components of every particle. Tiny CPU/GPU rounding differences are fine up to an absolute difference of `1e-8` per component.
- Use the same machine and particle count for each comparison. Keep 1,024 for a simple benchmark. To try 2,048, change `n` in all four programs and rebuild.
- Run each setup a few times and report the median in milliseconds. Try OpenMP with 1, 2, and 4 threads and MPI with 1, 2, and 4 ranks.
- **Speedup = sequential loop time ÷ parallel time.** OpenMP prints this directly. CUDA prints it with both copies included. For MPI, divide the standalone sequential time by the MPI time with gather.
- Record both CUDA times. Kernel time measures GPU computation. Time with transfers shows the cost of getting the data there and back.
- For a small grid, starting threads or moving data can take enough time that a parallel version is slower. A speedup under 1 means it ran slower for that setup.
