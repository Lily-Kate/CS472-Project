# CS472-Project

# Currently done: Core gravity logic, sequential baseline, OpenMP parallelization, CUDA planning
# To do: Implement CUDA and MPI, benchmark all four versions, and analyze performance




Short cuts 

*Ask about -02 Flag

building
#   g++-16 -O2 -std=c++17 -fopenmp openmp.cpp -o openmp
#   g++ -O2 -std=c++17 sequential.cpp -o sequential
#   vcc -O2 -std=c++17 cuda.cu -o cuda_sim

running
#   OMP_NUM_THREADS=4 ./openmp
#   OMP_NUM_THREADS=4 ./sequential
#   ./cuda_sim
