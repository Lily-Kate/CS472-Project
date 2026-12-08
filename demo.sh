#!/usr/bin/env bash
# AI Disclosure: Syntax generated to automate compiling and running in a
# a format good for live demo / visualization 
# MPI ranks and CUDA block sizes without modifying the original source files.
# Mac: bash demo.sh live
# Lab: bash demo.sh lab
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-help}
case "$mode" in
 live|lab|cpu|check) ;;
 *) echo 'bash demo.sh live | lab | cpu | check'; exit 0;;
esac
CXX=g++
if [[ $(uname -s) == Darwin ]]; then CXX=g++-16; fi
if [[ $mode == check ]]; then
 for tool in "$CXX" mpicxx mpirun nvcc nvidia-smi; do
   command -v "$tool" || echo "$tool unavailable"
 done
 echo 'CUDA tools needed only for lab.'
 exit 0
fi
for f in gravity.h sequential.cpp openmp.cpp mpi.cpp cuda.cu; do
 [[ -f src/$f ]] || { echo "Missing src/$f. Place demo.sh beside the src folder."; exit 1; }
done
D=$(mktemp -d)
trap 'rm -rf -- "$D"' EXIT
cp src/{gravity.h,sequential.cpp,openmp.cpp,mpi.cpp,cuda.cu} "$D/"
cd "$D"
echo 'Preparing the demo before the first prompt...'
for f in sequential openmp mpi; do
 sed -E 's/const int n = [0-9]+/const int n = 2048/' "$f.cpp" > "$f-2.cpp"
 grep -q 'const int n = 2048;' "$f-2.cpp" || exit 1
done
"$CXX" -O3 -std=c++17 sequential-2.cpp -o sequential
"$CXX" -O3 -std=c++17 -fopenmp openmp-2.cpp -o openmp
mpi=yes
if [[ $mode == cpu ]] || ! command -v mpicxx >/dev/null || ! command -v mpirun >/dev/null || ! mpicxx -O3 -std=c++17 mpi-2.cpp -o mpi_sim; then
 mpi=no
 echo 'CPU-only fallback: skipping MPI.'
fi
if [[ $mode == lab ]]; then
 command -v nvcc >/dev/null || { echo 'Missing nvcc. Use the CUDA lab WSL terminal.'; exit 1; }
 for pair in 1024:256 2048:256 2048:64; do
   n=${pair%:*}; b=${pair#*:}
   sed -E -e "s/const int n = [0-9]+/const int n = $n/" -e "s/threadsPerBlock = [0-9]+/threadsPerBlock = $b/" cuda.cu > variant.cu
   grep -q "const int n = $n;" variant.cu && grep -q "threadsPerBlock = $b;" variant.cu || exit 1
   nvcc -O3 -std=c++17 variant.cu -o "gpu${n}_$b"
 done
fi
step(){
 local title=$1; shift
 printf '\nNext: %s   |   Enter to run, q to quit ' "$title"
 read -r key || exit 0
 [[ $key != q ]] || exit 0
 if [[ -t 1 ]]; then printf '\033[2J\033[H'; fi
 printf '%s\n$ %s\n\n' "$title" "$*"
 if ! "$@"; then echo 'Run failed. Skip this timing.'; fi
}
export OMP_DYNAMIC=FALSE
step 'Sequential | 2048 stars' ./sequential
t=4
if [[ $mode == lab ]]; then t=8; else step 'OpenMP | 1 thread' env OMP_NUM_THREADS=1 ./openmp; fi
step "OpenMP | $t threads" env OMP_NUM_THREADS=$t ./openmp
if [[ $mpi == yes ]]; then step "MPI | $t ranks" mpirun -np "$t" ./mpi_sim; fi
if [[ $mode == lab ]]; then
 step 'CUDA | 1024 stars | 256 threads per block' ./gpu1024_256
 step 'CUDA | 2048 stars | 256 threads per block' ./gpu2048_256
 step 'CUDA | 2048 stars | 64 threads per block' ./gpu2048_64
fi
echo 'Demo finished.'
