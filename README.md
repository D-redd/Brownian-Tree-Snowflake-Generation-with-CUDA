Overview

This project investigates the parallelization and performance of a Diffusion-Limited Aggregation (DLA) snowflake generation algorithm across multiple computing platforms and parallel programming models.

The implementation explores and compares:

Serial CPU execution

CPU parallelization using:

OpenMP

Intel TBB

Intel Cilk

GPU acceleration using CUDA on:

A local RTX 3080 GPU

An HPC cluster GPU

The goal is to evaluate scalability, performance, and architectural impact across different parallel paradigms and hardware.

Build Instructions:

nvcc -O3 -std=c++17 snowflake_cuda.cu -o snowflake_cuda


Running the Code:

./snowflake_cuda --workers 256 --tpb 128 --width 2048 --height 2048 --target 200000 //parameters can be modified

CUDA (HPC Cluster using Slurm):

sbatch run_cuda_cluster.slurm

Profiling

Profiling was performed using NVIDIA Nsight Systems, confirming:

High GPU utilization

Minimal CPU bottlenecks

Kernel execution dominates total runtime

Example: nsys profile -o snowflake_profile ./snowflake_cuda

