# Baseline profiling notes

## Setup
- Machine: Docker container ubuntu:24.04 (arm64), 10 cores
- x86 machine (gprof rerun, ladder, GPU split): laptop, AMD Ryzen 7 250 (8 cores, 16 threads), RTX 5060 Laptop GPU, in the nvidia/cuda:12.8.1-devel-ubuntu24.04 container
- Code: nbody-headless from feat/cuda, Release build, -O3 -march=native -ffast-math
- Defaults: disk initial conditions, seed 23, dt = 0.0035, eps2 = 40

## Where the time goes (gprof)
- Command: nbody-headless --backend seq -n 20000 --steps 5 --warmup 0
- forcesSequential: 100% of run time (2.24 s of 2.24 s sampled, 373 ms per call)
- Everything else (initial conditions, leapfrog update): ~0%, below gprof's 0.01 s sampling resolution
- Full report: gprof_seq_n20000.txt
- perf not used: it doesn't work inside Docker Desktop on mac
- x86 rerun (same command): forcesSequential 100% of run time (6.28s of 6.28s sampled, 1.05s per call)
- Full x86 report: gprof_seq_n20000_x86.txt

## Correctness reference (energy)
- Command: nbody-headless --backend seq|omp -n 2048 --steps 100 --energy
- Seq rel_drift: -3.461e-08
- Omp rel_drift: -3.720e-08
- Both start from the same energy (-135.64029286), so Omp matches Seq

## First kernel timings (N = 2048, 100 steps, Mac container; x86 numbers in the speedup ladder below)
| Backend | step ms | GFLOP/s | Speedup |
| --- | --- | --- | --- |
| Seq | 4.029 | 20.84 | 1x |
| Omp, 10 threads | 0.504 | 170.01 | 8.0x |

## Memory per particle
| Data | Bytes |
| --- | --- |
| SimState: pos + vel + acc (3 x 16 B) | 48 |
| OpenMP kernel x/y/z/m copies (4 x 4 B) | 16 |
| Total on the CPU | 64 |
| CUDA kernel on the GPU: positions + accelerations (2 x 16 B) | 32 |
| Sent per step by MPI_Allgatherv (positions only) | 16 |

- N = 1,000,000 needs about 64 MB on the CPU and 32 MB on the GPU, so memory is not the limit (the RTX 5060 Laptop GPU used for testing has 8 GB)
- N = 200,000 sends about 3.2 MB per step over the network

## Nsight trace (Task 3, on B's laptop)
- Nsight Systems ran but recorded no CUDA trace data inside the Docker Desktop container on WSL, so the split was measured with CUDA events around each part of forcesCuda (this implementation was temporary, to not slow down the CUDA times)
- Commands: nbody-headless --backend cuda -n 2000|100000 --steps 20, average ms per call

| N | copy in | kernel | copy out | kernel share |
| --- | --- | --- | --- | --- |
| 2,000 | 0.176 | 0.092 | 0.138 | 23% |
| 100,000 | 0.455 | 29.591 | 0.922 | 96% |

- At small N the copies take 77% of the GPU time, which is why cuda only ties omp at N = 2000
- At large N the kernel is 96% of the time, so the copies don't matter
- The event timers add overhead, so these numbers are for the split only; speed figures are in Experiments

## Experiments (Task 9)
RTX 5060 Laptop GPU (compute capability 12.0, driver 591.44), 16 hardware threads.
All runs in containers (nvidia/cuda:12.8.1-devel-ubuntu24.04, GCC 13), block size 256, 20 timed steps.
Raw rows: bench/results/laptop.csv. Full test report: laptop-gpu-2026-11-30.md

### CUDA vs OpenMP (ms per step)
| N | omp 8 thr | omp 16 thr | cuda | cuda vs omp 16 |
| --- | --- | --- | --- | --- |
| 2,000 | 0.293 | 0.186 | 0.180 | 1.0x |
| 5,000 | 1.768 | 1.005 | 0.381 | 2.6x |
| 10,000 | 7.201 | 3.980 | 0.606 | 6.6x |
| 20,000 | 26.313 | 18.762 | 1.672 | 11.2x |
| 50,000 | 146.442 | 101.457 | 7.943 | 12.8x |
| 100,000 | 606.482 | 443.369 | 29.002 | 15.3x |

- cuda reaches 3.59e11 interactions/s (7.18 TFLOP/s) at N = 100k; omp 16 threads stays at 2.2e10 to 2.6e10
- At small N the GPU is underused (N = 2000 is only 8 blocks of 256), so per-step copies and launch cost dominate
- SMT: 16 threads is 1.4x to 1.8x faster than 8

### Correctness on the GPU
- cuda vs omp, N = 2048, 100 steps: MATCH (rel. error 6.77e-8)
- cuda vs omp, N = 20k, 200 steps: MATCH (rel. error 1.9e-7)
- Energy drift, cuda, N = 2048, 100 steps: -3.524e-08 (seq -3.461e-08, omp -3.720e-08)

### Block size sweep (N = 200k, force ms)
| 64 | 128 | 256 | 512 |
| --- | --- | --- | --- |
| 115.1 | 114.9 | 114.0 | 115.6 |

- No meaningful difference; 256 stays the default

### GPU container overhead
- nbody-gpu image vs dev container, N = 50k: 7.216 ms vs 7.943 ms per step, so no measurable overhead
- No bare-metal CUDA number: a native WSL build failed (glibc 2.43 conflicts with CUDA's math_functions.h)

### Mixed CPU + GPU (2 MPI ranks, one laptop)
| N | mixed (ms) | cuda alone (ms) |
| --- | --- | --- |
| 20k | 2.595 | 1.756 |
| 100k | 49.598 | 29.002 |

- Results MATCH, but adding the CPU rank is slower than the GPU alone: communication costs more than the CPU's share saves
- Startup calibration underestimates the GPU (calibration sample is too small for it); rebalancing moves the GPU from 63% to 94% of particles

### Speedup ladder (N = 20000, laptop, 20 steps)
| Step | ms/step | vs seq | vs previous |
| --- | --- | --- | --- |
| seq | 1025.537 | 1x | - |
| omp, 1 thread | 107.129 | 9.6x | 9.6x |
| omp, 16 threads | 17.867 | 57x | 6.0x |
| cuda | 1.806 | 568x | 9.9x |

- omp with 1 thread is 9.6x faster than seq because seq is built with -fno-tree-vectorize while omp's x/y/z/m arrrays get SIMD vectorization
- 16 threads on 8 cores gives 6.0x over 1 thread
- Raw rows: bench/results/ladder.csv