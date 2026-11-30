# Baseline profiling notes

## Setup
- Machine: Docker container ubuntu:24.04 (arm64), 10 cores
- Code: nbody-headless from feat/cuda, Release build, -O3 -march=native -ffast-math
- Defaults: disk initial conditions, seed 23, dt = 0.0035, eps2 = 40

## Where the time goes (gprof)
- Command: nbody-headless --backend seq -n 20000 --steps 5 --warmup 0
- forcesSequential: 100% of run time (2.24 s of 2.24 s sampled, 373 ms per call)
- Everything else (initial conditions, leapfrog update): ~0%, below gprof's 0.01 s sampling resolution
- Full report: gprof_seq_n20000.txt
- perf not used: it doesn't work inside Docker Desktop on mac

## Correctness reference (energy)
- Command: nbody-headless --backend seq|omp -n 2048 --steps 100 --energy
- Seq rel_drift: -3.461e-08
- Omp rel_drift: -3.720e-08
- Both start from the same energy (-135.64029286), so Omp matches Seq

## First kernel timings (N = 2048, 100 steps, Mac container; final numbers come from an x86 machine)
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

- N = 1,000,000 needs about 64 MB on the CPU and 32 MB on the GPU, so memory is not the limit (3050 Ti has 4 GB)
- N = 200,000 sends about 3.2 MB per step over the network

## Nsight trace (Task 3, on B's laptop)
- To do

## Experiments (Task 9)
- To do