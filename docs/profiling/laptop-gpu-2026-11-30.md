# GPU test results: laptop, 2026-11-30

All results from testing the CUDA backend end to end on the RTX 5060 laptop: kernel correctness, kernel speed, mixed CPU+GPU MPI, the GPU image, Swarm GPU scheduling and fault F1 on the GPU worker. Raw benchmark rows are in `bench/results/laptop.csv`; the fault timestamp is in `bench/results/faults.csv`.

## Setup

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, compute capability 12.0, driver 591.44 |
| CPU | 16 hardware threads |
| Build | Inside `nvidia/cuda:12.8.1-devel-ubuntu24.04` (GCC 13), `-DCMAKE_CUDA_ARCHITECTURES=120` (later `"86;120"`) |
| Docker | Docker Desktop, Engine 29.9.3, WSL2 integration |
| Kernel config | Block size 256 unless stated |

A native WSL build was not possible: WSL Ubuntu 26.04 ships glibc 2.43, whose `rsqrt`/`rsqrtf` declarations conflict with CUDA 13.0's `math_functions.h`. All numbers therefore come from containers.

## Correctness

| Test | Result |
| --- | --- |
| cuda vs omp, N = 2048, 100 steps | MATCH, rel. error 6.77e-8, max position error 6.7e-7 |
| cuda vs omp, N = 20k, 200 steps | MATCH, rel. error 1.9e-7 |
| Energy drift, cuda, N = 2048, 100 steps | -3.524e-8 (seq -3.46e-8, omp -3.72e-8 in `notes.md`) |
| Mixed MPI (1 omp + 1 cuda rank) vs omp, N = 20k, 200 steps | MATCH, rel. error 1.9e-7 |
| Swarm F1 on GPU worker: resumed run vs uninterrupted, N = 20k, 20k steps | Error 0 (bitwise identical) |

## Kernel speed

From `bench/results/laptop.csv`, 20 timed steps each.

| N | omp 8 thr (ms) | omp 16 thr (ms) | cuda (ms) | cuda interactions/s | cuda vs omp 16 thr |
| --- | --- | --- | --- | --- | --- |
| 2,000 | 0.293 | 0.186 | 0.180 | 2.35e10 | 1.0× |
| 5,000 | 1.768 | 1.005 | 0.381 | 6.86e10 | 2.6× |
| 10,000 | 7.201 | 3.980 | 0.606 | 1.75e11 | 6.6× |
| 20,000 | 26.313 | 18.762 | 1.672 | 2.50e11 | 11.2× |
| 50,000 | 146.442 | 101.457 | 7.943 | 3.22e11 | 12.8× |
| 100,000 | 606.482 | 443.369 | 29.002 | 3.59e11 (7.18 TFLOP/s) | 15.3× |

- omp at 16 threads sustains 2.2e10 to 2.6e10 interactions/s; SMT gives 1.4× to 1.8× over 8 threads.
- At small N the GPU is underused (N = 2000 launches only 8 blocks of 256), so fixed per-step copy and launch costs dominate. This is an Amdahl-style effect worth showing in the report.
- N = 200k (earlier run, not in the CSV): omp 16 thr 1727 ms, cuda 116 to 143 ms (12× to 15×). The first run is slower while the GPU clocks ramp up; use more steps or a warmup for final figures.

### Block size sweep (N = 200k, force time)

| Block size | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- |
| force_ms | 115.1 | 114.9 | 114.0 | 115.6 |

Block size makes no meaningful difference; 256 stays the default.

## Mixed CPU + GPU MPI on one laptop

| N | Mixed step (ms) | cuda alone (ms) | Notes |
| --- | --- | --- | --- |
| 20k, 200 steps | 2.595 (comm 1.009) | 1.756 | Calibration gave the GPU 63% of particles; rebalances at steps 20 and 60 moved it to 94.3% |
| 100k, 60 steps | 49.598 (comm 16.1) | 29.002 | CPU share 16.7k → 10.0k → 6.3k particles (ideal ≈ 5.9k); not fully converged in 60 steps |

- The startup calibration (sample of min(N, 8192) particles) underestimates the GPU, because the GPU is underused at that size. Rebalancing corrects it, and results stay correct.
- On a single machine, adding the CPU to the GPU is slower than the GPU alone: the CPU's share of the work saves less time than the communication and synchronisation cost.
- The summary line of a mixed run reports rank 0's backend (`backend=omp`), not both.

## Container and Swarm

| | Result |
| --- | --- |
| GPU image `nbody-gpu` (CUDA 12.8.1, arch 86 and 120), N = 50k, 50 steps | 7.216 ms per step vs 7.943 ms in the dev container: no measurable overhead |
| Swarm GPU scheduling (`NVIDIA-GPU` generic resource, Docker Desktop) | Works: a service reserving `NVIDIA-GPU=1` sees the RTX 5060 |
| Swarm stack, 1 GPU worker, N = 20k, 600 steps | 1.887 ms per step (compute 1.776 ms), 2.12e11 interactions/s, about 5.2 ms per checkpoint |

Docker Desktop settings needed for Swarm GPU scheduling (Settings → Docker Engine): `"default-runtime": "nvidia"` and `"node-generic-resources": ["NVIDIA-GPU=<GPU UUID>"]`.

## Fault F1 on the GPU worker (run 1)

N = 20k, 20k steps, checkpoint every 500 steps; `docker kill` on the `nbody_worker-gpu` container just after step 5000.

| Event | Time after kill |
| --- | --- |
| mpirun exits (code 205) | +0.27 s |
| Replacement worker seen | +4.05 s |
| Old worker marked lost | +4.77 s |
| Relaunch | +9.78 s |
| Resume from step 5000 | +10.95 s |
| First progress after resume | +11.18 s |

- 110 steps lost (last progress 5110, resumed at 5000).
- Final state bitwise identical to an uninterrupted run.
- Step time after recovery unchanged (1.806 ms).
- Recovery time matches the CPU F1 (10.70 s) and is dominated by the two 5 s waits (`DEAD_AFTER` + `SETTLE`).

## Notes on the data

- `laptop.csv` mixes two row formats: rows 1–12 and 14–19 are `nbody-headless` output; row 13 (`mixed-100k`) is `nbody-mpi` output with different columns. Split rows by label when analysing.
- The `threads` column on cuda rows is meaningless.
- `ckpt_ms` in `nbody-mpi` output is the total for the run, not per checkpoint. Any figure quoted as "ms per checkpoint" from that field needs dividing by the number of checkpoints.
- No native (non-container) CUDA number exists for this laptop, so a bare-metal vs container comparison isn't available here.
