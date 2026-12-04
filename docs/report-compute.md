# Compute: Baseline Profiling and Kernel Optimization

## 1. Baseline Profiling

### Where the program spends its time

Before speeding anything up, we measured where the original sequential program actually spends its time. We used gprof, a profiler that samples the program while it runs and reports how much time each function takes. We ran the sequential version with 20,000 particles for 5 steps, once on a Mac and once on a x86 laptop(AMD Ryzen 7 250).

On both machines, one function, `forcesSequential`, took 100% of the run time. Each call took 373 ms on the Mac and 1.05 s on the x86 laptop. Everything else, like setting up the particles and moving them forward each step, was too fast for gprof to even measure.
 
This makes sense for an N-body simulation: every particle pulls on every other particle, so the force calculation does N × N work, while everything else only does N work. With 20,000 particles, that is 400 million force calculations per step. This told us that the force calculation was the only part worth parallelizing, so all of the kernel work focused on it.

### Checking that the results stay correct

A faster version is only useful if it still gives the right answer. We checked this two ways:

- **Comparing positions:** after running the same simulation with different versions, 'nbody-compare' checks that the final particle positions agree. The OpenMP and CUDA versions both matched the sequential version.
- **Energy:** in a real physical system, total energy should stay almost constant. Over 100 steps with 2,048 particles, the energy changed by only about 0.000003% in every version:
 
| Version | Energy drift |
| --- | --- |
| Sequential | -3.461e-08 |
| OpenMP | -3.720e-08 |
| CUDA | -3.524e-08 |
 
All three drift by the same tiny amount, so the parallel versions keep the physics correct. The small differences come from the computer adding numbers in a different order, not from a bug.

### Memory use

We also checked whether memory could become a limit:

| Data | Bytes per particle |
| --- | --- |
| Particle state on the CPU (position, velocity, acceleration) | 48 |
| Extra arrays used by the OpenMP version | 16 |
| **Total on the CPU** | **64** |
| On the GPU (positions and accelerations) | 32 |
| Sent between machines each step by MPI | 16 |

Even with 1,000,000 particles, the program needs only about 64 MB on the CPU and 32 MB on the GPU, and the RTX 5060 has 8 GB. So memory is not the problem; the amount of computation is.

## 2. Kernel optimization

### How the CUDA Kernel works

A GPU has thousands of small cores that can work at the same time, which fits the force calculation well because each particle's force can be computed on its own. Our CUDA kernel (`core/src/forces_cuda.cu`) gives each particle its own GPU thread. A few design choices make it fast:
 
- **Shared memory (tiling):** the GPU's main memory is slow compared to its cores. Instead of every thread reading every particle from main memory, each group of threads (a "block") loads a chunk of particles into a small, fast shared memory once, and every thread in the block reuses that chunk. This cuts main-memory reads by about the size of the block.
- **Fast math:** the force formula needs 1 / √(distance²). We use `rsqrtf`, which the GPU computes in a single fast instruction, instead of a square root followed by a division.
- **Reusing GPU memory:** memory on the GPU is set aside once and reused every step, only growing if the number of particles grows. This avoids the cost of allocating memory every step.
- **Copying back only what is needed:** when the particles are split across several machines with MPI, each GPU only copies back the particles it is responsible for.
- **Adjustable block size:** the number of threads per block can be changed with the `NBODY_CUDA_BLOCK` setting, which we used to test different sizes.

### Speedup ladder

To show where each speedup comes from, we ran each version on the same laptop with 20,000 particles:

| Version | Time per step (ms) | Faster than sequential | Faster than the step before |
| --- | --- | --- | --- |
| Sequential | 1025.5 | 1× | - |
| OpenMP, 1 thread | 107.1 | 9.6× | 9.6× |
| OpenMP, 16 threads | 17.9 | 57× | 6.0× |
| CUDA (GPU) | 1.81 | 568× | 9.9× |

Each step up the ladder comes from a different kind of parallelism:

- **Sequential → OpenMP with 1 thread (9.6×):** this jump happens without any extra threads. The OpenMP version stores positions in separate x, y, z and mass arrays, which lets the CPU use vector (SIMD) instructions that do several calculations in one instruction. The sequential version is built with vectorization turned off, so it does one calculation at a time.
- **1 thread → 16 threads (6.0×):** the laptop has 8 physical cores, each running 2 threads. Spreading the work across all of them gives about 6× more.
- **16 threads → GPU (9.9×):** the GPU's thousands of cores give about another 10× on top of the fully used CPU.

Overall, the GPU version runs about 568 times faster than the original sequential program

### GPU vs CPU at different sizes

We compared the GPU against OpenMP with all 16 threads across different numbers of particles:

| Particles | OpenMP 16 threads (ms) | CUDA (ms) | GPU speedup |
| --- | --- | --- | --- |
| 2,000 | 0.186 | 0.180 | 1.0× |
| 5,000 | 1.005 | 0.381 | 2.6× |
| 10,000 | 3.980 | 0.606 | 6.6× |
| 20,000 | 18.762 | 1.672 | 11.2× |
| 50,000 | 101.457 | 7.943 | 12.8× |
| 100,000 | 443.369 | 29.002 | 15.3× |

The GPU's advantage grows with the number of particles, from no gain at 2,000 to 15x at 100,000. At 100,000 particles the GPU performs about 7.2 trillion floating-point operations per second, while the CPU stays around 0.5 trillion no matter the size. 

### Why the GPU doesn't help with few particles

Every step, the GPU version has to copy the particle positions to the GPU, run the kernel, and copy the results back. We timed each part separately

| Particles | Copy to GPU (ms) | Kernel (ms) | Copy back (ms) | Share spent in the kernel |
| --- | --- | --- | --- | --- |
| 2,000 | 0.176 | 0.092 | 0.138 | 23% |
| 100,000 | 0.455 | 29.591 | 0.922 | 96% |

With 2,000 particles, 77% of the GPU time is spent just copying data, and the actual calculation is tiny. There is also not enough work to keep the GPU busy: 2,000 particles fill only 8 blocks, while the GPU can run many more at once. With 100,000 particles, the calculation takes 96% of the time and the copies hardly matter.

So the GPU only pays off once there are enough particles to outweigh the fixed cost of copying data back and forth each step.

### Block size
 
We tested different numbers of threads per block with 200,000 particles:
 
| Threads per block | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- |
| Force time (ms) | 115.1 | 114.9 | 114.0 | 115.6 |
 
The difference is under 2%, so block size barely matters for this kernel. We kept 256 as the default.
 
### Running in a container
 
The GPU version also runs inside a Docker container for the Swarm cluster. The GPU container ran at 7.216 ms per step, against 7.943 ms in our development container, so running in Docker adds no measurable slowdown.
 
### Summary
 
- The force calculation is 100% of the original run time, so it was the only thing worth optimizing.
- Vectorization, multithreading and the GPU each add a large speedup, for 568× overall at 20,000 particles.
- The GPU is up to 15× faster than all 16 CPU threads, but only with enough particles; with few particles, copying data to and from the GPU takes most of the time.
- All versions give the same results and conserve energy equally well.
 