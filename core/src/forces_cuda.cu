/*
CUDA kernel. Each block loads a tile of positions into shared memory, every thread
accumulates its particle's acceleration from the tile, then the next tile is loaded.
Positions are copied to the GPU each call; only the owned slice [begin, end) is copied back.
*/

#include "forces.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

static void check(cudaError_t err, const char* what)
{
    if(err != cudaSuccess)
    {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

__global__ void forcesKernel(const float4* pos, int n, int begin, int end, float4* acc, float eps2, float G)
{
    extern __shared__ float4 tile[];
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    float4 pi = (i < end) ? pos[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    for(int start = 0; start < n; start += blockDim.x)
    {
        //Past the end of the array, use mass 0 so the extra entries add nothing
        int j = start + threadIdx.x;
        tile[threadIdx.x] = (j < n) ? pos[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();

        #pragma unroll 8
        for(int k = 0; k < blockDim.x; k++)
        {
            float4 pj = tile[k];
            float dx = pj.x - pi.x;
            float dy = pj.y - pi.y;
            float dz = pj.z - pi.z;
            float inv = rsqrtf(dx * dx + dy * dy + dz * dz + eps2);
            float s = pj.w * inv * inv * inv;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
        }
        __syncthreads();
    }

    if(i < end)
    {
        acc[i] = make_float4(G * ax, G * ay, G * az, 0.0f);
    }
}

bool initializeCuda(KernelResources& resources)
{
    int devices = 0;
    if(cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        fprintf(stderr, "No CUDA device found\n");
        return false;
    }
    //Block size for the sweep, e.g. NBODY_CUDA_BLOCK=128 (default 256)
    const char* block = getenv("NBODY_CUDA_BLOCK");
    if(block != nullptr)
    {
        //only accept a block size CUDA allows (1-1024), otherwise keep the default
        int size = atoi(block);
        if(size > 0 && size <= 1024)
        {
            resources.blockSize = size;
        }
        else
        {
            fprintf(stderr, "Ignoring NBODY_CUDA_BLOCK=%s, using %d\n", block, resources.blockSize);
        }
    }
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    fprintf(stderr, "CUDA device: %s, block size %d\n", prop.name, resources.blockSize);
    return true;
}

void releaseCuda(KernelResources& resources)
{
    cudaFree(resources.devPos);
    cudaFree(resources.devAcc);
    resources.devPos = nullptr;
    resources.devAcc = nullptr;
    resources.capacity = 0;
}

void forcesCuda(KernelResources& resources, const Vec4* pos, int n, int begin, int end,
                Vec4* acc, const SimParams& params)
{
    int count = end - begin;
    if(count <= 0)
    {
        return;
    }

    //GPU buffers are kept between calls and only grown when n gets bigger
    if(n > resources.capacity)
    {
        releaseCuda(resources);
        check(cudaMalloc(&resources.devPos, sizeof(Vec4) * n), "cudaMalloc positions");
        check(cudaMalloc(&resources.devAcc, sizeof(Vec4) * n), "cudaMalloc accelerations");
        resources.capacity = n;
    }

    check(cudaMemcpy(resources.devPos, pos, sizeof(Vec4) * n, cudaMemcpyHostToDevice), "copy positions");

    int threads = resources.blockSize;
    int blocks = (count + threads - 1) / threads;
    forcesKernel<<<blocks, threads, sizeof(float4) * threads>>>(
        reinterpret_cast<const float4*>(resources.devPos), n, begin, end,
        reinterpret_cast<float4*>(resources.devAcc), params.eps2, params.G);
    check(cudaGetLastError(), "forcesKernel launch");

    check(cudaMemcpy(acc + begin, resources.devAcc + begin, sizeof(Vec4) * count, cudaMemcpyDeviceToHost), "copy accelerations");
}