// AC922: why does a step compute buffer that spills into host memory die at `cudaMemcpy:
// invalid argument`?  src/residency/cuda/spill.rs maps a VRAM part and a pinned host-NUMA part
// back to back in one virtual range, so ggml sees a single buffer whose bytes are backed by two
// different allocation handles.  src/residency/cuda.rs `copy_now()` (called from the long
// dataflow's residual hand-off, src/model/core/exec/dataflow.rs) copies with the *runtime* API
// and kind `cudaMemcpyDefault`, which infers the direction from the pointers - and pointer
// classification is exactly what a range crossing that internal boundary cannot answer.
//
// This program decides between the two candidate mechanisms on one idle card, in seconds:
//   H1  a copy that straddles the boundary fails, while the driver API (cuMemcpyAsync, which
//       walks the page tables instead of classifying pointers) succeeds -> fix copy_now.
//   H2  any copy touching the host-mapped part fails on POWER9 (the pinned pages sit above the
//       V100's DMA window, as spill.rs documents for the all-host corner) -> the spill path must
//       never carry a dataflow copy; keep the prompt's compute room (no spill at all).
// It also checks whether a kernel can *read* the host part (the ATS path), which is the property
// the spilled step relies on.
//
// build: nvcc -O2 -arch=compute_70 -o spillcopy spillcopy.cu -lcuda
// run:   CUDA_VISIBLE_DEVICES=<idle card> ./spillcopy [bytes] [split] [node]
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                  \
    do {                                                                       \
        CUresult r_ = (x);                                                     \
        if (r_ != CUDA_SUCCESS) {                                              \
            const char *s_ = nullptr;                                          \
            cuGetErrorString(r_, &s_);                                         \
            printf("  %-58s DRIVER-FAIL %s\n", #x, s_ ? s_ : "?");             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

/// Report one attempt's result rather than stopping the run: the point is which attempts fail.
static void try_runtime(const char *what, cudaError_t e) {
    printf("  %-58s %s\n", what, e == cudaSuccess ? "ok" : cudaGetErrorString(e));
}
static void try_driver(const char *what, CUresult r) {
    const char *s = nullptr;
    if (r != CUDA_SUCCESS) cuGetErrorString(r, &s);
    printf("  %-58s %s\n", what, r == CUDA_SUCCESS ? "ok" : (s ? s : "driver error"));
}

#define RK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            printf("  %-58s RUNTIME-FAIL %s\n", #x, cudaGetErrorString(e_));    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

__global__ void touch(const unsigned char *p, size_t n, unsigned long long *out) {
    unsigned long long acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        acc += p[i];
    if (acc) atomicAdd(out, acc);
}

int main(int argc, char **argv) {
    size_t total = argc > 1 ? (size_t)atoll(argv[1]) : (256u << 20);
    size_t split = argc > 2 ? (size_t)atoll(argv[2]) : (total / 2);
    int node = argc > 3 ? atoi(argv[3]) : 0;
    int dev = 0;

    CK(cuInit(0));
    CUdevice cd;
    CK(cuDeviceGet(&cd, dev));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, cd));
    CK(cuCtxSetCurrent(ctx));

    int node_of_dev = -1;
    CK(cuDeviceGetAttribute(&node_of_dev, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd));
    int multi_node = 0;
    CK(cuDeviceGetAttribute(&multi_node, CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD, cd));
    printf("device=%d numa_of_device=%d host_part_on_node=%d bytes=%zu split=%zu\n", dev,
           node_of_dev, node, total, split);

    CUdeviceptr gran_ptr = 0;
    CUmemAllocationProp dp = {};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    dp.location.id = dev;
    size_t gran = 0;
    CK(cuMemGetAllocationGranularity(&gran, &dp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    split = split / gran * gran;
    size_t host_bytes = total - split;
    printf("granularity=%zu -> vram_part=%zu host_part=%zu\n", gran, split, host_bytes);

    CUdeviceptr va = 0;
    CK(cuMemAddressReserve(&va, total, gran, 0, 0));

    CUmemAllocationHandleType handles = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    (void)handles;
    CUmemGenericAllocationHandle vh = 0, hh = 0;
    CK(cuMemCreate(&vh, split, &dp, 0));
    CUmemAllocationProp hp = {};
    hp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    hp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    hp.location.id = node;
    CK(cuMemCreate(&hh, host_bytes, &hp, 0));
    CK(cuMemMap(va, split, 0, vh, 0));
    CK(cuMemMap(va + split, host_bytes, 0, hh, 0));

    CUmemAccessDesc ad[2] = {};
    ad[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad[0].location.id = dev;
    ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ad[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    ad[1].location.id = node;
    ad[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CK(cuMemSetAccess(va, total, ad, node == node_of_dev ? 1 : 2));

    // What does the runtime think these pointers are?  H1 predicts the pair below disagrees.
    struct { const char *name; CUdeviceptr p; } probes[] = {
        {"pointer in the VRAM part", va + 4096},
        {"pointer in the host part", va + split + 4096},
    };
    for (auto &pr : probes) {
        CUmemorytype mt = (CUmemorytype)0;
        size_t sz = 0;
        CUresult r = cuPointerGetAttribute(&mt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, pr.p);
        CUresult r2 = cuPointerGetAttribute(&sz, CU_POINTER_ATTRIBUTE_RANGE_SIZE, pr.p);
        printf("  %-58s %s type=%u range=%llu%s\n", pr.name,
               r == CUDA_SUCCESS ? "classified" : "NOT CLASSIFIED", (unsigned)mt,
               (unsigned long long)sz, r2 == CUDA_SUCCESS ? "" : " (range: fail)");
    }

    unsigned long long *dout = nullptr;
    RK(cudaMalloc((void **)&dout, 8));
    const size_t win = 1u << 20;
    // cuMemAddressReserve wants a size that is a whole number of granules (1 MiB is not, on a
    // 2 MiB granularity), so round the window up and reserve two of them.
    const size_t w2 = (win + gran - 1) / gran * gran;

    // 1. A kernel reading each part: does the device reach the pinned host pages at all?
    touch<<<32, 256>>>((const unsigned char *)va, split, dout);
    try_runtime("kernel reads the VRAM part", cudaDeviceSynchronize());
    touch<<<32, 256>>>((const unsigned char *)(va + split), host_bytes, dout);
    try_runtime("kernel reads the host part (ATS)", cudaDeviceSynchronize());

    // 2. Copies inside one part, then across the boundary, with both APIs.
    CUdeviceptr dst = 0;
    CK(cuMemAddressReserve(&dst, 2 * w2, gran, 0, 0));
    CUmemGenericAllocationHandle dh = 0;
    CK(cuMemCreate(&dh, 2 * w2, &dp, 0));
    CK(cuMemMap(dst, 2 * w2, 0, dh, 0));
    CK(cuMemSetAccess(dst, 2 * w2, ad, 1));

    try_runtime("cudaMemcpy default, source inside VRAM part",
                cudaMemcpy((void *)dst, (const void *)va, win, cudaMemcpyDefault));
    try_runtime("cudaMemcpy default, source inside host part",
                cudaMemcpy((void *)dst, (const void *)(va + split), win, cudaMemcpyDefault));
    try_runtime("cudaMemcpy default, source STRADDLES the boundary",
                cudaMemcpy((void *)dst, (const void *)(va + split - win / 2), win,
                           cudaMemcpyDefault));
    try_runtime("cudaMemcpy default, STRADDLING, explicit DeviceToDevice",
                cudaMemcpy((void *)dst, (const void *)(va + split - win / 2), win,
                           cudaMemcpyDeviceToDevice));
    try_driver("cuMemcpyAsync driver, source STRADDLES the boundary",
               cuMemcpyAsync(dst, va + split - win / 2, win, nullptr));
    try_driver("  ... and the driver copy completed", cuCtxSynchronize());
    try_driver("cuMemsetD8 across the boundary",
               cuMemsetD8(va + split - win / 2, 7, win));
    try_runtime("cudaMemset across the boundary",
                cudaMemset((void *)(va + split - win / 2), 7, win));

    printf("done\n");
    return 0;
}
