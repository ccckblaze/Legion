// AC922: §48 fifth probe.  Four probes cleared the spill mapping itself: every default-kind, typed,
// peer, async and captured copy of the exact crashed shape (3 GiB needed against 1,365 MiB free)
// succeeds on this driver, so "the buffer is part VRAM, part host" cannot be what returned
// `cudaMemcpy: invalid argument`.  What is left is the lifetime: a captured graph stores raw
// addresses, and spill buffers are reallocated as the load tries cache sizes
// (src/residency/cuda/spill.rs, the "Reallocated with every cache size" comment), while the crashed
// arm additionally ran --prompt-graphs, whose cached copy nodes outlive such a range.  So: capture a
// copy, retire the source mapping, replay.  The error TEXT decides: `invalid argument` = the driver
// validating a dead address at launch (the crash's signature), `illegal memory access` = the copy
// engine faulting on a live-but-unbacked page (a different bug).
//
// build: /usr/local/cuda-12.4/bin/nvcc -O2 -arch=compute_70 -o spillcopy5 spillcopy5.cu -lcuda
// run:   CUDA_VISIBLE_DEVICES=<idle card> ./spillcopy5 [total_bytes] [vram_bytes]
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
            printf("  %-58s SETUP-FAIL %s\n", #x, s_ ? s_ : "?");              \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static void say(const char *what, cudaError_t e) {
    printf("  %-58s %s\n", what, e == cudaSuccess ? "ok" : cudaGetErrorString(e));
}
static void sayd(const char *what, CUresult r) {
    const char *s = nullptr;
    if (r != CUDA_SUCCESS) cuGetErrorString(r, &s);
    printf("  %-58s %s\n", what, r == CUDA_SUCCESS ? "ok" : (s ? s : "driver error"));
}

/// Capture `bytes` of copy src -> dst on stream `s` into an executable graph.
static void capture(cudaStream_t s, CUdeviceptr dst, CUdeviceptr src, size_t bytes, cudaGraphExec_t *ge) {
    cudaGraph_t g;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        printf("  begin capture FAILED\n");
        return;
    }
    cudaMemcpyAsync((void *)dst, (const void *)src, bytes, cudaMemcpyDefault, s);
    if (cudaStreamEndCapture(s, &g) != cudaSuccess) { printf("  end capture FAILED\n"); return; }
    if (cudaGraphInstantiate(ge, g, nullptr, nullptr, 0) != cudaSuccess)
        printf("  instantiate FAILED\n");
    cudaGraphDestroy(g);
}

int main(int argc, char **argv) {
    size_t total = argc > 1 ? (size_t)atoll(argv[1]) : (1024ull << 20);
    size_t vram_ask = argc > 2 ? (size_t)atoll(argv[2]) : (512ull << 20);
    CK(cuInit(0));
    CUdevice cd;
    CK(cuDeviceGet(&cd, 0));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, cd));
    CK(cuCtxSetCurrent(ctx));

    CUmemAllocationProp dp = {};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    dp.location.id = 0;
    size_t gran = 0;
    CK(cuMemGetAllocationGranularity(&gran, &dp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t vram_bytes = vram_ask / gran * gran;
    if (vram_bytes >= total) vram_bytes = total - gran;
    size_t host_bytes = total - vram_bytes;

    CUdeviceptr va = 0, dst = 0;
    CK(cuMemAddressReserve(&va, total, gran, 0, 0));
    CUmemGenericAllocationHandle vh = 0, hh = 0;
    CK(cuMemCreate(&vh, vram_bytes, &dp, 0));
    CUmemAllocationProp hp = {};
    hp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    hp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    CK(cuDeviceGetAttribute(&hp.location.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd));
    CK(cuMemCreate(&hh, host_bytes, &hp, 0));
    CK(cuMemMap(va, vram_bytes, 0, vh, 0));
    CK(cuMemMap(va + vram_bytes, host_bytes, 0, hh, 0));
    CUmemAccessDesc ad[1] = {};
    ad[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad[0].location.id = 0;
    ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CK(cuMemSetAccess(va, total, ad, 1));
    CK(cuMemAlloc(&dst, 8u << 20));

    cudaStream_t s;
    say("create stream", cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t win = 1u << 20;

    // A. a live spill range: capture, replay.
    cudaGraphExec_t ge = nullptr;
    capture(s, dst, va + vram_bytes - win / 2, win, &ge);
    say("A replay with the mapping live", cudaGraphLaunch(ge, s));
    say("  ... completed", cudaStreamSynchronize(s));
    // B. the same graph after the range is retired the way a realloc retires it: unmap, release,
    // free the address.  This is the lifetime the cached prompt graph would see.
    sayd("unmap the whole range", cuMemUnmap(va, total));
    sayd("release the VRAM handle", cuMemRelease(vh));
    sayd("release the host handle", cuMemRelease(hh));
    sayd("return the address space", cuMemAddressFree(va, total));
    say("B replay of the stale graph", cudaGraphLaunch(ge, s));
    say("  ... completed", cudaStreamSynchronize(s));
    sayd("C plain typed copy on the stale address", cuMemcpyAsync(dst, va + vram_bytes - win / 2, win, nullptr));
    sayd("  ... completed", cuCtxSynchronize());
    if (ge) cudaGraphExecDestroy(ge);
    printf("done\n");
    return 0;
}
