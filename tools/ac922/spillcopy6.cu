// AC922: §48 sixth probe - the two axes the windows missed.  The engine's only site that labels a
// call "cudaMemcpy" is src/residency/cuda.rs `copy_now`, which copies `dst.nbytes()` at once - hundreds
// of MiB, not the 1-4 MiB windows spillcopy..5 tried - and the crashed step's buffer was 2,460 MiB
// mapped against 2,971 MiB the plan wanted.  Two size-dependent mechanisms follow: (a) the runtime
// switches copy strategy above a size threshold (a straddling range of 2 GiB is not the same object as
// a straddling range of 1 MiB), (b) a request whose length runs past the end of the mapped range, which
// the size mismatch hints at.  A full-range copy that fails where the window copy succeeded is the
// crash; so is an overrun, whose error TEXT tells whether ggml's bookkeeping (not the mapping) is at
// fault - in which case the fix is the reservation, not the copy.
//
// build: /usr/local/cuda-12.4/bin/nvcc -O2 -arch=compute_70 -o spillcopy6 spillcopy6.cu -lcuda
// run:   CUDA_VISIBLE_DEVICES=<owner>,<peer> ./spillcopy6 [total_bytes] [vram_bytes]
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

int main(int argc, char **argv) {
    size_t total = argc > 1 ? (size_t)atoll(argv[1]) : (2460ull << 20);
    size_t vram_ask = argc > 2 ? (size_t)atoll(argv[2]) : (2326ull << 20);
    setvbuf(stdout, nullptr, _IONBF, 0);  // a probe that dies must not take its line with it
    CK(cuInit(0));
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev < 2) { printf("need two visible devices\n"); return 2; }
    for (int d = 0; d < 2; d++) {
        CUdevice cd;
        CK(cuDeviceGet(&cd, d));
        CUcontext ctx;
        CK(cuDevicePrimaryCtxRetain(&ctx, cd));
    }
    cudaSetDevice(1);
    if (cudaDeviceEnablePeerAccess(0, 0) != cudaSuccess) cudaGetLastError();
    cudaSetDevice(0);
    if (cudaDeviceEnablePeerAccess(1, 0) != cudaSuccess) cudaGetLastError();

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
    CUdevice ocd;
    CK(cuDeviceGet(&ocd, 0));
    CK(cuDeviceGetAttribute(&hp.location.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, ocd));
    CK(cuMemCreate(&hh, host_bytes, &hp, 0));
    CK(cuMemMap(va, vram_bytes, 0, vh, 0));
    CK(cuMemMap(va + vram_bytes, host_bytes, 0, hh, 0));
    CUmemAccessDesc ad[2] = {};
    for (int i = 0; i < 2; i++) {
        ad[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad[i].location.id = i;
        ad[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    CK(cuMemSetAccess(va, total, ad, 2));
    printf("total=%zu (%zu MiB) vram_part=%zu (%zu MiB) host_part=%zu (%zu MiB)\n", total,
           total >> 20, vram_bytes, vram_bytes >> 20, host_bytes, host_bytes >> 20);

    for (int ctx = 0; ctx < 2; ctx++) {
        cudaSetDevice(ctx);
        CUdeviceptr buf = 0;
        CK(cuMemAlloc(&buf, 3072ull << 20));
        printf("[%s ctx] whole-buffer copies\n", ctx ? "peer" : "owner");
        say("sync default, WHOLE range -> buffer (starts in VRAM, ends in host part)",
            cudaMemcpy((void *)buf, (const void *)va, total, cudaMemcpyDefault));
        say("sync default, buffer -> WHOLE range",
            cudaMemcpy((void *)va, (const void *)buf, total, cudaMemcpyDefault));
        say("sync default, the host part only, whole (645 MiB class)",
            cudaMemcpy((void *)buf, (const void *)(va + vram_bytes), host_bytes, cudaMemcpyDefault));
        say("sync default, VRAM part only, whole",
            cudaMemcpy((void *)buf, (const void *)va, vram_bytes, cudaMemcpyDefault));
        // The overrun: what a plan that wanted more than the range holds would do.
        say("sync default, source from the VRAM part, length PAST the range end",
            cudaMemcpy((void *)buf, (const void *)(va + vram_bytes / 2),
                       total - vram_bytes / 2 + (8ull << 20), cudaMemcpyDefault));
        say("sync default, source wholly PAST the range end",
            cudaMemcpy((void *)buf, (const void *)(va + total), 1u << 20, cudaMemcpyDefault));
        say("sync default, length past the end but INSIDE the reservation's rounding",
            cudaMemcpy((void *)buf, (const void *)(va + vram_bytes / 2),
                       total - vram_bytes / 2, cudaMemcpyDefault));
        // An address that belongs to no allocation at all.
        say("sync default, an address in no allocation",
            cudaMemcpy((void *)buf, (const void *)(va + (64ull << 30)), 1u << 20, cudaMemcpyDefault));
        printf("[%s ctx] as the hand-off does: range -> range on the other stage\n",
               ctx ? "peer" : "owner");
        CUdeviceptr other = 0;
        CK(cuMemAlloc(&other, 1u << 20));
        say("sync default, host part -> the other device's buffer",
            cudaMemcpy((void *)other, (const void *)(va + vram_bytes), 1u << 20, cudaMemcpyDefault));
        say("sync default, the other device's buffer -> host part",
            cudaMemcpy((void *)(va + vram_bytes), (const void *)other, 1u << 20, cudaMemcpyDefault));
        cudaFree((void *)other);
        cudaFree((void *)buf);
    }
    printf("done\n");
    return 0;
}
