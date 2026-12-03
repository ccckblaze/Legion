// AC922: §48 follow-up.  spillcopy.cu (single device) showed a cudaMemcpyDefault copy whose
// source straddles a spill buffer's VRAM/host-NUMA boundary SUCCEEDS, so the pointer-classification
// story (H1) does not hold on the owning device.  The engine's dataflow hand-off (copy_now) is not
// on the owning device: it runs on the *next stage's* GPU, which reaches the buffer over NVLink or
// SYS (cross-socket).  This decides the mechanism at the shape that actually crashed:
//   H1p a straddling copy fails only when issued from the peer device, while the driver API
//       (cuMemcpyAsync) or a per-part split still works -> fix copy_now.
//   H2p any copy of the host part fails from the peer (the host-NUMA pages are not reachable in a
//       P2P DMA path) -> a buffer that carries a dataflow copy must never spill.
//
// build: /usr/local/cuda-12.4/bin/nvcc -O2 -arch=compute_70 -o spillcopy2 spillcopy2.cu -lcuda
// run:   CUDA_VISIBLE_DEVICES=<owner>,<peer> ./spillcopy2 [total_bytes] [vram_bytes] [keep_free]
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

#define CKR(x)                                                                 \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            printf("  %-58s SETUP-FAIL %s\n", #x, cudaGetErrorString(e_));     \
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

/// Read `bytes` at `p` from the current device: does the peer reach it at all?
__global__ void touch(const unsigned char *p, size_t bytes, unsigned long long *out) {
    size_t stride = (size_t)gridDim.x * blockDim.x * 256;
    size_t base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 256;
    unsigned long long acc = 0;
    for (size_t i = base; i < bytes; i += stride) acc += p[i];
    if (acc) atomicAdd(out, acc);
}

int main(int argc, char **argv) {
    size_t total = argc > 1 ? (size_t)atoll(argv[1]) : (3072u << 20);
    size_t vram_ask = argc > 2 ? (size_t)atoll(argv[2]) : (1365u << 20);
    int owner = 0, peer = 1;

    CK(cuInit(0));
    int ndev = 0;
    CKR(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { printf("need two visible devices\n"); return 2; }
    for (int d = 0; d < 2; d++) {
        CUdevice cd;
        CK(cuDeviceGet(&cd, d));
        CUcontext ctx;
        CK(cuDevicePrimaryCtxRetain(&ctx, cd));
    }
    for (int d = 0; d < 2; d++) {
        int node = -1, can = 0;
        CUdevice cd;
        CK(cuDeviceGet(&cd, d));
        CK(cuDeviceGetAttribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd));
        CKR(cudaDeviceCanAccessPeer(&can, d, 1 - d));
        printf("device=%d host_numa_id=%d can_access_peer(%d->%d)=%d\n", d, node, d, 1 - d, can);
    }
    CKR(cudaSetDevice(peer));
    if (cudaDeviceEnablePeerAccess(owner, 0) != cudaSuccess) {
        cudaGetLastError();
        printf("  enable peer access owner->peer: not available, copies go through the host\n");
    }
    CKR(cudaSetDevice(owner));
    if (cudaDeviceEnablePeerAccess(peer, 0) != cudaSuccess) cudaGetLastError();

    CUmemAllocationProp dp = {};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    dp.location.id = owner;
    size_t gran = 0;
    CK(cuMemGetAllocationGranularity(&gran, &dp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t vram_bytes = vram_ask / gran * gran;
    if (vram_bytes >= total) vram_bytes = total / gran * gran - gran;
    size_t host_bytes = total - vram_bytes;
    printf("granularity=%zu -> vram_part=%zu host_part=%zu (the crashed shape: %zu needed, "
           "%zu free)\n",
           gran, vram_bytes, host_bytes, total, vram_bytes);

    CUdeviceptr va = 0;
    CK(cuMemAddressReserve(&va, total, gran, 0, 0));
    CUmemGenericAllocationHandle vh = 0, hh = 0;
    CK(cuMemCreate(&vh, vram_bytes, &dp, 0));
    CUmemAllocationProp hp = {};
    hp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    hp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    CUdevice ocd;
    CK(cuDeviceGet(&ocd, owner));
    CK(cuDeviceGetAttribute(&hp.location.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, ocd));
    CK(cuMemCreate(&hh, host_bytes, &hp, 0));
    CK(cuMemMap(va, vram_bytes, 0, vh, 0));
    CK(cuMemMap(va + vram_bytes, host_bytes, 0, hh, 0));
    CUmemAccessDesc ad[2] = {};
    ad[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad[0].location.id = owner;
    ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ad[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad[1].location.id = peer;
    ad[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CK(cuMemSetAccess(va, total, ad, 2));

    CKR(cudaSetDevice(peer));
    unsigned char *dbuf = nullptr;
    CKR(cudaMalloc((void **)&dbuf, 2u << 20));
    unsigned long long *pout = nullptr;
    CKR(cudaMalloc((void **)&pout, 8));
    const size_t win = 1u << 20;

    // 1. Can the peer device reach each part with a kernel (ATS / P2P page tables)?
    touch<<<32, 256>>>(va ? (const unsigned char *)va : nullptr, vram_bytes, pout);
    say("peer kernel reads the VRAM part", cudaDeviceSynchronize());
    touch<<<32, 256>>>((const unsigned char *)(va + vram_bytes), host_bytes, pout);
    say("peer kernel reads the host part", cudaDeviceSynchronize());
    CKR(cudaGetLastError());

    // 2. What does the runtime classify the pointers as from the peer's context?
    {
        struct { const char *name; CUdeviceptr p; } probes[] = {
            {"peer classifies pointer in VRAM part", va + 4096},
            {"peer classifies pointer in host part", va + vram_bytes + 4096},
        };
        for (auto &pr : probes) {
            CUmemorytype mt = (CUmemorytype)0;
            size_t sz = 0;
            CUresult r = cuPointerGetAttribute(&mt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, pr.p);
            CUresult r2 = cuPointerGetAttribute(&sz, CU_POINTER_ATTRIBUTE_RANGE_SIZE, pr.p);
            printf("  %-58s %s type=%u range=%llu\n", pr.name,
                   r == CUDA_SUCCESS ? "classified" : "NOT CLASSIFIED", (unsigned)mt,
                   r2 == CUDA_SUCCESS ? (unsigned long long)sz : 0ull);
        }
    }

    // 3. The copies, from the peer's context: within a part, then straddling, both APIs.
    say("[peer ctx] default, source inside VRAM part",
        cudaMemcpy(dbuf, (const void *)va, win, cudaMemcpyDefault));
    say("[peer ctx] default, source inside host part",
        cudaMemcpy(dbuf, (const void *)(va + vram_bytes), win, cudaMemcpyDefault));
    say("[peer ctx] default, source STRADDLES the boundary",
        cudaMemcpy(dbuf, (const void *)(va + vram_bytes - win / 2), win, cudaMemcpyDefault));
    say("[peer ctx] DeviceToDevice, source STRADDLES",
        cudaMemcpy(dbuf, (const void *)(va + vram_bytes - win / 2), win, cudaMemcpyDeviceToDevice));
    sayd("[peer ctx] driver cuMemcpyAsync, source STRADDLES",
         cuMemcpyAsync((CUdeviceptr)dbuf, va + vram_bytes - win / 2, win, nullptr));
    sayd("[peer ctx] driver copy completed", cuCtxSynchronize());
    say("[peer ctx] default, destination STRADDLES",
        cudaMemcpy((void *)(va + vram_bytes - win / 2), dbuf, win, cudaMemcpyDefault));
    say("[peer ctx] whole-buffer copy (0..total to a 2 MiB window is out of scope, so: "
        "host part to VRAM part)",
        cudaMemcpy((void *)va, (const void *)(va + vram_bytes), 4u << 20, cudaMemcpyDefault));

    // 4. The same from the owner's context, for contrast (spillcopy.cu's result).
    CKR(cudaSetDevice(owner));
    say("[owner ctx] default, source STRADDLES",
        cudaMemcpy(dbuf, (const void *)(va + vram_bytes - win / 2), win, cudaMemcpyDefault));
    printf("done\n");
    return 0;
}
