// AC922: §48 fourth probe - the axis the other three missed, and the one the engine's code actually
// depends on.  src/ggml/stage_graph/run/copy_node.rs `as_copy()` decides whether a graph copy node is
// "a copy between memory of device dev" by calling `on_device()` on the START pointers only
// (cudaPointerGetAttributes -> kind DEVICE with device == dev, or MANAGED), then the copy is issued as
// a *typed* device-to-device transfer.  A spill buffer (src/residency/cuda/spill.rs) is one virtual
// range whose first bytes are VRAM and whose tail is host NUMA pages, so a node that starts in the
// VRAM part and runs past the boundary passes that test while its bytes are not all device memory.
// spillcopy/2/3 showed every DEFAULT-kind copy (which resolves per page) succeeds; the question here
// is whether a TYPED one - cuMemcpyAsync with CU_MEMORYTYPE_DEVICE, cuMemcpyDtoDAsync,
// cudaMemcpyPeerAsync, or a cuMemcpy3DAsync whose src_type is DEVICE - fails on that straddle, which
// would be the `cudaMemcpy: invalid argument` of the micro-8192 boot.
//
// build: /usr/local/cuda-12.4/bin/nvcc -O2 -arch=compute_70 -o spillcopy4 spillcopy4.cu -lcuda
// run:   CUDA_VISIBLE_DEVICES=<owner>,<peer> ./spillcopy4 [total_bytes] [vram_bytes]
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

int main(int argc, char **argv) {
    size_t total = argc > 1 ? (size_t)atoll(argv[1]) : (3072ull << 20);
    size_t vram_ask = argc > 2 ? (size_t)atoll(argv[2]) : (1365ull << 20);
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

    CUdeviceptr va = 0;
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
    printf("total=%zu vram_part=%zu host_part=%zu\n", total, vram_bytes, host_bytes);

    // What the engine's on_device() sees for the two parts (runtime attributes, current device 0).
    const CUdeviceptr parts[] = {va + 4096, va + vram_bytes + 4096};
    const char *names[] = {"cudaPointerGetAttributes, VRAM part", "cudaPointerGetAttributes, host part"};
    for (int i = 0; i < 2; i++) {
        cudaPointerAttributes a{};
        cudaError_t e = cudaPointerGetAttributes(&a, (const void *)parts[i]);
        if (e != cudaSuccess) {
            printf("  %-58s query FAIL %s\n", names[i], cudaGetErrorString(e));
            cudaGetLastError();
        } else {
            printf("  %-58s type=%d device=%d device_pointer=%p%s\n", names[i], (int)a.type,
                   a.device, a.devicePointer,
                   (a.type == cudaMemoryTypeDevice && a.device == 0) ? "  <-- on_device() TRUE" : "");
        }
    }

    CUdeviceptr dbuf = 0;
    CK(cuMemAlloc(&dbuf, 8u << 20));
    const size_t win = 1u << 20;
    const CUdeviceptr straddle = va + vram_bytes - win / 2;

    // Typed copies whose src is declared DEVICE but whose bytes cross into the host part.
    sayd("[owner] cuMemcpyAsync typed DtoD, source STRADDLES",
         cuMemcpyAsync(dbuf, straddle, win, nullptr));
    sayd("  ... and the typed copy completed", cuCtxSynchronize());
    sayd("[owner] cuMemcpyDtoDAsync, source STRADDLES", cuMemcpyDtoDAsync(dbuf, straddle, win, nullptr));
    sayd("  ... and it completed", cuCtxSynchronize());
    {
        CUDA_MEMCPY3D p{};
        p.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        p.srcDevice = straddle;
        p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        p.dstDevice = dbuf;
        p.WidthInBytes = win;
        p.Height = 1;
        sayd("[owner] cuMemcpy3DAsync typed DEVICE, source STRADDLES", cuMemcpy3DAsync(&p, nullptr));
        sayd("  ... and it completed", cuCtxSynchronize());
        p.WidthInBytes = 4096;
        sayd("[owner] the same typed, entirely inside the VRAM part", cuMemcpy3DAsync(&p, nullptr));
        sayd("  ... and it completed", cuCtxSynchronize());
    }
    cudaSetDevice(0);
    say("[owner] cudaMemcpyPeerAsync, source STRADDLES",
        cudaMemcpyPeerAsync((void *)dbuf, 0, (const void *)straddle, 0, win));
    say("  ... and it completed", cudaDeviceSynchronize());
    say("[owner] cudaMemcpyPeerAsync, source inside VRAM part",
        cudaMemcpyPeerAsync((void *)dbuf, 1, (const void *)va, 0, win));
    say("  ... and it completed", cudaDeviceSynchronize());
    cudaSetDevice(1);
    say("[peer] cuMemcpyAsync typed DtoD, source STRADDLES",
        cudaMemcpyAsync((void *)dbuf, (const void *)straddle, win, cudaMemcpyDeviceToDevice, nullptr));
    say("  ... and it completed", cudaDeviceSynchronize());
    printf("done\n");
    return 0;
}
