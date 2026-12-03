// AC922: §48 third probe.  spillcopy.cu (owner ctx) and spillcopy2.cu (peer ctx) both showed every
// straddling cudaMemcpyDefault / cuMemcpyAsync succeeding, so neither "pointer classification" nor
// "host pages unreachable from a peer" explains the `cudaMemcpy: invalid argument` that killed the
// micro-8192 boot.  Three axes are still untested, and all three are things the engine does:
//   1. the ALL-HOST corner - vram_part == 0, the whole step buffer in host NUMA pages (what a
//      2,971 MiB need against 1,365 MiB free becomes once SPILL_KEEPS_FREE eats the VRAM part);
//   2. the ASYNC copy on a dedicated non-blocking stream (dataflow.rs' hand-off keeps "a copy
//      stream", residency/cuda.rs copy_async -> cudaMemcpyAsync), where the runtime resolves the
//      direction at enqueue time instead of inside a synchronous call;
//   3. the copy captured into a CUDA GRAPH (--prompt-graphs), where a copy node's parameters are
//      validated at capture/instantiate, which is the arm that actually crashed.
//
// build: /usr/local/cuda-12.4/bin/nvcc -O2 -arch=compute_70 -o spillcopy3 spillcopy3.cu -lcuda
// run:   CUDA_VISIBLE_DEVICES=<owner>,<peer> ./spillcopy3 [total_bytes] [vram_bytes]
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

__global__ void touch(const unsigned char *p, size_t bytes, unsigned long long *out) {
    size_t stride = (size_t)gridDim.x * blockDim.x * 256;
    size_t base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 256;
    unsigned long long acc = 0;
    for (size_t i = base; i < bytes; i += stride) acc += p[i];
    if (acc) atomicAdd(out, acc);
}

/// Map `total` bytes back to back: `vram_bytes` on `owner`, the rest on the owner's host NUMA node,
/// with access granted to both visible devices - exactly spill.rs' spill_map.
static CUdeviceptr make_range(size_t total, size_t vram_bytes, int owner, int peer, size_t gran,
                              CUmemGenericAllocationHandle *vh, CUmemGenericAllocationHandle *hh) {
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, gran, 0, 0) != CUDA_SUCCESS) return 0;
    CUmemAllocationProp dp = {};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    dp.location.id = owner;
    if (vram_bytes && cuMemCreate(vh, vram_bytes, &dp, 0) != CUDA_SUCCESS) return 0;
    CUmemAllocationProp hp = {};
    hp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    hp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    CUdevice ocd;
    cuDeviceGet(&ocd, owner);
    cuDeviceGetAttribute(&hp.location.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, ocd);
    if (cuMemCreate(hh, total - vram_bytes, &hp, 0) != CUDA_SUCCESS) return 0;
    if (vram_bytes && cuMemMap(va, vram_bytes, 0, *vh, 0) != CUDA_SUCCESS) return 0;
    if (cuMemMap(va + vram_bytes, total - vram_bytes, 0, *hh, 0) != CUDA_SUCCESS) return 0;
    CUmemAccessDesc ad[2] = {};
    for (int i = 0; i < 2; i++) {
        ad[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad[i].location.id = i ? peer : owner;
        ad[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(va, total, ad, 2) != CUDA_SUCCESS) return 0;
    return va;
}

/// One mapping's worth of probes, run with `ctx_dev` current.
static void probe(const char *tag, CUdeviceptr va, size_t total, size_t vram_bytes, int ctx_dev,
                  int peer_dev) {
    const size_t win = 1u << 20;
    (void)tag;
    if (cudaSetDevice(ctx_dev) != cudaSuccess) { printf("  set device failed\n"); return; }
    unsigned char *dbuf = nullptr;
    if (cudaMalloc((void **)&dbuf, 8u << 20) != cudaSuccess) { printf("  malloc failed\n"); return; }
    unsigned long long *out = nullptr;
    if (cudaMalloc((void **)&out, 8) != cudaSuccess) { cudaFree(dbuf); return; }

    if (vram_bytes) {
        touch<<<32, 256>>>((const unsigned char *)va, vram_bytes, out);
        say("kernel reads the VRAM part", cudaDeviceSynchronize());
    }
    touch<<<32, 256>>>((const unsigned char *)(va + vram_bytes), total - vram_bytes, out);
    say("kernel reads the host part", cudaDeviceSynchronize());
    say("no sticky launch error", cudaGetLastError());

    // 1. synchronous, straddling (the axis spillcopy/2 settled) - kept as the control.
    if (vram_bytes) {
        say("sync default, source STRADDLES",
            cudaMemcpy(dbuf, (const void *)(va + vram_bytes - win / 2), win, cudaMemcpyDefault));
    }
    // 2. asynchronous on a dedicated non-blocking stream, as the hand-off does.
    cudaStream_t s;
    say("create copy stream", cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    say("async default, source = host part",
        cudaMemcpyAsync(dbuf, (const void *)(va + vram_bytes), win, cudaMemcpyDefault, s));
    say("  ... and it completed", cudaStreamSynchronize(s));
    if (vram_bytes) {
        say("async default, source STRADDLES",
            cudaMemcpyAsync(dbuf, (const void *)(va + vram_bytes - win / 2), win, cudaMemcpyDefault,
                            s));
        say("  ... and it completed", cudaStreamSynchronize(s));
        say("async HostToDevice, source in host part, explicit kind",
            cudaMemcpyAsync(dbuf, (const void *)(va + vram_bytes), win, cudaMemcpyHostToDevice, s));
        say("  ... and it completed", cudaStreamSynchronize(s));
    }
    // 3. captured into a graph, then launched: what --prompt-graphs does with the same pointers.
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaError_t cap = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (cap != cudaSuccess) {
        printf("  %-58s capture-begin FAIL %s\n", "begin capture", cudaGetErrorString(cap));
        cudaStreamEndCapture(s, &g);
    } else {
        cudaError_t enq = vram_bytes
                              ? cudaMemcpyAsync(dbuf, (const void *)(va + vram_bytes - win / 2), win,
                                                cudaMemcpyDefault, s)
                              : cudaMemcpyAsync(dbuf, (const void *)va, win, cudaMemcpyDefault, s);
        printf("  %-58s %s\n", "capture: enqueue straddling copy",
               enq == cudaSuccess ? "ok" : cudaGetErrorString(enq));
        cudaError_t ec = cudaStreamEndCapture(s, &g);
        printf("  %-58s %s\n", "capture: end", ec == cudaSuccess ? "ok" : cudaGetErrorString(ec));
        if (ec == cudaSuccess) {
            cudaError_t ib = cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
            printf("  %-58s %s\n", "capture: instantiate",
                   ib == cudaSuccess ? "ok" : cudaGetErrorString(ib));
            if (ib == cudaSuccess) {
                say("capture: graph launch", cudaGraphLaunch(ge, s));
                say("  ... and it completed", cudaStreamSynchronize(s));
                cudaGraphExecDestroy(ge);
            }
            cudaGraphDestroy(g);
        }
    }
    cudaStreamDestroy(s);
    cudaFree(dbuf);
    cudaFree(out);
    (void)peer_dev;
}

int main(int argc, char **argv) {
    size_t total = argc > 1 ? (size_t)atoll(argv[1]) : (3072ull << 20);
    size_t vram_ask = argc > 2 ? (size_t)atoll(argv[2]) : (1365ull << 20);
    CK(cuInit(0));
    int ndev = 0;
    CKR(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { printf("need two visible devices\n"); return 2; }
    int owner = 0, peer = 1;
    for (int d = 0; d < 2; d++) {
        CUdevice cd;
        CK(cuDeviceGet(&cd, d));
        CUcontext ctx;
        CK(cuDevicePrimaryCtxRetain(&ctx, cd));
    }
    CKR(cudaSetDevice(peer));
    if (cudaDeviceEnablePeerAccess(owner, 0) != cudaSuccess) cudaGetLastError();
    CKR(cudaSetDevice(owner));
    if (cudaDeviceEnablePeerAccess(peer, 0) != cudaSuccess) cudaGetLastError();

    CUmemAllocationProp dp = {};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    dp.location.id = owner;
    size_t gran = 0;
    CK(cuMemGetAllocationGranularity(&gran, &dp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t vram_bytes = vram_ask / gran * gran;
    if (vram_bytes >= total) vram_bytes = total - gran;

    printf("devices=%d gran=%zu total=%zu vram_part=%zu host_part=%zu\n", ndev, gran, total,
           vram_bytes, total - vram_bytes);

    struct { const char *tag; size_t vram; } shapes[] = {
        {"shape A: the crashed mixed shape (VRAM part + host part)", vram_bytes},
        {"shape B: the ALL-HOST corner (vram part 0, whole buffer in host NUMA pages)", 0},
    };
    for (auto &sh : shapes) {
        CUmemGenericAllocationHandle vh = 0, hh = 0;
        CUdeviceptr va = make_range(total, sh.vram, owner, peer, gran, &vh, &hh);
        if (!va) { printf("%s -> MAPPING FAILED\n", sh.tag); continue; }
        printf("\n== %s ==\n", sh.tag);
        printf("[owner ctx]\n");
        probe("owner", va, total, sh.vram, owner, peer);
        printf("[peer ctx]\n");
        probe("peer", va, total, sh.vram, peer, owner);
        if (sh.vram) cuMemRelease(vh);
        cuMemRelease(hh);
        cuMemUnmap(va, total);
        cuMemAddressFree(va, total);
    }
    printf("\ndone\n");
    return 0;
}
