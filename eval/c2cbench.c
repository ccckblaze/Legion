/* c2cbench.c : sustained GPU<-host read bandwidth via CUDA driver API.
   usage: c2cbench <cuda_device> <seconds> [MiB]
   Run under numactl --cpunodebind=N --membind=M to choose where pinned host lands. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda.h>

#define CK(x) do { CUresult r=(x); if (r!=CUDA_SUCCESS){const char*s;cuGetErrorString(r,&s);fprintf(stderr,"ERR %s @%d: %s\n",#x,__LINE__,s);return 1;} } while(0)

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s dev seconds [MiB]\n", argv[0]); return 2; }
    int dev = atoi(argv[1]);
    double secs = atof(argv[2]);
    size_t MB = (argc > 3) ? (size_t)atoi(argv[3]) : 512;
    size_t bytes = MB * 1024 * 1024;

    CK(cuInit(0));
    CUdevice d; CK(cuDeviceGet(&d, dev));
    CUcontext ctx; CK(cuCtxCreate(&ctx, 0, d));
    CUdeviceptr dbuf; CK(cuMemAlloc(&dbuf, bytes));

    void *hbuf = NULL;
    CK(cuMemHostAlloc(&hbuf, bytes, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP));
    memset(hbuf, 3, bytes);                       /* first-touch: honours numactl --membind */

    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    double total = 0; int iters = 0;
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &b);
        double el = (b.tv_sec - a.tv_sec) + 1e-9 * (b.tv_nsec - a.tv_nsec);
        if (el >= secs) break;
        struct timespec s1, s2; clock_gettime(CLOCK_MONOTONIC, &s1);
        CK(cuMemcpyHtoD(dbuf, hbuf, bytes));
        CK(cuCtxSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &s2);
        double e = (s2.tv_sec - s1.tv_sec) + 1e-9 * (s2.tv_nsec - s1.tv_nsec);
        total += e; iters++;
    }
    double gbps = (iters && total > 0) ? (double)bytes * iters / total / 1e9 : 0;
    printf("dev=%d len=%zuMiB iters=%d  H2D read = %7.2f GB/s\n", dev, MB, iters, gbps);
    fflush(stdout);
    CK(cuMemFreeHost(hbuf)); CK(cuMemFree(dbuf)); cuCtxDestroy(ctx);
    return 0;
}
