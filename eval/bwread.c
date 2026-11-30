/* bwread.c : DRAM read-bandwidth probe (full-cache-line streaming reads).
   usage: bwread <threads> <MiB_per_thread> <reps>
   Aggregate = total_bytes_moved / slowest_thread_time. Bind with numactl. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

static size_t BUF; static int REPS;
static double tmax[128]; static int nthreads;

static void *rd(void *arg) {
    int id = (int)(long)arg;
    unsigned char *p = malloc(BUF);
    if (!p) { fprintf(stderr, "alloc fail\n"); return NULL; }
    memset(p, 1, BUF);                                  /* first-touch: lands on bound node */
    volatile unsigned char *buf = p;
    struct timespec A, B; clock_gettime(CLOCK_MONOTONIC, &A);
    for (int r = 0; r < REPS; r++) {
        unsigned long s = 0;
        for (size_t i = 0; i < BUF; i += 64) { s += buf[i]; __asm__ volatile("" ::: "memory"); }
        if (s == 123456789UL) printf("");
    }
    clock_gettime(CLOCK_MONOTONIC, &B);
    tmax[id] = (B.tv_sec - A.tv_sec) + 1e-9 * (B.tv_nsec - A.tv_nsec);
    free(p); return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s threads MiB reps\n", argv[0]); return 2; }
    nthreads = atoi(argv[1]); if (nthreads > 128) nthreads = 128;
    BUF = (size_t)atoi(argv[2]) * 1024 * 1024; REPS = atoi(argv[3]);
    pthread_t th[128];
    for (int i = 0; i < nthreads; i++) pthread_create(&th[i], NULL, rd, (void*)(long)i);
    for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
    double worst = 0; for (int i = 0; i < nthreads; i++) if (tmax[i] > worst) worst = tmax[i];
    double bytes = (double)BUF * REPS * nthreads;
    printf("threads=%-3d MiB/thr=%zu reps=%d  read=%7.2f GB/s  (per-thread %6.2f GB/s, window %.2fs)\n",
           nthreads, BUF >> 20, REPS, bytes / worst / 1e9, (double)BUF * REPS / worst / 1e9, worst);
    return 0;
}
