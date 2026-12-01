/* ctread.c : reproduce the conv-tier hydrate shape - N threads reading many small blobs.
   usage: ctread <listfile> <threads> <direct:0|1>
   Each file is read fully (posix_fadvise(DONTNEED) first when buffered). Reports aggregate GB/s. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>

static char **files; static int nfiles, nthr, direct;
static pthread_mutex_t lk = PTHREAD_MUTEX_INITIALIZER;
static int next = 0;
static unsigned long long bytes_ok = 0; static long errs = 0;
static double worst = 0;

static void *rd(void *arg) {
    size_t cap = 4u << 20; void *b = NULL;
    if (posix_memalign(&b, 4096, cap)) { fprintf(stderr, "oom\n"); return NULL; }
    struct timespec A, B; clock_gettime(CLOCK_MONOTONIC, &A);
    for (;;) {
        int i; pthread_mutex_lock(&lk); i = next++; pthread_mutex_unlock(&lk);
        if (i >= nfiles) break;
        int flags = O_RDONLY | (direct ? O_DIRECT : 0);
        int fd = open(files[i], flags);
        if (fd < 0) { pthread_mutex_lock(&lk); errs++; pthread_mutex_unlock(&lk); continue; }
        if (!direct) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        unsigned long long tot = 0; ssize_t r;
        while ((r = read(fd, b, cap)) > 0) tot += r;
        pthread_mutex_lock(&lk); if (r < 0) errs++; bytes_ok += tot; pthread_mutex_unlock(&lk);
        close(fd);
    }
    clock_gettime(CLOCK_MONOTONIC, &B);
    double e = (B.tv_sec - A.tv_sec) + 1e-9 * (B.tv_nsec - A.tv_nsec);
    pthread_mutex_lock(&lk); if (e > worst) worst = e; pthread_mutex_unlock(&lk);
    free(b); return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s listfile threads direct\n", argv[0]); return 2; }
    direct = atoi(argv[3]); nthr = atoi(argv[2]);
    FILE *f = fopen(argv[1], "r"); char line[4096];
    files = malloc(sizeof(char*) * 200000);
    while (fgets(line, sizeof line, f)) {
        size_t L = strlen(line); if (L && line[L-1] == '\n') line[L-1] = 0;
        if (L > 1) files[nfiles++] = strdup(line);
    }
    fclose(f);
    pthread_t th[64]; if (nthr > 64) nthr = 64;
    for (int i = 0; i < nthr; i++) pthread_create(&th[i], NULL, rd, NULL);
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
    printf("files=%d thr=%d mode=%s  %7.2f GB/s  (%.0f MiB in %.2fs, errs=%ld)\n",
           nfiles, nthr, direct ? "direct" : "buffered", bytes_ok / worst / 1e9,
           bytes_ok >> 20, worst, errs);
    return 0;
}
