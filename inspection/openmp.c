/*
 * openmp.c - shared-memory parallel version (directive based).
 *
 * Build : gcc -O3 -fopenmp src/openmp.c -o bin/openmp -lm      (MSVC: cl /O2 /openmp)
 * Run   : bin/openmp data/highway_x1.bin -t 4 -r 10 -T 30 [-o results/masks/openmp_4.bin]
 *         (-t = number of OpenMP threads)
 */
#include <omp.h>
#include "common.h"

/* Stage 1: every pixel's sum is independent -> split pixels among threads. */
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    int i;                                   /* declared outside: MSVC C3015 fix */
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n; i++) {
        uint32_t s = 0;
        int j;
        for (j = 0; j < M; j++) s += train[(size_t)j * n + i];
        sum[i] = s;
    }
}

/* Stage 2: one parallel region for all K frames (one fork/join); each thread keeps
 * the same pixel range for every frame; `nowait` removes the per-frame barrier
 * because frames and pixels are independent. */
static void classify(const uint8_t *__restrict test, int K, int n,
                     const uint32_t *__restrict sum, int M, int T,
                     uint8_t *__restrict mask) {
    const int32_t thr = (int32_t)T * M;
    #pragma omp parallel
    {
        int k, i;                            /* declared outside the omp for */
        for (k = 0; k < K; k++) {
            const uint8_t *cur = test + (size_t)k * n;
            uint8_t *out = mask + (size_t)k * n;
            #pragma omp for schedule(static) nowait
            for (i = 0; i < n; i++) {
                int32_t d = (int32_t)cur[i] * M - (int32_t)sum[i];
                if (d < 0) d = -d;
                out[i] = (d > thr) ? 255 : 0;
            }
        }
    }
}

int main(int argc, char **argv) {
    Opts o = parse_args(argc, argv);
    if (!o.data) { usage(argv[0]); return 1; }
    omp_set_num_threads(o.threads);

    Data d;
    if (load_data(o.data, &d)) return 1;
    int n = d.w * d.h;
    uint32_t *sum = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)n);
    uint8_t *mask = (uint8_t *)malloc((size_t)d.K * n);
    double *bg = (double *)malloc(sizeof(double) * o.reps);
    double *th = (double *)malloc(sizeof(double) * o.reps);
    double *cm = (double *)calloc(o.reps, sizeof(double));

    /* Timed with now_s() (QueryPerformanceCounter / clock_gettime), the same
     * clock as every other version, so the numbers are directly comparable. */
    for (int r = -1; r < o.reps; r++) {
        double a = now_s();
        estimate_background(d.train, d.M, n, sum);
        double b = now_s();
        classify(d.test, d.K, n, sum, d.M, o.T, mask);
        double c = now_s();
        if (r >= 0) { bg[r] = b - a; th[r] = c - b; }
    }

    long long fg = count_fg(mask, (size_t)d.K * n);
    if (o.out) write_masks(o.out, d.w, d.h, d.K, mask);
    report("openmp", o.threads, d.w, d.h, d.M, d.K, o.T, o.reps, bg, th, cm, fg);
    return 0;
}