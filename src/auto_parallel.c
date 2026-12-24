/*
 * Automatic parallelization: GCC makes the threads, we don't write any pragmas.
 *
 * We only keep the loops simple and mark the arrays __restrict, so GCC knows
 * they don't overlap and can prove the iterations are independent.
 *
 * The number of threads is fixed when compiling, so we build one program for
 * each thread count (the Makefile does this):
 *
 *   gcc -O3 -fopenmp -ftree-parallelize-loops=4 -DNTHREADS=4 \
 *       -fopt-info-vec -fdump-tree-parloops-details -Iinclude \
 *       src/auto_parallel.c -o bin/auto_parallel_4 -lm
 *
 * -fopt-info-vec shows which loops got vectorized, and the parloops dump says
 * SUCCESS or FAILED (with the reason) for each loop.
 * -fopenmp is only there to link libgomp, which GCC uses for the threads.
 */
#include "common.h"

#ifndef NTHREADS
#define NTHREADS 1
#endif

#ifndef INTERCHANGE
/* Original order: for each pixel, go over all the frames.
 * Each step of the inner loop jumps a whole frame (n bytes) in memory. */
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) {
        uint32_t s = 0;
        for (int j = 0; j < M; j++) s += train[(size_t)j * n + i];
        sum[i] = s;
    }
}
#else
/* Swapped order (-DINTERCHANGE): for each frame, go over all the pixels.
 * Now we read memory in order, so GCC can vectorize the inner loop. Each
 * iteration still writes its own sum[i], so it can run in parallel too. */
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) sum[i] = 0;
    for (int j = 0; j < M; j++) {
        const uint8_t *__restrict row = train + (size_t)j * n;
        for (int i = 0; i < n; i++) sum[i] += row[i];
    }
}
#endif

static void classify_frame(const uint8_t *__restrict cur, int n,
                           const uint32_t *__restrict sum, int M, int32_t thr,
                           uint8_t *__restrict out) {
    for (int i = 0; i < n; i++) {
        int32_t d = (int32_t)cur[i] * M - (int32_t)sum[i];
        if (d < 0) d = -d;
        out[i] = (d > thr) ? 255 : 0;
    }
}

int main(int argc, char **argv) {
    Opts o = parse_args(argc, argv);
    if (!o.data) { usage(argv[0]); return 1; }

    Data d;
    if (load_data(o.data, &d)) return 1;
    int n = d.w * d.h;
    uint32_t *sum = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)n);
    uint8_t *mask = (uint8_t *)malloc((size_t)d.K * n);
    double *bg = (double *)malloc(sizeof(double) * o.reps);
    double *th = (double *)malloc(sizeof(double) * o.reps);
    double *cm = (double *)calloc(o.reps, sizeof(double));
    const int32_t thr = (int32_t)o.T * d.M;

    for (int r = -1; r < o.reps; r++) {
        double a = now_s();
        estimate_background(d.train, d.M, n, sum);
        double b = now_s();
        for (int k = 0; k < d.K; k++)
            classify_frame(d.test + (size_t)k * n, n, sum, d.M, thr, mask + (size_t)k * n);
        double c = now_s();
        if (r >= 0) { bg[r] = b - a; th[r] = c - b; }
    }

    long long fg = count_fg(mask, (size_t)d.K * n);
    if (o.out) write_masks(o.out, d.w, d.h, d.K, mask);
    report("auto_par", NTHREADS, d.w, d.h, d.M, d.K, o.T, o.reps, bg, th, cm, fg);
    return 0;
}
