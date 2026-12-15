/*
 * auto_parallel.c - compiler-driven automatic parallelization (GCC).
 *
 * NO OpenMP pragmas here. The loops are written as simple counted loops over
 * __restrict-qualified arrays so that GCC can prove they are independent and
 * parallelize them itself (-ftree-parallelize-loops=N). The thread count is
 * fixed at COMPILE time, so one executable is built per N (see Makefile):
 *
 *   gcc -O3 -fopenmp -ftree-parallelize-loops=4 -DNTHREADS=4 \
 *       -fopt-info-vec -fdump-tree-parloops-details src/auto_parallel.c -o bin/auto_parallel_4 -lm
 *
 *   -fopt-info-vec                    -> prints which loops were auto-vectorized
 *   -fdump-tree-parloops-details      -> writes *.parloops2 dump: "SUCCESS: may be
 *                                        parallelized" / "FAILED: <reason>" per loop
 *
 * (-fopenmp is only needed so the GCC runtime library libgomp is linked.)
 */
#include "common.h"

#ifndef NTHREADS
#define NTHREADS 1
#endif

#ifndef INTERCHANGE
/* Original loop order: pixel loop outside, frame loop inside.
 * The inner loop walks memory with stride n (one frame apart). */
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) {
        uint32_t s = 0;
        for (int j = 0; j < M; j++) s += train[(size_t)j * n + i];
        sum[i] = s;
    }
}
#else
/* Interchanged loop order (-DINTERCHANGE): frame loop outside, pixel loop
 * inside. The inner loop is now unit-stride, so it vectorizes, and every
 * iteration still writes a different sum[i], so it stays parallel. */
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
