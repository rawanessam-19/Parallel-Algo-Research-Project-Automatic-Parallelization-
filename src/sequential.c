/*
 * sequential.c - sequential reference implementation (and the "auto-vectorization" build).
 *
 * Same source, two builds (see Makefile):
 *   bin/sequential : gcc -O3 -fno-tree-vectorize        -> scalar baseline
 *   bin/auto_vec   : gcc -O3 -DIMPL_NAME="auto_vec"      -> compiler auto-vectorization
 *
 * Run:  bin/sequential data/highway_x1.bin -r 10 -T 30 [-o results/masks/sequential.bin]
 */
#include "common.h"

#ifndef IMPL_NAME
#define IMPL_NAME "sequential"
#endif

/* Stage 1: per-pixel sum over the M training frames (integer, exact). */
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

/* Stage 2: foreground classification of the K test frames. */
static void classify(const uint8_t *__restrict test, int K, int n,
                     const uint32_t *__restrict sum, int M, int T,
                     uint8_t *__restrict mask) {
    const int32_t thr = (int32_t)T * M;
    for (int k = 0; k < K; k++) {
        const uint8_t *cur = test + (size_t)k * n;
        uint8_t *out = mask + (size_t)k * n;
        for (int i = 0; i < n; i++) {
            int32_t d = (int32_t)cur[i] * M - (int32_t)sum[i];
            if (d < 0) d = -d;
            out[i] = (d > thr) ? 255 : 0;
        }
    }
}

int main(int argc, char **argv) {
    Opts o = parse_args(argc, argv);
    if (!o.data) { usage(argv[0]); return 1; }

    Data d;
    double t0 = now_s();
    if (load_data(o.data, &d)) return 1;
    fprintf(stderr, "[%s] loaded %s in %.3f s\n", IMPL_NAME, o.data, now_s() - t0);

    int n = d.w * d.h;
    uint32_t *sum = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)n);
    uint8_t *mask = (uint8_t *)malloc((size_t)d.K * n);
    double *bg = (double *)malloc(sizeof(double) * o.reps);
    double *th = (double *)malloc(sizeof(double) * o.reps);
    double *cm = (double *)calloc(o.reps, sizeof(double));

    for (int r = -1; r < o.reps; r++) {            /* r = -1 is the warm-up run */
        double a = now_s();
        estimate_background(d.train, d.M, n, sum);
        double b = now_s();
        classify(d.test, d.K, n, sum, d.M, o.T, mask);
        double c = now_s();
        if (r >= 0) { bg[r] = b - a; th[r] = c - b; }
    }

    long long fg = count_fg(mask, (size_t)d.K * n);
    if (o.out) write_masks(o.out, d.w, d.h, d.K, mask);
    report(IMPL_NAME, 1, d.w, d.h, d.M, d.K, o.T, o.reps, bg, th, cm, fg);
    return 0;
}
