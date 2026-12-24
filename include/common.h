/*
 * Code shared by all the versions: timer, options, loading the data, results.
 *
 * Data file (made by tools/prepare_data.c): w, h, M, K as int32, then
 * M training frames and K test frames, one byte per pixel.
 *
 * A pixel is foreground if |pixel - mean| > T. We multiply both sides by M
 * and use the sum instead of the mean, so everything stays in integers and
 * all the versions should give exactly the same mask.
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static inline double now_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

typedef struct {
    const char *data;   /* path to the .bin file */
    int T;              /* threshold */
    int reps;           /* how many timed runs */
    int threads;
    const char *out;    /* save the masks here (optional) */
} Opts;

static inline Opts parse_args(int argc, char **argv) {
    Opts o;
    o.data = NULL; o.T = 30; o.reps = 10; o.threads = 1; o.out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-T") && i + 1 < argc) o.T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) o.reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) o.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) o.out = argv[++i];
        else if (argv[i][0] != '-') o.data = argv[i];
    }
    if (o.reps < 1) o.reps = 1;
    if (o.threads < 1) o.threads = 1;
    return o;
}

static inline void usage(const char *prog) {
    fprintf(stderr, "usage: %s data.bin [-T threshold] [-r reps] [-t threads] [-o masks.bin]\n", prog);
}

typedef struct {
    int w, h, M, K;
    uint8_t *buf;     /* all the frames, train and test point inside it */
    uint8_t *train;   /* M frames */
    uint8_t *test;    /* K frames */
} Data;

static inline int load_data(const char *path, Data *d) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    int32_t hdr[4];
    if (fread(hdr, sizeof(int32_t), 4, f) != 4) { fclose(f); return 2; }
    d->w = hdr[0]; d->h = hdr[1]; d->M = hdr[2]; d->K = hdr[3];
    size_t n = (size_t)d->w * d->h;
    size_t total = n * ((size_t)d->M + (size_t)d->K);
    d->buf = (uint8_t *)malloc(total);
    if (!d->buf) { fclose(f); fprintf(stderr, "out of memory\n"); return 3; }
    if (fread(d->buf, 1, total, f) != total) { fclose(f); fprintf(stderr, "short read\n"); return 4; }
    fclose(f);
    d->train = d->buf;
    d->test = d->buf + n * (size_t)d->M;
    return 0;
}

/* mask file: w, h, K as int32, then the K masks */
static inline int write_masks(const char *path, int w, int h, int K, const uint8_t *mask) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    int32_t hdr[3] = { w, h, K };
    fwrite(hdr, sizeof(int32_t), 3, f);
    fwrite(mask, 1, (size_t)w * h * K, f);
    fclose(f);
    return 0;
}

static inline long long count_fg(const uint8_t *mask, size_t len) {
    long long c = 0;
    for (size_t i = 0; i < len; i++) c += (mask[i] == 255);
    return c;
}

static inline void mean_std(const double *v, int n, double *m, double *s) {
    double a = 0.0;
    for (int i = 0; i < n; i++) a += v[i];
    a /= n;
    double q = 0.0;
    for (int i = 0; i < n; i++) q += (v[i] - a) * (v[i] - a);
    *m = a;
    *s = (n > 1) ? sqrt(q / (n - 1)) : 0.0;
}

/*
 * Prints one CSV line on stdout, which tools/run_benchmarks.c reads, so keep
 * the column order the same in both. The readable summary goes to stderr.
 * comp = background + threshold, comm = MPI send/receive time (0 for the
 * others), total = comp + comm. Times are in seconds.
 */
static inline void report(const char *impl, int workers, int w, int h, int M, int K,
                          int T, int reps, const double *bg, const double *thr,
                          const double *comm, long long fg) {
    double *comp = (double *)malloc(sizeof(double) * reps);
    double *tot = (double *)malloc(sizeof(double) * reps);
    for (int i = 0; i < reps; i++) { comp[i] = bg[i] + thr[i]; tot[i] = comp[i] + comm[i]; }
    double bgm, bgs, thm, ths, cpm, cps, cmm, cms, tom, tos;
    mean_std(bg, reps, &bgm, &bgs);
    mean_std(thr, reps, &thm, &ths);
    mean_std(comp, reps, &cpm, &cps);
    mean_std(comm, reps, &cmm, &cms);
    mean_std(tot, reps, &tom, &tos);
    printf("%s,%d,%d,%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%lld\n",
           impl, workers, w, h, M, K, T, reps, bgm, bgs, thm, ths, cpm, cps, cmm, tom, tos, fg);
    fprintf(stderr,
            "[%s] workers=%d  %dx%d  M=%d K=%d T=%d  reps=%d\n"
            "  background : %.6f s (+-%.6f)\n"
            "  threshold  : %.6f s (+-%.6f)\n"
            "  compute    : %.6f s (+-%.6f)\n"
            "  comm       : %.6f s\n"
            "  total      : %.6f s (+-%.6f)\n"
            "  foreground pixels (all test frames): %lld\n",
            impl, workers, w, h, M, K, T, reps, bgm, bgs, thm, ths, cpm, cps, cmm, tom, tos, fg);
    free(comp); free(tot);
}

#endif /* COMMON_H */
