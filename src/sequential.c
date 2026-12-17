/*
 * sequential.c - sequential reference implementation (and auto-vectorization build).
 *
 * Optional visualization export:
 *   Set EXPORT_VISUALIZATIONS=1 to save the mean background, foreground masks,
 *   and complementary background masks after the timed benchmark repetitions.
 *
 * Image export is deliberately outside the timed loops.
 */
#include "common.h"
#include "image_io.h"

#ifndef IMPL_NAME
#define IMPL_NAME "sequential"
#endif

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef INTERCHANGE
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) {
        uint32_t s = 0;
        for (int j = 0; j < M; j++) s += train[(size_t)j * n + i];
        sum[i] = s;
    }
}
#else
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) sum[i] = 0;
    for (int j = 0; j < M; j++) {
        const uint8_t *__restrict row = train + (size_t)j * n;
        for (int i = 0; i < n; i++) sum[i] += row[i];
    }
}
#endif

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

/* Return the basename of a dataset path without its extension. */
static void dataset_name(const char *path, char *name, size_t cap) {
    const char *base = strrchr(path, '/');
    const char *back = strrchr(path, '\\');
    const char *dot;
    if (!base || (back && back > base)) base = back;
    base = base ? base + 1 : path;
    snprintf(name, cap, "%s", base);
    dot = strrchr(name, '.');
    if (dot) *((char *)dot) = '\0';
}

/* Export already-computed arrays; no algorithm is rerun here. */
static int export_visualizations(const char *data_path, const Data *d,
                                 const uint32_t *sum, const uint8_t *mask,
                                 int n) {
    char ds[256], root[1024], path[1400];
    uint8_t *pixels = NULL;
    GrayImage image;
    int failed = 0;

    dataset_name(data_path, ds, sizeof(ds));
    snprintf(root, sizeof(root), "results/visualizations/%s", ds);

    pixels = (uint8_t *)malloc((size_t)n);
    if (!pixels) {
        fprintf(stderr, "Visualization export: allocation failed\n");
        return 1;
    }

    /* Mean background: rounded integer average of the training frames. */
    for (int i = 0; i < n; i++)
        pixels[i] = (uint8_t)((sum[i] + (uint32_t)d->M / 2u) / (uint32_t)d->M);

    image.width = d->w;
    image.height = d->h;
    image.pixels = pixels;
    image.source[0] = '\0';

    snprintf(path, sizeof(path), "%s/mean_background.png", root);
    if (save_image(&image, path) != 0) failed = 1;

    /* Export every testing frame's foreground and complementary background. */
    for (int k = 0; k < d->K; k++) {
        char fg_path[1400], bg_path[1400];
        const uint8_t *fg = mask + (size_t)k * n;

        snprintf(fg_path, sizeof(fg_path), "%s/foreground/frame_%04d.png", root, k + 1);
        snprintf(bg_path, sizeof(bg_path), "%s/background/frame_%04d.png", root, k + 1);

        image.pixels = (uint8_t *)fg;
        if (save_image(&image, fg_path) != 0) failed = 1;

        for (int i = 0; i < n; i++) pixels[i] = (uint8_t)(255u - fg[i]);
        image.pixels = pixels;
        if (save_image(&image, bg_path) != 0) failed = 1;
    }

    free(pixels);
    if (!failed)
        fprintf(stderr, "[visualization] saved %d foreground + %d background masks and mean image: %s\n",
                d->K, d->K, root);
    return failed;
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

    if (!sum || !mask || !bg || !th || !cm) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(sum); free(mask); free(bg); free(th); free(cm);
        return 1;
    }

    for (int r = -1; r < o.reps; r++) {
        double a = now_s();
        estimate_background(d.train, d.M, n, sum);
        double b = now_s();
        classify(d.test, d.K, n, sum, d.M, o.T, mask);
        double c = now_s();
        if (r >= 0) { bg[r] = b - a; th[r] = c - b; }
    }

    /* Optional export occurs only after all timed repetitions have completed. */
    {
        const char *export_env = getenv("EXPORT_VISUALIZATIONS");
        if (export_env && strcmp(export_env, "0") != 0) {
            if (export_visualizations(o.data, &d, sum, mask, n) != 0)
                fprintf(stderr, "[visualization] one or more images could not be saved\n");
        }
    }

    long long fg = count_fg(mask, (size_t)d.K * n);
    if (o.out) write_masks(o.out, d.w, d.h, d.K, mask);
    report(IMPL_NAME, 1, d.w, d.h, d.M, d.K, o.T, o.reps, bg, th, cm, fg);

    free(sum); free(mask); free(bg); free(th); free(cm);
    return 0;
}
