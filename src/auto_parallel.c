#include "common.h"

#ifndef NTHREADS
#define NTHREADS 1
#endif

#ifndef INTERCHANGE
// Calculate the background sum for each pixel
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) {
        uint32_t s = 0;
        for (int j = 0; j < M; j++) s += train[(size_t)j * n + i];
        sum[i] = s;
    }
}
#else
// Calculate the background using a different loop order
static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) sum[i] = 0;
    for (int j = 0; j < M; j++) {
        const uint8_t *__restrict row = train + (size_t)j * n;
        for (int i = 0; i < n; i++) sum[i] += row[i];
    }
}
#endif

// Compare each pixel with the estimated background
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
    // Read the input arguments
    Opts o = parse_args(argc, argv);
    if (!o.data) { usage(argv[0]); return 1; }

    // Load the video data
    Data d;
    if (load_data(o.data, &d)) return 1;
    int n = d.w * d.h;

    // Allocate memory for the results
    uint32_t *sum = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)n);
    uint8_t *mask = (uint8_t *)malloc((size_t)d.K * n);
    double *bg = (double *)malloc(sizeof(double) * o.reps);
    double *th = (double *)malloc(sizeof(double) * o.reps);
    double *cm = (double *)calloc(o.reps, sizeof(double));
    const int32_t thr = (int32_t)o.T * d.M;

    // Run the background estimation and frame classification
    for (int r = -1; r < o.reps; r++) {
        double a = now_s();
        estimate_background(d.train, d.M, n, sum);
        double b = now_s();
        for (int k = 0; k < d.K; k++)
            classify_frame(d.test + (size_t)k * n, n, sum, d.M, thr, mask + (size_t)k * n);
        double c = now_s();
        if (r >= 0) { bg[r] = b - a; th[r] = c - b; }
    }

    // Count the detected foreground pixels
    long long fg = count_fg(mask, (size_t)d.K * n);

    // Save the masks if an output path is given
    if (o.out) write_masks(o.out, d.w, d.h, d.K, mask);

    // Print the performance results
    report("auto_par", NTHREADS, d.w, d.h, d.M, d.K, o.T, o.reps, bg, th, cm, fg);
    return 0;
}