
/*
 * Turns the CDnet frames into one grayscale .bin file (format in common.h).
 * Uses the first M frames for training, and the test frames start from the
 * first frame in temporalROI.txt.
 */

#define _CRT_SECURE_NO_WARNINGS

#include "image_io.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static int W0 = 0, H0 = 0;

/* s is the scale: with s > 1 the frame is enlarged (bilinear) */
static uint8_t *load_frame(const char *seq, int idx, int s)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/input/in%06d.jpg", seq, idx);

    GrayImage img = load_image(path);

    if (!img.pixels) {
        fprintf(stderr, "Cannot read %s\n", path);
        exit(1);
    }

    int w = img.width;
    int h = img.height;

    if (s <= 1) {
        if (W0 == 0) {
            W0 = w;
            H0 = h;
        }

        if (w != W0 || h != H0) {
            fprintf(stderr, "Size mismatch: %s\n", path);
            free_image(&img);
            exit(1);
        }

        /* the caller frees the pixels */
        uint8_t *pixels = img.pixels;
        img.pixels = NULL;
        return pixels;
    }

    int W = w * s;
    int H = h * s;

    if (W0 == 0) {
        W0 = W;
        H0 = H;
    }

    uint8_t *out = (uint8_t *)malloc((size_t)W * H);

    if (!out) {
        fprintf(stderr, "Memory allocation failed for %s\n", path);
        free_image(&img);
        exit(1);
    }

    int x, y;

    for (y = 0; y < H; y++) {
        float fy = (y + 0.5f) / s - 0.5f;
        if (fy < 0) fy = 0;

        int y0 = (int)fy;
        int y1 = y0 + 1 < h ? y0 + 1 : y0;
        float wy = fy - y0;

        for (x = 0; x < W; x++) {
            float fx = (x + 0.5f) / s - 0.5f;
            if (fx < 0) fx = 0;

            int x0 = (int)fx;
            int x1 = x0 + 1 < w ? x0 + 1 : x0;
            float wx = fx - x0;

            float v =
                (img.pixels[y0 * w + x0] * (1 - wx) +
                 img.pixels[y0 * w + x1] * wx) * (1 - wy)
                +
                (img.pixels[y1 * w + x0] * (1 - wx) +
                 img.pixels[y1 * w + x1] * wx) * wy;

            out[(size_t)y * W + x] = (uint8_t)(v + 0.5f);
        }
    }

    free_image(&img);
    return out;
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr,
            "Usage: %s seq_dir out.bin M K scale\n", argv[0]);
        return 1;
    }

    const char *seq = argv[1];
    const char *out = argv[2];

    int M = atoi(argv[3]);
    int Kmax = atoi(argv[4]);
    int s = atoi(argv[5]);

    int roi_s = M + 1;
    int roi_e = 1 << 30;

    char path[1024];
    snprintf(path, sizeof path, "%s/temporalROI.txt", seq);

    FILE *r = fopen(path, "r");

    if (r) {
        if (fscanf(r, "%d %d", &roi_s, &roi_e) != 2) {
            roi_s = M + 1;
            roi_e = 1 << 30;
        }
        fclose(r);
    }

    if (M >= roi_s) {
        fprintf(stderr,
            "WARNING: M=%d overlaps ROI start %d\n", M, roi_s);
    }

    int K = roi_e - roi_s + 1;
    if (K > Kmax) K = Kmax;

    uint8_t *first = load_frame(seq, 1, s);

    FILE *f = fopen(out, "wb");

    if (!f) {
        fprintf(stderr,
            "Cannot write %s (does the folder exist?)\n", out);
        free(first);
        return 1;
    }

    int32_t hdr[4] = { W0, H0, M, K };

    fwrite(hdr, sizeof(int32_t), 4, f);

    size_t n = (size_t)W0 * H0;

    fwrite(first, 1, n, f);
    free(first);

    int i;

    for (i = 2; i <= M; i++) {
        uint8_t *b = load_frame(seq, i, s);
        fwrite(b, 1, n, f);
        free(b);
    }

    for (i = 0; i < K; i++) {
        uint8_t *b = load_frame(seq, roi_s + i, s);
        fwrite(b, 1, n, f);
        free(b);
    }

    fclose(f);

    printf("Wrote %s: %dx%d, M=%d, K=%d\n",
        out, W0, H0, M, K);

    return 0;
}
