/* prepare_data.c - CDnet frames (in000001.jpg ...) -> one grayscale .bin (layout in src/common.h).
 * Needs stb_image.h in the same folder (https://github.com/nothings/stb , file stb_image.h).
 * Build: cl /O2 tools\prepare_data.c /Fe:bin\prepare_data.exe /Fo:build\
 * Run  : bin\prepare_data.exe <seq_dir> <out.bin> <train M> <max test frames K> <scale>
 * e.g.   bin\prepare_data.exe datasets\baseline\highway data\highway_x1.bin 100 1000 1
 * <seq_dir> must contain input\in000001.jpg ... and (optionally) temporalROI.txt
 */
#define _CRT_SECURE_NO_WARNINGS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static int W0 = 0, H0 = 0;

/* load frame idx (1-based) as grayscale, upscale by integer factor s (bilinear) */
static uint8_t *load_frame(const char *seq, int idx, int s) {
    char path[1024]; int w, h, c;
    snprintf(path, sizeof path, "%s/input/in%06d.jpg", seq, idx);
    uint8_t *g = stbi_load(path, &w, &h, &c, 1);
    if (!g) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    if (s <= 1) {
        if (W0 == 0) { W0 = w; H0 = h; }
        if (w != W0 || h != H0) { fprintf(stderr, "size mismatch %s\n", path); exit(1); }
        return g;
    }
    int W = w * s, H = h * s, x, y;
    if (W0 == 0) { W0 = W; H0 = H; }
    uint8_t *o = (uint8_t *)malloc((size_t)W * H);
    for (y = 0; y < H; y++) {
        float fy = (y + 0.5f) / s - 0.5f; if (fy < 0) fy = 0;
        int y0 = (int)fy, y1 = y0 + 1 < h ? y0 + 1 : y0; float wy = fy - y0;
        for (x = 0; x < W; x++) {
            float fx = (x + 0.5f) / s - 0.5f; if (fx < 0) fx = 0;
            int x0 = (int)fx, x1 = x0 + 1 < w ? x0 + 1 : x0; float wx = fx - x0;
            float v = (g[y0*w+x0]*(1-wx) + g[y0*w+x1]*wx) * (1-wy)
                    + (g[y1*w+x0]*(1-wx) + g[y1*w+x1]*wx) * wy;
            o[(size_t)y * W + x] = (uint8_t)(v + 0.5f);
        }
    }
    stbi_image_free(g);
    return o;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s seq_dir out.bin M K scale\n", argv[0]); return 1; }
    const char *seq = argv[1], *out = argv[2];
    int M = atoi(argv[3]), Kmax = atoi(argv[4]), s = atoi(argv[5]), i;
    int roi_s = M + 1, roi_e = 1 << 30;
    char p[1024]; snprintf(p, sizeof p, "%s/temporalROI.txt", seq);
    FILE *r = fopen(p, "r");
    if (r) { if (fscanf(r, "%d %d", &roi_s, &roi_e) != 2) { roi_s = M + 1; roi_e = 1 << 30; } fclose(r); }
    if (M >= roi_s) fprintf(stderr, "WARNING: M=%d overlaps ROI start %d\n", M, roi_s);
    int K = roi_e - roi_s + 1; if (K > Kmax) K = Kmax;

    uint8_t *first = load_frame(seq, 1, s);            /* sets W0,H0 */
    FILE *f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "cannot write %s (does the folder exist?)\n", out); return 1; }
    int32_t hdr[4] = { W0, H0, M, K };
    fwrite(hdr, 4, 4, f);
    size_t n = (size_t)W0 * H0;
    fwrite(first, 1, n, f);
    for (i = 2; i <= M; i++) { uint8_t *b = load_frame(seq, i, s); fwrite(b, 1, n, f); free(b); }
    for (i = 0; i < K; i++) {
        uint8_t *b = load_frame(seq, roi_s + i, s); fwrite(b, 1, n, f); free(b);
    }
    fclose(f);
    printf("wrote %s: %dx%d, M=%d, K=%d\n", out, W0, H0, M, K);
    return 0;
}
