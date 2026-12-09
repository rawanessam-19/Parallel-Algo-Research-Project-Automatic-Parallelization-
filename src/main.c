/* bgsub_main.c - sequential background subtraction on a folder of frames.
 * Build (MSVC): cl /O2 bgsub_main.c image_io.c preprocessing.c /Fe:bgsub.exe
 * Build (GCC) : gcc -O3 bgsub_main.c image_io.c preprocessing.c -o bgsub -lm
 * Run         : bgsub <input_folder> <M training frames> <threshold> <out_folder>
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "image_io.h"
#include "preprocessing.h"

int main(int argc, char **argv)
{
    GrayImage *frames; int count, M, T, k;
    float *bg; GrayImage bg_img, mask;
    char path[1024]; size_t n, i;

    if (argc < 5) { fprintf(stderr, "usage: %s input_folder M threshold out_folder\n", argv[0]); return 1; }
    M = atoi(argv[2]); T = atoi(argv[3]);

    if (load_images(argv[1], &frames, &count)) return 1;
    printf("loaded %d frames (%dx%d)\n", count, frames[0].width, frames[0].height);

    bg = calculate_mean_background(frames, count, M);
    if (!bg) return 1;
    n = (size_t)frames[0].width * frames[0].height;

    bg_img = background_to_image(bg, frames[0].width, frames[0].height);
    snprintf(path, sizeof path, "%s/background.png", argv[4]);
    save_image(&bg_img, path);

    mask.width = frames[0].width; mask.height = frames[0].height;
    mask.pixels = (unsigned char *)malloc(n);
    for (k = M; k < count; k++) {                    /* frames after the training set */
        for (i = 0; i < n; i++)
            mask.pixels[i] = (fabsf((float)frames[k].pixels[i] - bg[i]) > (float)T) ? 255 : 0;
        snprintf(path, sizeof path, "%s/mask_%06d.png", argv[4], k + 1);
        if (save_image(&mask, path)) return 1;
    }
    printf("wrote background + %d masks to %s\n", count - M, argv[4]);
    return 0;
}
