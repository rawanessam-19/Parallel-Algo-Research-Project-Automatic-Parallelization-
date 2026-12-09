#include "preprocessing.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

float *calculate_mean_background(const GrayImage *frames, int frame_count, int M)
{
    int width, height, f;
    size_t pixel_count, i;
    float *background;

    if (!frames || frame_count <= 0) { fprintf(stderr, "No frames available.\n"); return NULL; }
    if (M <= 0 || M > frame_count)   { fprintf(stderr, "Invalid background frame count.\n"); return NULL; }

    width = frames[0].width; height = frames[0].height;
    pixel_count = (size_t)width * height;
    background = (float *)calloc(pixel_count, sizeof(float));
    if (!background) return NULL;

    /* accumulate the first M frames */
    for (f = 0; f < M; f++) {
        const unsigned char *px = frames[f].pixels;
        if (frames[f].width != width || frames[f].height != height) {
            fprintf(stderr, "Frame dimensions do not match.\n");
            free(background); return NULL;
        }
        for (i = 0; i < pixel_count; i++) background[i] += (float)px[i];
    }
    /* mean */
    for (i = 0; i < pixel_count; i++) background[i] /= (float)M;
    return background;
}

GrayImage background_to_image(const float *background, int width, int height)
{
    GrayImage img = {0};
    size_t pixel_count = (size_t)width * height, i;

    img.width = width; img.height = height;
    img.pixels = (unsigned char *)malloc(pixel_count);
    if (!img.pixels) return img;
    for (i = 0; i < pixel_count; i++) {
        float v = roundf(background[i]);
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        img.pixels[i] = (unsigned char)v;
    }
    return img;
}
