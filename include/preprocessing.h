#ifndef PREPROCESSING_H
#define PREPROCESSING_H
#include "image_io.h"

/* Mean of the first M frames, one float per pixel. Returns malloc'ed array or NULL. */
float *calculate_mean_background(const GrayImage *frames, int frame_count, int M);

/* Round + clamp the float background to an 8-bit image. */
GrayImage background_to_image(const float *background, int width, int height);

#endif
