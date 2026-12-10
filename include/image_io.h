#ifndef IMAGE_IO_H
#define IMAGE_IO_H

typedef struct {
    int width, height;
    unsigned char *pixels;
    char source[260];
} GrayImage;

GrayImage load_image(const char *file_path);

int load_images(const char *folder, GrayImage **out, int *count);

int save_image(const GrayImage *image, const char *file_path);

void free_image(GrayImage *image);
void free_images(GrayImage *images, int count);

#endif