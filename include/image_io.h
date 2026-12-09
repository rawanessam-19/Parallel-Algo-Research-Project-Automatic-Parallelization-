#ifndef IMAGE_IO_H
#define IMAGE_IO_H

typedef struct {
    int width, height;
    unsigned char *pixels;      /* width*height grayscale bytes, NULL = empty */
    char source[260];           /* file name the image came from */
} GrayImage;

/* Load one image as grayscale. On failure returns an image with pixels == NULL. */
GrayImage load_image(const char *file_path);

/* Load every .jpg/.jpeg/.png/.bmp in a folder, sorted by file name.
 * Returns 0 on success; *out is malloc'ed (free with free_images). */
int load_images(const char *folder, GrayImage **out, int *count);

/* Save as PNG (use a .png file name). Creates the parent folder (one level). Returns 0 on success. */
int save_image(const GrayImage *image, const char *file_path);

void free_image(GrayImage *image);
void free_images(GrayImage *images, int count);

#endif
