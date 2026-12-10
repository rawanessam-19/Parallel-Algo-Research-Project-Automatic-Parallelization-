
#define _CRT_SECURE_NO_WARNINGS

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "stb_image.h"
#include "stb_image_write.h"
#include "image_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
    #include <windows.h>
    #include <direct.h>
    #define MAKE_DIR(p) _mkdir(p)
#else
    #include <dirent.h>
    #include <sys/stat.h>
    #define MAKE_DIR(p) mkdir((p), 0755)
#endif

/* Load one image as grayscale. */
GrayImage load_image(const char *file_path)
{
    GrayImage img;
    int channels;
    const char *name;

    memset(&img, 0, sizeof(img));

    img.pixels = stbi_load(
        file_path,
        &img.width,
        &img.height,
        &channels,
        1
    );

    if (!img.pixels) {
        fprintf(stderr, "Failed to read image: %s\n", file_path);
        return img;
    }

    name = strrchr(file_path, '/');
    if (!name)
        name = strrchr(file_path, '\\');

    strncpy(
        img.source,
        name ? name + 1 : file_path,
        sizeof(img.source) - 1
    );

    return img;
}

/* Check supported image extensions. */
static int has_image_ext(const char *name)
{
    const char *dot = strrchr(name, '.');
    char ext[8];
    size_t i;

    if (!dot || strlen(dot) >= sizeof(ext))
        return 0;

    for (i = 0; dot[i]; i++)
        ext[i] = (char)tolower((unsigned char)dot[i]);

    ext[i] = '\0';

    return !strcmp(ext, ".jpg") ||
           !strcmp(ext, ".jpeg") ||
           !strcmp(ext, ".png") ||
           !strcmp(ext, ".bmp");
}

/* Sort image names alphabetically. */
static int cmp_names(const void *a, const void *b)
{
    return strcmp(
        *(char *const *)a,
        *(char *const *)b
    );
}

/* Collect image filenames from a folder. */
static int list_files(const char *folder, char ***names_out)
{
    char **names = NULL;
    int n = 0;
    int cap = 0;

    *names_out = NULL;

#ifdef _WIN32

    char pattern[1024];
    WIN32_FIND_DATAA fd;
    HANDLE h;

    snprintf(pattern, sizeof(pattern), "%s\\*", folder);

    h = FindFirstFileA(pattern, &fd);

    if (h == INVALID_HANDLE_VALUE)
        return -1;

    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            continue;

        if (!has_image_ext(fd.cFileName))
            continue;

        if (n == cap) {
            int new_cap = cap ? cap * 2 : 256;
            char **temp = realloc(names, new_cap * sizeof(*names));

            if (!temp)
                goto allocation_error;

            names = temp;
            cap = new_cap;
        }

        names[n] = _strdup(fd.cFileName);

        if (!names[n])
            goto allocation_error;

        n++;

    } while (FindNextFileA(h, &fd));

    FindClose(h);

#else

    DIR *d = opendir(folder);
    struct dirent *e;

    if (!d)
        return -1;

    while ((e = readdir(d)) != NULL) {

        if (!has_image_ext(e->d_name))
            continue;

        if (n == cap) {
            int new_cap = cap ? cap * 2 : 256;
            char **temp = realloc(names, new_cap * sizeof(*names));

            if (!temp)
                goto allocation_error;

            names = temp;
            cap = new_cap;
        }

        names[n] = strdup(e->d_name);

        if (!names[n])
            goto allocation_error;

        n++;
    }

    closedir(d);

#endif

    if (n > 1)
        qsort(names, n, sizeof(*names), cmp_names);

    *names_out = names;

    return n;

allocation_error:

#ifdef _WIN32
    FindClose(h);
#else
    closedir(d);
#endif

    for (int i = 0; i < n; i++)
        free(names[i]);

    free(names);

    return -1;
}

/* Load all images in a folder. */
int load_images(const char *folder, GrayImage **out, int *count)
{
    char **names = NULL;
    char path[1024];

    GrayImage *imgs;
    int n;
    int i;

    *out = NULL;
    *count = 0;

    n = list_files(folder, &names);

    if (n < 0) {
        fprintf(stderr, "Invalid folder or allocation failure: %s\n", folder);
        return 1;
    }

    if (n == 0) {
        fprintf(stderr, "No images found in: %s\n", folder);
        return 2;
    }

    imgs = (GrayImage *)calloc((size_t)n, sizeof(*imgs));

    if (!imgs) {
        for (i = 0; i < n; i++)
            free(names[i]);

        free(names);

        fprintf(stderr, "Memory allocation failed.\n");
        return 4;
    }

    for (i = 0; i < n; i++) {

        snprintf(path, sizeof(path), "%s/%s", folder, names[i]);

        imgs[i] = load_image(path);

        if (!imgs[i].pixels ||
            imgs[i].width != imgs[0].width ||
            imgs[i].height != imgs[0].height) {

            if (imgs[i].pixels)
                fprintf(stderr, "Image dimensions do not match: %s\n", path);

            free_images(imgs, i + 1);

            for (int j = 0; j < n; j++)
                free(names[j]);

            free(names);

            return 3;
        }
    }

    for (i = 0; i < n; i++)
        free(names[i]);

    free(names);

    *out = imgs;
    *count = n;

    return 0;
}

/* Save a grayscale image as PNG. */
int save_image(const GrayImage *image, const char *file_path)
{
    char dir[1024];
    char *slash;

    if (!image ||
        image->width <= 0 ||
        image->height <= 0 ||
        !image->pixels) {

        fprintf(stderr, "Invalid image dimensions or pixel data.\n");
        return 1;
    }

    strncpy(dir, file_path, sizeof(dir) - 1);
    dir[sizeof(dir) - 1] = '\0';

    slash = strrchr(dir, '/');

    if (!slash)
        slash = strrchr(dir, '\\');

    if (slash) {
        *slash = '\0';

        if (dir[0])
            MAKE_DIR(dir);
    }

    if (!stbi_write_png(
            file_path,
            image->width,
            image->height,
            1,
            image->pixels,
            image->width)) {

        fprintf(stderr, "Failed to save image: %s\n", file_path);
        return 2;
    }

    return 0;
}

/* Release one image. */
void free_image(GrayImage *image)
{
    if (image) {
        stbi_image_free(image->pixels);
        image->pixels = NULL;
    }
}

/* Release an array of images. */
void free_images(GrayImage *images, int count)
{
    if (!images)
        return;

    for (int i = 0; i < count; i++)
        free_image(&images[i]);

    free(images);
}
