/* compare_masks.c - count mismatching pixels between two mask files.
 * Mask file: int32 w,h,K then K*w*h bytes (written by write_masks in common.h).
 * Build: cl /O2 tools\compare_masks.c /Fe:bin\compare_masks.exe /Fo:build\
 * Run  : bin\compare_masks.exe a.bin b.bin      (exit code 0 = identical)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static uint8_t *rd(const char *p, int32_t h[3], size_t *len) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(3); }
    if (fread(h, 4, 3, f) != 3) { fprintf(stderr, "bad header %s\n", p); exit(3); }
    *len = (size_t)h[0] * h[1] * h[2];
    uint8_t *b = (uint8_t *)malloc(*len);
    if (!b || fread(b, 1, *len, f) != *len) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s a.bin b.bin\n", argv[0]); return 3; }
    int32_t ha[3], hb[3]; size_t la, lb;
    uint8_t *a = rd(argv[1], ha, &la), *b = rd(argv[2], hb, &lb);
    if (la != lb || ha[0] != hb[0] || ha[1] != hb[1] || ha[2] != hb[2]) {
        printf("DIFFERENT SHAPE\n"); return 2;
    }
    size_t bad = 0, i;
    for (i = 0; i < la; i++) bad += (a[i] != b[i]);
    printf("mismatching pixels: %zu of %zu%s\n", bad, la, bad ? "" : "  -> pixel-identical");
    return bad ? 1 : 0;
}
