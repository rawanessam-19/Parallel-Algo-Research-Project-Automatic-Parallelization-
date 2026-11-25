
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

double get_time() {
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);

    return (double)counter.QuadPart / frequency.QuadPart;
}

int main(int argc, char *argv[]) {
    int n = 128;

    if (argc > 1) {
        n = atoi(argv[1]);
    }

    if (n <= 0) {
        printf("Invalid matrix size.\n");
        return 1;
    }

    double *A = malloc((size_t)n * n * sizeof(double));
    double *B = malloc((size_t)n * n * sizeof(double));
    double *C = calloc((size_t)n * n, sizeof(double));

    if (A == NULL || B == NULL || C == NULL) {
        printf("Memory allocation failed.\n");
        free(A);
        free(B);
        free(C);
        return 1;
    }

    // Initialize matrices
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i * n + j] = 1.0;
            B[i * n + j] = 2.0;
        }
    }

    // Sequential matrix multiplication
    double start = get_time();

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                C[i * n + j] +=
                    A[i * n + k] * B[k * n + j];
            }
        }
    }

    double end = get_time();

    // Calculate checksum
    double checksum = 0.0;

    for (int i = 0; i < n * n; i++) {
        checksum += C[i];
    }

    printf("Sequential Matrix Multiplication\n");
    printf("Matrix size: %d x %d\n", n, n);
    printf("Execution time: %.6f seconds\n", end - start);
    printf("Checksum: %.2f\n", checksum);

    free(A);
    free(B);
    free(C);

    return 0;
}
