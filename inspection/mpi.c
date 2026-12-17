/*
 * mpi.c - distributed-memory version (message passing). Runs on one multicore
 * machine: all MPI processes are placed on its cores.
 *
 * Build : mpicc -O3 src/mpi.c -o bin/mpi -lm
 * Run   : mpirun -np 4 bin/mpi data/highway_x1.bin -r 10 -T 30 [-o results/masks/mpi_4.bin]
 *         (Windows / MS-MPI:  mpiexec -n 4 bin\mpi.exe data\highway_x1.bin)
 *
 * Decomposition: the pixel range [0,n) is split into np contiguous chunks.
 * Rank 0 reads the data, then sends every rank *its chunk of every frame* using
 * an MPI_Type_vector (M or K frames, chunk bytes each, stride n). Every rank
 * computes locally, and rank 0 gathers the mask chunks back with the same
 * kind of datatype. Timings are the MAX over ranks of each phase.
 *   comp = background + threshold,  comm = scatter + gather.
 */
#include <mpi.h>
#include "common.h"

static void estimate_background(const uint8_t *__restrict train, int M, int n,
                                uint32_t *__restrict sum) {
    for (int i = 0; i < n; i++) {
        uint32_t s = 0;
        for (int j = 0; j < M; j++) s += train[(size_t)j * n + i];
        sum[i] = s;
    }
}

static void classify(const uint8_t *__restrict test, int K, int n,
                     const uint32_t *__restrict sum, int M, int T,
                     uint8_t *__restrict mask) {
    const int32_t thr = (int32_t)T * M;
    for (int k = 0; k < K; k++) {
        const uint8_t *cur = test + (size_t)k * n;
        uint8_t *out = mask + (size_t)k * n;
        for (int i = 0; i < n; i++) {
            int32_t d = (int32_t)cur[i] * M - (int32_t)sum[i];
            if (d < 0) d = -d;
            out[i] = (d > thr) ? 255 : 0;
        }
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, np;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);

    Opts o = parse_args(argc, argv);
    Data d;
    memset(&d, 0, sizeof(d));
    int hdr[4] = { 0, 0, 0, 0 };
    if (rank == 0) {
        if (!o.data || load_data(o.data, &d)) { usage(argv[0]); MPI_Abort(MPI_COMM_WORLD, 1); }
        hdr[0] = d.w; hdr[1] = d.h; hdr[2] = d.M; hdr[3] = d.K;
    }
    MPI_Bcast(hdr, 4, MPI_INT, 0, MPI_COMM_WORLD);
    const int w = hdr[0], h = hdr[1], M = hdr[2], K = hdr[3];
    const int n = w * h;

    /* chunk sizes / offsets (in pixels) */
    int *cnt = (int *)malloc(sizeof(int) * np);
    int *off = (int *)malloc(sizeof(int) * np);
    int base = n / np, rem = n % np;
    for (int r = 0; r < np; r++) {
        cnt[r] = base + (r < rem ? 1 : 0);
        off[r] = r * base + (r < rem ? r : rem);
    }
    const int ln = cnt[rank];

    uint8_t *ltrain = (uint8_t *)malloc((size_t)M * ln);
    uint8_t *ltest = (uint8_t *)malloc((size_t)K * ln);
    uint8_t *lmask = (uint8_t *)malloc((size_t)K * ln);
    uint32_t *lsum = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)ln);
    uint8_t *mask = (rank == 0) ? (uint8_t *)malloc((size_t)K * n) : NULL;

    /* derived datatypes on rank 0: "chunk r of every frame" */
    MPI_Datatype *vtrain = NULL, *vtest = NULL;
    if (rank == 0) {
        vtrain = (MPI_Datatype *)malloc(sizeof(MPI_Datatype) * np);
        vtest = (MPI_Datatype *)malloc(sizeof(MPI_Datatype) * np);
        for (int r = 1; r < np; r++) {
            MPI_Type_vector(M, cnt[r], n, MPI_BYTE, &vtrain[r]); MPI_Type_commit(&vtrain[r]);
            MPI_Type_vector(K, cnt[r], n, MPI_BYTE, &vtest[r]);  MPI_Type_commit(&vtest[r]);
        }
    }

    double *bg = (double *)malloc(sizeof(double) * o.reps);
    double *th = (double *)malloc(sizeof(double) * o.reps);
    double *cm = (double *)malloc(sizeof(double) * o.reps);

    for (int rep = -1; rep < o.reps; rep++) {          /* rep = -1 : warm-up */
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        /* ---- scatter ---- */
        if (rank == 0) {
            for (int j = 0; j < M; j++)
                memcpy(ltrain + (size_t)j * ln, d.train + (size_t)j * n + off[0], (size_t)ln);
            for (int k = 0; k < K; k++)
                memcpy(ltest + (size_t)k * ln, d.test + (size_t)k * n + off[0], (size_t)ln);
            for (int r = 1; r < np; r++) {
                MPI_Send(d.train + off[r], 1, vtrain[r], r, 1, MPI_COMM_WORLD);
                MPI_Send(d.test + off[r], 1, vtest[r], r, 2, MPI_COMM_WORLD);
            }
        } else {
            MPI_Recv(ltrain, M * ln, MPI_BYTE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(ltest, K * ln, MPI_BYTE, 0, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        double t1 = MPI_Wtime();

        /* ---- local computation ---- */
        estimate_background(ltrain, M, ln, lsum);
        double t2 = MPI_Wtime();
        classify(ltest, K, ln, lsum, M, o.T, lmask);
        double t3 = MPI_Wtime();

        /* ---- gather ---- */
        if (rank == 0) {
            for (int k = 0; k < K; k++)
                memcpy(mask + (size_t)k * n + off[0], lmask + (size_t)k * ln, (size_t)ln);
            for (int r = 1; r < np; r++) {
                MPI_Datatype vm;
                MPI_Type_vector(K, cnt[r], n, MPI_BYTE, &vm); MPI_Type_commit(&vm);
                MPI_Recv(mask + off[r], 1, vm, r, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Type_free(&vm);
            }
        } else {
            MPI_Send(lmask, K * ln, MPI_BYTE, 0, 3, MPI_COMM_WORLD);
        }
        double t4 = MPI_Wtime();

        double loc[4] = { t1 - t0, t2 - t1, t3 - t2, t4 - t3 }, mx[4];
        MPI_Reduce(loc, mx, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0 && rep >= 0) {
            cm[rep] = mx[0] + mx[3];   /* scatter + gather */
            bg[rep] = mx[1];
            th[rep] = mx[2];
        }
    }

    if (rank == 0) {
        long long fg = count_fg(mask, (size_t)K * n);
        if (o.out) write_masks(o.out, w, h, K, mask);
        report("mpi", np, w, h, M, K, o.T, o.reps, bg, th, cm, fg);
    }
    MPI_Finalize();
    return 0;
}
