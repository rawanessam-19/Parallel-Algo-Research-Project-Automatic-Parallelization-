// ispc_kernel.ispc - SPMD-on-SIMD kernels for background subtraction.
//
// Build: ispc -O3 --target=host src/ispc_kernel.ispc -o build/ispc_kernel.o -h build/ispc_kernel_ispc.h
//
// Both kernels work on the pixel range [lo, hi) so that the C driver can give
// each OpenMP thread its own block (ispc_omp build). With lo = 0 and hi = n a
// single call covers the whole frame (plain ispc build, one core).
// `n` is the frame size in pixels and is also the stride between frames.

export void estimate_background_ispc(uniform const uint8 train[], uniform int M,
                                     uniform int n, uniform int lo, uniform int hi,
                                     uniform uint32 sum[]) {
    foreach (i = lo ... hi) {
        uint32 s = 0;
        for (uniform int j = 0; j < M; j++)
            s += (uint32)train[(uniform int64)j * n + i];
        sum[i] = s;
    }
}

export void classify_frame_ispc(uniform const uint8 cur[], uniform int lo, uniform int hi,
                                uniform const uint32 sum[], uniform int M,
                                uniform int thr, uniform uint8 out[]) {
    foreach (i = lo ... hi) {
        int d = (int)cur[i] * M - (int)sum[i];
        if (d < 0) d = -d;
        out[i] = (d > thr) ? (uint8)255 : (uint8)0;
    }
}
