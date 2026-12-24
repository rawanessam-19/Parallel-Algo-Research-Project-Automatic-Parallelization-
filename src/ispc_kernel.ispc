// ISPC kernels for the two stages.
//
// They work on pixels lo to hi-1, so in the ispc_omp build each thread can take
// its own block. The normal ispc build just passes 0 and n (the whole frame).
// n is the frame size, so train[j * n + i] is pixel i of frame j.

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
