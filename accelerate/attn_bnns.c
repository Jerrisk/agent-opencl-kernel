// Single-head scaled dot-product attention using Apple BNNS (Accelerate's neural-network library).
//
// API path used: BNNSFilterCreateLayerMultiheadAttention + BNNSApplyMultiheadAttention
//   - num_heads = 1, d_model = d_key = d_value = D.
//   - Q/K/V/output projection weights are D x D identity matrices, all biases NULL,
//     no key_attn_bias/value_attn_bias, add_zero_attn = false, dropout = 0, no masks.
//   - BNNS scales scores by 1/sqrt(d_key) = 1/sqrt(D), so the result equals
//     O = softmax(Q * K^T / sqrt(D)) * V.
//
// Why this path:
//   - It is the only BNNS primitive that computes the whole attention block in one call.
//   - On this SDK (macOS 26) *every* non-graph BNNS layer API, including the MHA layer and the
//     BNNSMatMul / activation fallback, is marked __API_DEPRECATED("Use BNNSGraph* APIs",
//     macos(11.0, 15.0)). So the fallback would be no less deprecated; we compile with
//     -Wno-deprecated-declarations either way. The APIs still work at runtime.
//   - BNNSGraph (the replacement) is not used: from C its only entry point is
//     BNNSGraphCompileFromFile(), which requires a CoreML model package (.mlmodelc/.mlpackage)
//     on disk; there is no C graph-builder API. That is far heavier than this demo warrants.
//
// Overhead vs. a hand-written kernel:
//   - 4 extra D x D identity projections (Q, K, V in; output out): 4*N*D^2 = 16.8M MACs at
//     N=1024, D=64, vs. 2*N^2*D = 134M MACs for the core QK^T + PV -- about +12.5% arithmetic,
//     plus extra memory passes for the projected copies.
//   - Workspace is queried once and allocated outside the timed loop (otherwise BNNS would
//     allocate internally on every call). Filter creation is also outside the timed loop.
//     Pitfall: when passing a workspace pointer, workspace_size must also be passed (non-NULL);
//     with workspace != NULL and workspace_size == NULL the apply call returns an error.
//
// Threading: BNNS uses BNNSFilterParameters.n_threads (0 = default/all), not VECLIB_MAXIMUM_THREADS.
// For convenience this program forwards VECLIB_MAXIMUM_THREADS (if set) into n_threads.
//
// Build:
//   clang -O3 -march=armv8.1-a -Wall -Wextra -Wno-deprecated-declarations -DACCELERATE_NEW_LAPACK \
//         accelerate/attn_bnns.c -o bin/attn_bnns -lm -framework Accelerate

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK  // 使用新版 CBLAS 头文件（旧接口在 macOS 13.3 起弃用）
#endif
#include <Accelerate/Accelerate.h>
// BNNS 非 Graph 接口自 macOS 15 起全部标记弃用（运行时仍可用），这里屏蔽对应警告
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Scalar reference: O = softmax(Q * K^T / sqrt(D)) * V  (identical to neon/attn_neon.c)
void attention_ref(const float *Q, const float *K, const float *V, float *O, int N, int D) {
    float *S = (float *)malloc((size_t)N * N * sizeof(float));
    float scale = 1.0f / sqrtf((float)D);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int d = 0; d < D; d++) sum += Q[i * D + d] * K[j * D + d];
            S[i * N + j] = sum * scale;
        }
        float max_val = S[i * N];
        for (int j = 1; j < N; j++) if (S[i * N + j] > max_val) max_val = S[i * N + j];

        float sum_exp = 0.0f;
        for (int j = 0; j < N; j++) {
            S[i * N + j] = expf(S[i * N + j] - max_val);
            sum_exp += S[i * N + j];
        }
        for (int j = 0; j < N; j++) S[i * N + j] /= sum_exp;

        for (int d = 0; d < D; d++) {
            float sum = 0.0f;
            for (int j = 0; j < N; j++) sum += S[i * N + j] * V[j * D + d];
            O[i * D + d] = sum;
        }
    }
    free(S);
}

static float *alloc_f32(size_t count) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, count * sizeof(float)) != 0) return NULL;
    return (float *)ptr;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// 计时统计：把基准拆成 REPEATS 轮，每轮跑 iters 次取平均，
// 再对 REPEATS 个轮均值取中位数 / 最小 / 最大，避免单次平均被抖动带偏。
#define REPEATS 7
typedef struct { double median, min, max; } timing_t;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static timing_t summarize(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    timing_t t = { (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]), v[0], v[n - 1] };
    return t;
}

static void print_timing(const char *label, timing_t t) {
    printf("%-12s: %.3f ms  (median of %d runs, min %.3f, max %.3f)\n",
           label, t.median, REPEATS, t.min, t.max);
}

// N x D row-major float32 matrix (BNNSDataLayoutRowMajorMatrix: size[0] = cols, size[1] = rows).
static BNNSNDArrayDescriptor desc_rowmajor(float *data, size_t rows, size_t cols) {
    BNNSNDArrayDescriptor d;
    memset(&d, 0, sizeof(d));
    d.layout = BNNSDataLayoutRowMajorMatrix;
    d.size[0] = cols;
    d.size[1] = rows;
    d.data = data;
    d.data_type = BNNSDataTypeFloat32;
    return d;
}

// Single-head MHA projection weights (d_in x d_out x 1 head).
static BNNSNDArrayDescriptor desc_mha_weights(float *data, size_t d_in, size_t d_out) {
    BNNSNDArrayDescriptor d;
    memset(&d, 0, sizeof(d));
    d.layout = BNNSDataLayoutMHA_DHK;
    d.size[0] = d_in;
    d.size[1] = d_out;
    d.size[2] = 1;
    d.data = data;
    d.data_type = BNNSDataTypeFloat32;
    return d;
}

typedef struct {
    BNNSFilter filter;
    void *workspace;
    size_t ws_size;
} bnns_attn_t;

static inline int attention_bnns(bnns_attn_t *a, const float *Q, const float *K, const float *V, float *O) {
    return BNNSApplyMultiheadAttention(a->filter, 1,
                                       Q, 0, K, 0, NULL, 0, V, 0, O, 0,
                                       NULL, NULL, NULL,
                                       a->workspace ? &a->ws_size : NULL, a->workspace);
}

int main(void) {
    const int N = 1024; // sequence length
    const int D = 64;   // head dimension
    float *Q = alloc_f32((size_t)N * D);
    float *K = alloc_f32((size_t)N * D);
    float *V = alloc_f32((size_t)N * D);
    float *O_ref = alloc_f32((size_t)N * D);
    float *O_bnns = alloc_f32((size_t)N * D);
    float *W_eye = alloc_f32((size_t)D * D); // shared identity projection (symmetric, so layout-agnostic)

    if (!Q || !K || !V || !O_ref || !O_bnns || !W_eye) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    srand(42);
    for (size_t i = 0; i < (size_t)N * D; i++) {
        Q[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        K[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        V[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    }
    memset(W_eye, 0, (size_t)D * D * sizeof(float));
    for (int i = 0; i < D; i++) W_eye[i * D + i] = 1.0f;

    // ---- Build the BNNS multi-head attention filter (setup, not timed) ----
    BNNSLayerParametersMultiheadAttention p;
    memset(&p, 0, sizeof(p));
    p.query.target_desc  = desc_rowmajor(Q, (size_t)N, (size_t)D);
    p.query.weights      = desc_mha_weights(W_eye, (size_t)D, (size_t)D);
    p.key.target_desc    = desc_rowmajor(K, (size_t)N, (size_t)D);
    p.key.weights        = desc_mha_weights(W_eye, (size_t)D, (size_t)D);
    p.value.target_desc  = desc_rowmajor(V, (size_t)N, (size_t)D);
    p.value.weights      = desc_mha_weights(W_eye, (size_t)D, (size_t)D);
    p.output.target_desc = desc_rowmajor(O_bnns, (size_t)N, (size_t)D);
    p.output.weights     = desc_rowmajor(W_eye, (size_t)D, (size_t)D); // (heads*d_value) x d_model
    // all .bias.data, key_attn_bias.data, value_attn_bias.data are NULL from memset
    p.add_zero_attn = false;
    p.dropout = 0.0f;
    p.seed = 0;

    BNNSFilterParameters fp;
    memset(&fp, 0, sizeof(fp));
    const char *thr = getenv("VECLIB_MAXIMUM_THREADS");
    if (thr && atoi(thr) > 0) fp.n_threads = (size_t)atoi(thr);

    bnns_attn_t a = { NULL, NULL, 0 };
    a.filter = BNNSFilterCreateLayerMultiheadAttention(&p, &fp);
    if (!a.filter) {
        fprintf(stderr, "BNNSFilterCreateLayerMultiheadAttention failed\n");
        return 1;
    }
    // Query workspace size once, allocate outside the timed loop.
    if (BNNSApplyMultiheadAttention(a.filter, 1, Q, 0, K, 0, NULL, 0, V, 0, O_bnns, 0,
                                    NULL, NULL, NULL, &a.ws_size, NULL) != 0) {
        fprintf(stderr, "BNNS workspace size query failed\n");
        return 1;
    }
    if (a.ws_size > 0) {
        if (posix_memalign(&a.workspace, 64, a.ws_size) != 0) {
            fprintf(stderr, "Allocation failed\n");
            return 1;
        }
    }

    attention_ref(Q, K, V, O_ref, N, D);
    if (attention_bnns(&a, Q, K, V, O_bnns) != 0) {
        fprintf(stderr, "BNNSApplyMultiheadAttention failed\n");
        return 1;
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < (size_t)N * D; i++) {
        float diff = fabsf(O_ref[i] - O_bnns[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("Config: N = %d, D = %d\n", N, D);
    printf("BNNS        : MHA filter, 1 head, identity projections, n_threads = %zu (0 = default), workspace %zu B\n",
           fp.n_threads, a.ws_size);
    printf("Max abs diff (BNNS vs Scalar): %.8f\n", max_diff);

    const int iters = 20;      // BNNS 每轮次数
    const int ref_iters = 3;   // 标量参考很慢，每轮少跑几次
    double runs_ref[REPEATS], runs_bnns[REPEATS];

    // 预热
    for (int it = 0; it < 3; it++) attention_bnns(&a, Q, K, V, O_bnns);

    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < ref_iters; it++) attention_ref(Q, K, V, O_ref, N, D);
        runs_ref[r] = (now_ms() - t0) / ref_iters;
    }
    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) attention_bnns(&a, Q, K, V, O_bnns);
        runs_bnns[r] = (now_ms() - t0) / iters;
    }
    timing_t t_ref = summarize(runs_ref, REPEATS);
    timing_t t_bnns = summarize(runs_bnns, REPEATS);

    print_timing("Scalar time", t_ref);
    print_timing("BNNS time", t_bnns);
    printf("Speedup     : %.2fx  (median / median)\n", t_ref.median / t_bnns.median);

    BNNSFilterDestroy(a.filter);
    free(a.workspace);
    free(Q); free(K); free(V); free(O_ref); free(O_bnns); free(W_eye);
    const float tol = 1e-4f;
    int ok = max_diff < tol;
    printf("Result      : %s (max abs diff %.2e, tolerance %.0e)\n", ok ? "PASS" : "FAIL", max_diff, tol);
    return ok ? 0 : 1;
}
