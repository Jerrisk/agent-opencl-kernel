// Single-head scaled dot-product attention using Apple Accelerate (BLAS + vDSP/vForce).
//
//   S = (1/sqrt(D)) * Q * K^T      cblas_sgemm, scale folded into alpha
//   S = row_softmax(S)             vDSP_maxv -> vDSP_vsadd(-max) -> vvexpf -> vDSP_sve -> vDSP_vsmul(1/sum)
//   O = S * V                      cblas_sgemm
//
// Build:
//   clang -O3 -march=armv8.1-a -Wall -Wextra -DACCELERATE_NEW_LAPACK \
//         accelerate/attn_accelerate.c -o bin/attn_accelerate -lm -framework Accelerate
// Usage: bin/attn_accelerate [N D]   (default N = 1024, D = 64)
// Threading: Accelerate's BLAS is multi-threaded by default; set VECLIB_MAXIMUM_THREADS=1 for single-thread.

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK  // 使用新版 CBLAS 头文件（旧接口在 macOS 13.3 起弃用）
#endif
#include <Accelerate/Accelerate.h>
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

// Accelerate attention. S is a caller-provided N*N scratch buffer.
void attention_accelerate(const float *Q, const float *K, const float *V, float *O, float *S, int N, int D) {
    const float scale = 1.0f / sqrtf((float)D);

    // 1. S = scale * Q (N x D) * K^T (D x N)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, N, D,
                scale, Q, D, K, D, 0.0f, S, N);

    // 2. Row-wise softmax
    const vDSP_Length n = (vDSP_Length)N;
    const int ni = N;
    for (int i = 0; i < N; i++) {
        float *row = S + (size_t)i * N;
        float max_val, sum;
        vDSP_maxv(row, 1, &max_val, n);
        float neg_max = -max_val;
        vDSP_vsadd(row, 1, &neg_max, row, 1, n);
        vvexpf(row, row, &ni);
        vDSP_sve(row, 1, &sum, n);
        float inv_sum = 1.0f / sum;
        vDSP_vsmul(row, 1, &inv_sum, row, 1, n);
    }

    // 3. O = S (N x N) * V (N x D)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, N,
                1.0f, S, N, V, D, 0.0f, O, D);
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

int main(int argc, char **argv) {
    int N = 1024; // sequence length
    int D = 64;   // head dimension
    if (argc >= 3) {
        N = atoi(argv[1]);
        D = atoi(argv[2]);
        if (N <= 0 || D <= 0) {
            fprintf(stderr, "Usage: %s [N D]\n", argv[0]);
            return 1;
        }
    }

    float *Q = alloc_f32((size_t)N * D);
    float *K = alloc_f32((size_t)N * D);
    float *V = alloc_f32((size_t)N * D);
    float *O_ref = alloc_f32((size_t)N * D);
    float *O_acc = alloc_f32((size_t)N * D);
    float *S = alloc_f32((size_t)N * N);

    if (!Q || !K || !V || !O_ref || !O_acc || !S) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    srand(42);
    for (size_t i = 0; i < (size_t)N * D; i++) {
        Q[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        K[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        V[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    }

    attention_ref(Q, K, V, O_ref, N, D);
    attention_accelerate(Q, K, V, O_acc, S, N, D);

    float max_diff = 0.0f;
    for (size_t i = 0; i < (size_t)N * D; i++) {
        float diff = fabsf(O_ref[i] - O_acc[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("Config: N = %d, D = %d\n", N, D);
    printf("Max abs diff (Accelerate vs Scalar): %.8f\n", max_diff);

    const int iters = 20;      // Accelerate 每轮次数
    const int ref_iters = 3;   // 标量参考很慢，每轮少跑几次
    double runs_ref[REPEATS], runs_acc[REPEATS];

    // 预热
    for (int it = 0; it < 3; it++) attention_accelerate(Q, K, V, O_acc, S, N, D);

    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < ref_iters; it++) attention_ref(Q, K, V, O_ref, N, D);
        runs_ref[r] = (now_ms() - t0) / ref_iters;
    }
    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) attention_accelerate(Q, K, V, O_acc, S, N, D);
        runs_acc[r] = (now_ms() - t0) / iters;
    }
    timing_t t_ref = summarize(runs_ref, REPEATS);
    timing_t t_acc = summarize(runs_acc, REPEATS);

    print_timing("Scalar time", t_ref);
    print_timing("Accel time", t_acc);
    printf("Speedup     : %.2fx  (median / median)\n", t_ref.median / t_acc.median);

    free(Q); free(K); free(V); free(O_ref); free(O_acc); free(S);
    const float tol = 1e-4f;
    int ok = max_diff < tol;
    printf("Result      : %s (max abs diff %.2e, tolerance %.0e)\n", ok ? "PASS" : "FAIL", max_diff, tol);
    return ok ? 0 : 1;
}
