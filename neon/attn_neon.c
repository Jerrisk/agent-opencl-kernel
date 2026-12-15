#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// 4-wide vectorized exp(x) using Cephes polynomial approximation (float32 precision)
static inline float32x4_t exp_neon(float32x4_t x) {
    const float32x4_t exp_hi = vdupq_n_f32(88.3762626647949f);
    const float32x4_t exp_lo = vdupq_n_f32(-88.3762626647949f);
    const float32x4_t log2ef = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t half   = vdupq_n_f32(0.5f);
    const float32x4_t one    = vdupq_n_f32(1.0f);

    x = vminq_f32(x, exp_hi);
    x = vmaxq_f32(x, exp_lo);

    // fx = floor(x * log2(e) + 0.5)
    float32x4_t fx = vfmaq_f32(half, x, log2ef);
    int32x4_t emm0 = vcvtq_s32_f32(fx);
    float32x4_t tmp = vcvtq_f32_s32(emm0);
    uint32x4_t mask = vcgtq_f32(tmp, fx);
    fx = vsubq_f32(tmp, vbslq_f32(mask, one, vdupq_n_f32(0.0f)));

    // Reduce x to r in [-ln(2)/2, ln(2)/2]: x = x - fx * ln(2)
    const float32x4_t c1 = vdupq_n_f32(0.693359375f);
    const float32x4_t c2 = vdupq_n_f32(-2.12194440e-4f);
    x = vfmsq_f32(x, fx, c1);
    x = vfmsq_f32(x, fx, c2);

    // Polynomial approximation of exp(r)
    float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);
    y = vfmaq_f32(x, y, vmulq_f32(x, x));
    y = vaddq_f32(y, one);

    // Multiply by 2^fx by constructing the float exponent bits directly
    emm0 = vcvtq_s32_f32(fx);
    emm0 = vaddq_s32(emm0, vdupq_n_s32(0x7f));
    emm0 = vshlq_n_s32(emm0, 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(emm0));
}

static inline float hsum_f32x4(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(s, s), 0);
#endif
}

// Scalar reference: O = softmax(Q * K^T / sqrt(D)) * V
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

// NEON optimized single-head scaled dot-product attention
// Requirement: D must be a multiple of 4 (e.g., 32, 64, 128)
void attention_neon(const float *Q, const float *K, const float *V, float *O, float *S, int N, int D) {
    float scale = 1.0f / sqrtf((float)D);
    float32x4_t vscale = vdupq_n_f32(scale);

    // 1. Scores: S = (Q * K^T) * scale
    for (int i = 0; i < N; i++) {
        const float *qi = Q + i * D;
        for (int j = 0; j < N; j++) {
            const float *kj = K + j * D;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);

            int d = 0;
            for (; d + 16 <= D; d += 16) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(qi + d + 0),  vld1q_f32(kj + d + 0));
                acc1 = vfmaq_f32(acc1, vld1q_f32(qi + d + 4),  vld1q_f32(kj + d + 4));
                acc2 = vfmaq_f32(acc2, vld1q_f32(qi + d + 8),  vld1q_f32(kj + d + 8));
                acc3 = vfmaq_f32(acc3, vld1q_f32(qi + d + 12), vld1q_f32(kj + d + 12));
            }
            float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            for (; d < D; d += 4) {
                acc = vfmaq_f32(acc, vld1q_f32(qi + d), vld1q_f32(kj + d));
            }
            S[i * N + j] = hsum_f32x4(vmulq_f32(acc, vscale));
        }
    }

    // 2. Row-wise Softmax: S = exp(S - max) / sum(exp(S - max))
    for (int i = 0; i < N; i++) {
        float *row = S + i * N;

        float32x4_t vmax = vdupq_n_f32(-INFINITY);
        int j = 0;
        for (; j + 4 <= N; j += 4) vmax = vmaxq_f32(vmax, vld1q_f32(row + j));
#if defined(__aarch64__)
        float max_val = vmaxvq_f32(vmax);
#else
        float32x2_t m2 = vmax_f32(vget_low_f32(vmax), vget_high_f32(vmax));
        float max_val = vget_lane_f32(vpmax_f32(m2, m2), 0);
#endif
        for (; j < N; j++) if (row[j] > max_val) max_val = row[j];

        float32x4_t vsum = vdupq_n_f32(0.0f);
        float32x4_t voffset = vdupq_n_f32(-max_val);
        j = 0;
        for (; j + 4 <= N; j += 4) {
            float32x4_t e = exp_neon(vaddq_f32(vld1q_f32(row + j), voffset));
            vst1q_f32(row + j, e);
            vsum = vaddq_f32(vsum, e);
        }
        float sum = hsum_f32x4(vsum);
        for (; j < N; j++) {
            row[j] = expf(row[j] - max_val);
            sum += row[j];
        }

        float32x4_t vinv_sum = vdupq_n_f32(1.0f / sum);
        j = 0;
        for (; j + 4 <= N; j += 4) {
            vst1q_f32(row + j, vmulq_f32(vld1q_f32(row + j), vinv_sum));
        }
        for (; j < N; j++) row[j] /= sum;
    }

    // 3. Output: O = S * V (register-blocked over D in chunks of 16 floats)
    for (int i = 0; i < N; i++) {
        const float *pi = S + i * N;
        float *oi = O + i * D;
        int d = 0;
        for (; d + 16 <= D; d += 16) {
            float32x4_t o0 = vdupq_n_f32(0.0f);
            float32x4_t o1 = vdupq_n_f32(0.0f);
            float32x4_t o2 = vdupq_n_f32(0.0f);
            float32x4_t o3 = vdupq_n_f32(0.0f);
            for (int j = 0; j < N; j++) {
                float32x4_t p = vdupq_n_f32(pi[j]);
                const float *vj = V + j * D + d;
                o0 = vfmaq_f32(o0, vld1q_f32(vj + 0),  p);
                o1 = vfmaq_f32(o1, vld1q_f32(vj + 4),  p);
                o2 = vfmaq_f32(o2, vld1q_f32(vj + 8),  p);
                o3 = vfmaq_f32(o3, vld1q_f32(vj + 12), p);
            }
            vst1q_f32(oi + d + 0,  o0);
            vst1q_f32(oi + d + 4,  o1);
            vst1q_f32(oi + d + 8,  o2);
            vst1q_f32(oi + d + 12, o3);
        }
        for (; d < D; d += 4) {
            float32x4_t o0 = vdupq_n_f32(0.0f);
            for (int j = 0; j < N; j++) {
                o0 = vfmaq_f32(o0, vld1q_f32(V + j * D + d), vdupq_n_f32(pi[j]));
            }
            vst1q_f32(oi + d, o0);
        }
    }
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

int main(void) {
    const int N = 1024; // sequence length
    const int D = 64;   // head dimension (must be a multiple of 4)
    float *Q = alloc_f32((size_t)N * D);
    float *K = alloc_f32((size_t)N * D);
    float *V = alloc_f32((size_t)N * D);
    float *O_ref = alloc_f32((size_t)N * D);
    float *O_neon = alloc_f32((size_t)N * D);
    float *S = alloc_f32((size_t)N * N);

    if (!Q || !K || !V || !O_ref || !O_neon || !S) {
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
    attention_neon(Q, K, V, O_neon, S, N, D);

    float max_diff = 0.0f;
    for (size_t i = 0; i < (size_t)N * D; i++) {
        float diff = fabsf(O_ref[i] - O_neon[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("Config: N = %d, D = %d\n", N, D);
    printf("Max abs diff (NEON vs Scalar): %.8f\n", max_diff);

    const int iters = 20;      // NEON 每轮次数
    const int ref_iters = 3;   // 标量参考很慢，每轮少跑几次
    double runs_ref[REPEATS], runs_neon[REPEATS];

    // 预热（与 OpenCL 版一致）
    for (int it = 0; it < 3; it++) attention_neon(Q, K, V, O_neon, S, N, D);

    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < ref_iters; it++) attention_ref(Q, K, V, O_ref, N, D);
        runs_ref[r] = (now_ms() - t0) / ref_iters;
    }
    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) attention_neon(Q, K, V, O_neon, S, N, D);
        runs_neon[r] = (now_ms() - t0) / iters;
    }
    timing_t t_ref = summarize(runs_ref, REPEATS);
    timing_t t_neon = summarize(runs_neon, REPEATS);

    print_timing("Scalar time", t_ref);
    print_timing("NEON time", t_neon);
    printf("Speedup     : %.2fx  (median / median)\n", t_ref.median / t_neon.median);

    free(Q); free(K); free(V); free(O_ref); free(O_neon); free(S);
    const float tol = 1e-4f;
    int ok = max_diff < tol;
    printf("Result      : %s (max abs diff %.2e, tolerance %.0e)\n", ok ? "PASS" : "FAIL", max_diff, tol);
    return ok ? 0 : 1;
}
