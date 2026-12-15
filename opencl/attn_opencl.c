// OpenCL Scaled Dot-Product Attention demo (single head)
//
//   O = softmax(Q @ K^T / sqrt(D)) @ V
//
// 与 neon/attn_neon.c 使用完全相同的输入与标量参考实现，方便横向对比：
//   - neon/attn_neon.c    : 手写 NEON（CPU SIMD）
//   - opencl/attn_opencl.c: OpenCL 内核（本文件，在 Apple Silicon 上跑 GPU 设备）
//
// 用法：
//   ./attn_opencl [N] [D] [causal] [kernel_path]
//   默认 N=1024, D=64, causal=0, kernel_path=opencl/attn_kernel.cl
//   （默认路径按仓库根目录解析；找不到时回退到可执行文件所在目录的上一级）
//
// 说明：macOS 上 OpenCL 已标记弃用，但当前 macOS (Apple Silicon) 仍通过
//       OpenCL.framework 暴露 GPU 设备（本机报为 "Apple M4 Pro", GPU）。
//       在 Linux + NVIDIA/AMD/Intel 上，同样的代码会自动选到对应 GPU 设备。

#include <OpenCL/opencl.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------
static void die(const char *msg, cl_int err) {
    fprintf(stderr, "ERROR: %s (OpenCL error %d)\n", msg, err);
    exit(1);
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

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = '\0';
    *out_len = got;
    return buf;
}

// ---------------------------------------------------------------------------
// 标量参考实现（与 attn_neon.c 保持一致）
// ---------------------------------------------------------------------------
void attention_ref(const float *Q, const float *K, const float *V, float *O, int N, int D, int causal) {
    float *S = (float *)malloc((size_t)N * N * sizeof(float));
    float scale = 1.0f / sqrtf((float)D);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int d = 0; d < D; d++) sum += Q[i * D + d] * K[j * D + d];
            S[i * N + j] = (causal && j > i) ? -INFINITY : sum * scale;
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

static const char *device_type_name(cl_device_type t) {
    if (t & CL_DEVICE_TYPE_GPU) return "GPU";
    if (t & CL_DEVICE_TYPE_CPU) return "CPU";
    if (t & CL_DEVICE_TYPE_ACCELERATOR) return "ACCELERATOR";
    return "DEFAULT";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int D = (argc > 2) ? atoi(argv[2]) : 64;
    int causal = (argc > 3) ? atoi(argv[3]) : 0;
    const char *kernel_path = (argc > 4) ? argv[4] : "opencl/attn_kernel.cl";

    printf("Config: N = %d, D = %d, causal = %d\n", N, D, causal);

    // ---- 1. 平台 / 设备 / 上下文 / 命令队列 ----
    cl_int err;
    cl_platform_id platform;
    cl_uint nplat = 0;
    clGetPlatformIDs(1, &platform, &nplat);
    if (nplat == 0) die("no OpenCL platform found", -1);

    cl_device_id device;
    cl_uint ndev = 0;
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, &ndev);
    if (ndev == 0) die("no OpenCL device found", -1);

    char dev_name[256] = {0};
    cl_device_type dev_type = 0;
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
    clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(dev_type), &dev_type, NULL);
    printf("Device: %s (%s)\n", dev_name, device_type_name(dev_type));

    cl_context ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) die("clCreateContext", err);
    cl_command_queue queue = clCreateCommandQueue(ctx, device, 0, &err);
    if (err != CL_SUCCESS) die("clCreateCommandQueue", err);

    // ---- 2. 读取并编译内核 ----
    size_t src_len = 0;
    char *src = read_file(kernel_path, &src_len);
    if (!src && argc <= 4) {
        char alt[4096];
        snprintf(alt, sizeof(alt), "%s/../%s", dirname(argv[0]), kernel_path);
        src = read_file(alt, &src_len);
    }
    if (!src) {
        fprintf(stderr, "ERROR: cannot read kernel file '%s'\n", kernel_path);
        return 1;
    }
    cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, &src_len, &err);
    if (err != CL_SUCCESS) die("clCreateProgramWithSource", err);
    free(src);

    // 注意：不要加 -cl-fast-relaxed-math。它隐含 -cl-finite-math-only，
    // 允许编译器假设不存在 inf/NaN；而 causal mask 依赖 -INFINITY 与
    // exp(-inf) == 0 的语义，开启后结果在规范上未定义（换驱动可能出 NaN）。
    err = clBuildProgram(prog, 1, &device, "-cl-std=CL1.2", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_len = 0;
        clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_len);
        char *log = (char *)malloc(log_len + 1);
        clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_len, log, NULL);
        log[log_len] = '\0';
        fprintf(stderr, "Build failed:\n%s\n", log);
        free(log);
        return 1;
    }

    cl_kernel k_scores = clCreateKernel(prog, "scores_kernel", &err);
    if (err != CL_SUCCESS) die("clCreateKernel(scores)", err);
    cl_kernel k_softmax = clCreateKernel(prog, "softmax_kernel", &err);
    if (err != CL_SUCCESS) die("clCreateKernel(softmax)", err);
    cl_kernel k_output = clCreateKernel(prog, "output_kernel", &err);
    if (err != CL_SUCCESS) die("clCreateKernel(output)", err);

    // ---- 3. 分配缓冲区并初始化输入 ----
    float *Q = alloc_f32((size_t)N * D);
    float *K = alloc_f32((size_t)N * D);
    float *V = alloc_f32((size_t)N * D);
    float *O_ref = alloc_f32((size_t)N * D);
    float *O_cl = alloc_f32((size_t)N * D);
    if (!Q || !K || !V || !O_ref || !O_cl) die("host allocation failed", -1);

    srand(42);
    for (size_t i = 0; i < (size_t)N * D; i++) {
        Q[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        K[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        V[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    }
    attention_ref(Q, K, V, O_ref, N, D, causal);   // 期望输出

    cl_mem d_Q = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                (size_t)N * D * sizeof(float), Q, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer(Q)", err);
    cl_mem d_K = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                (size_t)N * D * sizeof(float), K, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer(K)", err);
    cl_mem d_V = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                (size_t)N * D * sizeof(float), V, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer(V)", err);
    cl_mem d_O = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)N * D * sizeof(float), NULL, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer(O)", err);
    cl_mem d_S = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)N * N * sizeof(float), NULL, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer(S)", err);

    float scale = 1.0f / sqrtf((float)D);

    // ---- 4. 设置内核参数并运行一次 ----
    clSetKernelArg(k_scores, 0, sizeof(cl_mem), &d_Q);
    clSetKernelArg(k_scores, 1, sizeof(cl_mem), &d_K);
    clSetKernelArg(k_scores, 2, sizeof(cl_mem), &d_S);
    clSetKernelArg(k_scores, 3, sizeof(int), &N);
    clSetKernelArg(k_scores, 4, sizeof(int), &D);
    clSetKernelArg(k_scores, 5, sizeof(float), &scale);
    clSetKernelArg(k_scores, 6, sizeof(int), &causal);

    clSetKernelArg(k_softmax, 0, sizeof(cl_mem), &d_S);
    clSetKernelArg(k_softmax, 1, sizeof(int), &N);

    clSetKernelArg(k_output, 0, sizeof(cl_mem), &d_S);
    clSetKernelArg(k_output, 1, sizeof(cl_mem), &d_V);
    clSetKernelArg(k_output, 2, sizeof(cl_mem), &d_O);
    clSetKernelArg(k_output, 3, sizeof(int), &N);
    clSetKernelArg(k_output, 4, sizeof(int), &D);

    size_t g_scores[2] = {(size_t)N, (size_t)N};
    size_t g_softmax[1] = {(size_t)N};
    size_t g_output[2] = {(size_t)N, (size_t)D};

    clEnqueueNDRangeKernel(queue, k_scores, 2, NULL, g_scores, NULL, 0, NULL, NULL);
    clEnqueueNDRangeKernel(queue, k_softmax, 1, NULL, g_softmax, NULL, 0, NULL, NULL);
    clEnqueueNDRangeKernel(queue, k_output, 2, NULL, g_output, NULL, 0, NULL, NULL);
    clEnqueueReadBuffer(queue, d_O, CL_TRUE, 0, (size_t)N * D * sizeof(float), O_cl, 0, NULL, NULL);

    // ---- 5. 正确性校验 ----
    float max_diff = 0.0f;
    for (size_t i = 0; i < (size_t)N * D; i++) {
        float diff = fabsf(O_ref[i] - O_cl[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("Max abs diff (OpenCL vs Scalar): %.8f\n", max_diff);

    // ---- 6. 基准测试（3 个内核整体计时） ----
    const int iters = 20;
    // 预热
    for (int it = 0; it < 3; it++) {
        clEnqueueNDRangeKernel(queue, k_scores, 2, NULL, g_scores, NULL, 0, NULL, NULL);
        clEnqueueNDRangeKernel(queue, k_softmax, 1, NULL, g_softmax, NULL, 0, NULL, NULL);
        clEnqueueNDRangeKernel(queue, k_output, 2, NULL, g_output, NULL, 0, NULL, NULL);
    }
    clFinish(queue);

    // 计时只覆盖 3 个内核的执行（不含主机↔设备拷贝）。
    double runs_cl[REPEATS], runs_ref[REPEATS];
    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            clEnqueueNDRangeKernel(queue, k_scores, 2, NULL, g_scores, NULL, 0, NULL, NULL);
            clEnqueueNDRangeKernel(queue, k_softmax, 1, NULL, g_softmax, NULL, 0, NULL, NULL);
            clEnqueueNDRangeKernel(queue, k_output, 2, NULL, g_output, NULL, 0, NULL, NULL);
        }
        clFinish(queue);
        runs_cl[r] = (now_ms() - t0) / iters;
    }

    // 标量参考很慢，每轮只跑少量次数
    const int ref_iters = 3;
    for (int r = 0; r < REPEATS; r++) {
        double t0 = now_ms();
        for (int it = 0; it < ref_iters; it++) attention_ref(Q, K, V, O_ref, N, D, causal);
        runs_ref[r] = (now_ms() - t0) / ref_iters;
    }
    timing_t t_cl = summarize(runs_cl, REPEATS);
    timing_t t_ref = summarize(runs_ref, REPEATS);

    print_timing("Scalar time", t_ref);
    print_timing("OpenCL time", t_cl);
    printf("Speedup     : %.2fx  (median / median)\n", t_ref.median / t_cl.median);

    // ---- 7. 清理 ----
    clReleaseMemObject(d_Q); clReleaseMemObject(d_K); clReleaseMemObject(d_V);
    clReleaseMemObject(d_O); clReleaseMemObject(d_S);
    clReleaseKernel(k_scores); clReleaseKernel(k_softmax); clReleaseKernel(k_output);
    clReleaseProgram(prog);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    free(Q); free(K); free(V); free(O_ref); free(O_cl);

    const float tol = 1e-4f;
    int ok = max_diff < tol;
    printf("Result      : %s (max abs diff %.2e, tolerance %.0e)\n", ok ? "PASS" : "FAIL", max_diff, tol);
    return ok ? 0 : 1;
}
