// Scaled Dot-Product Attention — OpenCL kernels (single head)
//
//   O = softmax(Q @ K^T * scale) @ V
//
// 形状约定：Q/K/V 为 [N, D]，O 为 [N, D]，S 为 [N, N]（行主序）
//   N = 序列长度(sequence length)
//   D = 头维度(head dimension)
//   scale = 1 / sqrt(D)
//
// 这里拆成 3 个内核，一一对应标量/NEON 参考实现的三步，便于对照阅读。
// 真实工程中通常会把三步融合成一次遍历（FlashAttention 的思路），
// 避免把 N x N 的 S 矩阵写回全局内存。

// ---------------------------------------------------------------------------
// Kernel 1: S[i][j] = dot(Q[i], K[j]) * scale
// 每个 work-item 算一个 score。可选 causal mask：j > i 的位置置 -inf。
// ---------------------------------------------------------------------------
__kernel void scores_kernel(__global const float *Q,
                            __global const float *K,
                            __global float *S,
                            int N,
                            int D,
                            float scale,
                            int causal)
{
    int i = get_global_id(0);   // 查询下标（行）
    int j = get_global_id(1);   // 键下标（列）
    if (i >= N || j >= N) return;

    if (causal && j > i) {
        S[i * N + j] = -INFINITY;
        return;
    }

    float acc = 0.0f;
    for (int d = 0; d < D; d++)
        acc += Q[i * D + d] * K[j * D + d];
    S[i * N + j] = acc * scale;
}

// ---------------------------------------------------------------------------
// Kernel 2: 对 S 的每一行做 softmax（先减最大值保证数值稳定）
// 每个 work-item 处理一整行。
// ---------------------------------------------------------------------------
__kernel void softmax_kernel(__global float *S, int N)
{
    int i = get_global_id(0);
    if (i >= N) return;
    __global float *row = S + i * N;

    // 1) 行最大值（-inf 的 mask 位置自然被忽略）
    float m = -INFINITY;
    for (int j = 0; j < N; j++)
        m = max(m, row[j]);

    // 2) exp(S - max) 并累加
    float sum = 0.0f;
    for (int j = 0; j < N; j++) {
        float e = exp(row[j] - m);
        row[j] = e;
        sum += e;
    }

    // 3) 归一化
    float inv = 1.0f / sum;
    for (int j = 0; j < N; j++)
        row[j] *= inv;
}

// ---------------------------------------------------------------------------
// Kernel 3: O[i][d] = sum_j S[i][j] * V[j][d]
// 每个 work-item 算一个输出元素。
// ---------------------------------------------------------------------------
__kernel void output_kernel(__global const float *S,
                            __global const float *V,
                            __global float *O,
                            int N,
                            int D)
{
    int i = get_global_id(0);   // 查询行
    int d = get_global_id(1);   // 输出维度
    if (i >= N || d >= D) return;

    float acc = 0.0f;
    for (int j = 0; j < N; j++)
        acc += S[i * N + j] * V[j * D + d];
    O[i * D + d] = acc;
}
