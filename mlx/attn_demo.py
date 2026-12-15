"""
MLX 本地 Attention Demo
=======================

在 Apple Silicon 上使用 MLX 构建、运行并验证多头自注意力 (Self-Attention)。

涵盖三个层次，从概念到工程：
  1. 手写 Scaled Dot-Product Attention（纯 mx 算子，理解原理）
  2. MLX 优化内核 mx.fast.scaled_dot_product_attention（生产级）
  3. mlx.nn.MultiHeadAttention（封装好的完整模块）
  附带：Causal Mask（因果掩码）、RoPE 旋转位置编码、正确性校验与小基准测试。

运行：
    python3 attn_demo.py
"""

import sys
import time

import mlx.core as mx
import mlx.nn as nn


# ----------------------------------------------------------------------
# 0. 环境信息
# ----------------------------------------------------------------------
def show_env():
    device = mx.default_device()
    print("=" * 66)
    print(f"[0] 运行环境：默认设备 = {device}  (Apple Silicon GPU)")
    print("=" * 66)


# ----------------------------------------------------------------------
# 1. 手写 Scaled Dot-Product Attention（教学版）
# ----------------------------------------------------------------------
def scaled_dot_product_attention_naive(q, k, v, scale, mask=None):
    """
    q, k, v: [B, H, T, D]  (batch, heads, seq_len, head_dim)
    scale:   float，通常 1 / sqrt(D)

    公式：Attention(Q,K,V) = softmax(Q @ K^T * scale + mask) @ V
    返回：(输出 [B,H,T,D], 注意力权重 [B,H,T,T])
    """
    # [B,H,T,D] @ [B,H,D,T] -> [B,H,T,T]
    scores = (q @ k.transpose(0, 1, 3, 2)) * scale

    if mask is not None:          # 加性掩码：被屏蔽位置置 -inf
        scores = scores + mask

    weights = mx.softmax(scores, axis=-1)   # 沿最后一个维度做 softmax
    out = weights @ v
    return out, weights


def make_causal_mask(T):
    """上三角为 -inf 的加性掩码：位置 i 只能看到 <= i 的 token。"""
    return mx.triu(mx.full((T, T), -mx.inf), k=1)


# ----------------------------------------------------------------------
# 3. 一个最小 Transformer Block（多头自注意力 + 前馈 + LayerNorm）
# ----------------------------------------------------------------------
class AttentionBlock(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiHeadAttention(dims, num_heads)
        self.norm1 = nn.LayerNorm(dims)
        self.norm2 = nn.LayerNorm(dims)
        self.ffn = nn.Sequential(
            nn.Linear(dims, dims * 4),
            nn.GELU(),
            nn.Linear(dims * 4, dims),
        )

    def __call__(self, x, mask=None):
        # Pre-norm 结构
        h = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask=mask)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x


def main():
    show_env()

    # ---- 超参数 ----
    B, T, D, H = 2, 8, 64, 4        # batch, seq_len, model_dim, heads
    head_dim = D // H
    scale = head_dim ** -0.5
    key = mx.random.key(0)

    print("\n形状约定：B=批大小, H=头数, T=序列长度, D=模型维度, head_dim=D/H")
    print(f"超参数：B={B}, T={T}, D={D}, H={H}, head_dim={head_dim}\n")

    # ---- 1. 手写 attention，带 causal mask ----
    print("-" * 66)
    print("[1] 手写 Scaled Dot-Product Attention（带因果掩码）")
    print("-" * 66)
    # 注意：q/k/v 必须用不同的随机 key。共用同一个 key 会生成完全相同的
    # 张量（Q == K == V），这种退化输入会让下面的正确性对比失去说服力。
    kq, kk, kv, kx, kb = mx.random.split(key, 5)
    q = mx.random.normal((B, H, T, head_dim), key=kq)
    k = mx.random.normal((B, H, T, head_dim), key=kk)
    v = mx.random.normal((B, H, T, head_dim), key=kv)
    causal = make_causal_mask(T)

    out_naive, weights = scaled_dot_product_attention_naive(q, k, v, scale, causal)
    mx.eval(out_naive, weights)   # 触发惰性求值（原地，返回 None）

    # 验证因果性：第 0 个 token 只能关注自己
    row0 = weights[0, 0, 0]   # batch 0, head 0, query position 0
    print(f"query 位置 0 的注意力权重：{mx.round(row0, 3).tolist()}")
    # 真正检查：所有 j > i 的权重都必须为 0
    upper = mx.triu(mx.ones((T, T)), k=1)
    leak = mx.max(mx.abs(weights) * upper).item()
    causal_ok = leak == 0.0
    print(f"上三角(未来位置)最大权重 = {leak:.3e}")
    print("=> 未来位置权重全为 0，符合 causal 约束 ✔" if causal_ok else "=> causal 约束被破坏 ✘")

    # ---- 2. 优化内核，交叉验证正确性 ----
    print("\n" + "-" * 66)
    print("[2] mx.fast.scaled_dot_product_attention（优化内核，mask='causal'）")
    print("-" * 66)
    out_fast = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask="causal"
    )
    mx.eval(out_fast)

    TOL = 1e-5
    max_diff = mx.max(mx.abs(out_naive - out_fast)).item()
    print(f"[head_dim={head_dim}] 手写版 vs 优化内核 最大绝对误差 = {max_diff:.3e}  (阈值 {TOL:.0e})")
    fast_ok = max_diff < TOL

    # 注意：MLX 的融合 SDPA 内核只支持部分 head_dim（如 64/80/128）。
    # head_dim=16 时 mx.fast 会回退到与手写版相同的算子组合，误差恰为 0，
    # 并没有真正验证融合内核。因此再用 head_dim=64（与 C 版本 D=64 一致）验证一次。
    vq, vk, vv = mx.random.split(kq, 3)
    q64 = mx.random.normal((B, H, 512, 64), key=vq)
    k64 = mx.random.normal((B, H, 512, 64), key=vk)
    v64 = mx.random.normal((B, H, 512, 64), key=vv)
    ref64, _ = scaled_dot_product_attention_naive(q64, k64, v64, 64 ** -0.5, make_causal_mask(512))
    fast64 = mx.fast.scaled_dot_product_attention(q64, k64, v64, scale=64 ** -0.5, mask="causal")
    diff64 = mx.max(mx.abs(ref64 - fast64)).item()
    print(f"[head_dim=64, T=512] 手写版 vs 融合内核 最大绝对误差 = {diff64:.3e}  (阈值 {TOL:.0e})")
    fast_ok = fast_ok and diff64 < TOL
    print("=> 两者一致 ✔" if fast_ok else "=> 存在差异 ✘")

    # ---- 3. 完整多头注意力模块 ----
    print("\n" + "-" * 66)
    print("[3] mlx.nn.MultiHeadAttention（模块化，含 Q/K/V 投影）")
    print("-" * 66)
    x = mx.random.normal((B, T, D), key=kx)
    mha = nn.MultiHeadAttention(dims=D, num_heads=H)
    out_mha = mha(x, x, x, mask=causal)   # 自注意力：Q=K=V=x
    mx.eval(out_mha)
    print(f"输入 x 形状：{tuple(x.shape)}")
    print(f"输出形状：  {tuple(out_mha.shape)}")

    # ---- 4. 最小 Transformer Block 前向 ----
    print("\n" + "-" * 66)
    print("[4] 最小 Transformer Block 前向传播")
    print("-" * 66)
    block = AttentionBlock(D, H)
    y = block(x, mask=causal)
    mx.eval(y)
    print(f"Block 输出形状：{tuple(y.shape)}")

    # ---- 5. RoPE 旋转位置编码 ----
    print("\n" + "-" * 66)
    print("[5] RoPE 旋转位置编码（mx.fast.rope）")
    print("-" * 66)
    rope_out = mx.fast.rope(
        x,                    # [B, T, D]
        dims=head_dim,
        traditional=False,
        base=10000.0,
        scale=1.0,
        offset=0,
    )
    mx.eval(rope_out)
    print(f"RoPE 输出形状：{tuple(rope_out.shape)}")

    # ---- 6. 基准：与 C 版本相同的 shape（N=1024, D=64, 单头, 无 mask） ----
    print("\n" + "-" * 66)
    print("[6] 基准测试（shape 与 NEON/OpenCL 一致：N=1024, D=64, 单头, 无 causal）")
    print("-" * 66)
    Nb, Db = 1024, 64
    kbq, kbk, kbv = mx.random.split(kb, 3)
    qb = mx.random.normal((1, 1, Nb, Db), key=kbq)
    kb_ = mx.random.normal((1, 1, Nb, Db), key=kbk)
    vb = mx.random.normal((1, 1, Nb, Db), key=kbv)
    scale_b = Db ** -0.5

    REPEATS, ITERS = 7, 20

    def bench(fn, *args):
        """3 次预热；REPEATS 轮、每轮 ITERS 次取平均；返回 (中位数, 最小, 最大) ms。"""
        for _ in range(3):
            r = fn(*args)
            mx.eval(r[0] if isinstance(r, tuple) else r)
        runs = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(ITERS):
                r = fn(*args)
                mx.eval(r[0] if isinstance(r, tuple) else r)
            runs.append((time.perf_counter() - t0) / ITERS * 1e3)
        runs.sort()
        return runs[len(runs) // 2], runs[0], runs[-1]

    t_naive = bench(scaled_dot_product_attention_naive, qb, kb_, vb, scale_b, None)
    t_fast = bench(
        lambda q, k, v: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale_b),
        qb, kb_, vb,
    )
    fmt = lambda t: f"{t[0]:8.3f} ms  (median of {REPEATS} runs, min {t[1]:.3f}, max {t[2]:.3f})"
    print(f"手写版     : {fmt(t_naive)}")
    print(f"融合内核   : {fmt(t_fast)}")
    print(f"加速比     : {t_naive[0] / t_fast[0]:8.1f}x  (median / median)")

    ok = causal_ok and fast_ok
    print("\n" + "=" * 66)
    if ok:
        print("Result: PASS —— 所有 attention 组件均已在本机 MLX (GPU) 上跑通 ✔")
    else:
        print("Result: FAIL —— 正确性检查未通过 ✘")
    print("=" * 66)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
