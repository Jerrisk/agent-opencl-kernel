"""
PyTorch MPS Attention 基准
=========================

单头 Scaled Dot-Product Attention：O = softmax(Q·Kᵀ/√D)·V，float32，无 mask。
与 NEON / OpenCL / MLX 版本使用相同的 shape 与计时协议，便于横向对比。

两个变体（均在 device="mps" 上运行）：
  1. 手写版：torch.softmax(q @ k.T * scale, dim=-1) @ v
  2. torch.nn.functional.scaled_dot_product_attention，形状 (1, 1, N, D)

计时：输入预先上传到 GPU（不计 host<->device 拷贝）；3 次预热；
7 轮 × 20 次迭代，每次迭代后 torch.mps.synchronize()；取每轮平均，报告中位数/最小/最大。

运行：
    python3 attn_torch.py [N D]     # 默认 N=1024, D=64
"""

import sys
import time

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("torch 未安装，跳过 PyTorch MPS 基准 (pip install torch)")
    sys.exit(0)

if not torch.backends.mps.is_available():
    print("MPS 后端不可用，跳过 PyTorch MPS 基准")
    sys.exit(0)

WARMUP, REPEATS, ITERS = 3, 7, 20
TOL = 1e-4


def reference(q, k, v):
    """numpy float64 参考实现。"""
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    # 部分 macOS numpy (Accelerate BLAS) 的 matmul 会误报浮点异常警告，结果本身正确，这里屏蔽
    with np.errstate(all="ignore"):
        s = q @ k.T / np.sqrt(q.shape[1])
        s -= s.max(axis=1, keepdims=True)      # 数值稳定
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out = p @ v
    assert np.isfinite(out).all()
    return out


def bench(fn):
    """3 次预热；REPEATS 轮、每轮 ITERS 次（每次都同步）取平均；返回 (中位数, 最小, 最大) ms。"""
    for _ in range(WARMUP):
        fn()
        torch.mps.synchronize()
    runs = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for _ in range(ITERS):
            fn()
            torch.mps.synchronize()
        runs.append((time.perf_counter() - t0) / ITERS * 1e3)
    runs.sort()
    return runs[len(runs) // 2], runs[0], runs[-1]


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    D = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    dev = torch.device("mps")

    print("PyTorch %s, device = %s" % (torch.__version__, dev))
    print("Config: N = %d, D = %d" % (N, D))

    # 输入：seed 42，均匀分布 [-1, 1)，float32
    rng = np.random.default_rng(42)
    qh, kh, vh = (rng.uniform(-1.0, 1.0, size=(N, D)).astype(np.float32) for _ in range(3))
    ref = reference(qh, kh, vh)

    # 一次性上传到 GPU，计时不含拷贝
    q, k, v = (torch.from_numpy(x).to(dev) for x in (qh, kh, vh))
    q4, k4, v4 = (x.view(1, 1, N, D) for x in (q, k, v))
    scale = 1.0 / (D ** 0.5)

    def manual():
        return torch.softmax(q @ k.T * scale, dim=-1) @ v

    def sdpa():
        return F.scaled_dot_product_attention(q4, k4, v4)

    with torch.no_grad():
        # 正确性
        diff_manual = float(np.abs(manual().cpu().numpy().astype(np.float64) - ref).max())
        diff_sdpa = float(np.abs(sdpa().view(N, D).cpu().numpy().astype(np.float64) - ref).max())
        print("Max abs diff (manual vs numpy fp64): %.2e" % diff_manual)
        print("Max abs diff (SDPA   vs numpy fp64): %.2e" % diff_sdpa)

        # 计时
        fmt = lambda t: "%.3f ms  (median of %d runs, min %.3f, max %.3f)" % (t[0], REPEATS, t[1], t[2])
        t_manual = bench(manual)
        t_sdpa = bench(sdpa)
    print("%-12s: %s" % ("MPS manual", fmt(t_manual)))
    print("%-12s: %s" % ("MPS SDPA", fmt(t_sdpa)))
    print("Speedup     : %.2fx  (manual median / SDPA median)" % (t_manual[0] / t_sdpa[0]))

    max_diff = max(diff_manual, diff_sdpa)
    ok = max_diff < TOL
    print("Result      : %s (max abs diff %.2e, tolerance %.0e)" % ("PASS" if ok else "FAIL", max_diff, TOL))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
