# Attention Demos（本地）

同一个 **Scaled Dot-Product Attention**（`O = softmax(Q·Kᵀ/√D)·V`）的三种本地实现，用于对照学习：

| 后端 | 源码 | 说明 |
|------|------|------|
| MLX (Metal GPU) | `mlx/attn_demo.py` | 教学版 / 优化内核 / 完整 MultiHeadAttention / RoPE / 基准 |
| NEON (CPU SIMD) | `neon/attn_neon.c` | 手写 128 位 NEON 向量化，与标量实现逐行对照 |
| OpenCL (GPU) | `opencl/attn_opencl.c` + `opencl/attn_kernel.cl` | 拆成 3 个内核，带可选 causal mask，对标量参考做校验 |

## 目录结构

```
.
├── Makefile
├── README.md
├── neon/      CPU 后端：手写 NEON
├── opencl/    GPU 后端：host 代码 + 内核源码
├── mlx/       MLX 后端：Python demo
└── bin/       构建产物（make clean 可删除）
```

## 构建 / 运行

```bash
make                 # 构建 bin/attn_neon 和 bin/attn_opencl
make run-neon        # NEON demo
make run-opencl      # OpenCL demo（默认 N=1024 D=64）
make run-mlx         # MLX demo（需要 pip install mlx）
make check           # 正确性回归：NEON + 多组 OpenCL 配置 + MLX（任一失败则退出码非 0）
make check-c         # 只跑 C 后端（未安装 mlx 时用）
make clean
```

OpenCL 用法：

```bash
./bin/attn_opencl [N] [D] [causal] [kernel_path]
# 例：N=512, D=64, 开启 causal mask
./bin/attn_opencl 512 64 1
```

默认内核路径是 `opencl/attn_kernel.cl`（相对仓库根目录）；在其它目录下运行时，
会自动回退到"可执行文件所在目录的上一级"查找。

## OpenCL 内核结构（`opencl/attn_kernel.cl`）

对应标量参考实现的三步，一一拆分便于对照：

1. `scores_kernel` —— `S[i][j] = dot(Q[i], K[j]) * scale`，每个 work-item 算一个 score，
   可选 causal mask（`j > i` 置 `-INFINITY`）。
2. `softmax_kernel` —— 每个 work-item 处理一行：减最大值 → `exp` → 归一化。
3. `output_kernel` —— `O[i][d] = Σⱼ S[i][j]·V[j][d]`，每个 work-item 算一个输出元素。

> 真实工程通常把三步融合成一次遍历（FlashAttention 思路），避免把 N×N 的
> 中间矩阵 S 写回全局内存；这里为了可读性刻意分开。

## 本机实测（Apple M4 Pro, macOS, OpenCL 1.2 GPU 设备）

N=1024, D=64, 单头, 无 causal mask。每个后端 3 次预热后跑 7 轮，每轮取平均，
表中为 7 轮的**中位数**（括号内为 min–max）；加速比 = 标量中位数 / 后端中位数。

```
标量参考 : 60.2 ms  (59.7–61.1)
NEON     : 7.98 ms  (7.91–8.07)   7.6x
OpenCL   : 1.20 ms  (1.20–1.28)   ~51x，相对 NEON 约 6.6x
MLX 融合内核 mx.fast.scaled_dot_product_attention : 0.21 ms  (0.19–0.23)
```

- OpenCL 计时只含 3 个内核的执行，不含主机↔设备拷贝。
- MLX 计时每次迭代都 `mx.eval` 同步，含 Python 调度开销，和 C 版本计时口径不完全相同。
- 结果随机器负载波动，以 `make run-*` 的实际输出为准。

正确性（`make check` 全部 PASS 时）：NEON / OpenCL vs 标量最大绝对误差 ~1e-7
（判定阈值 1e-4）；MLX 手写版 vs 融合内核（head_dim=64）~1e-6（阈值 1e-5）。

> 注意：MLX 的融合 SDPA 内核只支持部分 head_dim（如 64/80/128）。head_dim=16 时
> `mx.fast` 会回退到与手写版相同的算子，对比误差恰为 0，并不能验证融合内核，
> 因此 demo 额外用 head_dim=64 做了一次校验。

## 平台注意

- macOS 上 OpenCL 已标记弃用，但当前 macOS (Apple Silicon) 仍通过
  `OpenCL.framework` 暴露 GPU 设备（本机报为 "Apple M4 Pro (GPU)"）。
- 在 Linux + NVIDIA/AMD/Intel 上，同样的 host 代码会自动选到对应 GPU 设备，
  只需把 Makefile 里的 `OPENCL_LDFLAGS` 改为 `-lOpenCL`，并安装对应 ICD 驱动。
