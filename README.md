# Attention Demos（本地）

同一个 **Scaled Dot-Product Attention**（`O = softmax(Q·Kᵀ/√D)·V`）的多种本地实现，覆盖手写 SIMD、厂商库、ML 编译器和 GPU 框架，用于对照学习：

| 后端 | 源码 | 说明 |
|------|------|------|
| MLX (Metal GPU) | `mlx/attn_demo.py` | 教学版 / 优化内核 / 完整 MultiHeadAttention / RoPE / 基准 |
| NEON (CPU SIMD) | `neon/attn_neon.c` | 手写 128 位 NEON 向量化，与标量实现逐行对照 |
| OpenCL (GPU) | `opencl/attn_opencl.c` + `opencl/attn_kernel.cl` | 拆成 3 个内核，带可选 causal mask，对标量参考做校验 |
| Accelerate (CPU) | `accelerate/attn_accelerate.c` | `cblas_sgemm` + vDSP 行 softmax；sgemm 跑在矩阵协处理器上，是 CPU 侧的性能上限 |
| BNNS (CPU) | `accelerate/attn_bnns.c` | BNNS 多头注意力层（1 头，单位阵投影）；接口自 macOS 15 起弃用 |
| torch MPS (GPU) | `pytorch/attn_torch.py` | 手写版 vs `F.scaled_dot_product_attention`，跑在 MPS 上 |
| TVM (CPU / Metal) | `tvm/attn_tvm.py` | TensorIR + Relax；每个目标三档：默认 / 手写 Schedule / MetaSchedule 调优，详见 `tvm/NOTES.md` |

## 目录结构

```
.
├── Makefile
├── README.md
├── neon/      CPU 后端：手写 NEON
├── opencl/    GPU 后端：host 代码 + 内核源码
├── mlx/       MLX 后端：Python demo
├── accelerate/ Accelerate（BLAS + vDSP）与 BNNS 后端
├── pytorch/   torch MPS 后端（目录不叫 torch/，避免遮蔽 PyTorch 包）
├── tvm/       TVM 后端 + 调优数据库 tuning_db/ + 说明 NOTES.md
├── web/       静态对比页面（make web 打开）
└── bin/       构建产物（make clean 可删除）
```

## 编译

### 环境要求

| 依赖 | 用途 | 检查命令 |
|------|------|----------|
| Apple Silicon Mac（arm64） | NEON 指令、OpenCL GPU 设备 | `uname -m` → `arm64` |
| Xcode Command Line Tools（clang、make） | 编译 C 代码 | `xcode-select --install`；`clang --version` |
| OpenCL.framework | macOS 自带，无需安装 | — |
| Python 3 + MLX（可选） | 仅 MLX 后端需要 | `pip3 install mlx` |
| Accelerate.framework | macOS 自带，无需安装 | — |
| PyTorch（可选） | 仅 torch MPS 后端需要 | `python3 -c "import torch; print(torch.backends.mps.is_available())"` |
| uv + TVM 虚拟环境（可选） | 仅 TVM 后端需要 | `make tvm-env` 创建 `.venv-tvm`（apache-tvm 0.27.0.post1） |

本仓库在 Apple clang 21 / macOS / M4 Pro 上验证通过。

### 一条命令编译

```bash
make            # 等价于 make all，产物输出到 bin/
```

实际执行的命令（`make` 会原样打印出来）：

```text
mkdir -p bin
clang -O3 -march=armv8.1-a -Wall -Wextra neon/attn_neon.c -o bin/attn_neon -lm
clang -O3 -march=armv8.1-a -Wall -Wextra -Wno-deprecated-declarations opencl/attn_opencl.c -o bin/attn_opencl -lm -framework OpenCL
clang -O3 -march=armv8.1-a -Wall -Wextra accelerate/attn_accelerate.c -o bin/attn_accelerate -lm -framework Accelerate
clang -O3 -march=armv8.1-a -Wall -Wextra accelerate/attn_bnns.c -o bin/attn_bnns -lm -framework Accelerate
```

编译成功后 `bin/` 下会有四个 arm64 可执行文件：`attn_neon`、`attn_opencl`、`attn_accelerate`、`attn_bnns`。
Accelerate 新版 CBLAS 头文件所需的 `ACCELERATE_NEW_LAPACK` 在源码里定义；BNNS 的弃用警告在源码里用 pragma 屏蔽。
`make` 只重新编译改过的源文件；想从头编译用 `make clean && make`。

### 编译选项说明

| 选项 | 作用 |
|------|------|
| `-O3` | 最高优化级别，基准数据都基于它 |
| `-march=armv8.1-a` | 打开 ARMv8.1 指令集；NEON 版需要 `vaddvq_f32` 等横向归约指令 |
| `-Wall -Wextra` | 打开常用警告，当前代码应零警告 |
| `-lm` | 链接数学库（`sqrtf`、`expf`） |
| `-framework OpenCL` | 链接 macOS 自带的 OpenCL 框架 |
| `-Wno-deprecated-declarations` | macOS 把 OpenCL API 标为弃用，屏蔽这类警告 |
| `-framework Accelerate` | 链接 macOS 自带的 Accelerate（BLAS、vDSP、BNNS） |

### 两阶段编译：OpenCL 内核是在运行时编译的

`make` 只编译 **host 程序**（`opencl/attn_opencl.c`）。GPU 内核 `opencl/attn_kernel.cl`
**不参与 `make`**，而是每次运行 `bin/attn_opencl` 时：

1. 从磁盘读取 `attn_kernel.cl` 源码；
2. 调用 `clBuildProgram(..., "-cl-std=CL1.2")` 由驱动现场编译成 GPU 代码；
3. 取出 `scores_kernel` / `softmax_kernel` / `output_kernel` 三个内核执行。

因此：

- 改了 `.cl` 文件**不需要重新 `make`**，直接再运行即可生效；
- `.cl` 里的语法错误不会在 `make` 时暴露，而是在运行时打印 `Build failed:` 和驱动的编译日志，例如：

  ```text
  Build failed:
  program_source:38:31: error: expected ';' after expression
  ```
- 内核编译选项刻意**没有**加 `-cl-fast-relaxed-math`：它隐含 finite-math-only，
  与 causal mask 使用的 `-INFINITY` 冲突（见 `opencl/attn_opencl.c` 中的注释）。

MLX 后端是 Python 脚本，无需编译；MLX 在首次运行时自行 JIT 编译 Metal 内核。

### 不用 make，手动编译

```bash
mkdir -p bin
clang -O3 -march=armv8.1-a -Wall -Wextra neon/attn_neon.c -o bin/attn_neon -lm
clang -O3 -march=armv8.1-a -Wall -Wextra -Wno-deprecated-declarations \
      opencl/attn_opencl.c -o bin/attn_opencl -lm -framework OpenCL
```

### 常见编译问题

| 现象 | 原因 / 解决 |
|------|-------------|
| `xcrun: error: invalid active developer path` | 没装命令行工具：`xcode-select --install` |
| `arm_neon.h` 相关报错 / `unknown target CPU` | 在 Intel Mac 或 x86 机器上编译；NEON 版只支持 ARM64 |
| 运行时 `no OpenCL platform found` | 当前系统没有可用的 OpenCL 驱动 |
| 运行时 `Build failed:` | `attn_kernel.cl` 有错误，按日志中的行号修改 |
| 运行时 `cannot read kernel file` | 找不到内核文件；在仓库根目录运行，或用第 4 个参数指定路径 |

## 运行

```bash
make                 # 构建 bin/attn_neon 和 bin/attn_opencl
make run-neon        # NEON demo
make run-opencl      # OpenCL demo（默认 N=1024 D=64）
make run-mlx         # MLX demo（需要 pip install mlx）
make run-accelerate  # Accelerate（默认线程数 + VECLIB_MAXIMUM_THREADS=1 各一次）
make run-bnns        # BNNS 多头注意力层
make run-torch       # torch MPS（需要 PyTorch）
make tvm-env         # 创建 TVM 虚拟环境 .venv-tvm（需要 uv，只需一次）
make run-tvm         # TVM CPU/Metal 三档；调优档复用 tvm/tuning_db/
make tune-tvm        # 重新跑 MetaSchedule 调优（每个目标约 3–4 分钟）
make check           # 正确性回归：NEON + Accelerate + BNNS + 多组 OpenCL 配置 + MLX（任一失败则退出码非 0）
make check-c         # 只跑 C 后端（未安装 mlx 时用）
make check-extra     # 可选环境的后端：torch MPS + TVM
make web             # 用浏览器打开对比页面 web/index.html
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

## 本机实测（Apple M4 Pro, macOS）

N=1024, D=64, 单头, 无 causal mask。所有后端在同一台机器上**依次**运行（不并行，避免互相抢占），
每个后端 3 次预热后跑 7 轮，每轮 20 次取平均，表中为 7 轮的**中位数**（括号内为 min–max）；
加速比 = 标量中位数（59.0 ms）/ 后端中位数。数据采集于 2026-12-16。

```
CPU
标量参考               : 59.0  ms  (58.7–59.3)
NEON                   : 7.93  ms  (7.87–8.00)    7.4x
Accelerate             : 0.88  ms  (0.876–0.889)  67x   单线程 VECLIB_MAXIMUM_THREADS=1：0.86 ms
BNNS 多头注意力层      : 1.44  ms  (1.42–1.46)    41x
TVM-CPU 默认（不调度）  : 58.9  ms                 1.0x
TVM-CPU 手写 Schedule  : 1.36  ms  (1.30–1.40)    43x
TVM-CPU MetaSchedule   : 1.13  ms  (1.07–1.20)    52x   224 trials

GPU
OpenCL（3 个内核）      : 1.17  ms  (1.16–1.27)    50x
MLX 融合内核           : 0.22  ms  (0.21–0.22)    268x  手写版 0.29 ms
torch MPS SDPA         : 0.28  ms  (0.275–0.283)  211x  手写版 0.34 ms
TVM-Metal 默认（dlight）: 0.34  ms  (0.33–1.07)    波动大
TVM-Metal 手写 Schedule: 0.32  ms  (0.31–0.92)    184x
TVM-Metal MetaSchedule : 0.30  ms  (0.29–0.61)    197x  256 trials
```

- **计时口径不同**：
  - C 后端只计算子本身；OpenCL 不含主机↔设备拷贝。
  - MLX、torch MPS、TVM 每次迭代都同步，且含 Python / Relax VM 的调度开销。在 0.2–0.3 ms 这个量级，这部分开销占比很大：TVM-Metal 调优日志里三个 kernel 合计只有约 0.15 ms。
- **Accelerate 是 CPU 侧的性能上限**：比手写 NEON 快约 9 倍，限制为单线程后耗时不变，说明 sgemm 跑在矩阵协处理器（AMX/SME）上，而不是多核 SIMD。Apple 没有公开文档说明这一点，这是根据性能做的推断。
- **TVM**：
  - 不调度时与标量一样慢；手写 Schedule 把 CPU 版提速 40 多倍。
  - MetaSchedule 在 CPU 上再快约 17%，但仍比 Accelerate 慢约 30%；调优出的 softmax 不如手写版。
  - Metal 上三档差距很小，瓶颈在 VM 调度和同步，不在 kernel 本身。
  - 调优数据库 `tvm/tuning_db/` 已入库，`make run-tvm` 直接复用；安装和踩坑记录见 `tvm/NOTES.md`。
- **torch MPS 的 SDPA** 在这个 shape 下走 `_scaled_dot_product_attention_math_for_mps`，不是 FlashAttention 式融合内核；比手写版快，只是因为算子调度次数更少。
- 结果随机器负载波动，以 `make run-*` 的实际输出为准。

正确性（`make check` / `make check-extra` 全部 PASS 时）：
- NEON / OpenCL / Accelerate / BNNS 与标量参考比，最大绝对误差约 1e-7；torch / TVM 与 numpy float64 参考比，约 1e-7。判定阈值都是 1e-4。
- MLX 手写版与融合内核（head_dim=64）比，误差约 1e-6，阈值 1e-5。

> 注意：MLX 的融合 SDPA 内核只支持部分 head_dim（如 64/80/128）。head_dim=16 时
> `mx.fast` 会回退到与手写版相同的算子，对比误差恰为 0，并不能验证融合内核，
> 因此 demo 额外用 head_dim=64 做了一次校验。

## 平台注意

- macOS 上 OpenCL 已标记弃用，但当前 macOS (Apple Silicon) 仍通过
  `OpenCL.framework` 暴露 GPU 设备（本机报为 "Apple M4 Pro (GPU)"）。
- 移植到 Linux 时，OpenCL 部分需要：把 `opencl/attn_opencl.c` 中的
  `#include <OpenCL/opencl.h>` 改为 `#include <CL/cl.h>`，把 Makefile 里的
  `OPENCL_LDFLAGS` 改为 `-lOpenCL`，并安装对应的 OpenCL ICD 驱动与头文件
  （如 Ubuntu 上的 `ocl-icd-opencl-dev`）。NEON 版仅适用于 ARM64（aarch64）机器；
  在 x86 上需要去掉 NEON 目标或改用其它 SIMD 实现。
