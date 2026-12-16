## Apache TVM (Relax + TensorIR)：CPU 与 Metal

`tvm/attn_tvm.py` 用 TensorIR 写出注意力的 3 个 kernel，再用 Relax 函数（`R.call_tir`）把它们串成模型：

| kernel | PrimFunc | 内容 |
|---|---|---|
| 1 | `qk` | `S = Q·Kᵀ`（matmul block）+ `* 1/√D`（epilogue block） |
| 2 | `softmax` | 行 softmax，4 个 block：`row_max` → `E = exp(S - max)` → `row_sum` → `P = E / sum` |
| 3 | `pv` | `O = P·V` |

计算定义用 TE 写，再经 `te.create_prim_func` 转成 TensorIR。每个目标有三档调度。

### 环境（实际执行的命令）

```bash
uv venv -p 3.12 .venv-tvm
uv pip install -p .venv-tvm/bin/python apache-tvm numpy
# 必须降级 tvm-ffi，否则 MetaSchedule 无法使用（见“踩坑”第 1 条）
uv pip install -p .venv-tvm/bin/python "apache-tvm-ffi==0.1.14.post1"
# MetaSchedule 运行时依赖（wheel 没有自动装上）
uv pip install -p .venv-tvm/bin/python psutil xgboost cloudpickle
```

实际版本：Python 3.12.13，apache-tvm 0.27.0.post1（PyPI 的 macOS arm64 wheel，自带 Metal 和 LLVM 22），apache-tvm-ffi 0.1.14.post1，numpy 2.5.5，xgboost 3.4.1，psutil 7.2.2，cloudpickle 3.1.3，scipy 1.18.1（随 xgboost 安装），ml-dtypes 0.7.0。

PyPI 上的 apache-tvm 已包含 Relax、`s_tir`（Schedule / MetaSchedule / dlight）和 Metal 后端，不需要退回 MLC nightly。

### 运行

```bash
.venv-tvm/bin/python tvm/attn_tvm.py --target all            # 有调优库就用，没有则 tuned 档显示 skipped
.venv-tvm/bin/python tvm/attn_tvm.py --target metal --tune   # 先调优（默认 256 trials/目标），再跑基准
.venv-tvm/bin/python tvm/attn_tvm.py --target cpu 256 64     # 自定义 N D（调优库只对应 1024×64）
```

### 目标

- CPU：`{"kind":"llvm","mtriple":"arm64-apple-macos","mcpu":"apple-m4","num-cores":10}`。内置 LLVM 22 能识别 `apple-m4`；如果识别不了，脚本会回退到 `apple-m1`。`num-cores` 取 10，即 M4 Pro 的性能核数量，MetaSchedule 的并行规则会读取这个值。
- GPU：`{"kind":"metal","thread_warp_size":32,"max_threads_per_block":1024,"max_shared_memory_per_block":32768,"max_num_threads":256,"host":<上面的 CPU target>}`，数值与 TVM 自带 tag `apple/m2-gpu` 相同。dlight、手写调度、调优、查库、编译全都使用这同一个 target 对象。

### 三档调度

**1. default**
- CPU：完全不调度，直接编译 TE 生成的朴素循环（单线程，基本是标量代码）。
- Metal：`dlight.ApplyDefaultSchedule(Matmul, GEMV, Reduction, GeneralReduction, Fallback)`。没有线程绑定的 GPU kernel 无法运行，所以这一档必须做最少的调度。
- 编译时显式使用 `relax.pipeline.default_build_pipeline()`，这条管线只做 lowering，不做算子融合，也不会自动套用 dlight。`relax.build` 在 GPU 上默认会自动套用 dlight，不显式指定管线会让各档的区别失真。手写档和调优档的 PrimFunc 还会标上 `tirx.is_scheduled`。

**2. hand（手写 `s_tir.Schedule`）**
- CPU matmul（`qk`、`pv`）：
  - 4×16 寄存器分块，`cache_write` 到 local 累加器。
  - 循环顺序为 `io·jo | k | ii(unroll) | jj(vectorize)`，`io×jo` 融合后 parallel。
  - `qk` 另外用 `cache_read` 加 `transform_layout` 把 K 打包成 Kᵀ（D×N），让最内层的 j 连续访存。
  - scale epilogue 用 `reverse_compute_inline` 合进写回。
- CPU softmax：`E` 用 compute_inline 消掉，`row_max`/`row_sum` 用 `compute_at` 挪到 `P` 的行循环下面，行循环 parallel，列方向 4 路 vectorize。
- Metal matmul：
  - `blockIdx.{x,y}` 和 `threadIdx.{x,y}` 二维绑定，每线程算 4×4 个输出，结果写在 local 寄存器里。
  - A 和 B 的 tile 用 `cache_read` 放进 shared（threadgroup）内存，并由全体线程协作加载。K 方向每步 32。
  - `qk` 每个 threadgroup 算 64×64，即 16×16 线程。`pv` 每个 threadgroup 算 32×64，即 8×16 线程，共 32 个 threadgroup。
- Metal softmax：
  - 每行一个 threadgroup（`blockIdx.x`），每组 256 线程。
  - `row_max`/`row_sum` 的规约轴绑定到 `threadIdx.x`，由 TVM 的 cross-thread reduction 降成 SIMD shuffle 加 threadgroup 内存。
  - 行标量用 `set_scope` 放进 shared 内存。

**3. tuned（MetaSchedule）**
- 用 `ms.tune_tir` 对 3 个 PrimFunc 一起调优：每个目标 `max_trials_global=256`，`num_trials_per_iter=32`，`seed=42`，cost model 用 XGB，搜索策略为 evolutionary。
- 调优库保存在 `tvm/tuning_db/<cpu|metal>/`（JSONDatabase 格式；两个 database_*.json 已入库，logs/ 不入库）。运行时用 `compile_tir(db, func, target)` 按 PrimFunc 查最佳调度。
- 实际预算和耗时：
  - CPU：完成 **224 trials**（pv 64、qk 96、softmax 64），约 3.5 分钟。第 8 批（softmax）发送过程中会话被中断，库里留下 224 条记录，没有重跑，直接使用。
  - Metal：完成 **256 trials**（pv 96、qk 96、softmax 64），用时 200.6 s。
  - 两次调优都是在其他 agent 同时占用机器的情况下进行的，结果有噪声。
- 调优日志报告的各 kernel 最佳延迟：
  - CPU：pv 219 µs，qk 317 µs，softmax 304 µs。softmax 不如手写版。
  - Metal：pv 85 µs，qk 41 µs，softmax 27 µs，合计约 154 µs。

### 计时口径

- 计时对象是 Relax VM 的入口 `main(q, k, v)`，端到端测量：3 次 kernel launch、VM 调度、输出张量分配（来自 VM 的池化分配器）都算在内。
- Q/K/V 在计时前一次性上传到设备，不计入 host↔device 拷贝。
- 先 warmup 3 次，再测 7 轮，每轮 20 次迭代，每次迭代后调用 `dev.sync()`。取每轮的均值，报告 7 轮的中位数、最小值和最大值。
- 正确性：每一档都与 numpy float64 参考结果比较，容差 1e-4。最后一行报告所有档里最差的误差。
- Metal 的端到端时间（约 0.3 ms）明显大于调优日志里三个 kernel 之和（约 0.15 ms），多出来的主要是每次迭代的 VM 调度、3 次 command buffer 提交和 sync 开销。如果要看纯 kernel 时间，可参考调优日志。

### 结果（2026-12-16，M4 Pro，机器空闲时与其他后端依次运行）

```
TVM-CPU default: 58.885 ms  (median of 7 runs, min 58.380, max 59.584)
TVM-CPU hand: 1.361 ms  (median of 7 runs, min 1.295, max 1.400)
TVM-CPU tuned: 1.132 ms  (median of 7 runs, min 1.065, max 1.201)
TVM-Metal default: 0.336 ms  (median of 7 runs, min 0.325, max 1.070)
TVM-Metal hand: 0.321 ms  (median of 7 runs, min 0.314, max 0.917)
TVM-Metal tuned: 0.298 ms  (median of 7 runs, min 0.292, max 0.614)
Result      : PASS (max abs diff 1.11e-07, tolerance 1e-04)
```

Metal default 档波动较大：调优期间机器有负载时测到过 0.97 ms。与其他后端的对比见仓库根目录 README 的「本机实测」。

调优记录与 target 参数绑定（apple-m4、10 核、Metal warp 32）。换一台机器时，调优档大概率找不到匹配的记录，需要先 `make tune-tvm`。

### 踩坑

1. **apache-tvm 0.27.0.post1 与最新的 apache-tvm-ffi 0.1.16 不兼容。** 两者搭配时，任何 TIR 节点（连一个 `tirx.Var` 都算）做 JSON 序列化都会报 `Check failed: error.type_index() == TypeIndex::kTVMFFIError (4194305 vs. 67)`，MetaSchedule 的 `TuneContext` 和数据库因此都无法使用。0.1.15.post2 同样有问题，降到 `apache-tvm-ffi==0.1.14.post1` 后正常。普通的编译和运行不受影响。
2. **API 大改。** 新版中 `tvm.tir` 改名为 `tvm.tirx`，`tvm.tir.Schedule` 改为 `tvm.s_tir.Schedule`，`get_block` 改为 `get_sblock`；dlight 和 MetaSchedule 分别在 `tvm.s_tir.dlight` 和 `tvm.s_tir.meta_schedule`；Relax 的 `TensorStructInfo` 改为 `relax.TensorType`；`T.prim_func` 要写成 `@T.prim_func(s_tir=True)` 才能用 `T.sblock`。
3. **Target 不再接受 CLI 字符串。** `"llvm -mcpu=apple-m4"` 直接报错，必须写成 JSON dict。设备也不能用 `tvm.device("llvm")`，要用 `tvm.cpu(0)`。另外，`"metal"` 的默认属性 `thread_warp_size=16`、`max_threads_per_block=256` 不符合 Apple GPU，需要手动设置（见上文）。
4. **Metal 调优时 `VerifyGPUCode` postproc 会段错误。** 每个 matmul 候选都会触发，用 apple/m2-gpu tag 或纯 `metal` 都一样，整个调优进程会直接 `libc++abi: terminating` 或 segfault。规避办法：用默认的 CUDA 风格 GPU postproc 列表，去掉 `VerifyGPUCode`。非法候选会在独立的 builder/runner 子进程里失败并被丢弃。
5. **缺少依赖。** wheel 没有带上 MetaSchedule 需要的 `psutil`、`xgboost`、`cloudpickle`，要手动安装。
6. **`torch` 遮蔽。** tvm_ffi 导入时会探测 `torch`。如果当前目录（或 sys.path 上）有名为 `torch/` 的目录，它会被当成命名空间包导入，然后报 `module 'torch' has no attribute 'int8'`。仓库根目录曾有 `torch/` 目录，当时在根目录执行 `python -c "import tvm"` 就会出这个错。脚本启动时会把仓库根目录从 sys.path 中移除，并 `chdir` 到 `tvm/`，这样 MetaSchedule 的 popen worker 也不会受影响。
7. **pass 可能原地修改 IRModule。** dlight 的 `ApplyDefaultSchedule` 跑完后，后续档位在 base module 里找不到原来的 block 名，所以脚本每一档都重新构建一个新的 Relax module。
8. 在 CPU 手写调度中，`decompose_reduction` 要放在 `parallel`/`vectorize` 之后，否则会报 "not a reduction block"。在 Metal softmax 中，`compute_at` 到 blockIdx 下的中间 buffer 必须 `set_scope("shared")`，否则会生成非法的 `device float row_max[256]` 局部数组。
