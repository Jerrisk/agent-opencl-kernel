(() => {
  "use strict";

  const SHAPE = { N: 1024, D: 64, dtype: "float32", heads: 1, causal: false };
  const HARDWARE = "Apple M4 Pro（macOS，OpenCL 1.2 GPU 设备）";

  // latencyMs 为 null 表示没有可比较的耗时记录，页面显示「尚无记录」。
  const BENCHMARKS = [
    {
      id: "scalar",
      name: "Scalar",
      color: "var(--scalar)",
      device: "CPU（单线程标量）",
      source: "neon/attn_neon.c, opencl/attn_opencl.c",
      latencyMs: 59.0,
      latencyNote: "59.0 ms（7 轮中位数，58.7–59.3）",
      reportedSpeedup: null,
      accuracy: "基准真值（其他后端都与它比较）",
      timing: "7 轮，每轮 3 次 attention_ref 取平均，取 7 轮中位数。",
      flow: ["逐元素三重循环计算 S", "逐行 softmax（expf）", "S·V 累加得到 O"],
      memory: "Q/K/V/O 各 256 KiB；S 由 malloc 分配，4 MiB",
      notes: "两份 attention_ref 的非 causal 路径一致；OpenCL 版额外支持 causal mask，本页测量未开启。D 为任意值均可。",
    },
    {
      id: "neon",
      name: "NEON",
      color: "var(--neon)",
      device: "CPU（ARM 128 位 SIMD）",
      source: "neon/attn_neon.c",
      latencyMs: 7.93,
      latencyNote: "7.93 ms（7 轮中位数，7.87–8.00）",
      reportedSpeedup: 7.44,
      accuracy: "max abs diff 1.6e-7（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次 attention_neon 取平均，取 7 轮中位数。",
      flow: ["Q·K 点积：4 路累加器，每次 16 个 float", "softmax：向量化 max，4 路 Cephes 多项式 exp", "S·V：按 D 分块 16 个 float 的寄存器累加"],
      memory: "Q/K/V/O/S 均为 64 字节对齐分配；S 4 MiB 由调用方传入，不再 malloc",
      notes: "要求 D 为 4 的倍数；exp 的完整 4-lane 分组使用多项式近似，N 不能被 4 整除时尾部元素回退到 libm expf。",
    },
    {
      id: "accelerate",
      name: "Accelerate",
      color: "var(--accel)",
      device: "CPU（Accelerate：BLAS + vDSP，矩阵协处理器）",
      source: "accelerate/attn_accelerate.c",
      latencyMs: 0.88,
      latencyNote: "0.88 ms（7 轮中位数，0.876–0.889；VECLIB_MAXIMUM_THREADS=1 时 0.86 ms）",
      reportedSpeedup: 68.2,
      accuracy: "max abs diff 1.7e-7（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次取平均，取中位数；S 缓冲区在计时外分配。",
      flow: ["cblas_sgemm：S = scale·Q·Kᵀ（scale 并入 alpha）", "逐行 softmax：vDSP_maxv → vDSP_vsadd → vvexpf → vDSP_sve → 乘 1/sum", "cblas_sgemm：O = S·V"],
      memory: "S 为 N×N 中间矩阵（4 MiB），由调用方分配一次复用；Q/K/V/O 各 256 KiB",
      notes: "CPU 侧最快。限制为单线程（VECLIB_MAXIMUM_THREADS=1）耗时不变，说明 sgemm 跑在矩阵协处理器（AMX/SME）上而不是多核 SIMD；Apple 未公开文档，属于根据性能的推断。",
    },
    {
      id: "bnns",
      name: "BNNS",
      color: "var(--bnns)",
      device: "CPU（Accelerate BNNS 多头注意力层）",
      source: "accelerate/attn_bnns.c",
      latencyMs: 1.44,
      latencyNote: "1.44 ms（7 轮中位数，1.42–1.46）",
      reportedSpeedup: 41.07,
      accuracy: "max abs diff 1.3e-7（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次 BNNSApplyMultiheadAttention 取平均，取中位数；filter 与 workspace 在计时外创建。",
      flow: ["BNNSFilterCreateLayerMultiheadAttention：1 头，Q/K/V/输出投影为单位阵", "BNNSApplyMultiheadAttention：投影 → QKᵀ·scale → softmax → ·V → 输出投影"],
      memory: "额外 5 MiB workspace（调用方提供，复用）；4 个 D×D 单位阵投影权重各 16 KiB",
      notes: "4 次单位阵投影多出约 12.5% 计算量，因此比纯 Accelerate 慢。非 Graph 的 BNNS 接口自 macOS 15 起全部标记弃用（运行时可用）；BNNSGraph 在 C 里只能从编译好的 CoreML 模型加载，未采用。",
    },
    {
      id: "tvm-cpu-hand",
      name: "TVM-CPU 手写",
      color: "var(--tvm-cpu)",
      device: "CPU（TVM llvm，mcpu=apple-m4）",
      source: "tvm/attn_tvm.py",
      latencyMs: 1.36,
      latencyNote: "1.36 ms（手写 Schedule，7 轮中位数，1.30–1.40）",
      reportedSpeedup: null,
      reportedSpeedupNote: "不适用（脚本不跑标量参考）",
      accuracy: "vs numpy float64 max abs diff 1.1e-7（阈值 1e-4，PASS）",
      card: false,
    },
    {
      id: "tvm-cpu",
      name: "TVM-CPU 调优",
      color: "var(--tvm-cpu)",
      device: "CPU（TVM llvm，mcpu=apple-m4）",
      source: "tvm/attn_tvm.py, tvm/tuning_db/cpu",
      latencyMs: 1.13,
      latencyNote: "1.13 ms（MetaSchedule，7 轮中位数，1.07–1.20）",
      reportedSpeedup: null,
      reportedSpeedupNote: "不适用（脚本不跑标量参考）",
      accuracy: "vs numpy float64 max abs diff 8.6e-8（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次 Relax VM main(q,k,v) + dev.sync()，取中位数；含 VM 调度与输出分配。",
      flow: ["TensorIR 三个 PrimFunc：qk（含 scale）→ softmax → pv，Relax call_tir 串联", "默认：不调度，58.9 ms（与标量相当）", "手写 Schedule：4×16 寄存器分块 + vectorize + parallel，K 预打包为 Kᵀ，1.36 ms", "MetaSchedule：224 trials（XGB cost model），1.13 ms"],
      memory: "三个 kernel 之间物化 S/P 两个 N×N 中间张量（各 4 MiB），由 Relax VM 池化分配",
      notes: "apache-tvm 0.27.0.post1（PyPI）。调优后仍比 Accelerate 慢约 30%：调优出的 softmax（304 µs）反而不如手写版。调优库已入库，make run-tvm 直接复用。",
    },
    {
      id: "opencl",
      name: "OpenCL",
      color: "var(--opencl)",
      device: "GPU（OpenCL 设备，本机报为 Apple M4 Pro GPU）",
      source: "opencl/attn_opencl.c, opencl/attn_kernel.cl",
      latencyMs: 1.17,
      latencyNote: "1.17 ms（7 轮中位数，1.16–1.27）",
      reportedSpeedup: 53.65,
      accuracy: "max abs diff 5.2e-8（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次三内核入队 + clFinish 取平均，取中位数；不含主机↔设备数据拷贝。",
      flow: ["scores_kernel：N×N 个 work-item，各算一个 score", "softmax_kernel：每行一个 work-item", "output_kernel：N×D 个 work-item，各算一个输出"],
      memory: "S 作为 N×N 的 read-write 缓冲区写回设备全局内存（4 MiB）；输入 copy host ptr，输出只读回一次",
      notes: "编译选项 -cl-std=CL1.2（已移除 -cl-fast-relaxed-math：它隐含 finite-math-only，与 causal mask 的 -INFINITY 冲突）；支持 causal mask。",
    },
    {
      id: "mlx",
      name: "MLX",
      color: "var(--mlx)",
      device: "GPU（Metal，Apple Silicon）",
      source: "mlx/attn_demo.py",
      latencyMs: 0.22,
      latencyNote: "0.22 ms（mx.fast 融合内核，7 轮中位数，0.21–0.22；手写版 0.29 ms）",
      reportedSpeedup: null,
      // MLX 脚本不运行 C 标量参考；它打印的加速比是「融合内核 vs MLX 手写版」，基准不同，不能填入此列。
      reportedSpeedupNote: "不适用（脚本不跑标量参考）",
      accuracy: "手写版 vs 融合内核（head_dim=64）max abs diff 1.2e-6（阈值 1e-5，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次、每次 mx.eval 同步后取平均，取中位数；含 Python 调度开销，与 C 版本计时口径不完全相同。",
      flow: ["手写版：QKᵀ × scale → 加 mask → mx.softmax → 与 V 矩阵乘", "优化版：mx.fast.scaled_dot_product_attention（融合内核）", "另有 nn.MultiHeadAttention 与 Transformer block"],
      memory: "手写版显式物化 [B,H,T,T] 权重；优化内核由框架管理",
      notes: "基准 shape 已对齐为 B=1, H=1, N=1024, D=64、无 mask。注意 head_dim=16 时 mx.fast 会回退为普通算子，不走融合内核。",
    },
    {
      id: "torch-mps",
      name: "torch MPS",
      color: "var(--torch)",
      device: "GPU（PyTorch 2.8 MPS 后端）",
      source: "pytorch/attn_torch.py",
      latencyMs: 0.28,
      latencyNote: "0.28 ms（F.scaled_dot_product_attention，7 轮中位数，0.275–0.283；手写版 0.34 ms）",
      reportedSpeedup: null,
      reportedSpeedupNote: "不适用（脚本不跑标量参考）",
      accuracy: "vs numpy float64 max abs diff 8.2e-8（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次，每次后 torch.mps.synchronize()，取中位数；含 Python 调度开销，输入在计时前上传。",
      flow: ["手写版：softmax(q @ kᵀ · scale) @ v，4 个独立算子", "SDPA：F.scaled_dot_product_attention，一张 MPS 图执行"],
      memory: "SDPA 在 MPS 上走 _scaled_dot_product_attention_math_for_mps，仍物化 N×N 分数矩阵（4 MiB）",
      notes: "这个 shape 下 SDPA 不是 FlashAttention 式融合内核，结果与手写版逐位相同；更快只是因为少了几次算子调度。首次调用有 7–15 ms 的图编译开销，已由预热吸收。",
    },
    {
      id: "tvm-metal-hand",
      name: "TVM-Metal 手写",
      color: "var(--tvm-metal)",
      device: "GPU（TVM metal）",
      source: "tvm/attn_tvm.py",
      latencyMs: 0.32,
      latencyNote: "0.32 ms（手写 Schedule，7 轮中位数，0.31–0.92）",
      reportedSpeedup: null,
      reportedSpeedupNote: "不适用（脚本不跑标量参考）",
      accuracy: "vs numpy float64 max abs diff 8.6e-8（阈值 1e-4，PASS）",
      card: false,
    },
    {
      id: "tvm-metal",
      name: "TVM-Metal 调优",
      color: "var(--tvm-metal)",
      device: "GPU（TVM metal）",
      source: "tvm/attn_tvm.py, tvm/tuning_db/metal",
      latencyMs: 0.30,
      latencyNote: "0.30 ms（MetaSchedule，7 轮中位数，0.29–0.61）",
      reportedSpeedup: null,
      reportedSpeedupNote: "不适用（脚本不跑标量参考）",
      accuracy: "vs numpy float64 max abs diff 8.6e-8（阈值 1e-4，PASS）",
      timing: "3 次预热；7 轮，每轮 20 次 Relax VM main(q,k,v) + dev.sync()，取中位数；含 VM 调度、3 次 command buffer 提交与同步。",
      flow: ["同一份 TensorIR，target = metal（warp 32）", "默认：dlight 默认 GPU 规则，0.34 ms（波动大，曾测到 0.97 ms）", "手写 Schedule：blockIdx/threadIdx 绑定 + threadgroup 内存分块，softmax 用跨线程规约，0.32 ms", "MetaSchedule：256 trials，0.30 ms"],
      memory: "S/P 两个 N×N 中间张量写回设备内存（各 4 MiB）；matmul tile 放在 threadgroup 内存",
      notes: "调优日志里三个 kernel 合计仅约 154 µs，端到端 0.30 ms 中约一半是 VM 调度和提交/同步开销。调优需移除 VerifyGPUCode postproc（它在本版本会段错误）。",
    },
  ];

  const state = { metric: "latency", hidden: new Set() };

  const baseline = BENCHMARKS.find((b) => b.id === "scalar");

  const fmtMs = (v) => `${v} ms`;
  const fmtSpeedup = (v) => `${v.toFixed(1)}x`;
  function speedupOf(b) {
    if (b.latencyMs == null || baseline.latencyMs == null) return null;
    return baseline.latencyMs / b.latencyMs;
  }

  function renderFilters() {
    const host = document.getElementById("backend-filters");
    host.innerHTML = "";
    BENCHMARKS.forEach((b) => {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.value = b.id;
      input.checked = !state.hidden.has(b.id);
      input.addEventListener("change", () => {
        if (input.checked) state.hidden.delete(b.id);
        else state.hidden.add(b.id);
        renderChart();
      });
      label.append(input, document.createTextNode(b.name));
      host.append(label);
    });
  }

  function renderChart() {
    const host = document.getElementById("chart-bars");
    const summary = document.getElementById("chart-summary");
    host.innerHTML = "";

    const rows = BENCHMARKS.filter((b) => !state.hidden.has(b.id));
    const values = rows.map((b) => (state.metric === "latency" ? b.latencyMs : speedupOf(b)));
    const max = Math.max(0, ...values.filter((v) => v != null));
    const hasData = values.some((v) => v != null);

    rows.forEach((b, i) => {
      const v = values[i];
      const row = document.createElement("div");
      row.className = "bar-row" + (v == null ? " na" : "");
      row.style.setProperty("--color", b.color);

      const label = document.createElement("div");
      label.className = "bar-label";
      label.append(Object.assign(document.createElement("span"), { className: "dot" }), document.createTextNode(b.name));

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = v != null && max > 0 ? `${(v / max) * 100}%` : "0";
      track.append(fill);

      const value = document.createElement("div");
      value.className = "bar-value";
      value.textContent = v == null ? "尚无记录" : state.metric === "latency" ? fmtMs(v) : fmtSpeedup(v);

      row.append(label, track, value);
      row.setAttribute("role", "listitem");
      row.setAttribute("aria-label", `${b.name}：${value.textContent}`);
      host.append(row);
    });
    host.setAttribute("role", "list");

    if (!rows.length) {
      summary.textContent = "已隐藏全部后端。";
    } else if (!hasData) {
      summary.textContent = "所选后端暂无该指标的数据。";
    } else if (state.metric === "latency") {
      summary.textContent = "条形长度按最大延迟等比缩放，越短越快。";
    } else {
      const scalarVisible = rows.some((b) => b.id === baseline.id);
      const missing = rows.filter((b) => b.latencyMs == null).map((b) => b.name);
      const parts = [
        scalarVisible
          ? "加速比以 Scalar 为 1.0x 基准。"
          : "加速比仍以 Scalar 为基准计算；Scalar 当前已隐藏。",
      ];
      if (missing.length) parts.push(`${missing.join("、")} 尚无延迟记录，无法计算。`);
      summary.textContent = parts.join(" ");
    }
  }

  function renderTable() {
    const head = document.querySelector("#metrics-table thead");
    const body = document.querySelector("#metrics-table tbody");
    head.innerHTML = "";
    body.innerHTML = "";

    const cols = ["后端", "运行设备", "延迟 (ms)", "按延迟换算加速比", "基准报告加速比", "误差 / 正确性", "源码"];
    const trh = document.createElement("tr");
    cols.forEach((c) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = c;
      trh.append(th);
    });
    head.append(trh);

    BENCHMARKS.forEach((b) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.style.setProperty("--color", b.color);
      th.innerHTML = '<span class="dot" aria-hidden="true"></span>';
      th.append(document.createTextNode(b.name));
      tr.append(th);

      const cells = [
        b.device,
        b.latencyMs == null ? null : b.latencyNote,
        b.id === baseline.id ? "1.0x（基准）" : speedupOf(b) == null ? null : fmtSpeedup(speedupOf(b)),
        b.id === baseline.id
          ? "1.0x（基准）"
          : b.reportedSpeedup != null
            ? `${b.reportedSpeedup}x`
            : b.reportedSpeedupNote || null,
        b.accuracy,
        b.source,
      ];
      const full = [b.device, b.latencyNote, b.id === baseline.id ? "1.0x（基准）" : "尚无记录", "尚无基准报告加速比", b.accuracy, b.source];
      cells.forEach((c, i) => {
        const td = document.createElement("td");
        td.className = "num";
        if (c == null) {
          c = "尚无记录";
          td.classList.add("na");
          td.title = full[i];
        }
        td.textContent = c;
        tr.append(td);
      });
      body.append(tr);
    });
  }

  function renderCards() {
    const host = document.getElementById("impl-cards");
    host.innerHTML = "";
    BENCHMARKS.filter((b) => b.card !== false).forEach((b) => {
      const card = document.createElement("article");
      card.className = "card";
      card.style.setProperty("--color", b.color);
      const h = document.createElement("h3");
      h.textContent = b.name;
      const tag = document.createElement("p");
      tag.className = "tag";
      tag.textContent = b.device;
      const dl = document.createElement("dl");
      [["计算流程", b.flow.join(" → ")], ["内存特征", b.memory], ["计时方式", b.timing], ["说明", b.notes]].forEach(
        ([k, v]) => {
          const dt = document.createElement("dt");
          dt.textContent = k;
          const dd = document.createElement("dd");
          dd.textContent = v;
          dl.append(dt, dd);
        }
      );
      card.append(h, tag, dl);
      host.append(card);
    });
  }

  document.querySelectorAll('input[name="metric"]').forEach((r) =>
    r.addEventListener("change", () => {
      state.metric = r.value;
      renderChart();
    })
  );
  document.getElementById("reset").addEventListener("click", () => {
    state.metric = "latency";
    state.hidden.clear();
    document.querySelector('input[name="metric"][value="latency"]').checked = true;
    renderFilters();
    renderChart();
  });

  renderFilters();
  renderChart();
  renderTable();
  renderCards();
})();
