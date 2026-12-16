#!/usr/bin/env python3
"""Single-head scaled dot-product attention with Apache TVM (Relax + TensorIR).

    O = softmax(Q . K^T / sqrt(D)) . V        Q, K, V, O : (N, D) float32, no mask

Three TensorIR PrimFuncs composed by a Relax function via R.call_tir:
    k1 "qk"      : S = Q . K^T * scale         (matmul block + scale epilogue block)
    k2 "softmax" : row softmax = max -> exp -> sum -> normalize (4 blocks)
    k3 "pv"      : O = P . V

Schedule tiers per target (CPU = llvm apple-m4, GPU = metal):
    default : CPU -> no schedule at all; Metal -> dlight default GPU rules
    hand    : hand-written s_tir.Schedule
    tuned   : MetaSchedule database in tvm/tuning_db/<cpu|metal>/ (create with --tune)

Timed: the Relax VM entry `main(q, k, v)` end to end (3 kernel launches + VM
dispatch + output allocation from the VM's pooled allocator). Q/K/V are uploaded
to the device once, before timing. dev.sync() after every iteration.

Usage: python tvm/attn_tvm.py [--target cpu|metal|all] [--tune] [--trials T] [N D]
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# The repo root contains a `torch/` demo directory which, if it were importable,
# would shadow PyTorch and crash tvm_ffi's optional torch probing. Make sure the
# repo root is not on sys.path, and run from tvm/ so MetaSchedule's popen workers
# (which put their cwd on sys.path) do not pick it up either.
_ROOT = os.path.dirname(HERE)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _ROOT]
os.chdir(HERE)

import numpy as np  # noqa: E402
import tvm  # noqa: E402
from tvm import relax, te  # noqa: E402
from tvm import s_tir  # noqa: E402
from tvm.s_tir import dlight as dl  # noqa: E402

WARMUP, ROUNDS, ITERS = 3, 7, 20
TOL = 1e-4
DB_ROOT = os.path.join(HERE, "tuning_db")

CPU_TARGET = {
    "kind": "llvm",
    "mtriple": "arm64-apple-macos",
    "mcpu": "apple-m4",
    "num-cores": 10,  # M4 Pro performance cores (MetaSchedule parallel rules read this)
}
# Plain "metal" defaults to warp 16 / 256 threads; Apple GPUs have SIMD width 32
# and 1024 threads per threadgroup (same values as TVM's apple/m2-gpu tag).
METAL_TARGET = {
    "kind": "metal",
    "max_threads_per_block": 1024,
    "max_shared_memory_per_block": 32768,
    "thread_warp_size": 32,
    "max_num_threads": 256,
    "max_function_args": 31,
    "host": CPU_TARGET,
}


def make_target(name):
    if name == "cpu":
        d = dict(CPU_TARGET)
        if "apple-m4" not in tvm.target.codegen.llvm_get_cpu_archlist(tvm.target.Target(
                {"kind": "llvm", "mtriple": "arm64-apple-macos"})):
            d["mcpu"] = "apple-m1"
        return tvm.target.Target(d)
    d = dict(METAL_TARGET)
    d["host"] = make_target("cpu").export()
    return tvm.target.Target(d)


# --------------------------------------------------------------------------
# Compute definitions (TE -> TensorIR PrimFuncs)
# --------------------------------------------------------------------------
def prim_funcs(n, d):
    scale = 1.0 / math.sqrt(d)
    q = te.placeholder((n, d), "float32", name="Q")
    k = te.placeholder((n, d), "float32", name="K")
    rk = te.reduce_axis((0, d), name="k")
    s_mm = te.compute((n, n), lambda i, j: te.sum(q[i, rk] * k[j, rk], axis=rk), name="S_mm")
    s = te.compute((n, n), lambda i, j: s_mm[i, j] * te.const(scale, "float32"), name="S")
    f_qk = te.create_prim_func([q, k, s])

    s_in = te.placeholder((n, n), "float32", name="S_in")
    rj = te.reduce_axis((0, n), name="j")
    mx = te.compute((n,), lambda i: te.max(s_in[i, rj], axis=rj), name="row_max")
    e = te.compute((n, n), lambda i, j: te.exp(s_in[i, j] - mx[i]), name="E")
    rj2 = te.reduce_axis((0, n), name="j2")
    sm = te.compute((n,), lambda i: te.sum(e[i, rj2], axis=rj2), name="row_sum")
    p = te.compute((n, n), lambda i, j: e[i, j] / sm[i], name="P")
    f_sm = te.create_prim_func([s_in, p])

    p_in = te.placeholder((n, n), "float32", name="P_in")
    v = te.placeholder((n, d), "float32", name="V")
    rj3 = te.reduce_axis((0, n), name="j")
    o = te.compute((n, d), lambda i, c: te.sum(p_in[i, rj3] * v[rj3, c], axis=rj3), name="O")
    f_pv = te.create_prim_func([p_in, v, o])
    funcs = {"qk": f_qk, "softmax": f_sm, "pv": f_pv}
    return {name: f.with_attr("global_symbol", name) for name, f in funcs.items()}


def relax_module(n, d, funcs):
    bb = relax.BlockBuilder()
    qv = relax.Var("q", relax.TensorType((n, d), "float32"))
    kv = relax.Var("k", relax.TensorType((n, d), "float32"))
    vv = relax.Var("v", relax.TensorType((n, d), "float32"))
    gvs = {name: bb.add_func(f, name) for name, f in funcs.items()}
    with bb.function("main", [qv, kv, vv]):
        with bb.dataflow():
            s = bb.emit(relax.call_tir(gvs["qk"], [qv, kv], relax.TensorType((n, n), "float32")))
            p = bb.emit(relax.call_tir(gvs["softmax"], [s], relax.TensorType((n, n), "float32")))
            o = bb.emit_output(relax.call_tir(gvs["pv"], [p, vv], relax.TensorType((n, d), "float32")))
        bb.emit_func_output(o)
    return bb.get()


def map_primfuncs(mod, fn):
    """Return a copy of mod with every PrimFunc replaced by fn(name, func)."""
    mod = mod.clone() if hasattr(mod, "clone") else tvm.IRModule(dict(mod.functions_items()))
    for gv, f in list(mod.functions_items()):
        if isinstance(f, tvm.tirx.PrimFunc):
            mod[gv] = fn(gv.name_hint, f)
    return mod


def _sched(f):
    return s_tir.Schedule(tvm.IRModule({"main": f}))


def _done(sch, f):
    return sch.mod["main"].with_attr("tirx.is_scheduled", True)


# --------------------------------------------------------------------------
# Hand-written CPU schedules
# --------------------------------------------------------------------------
def cpu_matmul(sch, blk, ti, tj, vec, parallel_fuse=1):
    """Register-tiled matmul: (i,j,k) -> io jo | k ii jj, local accumulator, vectorized jj."""
    i, j, k = sch.get_loops(blk)
    io, ii = sch.split(i, [None, ti])
    jo, jj = sch.split(j, [None, tj])
    sch.reorder(io, jo, k, ii, jj)
    cw = sch.cache_write(blk, 0, "local")
    sch.reverse_compute_at(cw, jo)
    sch.parallel(sch.fuse(io, jo) if parallel_fuse else io)
    sch.unroll(ii)
    _, jv = sch.split(jj, [None, vec])
    sch.vectorize(jv)
    sch.decompose_reduction(blk, k)
    return cw


def hand_cpu(name, f):
    sch = _sched(f)
    if name == "qk":
        blk = sch.get_sblock("S_mm")
        # Pack K -> K^T (D, N) so the inner (j) loop reads contiguous memory.
        kc = sch.cache_read(blk, 1, "global")
        sch.transform_layout(kc, ("write", 0), lambda j, c: (c, j))
        cw = cpu_matmul(sch, blk, ti=4, tj=16, vec=16)
        sch.reverse_compute_inline(sch.get_sblock("S"))  # scale fused into write-back
        loops = sch.get_loops(cw)
        sch.vectorize(sch.split(loops[-1], [None, 4])[-1])
        kl = sch.get_loops(kc)
        sch.parallel(kl[0])
    elif name == "softmax":
        sch.compute_inline(sch.get_sblock("E"))
        norm = sch.get_sblock("P")
        i, j = sch.get_loops(norm)
        sch.compute_at(sch.get_sblock("row_sum"), i)
        sch.compute_at(sch.get_sblock("row_max"), i)
        sch.parallel(i)
        _, jv = sch.split(j, [None, 4])
        sch.vectorize(jv)
    elif name == "pv":
        blk = sch.get_sblock("O")
        cw = cpu_matmul(sch, blk, ti=4, tj=16, vec=16)
        loops = sch.get_loops(cw)
        sch.vectorize(sch.split(loops[-1], [None, 4])[-1])
    return _done(sch, f)


# --------------------------------------------------------------------------
# Hand-written Metal schedules
# --------------------------------------------------------------------------
def gpu_matmul(sch, blk, bm, bn, tm, tn, bk):
    """Shared-memory tiled matmul. Block tile bm x bn, per-thread tile tm x tn, k-step bk."""
    i, j, k = sch.get_loops(blk)
    ty_n, tx_n = bm // tm, bn // tn
    bi, ty, ii = sch.split(i, [None, ty_n, tm])
    bj, tx, jj = sch.split(j, [None, tx_n, tn])
    ko, ki = sch.split(k, [None, bk])
    sch.reorder(bi, bj, ty, tx, ko, ki, ii, jj)
    sch.bind(bi, "blockIdx.y")
    sch.bind(bj, "blockIdx.x")
    sch.bind(ty, "threadIdx.y")
    sch.bind(tx, "threadIdx.x")
    cw = sch.cache_write(blk, 0, "local")
    sch.reverse_compute_at(cw, tx)
    for idx in (0, 1):
        cr = sch.cache_read(blk, idx, "shared")
        sch.compute_at(cr, ko)
        f = sch.fuse(*sch.get_loops(cr)[-2:])
        _, fy, fx = sch.split(f, [None, ty_n, tx_n])
        sch.bind(fy, "threadIdx.y")
        sch.bind(fx, "threadIdx.x")
    sch.decompose_reduction(blk, ko)
    sch.unroll(ki)
    sch.unroll(ii)
    sch.unroll(jj)
    return cw


def hand_metal(name, f):
    sch = _sched(f)
    if name == "qk":
        # 64x64 block tile, 16x16 threads, 4x4 outputs/thread, whole D in 2 k-steps.
        gpu_matmul(sch, sch.get_sblock("S_mm"), bm=64, bn=64, tm=4, tn=4, bk=32)
        sch.reverse_compute_inline(sch.get_sblock("S"))
    elif name == "softmax":
        # One threadgroup per row, 256 threads; reductions bound to threadIdx.x are
        # lowered to SIMD-group shuffles + threadgroup memory (cross-thread allreduce).
        sch.compute_inline(sch.get_sblock("E"))
        norm = sch.get_sblock("P")
        i, j = sch.get_loops(norm)
        sch.bind(i, "blockIdx.x")
        for b in ("row_sum", "row_max"):
            rb = sch.get_sblock(b)
            sch.compute_at(rb, i)
            sch.set_scope(rb, 0, "shared")  # per-row scalar lives in threadgroup memory
            r = sch.get_loops(rb)[-1]
            _, tx = sch.split(r, [None, 256])
            sch.bind(tx, "threadIdx.x")
        _, tx = sch.split(j, [None, 256])
        sch.bind(tx, "threadIdx.x")
    elif name == "pv":
        # O is only 1024x64: 32x64 block tile (32 threadgroups), 8x16 threads, 4x4/thread.
        gpu_matmul(sch, sch.get_sblock("O"), bm=32, bn=64, tm=4, tn=4, bk=32)
    return _done(sch, f)


# --------------------------------------------------------------------------
# Tiers
# --------------------------------------------------------------------------
def tier_default(tname, target, mod):
    if tname == "cpu":
        return mod  # no schedule at all
    with target:
        mod = dl.ApplyDefaultSchedule(
            dl.gpu.Matmul(), dl.gpu.GEMV(), dl.gpu.Reduction(),
            dl.gpu.GeneralReduction(), dl.gpu.Fallback())(mod)
    return mod


def tier_hand(tname, target, mod):
    return map_primfuncs(mod, hand_cpu if tname == "cpu" else hand_metal)


def db_dir(tname):
    return os.path.join(DB_ROOT, tname)


def db_exists(tname):
    p = os.path.join(db_dir(tname), "database_tuning_record.json")
    return os.path.isfile(p) and os.path.getsize(p) > 0


def tier_tuned(tname, target, mod):
    from tvm.s_tir import meta_schedule as ms
    db = ms.database.JSONDatabase(work_dir=db_dir(tname), allow_missing=False)

    def apply(name, f):
        sch = ms.tir_integration.compile_tir(db, f, target)
        if sch is None:
            raise RuntimeError(f"no tuning record for '{name}' in {db_dir(tname)}")
        return sch.mod["main"].with_attr("tirx.is_scheduled", True)
    return map_primfuncs(mod, apply)


def tune(tname, target, funcs, trials):
    from tvm.s_tir import meta_schedule as ms
    os.makedirs(db_dir(tname), exist_ok=True)
    mod = tvm.IRModule(dict(funcs))
    print(f"Tuning {tname}: {trials} trials total over {len(funcs)} tasks -> {db_dir(tname)}",
          flush=True)
    space = "post-order-apply"
    if tname == "metal":
        # Pitfall (apache-tvm 0.27.0.post1, macOS wheel): the VerifyGPUCode postproc
        # segfaults on every matmul candidate for metal targets, killing the tuner.
        # Use the default CUDA-style GPU postprocs minus VerifyGPUCode; invalid
        # candidates (too many threads / too much threadgroup memory) then simply
        # fail in the isolated builder/runner workers and are discarded.
        postprocs = [p for p in ms.postproc.Postproc.create("cuda")
                     if type(p).__name__ != "VerifyGPUCode"]
        space = ms.space_generator.PostOrderApply(
            sch_rules="from-target", postprocs=postprocs, mutator_probs="from-target")
    t0 = time.time()
    ms.tune_tir(mod, target, work_dir=db_dir(tname), max_trials_global=trials,
                num_trials_per_iter=32, seed=42, space=space)
    print(f"Tuning {tname} done in {time.time() - t0:.1f} s", flush=True)


# --------------------------------------------------------------------------
# Build / run / time
# --------------------------------------------------------------------------
def build(mod, target):
    return relax.build(mod, target=target, relax_pipeline=relax.pipeline.default_build_pipeline())


def bench(fn, dev):
    for _ in range(WARMUP):
        fn()
        dev.sync()
    per_round = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(ITERS):
            fn()
            dev.sync()
        per_round.append((time.perf_counter() - t0) * 1e3 / ITERS)
    return float(np.median(per_round)), min(per_round), max(per_round)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["cpu", "metal", "all"], default="all")
    ap.add_argument("--tune", action="store_true", help="run MetaSchedule tuning first")
    ap.add_argument("--trials", type=int, default=256, help="tuning trials per target")
    ap.add_argument("dims", nargs="*", type=int)
    args = ap.parse_args()
    n, d = (args.dims + [1024, 64][len(args.dims):])[:2] if args.dims else (1024, 64)

    tnames = ["cpu", "metal"] if args.target == "all" else [args.target]
    targets = {t: make_target(t) for t in tnames}
    print(f"TVM version : {tvm.__version__}")
    for t in tnames:
        print(f"Target {t:<5}: {targets[t].export()}")
    print(f"Config: N = {n}, D = {d}")

    rng = np.random.default_rng(42)
    q = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    k = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    v = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    s = (q.astype(np.float64) @ k.astype(np.float64).T) / math.sqrt(d)
    s = np.exp(s - s.max(axis=1, keepdims=True))
    ref = (s / s.sum(axis=1, keepdims=True)) @ v.astype(np.float64)

    funcs = prim_funcs(n, d)
    # (a fresh module is built per tier: some passes mutate the IRModule in place)

    if args.tune:
        for t in tnames:
            if t == "metal" and not tvm.metal(0).exist:
                print("Metal device not available; skipping metal tuning")
                continue
            tune(t, targets[t], funcs, args.trials)

    worst = 0.0
    ran = 0
    failed = False
    for t in tnames:
        label_t = "TVM-CPU" if t == "cpu" else "TVM-Metal"
        dev = tvm.cpu(0) if t == "cpu" else tvm.metal(0)
        if t == "metal" and not dev.exist:
            print(f"{label_t} *      : skipped (Metal device not available)")
            continue
        dq, dk, dvv = (tvm.runtime.tensor(x, dev) for x in (q, k, v))
        for tier, fn in (("default", tier_default), ("hand", tier_hand), ("tuned", tier_tuned)):
            label = f"{label_t} {tier}"
            if tier == "tuned" and not db_exists(t):
                print(f"{label}: skipped (no tuning db)")
                continue
            try:
                ex = build(fn(t, targets[t], relax_module(n, d, prim_funcs(n, d))), targets[t])
                vm = relax.VirtualMachine(ex, dev)
                f_main = vm["main"]
                out = f_main(dq, dk, dvv).numpy()
            except Exception as e:  # noqa: BLE001
                msg = [ln for ln in str(e).splitlines() if ln.strip()]
                print(f"{label}: FAILED ({type(e).__name__}: {(msg or [''])[0][:200]})")
                failed = True
                continue
            diff = float(np.max(np.abs(out.astype(np.float64) - ref)))
            worst = max(worst, diff)
            ran += 1
            med, lo, hi = bench(lambda: f_main(dq, dk, dvv), dev)
            print(f"{label}: {med:.3f} ms  (median of {ROUNDS} runs, min {lo:.3f}, max {hi:.3f})"
                  f"  [max abs diff {diff:.2e}]", flush=True)

    ok = (not failed) and ran > 0 and worst < TOL
    print(f"Result      : {'PASS' if ok else 'FAIL'} (max abs diff {worst:.2e}, tolerance {TOL:.0e})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
