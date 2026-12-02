###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One Kimi-K3 KDA block (projections, short conv, recurrence, gated RMSNorm, o_proj), fwd + bwd.

Each variant runs the same layer on the same bf16 weights and input and is graded against an fp32
``kda_layer_fwd(backend="torch")`` reference (relative L2 of y, dx and every weight gradient):

* ``fla``: the all-Triton FLA layer (torch GEMMs, FLA ``causal_conv1d`` + SiLU, FLA ``chunk_kda``
  with the l2norm / gate in the kernel, FLA ``rms_norm_gated``), as the HF remote code runs it.
* ``fla+rec=F/B``: the same layer with the recurrence from aiter (``aiter.ops.kda.chunk_kda``,
  aiter#8755), forward F and backward B in {triton, flydsl}; ``+norm=fly`` swaps the gated RMSNorm
  backward for the FlyDSL kernel (aiter#8741).
* ``lumen-default``: ``kda_aiter.kda_recurrence_layer_fwd`` with Lumen's defaults, which is what
  ``LUMEN_KDA_AITER=1`` runs for every KDA module.
* ``fused[...]``: ``kda_layer_fwd(backend="fused")`` (aiter#8739) with ``set_kda_pieces`` /
  ``set_kda_fusions`` settings.

* ``+conv=fly|tri``: aiter's split-q/k/v causal conv (aiter#8726) instead of FLA's three convs.

Per variant: eager fwd / fwd+bwd time, CUDA-graph fwd+bwd replay time where capture works (dense
shapes), the profiler's per-kernel GPU time of one fwd and one fwd+bwd, and the accuracy. One JSON
line per (shape, variant, mode) is appended to ``--out``; rows already in it are skipped, and a
variant that kills the process is recorded as an error and skipped.

    python benchmarks/bench_kimi_kda_block.py --shapes t1000,t2048,t8192,varlen8x2048 --out blk.jsonl
"""

import argparse
import collections
import contextlib
import functools
import json
import os
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

H, K, D, W, R = 96, 128, 7168, 4, 128
LOWER_BOUND = -5.0
EPS = 1e-5
SHAPES = {
    "t1000": (1000, 1),
    "t2048": (2048, 1),
    "t8192": (8192, 1),
    "varlen8x2048": (16384, 8),
}


def make_weights(seed=0):
    """K3 layout: bf16 GEMM weights; fp32 conv, A_log ([128] for 96 heads), dt_bias, norm weight."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype).cuda()

    hk = H * K
    return [
        rnd(hk, D, scale=D**-0.5),  # w_q
        rnd(hk, D, scale=D**-0.5),  # w_k
        rnd(hk, D, scale=D**-0.5),  # w_v
        rnd(hk, W, scale=0.5, dtype=torch.float32),  # conv_q
        rnd(hk, W, scale=0.5, dtype=torch.float32),  # conv_k
        rnd(hk, W, scale=0.5, dtype=torch.float32),  # conv_v
        rnd(R, D, scale=D**-0.5),  # f_a
        rnd(hk, R, scale=R**-0.5),  # f_b
        (torch.rand(128, generator=g) * 2.0 - 1.0).float().cuda(),  # A_log (padded)
        rnd(hk, scale=0.5, dtype=torch.float32),  # dt_bias
        rnd(H, D, scale=D**-0.5),  # w_beta
        rnd(hk, D, scale=D**-0.5),  # g_proj
        (1.0 + 0.1 * torch.randn(K, generator=g)).float().cuda(),  # norm_w
        rnd(D, hk, scale=hk**-0.5),  # w_o
    ]


WEIGHT_NAMES = ("w_q", "w_k", "w_v", "conv_q", "conv_k", "conv_v", "f_a", "f_b", "A_log", "dt_bias",
                "w_beta", "g_proj", "norm_w", "w_o")  # fmt: skip


# ----------------------------------------------------------------------------------------------
# FLA-style layer (torch GEMMs + FLA / aiter kernels, autograd)


class _GatedNormFlyBwd(torch.autograd.Function):
    """FLA ``rms_norm_gated`` forward, FlyDSL gated RMSNorm backward (aiter#8741)."""

    @staticmethod
    def forward(ctx, o, gp, w, eps):
        from fla.modules.fused_norm_gate import rms_norm_gated

        ctx.save_for_backward(o, gp, w)
        ctx.eps = eps
        return rms_norm_gated(o, gp, w, None, activation="sigmoid", eps=eps)

    @staticmethod
    def backward(ctx, dy):
        from aiter.ops.flydsl.gated_rmsnorm_bwd import gated_rmsnorm_bwd

        o, gp, w = ctx.saved_tensors
        do, dgp, dw = gated_rmsnorm_bwd(o, gp, w, dy.contiguous(), ctx.eps)
        return do.to(o.dtype), dgp.to(gp.dtype), dw.to(w.dtype), None


@functools.lru_cache(maxsize=None)
def _recurrence(name):
    if name == "fla":
        from fla.ops.kda import chunk_kda

        return chunk_kda
    from aiter.ops.kda import chunk_kda
    from aiter.ops.kda.recurrence import KdaKernels, _triton_bwd, _triton_fwd

    fwd, bwd = name.split("/")
    return functools.partial(chunk_kda, backend=KdaKernels(name, _triton_fwd(fwd), _triton_bwd(bwd)), chunk_size=64)


class _AiterConvQKV(torch.autograd.Function):
    """aiter split-q/k/v causal conv1d + SiLU: forward ``causal_conv1d_split_qkv_{flydsl,triton_tile}_fn``,
    backward ``causal_conv1d_split_qkv_bwd_{flydsl,triton}_fn`` (aiter#8726). The kernels read the
    conv weight in the activation dtype, so the fp32 weight is rounded to bf16."""

    @staticmethod
    def forward(ctx, a, w, qsl, impl):
        T, C = a.shape[1], a.shape[2]
        x = a.view(T, C).t()
        wb = w.detach().to(a.dtype).contiguous()
        hk = H * K
        if impl == "fly":
            from aiter.ops.flydsl.causal_conv1d_flydsl import causal_conv1d_split_qkv_flydsl_fn as fn

            x = x.contiguous()  # the FlyDSL forward assumes channel-major [C, T]
        else:
            from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
                causal_conv1d_split_qkv_triton_tile_fn as fn,
            )
        states = torch.zeros(qsl.numel() - 1, C, w.shape[1] - 1, dtype=a.dtype, device=a.device)
        q, k, v = fn(x, wb, None, states, qsl, hk, C - 2 * hk, activation="silu")
        ctx.save_for_backward(a, wb, qsl)
        ctx.impl, ctx.w_dtype = impl, w.dtype
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        a, wb, qsl = ctx.saved_tensors
        T, C = a.shape[1], a.shape[2]
        hk = H * K
        if ctx.impl == "fly":
            from aiter.ops.flydsl.causal_conv1d_bwd_flydsl import causal_conv1d_split_qkv_bwd_flydsl_fn as fn
        else:
            from aiter.ops.triton.gated_delta_net.causal_conv1d_bwd import causal_conv1d_split_qkv_bwd_triton_fn as fn
        dx, dw, _, _ = fn(dq.contiguous(), dk.contiguous(), dv.contiguous(), a.view(T, C).t(), wb, None, qsl, hk,
                          C - 2 * hk, activation="silu")  # fmt: skip
        return dx.t().reshape(1, T, C), dw.to(ctx.w_dtype), None, None


def fla_rocm_fix():
    """FLA ``chunk_kda_bwd_kernel_intra`` fails Triton's AMD pipeliner (``PassManager::run failed``,
    triton 3.6, gfx950) at num_stages 2-4; run its autotune configs unpipelined (num_stages=1)."""
    import fla.ops.kda.chunk_intra as ci

    kern = ci.chunk_kda_bwd_kernel_intra
    while not hasattr(kern, "configs") and hasattr(kern, "fn"):
        kern = kern.fn  # through @triton.heuristics to the autotuner
    for c in getattr(kern, "configs", []):
        c.num_stages = 1
    return f"chunk_kda_bwd_kernel_intra: {len(getattr(kern, 'configs', []))} configs at num_stages=1"


def fla_block(x, ws, cu, rec="fla", norm="fla", conv="fla"):
    from fla.modules.conv import causal_conv1d
    from fla.modules.fused_norm_gate import rms_norm_gated

    w_q, w_k, w_v, c_q, c_k, c_v, f_a, f_b, A_log, dt_bias, w_beta, g_proj, norm_w, w_o = ws
    B, T, _ = x.shape
    cu_l = None if cu is None else cu.long()

    def fla_conv(a, w):
        out = causal_conv1d(a, w, activation="silu", cu_seqlens=cu_l)
        return out[0] if isinstance(out, tuple) else out

    if conv == "fla":
        q = fla_conv(F.linear(x, w_q), c_q).view(B, T, H, K)
        k = fla_conv(F.linear(x, w_k), c_k).view(B, T, H, K)
        v = fla_conv(F.linear(x, w_v), c_v).view(B, T, H, K)
    else:
        a = torch.cat([F.linear(x, w_q), F.linear(x, w_k), F.linear(x, w_v)], -1)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=x.device) if cu is None else cu.int()
        q, k, v = _AiterConvQKV.apply(a, torch.cat([c_q, c_k, c_v]), qsl, conv)
        q, k, v = (t.view(B, T, H, K) for t in (q, k, v))
    g = F.linear(F.linear(x, f_a), f_b).view(B, T, H, K)
    beta = F.linear(x, w_beta).float().sigmoid()
    o, _ = _recurrence(rec)(
        q=q, k=k, v=v, g=g, beta=beta, A_log=A_log[:H], dt_bias=dt_bias, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, safe_gate=True,
        lower_bound=LOWER_BOUND, cu_seqlens=cu if rec != "fla" else cu_l,
    )  # fmt: skip
    gp = F.linear(x, g_proj).view(B, T, H, K)
    if norm == "fly":
        o = _GatedNormFlyBwd.apply(o, gp, norm_w, EPS)
    else:
        o = rms_norm_gated(o, gp, norm_w, None, activation="sigmoid", eps=EPS)
    return F.linear(o.reshape(B, T, H * K), w_o)


# ----------------------------------------------------------------------------------------------
# aiter fused layer


def fused_block(x, ws, cu):
    from aiter.ops import kda_fused_layer as L

    return L.kda_layer_fwd(x, L.KDALayerWeights.from_tensors(ws), H, 64, eps=EPS, backend="fused",
                           cu_seqlens=cu, lower_bound=LOWER_BOUND)  # fmt: skip


@contextlib.contextmanager
def fused_config(pieces, fusions, rms):
    from aiter.ops import kda_fused_layer as L

    L.set_kda_pieces(**pieces)
    L.set_kda_fusions(**fusions)
    if rms == "torch":
        L.register_gated_rmsnorm_bwd(L._TorchOps.gated_rmsnorm_bwd)
    try:
        yield
    finally:
        L.set_kda_pieces(**{k: None for k in pieces})
        L.set_kda_fusions(**{k: None for k in fusions})
        L.register_gated_rmsnorm_bwd(None)


def fused_variant(cf="flydsl", cb="flydsl", conv="flydsl", save="1", cat="0", epi="1", rms="fly"):
    name = f"fused[cf={cf},cb={cb},conv={conv},save={save},cat={cat},epi={epi},rms={rms}]"
    cfg = ({"chunk_fwd": cf, "chunk_bwd": cb, "conv_bwd": conv},
           {"save_fwd": save, "concat_proj": cat, "proj_epilogue": epi}, rms)  # fmt: skip
    return name, ("fused", cfg)


def variants():
    out = [("fla", ("fla", {})), ("lumen-default", ("lumen", {}))]
    for rec in ("triton/triton", "flydsl/triton", "triton/flydsl", "flydsl/flydsl"):
        out.append((f"fla+rec={rec}", ("fla", {"rec": rec})))
    for rec in ("triton/flydsl", "flydsl/flydsl"):
        out.append((f"fla+rec={rec}+norm=fly", ("fla", {"rec": rec, "norm": "fly"})))
        out.append((f"fla+rec={rec}+conv=fly", ("fla", {"rec": rec, "conv": "fly"})))
        out.append((f"fla+rec={rec}+conv=tri", ("fla", {"rec": rec, "conv": "tri"})))
    all_fly = {"rec": "flydsl/flydsl", "norm": "fly", "conv": "fly"}
    out.append(("fla+rec=flydsl/flydsl+norm=fly+conv=fly", ("fla", all_fly)))
    out.append(fused_variant(cf="triton", cb="triton", conv="triton", save="0"))
    out.append(fused_variant())
    for kw in ({"cf": "triton"}, {"cb": "triton"}, {"conv": "triton"}, {"save": "0"}, {"cat": "1"},
               {"epi": "0"}, {"rms": "torch"}):  # fmt: skip
        out.append(fused_variant(**kw))
    return out


@contextlib.contextmanager
def setup(kind, cfg):
    if kind == "fused":
        with fused_config(*cfg):
            yield fused_block
    elif kind == "lumen":
        from lumen.models.kimi.kda_aiter import kda_recurrence_layer_fwd

        yield lambda x, ws, cu: kda_recurrence_layer_fwd(x, dict(zip(WEIGHT_NAMES, ws)), H, EPS, LOWER_BOUND, cu)
    else:
        yield functools.partial(fla_block, **cfg)


# ----------------------------------------------------------------------------------------------
# measurement


def reference(x, ws, cu, dy):
    from aiter.ops import kda_fused_layer as L

    x32 = x.detach().float().requires_grad_(True)
    w32 = [w.detach().float().requires_grad_(True) for w in ws]
    y = L.kda_layer_fwd(x32, L.KDALayerWeights.from_tensors(w32), H, 64, eps=EPS, backend="torch",
                        cu_seqlens=cu, lower_bound=LOWER_BOUND)  # fmt: skip
    grads = torch.autograd.grad(y, [x32, *w32], dy.float())
    return [y.detach()] + [g.detach() for g in grads]


def rel_l2(outs, ref):
    names = ("y", "dx") + WEIGHT_NAMES
    res = {}
    for n, a, b in zip(names, outs, ref):
        if n == "A_log":
            a, b = a[:H], b[:H]
        res[n] = ((a.float() - b).norm() / b.norm().clamp_min(1e-30)).item()
    return res


def cuda_time(fn, iters, warmup, reps=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) * 1e3 / iters)
    return statistics.median(vals)


def kernel_times(fn):
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    d = collections.defaultdict(float)
    for ev in p.key_averages():
        t = getattr(ev, "device_time_total", 0) or getattr(ev, "cuda_time_total", 0)
        if t > 0:
            d[ev.key] += t
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


def graph_time(fwd_bwd, iters):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fwd_bwd()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fwd_bwd()
    return cuda_time(g.replay, iters, 3)


def _done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[(r["shape"], r["variant"], r["mode"])] = r
    return done


def _selected(name, spec):
    """``spec``: comma-separated substrings of variant names; ``=name`` matches exactly."""
    return not spec or any(name == s[1:] if s.startswith("=") else s in name for s in spec.split(","))


def _todo(args, done):
    want = [v for v in variants() if _selected(v[0], args.variants)]
    items = []
    for shape in args.shapes.split(","):
        modes = ["eager"] + ([] if args.no_graph or SHAPES[shape][1] > 1 else ["graph"])
        for mode in modes:
            items += [(shape, name, mode, kind, cfg) for name, (kind, cfg) in want if (shape, name, mode) not in done]
    return items


def _append(path, rec):
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith("kernels")}), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def worker(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    items = _todo(args, _done(args.out))
    if any(kind == "fla" for *_, kind, _ in items):
        print(f"FLA ROCm fix: {fla_rocm_fix()}", flush=True)
        from lumen.models.kimi.kda_reference import fla_backward_status

        print(f"FLA chunk_kda backward: {fla_backward_status()}", flush=True)
    cur, ref = None, None
    for shape, name, mode, kind, cfg in items:
        T, nseq = SHAPES[shape]
        if cur != shape:
            cur, ref = shape, None
            torch.manual_seed(0)
            x = torch.randn(1, T, D, device="cuda").bfloat16().requires_grad_(True)
            dy = torch.randn(1, T, D, device="cuda").bfloat16()
            ws = [w.requires_grad_(True) for w in make_weights()]
            cu = None if nseq == 1 else torch.arange(nseq + 1, dtype=torch.int32, device="cuda") * (T // nseq)
            ins = [x, *ws]
            torch.cuda.empty_cache()
        with open(args.out + ".pending", "w") as f:
            json.dump([shape, name, mode], f)
        rec = {"shape": shape, "variant": name, "mode": mode, "T": T, "nseq": nseq, "H": H}
        try:
            with setup(kind, cfg) as block:

                def fwd():
                    block(x, ws, cu)

                def fwd_bwd():
                    torch.autograd.grad(block(x, ws, cu), ins, dy)

                if mode == "graph":
                    rec["fwd_bwd_us"] = graph_time(fwd_bwd, args.iters)
                else:
                    if ref is None:
                        t0 = time.time()
                        ref = reference(x, ws, cu, dy)
                        print(f"[{shape}] fp32 reference {time.time() - t0:.1f}s", flush=True)
                    y = block(x, ws, cu)
                    grads = torch.autograd.grad(y, ins, dy)
                    rec["rel_l2"] = rel_l2([y.detach(), *grads], ref)
                    del y, grads
                    if kind == "fused":
                        from aiter.ops import kda_fused_layer as L

                        rec["pieces"] = {k: str(v) for k, v in L.LAST_PIECES.items()}
                    rec["fwd_us"] = cuda_time(fwd, args.iters, args.warmup)
                    rec["fwd_bwd_us"] = cuda_time(fwd_bwd, args.iters, args.warmup)
                    rec["bwd_us"] = rec["fwd_bwd_us"] - rec["fwd_us"]
                    if not args.no_profile:
                        rec["kernels_fwd"] = kernel_times(fwd)
                        rec["kernels"] = kernel_times(fwd_bwd)
                        rec["kernel_total_us"] = sum(rec["kernels"].values())
        except Exception as err:  # noqa: BLE001 - recorded per variant
            rec["error"] = f"{type(err).__name__}: {str(err)[:400]}"
            torch.cuda.synchronize()
        _append(args.out, rec)
        os.remove(args.out + ".pending")
        torch.cuda.empty_cache()
    return 0


KERNEL_GROUPS = (
    ("gemm", ("Cijk_", "hgemm", "gemm", "Gemm")),
    ("conv", ("causal_conv1d", "naive_conv", "conv1d")),
    ("recurrence", ("chunk_", "kda_fwd", "kda_bwd", "recompute_w_u", "l2norm", "solve_tril", "wy_fast")),
    ("gated_norm", ("layer_norm_gated", "gated_rmsnorm", "rms_norm")),
)


def kernel_group(name):
    for group, keys in KERNEL_GROUPS:
        if any(k in name for k in keys):
            return group
    return "other"


def group_times(kernels):
    out = collections.defaultdict(float)
    for name, t in kernels.items():
        out[kernel_group(name)] += t
    return out


def summarize(path, baseline):
    """Markdown tables from a results file: block times and accuracy, then per-group kernel time."""
    rows = _done(path)
    shapes = list(dict.fromkeys(s for s, _, _ in rows))
    names = list(dict.fromkeys(n for _, n, _ in rows))
    groups = [g for g, _ in KERNEL_GROUPS] + ["other"]
    for shape in shapes:
        base = rows.get((shape, baseline, "eager"))
        bg = rows.get((shape, baseline, "graph"), {})
        print(f"\n### {shape} (baseline {baseline})\n")
        cols = "variant | fwd us | bwd us | fwd+bwd us | vs base | graph fwd+bwd us | vs base"
        print(f"| {cols} | worst relL2 ratio (tensor) |")
        print("|---|---|---|---|---|---|---|---|")
        for n in names:
            r = rows.get((shape, n, "eager"))
            if r is None:
                continue
            if "error" in r:
                print(f"| {n} | error: {r['error'][:80]} | | | | | | |")
                continue
            g = rows.get((shape, n, "graph"), {})
            gt = g.get("fwd_bwd_us")
            sp = base["fwd_bwd_us"] / r["fwd_bwd_us"] if base and "fwd_bwd_us" in base else float("nan")
            gsp = bg["fwd_bwd_us"] / gt if gt and bg.get("fwd_bwd_us") else float("nan")
            worst = ("-", float("nan"))
            if base and "rel_l2" in base:
                worst = max(((t, r["rel_l2"][t] / base["rel_l2"][t]) for t in r["rel_l2"]), key=lambda kv: kv[1])
            gtxt = f"{gt:.0f}" if gt else (g.get("error", "-")[:40] if g else "-")
            print(f"| {n} | {r['fwd_us']:.0f} | {r['bwd_us']:.0f} | {r['fwd_bwd_us']:.0f} | {sp:.3f}x | {gtxt} | "
                  f"{gsp:.3f}x | {worst[1]:.3f} ({worst[0]}) |")  # fmt: skip
        print("\nkernel time per group, fwd / bwd (us, one call, torch profiler):\n")
        print("| variant | " + " | ".join(groups) + " | total |")
        print("|---" * (len(groups) + 2) + "|")
        for n in names:
            r = rows.get((shape, n, "eager"))
            if not r or "kernels" not in r:
                continue
            tot, fwd = group_times(r["kernels"]), group_times(r.get("kernels_fwd", {}))
            cells = [f"{fwd[g]:.0f} / {tot[g] - fwd[g]:.0f}" for g in groups]
            print(f"| {n} | " + " | ".join(cells) + f" | {sum(tot.values()):.0f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="t1000,t2048,t8192,varlen8x2048")
    ap.add_argument("--variants", default="", help="comma-separated substrings, '=name' for an exact name; empty = all")
    ap.add_argument("--out", default="kda_block.jsonl")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-graph", action="store_true", help="skip CUDA-graph timing (varlen is never graphed)")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--summarize", action="store_true", help="print markdown tables from --out and exit")
    ap.add_argument("--baseline", default="fla")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.summarize:
        return summarize(args.out, args.baseline) or 0
    if args.worker:
        return worker(args)
    # A crashing variant (e.g. a kernel that faults under graph capture) is recorded and skipped:
    # the worker runs in a child process that is relaunched until every row is in --out.
    stalls = 0
    while stalls < 3:
        left = len(_todo(args, _done(args.out)))
        if not left:
            return 0
        rc = subprocess.run([sys.executable, "-u", __file__, "--worker", *sys.argv[1:]]).returncode
        pending = args.out + ".pending"
        if os.path.exists(pending):
            shape, name, mode = json.load(open(pending))
            T, nseq = SHAPES[shape]
            _append(args.out, {"shape": shape, "variant": name, "mode": mode, "T": T, "nseq": nseq, "H": H,
                               "error": f"process died (rc={rc})"})  # fmt: skip
            os.remove(pending)
        stalls = stalls + 1 if len(_todo(args, _done(args.out))) == left else 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
