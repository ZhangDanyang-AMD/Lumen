# Kimi-K3 / K3.1 KDA training on MI350X with aiter — 中文 / English

[中文](#中文) | [English](#english)

Details (FLA install, Megatron reference, MXFP8, weight caches, the full measurement tables) are in
[README.md](README.md). 更多细节（FLA 安装、Megatron 参考实现、MXFP8、权重缓存、完整测量表）见
[README.md](README.md)。

---

## 中文

### 概述

本目录把 Kimi-K3 / K3.1 的 KDA（Kimi Delta Attention）层接到 aiter 上，在 MI350X（gfx950）上训练。
`LUMEN_KDA_AITER=1` 时，每个 KDA 模块的 forward 被替换，默认走 `recurrence` 后端：层的计算与
remote code 相同（torch bf16 GEMM、FLA Triton 的 `causal_conv1d` + SiLU 和 `rms_norm_gated`），
只把递推换成 aiter 的 `aiter.ops.kda.chunk_kda`（ROCm/aiter#8755），前向用 Triton、反向用 FlyDSL
（ROCm/aiter#8740）。这是在不增加误差的前提下最快的 KDA block 组合。

| 文件 | 作用 |
|---|---|
| `kda_aiter.py` | `patch_kda_layers(model)`：替换 KDA 模块的 forward；`kda_recurrence_layer_fwd` 是默认后端的层实现 |
| `megatron_kda_backend.py` | 把 aiter 注册为 Megatron 的 `kda_backend`（aiter#8755），递推默认值与上面相同 |
| `kda_stack.py` | Tier-1 KDA-only 网络：Tiny-L13 的 9 个 KDA 层，真实宽度，随机初始化 |
| `tiny_l13.py` | Tiny-L13 / K3.1-Pro 的层映射和配置 |
| `kda_reference.py` | Megatron-LM#6872 KDA 参考实现 |
| `benchmarks/bench_kimi_kda_block.py` | KDA block 正向+反向：各子算子实现组合的耗时、逐 kernel 拆分和精度 |

### 1. KDA block 正向+反向的最优配置

测量：2026-12-02，单卡 MI350X，Kimi-K3 一个 KDA block（hidden 7168，96 头 × 128，conv 4，gate rank 128，
`gate_lower_bound=-5`，bf16），x 和 14 个权重都求梯度。torch 2.10.0，triton 3.6.0，flydsl 0.5.3，fla-core 0.5.2；
aiter 为下表各 PR head 的集成，Lumen 为本 PR head。

默认配置：

| 子算子 | 默认实现 | 测过的其他实现 |
|---|---|---|
| 投影 GEMM | torch bf16 | aiter 融合层 GEMM + FlyDSL epilogue（#8739/#8754） |
| short conv + SiLU | FLA Triton | aiter split-q/k/v conv（Triton / FlyDSL，#8726） |
| q/k L2 norm、decay gate | 融在递推 kernel 里 | aiter 融合层（FlyDSL l2norm） |
| 递推前向 | aiter Triton | FLA Triton、aiter FlyDSL（#8744） |
| 递推反向 | aiter FlyDSL（#8740） | FLA Triton、aiter Triton |
| gated RMSNorm | FLA Triton | FLA 前向 + FlyDSL 反向（#8741） |
| 层结构 | autograd | aiter 融合层（`save_fwd`、`concat_proj`、`proj_epilogue`） |

与全 Triton（FLA）对比（eager 为 3 轮 × 10 次的中位数；graph 为整个正向+反向录成一个 CUDA graph；
varlen 不能录 graph）。精度：y、dx 和 14 个权重梯度相对 fp32 参考的 relL2，取相对 FLA 的最差比值：

| Shape | FLA（全 Triton）us | 默认 us | 默认 vs FLA | 默认 graph us | FLA graph us | 最差 relL2 比值 |
|---|---|---|---|---|---|---|
| T1000 | 4656 | 4575 | -1.7% | 4595 | 4644 | 1.000 |
| T2048 | 8474 | 8304 | -2.0% | 8336 | 8480 | 1.001 |
| T8192 | 31260 | 30680 | -1.9% | 30762 | 31377 | 1.001 |
| varlen 8×2048 | 61290 | 60692 | -1.0% | - | - | 1.000 |

FLA 自己的 `chunk_kda` 反向在 ROCm 上编译失败（`PassManager::run failed`），基准里把它的
`chunk_kda_bwd_kernel_intra` 设为 `num_stages=1` 后可以运行，作为全 Triton 基线。T8192 下 GEMM 约占 18 ms / 30 ms，
递推 8.4 ms，conv 2.3 ms，gated norm 0.4 ms；只有递推上 aiter 的 kernel 既更快又不增加误差。

未采用的选项（相对默认的正向+反向变化，T1000 / T2048 / T8192 / varlen）：

| 选项 | 耗时变化 | 最差 relL2 比值 |
|---|---|---|
| 递推前向也用 FlyDSL（`LUMEN_KDA_AITER_RECURRENCE=flydsl`） | -4.7% / -4.9% / -4.9% / -4.9% | 1.06–1.11 |
| gated RMSNorm 反向用 FlyDSL（#8741） | +1.1% / +1.1% / +1.0% / +1.1% | 1.06 |
| aiter split-q/k/v conv（Triton） | +8.0% / +0.9% / -2.8% / -2.8%（单轮） | 1.13–1.22（kernel 按 bf16 读 conv 权重） |
| aiter 融合层最优设置（`save_fwd=1`，全 FlyDSL piece） | +53% / +49% / +47% / +53% | 0.91–0.95 |

环境变量：

| 变量 | 默认 | 取值 |
|---|---|---|
| `LUMEN_KDA_AITER` | `0` | `1`：替换 KDA 层 |
| `LUMEN_KDA_AITER_BACKEND` | `recurrence`（MXFP8 时为 `fused`） | `recurrence`、`fused`、`torch` |
| `LUMEN_KDA_AITER_RECURRENCE` | `flydsl-bwd`（Triton 前向 + FlyDSL 反向） | `flydsl-bwd`、`flydsl`（更快，误差 +6–11%）、`auto`、`triton` |
| `LUMEN_KDA_AITER_GEMM_PRECISION` | `bf16` | `mxfp8`（走 fused 后端） |
| `AITER_KDA_PIECES`、`AITER_KDA_FUSIONS` | aiter 默认 | 只对 fused 后端生效 |

### 2. 整网接入

1. 环境：gfx950；torch 2.10、triton 3.6、flydsl 0.5.3（已验证）；aiter 用包含 #8755 的分支（#8755 叠在 #8744 上，
   #8744 叠在 #8740 上）；`pip install --no-deps fla-core==0.5.2 && pip install einops`。
2. HF / remote-code 模型（`KimiDeltaAttention`）：`export LUMEN_KDA_AITER=1` 后调用 `LumenConfig.enable(model)`，
   或直接调用 `lumen.models.kimi.kda_aiter.patch_kda_layers(model)`。只替换 `linear_attn_config.kda_layers`
   里的层；KV cache 解码和带 padding 的 `attention_mask` 仍走原 forward；packed 序列在 attention kwargs 里传
   `cu_seqlens`。
3. Megatron-Core：`LUMEN_KDA_MEGATRON_BACKEND=aiter`（或调用 `install_kda_aiter_backend()`），配置里
   `kda_backend: aiter`，递推默认值与上面相同。
4. 回退：`LUMEN_KDA_AITER_RECURRENCE=triton`（只用 aiter Triton）、`LUMEN_KDA_AITER_BACKEND=fused`（aiter 融合层）、
   `LUMEN_KDA_AITER=0`（模块原 forward）。FlyDSL 反向不支持的形状会逐次回退到 Triton。
5. 自查：`python benchmarks/bench_kimi_kda_block.py --shapes t2048 --variants =fla,=lumen-default`；
   `pytest tests/models/test_kimi_kda_aiter.py` （其中的 `recurrence` 对齐用例）。

### 3. aiter PR 依赖

| aiter PR | 默认配置是否需要 |
|---|---|
| [#8755](https://github.com/ROCm/aiter/pull/8755) 递推 API（`aiter.ops.kda.chunk_kda`、`KdaKernels`、Megatron 适配） | **必需** |
| [#8740](https://github.com/ROCm/aiter/pull/8740) FlyDSL chunk 反向（也带着 Triton chunk 反向 `chunk_delta_attn_bwd`） | **必需** |
| [#8744](https://github.com/ROCm/aiter/pull/8744) FlyDSL chunk 前向 | **必需**（接口：`chunk_kimi_delta_attn(fwd_backend=)`，#8755 叠在它上面）；默认不运行它的 kernel |
| [#8739](https://github.com/ROCm/aiter/pull/8739) 融合层 | 可选（`LUMEN_KDA_AITER_BACKEND=fused`、MXFP8） |
| [#8741](https://github.com/ROCm/aiter/pull/8741) gated RMSNorm 反向 | 可选（未采用） |
| [#8726](https://github.com/ROCm/aiter/pull/8726) conv1d 反向 | 可选（fused 后端的 `conv_bwd`，未采用） |
| [#8754](https://github.com/ROCm/aiter/pull/8754) GEMM epilogue 调优 | 可选（只用于 fused 后端） |
| [#8757](https://github.com/ROCm/aiter/pull/8757) MXFP8 GEMM | 可选（fused 后端 + `gemm_precision="mxfp8"`） |

### 4. 各 PR 的性能贡献（消融）

在默认配置上把该 PR 对应的部分换回 Triton / FLA，正向+反向（eager）的变化，正值表示去掉后变慢。
默认相对 FLA 的总提升为 81 / 170 / 580 / 598 us。

| aiter PR | 去掉后 | T1000 | T2048 | T8192 | varlen 8×2048 |
|---|---|---|---|---|---|
| #8740 | 反向换回 aiter Triton | +115 us（+2.5%，占总提升 142%） | +197（+2.4%，116%） | +774（+2.5%，133%） | +2187（+3.6%，366%） |
| #8755（连同 aiter Triton 递推） | 整个递推换回 FLA `chunk_kda` | +81（+1.8%，100%） | +170（+2.0%，100%） | +580（+1.9%，100%） | +598（+1.0%，100%） |
| 其中 aiter Triton 相对 FLA Triton | — | -34（-42%） | -27（-16%） | -194（-33%） | -1589（-266%） |
| #8744 | — | 功能依赖，无独立性能贡献 | | | |
| #8739 / #8741 / #8726 / #8754 / #8757 | — | 默认不使用 | | | |

两部分相加等于总提升：FlyDSL 反向（#8740）的收益超过 100%，因为 aiter 的 Triton 反向本身比 FLA 的慢
（varlen 最明显）。

---

## English

### Overview

This directory runs the Kimi-K3 / K3.1 KDA (Kimi Delta Attention) layers on aiter for training on
MI350X (gfx950). With `LUMEN_KDA_AITER=1` every KDA module's forward is replaced; the default
`recurrence` backend computes the layer as the remote code does (torch bf16 GEMMs, FLA Triton
`causal_conv1d` + SiLU and `rms_norm_gated`) and swaps only the recurrence for aiter's
`aiter.ops.kda.chunk_kda` (ROCm/aiter#8755), with a Triton forward and a FlyDSL backward
(ROCm/aiter#8740). It is the fastest KDA block that does not add error.

| File | Purpose |
|---|---|
| `kda_aiter.py` | `patch_kda_layers(model)` replaces the KDA modules' forward; `kda_recurrence_layer_fwd` is the default backend's layer |
| `megatron_kda_backend.py` | Registers aiter as Megatron's `kda_backend` (aiter#8755) with the same recurrence default |
| `kda_stack.py` | Tier-1 KDA-only stack: the 9 Tiny-L13 KDA layers at real widths, random init |
| `tiny_l13.py` | Tiny-L13 / K3.1-Pro layer mapping and config |
| `kda_reference.py` | Megatron-LM#6872 KDA reference |
| `benchmarks/bench_kimi_kda_block.py` | KDA block fwd+bwd: time, per-kernel split and accuracy of each sub-op combination |

### 1. Best KDA block fwd+bwd configuration

Measured 2026-12-02 on one MI350X: one Kimi-K3 KDA block (hidden 7168, 96 heads x 128, conv 4, gate
rank 128, `gate_lower_bound=-5`, bf16), gradients for x and all 14 weights. torch 2.10.0, triton
3.6.0, flydsl 0.5.3, fla-core 0.5.2; aiter is an integration of the PR heads listed below, Lumen is
this PR's head.

Default:

| Sub-op | Default | Also measured |
|---|---|---|
| Projection GEMMs | torch bf16 | aiter fused-layer GEMMs with FlyDSL epilogues (#8739/#8754) |
| Short conv + SiLU | FLA Triton | aiter split-q/k/v conv (Triton / FlyDSL, #8726) |
| q/k L2 norm, decay gate | inside the recurrence kernel | aiter fused layer (FlyDSL l2norm) |
| Recurrence forward | aiter Triton | FLA Triton, aiter FlyDSL (#8744) |
| Recurrence backward | aiter FlyDSL (#8740) | FLA Triton, aiter Triton |
| Gated RMSNorm | FLA Triton | FLA forward + FlyDSL backward (#8741) |
| Layer structure | autograd | aiter fused layer (`save_fwd`, `concat_proj`, `proj_epilogue`) |

Against all-Triton FLA (eager: median of 3 rounds x 10 calls; graph: the whole fwd+bwd replayed as
one CUDA graph; varlen cannot be captured). Accuracy: relative L2 of y, dx and the 14 weight grads
vs an fp32 reference, worst ratio vs FLA:

| Shape | FLA (all Triton) us | Default us | Default vs FLA | Default graph us | FLA graph us | Worst relL2 ratio |
|---|---|---|---|---|---|---|
| T1000 | 4656 | 4575 | -1.7% | 4595 | 4644 | 1.000 |
| T2048 | 8474 | 8304 | -2.0% | 8336 | 8480 | 1.001 |
| T8192 | 31260 | 30680 | -1.9% | 30762 | 31377 | 1.001 |
| varlen 8x2048 | 61290 | 60692 | -1.0% | - | - | 1.000 |

FLA's own `chunk_kda` backward does not compile on ROCm (`PassManager::run failed`); the benchmark
runs its `chunk_kda_bwd_kernel_intra` at `num_stages=1`, which works and is the all-Triton baseline.
At T8192 the GEMMs take about 18 of 30 ms, the recurrence 8.4 ms, the conv 2.3 ms and the gated norm
0.4 ms; the recurrence is the only sub-op where an aiter kernel is both faster and as accurate.

Rejected options (fwd+bwd vs the default, T1000 / T2048 / T8192 / varlen):

| Option | Time | Worst relL2 ratio |
|---|---|---|
| FlyDSL recurrence forward too (`LUMEN_KDA_AITER_RECURRENCE=flydsl`) | -4.7% / -4.9% / -4.9% / -4.9% | 1.06-1.11 |
| FlyDSL gated RMSNorm backward (#8741) | +1.1% / +1.1% / +1.0% / +1.1% | 1.06 |
| aiter split-q/k/v conv (Triton) | +8.0% / +0.9% / -2.8% / -2.8% (one run) | 1.13-1.22 (the kernels read the conv weight in bf16) |
| aiter fused layer, best setting (`save_fwd=1`, all FlyDSL pieces) | +53% / +49% / +47% / +53% | 0.91-0.95 |

Environment variables:

| Variable | Default | Values |
|---|---|---|
| `LUMEN_KDA_AITER` | `0` | `1`: patch KDA layers |
| `LUMEN_KDA_AITER_BACKEND` | `recurrence` (`fused` under MXFP8) | `recurrence`, `fused`, `torch` |
| `LUMEN_KDA_AITER_RECURRENCE` | `flydsl-bwd` (Triton forward + FlyDSL backward) | `flydsl-bwd`, `flydsl` (faster, +6-11% error), `auto`, `triton` |
| `LUMEN_KDA_AITER_GEMM_PRECISION` | `bf16` | `mxfp8` (fused backend) |
| `AITER_KDA_PIECES`, `AITER_KDA_FUSIONS` | aiter defaults | fused backend only |

### 2. Whole-network integration

1. Environment: gfx950; torch 2.10, triton 3.6, flydsl 0.5.3 (verified); aiter from a branch with
   #8755 (stacked on #8744, stacked on #8740); `pip install --no-deps fla-core==0.5.2 && pip install einops`.
2. HF / remote-code models (`KimiDeltaAttention`): `export LUMEN_KDA_AITER=1` and call
   `LumenConfig.enable(model)`, or call `lumen.models.kimi.kda_aiter.patch_kda_layers(model)`. Only
   `linear_attn_config.kda_layers` are patched; KV-cache decoding and padded `attention_mask` keep the
   module forward; packed sequences pass `cu_seqlens` in the attention kwargs.
3. Megatron-Core: `LUMEN_KDA_MEGATRON_BACKEND=aiter` (or `install_kda_aiter_backend()`) with
   `kda_backend: aiter`; same recurrence default.
4. Fallback: `LUMEN_KDA_AITER_RECURRENCE=triton` (aiter Triton only), `LUMEN_KDA_AITER_BACKEND=fused`
   (aiter fused layer), `LUMEN_KDA_AITER=0` (the module's own forward). The FlyDSL backward falls back
   to Triton per call for shapes it does not cover.
5. Check: `python benchmarks/bench_kimi_kda_block.py --shapes t2048 --variants =fla,=lumen-default`;
   `pytest tests/models/test_kimi_kda_aiter.py` (the `recurrence` parity cases).

### 3. aiter PR dependencies

| aiter PR | Needed by the default |
|---|---|
| [#8755](https://github.com/ROCm/aiter/pull/8755) recurrence API (`aiter.ops.kda.chunk_kda`, `KdaKernels`, Megatron adapter) | **required** |
| [#8740](https://github.com/ROCm/aiter/pull/8740) FlyDSL chunk backward (also carries the Triton chunk backward `chunk_delta_attn_bwd`) | **required** |
| [#8744](https://github.com/ROCm/aiter/pull/8744) FlyDSL chunk forward | **required** as an interface (`chunk_kimi_delta_attn(fwd_backend=)`, #8755 is stacked on it); its kernels do not run by default |
| [#8739](https://github.com/ROCm/aiter/pull/8739) fused layer | optional (`LUMEN_KDA_AITER_BACKEND=fused`, MXFP8) |
| [#8741](https://github.com/ROCm/aiter/pull/8741) gated RMSNorm backward | optional (not adopted) |
| [#8726](https://github.com/ROCm/aiter/pull/8726) conv1d backward | optional (fused backend `conv_bwd`, not adopted) |
| [#8754](https://github.com/ROCm/aiter/pull/8754) GEMM epilogue tuning | optional (fused backend only) |
| [#8757](https://github.com/ROCm/aiter/pull/8757) MXFP8 GEMMs | optional (fused backend with `gemm_precision="mxfp8"`) |

### 4. Performance contribution per PR (ablation)

Each PR's part of the default switched back to Triton / FLA; fwd+bwd (eager) change, positive =
slower without it. The default's total gain over FLA is 81 / 170 / 580 / 598 us.

| aiter PR | Removed | T1000 | T2048 | T8192 | varlen 8x2048 |
|---|---|---|---|---|---|
| #8740 | backward back to aiter Triton | +115 us (+2.5%, 142% of the gain) | +197 (+2.4%, 116%) | +774 (+2.5%, 133%) | +2187 (+3.6%, 366%) |
| #8755 (with the aiter Triton recurrence) | whole recurrence back to FLA `chunk_kda` | +81 (+1.8%, 100%) | +170 (+2.0%, 100%) | +580 (+1.9%, 100%) | +598 (+1.0%, 100%) |
| of which aiter Triton vs FLA Triton | — | -34 (-42%) | -27 (-16%) | -194 (-33%) | -1589 (-266%) |
| #8744 | — | functional dependency, no performance contribution of its own | | | |
| #8739 / #8741 / #8726 / #8754 / #8757 | — | not used by the default | | | |

The parts add up to the total: the FlyDSL backward (#8740) contributes more than 100% because
aiter's Triton backward alone is slower than FLA's (most of all on varlen).
