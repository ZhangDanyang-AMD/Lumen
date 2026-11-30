# Kimi-K3 / K3.1 KDA training on MI350X with aiter — 中文 / English

[中文](#中文) | [English](#english)

Details (FLA install, Megatron reference, MXFP8, weight caches) are in [README.md](README.md).
更多细节（FLA 安装、Megatron 参考实现、MXFP8、权重缓存）见 [README.md](README.md)。

---

## 中文

### 概述

本目录把 Kimi-K3 / K3.1 的 KDA（Kimi Delta Attention）层接到 aiter 的融合 KDA 层
`aiter.ops.kda_fused_layer.kda_layer_fwd`（ROCm/aiter#8739）上，在 MI350X（gfx950）上训练。
KDA 层的 chunk 反向可以选 Triton 或 FlyDSL（ROCm/aiter#8740）实现。

| 文件 | 作用 |
|---|---|
| `kda_aiter.py` | `patch_kda_layers(model)`：把模型里每个 KDA 模块的 forward 换成 `kda_layer_fwd`，参数以 view 传入，不复制权重 |
| `kda_stack.py` | Tier-1 KDA-only 网络：Tiny-L13 的 9 个 KDA 层，真实宽度，随机初始化，不需要下载 checkpoint |
| `tiny_l13.py` | Tiny-L13 / K3.1-Pro 的层映射和配置 |
| `kda_reference.py` | Megatron-LM#6872 KDA 参考实现（FLA 或同精度 PyTorch 递推） |
| `megatron_kda_backend.py` | 把 aiter 注册为 Megatron 的 `kda_backend`（aiter#8755） |

### 依赖

| 组件 | 版本 / 分支 |
|---|---|
| GPU | MI350X / MI355X（gfx950） |
| aiter 融合层 | #8739 `cursor/kda-fused-layer-bwd-8350`；集成分支 `cursor/kda-integration-7cb7`（#8739 + #8744 + #8757） |
| FlyDSL chunk 反向 | #8740 `cursor/kimi-k3-kda-chunk-bwd-7e9c` |
| 已验证环境 | torch 2.10.0，triton 3.6.0，flydsl 0.5.3 |

### 使用

```bash
export LUMEN_KDA_AITER=1                        # KDA 层走 aiter；0 = 原始 forward
export LUMEN_KDA_AITER_BACKEND=fused            # fused（默认）或 torch
export AITER_KDA_PIECES=chunk_bwd=flydsl        # chunk 反向用 FlyDSL；不设则为 aiter 默认（Triton）
export AITER_KDA_FUSIONS=save_fwd=1             # 可选：前向保存中间量，反向不重算（以显存换时间）
```

`LumenConfig.enable(model)` 读取这些变量并替换 KDA 层；也可以直接调用
`kda_aiter.patch_kda_layers(model)`。KV / conv cache 解码和带 padding 的 `attention_mask`
仍走原始 forward。

### 测试与基准

```bash
pytest -s tests/models/test_kimi_kda_stack.py           # Tier-1 KDA-only 网络：loss、logits、全部梯度、loss 曲线
pytest tests/models/test_kimi_kda_aiter.py              # 单个 KDA 层对齐（设 LUMEN_KIMI_TINY_L13_PATH 用真实权重）
pytest -s tests/models/test_kimi_tiny_l13_whole_net.py  # 完整 13 层 Tiny-L13（需要 checkpoint）
python benchmarks/bench_kimi_tiny_l13_kda.py --tier kda-only --seq-len 2048
python benchmarks/diag_kimi_kda_stages.py --dtype bf16 --widths full --seq-len 512   # 定位 eager 与 aiter 的差异
```

chunk 反向算子本身的测试和基准在 aiter 仓库中：

```bash
python op_tests/test_kda_chunk_bwd.py                                  # 5e-2 精度测试
python -m op_tests.op_benchmarks.flydsl.bench_kda_chunk_bwd            # FlyDSL 与 Triton 计时
```

### 精度结果（FlyDSL chunk 反向 vs Triton）

在 Tier-1 KDA-only 网络上（9 层，hidden 7168，96×128 头，bf16，随机初始化），每层走融合层，
只切换 chunk 反向：

| 检查项 | seq 2048 | seq 8192 |
|---|---|---|
| loss、logits、9 个 block 输出 | 与 Triton 完全相同 | 与 Triton 完全相同 |
| 138 个参数梯度，相对 fp32 参考的误差比 FlyDSL/Triton，最差 | 1.024 | 1.029 |
| 20 步 AdamW loss 曲线，FlyDSL 与 Triton 最大差 | 3.2e-2 | 2.5e-2 |
| 同一曲线，Triton 与 eager 参考最大差（对照） | 3.5e-2 | 4.1e-2 |

算子级：最终梯度相对 fp32 参考的 L2 误差，FlyDSL 与 Triton 之比为 1.000；
逐阶段对齐测试（尺度换算 ULP ≤ 4 倍 Triton 自身配置噪声）全部通过。

### 性能结果（aiter #8740 `e39ddc19`，MI350X 单卡）

`triton/flydsl` 大于 1 表示 FlyDSL 更快。

| 层级 | B1 T1000 | B1 T2048 | B1 T8192 | B8 T2048 varlen |
|---|---|---|---|---|
| chunk 反向算子（含前向重算） | 1.12 | 1.16 | 1.18 | 1.23 |
| chunk 算子正向+反向（autograd） | 1.05 | 1.10 | 1.14 | 1.13 |

| 融合层（B1 T8192） | Triton chunk 反向 | FlyDSL chunk 反向 |
|---|---|---|
| 层反向，save_fwd=0 | 45956 us | 45294 us |
| 层正向+反向，save_fwd=1 | 47927 us | 45810 us |

chunk 反向约占层反向的 10%，所以层级收益为 1–2%（save_fwd=1 时正向+反向 4–5%）。
完整表格（各 kernel、各形状、与分开算子写法的对比）见 PR #38 描述。

### 已知问题

- save_fwd=0（默认）时，融合层反向比同样计算的分开算子写法慢约 30%：`kda_layer_bwd`
  会重算整层前向，并在 fp32 下做逐元素运算。save_fwd=1 时融合层正向+反向约快 3%。
- varlen（768 个 state）时 FlyDSL 的 dhu 仍比 Triton 慢（1068 vs 841 us），但整体反向更快。
- 当前容器里 aiter `test_chunk_delta_attn_bwd.py` 的 6 个 Gluon `flash` 测试因 Triton/Gluon
  版本不匹配失败（`'AMDMFMALayout' object has no attribute '_flatten_ir'`），与 FlyDSL 无关。

---

## English

### Overview

This directory routes the Kimi-K3 / K3.1 KDA (Kimi Delta Attention) layers through aiter's fused
KDA layer `aiter.ops.kda_fused_layer.kda_layer_fwd` (ROCm/aiter#8739) for training on MI350X
(gfx950). The layer's chunk backward can run on Triton or on FlyDSL (ROCm/aiter#8740).

| File | Purpose |
|---|---|
| `kda_aiter.py` | `patch_kda_layers(model)`: replaces every KDA module's forward with `kda_layer_fwd`; parameters are passed as views, no weight is copied |
| `kda_stack.py` | Tier-1 KDA-only stack: the 9 Tiny-L13 KDA layers at real widths, random init, no checkpoint download |
| `tiny_l13.py` | Tiny-L13 / K3.1-Pro layer mapping and config |
| `kda_reference.py` | Megatron-LM#6872 KDA reference (FLA, or a PyTorch recurrence at FLA precision) |
| `megatron_kda_backend.py` | Registers aiter as Megatron's `kda_backend` (aiter#8755) |

### Requirements

| Component | Version / branch |
|---|---|
| GPU | MI350X / MI355X (gfx950) |
| aiter fused layer | #8739 `cursor/kda-fused-layer-bwd-8350`; integration branch `cursor/kda-integration-7cb7` (#8739 + #8744 + #8757) |
| FlyDSL chunk backward | #8740 `cursor/kimi-k3-kda-chunk-bwd-7e9c` |
| Verified with | torch 2.10.0, triton 3.6.0, flydsl 0.5.3 |

### Usage

```bash
export LUMEN_KDA_AITER=1                        # KDA layers on aiter; 0 = original forward
export LUMEN_KDA_AITER_BACKEND=fused            # fused (default) or torch
export AITER_KDA_PIECES=chunk_bwd=flydsl        # FlyDSL chunk backward; unset = aiter default (Triton)
export AITER_KDA_FUSIONS=save_fwd=1             # optional: keep forward intermediates, skip the recompute (memory for time)
```

`LumenConfig.enable(model)` reads these variables and patches the KDA layers; calling
`kda_aiter.patch_kda_layers(model)` directly also works. KV / conv-cache decoding and padded
`attention_mask` calls keep the original forward.

### Tests and benchmarks

```bash
pytest -s tests/models/test_kimi_kda_stack.py           # tier-1 KDA-only stack: loss, logits, all grads, loss curve
pytest tests/models/test_kimi_kda_aiter.py              # one KDA layer (set LUMEN_KIMI_TINY_L13_PATH for real weights)
pytest -s tests/models/test_kimi_tiny_l13_whole_net.py  # full 13-layer Tiny-L13 (needs the checkpoint)
python benchmarks/bench_kimi_tiny_l13_kda.py --tier kda-only --seq-len 2048
python benchmarks/diag_kimi_kda_stages.py --dtype bf16 --widths full --seq-len 512   # localize an eager-vs-aiter mismatch
```

The chunk-backward operator's own test and benchmark live in aiter:

```bash
python op_tests/test_kda_chunk_bwd.py                                  # 5e-2 accuracy test
python -m op_tests.op_benchmarks.flydsl.bench_kda_chunk_bwd            # FlyDSL vs Triton timing
```

### Accuracy (FlyDSL chunk backward vs Triton)

Tier-1 KDA-only stack (9 layers, hidden 7168, 96x128 heads, bf16, random init), every layer on the
fused layer, only the chunk backward switched:

| Check | seq 2048 | seq 8192 |
|---|---|---|
| loss, logits, all 9 block outputs | identical to Triton | identical to Triton |
| 138 parameter grads, worst error ratio vs fp32 reference (FlyDSL / Triton) | 1.024 | 1.029 |
| 20-step AdamW loss curve, max FlyDSL vs Triton | 3.2e-2 | 2.5e-2 |
| same curve, max Triton vs eager reference (for scale) | 3.5e-2 | 4.1e-2 |

Operator level: final-gradient relative L2 vs an fp32 reference, FlyDSL / Triton = 1.000; the
per-stage alignment test (scaled ULP <= 4x Triton's own config noise) passes on all cases.

### Performance (aiter #8740 `e39ddc19`, one MI350X)

`triton/flydsl` > 1 means FlyDSL is faster.

| Level | B1 T1000 | B1 T2048 | B1 T8192 | B8 T2048 varlen |
|---|---|---|---|---|
| chunk backward operator (forward recompute included) | 1.12 | 1.16 | 1.18 | 1.23 |
| chunk operator fwd+bwd (autograd) | 1.05 | 1.10 | 1.14 | 1.13 |

| Fused layer (B1 T8192) | Triton chunk bwd | FlyDSL chunk bwd |
|---|---|---|
| layer backward, save_fwd=0 | 45956 us | 45294 us |
| layer fwd+bwd, save_fwd=1 | 47927 us | 45810 us |

The chunk backward is about 10% of the layer backward, so the layer gains 1-2% (4-5% of fwd+bwd
with save_fwd=1). Full tables (per kernel, per shape, fused layer vs separate ops) are in the
PR #38 description.

### Known issues

- With save_fwd=0 (the default) the fused layer's backward is about 30% slower than the same layer
  built from separate ops: `kda_layer_bwd` recomputes the whole layer forward and runs the
  elementwise work in fp32. With save_fwd=1 the fused layer's fwd+bwd is about 3% faster.
- On varlen (768 states) FlyDSL's dhu is still slower than Triton's (1068 vs 841 us); the whole
  backward is faster.
- In the current container, 6 Gluon `flash` tests of aiter's `test_chunk_delta_attn_bwd.py` fail on
  a Triton/Gluon version mismatch (`'AMDMFMALayout' object has no attribute '_flatten_ir'`),
  unrelated to FlyDSL.
