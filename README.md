# Ascend 910B4 Zero-Epoch Dual-Stream PDL vs Native-FFTS+ MIX (`RMSNorm + Linear`)

Hand-written **Ascend C** kernels (`KERNEL_TYPE_AIV_ONLY`, `KERNEL_TYPE_AIC_ONLY`, and `KERNEL_TYPE_MIX_AIC_1_2`) empirically comparing **Zero-Epoch Dual-Stream Programmatic Dependent Launch (PDL)** against **Single-Kernel `MIX_AIC_1_2` with native hardware `SyncAll<true>() + CrossCoreSetFlag<0x2, PIPE_MTE3>`** and **three stock `torch_npu` (`aclnn`) baselines** (`aclnnPair`, pre-allocated `aclnnOut`, and `FRACTAL_NZ` `aclnnNZ`) under `torch.npu.NPUGraph` (ACLGraph) on live **Huawei Ascend 910B4** (20 AIC + 40 AIV, CANN 9.2.1, PyTorch 2.9.0 / `torch_npu` 2.9.0).

Built to empirically test the open architectural questions in [vllm-project/vllm-ascend#27200](https://github.com/vllm-project/vllm-ascend/issues/27200).

---

## Key Hardware Findings (V6 — All Baselines Fair, Native HW `MIX` Sync)

1. **18 / 18 Clean Sweep on L2-Cold Multi-Layer LLM Decode (>320 MB Distinct Weight Ring) — Beating `aclnnPair`, Pre-Allocated `aclnnOut`, AND `FRACTAL_NZ` `aclnnNZ`:**
   - Using plain contiguous row-major FP16 `[N, K]` weights (zero NZ repacking), Zero-Epoch Dual-Stream PDL (`PDL_V6`) beats:
     - **`aclnnOut` (`torch.matmul(..., out=y)`) on 18 / 18 shapes** (`1.04×–1.10×`, **`-3.7%` to `-8.9%`**) — note `aclnnOut` and `aclnnPair` (`F.linear`) are within `±0.1 µs` inside `NPUGraph`, confirming output buffer allocation does not skew the baseline.
     - **`aclnnNZ` (`torch_npu.npu_format_cast(w, 29)`, `FRACTAL_NZ` weights) on 18 / 18 shapes** (`1.02×–1.09×`, **`-2.0%` to `-8.6%`**).
     - **Identical `Serial` (`OurAIV -> OurAIC`) on 18 / 18 shapes** (**`+1.7%` to `+10.3%`** pure PDL overlap gain, saving `0.88–5.89 µs`). Notably on `(64/128, 2560/4096/5120)`, `Serial` alone is *slower* than `aclnnOut`/`aclnnNZ`, and **pure PDL overlap alone** flips those shapes into clean wins.
2. **19 / 21 Wins vs `aclnnOut` (`18 / 21` vs `aclnnNZ`) on L2-Hot Single-Layer `NPUGraph` (Up to `1.19×`):**
   - Wins 19 / 21 shapes vs `aclnnOut` and 18 / 21 vs `aclnnNZ` (up to **`-16.2%`** at `(1, 4096)` and **`-14.7%`** vs `aclnnNZ` at `(64, 4096)`), transparently losing `(64, 2560)` and `(128, 2560)` (`-4.0%` vs `aclnnOut`) plus a `0.13 µs` margin vs `aclnnNZ` at `(8, 5120)` (`20.58` vs `20.71 µs`).
   - Gain attribution is separated explicitly below: at tiny L2-Hot shapes like `(1, 4096)` (`20.85 → 17.46 µs`), most of the gain comes from our 20-core fractal-aligned GEMM + lean `M=1` AIV (`Serial = 17.92 µs`), while pure PDL overlap contributes `+0.46 µs` (`+2.6%`); at `(1/4/8, 2560)`, `Serial` beats `PDL_V6` by `0.11–0.34 µs` (`-0.7%` to `-2.4%`) due to fork/join overhead. At `M ∈ {32, 64, 128}`, pure PDL overlap delivers **`+4.6%` to `+11.3%`** on top of `Serial`.
3. **Fair `MIX_AIC_1_2` Architecture Finding — Native HW `CrossCoreSetFlag<0x2>` Wins *In-Kernel*, Yet Dual-Stream PDL Wins *End-to-End* on All 39 / 39 Shapes:**
   - In V6, `MIX_V6` uses **zero GM flags and zero `gm_dcci`**: all 40 AIVs drain `PIPE_MTE3`, execute `AscendC::SyncAll<true>()`, and fire native hardware `AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(6)` into paired AIC `AscendC::CrossCoreWaitFlag(6)`.
   - Cycle-accurate 50 MHz timestamps prove `MIX_V6` achieves a **`0.28–0.30 µs`** hardware handoff and finishes **`0.70–3.48 µs` faster inside the kernel** than `PDL_V6` at `M = 64, 128` (e.g., `(128, 4096)`: `35.26 µs` vs `38.74 µs`).
   - **Yet end-to-end under `NPUGraph`, `PDL_V6` beats native `MIX_V6` on all 39 / 39 shapes by `2.38–5.37 µs`!** True heterogeneous empty-kernel micro-probes explain why:

| Empty Kernel / Launch Pattern (`NPUGraph` P50 / P95, `inner_iters=100`) | P50 (`µs`) | P95 (`µs`) | Architectural Takeaway |
|---|---:|---:|---|
| `empty_aiv(1)` (`KERNEL_TYPE_AIV_ONLY`) | `1.25` | `1.64` | Pure AIV scales down to 1 core at `M=1` |
| `empty_aic(20)` (`KERNEL_TYPE_AIC_ONLY`) | `2.54` | `2.65` | Pure AIC dispatch |
| `empty_aiv(40)` (`KERNEL_TYPE_AIV_ONLY`) | `4.64` | `4.73` | Full 40-AIV dispatch |
| `empty_serial(AIV1 -> AIC20)` | `3.08` | `3.22` | Serial pure-task floor (`M=1`) |
| **`empty_dual_stream(AIV1 \|\| AIC20)`** | **`3.82`** | **`3.96`** | **`+0.74 µs`** fork/join tax (`M=1`) |
| `empty_serial(AIV40 -> AIC20)` | `6.51` | `6.73` | Serial pure-task floor (`M>=40`) |
| **`empty_dual_stream(AIV40 \|\| AIC20)`** | **`6.75`** | **`6.82`** | **`+0.24 µs`** fork/join tax (`M>=40`) |
| `empty_mix(20)` (`KERNEL_TYPE_MIX_AIC_1_2`) | `9.17` | `9.29` | `+2.42–5.35 µs` FFTS+ MIX task tax vs dual-stream |
| `empty_mix(20) + SyncAll<false>()` | `11.69` | `11.82` | `+2.52 µs` full cross-type barrier |
| **`empty_mix(20) + SyncAll<true>() + CCFlag<0x2>`** | **`11.35`** | **`11.54`** | **`+4.60 µs` (`M>=40`) to `+7.53 µs` (`M=1`)** above true dual-stream! |

**Architectural Implication for Ascend 910B (`dav-c220`):**
- For a **single Producer-Consumer pair** (`RMSNorm -> Linear`), single-op `MIX_AIC_1_2` cannot amortize its `+4.60–7.53 µs` FFTS+ dispatch/teardown + barrier tax even with native `CrossCoreSetFlag<0x2>`; **Zero-Epoch Dual-Stream PDL** wins cleanly across all 39/39 shapes.
- Single-kernel `MIX_AIC_1_2` only wins when fusing **multi-stage / persistent super-kernels** (many AIV↔AIC handoffs inside one FFTS+ launch, e.g., FlashAttention / recurrent linear attention / whole-block fusion) where the `+4.6 µs` fixed FFTS+ launch cost is amortized across multiple sub-µs `CrossCoreSetFlag<0x2>` handoffs.

---

## Benchmarks (Ascend 910B4, CANN 9.2.1, FP16, `NPUGraph` P50 in `µs`)

Raw verbatim V6 log generated directly by `scripts/run_bench.py`: [`results/910b4_cann921_v6.log`](results/910b4_cann921_v6.log).

### Standalone `OurAIV_V6` vs `torch_npu.npu_rms_norm` (`K = 4096`)
*Disclosure: `torch_npu.npu_rms_norm` also writes FP32 `rstd` `[M, 1]` (`4–512 B`); `OurAIV_V6` writes `x_norm` only (inference path). At `M = 64, 128`, `OurAIV_V6` is currently `10.5%–16.2%` slower than `npu_rms_norm` (a known optimization opportunity), yet `PDL_V6` hides most of this latency behind AIC's `t = 0` weight prefetch.*

| `M` | `aclnnRMS` (`µs`) | `OurAIV_V6` (`µs`) | Delta |
|---:|---:|---:|---:|
| `1` | `4.61` | `3.94` | `+14.5%` |
| `8` | `4.68` | `4.26` | `+9.0%` |
| `16` | `5.41` | `5.17` | `+4.5%` |
| `32` | `7.44` | `7.46` | `-0.3%` |
| `64` | `8.14` | `9.46` | `-16.2%` |
| `128` | `9.36` | `10.34` | `-10.5%` |

### L2-Cold Multi-Layer Decode (>320 MB Distinct Weight Ring) — **18 / 18 Wins vs `aclnnOut` AND `aclnnNZ`**
| Shape `(M,N,K)` | `aclnnPair` | `aclnnOut` | `aclnnNZ` | `aclnnLin` | `OurAIC` | `Serial` | **`PDL_V6`** | `MIX_V6` | **`PDL/Ser`** | `MIX/Ser` | **`PDL/Out`** | **`PDL/NZ`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1,2560,4096)` | `36.93` | `36.79` | `36.10` | `33.31` | `32.69` | `35.18` | **`34.30`** | `38.40` | `+2.5%` | `-9.2%` | **`+6.8%`** | **`+5.0%`** |
| `(8,2560,4096)` | `36.62` | `36.67` | `35.51` | `33.36` | `33.05` | `36.03` | **`34.58`** | `38.65` | `+4.0%` | `-7.3%` | **`+5.7%`** | **`+2.6%`** |
| `(16,2560,4096)` | `37.09` | `37.09` | `36.74` | `33.16` | `33.71` | `37.10` | **`34.82`** | `38.94` | `+6.1%` | `-5.0%` | **`+6.1%`** | **`+5.2%`** |
| `(32,2560,4096)` | `39.82` | `39.81` | `39.65` | `34.31` | `34.56` | `40.07` | **`36.24`** | `39.99` | **`+9.5%`** | `+0.2%` | **`+8.9%`** | **`+8.6%`** |
| `(64,2560,4096)` | `39.74` | `39.74` | `38.64` | `33.30` | `34.34` | `41.74` | **`37.43`** | `40.35` | **`+10.3%`** | `+3.3%` | **`+5.8%`** | **`+3.1%`** |
| `(128,2560,4096)` | `42.25` | `42.17` | `40.69` | `34.73` | `36.51` | `44.28` | **`39.78`** | `42.30` | **`+10.2%`** | `+4.5%` | **`+5.7%`** | **`+2.2%`** |
| `(1,4096,4096)` | `54.58` | `54.70` | `53.17` | `51.56` | `50.76` | `53.34` | **`52.06`** | `56.63` | `+2.4%` | `-6.2%` | **`+4.8%`** | **`+2.1%`** |
| `(8,4096,4096)` | `54.70` | `54.64` | `53.35` | `51.57` | `51.37` | `54.53` | **`52.32`** | `56.81` | `+4.0%` | `-4.2%` | **`+4.2%`** | **`+1.9%`** |
| `(16,4096,4096)` | `55.70` | `55.84` | `54.90` | `52.42` | `51.70` | `55.22` | **`52.67`** | `57.46` | `+4.6%` | `-4.1%` | **`+5.7%`** | **`+4.1%`** |
| `(32,4096,4096)` | `58.68` | `58.73` | `57.95` | `53.64` | `52.96` | `58.85` | **`54.54`** | `58.62` | **`+7.3%`** | `+0.4%` | **`+7.1%`** | **`+5.9%`** |
| `(64,4096,4096)` | `60.80` | `60.87` | `59.56` | `54.31` | `54.03` | `61.43` | **`56.77`** | `59.80` | **`+7.6%`** | `+2.7%` | **`+6.7%`** | **`+4.7%`** |
| `(128,4096,4096)` | `63.72` | `63.72` | `62.05` | `56.85` | `57.27` | `65.90` | **`60.01`** | `63.25` | **`+8.9%`** | `+4.0%` | **`+5.8%`** | **`+3.3%`** |
| `(1,5120,4096)` | `65.93` | `65.82` | `64.38` | `62.21` | `61.53` | `64.16` | **`63.05`** | `67.73` | `+1.7%` | `-5.6%` | **`+4.2%`** | **`+2.1%`** |
| `(8,5120,4096)` | `65.80` | `65.62` | `64.45` | `62.19` | `61.95` | `65.10` | **`63.21`** | `67.87` | `+2.9%` | `-4.3%` | **`+3.7%`** | **`+1.9%`** |
| `(16,5120,4096)` | `66.61` | `66.58` | `65.75` | `62.47` | `62.35` | `66.01` | **`63.49`** | `68.08` | `+3.8%` | `-3.1%` | **`+4.6%`** | **`+3.4%`** |
| `(32,5120,4096)` | `69.17` | `69.12` | `68.37` | `63.74` | `62.96` | `68.79` | **`64.89`** | `69.00` | `+5.7%` | `-0.3%` | **`+6.1%`** | **`+5.1%`** |
| `(64,5120,4096)` | `69.65` | `69.80` | `67.88` | `63.16` | `63.94` | `71.21` | **`66.53`** | `69.74` | `+6.6%` | `+2.1%` | **`+4.7%`** | **`+2.0%`** |
| `(128,5120,4096)` | `72.42` | `72.56` | `71.10` | `65.18` | `65.19` | `72.90` | **`69.05`** | `72.92` | `+5.3%` | `-0.0%` | **`+4.8%`** | **`+2.9%`** |

### L2-Hot Single-Layer Showdown — **19 / 21 Wins vs `aclnnOut` (`18 / 21` vs `aclnnNZ`)** (Selected + Losses Shown)
| Shape `(M,N,K)` | `aclnnOut` | `aclnnNZ` | `aclnnLin` | `OurAIC` | `Serial` | **`PDL_V6`** | `MIX_V6` | **`PDL/Ser`** | **`Best/Out`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1,2560,4096)` | `16.11` | `16.06` | `13.17` | `12.09` | **`14.26`** | `14.59` | `19.56` | `-2.3%` | `Ser +11.5%` |
| `(32,2560,4096)` | `20.96` | `20.67` | `14.85` | `14.95` | `20.84` | **`18.49`** | `22.42` | **`+11.3%`** | **`PDL +11.8%`** |
| `(64,2560,4096)` | `21.95` | `21.74` | `15.45` | `16.60` | `24.34` | `22.84` | `25.22` | `+6.2%` | `PDL -4.0%` |
| `(128,2560,4096)` | `26.30` | `26.50` | `18.47` | `20.44` | `29.11` | `27.37` | `30.68` | `+6.0%` | `PDL -4.0%` |
| `(1,4096,4096)` | `20.85` | `20.72` | `17.97` | `15.74` | `17.92` | **`17.46`** | `22.37` | `+2.6%` | **`PDL +16.2%`** |
| `(32,4096,4096)` | `26.40` | `26.17` | `20.53` | `19.46` | `25.03` | **`23.24`** | `26.47` | `+7.1%` | **`PDL +12.0%`** |
| `(64,4096,4096)` | `31.55` | `31.84` | `25.19` | `21.63` | `29.37` | **`27.15`** | `29.94` | `+7.6%` | **`PDL +14.0%`** |
| `(128,4096,4096)` | `37.96` | `38.12` | `30.14` | `27.53` | `36.25` | **`33.42`** | `38.79` | `+7.8%` | **`PDL +12.0%`** |
| `(32,5120,4096)` | `28.34` | `28.29` | `22.66` | `21.48` | `27.27` | **`24.91`** | `28.30` | `+8.6%` | **`PDL +12.1%`** |
| `(64,5120,4096)` | `31.75` | `31.45` | `25.18` | `23.07` | `30.90` | **`28.19`** | `31.01` | `+8.8%` | **`PDL +11.2%`** |
| `(128,5120,4096)` | `39.05` | `39.74` | `31.19` | `27.70` | `36.42` | **`34.76`** | `38.77` | `+4.6%` | **`PDL +11.0%`** |

*(Full 21-row L2-Hot table in [`results/910b4_cann921_v6.log`](results/910b4_cann921_v6.log).)*

---

## Architecture & Ascend 910B (`dav-c220`) Microarchitecture Notes

- **Zero-Epoch Self-Clearing Cross-Core Sync ([`csrc/common_v6.h`](csrc/common_v6.h)):**
  - Active AIV cores `1..active-1` write `aiv_done[v*16] = 1` via MTE3 after `PipeBarrier<PIPE_MTE3>()`.
  - AIV core `0` polls `aiv_done` in a **single MTE2 `DataCopy` burst** (zero `gm_dcci` on AIV), clears `aiv_done` in one MTE3 `DataCopy`, and publishes all 20 per-AIC 64B cachelines (`flags[0..19] = 1`) in **one 1280B MTE3 `DataCopy`**.
  - Each AIC core `bid` issues 2–4 stages (`256–384 KB`) of async `Nd2Nz` weight prefetch (`W -> L1B`) at `t = 0`, polls its own `flags[bid*16]` with a **64-iter scalar backoff** (`~0.15 µs` cadence — preventing the 20-core `gm_dcci` L2 coherence-directory storm), and self-clears `flags[bid*16] = 0` + `gm_dcci` (including when `N < 320` leaves idle AIC cores).
- **Native Hardware `MIX_AIC_1_2` Sync (`MIX_V6`):**
  - Every AIV core executes `SetFlag/WaitFlag<MTE3_S>` (ensuring all `x_norm` MTE3 writes retire to L2 before scalar barrier) → `AscendC::SyncAll<true>()` → `AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(6)`.
  - Every AIC core issues `t = 0` `W -> L1B` prefetch, then waits on `AscendC::CrossCoreWaitFlag(6)` + `S_MTE2` fence (zero GM flag traffic, `0.28–0.30 µs` measured handoff).
- **High-Bandwidth Pipelined `AIC_ONLY` GEMM:**
  - **Fractal-aligned N-partitioning across 20 AIC cores**: for `N = 4096`, assigns `208` cols (13 fractals) to 16 cores and `192` cols (12 fractals) to 4 cores, eliminating fixed-`BN=128` 2-wave tail imbalance.
  - **Resident 1-shot `L1A`** for `M <= 16 && K <= 4096` (`128 KB`), with safe streaming L1A fallback for `K > 4096`.
  - **`BK_L0 = 128`** for `BN <= 128` (full 32 KB L0B bank), halving `Mmad`/`LoadData`/barrier counts.
  - **Single-tile `(BM=128, BN=256)`** for `(128, 5120)` (`L0C = 128 KB`).
- **`dav-c220` Hardware Constraints Verified Empirically:**
  - **L1 SRAM is 512 KB** (`0x80000`), enforced via compile-time `static_assert`.
  - **L0A / L0B (64 KB each) are physically dual-banked at 32 KB (`0x0` / `0x8000`)**; smaller ping-pong strides trigger hardware `L0A read/write conflict` under overlapped `LoadData` + `Mmad`.
  - **Cube `(m/16) * (n/16) < 10` erratum** requires `PipeBarrier<PIPE_M>()` before `SetFlag<HardEvent::M_MTE1>()`.
  - **Zero-argument `SyncAll<true>()`** only works inside FFTS+ `MIX` tasks, not `KERNEL_TYPE_AIV_ONLY`.

## Prototype Scope & Limitations

This repository is an empirical systems/microarchitecture prototype rather than a drop-in production library:
- **Dtype & layout**: FP16 inputs/weights/outputs only (`x: [M, K]`, `gamma: [K]`, `w: [N, K]` row-major contiguous), no BF16, bias, or W8A8/INT4 quantization yet.
- **Shape constraints**: `N % 16 == 0`, `K % 256 == 0` (`K <= 6144` uses double-buffered UB in `aiv_rmsnorm`; `K > 4096` safely falls back from resident L1A to streaming L1A; `N < 320` edge case verified at `N = 128`).
- **AIV headroom**: `OurAIV_V6` is inference-only (omits FP32 `rstd` output) and still trails `torch_npu.npu_rms_norm` at `M = 64, 128` (`-10.5%` to `-16.2%`).
- **Framework integration**: Standalone C++/`ctypes` harness under `NPUGraph`, not yet wired into `vllm-ascend`'s operator registry or multi-stream scheduler.

---

## Quick Reproduction

Requirements: Ascend 910B4 (or compatible `dav-c220` NPU), CANN 9.2.1 (`ascendc_library`), PyTorch + `torch_npu`.

```bash
git clone https://github.com/zabr1314/ascend-pdl-rmsnorm-linear.git
cd ascend-pdl-rmsnorm-linear
source /usr/local/Ascend/cann-9.2.1/set_env.sh
python3 scripts/run_bench.py --soc Ascend910B4
```

This builds `libv6_kernels.so`, runs all 10 hardware micro-probes, verifies 15 shapes (`M ∈ {1..128}`, plus `N = 128` and `K = 5120` edge cases, `max_abs <= 1.95e-3`, `0.00e+00` at `M = 1, 7`) + **50 mutated-input reused-address ACLGraph replays** for both `PDL_V6` and `MIX_V6`, prints 50 MHz cycle timelines, benchmarks standalone `OurAIV_V6` vs `npu_rms_norm`, and runs the full L2-Hot and L2-Cold showdowns against `aclnnPair`, `aclnnOut`, and `aclnnNZ`.

---

## Related Upstream Contributions & AI Systems Lab Ecosystem

*(All `vllm-ascend` PRs below are currently **Open** with `DCO` + `ci-basic` green awaiting maintainer E2E / rebase — see the live [30-Second Verifiable Proof Ledger](https://github.com/zabr1314) for all **32 compute-stack PRs across 19 flagship repos & 5 architectures: `1 MERGED`, `3 APPROVED`, `28 OPEN`**.)*

- **RFC `#27200`** (PDL overlap empirical findings): [Initial dual-stream prototype](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-7988662776) · [V6 PDL vs Native-FFTS+ MIX vs aclnnOut/NZ report](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-8018385987)
- **`vllm-project/vllm-ascend` Triton PRs** *(Open, 7/7 `DCO` + `ci-basic` green)*: [`#27983`](https://github.com/vllm-project/vllm-ascend/pull/27983) (`fused_recurrent_kda`, **1.77×–3.40×** 14/14) · [`#27982`](https://github.com/vllm-project/vllm-ascend/pull/27982) (`fused_qkvzba_split_reshape_cat`, up to **3.39×**, 2 small-shape regressions disclosed) · [`#27900`](https://github.com/vllm-project/vllm-ascend/pull/27900) (Softplus & UB overflow fix) · [`#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168) (`swiglu_quant`, **1.07×–1.88×** 22/22) · [`#28215`](https://github.com/vllm-project/vllm-ascend/pull/28215) · [`#28226`](https://github.com/vllm-project/vllm-ascend/pull/28226) · [`#28332`](https://github.com/vllm-project/vllm-ascend/pull/28332) *(4 PRs indexed in [RFC `#27461`](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8028798832))*
- **Full Multi-Chip Lab Repositories**:
  - **Parent Flagship (4 Live 910B4 Production Chains + Fail-Closed `20/20` Anti-Cheat Referee)**: [`KernelForge v0.8.0` (`ascend-kernel-forge`)](https://github.com/zabr1314/ascend-kernel-forge) ([GitCode Mirror](https://gitcode.com/gcw_jEmkCup3/ascend-kernel-forge))
  - **Domestic Mirror (GitCode, No-VPN)**: [gcw_jEmkCup3/ascend-pdl-rmsnorm-linear](https://gitcode.com/gcw_jEmkCup3/ascend-pdl-rmsnorm-linear)
  - **Sibling Projects**: [`openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) (MetaX C550 / ROCm / Ascend / CUDA) · [`DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon) (Post-Muon LLM Pretraining) · [`gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels) (NVIDIA GPU MODE Peak 16/32 #1)

## License

Apache-2.0
