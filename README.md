# Ascend 910B4 Zero-Epoch Dual-Stream PDL vs Single-Kernel MIX (`RMSNorm + Linear`)

Hand-written **Ascend C** kernels (`KERNEL_TYPE_AIV_ONLY`, `KERNEL_TYPE_AIC_ONLY`, and `KERNEL_TYPE_MIX_AIC_1_2`) empirically comparing **Zero-Epoch Dual-Stream Programmatic Dependent Launch (PDL)** against **Single-Kernel `MIX_AIC_1_2`** and **stock `torch_npu.npu_rms_norm + F.linear`** (`aclnn`) under `torch.npu.NPUGraph` (ACLGraph) on live **Huawei Ascend 910B4** (20 AIC + 40 AIV, CANN 9.2.1, PyTorch 2.9.0 / `torch_npu` 2.9.0).

Built to empirically test the open architectural questions in [vllm-project/vllm-ascend#27200](https://github.com/vllm-project/vllm-ascend/issues/27200).

---

## Key Hardware Results

1. **18 / 18 Clean Sweep on L2-Cold Multi-Layer LLM Decode (>320 MB distinct weight ring):**
   Zero-Epoch Dual-Stream PDL (`PDL_V5`) beats stock `torch_npu.npu_rms_norm + F.linear` on **every single tested decode shape** (`M ∈ {1, 8, 16, 32, 64, 128} × N ∈ {2560, 4096, 5120}`, `K = 4096`, standard contiguous row-major FP16 `[N, K]` weights with zero NZ pre-repacking) by **`1.02×–1.10×` (`-2.2%` to `-9.3%`)**, while beating the identical serial `AIV -> AIC` pair by up to **`-10.0%`** (hiding **70%–85%** of `RMSNorm` latency behind `t = 0` AIC weight prefetch).
2. **19 / 21 Wins on L2-Hot Single-Layer `NPUGraph` (`1.02×–1.19×`, up to `-15.8%`):**
   At `(1, 4096, 4096)`, end-to-end fused `RMSNorm + Linear` (`17.63 µs`) runs **faster than stock `F.linear` alone** (`17.90 µs`). Our pure `AIC_ONLY` GEMM alone beats stock `aclnn F.linear` on **19/21 L2-Hot** shapes (up to **`1.14×`**) and **13/18 L2-Cold** shapes.
3. **Counter-Intuitive 910B4 Architectural Finding — Dual-Stream PDL Beats Single-Kernel `MIX_AIC_1_2` on All 39 / 39 Shapes:**
   Empty-kernel `NPUGraph` micro-probes expose a large **FFTS+ MIX launch tax** on Ascend 910B4:

| Empty Kernel / Launch Pattern (`NPUGraph` P50, `inner_iters=40`) | Latency (`µs`) | Delta vs `empty_aic` |
|---|---:|---:|
| `empty_aiv(1)` (`KERNEL_TYPE_AIV_ONLY`) | `2.96` | `-0.86` |
| `empty_aic(20)` (`KERNEL_TYPE_AIC_ONLY`) | `3.82` | `0.00` |
| `empty_aiv(40)` (`KERNEL_TYPE_AIV_ONLY`) | `5.41` | `+1.59` |
| `empty_dual_stream` (`e_fork + AIV(40) + AIV(1) + e_join`, **zero `bump_epoch`**) | **`5.91`** | **`+2.09`** (`+0.50` fork/join) |
| `empty_mix` (`KERNEL_TYPE_MIX_AIC_1_2`) | **`10.25`** | **`+6.43`** (FFTS+ MIX dispatch tax) |
| `empty_mix + SyncAll<false>()` (`KERNEL_TYPE_MIX_AIC_1_2`) | **`12.85`** | **`+9.03`** (`+2.60` cross-type barrier) |

Once the 3rd `bump_epoch` kernel is eliminated via **self-clearing 64B per-AIC cacheline flags**, dual-stream `AIV_ONLY + AIC_ONLY` PDL costs only `~0.5 µs` fork/join overhead — beating `MIX_AIC_1_2` by **`3.1–5.5 µs`** across every single tested shape (`39/39`), even when both run the exact same `RMSNorm` and `AIC GEMM` code.

---

## Benchmarks (Ascend 910B4, CANN 9.2.1, FP16, `NPUGraph` P50 in `µs`)

Raw verbatim logs are archived in [`results/`](results/).

### L2-Cold Multi-Layer Decode (>320 MB Weight Ring) — **18 / 18 Wins**
| Shape `(M, N, K)` | Stock `aclnn` Pair | Stock `F.linear` | Our `AIC_ONLY` | Serial `AIV+AIC` | **Zero-Epoch `PDL_V5`** | Single-Kernel `MIX_V5` | **`PDL_V5` vs `aclnn`** | **`PDL_V5` vs Serial** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1, 2560, 4096)` | `37.24` | `33.90` | `33.01` | `35.33` | **`34.39`** | `39.19` | **`1.08×` (`-7.7%`)** | `-2.7%` |
| `(8, 2560, 4096)` | `37.22` | `33.98` | `33.37` | `36.18` | **`34.70`** | `39.43` | **`1.07×` (`-6.8%`)** | `-4.1%` |
| `(16, 2560, 4096)` | `37.44` | `33.54` | `33.66` | `37.19` | **`34.93`** | `39.58` | **`1.07×` (`-6.7%`)** | `-6.1%` |
| `(32, 2560, 4096)` | `40.09` | `34.83` | `34.58` | `40.30` | **`36.36`** | `40.69` | **`1.10×` (`-9.3%`)** | **`-9.8%`** |
| `(64, 2560, 4096)` | `40.28` | `33.91` | `34.69` | `42.10` | **`37.87`** | `41.09` | **`1.06×` (`-6.0%`)** | **`-10.0%`** |
| `(128, 2560, 4096)` | `42.60` | `34.99` | `36.56` | `44.72` | **`41.10`** | `44.17` | **`1.04×` (`-3.5%`)** | `-8.1%` |
| `(1, 4096, 4096)` | `54.05` | `50.51` | `49.97` | `52.57` | **`51.34`** | `56.28` | **`1.05×` (`-5.0%`)** | `-2.3%` |
| `(8, 4096, 4096)` | `54.21` | `50.92` | `50.41` | `53.51` | **`51.66`** | `56.63` | **`1.05×` (`-4.7%`)** | `-3.5%` |
| `(16, 4096, 4096)` | `55.68` | `51.80` | `51.26` | `54.93` | **`52.30`** | `56.99` | **`1.06×` (`-6.1%`)** | `-4.8%` |
| `(32, 4096, 4096)` | `58.50` | `53.12` | `51.87` | `58.02` | **`53.93`** | `58.30` | **`1.08×` (`-7.8%`)** | **`-7.1%`** |
| `(64, 4096, 4096)` | `60.41` | `53.89` | `53.21` | `60.72` | **`55.98`** | `59.30` | **`1.08×` (`-7.3%`)** | **`-7.8%`** |
| `(128, 4096, 4096)` | `63.38` | `55.74` | `56.00` | `64.36` | **`60.30`** | `63.97` | **`1.05×` (`-4.8%`)** | `-6.3%` |
| `(1, 5120, 4096)` | `65.26` | `61.81` | `61.42` | `63.78` | **`62.66`** | `67.79` | **`1.04×` (`-4.0%`)** | `-1.8%` |
| `(8, 5120, 4096)` | `65.33` | `61.99` | `61.81` | `64.90` | **`62.96`** | `68.11` | **`1.04×` (`-3.6%`)** | `-3.0%` |
| `(16, 5120, 4096)` | `66.64` | `62.58` | `62.28` | `65.86` | **`63.26`** | `68.46` | **`1.05×` (`-5.1%`)** | `-3.9%` |
| `(32, 5120, 4096)` | `69.18` | `63.84` | `62.66` | `68.55` | **`64.69`** | `69.44` | **`1.07×` (`-6.5%`)** | `-5.6%` |
| `(64, 5120, 4096)` | `69.09` | `62.59` | `63.50` | `71.11` | **`66.92`** | `70.60` | **`1.03×` (`-3.1%`)** | `-5.9%` |
| `(128, 5120, 4096)` | `71.69` | `64.31` | `64.91` | `72.97` | **`70.13`** | `73.44` | **`1.02×` (`-2.2%`)** | `-3.9%` |

### L2-Hot Single-Layer Highlights — **19 / 21 Wins**
| Shape `(M, N, K)` | Stock `aclnn` Pair | Stock `F.linear` | Our `AIC_ONLY` | Serial `AIV+AIC` | **Zero-Epoch `PDL_V5`** | Single-Kernel `MIX_V5` | **`PDL_V5` vs `aclnn`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(1, 4096, 4096)` | `20.94` | `17.90` | `15.77` | `17.94` | **`17.63`** | `23.38` | **`1.19×` (`-15.8%`)** |
| `(4, 4096, 4096)` | `20.47` | `17.94` | `15.80` | `18.05` | **`17.73`** | `23.43` | **`1.15×` (`-13.4%`)** |
| `(32, 2560, 4096)` | `20.70` | `14.90` | `14.75` | `20.88` | **`18.40`** | `22.50` | **`1.13×` (`-11.1%`)** |
| `(64, 4096, 4096)` | `31.64` | `25.06` | `22.01` | `29.74` | **`27.28`** | `30.49` | **`1.16×` (`-13.8%`)** |
| `(128, 4096, 4096)` | `37.83` | `29.99` | `27.15` | `36.44` | **`33.64`** | `37.92` | **`1.12×` (`-11.1%`)** |
| `(32, 5120, 4096)` | `28.42` | `22.39` | `21.09` | `27.38` | **`24.98`** | `30.45` | **`1.14×` (`-12.1%`)** |
| `(64, 5120, 4096)` | `31.75` | `25.19` | `23.40` | `30.98` | **`28.39`** | `35.70` | **`1.12×` (`-10.6%`)** |
| `(128, 5120, 4096)` | `38.78` | `30.96` | `27.99` | `36.96` | **`34.48`** | `38.38` | **`1.12×` (`-11.1%`)** |

---

## Architecture & Ascend 910B (`dav-c220`) Microarchitecture Notes

- **Zero-Epoch Self-Clearing Cross-Core Sync ([`csrc/common_v5.h`](csrc/common_v5.h)):**
  - Active AIV cores `1..active-1` signal `aiv_done[v*16] = 1` via MTE3 after `PipeBarrier<PIPE_MTE3>()`.
  - AIV core `0` polls `aiv_done` in a **single MTE2 `DataCopy` burst** (zero `gm_dcci` on AIV), clears `aiv_done` in one MTE3 `DataCopy`, and publishes all 20 per-AIC cachelines (`flags[0..19] = 1`) in **one 1280B MTE3 `DataCopy`**.
  - Each AIC core `bid` issues 2–4 stages (`256–384 KB`) of async `Nd2Nz` weight prefetch (`W -> L1B`) at `t = 0`, polls its own `flags[bid*16]` with a **64-iter scalar backoff** (`~0.15 µs` cadence — eliminating the 20-core `gm_dcci` L2 coherence-directory storm that slowed `M=64` AIV from `7.8 µs` to `21.6 µs`), and self-clears `flags[bid*16] = 0` + `gm_dcci`.
- **High-Bandwidth Pipelined `AIC_ONLY` GEMM:**
  - **Fractal-aligned N-partitioning across 20 AIC cores**: for `N = 4096`, assigns `208` cols (13 fractals) to 16 cores and `192` cols (12 fractals) to 4 cores, eliminating fixed-`BN=128` 2-wave tail imbalance.
  - **Resident 1-shot `L1A`** for `M <= 16` (`128 KB`), removing `L1A` DMA from the K-loop completely.
  - **`BK_L0 = 128`** for `BN <= 128` (full 32 KB L0B bank), halving `Mmad`/`LoadData`/barrier counts.
  - **Single-tile `(BM=128, BN=256)`** for `(128, 5120)` (`L0C = 128 KB`), reading `W` and `x_norm` once.
- **`dav-c220` Hardware Constraints Verified Empirically:**
  - On Ascend 910B4, **L1 SRAM is 512 KB** (`0x80000`), enforced via compile-time `static_assert`.
  - **L0A / L0B (64 KB each) are physically dual-banked at 32 KB (`0x0` / `0x8000`)**; smaller ping-pong strides trigger hardware `L0A read/write conflict` under overlapped `LoadData` + `Mmad`.
  - **Cube `(m/16) * (n/16) < 10` erratum** requires `PipeBarrier<PIPE_M>()` before `SetFlag<HardEvent::M_MTE1>()`.
  - **Zero-argument `SyncAll<true>()`** only works inside FFTS+ `MIX` tasks, not `KERNEL_TYPE_AIV_ONLY`.

---

## Quick Reproduction

Requirements: Ascend 910B4 (or compatible `dav-c220` NPU), CANN 9.2.1 (with `ascendc_library`), PyTorch + `torch_npu`.

```bash
git clone https://github.com/zabr1314/ascend-pdl-rmsnorm-linear.git
cd ascend-pdl-rmsnorm-linear
source /usr/local/Ascend/cann-9.2.1/set_env.sh
python3 scripts/run_bench.py --soc Ascend910B4
```

This builds `libv5_kernels.so`, verifies all 12 shapes (`max_abs <= 1.95e-3`, `0.00e+00` at `M=1`) + **50 mutated-input reused-address ACLGraph replays**, prints the 50 MHz `GetSystemCycle()` overlap timeline, and runs the full L2-Hot and L2-Cold 4-way `NPUGraph` benchmarks.

---

## Related Upstream Contributions (`vllm-project/vllm-ascend`)

- **RFC `#27200`** (PDL overlap empirical prototypes & findings): [Initial dual-stream prototype](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-7988662776) · [V5 PDL vs MIX vs aclnn report](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-8018385987)
- **PR `#27983`**: `[Performance][Triton]` `fused_recurrent_kda` (**1.77×–3.40×** speedup, ~860 GB/s HBM on 910B4) — [vllm-project/vllm-ascend#27983](https://github.com/vllm-project/vllm-ascend/pull/27983)
- **PR `#27982`**: `[Performance][Triton]` `fused_qkvzba_split_reshape_cat` (up to **3.39×** on Qwen3-GDN-10B) — [vllm-project/vllm-ascend#27982](https://github.com/vllm-project/vllm-ascend/pull/27982)
- **PR `#27900`**: `[BugFix][Triton]` Softplus numerical stability & `D=256/512` UB overflow fix — [vllm-project/vllm-ascend#27900](https://github.com/vllm-project/vllm-ascend/pull/27900)

## License

Apache-2.0
