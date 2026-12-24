#!/usr/bin/env python3
"""Reproducible 4-Way Ascend C Benchmark on Ascend 910B4 (CANN 9.2.1, PyTorch/torch_npu):

  1. Stock aclnn Pair: torch_npu.npu_rms_norm + F.linear (standard contiguous FP16 [N, K] weights)
  2. Serial Pure AIV_ONLY + Pure AIC_ONLY (single-stream ACLGraph)
  3. Zero-Epoch Dual-Stream PDL (AIV_ONLY + AIC_ONLY, self-clearing 64B per-AIC flags, zero bump_epoch)
  4. Single-Kernel MIX_AIC_1_2 (same RMSNorm + AIC GEMM fused into one FFTS+ MIX task)

Usage:
  source /usr/local/Ascend/cann-9.2.1/set_env.sh
  python3 scripts/run_bench.py [--soc Ascend910B4]
"""
import argparse
import ctypes
import math
import os
import pathlib
import shutil
import subprocess

import torch
import torch.nn.functional as F
import torch_npu


def build_library(repo_root: pathlib.Path, soc_version: str) -> pathlib.Path:
    csrc_dir = repo_root / "csrc"
    stage_dir = repo_root / "build_v5"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    # Copy sources into stage_dir with resolved absolute include path so ascendc_library's
    # generated auto_gen/*.cpp files find common_v5.h regardless of CANN CMake subproject cwd.
    common_dst = stage_dir / "common_v5.h"
    shutil.copy2(csrc_dir / "common_v5.h", common_dst)

    cmake_txt = (csrc_dir / "CMakeLists.txt").read_text().replace("Ascend910B4", soc_version)
    (stage_dir / "CMakeLists.txt").write_text(cmake_txt)

    for cpp in ("aiv_rmsnorm_v5.cpp", "aic_linear_v5.cpp", "mix_v5_kernel.cpp"):
        txt = (csrc_dir / cpp).read_text().replace('#include "common_v5.h"', f'#include "{common_dst}"')
        (stage_dir / cpp).write_text(txt)

    build_dir = stage_dir / "build"
    env = os.environ.copy()
    if "ASCEND_HOME_PATH" not in env:
        env["ASCEND_HOME_PATH"] = "/usr/local/Ascend/cann-9.2.1"

    print(f"=== 1. Building libv5_kernels.so for {soc_version} (ASCEND_HOME_PATH={env['ASCEND_HOME_PATH']}) ===", flush=True)
    subprocess.run(
        ["cmake", "-S", str(stage_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DSOC_VERSION={soc_version}"],
        check=True,
        env=env,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j4"], check=True, env=env)
    so_path = next(build_dir.rglob("libv5_kernels.so"))
    print(f"Built OK: {so_path}", flush=True)
    return so_path


def ref_rmsnorm_linear(x, gamma, w, eps=1e-6):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * inv_rms * gamma.float()).to(torch.float16)
    return F.linear(xn, w)


def bench_graph(fn, stream, inner_iters=40, warmup=5, trials=30):
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        fn()
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.stream(stream), torch.npu.graph(g, stream=stream):
        for _ in range(inner_iters):
            fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    vals = []
    for _ in range(trials):
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0 / inner_iters)
    vals.sort()
    return vals[len(vals) // 2], vals[int(len(vals) * 0.95)]


def main():
    parser = argparse.ArgumentParser(description="Ascend 910B4 Zero-Epoch Dual-Stream PDL vs MIX vs aclnn Benchmark")
    parser.add_argument("--soc", default="Ascend910B4", help="Ascend SoC version (default: Ascend910B4)")
    parser.add_argument("--skip-cold", action="store_true", help="Skip L2-cold (>320 MB) multi-layer benchmark")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    so_path = build_library(repo_root, args.soc)

    lib = ctypes.CDLL(str(so_path))
    lib.launch_aiv_v5.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_aic_v5.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_mix_v5.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32,
    ]

    s_main = torch.npu.Stream()
    s_aux = torch.npu.Stream()
    e_fork = torch.npu.Event()
    e_join = torch.npu.Event()

    def run_serial(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        aiv_b = min(40, M)
        with torch.npu.stream(s_main):
            lib.launch_aiv_v5(aiv_b, s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), xnorm.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 1e-6, 0, rec)
            lib.launch_aic_v5(20, s_main.npu_stream, xnorm.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, rec)

    def run_pdl(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        aiv_b = min(40, M)
        with torch.npu.stream(s_main):
            e_fork.record(s_main)
            lib.launch_aiv_v5(aiv_b, s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), xnorm.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 1e-6, 1, rec)
        with torch.npu.stream(s_aux):
            s_aux.wait_event(e_fork)
            lib.launch_aic_v5(20, s_aux.npu_stream, xnorm.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 1, rec)
            e_join.record(s_aux)
        with torch.npu.stream(s_main):
            s_main.wait_event(e_join)

    def run_mix(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        with torch.npu.stream(s_main):
            lib.launch_mix_v5(20, s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), w.data_ptr(), xnorm.data_ptr(), y.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 1e-6, rec)

    print("\n=== 2. Correctness + 50 Mutated-Input ACLGraph Replays (ALL 3 Modes) ===", flush=True)
    for M, N, K in [
        (1, 2560, 4096), (7, 2560, 4096), (16, 2560, 4096), (32, 2560, 4096), (64, 2560, 4096), (128, 2560, 4096),
        (16, 4096, 4096), (64, 4096, 4096), (128, 4096, 4096),
        (16, 5120, 4096), (64, 5120, 4096), (128, 5120, 4096),
    ]:
        x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
        gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
        w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
        xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
        y = torch.empty(M, N, dtype=torch.float16, device="npu")
        flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
        aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
        err = torch.zeros(16, dtype=torch.int32, device="npu")
        ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
        torch.npu.synchronize()

        y_ref = ref_rmsnorm_linear(x, gamma, w)
        errs = {}
        for name, fn in [("Serial", run_serial), ("PDL", run_pdl), ("MIX_V5", run_mix)]:
            flags.zero_()
            aiv_done.zero_()
            err.zero_()
            torch.npu.synchronize()
            fn(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
            torch.npu.synchronize()
            assert err[0].item() == 0, f"{name} TIMEOUT M={M} N={N} err={err[0].item()}"
            assert flags[::16].sum().item() == 0 and aiv_done[::16].sum().item() == 0, f"{name} stale flags!"
            d = (y_ref.float() - y.float()).abs().max().item()
            assert d < 2e-2, f"{name} MISMATCH M={M} N={N}: {d}"
            errs[name] = d

        extra = ""
        if M == 64 and N == 4096:
            for name, fn in [("PDL", run_pdl), ("MIX_V5", run_mix)]:
                flags.zero_()
                aiv_done.zero_()
                err.zero_()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.stream(s_main), torch.npu.graph(g, stream=s_main):
                    fn(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
                torch.npu.synchronize()
                max_re = 0.0
                for rep in range(50):
                    x.normal_(0.0, 0.5)
                    torch.npu.synchronize()
                    g.replay()
                    torch.npu.synchronize()
                    assert err[0].item() == 0, f"{name} replay {rep} timeout!"
                    if rep in (0, 24, 49):
                        max_re = max(max_re, (ref_rmsnorm_linear(x, gamma, w).float() - y.float()).abs().max().item())
                assert max_re < 2e-2, f"{name} replay mismatch: {max_re}"
            extra = " + 50x mutated ACLGraph replays (PDL & MIX_V5) PASS!"
        print(f"  ({M:3d},{N:4d},{K}) PASS: Serial={errs['Serial']:.2e} PDL={errs['PDL']:.2e} MIX={errs['MIX_V5']:.2e}{extra}", flush=True)

    print("\n=== 3. Cycle-Accurate Overlap Timeline (PDL_V5 vs MIX_V5, 50 MHz) ===", flush=True)
    for M, N in [(16, 2560), (64, 4096), (64, 5120)]:
        K = 4096
        x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
        gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
        w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
        xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
        y = torch.empty(M, N, dtype=torch.float16, device="npu")
        flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
        aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
        err = torch.zeros(16, dtype=torch.int32, device="npu")
        ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
        for name, fn in [("PDL_V5", run_pdl), ("MIX_V5", run_mix)]:
            flags.zero_()
            aiv_done.zero_()
            ts.zero_()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.stream(s_main), torch.npu.graph(g, stream=s_main):
                fn(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 1)
            torch.npu.synchronize()
            g.replay()
            torch.npu.synchronize()
            v = [ts[i * 8].item() for i in range(6)]
            t0 = min(v[0], v[2])
            r = [(x_ - t0) / 50.0 for x_ in v]
            print(f"  ({M:2d},{N:4d}) {name}: aiv=[{r[0]:5.2f}..{r[1]:5.2f}] | aic_start={r[2]:5.2f} pref_iss={r[3]:5.2f} flag_clr={r[4]:5.2f} aic_done={r[5]:5.2f} us (handoff={r[4]-r[1]:+.2f} us)", flush=True)

    print("\n=== 4. L2-HOT 4-WAY SHOWDOWN under NPUGraph (P50 us) ===", flush=True)
    print(f"{'Shape (M,N,K)':<16} | {'aclnnPair':>9} | {'aclnnLin':>8} | {'OurAIC':>8} | {'Serial':>8} | {'PDL_V5':>8} | {'MIX_V5':>8} | {'Best vs aclnnPair':>18}", flush=True)
    for N in (2560, 4096, 5120):
        K = 4096
        for M in (1, 4, 8, 16, 32, 64, 128):
            x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
            gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
            w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
            xn_pre = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
            xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
            y = torch.empty(M, N, dtype=torch.float16, device="npu")
            flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
            aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
            err = torch.zeros(16, dtype=torch.int32, device="npu")
            ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
            torch.npu.synchronize()

            t_pair, _ = bench_graph(lambda: F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], w), s_main)
            t_lin, _ = bench_graph(lambda: F.linear(xn_pre, w), s_main)
            t_aic, _ = bench_graph(lambda: lib.launch_aic_v5(20, s_main.npu_stream, xn_pre.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, 0), s_main)
            t_ser, _ = bench_graph(lambda: run_serial(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)
            flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
            t_pdl, _ = bench_graph(lambda: run_pdl(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)
            flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
            t_mix, _ = bench_graph(lambda: run_mix(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)

            best_val, best_tag = min((t_ser, "Ser"), (t_pdl, "PDL"), (t_mix, "MIX"))
            sp = t_pair / best_val
            pct = (t_pair - best_val) / t_pair * 100.0
            print(f"({M:3d},{N:4d},{K}) | {t_pair:9.2f} | {t_lin:8.2f} | {t_aic:8.2f} | {t_ser:8.2f} | {t_pdl:8.2f} | {t_mix:8.2f} | {best_tag} {sp:5.2f}x ({pct:+5.1f}%)", flush=True)

    if not args.skip_cold:
        print("\n=== 5. L2-COLD (>320 MB Multi-Layer Decode) 4-WAY SHOWDOWN under NPUGraph (P50 us) ===", flush=True)
        print(f"{'Shape (M,N,K)':<16} | {'aclnnPair':>9} | {'aclnnLin':>8} | {'OurAIC':>8} | {'Serial':>8} | {'PDL_V5':>8} | {'MIX_V5':>8} | {'Best vs aclnnPair':>18}", flush=True)
        for N in (2560, 4096, 5120):
            K = 4096
            n_layers = max(8, int(320 * 1024 * 1024 // (N * K * 2)) + 1)
            ws = [torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K)) for _ in range(n_layers)]
            for M in (1, 8, 16, 32, 64, 128):
                x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
                gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
                xn_pre = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
                xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
                y = torch.empty(M, N, dtype=torch.float16, device="npu")
                flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
                aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
                err = torch.zeros(16, dtype=torch.int32, device="npu")
                ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
                torch.npu.synchronize()

                def c_pair():
                    for wi in ws: F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], wi)
                def c_lin():
                    for wi in ws: F.linear(xn_pre, wi)
                def c_aic():
                    for wi in ws: lib.launch_aic_v5(20, s_main.npu_stream, xn_pre.data_ptr(), wi.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, 0)
                def c_ser():
                    for wi in ws: run_serial(x, gamma, wi, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
                def c_pdl():
                    for wi in ws: run_pdl(x, gamma, wi, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
                def c_mix():
                    for wi in ws: run_mix(x, gamma, wi, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)

                t_pair, _ = bench_graph(c_pair, s_main, inner_iters=2, warmup=3, trials=20)
                t_lin, _ = bench_graph(c_lin, s_main, inner_iters=2, warmup=3, trials=20)
                t_aic, _ = bench_graph(c_aic, s_main, inner_iters=2, warmup=3, trials=20)
                t_ser, _ = bench_graph(c_ser, s_main, inner_iters=2, warmup=3, trials=20)
                flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
                t_pdl, _ = bench_graph(c_pdl, s_main, inner_iters=2, warmup=3, trials=20)
                flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
                t_mix, _ = bench_graph(c_mix, s_main, inner_iters=2, warmup=3, trials=20)

                t_pair /= n_layers; t_lin /= n_layers; t_aic /= n_layers
                t_ser /= n_layers; t_pdl /= n_layers; t_mix /= n_layers
                best_val, best_tag = min((t_ser, "Ser"), (t_pdl, "PDL"), (t_mix, "MIX"))
                sp = t_pair / best_val
                pct = (t_pair - best_val) / t_pair * 100.0
                print(f"({M:3d},{N:4d},{K}) | {t_pair:9.2f} | {t_lin:8.2f} | {t_aic:8.2f} | {t_ser:8.2f} | {t_pdl:8.2f} | {t_mix:8.2f} | {best_tag} {sp:5.2f}x ({pct:+5.1f}%)", flush=True)
            del ws
            torch.npu.empty_cache()

    print("\nPDL_VS_MIX_V5_COMPLETE_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
