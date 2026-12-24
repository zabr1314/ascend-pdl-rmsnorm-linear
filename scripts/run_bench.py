#!/usr/bin/env python3
"""Reproducible V6 Ascend C Benchmark on Ascend 910B4 (CANN 9.2.1, PyTorch/torch_npu):

  1. Hardware Launch/Sync Micro-Probes under NPUGraph (including TRUE AIV(40)+AIC(20) dual-stream
     and native MIX SyncAll<true>() + CrossCoreSetFlag<0x2> / CrossCoreWaitFlag)
  2. Correctness Suite (standard decode/prefill shapes + N<320 edge case + K>4096 edge case +
     50x mutated-input reused-address ACLGraph replays for BOTH PDL_V6 and MIX_V6)
  3. Cycle-Accurate 50 MHz Timeline (PDL_V6 vs MIX_V6)
  4. Standalone AIV RMSNorm Micro-Benchmark (OurAIV Ping-Pong V6 vs torch_npu.npu_rms_norm)
  5. L2-HOT & L2-COLD (>320 MB) Full Fair Showdown under NPUGraph (P50 us):
       - aclnnPair : F.linear(npu_rms_norm(x, g)[0], w)          [ND FP16, allocates y]
       - aclnnOut  : matmul(npu_rms_norm(x, g)[0], w.T, out=y)   [ND FP16, pre-allocated y]
       - aclnnNZ   : F.linear(npu_rms_norm(x, g)[0], w_nz)       [FRACTAL_NZ weight cast=29]
       - aclnnLin  : F.linear(xn, w)                             [GEMM-only stock baseline]
       - OurAIC    : pure AIC_ONLY V6 GEMM                       [isolates pure GEMM delta]
       - Serial    : OurAIV -> OurAIC (single stream)            [isolates pure overlap delta]
       - PDL_V6    : Dual-Stream Zero-Epoch PDL (AIV + AIC)
       - MIX_V6    : Single-Kernel MIX_AIC_1_2 (native SyncAll<true> + CrossCoreSetFlag<0x2>)

Usage:
  source /usr/local/Ascend/cann-9.2.1/set_env.sh
  python3 scripts/run_bench.py [--soc Ascend910B4] [--skip-cold]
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
    stage_dir = repo_root / "build_v6"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    common_dst = stage_dir / "common_v6.h"
    shutil.copy2(csrc_dir / "common_v6.h", common_dst)

    cmake_txt = (csrc_dir / "CMakeLists.txt").read_text().replace("Ascend910B4", soc_version)
    (stage_dir / "CMakeLists.txt").write_text(cmake_txt)

    for cpp in ("aiv_rmsnorm_v6.cpp", "aic_linear_v6.cpp", "mix_v6_kernel.cpp"):
        txt = (csrc_dir / cpp).read_text().replace('#include "common_v6.h"', f'#include "{common_dst}"')
        (stage_dir / cpp).write_text(txt)

    build_dir = stage_dir / "build"
    env = os.environ.copy()
    if "ASCEND_HOME_PATH" not in env:
        env["ASCEND_HOME_PATH"] = "/usr/local/Ascend/cann-9.2.1"

    print(f"=== 1. Building libv6_kernels.so for {soc_version} (ASCEND_HOME_PATH={env['ASCEND_HOME_PATH']}) ===", flush=True)
    subprocess.run(
        ["cmake", "-S", str(stage_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DSOC_VERSION={soc_version}"],
        check=True,
        env=env,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j4"], check=True, env=env)
    so_path = next(build_dir.rglob("libv6_kernels.so"))
    print(f"Built OK: {so_path}", flush=True)
    return so_path


def ref_rmsnorm_linear(x, gamma, w, eps=1e-6):
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * inv_rms * gamma.float()).to(torch.float16)
    return F.linear(xn, w)


def try_cast_nz(w):
    try:
        # Format 29 = ACL_FORMAT_FRACTAL_NZ
        w_nz = torch_npu.npu_format_cast(w.contiguous(), 29)
        return w_nz
    except Exception:
        return None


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


def fmt_opt(val, width=8):
    if val is None:
        return f"{'N/A':>{width}}"
    return f"{val:{width}.2f}"


def main():
    parser = argparse.ArgumentParser(description="Ascend 910B4 V6 Zero-Epoch Dual-Stream PDL vs Native-FFTS+ MIX vs aclnn Benchmark")
    parser.add_argument("--soc", default="Ascend910B4", help="Ascend SoC version (default: Ascend910B4)")
    parser.add_argument("--skip-cold", action="store_true", help="Skip L2-cold (>320 MB) multi-layer benchmark")
    args = parser.parse_args()

    print(f"Environment: torch={torch.__version__}, torch_npu={torch_npu.__version__}, device={torch.npu.get_device_name(0)}", flush=True)
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    so_path = build_library(repo_root, args.soc)

    lib = ctypes.CDLL(str(so_path))
    lib.launch_aiv_v6.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_aic_v6.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_mix_v6.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32,
    ]
    for fn_name in (
        "launch_empty_aiv",
        "launch_empty_aic",
        "launch_empty_mix",
        "launch_empty_mix_syncall_false",
        "launch_empty_mix_hw_ccflag",
    ):
        getattr(lib, fn_name).argtypes = [ctypes.c_uint32, ctypes.c_void_p]

    s_main = torch.npu.Stream()
    s_aux = torch.npu.Stream()
    e_fork = torch.npu.Event()
    e_join = torch.npu.Event()

    def run_serial(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        aiv_b = min(40, M)
        with torch.npu.stream(s_main):
            lib.launch_aiv_v6(aiv_b, s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), xnorm.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 1e-6, 0, rec)
            lib.launch_aic_v6(20, s_main.npu_stream, xnorm.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, rec)

    def run_pdl(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        aiv_b = min(40, M)
        with torch.npu.stream(s_main):
            e_fork.record(s_main)
            lib.launch_aiv_v6(aiv_b, s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), xnorm.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 1e-6, 1, rec)
        with torch.npu.stream(s_aux):
            s_aux.wait_event(e_fork)
            lib.launch_aic_v6(20, s_aux.npu_stream, xnorm.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 1, rec)
            e_join.record(s_aux)
        with torch.npu.stream(s_main):
            s_main.wait_event(e_join)

    def run_mix(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        with torch.npu.stream(s_main):
            lib.launch_mix_v6(20, s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), w.data_ptr(), xnorm.data_ptr(), y.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 1e-6, rec)

    print("\n=== 2. Hardware Launch & Sync Micro-Probes under NPUGraph (P50 / P95 us) ===", flush=True)
    def probe_dual_aiv1_aic20():
        with torch.npu.stream(s_main):
            e_fork.record(s_main)
            lib.launch_empty_aiv(1, s_main.npu_stream)
        with torch.npu.stream(s_aux):
            s_aux.wait_event(e_fork)
            lib.launch_empty_aic(20, s_aux.npu_stream)
            e_join.record(s_aux)
        with torch.npu.stream(s_main):
            s_main.wait_event(e_join)

    def probe_dual_aiv40_aic20():
        with torch.npu.stream(s_main):
            e_fork.record(s_main)
            lib.launch_empty_aiv(40, s_main.npu_stream)
        with torch.npu.stream(s_aux):
            s_aux.wait_event(e_fork)
            lib.launch_empty_aic(20, s_aux.npu_stream)
            e_join.record(s_aux)
        with torch.npu.stream(s_main):
            s_main.wait_event(e_join)

    def probe_serial_aiv1_aic20():
        with torch.npu.stream(s_main):
            lib.launch_empty_aiv(1, s_main.npu_stream)
            lib.launch_empty_aic(20, s_main.npu_stream)

    def probe_serial_aiv40_aic20():
        with torch.npu.stream(s_main):
            lib.launch_empty_aiv(40, s_main.npu_stream)
            lib.launch_empty_aic(20, s_main.npu_stream)

    probes = [
        ("empty_aiv(1)", lambda: lib.launch_empty_aiv(1, s_main.npu_stream)),
        ("empty_aiv(40)", lambda: lib.launch_empty_aiv(40, s_main.npu_stream)),
        ("empty_aic(20)", lambda: lib.launch_empty_aic(20, s_main.npu_stream)),
        ("empty_serial(AIV1->AIC20)", probe_serial_aiv1_aic20),
        ("empty_dual_stream(AIV1||AIC20)", probe_dual_aiv1_aic20),
        ("empty_serial(AIV40->AIC20)", probe_serial_aiv40_aic20),
        ("empty_dual_stream(AIV40||AIC20)", probe_dual_aiv40_aic20),
        ("empty_mix(20)", lambda: lib.launch_empty_mix(20, s_main.npu_stream)),
        ("empty_mix(20)+SyncAll<false>", lambda: lib.launch_empty_mix_syncall_false(20, s_main.npu_stream)),
        ("empty_mix(20)+SyncAll<true>+CCFlag<0x2>", lambda: lib.launch_empty_mix_hw_ccflag(20, s_main.npu_stream)),
    ]
    for pname, pfn in probes:
        p50, p95 = bench_graph(pfn, s_main, inner_iters=100, warmup=5, trials=30)
        print(f"  {pname:<42s}: P50={p50:6.2f} us  P95={p95:6.2f} us", flush=True)

    print("\n=== 3. Correctness + Edge Cases (N<320, K>4096) + 50x Mutated ACLGraph Replays ===", flush=True)
    test_shapes = [
        (1, 2560, 4096), (7, 2560, 4096), (16, 2560, 4096), (32, 2560, 4096), (64, 2560, 4096), (128, 2560, 4096),
        (16, 4096, 4096), (64, 4096, 4096), (128, 4096, 4096),
        (16, 5120, 4096), (64, 5120, 4096), (128, 5120, 4096),
        # Edge cases explicitly verifying V6 fixes:
        (16, 128, 4096),   # N < 320: only 8 of 20 AIC cores have work; all 20 must clear flags / wait CCFlag!
        (16, 2560, 5120),  # K > 4096: must safely fall back from RESIDENT_L1A to streaming L1A!
        (64, 4096, 5120),  # K > 4096 + multi-row Ping-Pong AIV!
    ]
    nz_supported = False
    for M, N, K in test_shapes:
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
        if M == 64 and N == 4096 and K == 4096:
            w_nz_chk = try_cast_nz(w)
            if w_nz_chk is not None:
                try:
                    y_nz_chk = F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], w_nz_chk)
                    torch.npu.synchronize()
                    if (y_ref.float() - y_nz_chk.float()).abs().max().item() < 2e-2:
                        nz_supported = True
                except Exception as ex:
                    print(f"  [Note] FRACTAL_NZ F.linear check failed: {ex}", flush=True)

        errs = {}
        for name, fn in [("Serial", run_serial), ("PDL_V6", run_pdl), ("MIX_V6", run_mix)]:
            flags.zero_()
            aiv_done.zero_()
            err.zero_()
            torch.npu.synchronize()
            fn(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
            torch.npu.synchronize()
            assert err[0].item() == 0, f"{name} TIMEOUT M={M} N={N} K={K} err={err[0].item()}"
            assert flags[::16].sum().item() == 0 and aiv_done[::16].sum().item() == 0, f"{name} stale flags at M={M} N={N}!"
            d = (y_ref.float() - y.float()).abs().max().item()
            assert d < 2e-2, f"{name} MISMATCH M={M} N={N} K={K}: {d}"
            errs[name] = d

        extra = ""
        if M == 64 and N == 4096 and K == 4096:
            for name, fn in [("PDL_V6", run_pdl), ("MIX_V6", run_mix)]:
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
                    assert flags[::16].sum().item() == 0 and aiv_done[::16].sum().item() == 0, f"{name} replay {rep} stale flags!"
                    if rep in (0, 24, 49):
                        max_re = max(max_re, (ref_rmsnorm_linear(x, gamma, w).float() - y.float()).abs().max().item())
                assert max_re < 2e-2, f"{name} replay mismatch: {max_re}"
            extra = " + 50x mutated ACLGraph replays (PDL_V6 & MIX_V6) PASS!"
        print(f"  ({M:3d},{N:4d},{K}) PASS: Serial={errs['Serial']:.2e} PDL_V6={errs['PDL_V6']:.2e} MIX_V6={errs['MIX_V6']:.2e}{extra}", flush=True)
    print(f"  FRACTAL_NZ (format=29) F.linear baseline enabled: {nz_supported}", flush=True)

    print("\n=== 4. Cycle-Accurate Overlap Timeline (PDL_V6 vs MIX_V6, 50 MHz) ===", flush=True)
    for M, N in [(16, 2560), (64, 4096), (64, 5120), (128, 4096)]:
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
        for name, fn in [("PDL_V6", run_pdl), ("MIX_V6", run_mix)]:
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
            print(f"  ({M:3d},{N:4d}) {name}: aiv=[{r[0]:5.2f}..{r[1]:5.2f}] | aic_start={r[2]:5.2f} pref_iss={r[3]:5.2f} sync_done={r[4]:5.2f} aic_done={r[5]:5.2f} us (handoff={r[4]-r[1]:+.2f} us)", flush=True)

    print("\n=== 5. Standalone AIV RMSNorm Micro-Benchmark (K=4096, NPUGraph P50 us) ===", flush=True)
    print("  Note: torch_npu.npu_rms_norm also writes FP32 rstd [M, 1]; OurAIV writes x_norm only (inference).", flush=True)
    print(f"  {'M':>4} | {'aclnnRMS':>9} | {'OurAIV_V6':>9} | {'Delta':>10}", flush=True)
    for M in (1, 8, 16, 32, 64, 128):
        K = 4096
        x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
        gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
        xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
        flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
        aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
        err = torch.zeros(16, dtype=torch.int32, device="npu")
        ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
        torch.npu.synchronize()
        t_rms, _ = bench_graph(lambda: torch_npu.npu_rms_norm(x, gamma, 1e-6), s_main)
        t_aiv, _ = bench_graph(lambda: lib.launch_aiv_v6(min(40, M), s_main.npu_stream, x.data_ptr(), gamma.data_ptr(), xnorm.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 1e-6, 0, 0), s_main)
        print(f"  {M:4d} | {t_rms:9.2f} | {t_aiv:9.2f} | {(t_rms - t_aiv)/t_rms*100:+8.1f}%", flush=True)

    hdr = (
        f"{'Shape (M,N,K)':<15} | {'aclnnPr':>7} | {'aclnnOut':>8} | {'aclnnNZ':>7} | "
        f"{'aclnnLn':>7} | {'OurAIC':>7} | {'Serial':>7} | {'PDL_V6':>7} | {'MIX_V6':>7} | "
        f"{'PDL/Ser':>7} | {'MIX/Ser':>7} | {'Best/Out':>13}"
    )

    print("\n=== 6. L2-HOT FAIR SHOWDOWN under NPUGraph (P50 us) ===", flush=True)
    print(hdr, flush=True)
    for N in (2560, 4096, 5120):
        K = 4096
        for M in (1, 4, 8, 16, 32, 64, 128):
            x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
            gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
            w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
            w_t = w.t()
            w_nz = try_cast_nz(w) if nz_supported else None
            xn_pre = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
            xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
            y = torch.empty(M, N, dtype=torch.float16, device="npu")
            y_ref = torch.empty(M, N, dtype=torch.float16, device="npu")
            flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
            aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
            err = torch.zeros(16, dtype=torch.int32, device="npu")
            ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
            torch.npu.synchronize()

            t_pair, _ = bench_graph(lambda: F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], w), s_main)
            t_out, _ = bench_graph(lambda: torch.matmul(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], w_t, out=y_ref), s_main)
            t_nz = bench_graph(lambda: F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], w_nz), s_main)[0] if w_nz is not None else None
            t_lin, _ = bench_graph(lambda: F.linear(xn_pre, w), s_main)
            t_aic, _ = bench_graph(lambda: lib.launch_aic_v6(20, s_main.npu_stream, xn_pre.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, 0), s_main)
            t_ser, _ = bench_graph(lambda: run_serial(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)
            flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
            t_pdl, _ = bench_graph(lambda: run_pdl(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)
            flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
            t_mix, _ = bench_graph(lambda: run_mix(x, gamma, w, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)

            best_val, best_tag = min((t_ser, "Ser"), (t_pdl, "PDL"), (t_mix, "MIX"))
            pdl_vs_ser = (t_ser - t_pdl) / t_ser * 100.0
            mix_vs_ser = (t_ser - t_mix) / t_ser * 100.0
            best_vs_out = (t_out - best_val) / t_out * 100.0
            print(
                f"({M:3d},{N:4d},{K}) | {t_pair:7.2f} | {t_out:8.2f} | {fmt_opt(t_nz, 7)} | "
                f"{t_lin:7.2f} | {t_aic:7.2f} | {t_ser:7.2f} | {t_pdl:7.2f} | {t_mix:7.2f} | "
                f"{pdl_vs_ser:+6.1f}% | {mix_vs_ser:+6.1f}% | {best_tag} {best_vs_out:+6.1f}%",
                flush=True,
            )

    if not args.skip_cold:
        print("\n=== 7. L2-COLD (>320 MB Multi-Layer Decode) FAIR SHOWDOWN under NPUGraph (P50 us) ===", flush=True)
        print(hdr, flush=True)
        for N in (2560, 4096, 5120):
            K = 4096
            n_layers = max(8, int(320 * 1024 * 1024 // (N * K * 2)) + 1)
            ws = [torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K)) for _ in range(n_layers)]
            ws_t = [wi.t() for wi in ws]
            ws_nz = [try_cast_nz(wi) for wi in ws] if nz_supported else None
            if ws_nz is not None and any(x is None for x in ws_nz):
                ws_nz = None
            for M in (1, 8, 16, 32, 64, 128):
                x = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
                gamma = torch.randn(K, dtype=torch.float16, device="npu") * 0.5 + 1.0
                xn_pre = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
                xnorm = torch.empty(M, K, dtype=torch.float16, device="npu")
                y = torch.empty(M, N, dtype=torch.float16, device="npu")
                y_ref = torch.empty(M, N, dtype=torch.float16, device="npu")
                flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
                aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
                err = torch.zeros(16, dtype=torch.int32, device="npu")
                ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
                torch.npu.synchronize()

                def c_pair():
                    for wi in ws: F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], wi)
                def c_out():
                    for wit in ws_t: torch.matmul(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], wit, out=y_ref)
                def c_nz():
                    for wnz in ws_nz: F.linear(torch_npu.npu_rms_norm(x, gamma, 1e-6)[0], wnz)
                def c_lin():
                    for wi in ws: F.linear(xn_pre, wi)
                def c_aic():
                    for wi in ws: lib.launch_aic_v6(20, s_main.npu_stream, xn_pre.data_ptr(), wi.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, 0)
                def c_ser():
                    for wi in ws: run_serial(x, gamma, wi, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
                def c_pdl():
                    for wi in ws: run_pdl(x, gamma, wi, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)
                def c_mix():
                    for wi in ws: run_mix(x, gamma, wi, xnorm, y, flags, aiv_done, err, ts, M, N, K, 0)

                t_pair, _ = bench_graph(c_pair, s_main, inner_iters=2, warmup=3, trials=20)
                t_out, _ = bench_graph(c_out, s_main, inner_iters=2, warmup=3, trials=20)
                t_nz = bench_graph(c_nz, s_main, inner_iters=2, warmup=3, trials=20)[0] if ws_nz is not None else None
                t_lin, _ = bench_graph(c_lin, s_main, inner_iters=2, warmup=3, trials=20)
                t_aic, _ = bench_graph(c_aic, s_main, inner_iters=2, warmup=3, trials=20)
                t_ser, _ = bench_graph(c_ser, s_main, inner_iters=2, warmup=3, trials=20)
                flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
                t_pdl, _ = bench_graph(c_pdl, s_main, inner_iters=2, warmup=3, trials=20)
                flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
                t_mix, _ = bench_graph(c_mix, s_main, inner_iters=2, warmup=3, trials=20)

                t_pair /= n_layers; t_out /= n_layers
                if t_nz is not None: t_nz /= n_layers
                t_lin /= n_layers; t_aic /= n_layers
                t_ser /= n_layers; t_pdl /= n_layers; t_mix /= n_layers

                best_val, best_tag = min((t_ser, "Ser"), (t_pdl, "PDL"), (t_mix, "MIX"))
                pdl_vs_ser = (t_ser - t_pdl) / t_ser * 100.0
                mix_vs_ser = (t_ser - t_mix) / t_ser * 100.0
                best_vs_out = (t_out - best_val) / t_out * 100.0
                print(
                    f"({M:3d},{N:4d},{K}) | {t_pair:7.2f} | {t_out:8.2f} | {fmt_opt(t_nz, 7)} | "
                    f"{t_lin:7.2f} | {t_aic:7.2f} | {t_ser:7.2f} | {t_pdl:7.2f} | {t_mix:7.2f} | "
                    f"{pdl_vs_ser:+6.1f}% | {mix_vs_ser:+6.1f}% | {best_tag} {best_vs_out:+6.1f}%",
                    flush=True,
                )
            del ws, ws_t, ws_nz
            torch.npu.empty_cache()

    print("\nPDL_VS_MIX_V6_COMPLETE_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
