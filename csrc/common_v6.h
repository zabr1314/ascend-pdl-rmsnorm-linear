#pragma once
#include "kernel_operator.h"

static constexpr uint32_t FLAG_STRIDE_I32 = 16;  // 64B cacheline spacing (zero false sharing)
static constexpr uint64_t MAX_SPIN = 30000000ULL;
static constexpr uint16_t MIX_AIV_TO_AIC_FLAG = 6;

template <typename T>
__aicore__ inline void gm_dcci(__gm__ T* addr) {
    AscendC::GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addr));
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(g);
    __asm__ __volatile__("");
}

__aicore__ inline bool poll_and_clear_flag(__gm__ int32_t* addr) {
    for (uint64_t s = 0; s < MAX_SPIN; ++s) {
        gm_dcci(addr);
        if (*addr == 1) {
            *addr = 0;
            gm_dcci(addr);
            return true;
        }
        // ~0.15 us scalar backoff prevents 20 AIC cores from flooding the L2 coherence bus
        // while 40 AIV cores are streaming x_norm writes.
        for (volatile uint32_t d = 0; d < 64; ++d) {
            __asm__ __volatile__("");
        }
    }
    return false;
}

__aicore__ inline void record_ts_slot(__gm__ int64_t* ts_gm, uint32_t slot) {
    ts_gm[slot * 8] = AscendC::GetSystemCycle();
    gm_dcci(&ts_gm[slot * 8]);
}

__aicore__ inline void set_mte2_mte1(uint32_t id) {
    if (id == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    else if (id == 1) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
    else if (id == 2) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
    else if (id == 3) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
    else if (id == 4) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
}

__aicore__ inline void wait_mte2_mte1(uint32_t id) {
    if (id == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    else if (id == 1) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
    else if (id == 2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
    else if (id == 3) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
    else if (id == 4) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
}

__aicore__ inline void set_mte1_mte2(uint32_t id) {
    if (id == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    else if (id == 1) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    else if (id == 2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    else if (id == 3) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    else if (id == 4) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
}

__aicore__ inline void wait_mte1_mte2(uint32_t id) {
    if (id == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    else if (id == 1) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    else if (id == 2) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    else if (id == 3) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    else if (id == 4) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
}

template <uint32_t SLOT>
__aicore__ inline void rmsnorm_compute_row_pingpong(
    AscendC::GlobalTensor<half>& xGm,
    AscendC::GlobalTensor<half>& outGm,
    AscendC::LocalTensor<half>& x16,
    AscendC::LocalTensor<half>& y16,
    AscendC::LocalTensor<float>& xf,
    AscendC::LocalTensor<float>& sq,
    AscendC::LocalTensor<float>& gf,
    AscendC::LocalTensor<float>& work,
    AscendC::LocalTensor<float>& sum_t,
    uint32_t r,
    uint32_t next2_r,
    bool has_next2,
    uint32_t K,
    float inv_k,
    float eps
) {
    constexpr auto EV = (SLOT == 0) ? EVENT_ID0 : EVENT_ID1;
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV);
    AscendC::Cast(xf, x16, AscendC::RoundMode::CAST_NONE, K);
    if (has_next2) {
        // Queue next load onto PIPE_MTE2 right after Cast completes; PIPE_V continues immediately!
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EV);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV);
        AscendC::DataCopy(x16, xGm[static_cast<uint64_t>(next2_r) * K], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(sq, xf, xf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceSum<float>(sum_t, sq, work, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(sum_t, sum_t, inv_k, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(sum_t, sum_t, eps, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(sum_t, sum_t, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EV);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EV);

    float inv_rms = 1.0f / sum_t.GetValue(0);

    AscendC::Muls(xf, xf, inv_rms, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(xf, xf, gf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV);
    AscendC::Cast(y16, xf, AscendC::RoundMode::CAST_RINT, K);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV);
    AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K], y16, K);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV);
}

// V6 AIV RMSNorm:
// - Fast 1-row path when n_rows == 1 (M <= 40) with zero redundant sync flags.
// - True Ping-Pong double-buffered (x16[2], y16[2]) pipeline when n_rows >= 2 (M > 40).
// - USE_HW_MIX_SYNC=false (AIV_ONLY): zero-dcci MTE2/MTE3 burst barrier + 1280B flag publish.
// - USE_HW_MIX_SYNC=true  (MIX_AIC_1_2): native HW SyncAll<true>() + CrossCoreSetFlag<0x2, PIPE_MTE3>(6) (ZERO GM flags!).
template <bool USE_HW_MIX_SYNC>
__aicore__ inline void aiv_rmsnorm_body(
    AscendC::TPipe& pipe,
    __gm__ uint8_t* x_ptr,
    __gm__ uint8_t* gamma_ptr,
    __gm__ uint8_t* xnorm_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* aiv_done_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ int64_t* ts_gm,
    uint32_t vbid,
    uint32_t vbnum,
    uint32_t M,
    uint32_t K,
    float eps,
    uint32_t publish_flags,
    uint32_t record_ts
) {
    if (record_ts && vbid == 0) record_ts_slot(ts_gm, 0);

    uint32_t active_aivs = (M < vbnum) ? M : vbnum;
    if constexpr (!USE_HW_MIX_SYNC) {
        if (vbid >= active_aivs) return;
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_flag, buf_done_ub, buf_zero_ub;
    if constexpr (!USE_HW_MIX_SYNC) {
        pipe.InitBuffer(buf_flag, 20 * FLAG_STRIDE_I32 * sizeof(int32_t));      // 1280 B
        pipe.InitBuffer(buf_done_ub, 40 * FLAG_STRIDE_I32 * sizeof(int32_t));   // 2560 B
        pipe.InitBuffer(buf_zero_ub, 40 * FLAG_STRIDE_I32 * sizeof(int32_t));   // 2560 B
        if (publish_flags) {
            auto flag_ub = buf_flag.Get<int32_t>();
            auto zero_ub = buf_zero_ub.Get<int32_t>();
            if (vbid == 0) {
                if (active_aivs > 1) {
                    AscendC::Duplicate<int32_t>(zero_ub, 0, active_aivs * FLAG_STRIDE_I32);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (uint32_t c = 0; c < 20; ++c) {
                    flag_ub.SetValue(c * FLAG_STRIDE_I32, 1);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            } else {
                flag_ub.SetValue(0, 1);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            }
        }
    }

    if (vbid < active_aivs) {
        uint32_t n_rows = (M - 1 - vbid) / active_aivs + 1;

        AscendC::TBuf<AscendC::TPosition::VECCALC> buf_x16_0, buf_x16_1, buf_g16, buf_xf, buf_sq, buf_gf, buf_work, buf_sum, buf_y16_0, buf_y16_1;
        pipe.InitBuffer(buf_x16_0, K * sizeof(half));
        pipe.InitBuffer(buf_g16, K * sizeof(half));
        pipe.InitBuffer(buf_xf, K * sizeof(float));
        pipe.InitBuffer(buf_sq, K * sizeof(float));
        pipe.InitBuffer(buf_gf, K * sizeof(float));
        pipe.InitBuffer(buf_work, K * sizeof(float));
        pipe.InitBuffer(buf_sum, 64);
        pipe.InitBuffer(buf_y16_0, K * sizeof(half));

        bool use_pingpong = (n_rows >= 2) && (K <= 6144);
        if (use_pingpong) {
            pipe.InitBuffer(buf_x16_1, K * sizeof(half));
            pipe.InitBuffer(buf_y16_1, K * sizeof(half));
        }

        AscendC::GlobalTensor<half> xGm, gGm, outGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_ptr), static_cast<uint64_t>(M) * K);
        gGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gamma_ptr), K);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xnorm_ptr), static_cast<uint64_t>(M) * K);

        auto x16_0 = buf_x16_0.Get<half>();
        auto g16 = buf_g16.Get<half>();
        auto xf = buf_xf.Get<float>();
        auto sq = buf_sq.Get<float>();
        auto gf = buf_gf.Get<float>();
        auto work = buf_work.Get<float>();
        auto sum_t = buf_sum.Get<float>();
        auto y16_0 = buf_y16_0.Get<half>();

        float inv_k = 1.0f / static_cast<float>(static_cast<int32_t>(K));

        if (n_rows == 1) {
            // Lean 1-row path: zero loop sync overhead
            AscendC::DataCopy(g16, gGm, K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::DataCopy(x16_0, xGm[static_cast<uint64_t>(vbid) * K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(gf, g16, AscendC::RoundMode::CAST_NONE, K);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(xf, x16_0, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sq, xf, xf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sum_t, sq, work, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(sum_t, sum_t, inv_k, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(sum_t, sum_t, eps, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(sum_t, sum_t, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float inv_rms = 1.0f / sum_t.GetValue(0);

            AscendC::Muls(xf, xf, inv_rms, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(xf, xf, gf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(y16_0, xf, AscendC::RoundMode::CAST_RINT, K);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outGm[static_cast<uint64_t>(vbid) * K], y16_0, K);
        } else if (use_pingpong) {
            // True Ping-Pong double-buffered pipeline: overlaps MTE2(r+1) & MTE3(r-1) with V(r)!
            auto x16_1 = buf_x16_1.Get<half>();
            auto y16_1 = buf_y16_1.Get<half>();

            AscendC::DataCopy(g16, gGm, K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::DataCopy(x16_0, xGm[static_cast<uint64_t>(vbid) * K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::DataCopy(x16_1, xGm[static_cast<uint64_t>(vbid + active_aivs) * K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(gf, g16, AscendC::RoundMode::CAST_NONE, K);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

            for (uint32_t step = 0; step < n_rows; ++step) {
                uint32_t r = vbid + step * active_aivs;
                uint32_t next2_r = r + 2 * active_aivs;
                bool has_next2 = (step + 2 < n_rows);
                if ((step & 1) == 0) {
                    rmsnorm_compute_row_pingpong<0>(
                        xGm, outGm, x16_0, y16_0, xf, sq, gf, work, sum_t,
                        r, next2_r, has_next2, K, inv_k, eps
                    );
                } else {
                    rmsnorm_compute_row_pingpong<1>(
                        xGm, outGm, x16_1, y16_1, xf, sq, gf, work, sum_t,
                        r, next2_r, has_next2, K, inv_k, eps
                    );
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        } else {
            // Safe single-buffered fallback for K > 6144
            AscendC::DataCopy(g16, gGm, K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::Cast(gf, g16, AscendC::RoundMode::CAST_NONE, K);
            for (uint32_t r = vbid; r < M; r += active_aivs) {
                AscendC::DataCopy(x16_0, xGm[static_cast<uint64_t>(r) * K], K);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(xf, x16_0, AscendC::RoundMode::CAST_NONE, K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(sq, xf, xf, K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(sum_t, sq, work, K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(sum_t, sum_t, inv_k, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(sum_t, sum_t, eps, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(sum_t, sum_t, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float inv_rms = 1.0f / sum_t.GetValue(0);
                AscendC::Muls(xf, xf, inv_rms, K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(xf, xf, gf, K);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(y16_0, xf, AscendC::RoundMode::CAST_RINT, K);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K], y16_0, K);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    if (publish_flags) {
        if constexpr (USE_HW_MIX_SYNC) {
            // Drain every AIV's PIPE_MTE3 writes to L2 BEFORE entering scalar SyncAll<true>()!
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
            AscendC::SyncAll<true>();                                    // Hardware all-40-AIV barrier (does NOT touch AIC)
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(MIX_AIV_TO_AIC_FLAG);  // Native HW 2-AIV -> 1-AIC FFTS+ signal (ZERO GM!)
        } else {
            auto flag_ub = buf_flag.Get<int32_t>();
            auto done_ub = buf_done_ub.Get<int32_t>();
            auto zero_ub = buf_zero_ub.Get<int32_t>();
            AscendC::GlobalTensor<int32_t> doneGm;
            doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(aiv_done_ptr), 40 * FLAG_STRIDE_I32);
            if (vbid > 0) {
                AscendC::DataCopy(doneGm[vbid * FLAG_STRIDE_I32], flag_ub, 8);
                AscendC::PipeBarrier<PIPE_MTE3>();
            } else {
                if (active_aivs > 1) {
                    bool ok = false;
                    for (uint64_t s = 0; s < MAX_SPIN; ++s) {
                        if (s > 0) {
                            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                        }
                        AscendC::DataCopy(done_ub, doneGm, active_aivs * FLAG_STRIDE_I32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        bool all_ready = true;
                        for (uint32_t u = 1; u < active_aivs; ++u) {
                            if (done_ub.GetValue(u * FLAG_STRIDE_I32) != 1) {
                                all_ready = false;
                                break;
                            }
                        }
                        if (all_ready) {
                            ok = true;
                            break;
                        }
                        for (volatile uint32_t d = 0; d < 32; ++d) {
                            __asm__ __volatile__("");
                        }
                    }
                    if (!ok) {
                        __gm__ int32_t* err_gm = reinterpret_cast<__gm__ int32_t*>(err_ptr);
                        *err_gm = 2;
                        gm_dcci(err_gm);
                        return;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
                }

                AscendC::GlobalTensor<int32_t> flagsGm;
                flagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(flags_ptr), 20 * FLAG_STRIDE_I32);
                AscendC::DataCopy(flagsGm, flag_ub, 20 * FLAG_STRIDE_I32);
                if (active_aivs > 1) {
                    AscendC::DataCopy(doneGm, zero_ub, active_aivs * FLAG_STRIDE_I32);
                }
                AscendC::PipeBarrier<PIPE_MTE3>();
            }
        }
    }

    if (record_ts && vbid == 0) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        record_ts_slot(ts_gm, 1);
    }
}

// High-bandwidth pipelined AIC GEMM:
//   pdl_mode = 0 : Serial (no early prefetch, no wait)
//   pdl_mode = 1 : Dual-Stream Zero-Epoch PDL (t=0 W->L1B prefetch + self-clearing GM flag[bid])
//   pdl_mode = 2 : MIX_AIC_1_2 Native FFTS+ (t=0 W->L1B prefetch + hardware CrossCoreWaitFlag(6), ZERO GM!)
template <uint32_t BM, uint32_t BK_L1, uint32_t BK_L0, uint32_t L1B_STAGES, uint32_t BN_CAP, bool RESIDENT_L1A, bool ALLOW_HW_MIX_WAIT>
__aicore__ inline void aic_linear_body(
    AscendC::TPipe& pipe,
    __gm__ uint8_t* xnorm_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ int64_t* ts_gm,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t pdl_mode,
    uint32_t record_ts
) {
    uint32_t bid = AscendC::GetBlockIdx();
    uint32_t bnum = AscendC::GetBlockNum();

    if (record_ts && bid == 0) record_ts_slot(ts_gm, 2);

    uint32_t total_n_fracts = N / 16;
    uint32_t base_f = total_n_fracts / bnum;
    uint32_t rem_f = total_n_fracts % bnum;
    uint32_t my_f_start = bid * base_f + (bid < rem_f ? bid : rem_f);
    uint32_t my_f_count = base_f + (bid < rem_f ? 1 : 0);
    uint32_t my_n_start = my_f_start * 16;
    uint32_t my_n_total = my_f_count * 16;

    uint32_t num_n_tiles = (my_n_total + BN_CAP - 1) / BN_CAP;
    uint32_t num_m_tiles = (M + BM - 1) / BM;
    uint32_t num_k_l1 = K / BK_L1;
    constexpr uint32_t NUM_SUB = BK_L1 / BK_L0;
    uint32_t pref_k = (num_k_l1 < L1B_STAGES) ? num_k_l1 : L1B_STAGES;

    AscendC::TBuf<AscendC::TPosition::A1> buf_l1a;
    AscendC::TBuf<AscendC::TPosition::B1> buf_l1b;
    AscendC::TBuf<AscendC::TPosition::A2> buf_l0a;
    AscendC::TBuf<AscendC::TPosition::B2> buf_l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> buf_l0c;

    constexpr uint32_t L1A_ELEMS_TOTAL = RESIDENT_L1A ? (BM * 4096) : (2 * BM * BK_L1);
    constexpr uint32_t L1A_SLOT_ELEMS = BM * BK_L1;
    constexpr uint32_t L1B_SLOT_ELEMS = BN_CAP * BK_L1;
    constexpr uint32_t L0A_SLOT_ELEMS = 16384;
    constexpr uint32_t L0B_SLOT_ELEMS = 16384;

    static_assert(L1A_ELEMS_TOTAL * sizeof(half) + L1B_STAGES * L1B_SLOT_ELEMS * sizeof(half) <= 512 * 1024, "L1 > 512KB!");
    static_assert(BM * BK_L0 <= L0A_SLOT_ELEMS, "L0A > 32KB!");
    static_assert(BN_CAP * BK_L0 <= L0B_SLOT_ELEMS, "L0B > 32KB!");
    static_assert(BM * BN_CAP * sizeof(float) <= 128 * 1024, "L0C > 128KB!");

    pipe.InitBuffer(buf_l1a, L1A_ELEMS_TOTAL * sizeof(half));
    pipe.InitBuffer(buf_l1b, L1B_STAGES * L1B_SLOT_ELEMS * sizeof(half));
    pipe.InitBuffer(buf_l0a, 2 * L0A_SLOT_ELEMS * sizeof(half));
    pipe.InitBuffer(buf_l0b, 2 * L0B_SLOT_ELEMS * sizeof(half));
    pipe.InitBuffer(buf_l0c, BM * BN_CAP * sizeof(float));

    auto l1a_base = buf_l1a.Get<half>();
    auto l1b_base = buf_l1b.Get<half>();
    auto l0a_0 = buf_l0a.Get<half>()[0];
    auto l0a_1 = buf_l0a.Get<half>()[L0A_SLOT_ELEMS];
    auto l0b_0 = buf_l0b.Get<half>()[0];
    auto l0b_1 = buf_l0b.Get<half>()[L0B_SLOT_ELEMS];
    auto l0c = buf_l0c.Get<float>();

    AscendC::GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xnorm_ptr), static_cast<uint64_t>(M) * K);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w_ptr), static_cast<uint64_t>(N) * K);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_ptr), static_cast<uint64_t>(M) * N);

    uint32_t first_bn = (my_n_total > BN_CAP) ? BN_CAP : my_n_total;
    bool prefetched_first = false;

    if (pdl_mode == 1 || pdl_mode == 2) {
        if (my_n_total > 0) {
            // AT t=0: Immediately push L1B_STAGES (256-384 KB) of W into MTE2 CONCURRENTLY with AIV RMSNorm!
            AscendC::Nd2NzParams pb;
            pb.ndNum = 1; pb.nValue = first_bn; pb.dValue = BK_L1;
            pb.srcNdMatrixStride = 0; pb.srcDValue = K;
            pb.dstNzC0Stride = first_bn; pb.dstNzNStride = 1; pb.dstNzMatrixStride = 0;
            for (uint32_t kt = 0; kt < pref_k; ++kt) {
                uint64_t w_off = static_cast<uint64_t>(my_n_start) * K + static_cast<uint64_t>(kt) * BK_L1;
                AscendC::DataCopy(l1b_base[kt * L1B_SLOT_ELEMS], wGm[w_off], pb);
                set_mte2_mte1(kt);
            }
            prefetched_first = true;
        }
        if (record_ts && bid == 0) record_ts_slot(ts_gm, 3);

        if (pdl_mode == 1) {
            // ALL 20 AIC cores ALWAYS consume & self-clear their private flag[bid] even if N < 320 (my_n_total == 0)!
            __gm__ int32_t* my_flag = reinterpret_cast<__gm__ int32_t*>(flags_ptr) + bid * FLAG_STRIDE_I32;
            if (!poll_and_clear_flag(my_flag)) {
                __gm__ int32_t* err_gm = reinterpret_cast<__gm__ int32_t*>(err_ptr);
                *err_gm = 1;
                gm_dcci(err_gm);
                return;
            }
        } else {
            if constexpr (ALLOW_HW_MIX_WAIT) {
                // Native hardware FFTS+ CrossCoreWaitFlag (zero GM flag traffic, zero gm_dcci!)
                AscendC::CrossCoreWaitFlag(MIX_AIV_TO_AIC_FLAG);
            }
        }

        // Order subsequent L1A reads of x_norm strictly after synchronization completes
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        if (record_ts && bid == 0) record_ts_slot(ts_gm, 4);
    }

    if (my_n_total == 0) return;

    for (uint32_t mt = 0; mt < num_m_tiles; ++mt) {
        uint32_t m0 = mt * BM;
        uint32_t cur_m = (m0 + BM <= M) ? BM : (M - m0);

        if constexpr (RESIDENT_L1A) {
            AscendC::Nd2NzParams pa_all;
            pa_all.ndNum = 1; pa_all.nValue = cur_m; pa_all.dValue = K;
            pa_all.srcNdMatrixStride = 0; pa_all.srcDValue = K;
            pa_all.dstNzC0Stride = BM; pa_all.dstNzNStride = 1; pa_all.dstNzMatrixStride = 0;
            AscendC::DataCopy(l1a_base, xGm[static_cast<uint64_t>(m0) * K], pa_all);
            set_mte2_mte1(5);
            wait_mte2_mte1(5);
        }

        AscendC::Nd2NzParams pa;
        pa.ndNum = 1; pa.nValue = cur_m; pa.dValue = BK_L1;
        pa.srcNdMatrixStride = 0; pa.srcDValue = K;
        pa.dstNzC0Stride = BM; pa.dstNzNStride = 1; pa.dstNzMatrixStride = 0;

        for (uint32_t nt = 0; nt < num_n_tiles; ++nt) {
            uint32_t n_local = nt * BN_CAP;
            uint32_t cur_bn = (n_local + BN_CAP <= my_n_total) ? BN_CAP : (my_n_total - n_local);
            uint64_t n0 = static_cast<uint64_t>(my_n_start + n_local);

            AscendC::Nd2NzParams pb;
            pb.ndNum = 1; pb.nValue = cur_bn; pb.dValue = BK_L1;
            pb.srcNdMatrixStride = 0; pb.srcDValue = K;
            pb.dstNzC0Stride = cur_bn; pb.dstNzNStride = 1; pb.dstNzMatrixStride = 0;

            bool already_pref = prefetched_first && (mt == 0) && (nt == 0);
            if (!already_pref) {
                for (uint32_t kt = 0; kt < pref_k; ++kt) {
                    uint64_t w_off = n0 * K + static_cast<uint64_t>(kt) * BK_L1;
                    AscendC::DataCopy(l1b_base[kt * L1B_SLOT_ELEMS], wGm[w_off], pb);
                    set_mte2_mte1(kt);
                }
            }

            if constexpr (!RESIDENT_L1A) {
                uint32_t a_pref = (num_k_l1 < 2) ? num_k_l1 : 2;
                for (uint32_t kt = 0; kt < a_pref; ++kt) {
                    uint64_t a_off = static_cast<uint64_t>(m0) * K + static_cast<uint64_t>(kt) * BK_L1;
                    AscendC::DataCopy(l1a_base[kt * L1A_SLOT_ELEMS], xGm[a_off], pa);
                    set_mte2_mte1(4 + kt);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);

            AscendC::LoadData2DParams la;
            la.repeatTimes = BK_L0 / 16; la.srcStride = BM / 16; la.sid = 0; la.dstGap = 0; la.ifTranspose = false; la.addrMode = 0;
            AscendC::LoadData2DParams lb;
            lb.startIndex = 0; lb.repeatTimes = (BK_L0 / 16) * (cur_bn / 16); lb.srcStride = 1; lb.sid = 0; lb.dstGap = 0; lb.ifTranspose = false; lb.addrMode = 0;
            AscendC::MmadParams mp;
            mp.m = BM; mp.n = cur_bn; mp.k = BK_L0; mp.unitFlag = 0; mp.cmatrixSource = false;

            for (uint32_t kt = 0; kt < num_k_l1; ++kt) {
                uint32_t b_slot = kt % L1B_STAGES;
                uint32_t a_slot = kt & 1;

                wait_mte2_mte1(b_slot);
                if constexpr (!RESIDENT_L1A) {
                    wait_mte2_mte1(4 + a_slot);
                }

                auto l1b_cur = l1b_base[b_slot * L1B_SLOT_ELEMS];
                auto l1a_cur = RESIDENT_L1A ? l1a_base[kt * L1A_SLOT_ELEMS] : l1a_base[a_slot * L1A_SLOT_ELEMS];

                for (uint32_t sub = 0; sub < NUM_SUB; sub += 2) {
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                    {
                        auto l1a_sub = l1a_cur[sub * BK_L0 * BM];
                        #pragma unroll
                        for (uint32_t mb = 0; mb < BM / 16; ++mb) {
                            la.startIndex = mb;
                            AscendC::LoadData(l0a_0[mb * BK_L0 * 16], l1a_sub, la);
                        }
                        AscendC::LoadData(l0b_0, l1b_cur[sub * BK_L0 * cur_bn], lb);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                    mp.cmatrixInitVal = (kt == 0 && sub == 0);
                    AscendC::Mmad(l0c, l0a_0, l0b_0, mp);
                    if ((BM / 16) * (cur_bn / 16) < 10) AscendC::PipeBarrier<PIPE_M>();
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
                    {
                        uint32_t sub1 = sub + 1;
                        auto l1a_sub1 = l1a_cur[sub1 * BK_L0 * BM];
                        #pragma unroll
                        for (uint32_t mb = 0; mb < BM / 16; ++mb) {
                            la.startIndex = mb;
                            AscendC::LoadData(l0a_1[mb * BK_L0 * 16], l1a_sub1, la);
                        }
                        AscendC::LoadData(l0b_1, l1b_cur[sub1 * BK_L0 * cur_bn], lb);
                    }
                    if (sub + 1 == NUM_SUB - 1) {
                        set_mte1_mte2(b_slot);
                        if constexpr (!RESIDENT_L1A) {
                            set_mte1_mte2(4 + a_slot);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                    mp.cmatrixInitVal = false;
                    AscendC::Mmad(l0c, l0a_1, l0b_1, mp);
                    if ((BM / 16) * (cur_bn / 16) < 10) AscendC::PipeBarrier<PIPE_M>();
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
                }

                wait_mte1_mte2(b_slot);
                if (kt + L1B_STAGES < num_k_l1) {
                    uint64_t w_off = n0 * K + static_cast<uint64_t>(kt + L1B_STAGES) * BK_L1;
                    AscendC::DataCopy(l1b_cur, wGm[w_off], pb);
                    set_mte2_mte1(b_slot);
                }

                if constexpr (!RESIDENT_L1A) {
                    wait_mte1_mte2(4 + a_slot);
                    if (kt + 2 < num_k_l1) {
                        uint64_t a_off = static_cast<uint64_t>(m0) * K + static_cast<uint64_t>(kt + 2) * BK_L1;
                        AscendC::DataCopy(l1a_cur, xGm[a_off], pa);
                        set_mte2_mte1(4 + a_slot);
                    }
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);

            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

            auto fixParams = AscendC::FixpipeParamsV220(cur_bn, cur_m, BM, N, false);
            fixParams.quantPre = QuantMode_t::F322F16;
            AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(
                yGm[static_cast<uint64_t>(m0) * N + n0], l0c, fixParams
            );

            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }
    }

    if (record_ts && bid == 0) record_ts_slot(ts_gm, 5);
}

template <bool ALLOW_HW_MIX_WAIT>
__aicore__ inline void dispatch_aic_linear(
    AscendC::TPipe& pipe,
    __gm__ uint8_t* xnorm_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ int64_t* ts_gm,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t pdl_mode,
    uint32_t record_ts
) {
    // Guard RESIDENT_L1A with K <= 4096 so K > 4096 safely streams L1A without overflowing 512 KB L1!
    if (M <= 16 && K <= 4096) {
        if (N <= 2560 && (K % 512 == 0)) {
            aic_linear_body<16, 512, 128, 3, 128, true, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            aic_linear_body<16, 256, 64, 3, 208, true, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_linear_body<16, 256, 64, 2, 256, true, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    } else if (M <= 32) {
        if (N <= 2560 && (K % 512 == 0)) {
            aic_linear_body<32, 512, 128, 3, 128, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            aic_linear_body<32, 256, 64, 3, 208, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_linear_body<32, 256, 64, 3, 256, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    } else if (M <= 64) {
        if (N <= 2560) {
            aic_linear_body<64, 256, 128, 4, 128, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            aic_linear_body<64, 256, 64, 3, 208, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_linear_body<64, 256, 64, 3, 256, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    } else {
        if (N <= 2560) {
            aic_linear_body<128, 256, 128, 4, 128, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            aic_linear_body<128, 256, 64, 3, 208, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_linear_body<128, 256, 64, 2, 256, false, ALLOW_HW_MIX_WAIT>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    }
}
