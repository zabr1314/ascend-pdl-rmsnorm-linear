#include "common_v6.h"

extern "C" __global__ __aicore__ void mix_v6_kernel(
    __gm__ uint8_t* x_ptr,
    __gm__ uint8_t* gamma_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* xnorm_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* aiv_done_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ uint8_t* ts_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float eps,
    uint32_t record_ts
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::TPipe pipe;
    __gm__ int64_t* ts_gm = reinterpret_cast<__gm__ int64_t*>(ts_ptr);

    if ASCEND_IS_AIV {
        // Inside FFTS+ MIX: HW SyncAll<true>() on all 40 AIVs + native CrossCoreSetFlag<0x2, PIPE_MTE3>(6) (ZERO GM flags!)
        aiv_rmsnorm_body<true>(
            pipe, x_ptr, gamma_ptr, xnorm_ptr, flags_ptr, aiv_done_ptr, err_ptr, ts_gm,
            AscendC::GetBlockIdx(), AscendC::GetBlockNum() * 2,
            M, K, eps, 1, record_ts
        );
    }

    if ASCEND_IS_AIC {
        // pdl_mode=2: prefetches W at t=0, then waits on native HW CrossCoreWaitFlag(6) (ZERO GM polling / gm_dcci!)
        dispatch_aic_linear<true>(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, 2, record_ts);
    }
}

extern "C" __global__ __aicore__ void empty_mix_kernel() {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
}

extern "C" __global__ __aicore__ void empty_mix_syncall_false_kernel() {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SyncAll<false>();
}

extern "C" __global__ __aicore__ void empty_mix_hw_ccflag_kernel() {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(MIX_AIV_TO_AIC_FLAG);
    }
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag(MIX_AIV_TO_AIC_FLAG);
    }
}

extern "C" void launch_mix_v6(
    uint32_t blockDim, void* stream,
    void* x_ptr, void* gamma_ptr, void* w_ptr, void* xnorm_ptr, void* y_ptr,
    void* flags_ptr, void* aiv_done_ptr, void* err_ptr, void* ts_ptr,
    uint32_t M, uint32_t N, uint32_t K, float eps, uint32_t record_ts
) {
    mix_v6_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_ptr), reinterpret_cast<uint8_t*>(gamma_ptr),
        reinterpret_cast<uint8_t*>(w_ptr), reinterpret_cast<uint8_t*>(xnorm_ptr),
        reinterpret_cast<uint8_t*>(y_ptr), reinterpret_cast<uint8_t*>(flags_ptr),
        reinterpret_cast<uint8_t*>(aiv_done_ptr), reinterpret_cast<uint8_t*>(err_ptr),
        reinterpret_cast<uint8_t*>(ts_ptr), M, N, K, eps, record_ts
    );
}

extern "C" void launch_empty_mix(uint32_t blockDim, void* stream) {
    empty_mix_kernel<<<blockDim, nullptr, stream>>>();
}

extern "C" void launch_empty_mix_syncall_false(uint32_t blockDim, void* stream) {
    empty_mix_syncall_false_kernel<<<blockDim, nullptr, stream>>>();
}

extern "C" void launch_empty_mix_hw_ccflag(uint32_t blockDim, void* stream) {
    empty_mix_hw_ccflag_kernel<<<blockDim, nullptr, stream>>>();
}
