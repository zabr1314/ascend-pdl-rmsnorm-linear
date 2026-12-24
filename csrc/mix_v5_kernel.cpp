#include "common_v5.h"

extern "C" __global__ __aicore__ void mix_v5_kernel(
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
        // Inside FFTS+ MIX: HW SyncAll<true>() on AIV (0.3 us!) + 1-shot 1280B flag publish!
        aiv_rmsnorm_body<true>(
            pipe, x_ptr, gamma_ptr, xnorm_ptr, flags_ptr, aiv_done_ptr, err_ptr, ts_gm,
            AscendC::GetBlockIdx(), AscendC::GetBlockNum() * 2,
            M, K, eps, 1, record_ts
        );
    }

    if ASCEND_IS_AIC {
        // Prefetches W at t=0, backoff-polls & self-clears own flag[bid] without stalling MTE2!
        dispatch_aic_linear(pipe, xnorm_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, 1, record_ts);
    }
}

extern "C" void launch_mix_v5(
    uint32_t blockDim, void* stream,
    void* x_ptr, void* gamma_ptr, void* w_ptr, void* xnorm_ptr, void* y_ptr,
    void* flags_ptr, void* aiv_done_ptr, void* err_ptr, void* ts_ptr,
    uint32_t M, uint32_t N, uint32_t K, float eps, uint32_t record_ts
) {
    mix_v5_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_ptr), reinterpret_cast<uint8_t*>(gamma_ptr),
        reinterpret_cast<uint8_t*>(w_ptr), reinterpret_cast<uint8_t*>(xnorm_ptr),
        reinterpret_cast<uint8_t*>(y_ptr), reinterpret_cast<uint8_t*>(flags_ptr),
        reinterpret_cast<uint8_t*>(aiv_done_ptr), reinterpret_cast<uint8_t*>(err_ptr),
        reinterpret_cast<uint8_t*>(ts_ptr), M, N, K, eps, record_ts
    );
}
