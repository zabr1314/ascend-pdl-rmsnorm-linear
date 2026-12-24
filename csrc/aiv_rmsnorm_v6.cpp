#include "common_v6.h"

extern "C" __global__ __aicore__ void aiv_rmsnorm_v6_kernel(
    __gm__ uint8_t* x_ptr,
    __gm__ uint8_t* gamma_ptr,
    __gm__ uint8_t* xnorm_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* aiv_done_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ uint8_t* ts_ptr,
    uint32_t M,
    uint32_t K,
    float eps,
    uint32_t publish_flags,
    uint32_t record_ts
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    aiv_rmsnorm_body<false>(
        pipe, x_ptr, gamma_ptr, xnorm_ptr, flags_ptr, aiv_done_ptr, err_ptr,
        reinterpret_cast<__gm__ int64_t*>(ts_ptr),
        AscendC::GetBlockIdx(), AscendC::GetBlockNum(),
        M, K, eps, publish_flags, record_ts
    );
}

extern "C" __global__ __aicore__ void empty_aiv_kernel() {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
}

extern "C" void launch_aiv_v6(
    uint32_t blockDim, void* stream,
    void* x_ptr, void* gamma_ptr, void* xnorm_ptr, void* flags_ptr, void* aiv_done_ptr, void* err_ptr, void* ts_ptr,
    uint32_t M, uint32_t K, float eps, uint32_t publish_flags, uint32_t record_ts
) {
    aiv_rmsnorm_v6_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_ptr), reinterpret_cast<uint8_t*>(gamma_ptr),
        reinterpret_cast<uint8_t*>(xnorm_ptr), reinterpret_cast<uint8_t*>(flags_ptr),
        reinterpret_cast<uint8_t*>(aiv_done_ptr), reinterpret_cast<uint8_t*>(err_ptr),
        reinterpret_cast<uint8_t*>(ts_ptr), M, K, eps, publish_flags, record_ts
    );
}

extern "C" void launch_empty_aiv(uint32_t blockDim, void* stream) {
    empty_aiv_kernel<<<blockDim, nullptr, stream>>>();
}
