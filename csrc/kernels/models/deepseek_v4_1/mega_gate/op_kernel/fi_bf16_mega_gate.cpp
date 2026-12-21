#if __NPU_ARCH__ == 3510
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "lib/sort/topk.h"
#include "gate_plan.h"
#include <deep_gemm/mega_gate.hpp>
#else
#include "arch22/gate.h"
#endif

extern "C" __global__ __aicore__ void fi_bf16_mega_gate(GM_ADDR x, GM_ADDR weight, GM_ADDR mask, GM_ADDR bias,
                                                        GM_ADDR image_bias, GM_ADDR image_token_mask,
                                                        GM_ADDR fix_routing_mask, GM_ADDR to_physical_map,
                                                        GM_ADDR logical_count, GM_ADDR unmapped_topk_idx,
                                                        GM_ADDR force_random, GM_ADDR topk_idx, GM_ADDR topk_weights,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MegaGatePlan);
    GET_TILING_DATA(plan, tiling);
    if (plan.m == 0) return;
#if __NPU_ARCH__ == 3510
    using namespace deep_gemm;
    namespace layout = deep_gemm::mega_gate::layout;
    const uint32_t stride = aligned(uint32_t(plan.n), 16u);
    const uint32_t k = plan.k;
    const layout::KernelArgs<bfloat16_t> args{
        gm_ptr<bfloat16_t>{k, reinterpret_cast<uintptr_t>(x), k / plan.splits},
        gm_ptr<bfloat16_t>{k, reinterpret_cast<uintptr_t>(weight), k / plan.splits},
        gm_ptr<float>{stride * plan.splits, reinterpret_cast<uintptr_t>(workspace), stride},
        static_cast<uint32_t>(plan.m),
        {reinterpret_cast<__gm__ float*>(bias), reinterpret_cast<__gm__ float*>(image_bias),
         reinterpret_cast<__gm__ bool*>(image_token_mask), reinterpret_cast<__gm__ bool*>(mask),
         reinterpret_cast<__gm__ bool*>(fix_routing_mask), reinterpret_cast<__gm__ int32_t*>(to_physical_map),
         reinterpret_cast<__gm__ int32_t*>(logical_count), reinterpret_cast<__gm__ int64_t*>(topk_idx),
         reinterpret_cast<__gm__ int64_t*>(unmapped_topk_idx), reinterpret_cast<__gm__ float*>(topk_weights),
         reinterpret_cast<__gm__ bool*>(force_random), static_cast<uint64_t>(plan.t),
         static_cast<uint32_t>(plan.mapWidth), static_cast<uint32_t>(plan.rank), plan.scale}};
    deep_gemm::mega_gate::mega_gate_impl(args, plan);
#else
    // The CANN package prologue passes the user region after the library workspace.
    auto logits = reinterpret_cast<__gm__ float*>(workspace);
    Extra e{reinterpret_cast<__gm__ float*>(image_bias), image_token_mask, fix_routing_mask, force_random,
            reinterpret_cast<__gm__ int64_t*>(unmapped_topk_idx)};
    auto physical = reinterpret_cast<__gm__ int32_t*>(to_physical_map);
    auto count = logical_count;
    auto ids = reinterpret_cast<__gm__ int64_t*>(topk_idx);
    auto weights = reinterpret_cast<__gm__ float*>(topk_weights);
    auto a = reinterpret_cast<__gm__ bfloat16_t*>(x);
    auto b = reinterpret_cast<__gm__ bfloat16_t*>(weight);
    auto offset = reinterpret_cast<__gm__ float*>(bias);
    if (plan.wave > 0) {
        if ASCEND_IS_AIC {
            SplitCube(plan, a, b, logits, GetSysWorkSpacePtr());
        }
        if ASCEND_IS_AIV {
            if (plan.m <= 16 && plan.n == 384 && plan.cores == 12 && plan.wave >= plan.m && plan.selectBytes &&
                offset && physical && !mask && !e.image && !e.fixed && !e.random && !e.logical && (plan.options & 16)) {
                DirectRow(plan, logits, offset, physical, count, ids, weights);
                return;
            }
            SplitVector(plan, logits, offset, mask, physical, count, ids, weights, e);
        }
    } else {
        if ASCEND_IS_AIC {
            if (FullDomain(plan)) {
                RunFull(plan, a, b, logits);
            } else
                RunCube(plan, a, b, logits, GetSysWorkSpacePtr());
        }
        if ASCEND_IS_AIV {
            RunVector(plan, logits, offset, mask, physical, count, ids, weights, e);
        }
    }
#endif
}
