# mega_gdn_prefill

## 产品支持情况

Ascend910B（A2）和 Ascend910C（A3）共用 arch22 CATLASS 实现，chunk size 固定为 32。支持以下模型组合，两个 head dim 均为 128。

| 模型 | H | K | V |
| --- | --- | --- | --- |
| 35B | 2048 | 16 | 32 |
| 397B | 4096 | 2 | 8 |
| 27B | 5120 | 8 | 24 |

## 功能说明

对 packed BF16 输入依次执行输入投影、宽度为 4 的因果卷积、gated delta 递推、门控 RMS 归一化和输出投影。

## 函数原型

```python
flashinfer.qwen.mega_gdn_prefill(
    x,
    qkvz_weight,
    qkvz_scale,
    ba_weight,
    ba_scale,
    conv_weight,
    a_log,
    dt_bias,
    gated_norm_weight,
    out_proj_weight,
    out_proj_scale,
    conv_cache,
    ssm_cache,
    state_indices,
    has_initial_state,
    query_start_loc,
    *,
    num_k_heads,
    num_v_heads,
    qkvz_layout="flat",
    eps=1e-6,
    out=None,
    validate_request_metadata=True,
    backend=None,
    kernel_id=None,
)
```

## 参数说明

- `x[T,H]` 为 BF16，T 为本次调用的 token 总数。所有输入张量须位于同一 NPU，并使用连续 ND 布局。
- QKVZ、BA 和输出投影可独立选择 BF16 或 INT8。BF16 权重排列为 `[out,in]`，对应 scale 传 `None`。INT8 权重排列为 `[in,out]`，对应 scale 为按输出通道排列的 BF16 张量。`qkvz_layout` 支持 `flat` 和 `interleaved`。
- N 为本次 prefill 的非空请求数。`query_start_loc[N+1]` 为 INT32，从 0 严格递增到 T。`state_indices[N]` 为 INT32，指定互异的 cache 行。`has_initial_state[N]` 为 BOOL，表示各请求是否带有历史状态。ACLNN tiling 需要在 host 读取请求元数据，当前入口不支持图捕获。

## 输出说明

返回与 `x` 同形状的 BF16 attention。可通过 `out=` 提供连续 BF16 ND 输出。算子原地更新选中行的 BF16 `conv_cache[M,L,(2*K+V)*128]` 的前三个历史位置，以及 FP32 `ssm_cache[M,V,128,128]`。L 至少为 3。

## 实现

[公共入口](../../../../flashinfer/operators/models/qwen/mega_gdn_prefill/entry.py) 与 [kernel 和 tiling](../../../../csrc/kernels/models/qwen/mega_gdn_prefill/) 对应。kernel 与 CPU 标杆移植自 [flashserve/flash-linear-attention-npu PR #833](https://github.com/flashserve/flash-linear-attention-npu/pull/833) 的 A2/A3 chunk32 开发版本。

使用 wheel 时，须在进程第一次执行 NPU 算子之前准备当前 SoC 的 vendor 搜索路径。CANN 初始化时会缓存该路径。见[原生产物与执行](../../../ascendc_aot.md#原生产物与执行)。

## 数值验证

[公开接口验收](../../../../tests/operators/models/qwen/test_mega_gdn_prefill.py) 覆盖三组模型，并对混合冷暖请求的 attention、卷积状态和递归状态执行[双标杆比对](../../../../flashinfer/operators/models/qwen/mega_gdn_prefill/reference.py)。
