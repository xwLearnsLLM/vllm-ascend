# mixed_quant_sparse_flash_mla

## 产品支持情况

Ascend950DT（A5）。后端为 `catlass_dsl`，声明为 `CAPTURE_SAFE`（支持 `torch.npu.graph` 捕获与回放）。

## 功能说明

DeepSeek V4.1 混合量化稀疏 MLA 注意力算子，直接消费分页量化 KV 记录：

- **SWA（仅原始窗口分支）**：仅传入 `ori_kv`（528 B FP8 group32 分页记录）与 `ori_block_table`，省略 `cmp_kv` / `cmp_sparse_indices`。
- **CSA（原始窗口 + 压缩稀疏分支）**：同时传入 `ori_kv`（528 B）与 `cmp_kv`（288 B FP4 group16 分页记录）及 `cmp_sparse_indices`，覆盖 Prefill、Decode 与 MTP Draft（`ori_mask_mode=4` 且支持 `ori_win_right > 0` 非因果窗口）。
- **输出**：返回 `(out, lse)`；`out` 与 `q` 同形状（BF16/FP16），`lse` 默认为空张量 `(0,)`，当 `return_softmax_lse=True` 时返回 `[T, H]` FP32 标准 log-sum-exp（含 sink）。

## 函数原型

```python
out, lse = flashinfer.deepseek_v41.mixed_quant_sparse_flash_mla(
    q,
    ori_kv,
    cmp_kv=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    cmp_topk_length=None,
    sinks=None,
    *,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=None,
    return_softmax_lse=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.deepseek_v41.mixed_quant_sparse_flash_mla`。该算子归 DeepSeek V4.1 模型所有，只装在 `flashinfer.deepseek_v41` 下，不进 `flashinfer` 顶层。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 必选 | bfloat16, float16 | `TND`：`[T, H, 512]`；`BSND`：`[B, S, H, 512]`，`1 <= H <= 128`，`1 <= T <= 16384` |
| `ori_kv` | 必选 | uint8 | `PA_BBND`：`[OriPages, Page, 1, 528]`（支持首轴非连续）；`TND`：`[Rows, 1, 528]`；`BSND`：`[B, S_kv, 1, 528]` |
| `cmp_kv` | 可选 | uint8 | `PA_BBND`：`[CmpPages, Page, 1, 288]`（支持首轴非连续）；`TND`/`BSND` 同上布局，末尾为 `288`；省略时走 SWA |
| `cmp_sparse_indices` | 可选 | int32 | `[T, topk]`；传入 `cmp_kv` 时必选（CSA 路径），未传 `cmp_kv` 时须为 `None` |
| `ori_block_table` | 可选 | int32 | `[B, OriBlockPages]`；`layout_kv="PA_BBND"` 时必选 |
| `cmp_block_table` | 可选 | int32 | `[B, CmpBlockPages]`；`layout_kv="PA_BBND"` 且传入 `cmp_kv` 时必选 |
| `cu_seqlens_q` | 可选 | int32 | `[B + 1]`；`layout_q="TND"` 时需提供 `cu_seqlens_q` 或 `seqused_q` |
| `cu_seqlens_ori_kv` | 可选 | int32 | `[B + 1]` |
| `cu_seqlens_cmp_kv` | 可选 | int32 | `[B + 1]` |
| `seqused_q` | 可选 | int32 | `[B]` |
| `seqused_ori_kv` | 可选 | int32 | `[B]`；`layout_kv="PA_BBND"` 时必选 |
| `seqused_cmp_kv` | 可选 | int32 | `[B]`；`layout_kv="PA_BBND"` 且传入 `cmp_kv` 时必选 |
| `cmp_residual_kv` | 可选 | — | 保留参数（当前须为 `None`） |
| `cmp_topk_length` | 可选 | int32 | `[T]`，每个 query token 的有效 top-k 长度 |
| `sinks` | 可选 | float32 | `[H]`，逐 head attention sink 偏置 |
| `cmp_ratio` | 可选 | int | 压缩步长倍率，默认 `1` |
| `ori_mask_mode` | 可选 | int | `0`、`3` 或 `4`，默认 `0` |
| `cmp_mask_mode` | 可选 | int | `0`、`3` 或 `4`，默认 `0`；未传 `cmp_kv` 时须为 `0` |
| `ori_win_left` | 可选 | int | 原始分支左窗口大小，默认 `-1` |
| `ori_win_right` | 可选 | int | 原始分支右窗口大小，默认 `-1`（Draft 支持 `ori_win_right > 0`） |
| `layout_q` | 可选 | str | `"TND"` 或 `"BSND"`，默认 `"TND"` |
| `layout_kv` | 可选 | str | `"PA_BBND"`、`"TND"` 或 `"BSND"`，默认 `"PA_BBND"` |
| `softmax_scale` | 可选 | float / None | softmax 缩放因子；`None` 时取默认缩放 |
| `return_softmax_lse` | 可选 | bool | 是否返回标准 log-sum-exp，默认 `False` |

## 输出说明

| 输出名 | dtype | 形状 | 说明 |
| --- | --- | --- | --- |
| `attention_out` | 同 `q`（bfloat16 / float16） | 同 `q` | 注意力输出 |
| `softmax_lse` | float32 | `return_softmax_lse=True` 时为 `[T, H]`（`BSND` 为 `[B * S, H]`），否则为 `(0,)` | 标准 log-sum-exp（含 sink） |

## 实现

| kernel_id | 后端 | 目标 SoC | 图捕获 |
| --- | --- | --- | --- |
| `catlass_dsl/deepseek_v41/mixed_quant_sparse_flash_mla/Ascend950` | `catlass_dsl` | `Ascend950` | `CAPTURE_SAFE` |

## 数值验证

见 [`tests/operators/models/deepseek_v41/test_mixed_quant_sparse_flash_mla.py`](../../../../tests/operators/models/deepseek_v41/test_mixed_quant_sparse_flash_mla.py)。
