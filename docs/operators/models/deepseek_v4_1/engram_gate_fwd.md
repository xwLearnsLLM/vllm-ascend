# engram_gate_fwd

## 产品支持情况

Ascend950（A5）。后端为 `tilelang`，调用时 JIT 编译。未声明图捕获能力。

## 功能说明

Engram 门控前向。逐 token、逐 head 对 hidden state 与其 key 分别做 RMSNorm，取加权点积，经钳位的带符号开方和 sigmoid 得到门控值，再把门控后的 value 加回 hidden state。

归一化只服务于门控：残差走的是原始 hidden state，不是归一化后的。

- `weight_xk_fused` 本身已是 hidden 与 embedding 两个 RMSNorm 权重的乘积（名字即此意），本算子不负责融合。
- `kv` 的中间轴是 `hc_mult + 1`：前 4 个是各 head 的 key，最后 1 个是所有 head 共享的 value。
- `weight_value` 可选；提供时 value 分支同时做归一化与缩放，`rstd_kv` 多出一列存 value 的 rstd。`gate_score` 始终不含 value 归一化的缩放。
- `image_token_mask` 可选；被选中的 token 直接透传 hidden state，不走门控，其统计量不写入。
- 输入必须连续、物理 ND。`eps` 与 `clamp_value` 要求有限浮点数，`clamp_value` 是 `|normalized_dot|` 的下界，不能为负。

## 函数原型

```text
flashinfer.deepseek_v4_1.engram_gate_fwd(
    hidden_states,
    kv,
    weight_xk_fused,
    eps,
    clamp_value,
    *,
    weight_value=None,
    image_token_mask=None,
    save_for_backward=True,
    out=None,
    backend=None,
    kernel_id=None,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

| 参数 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `hidden_states` | `[T,4,H]` | bfloat16 或 float32 | 残差加在它上面 |
| `kv` | `[T,5,H]` | bfloat16 | 前 4 列是 key，第 5 列是共享 value |
| `weight_xk_fused` | `[4,H]` | float32 | 已融合的 hidden × embedding RMSNorm 权重 |
| `eps` | 标量 | float | RMSNorm 的 epsilon，有限数 |
| `clamp_value` | 标量 | float | `|normalized_dot|` 的下界，非负有限数 |
| `weight_value` | 可选 `[H]` | bfloat16 或 float32 | 提供则 value 分支做归一化与缩放 |
| `image_token_mask` | 可选 `[T]` | bool | 置位的 token 透传，不走门控 |
| `save_for_backward` | 标量 | bool | 是否写出后四个统计量 |

`out=hidden_states` 即上游的 in-place 模式，仅在 `save_for_backward=False` 时成立：反向要读的 hidden state 会被就地写坏。

## 输出说明

| 输出 | 形状 | dtype |
| --- | --- | --- |
| `output` | `[T,4,H]` | 同 `hidden_states` |
| `dot` | `[T,4]` | float32 |
| `gate_score` | `[T,4]` | float32 |
| `rstd_x` | `[T,4]` | float32 |
| `rstd_kv` | `[T,4]` 或 `[T,5]` | float32 |

`rstd_kv` 在提供 `weight_value` 时多一列，存 value 的 rstd。

`save_for_backward=False` 时，后四个输出保持输出位但塌缩为秩 1 空张量 `(0,)`；上游返回 `None`，带类型的 schema 不能。

被 `image_token_mask` 选中的 token，其四个统计量不被 kernel 写入，测试侧由 `comparison_mask` 排除，调用方不应读取。

## 维度约束

| 维度 | 范围 | 说明 |
| --- | --- | --- |
| `T` | ≥ 0 | token 数；为 0 时 runner 直接返回 |
| `hc_mult` | 固定 4 | kernel 内断言，并据此划分 head 分组 |
| `H` | 128..8192，128 的倍数 | 向量指令一次取 64 个元素，kernel 保留两个累加器 |

## dtype 组合

`hidden_states` 为 bfloat16 或 float32，`kv` 固定 bfloat16，`weight_xk_fused` 固定 float32，`weight_value` 为 bfloat16 或 float32，`image_token_mask` 为 bool。五个输出中后四个固定 float32。

## 调用示例

```python
output, dot, gate_score, rstd_x, rstd_kv = flashinfer.deepseek_v4_1.engram_gate_fwd(
    hidden_states, kv, weight_xk_fused, 1e-6, 1e-4,
    weight_value=weight_value, save_for_backward=True, backend="tilelang",
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `tilelang/deepseek/engram_gate_fwd/Ascend950` | jit | 不可用 |

设备 kernel 在 [`flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/kernels.py`](../../../../flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/kernels.py)，移植自 deepseek-ai/TileKernels（MIT，Copyright (c) 2026 DeepSeek）。runner 从设备属性读取向量核数，不依赖 `tile_kernels` 包。

依赖可选的 `tilelang`（`pyproject.toml` 的 `tilelang` extra）；`FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。runner 按全部特化参数缓存已编译 kernel，`eps` 与 `clamp_value` 也在键内：它们被编进生成代码。

## 数值验证

样例与容差在 [`cases.py`](../../../../flashinfer/operators/models/deepseek_v4_1/engram_gate_fwd/cases.py)，脚本是 [`test_engram_gate_fwd.py`](../../../../tests/operators/models/deepseek/test_engram_gate_fwd.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `output` | 0.02 | 0.02 |
| `dot` | 4e-6 | 1e-4 |
| `gate_score` | 1e-6 | 1e-5 |
| `rstd_x` | 6e-6 | 1e-5 |
| `rstd_kv` | 8e-6 | 1e-5 |

`hidden_states` 为 float32 时 `output` 收紧为 atol 2e-6 / rtol 1e-5；四个统计量无论 hidden dtype 都在 float32 上累加，容差不随之变化。上表约为 Ascend950 实测误差的十倍。

脚本不取 `aot_runtime`：该 fixture 会设 `FLASHINFER_NPU_JIT_DISABLE=1`，使调用时编译的后端不可用。

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../../tests/README.md#怎么跑)。
