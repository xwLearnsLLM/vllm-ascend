# flash_kda

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

面向 GLM 模型的融合 Chunk-32 Kimi Delta Attention（KDA）前向算子，返回 `(attn_out, final_state)` 两个张量。

- 固定面向模型形状：`B=1`、`H in {4, 8}`、`K=V=128`、`1 <= T <= 131072`。
- `q`/`k`/`v`/`attn_out` 为 BF16，`g`/`beta`/`a_log`/`dt_bias`/`initial_state`/`final_state` 为 FP32，`cu_seqlens` 为 INT64；内部采用 FP32 累加。
- 核内融合完成 `q`/`k` L2 归一化（`epsilon=1e-6`）、`beta` Sigmoid、safe-gate 衰减 `lower_bound * sigmoid(exp(a_log) * (g + dt_bias))`、Chunk-32 因果三角求解与递推状态更新。
- 支持可选变长打包边界 `cu_seqlens`（严格递增、`cu_seqlens[0]=0`、`cu_seqlens[-1]=T`）与任意非 32 对齐尾块。
- 支持可选初态 `initial_state` 与末态导出 `output_final_state`，支持 KV（`[Nseq, H, 128, 128]`）和 VK（`state_v_first=True`）两种状态布局。
- 支持可选前缀缓存快照导出 `checkpoint_offsets` / `checkpoint_output`（须成对传入，与 `output_final_state` 相互独立）：每条序列可指定 `0`（不保存，跳过写回）或 32-token 对齐的偏移量 `0 < offset <= seq_len`，按与 `final_state` 相同的 FP32 形状和 `state_v_first` 布局原地写入 `checkpoint_output`。
- 默认 `output_final_state=False` 时，`final_state` 返回形状为 `(0,)` 的空 FP32 张量；启用后返回 `[Nseq, H, 128, 128]`。
- 输入与用户 `out` 必须连续且物理存储为 ND；四维 TorchNPU 张量调用前可用 `torch_npu.npu_format_cast(tensor, 2)` 显式准备 ND 格式。

A2/A3 使用相同公共接口、arch22 源码与 runner，各自的包携带各自的冻结原生产物；A3 真机数值未验证。

## 函数原型

```text
flashinfer.glm.flash_kda(
    q,
    k,
    v,
    g,
    beta,
    a_log,
    dt_bias,
    *,
    initial_state=None,
    cu_seqlens=None,
    checkpoint_offsets=None,
    checkpoint_output=None,
    scale=0.08838834764831845,
    lower_bound=-5.0,
    epsilon=1e-6,
    state_v_first=False,
    output_final_state=False,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    use_qk_l2norm_in_kernel=True,
    safe_gate=True,
    allow_neg_eigval=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.glm.flash_kda`。该算子归 GLM 模型所有，只装在 `flashinfer.glm` 下，不进 `flashinfer` 顶层。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 必选 | bfloat16 | `[1, T, H, 128]` |
| `k` | 必选 | bfloat16 | `[1, T, H, 128]` |
| `v` | 必选 | bfloat16 | `[1, T, H, 128]` |
| `g` | 必选 | float32 | `[1, T, H, 128]` |
| `beta` | 必选 | float32 | `[1, T, H]` |
| `a_log` | 必选 | float32 | `[H]` |
| `dt_bias` | 必选 | float32 | `[H * 128]` |
| `initial_state` | 可选 | float32 | `[Nseq, H, 128, 128]` |
| `cu_seqlens` | 可选 | int64 | `[Nseq + 1]`，严格递增且起止为 `0` 与 `T` |
| `checkpoint_offsets` | 可选 | int64 | `[Nseq]`，每条序列取 `0` 或 32-token 对齐的 `(0, seq_len]`，须与 `checkpoint_output` 成对传入 |
| `checkpoint_output` | 可选 | float32 | `[Nseq, H, 128, 128]`，原地写入快照缓冲，遵循 `state_v_first`；`offset=0` 对应序列不写回 |
| `scale` | 可选 | float64 | 默认 `0.08838834764831845`（`1 / sqrt(128)`） |
| `lower_bound` | 可选 | float64 | 默认 `-5.0`，取值区间 `[-5.0, 0.0)` |
| `epsilon` | 可选 | float64 | 默认 `1e-6` |
| `state_v_first` | 可选 | bool | 默认 `False`（KV 布局）；`True` 为 VK 布局 |
| `output_final_state` | 可选 | bool | 默认 `False` |
| `use_gate_in_kernel` | 可选 | bool | 默认 `True`，当前仅支持 `True`（核内计算门控衰减） |
| `use_beta_sigmoid_in_kernel` | 可选 | bool | 默认 `True`，当前仅支持 `True`（核内对 `beta` 做 sigmoid） |
| `use_qk_l2norm_in_kernel` | 可选 | bool | 默认 `True`，当前仅支持 `True`（核内对 Q、K 做 L2 归一化） |
| `safe_gate` | 可选 | bool | 默认 `True`，当前仅支持 `True`（用 `lower_bound` 限制衰减范围） |
| `allow_neg_eigval` | 可选 | bool | 默认 `False`，当前仅支持 `False`（使用 `sigmoid(beta)`，不乘 2） |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `attn_out` | bfloat16 | `[1, T, H, 128]` |
| `final_state` | float32 | `(0,)`（关闭时）或 `[Nseq, H, 128, 128]`（开启时） |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T` | `[1, 131072]` | `1` |
| `H` | `[4, 8]` | `4` |
| `HD` | `[512, 1024]` | `512` |
| `S` | `[1, 131072]` | `1` |
| `C` | `[2, 131073]` | `1` |

## dtype 组合

共 1 组，不在表内的组合会被能力检查拒绝。列顺序为 `q`、`k`、`v`、`g`、`beta`、`a_log`、`dt_bias`、`initial_state`、`cu_seqlens`、`checkpoint_offsets`、`attn_out`、`final_state`、`checkpoint_output`。

```text
  bfloat16, bfloat16, bfloat16, float32, float32, float32, float32, float32, int64, int64, bfloat16, float32, float32
```

## 调用示例

```python
attn_out, final_state = flashinfer.glm.flash_kda(
    q, k, v, g, beta, a_log, dt_bias,
    initial_state=initial_state,
    cu_seqlens=cu_seqlens,
    lower_bound=-5.0,
    output_final_state=True,
    backend="ascendc",
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/glm/flash_kda/native/Ascend910B` | aot | 禁止 |
| `ascendc/glm/flash_kda/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/models/glm/flash_kda`，算子类型 `FiGlmFlashKda`，工作区上界 268435456 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../../flashinfer/operators/models/glm/flash_kda/cases.py)，脚本是 [`test_flash_kda.py`](../../../../tests/operators/models/glm/test_flash_kda.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `attn_out` | 0.02 | 0.03 |
| `final_state` | 0.01 | 0.02 |

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../../tests/README.md#怎么跑)。
