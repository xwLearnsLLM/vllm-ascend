# engram_gate_fwd

Engram 门控前向算子：逐 token、逐 head 对 hidden state 与其 key 做 RMSNorm，取加权点积，经钳位的带符号开方和 sigmoid 得到门控值，再把门控后的 value 加回 hidden state。

**支持模型：**
- DeepseekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

## 接口

```python
from flashinfer.deepseek_v4_1 import engram_gate_fwd

output, dot, gate_score, rstd_x, rstd_kv = engram_gate_fwd(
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
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。

**RMSNorm 与加权点积。** 对隐藏状态 $x$、key $k$ 和融合权重 $w$ 计算逐 head 的归一化点积：

$$
\mathrm{rstd}_x=\left(\frac{1}{H}\sum_{d=0}^{H-1}x_d^2+\epsilon\right)^{-1/2},\qquad
\mathrm{rstd}_k=\left(\frac{1}{H}\sum_{d=0}^{H-1}k_d^2+\epsilon\right)^{-1/2},
$$

$$
\mathrm{dot}=\sum_{d=0}^{H-1}x_d w_d k_d,\qquad
\mathrm{normalized}=H^{-1/2}\,\mathrm{dot}\,\mathrm{rstd}_x\mathrm{rstd}_k.
$$

**门控计算。** 对归一化点积取绝对值下界钳位后恢复符号，再经 sigmoid 得到门控值：

$$
\mathrm{gate\_score}=\sigma\left(\operatorname{sign}(\mathrm{normalized})
\sqrt{\max(|\mathrm{normalized}|,\texttt{clamp\_value})}\right).
$$

**Value 分支与残差回加。** 未提供 `weight_value` 时直接使用 value；提供时同时做 RMSNorm 与缩放：

$$
y=x+\mathrm{gate\_score}\cdot v,
$$

$$
\mathrm{rstd}_v=\left(\frac{1}{H}\sum_{d=0}^{H-1}v_d^2+\epsilon\right)^{-1/2},\qquad
y=x+\mathrm{gate\_score}\cdot\mathrm{rstd}_v\cdot\texttt{weight\_value}\cdot v.
$$

被 `image_token_mask` 选中的 token 直接透传 $x$，四个统计量不写入。

**伪代码如下：**

```text
def engram_gate_fwd(hidden_states, kv, weight_xk_fused, eps, clamp_value, *,
                    weight_value=None, image_token_mask=None,
                    save_for_backward=True, out=None, backend=None,
                    kernel_id=None):
    rstd_x = rsqrt(mean(hidden_states ** 2, dim=-1) + eps)
    rstd_k = rsqrt(mean(kv[:, :C, :] ** 2, dim=-1) + eps)
    dot = sum(hidden_states * weight_xk_fused * kv[:, :C, :], dim=-1)
    normalized = dot * rstd_x * rstd_k * H ** -0.5
    gate_score = sigmoid(sign(normalized) * sqrt(max(abs(normalized), clamp_value)))
    if weight_value is None:
        output = hidden_states + gate_score[:, :, None] * kv[:, C, :][:, None, :]
        rstd_kv = rstd_k
    else:
        rstd_v = rsqrt(mean(kv[:, C, :] ** 2, dim=-1) + eps)
        output = hidden_states + (
            gate_score * rstd_v
        )[:, :, None] * weight_value * kv[:, C, :][:, None, :]
        rstd_kv = concat(rstd_k, rstd_v[:, None])
    if image_token_mask is not None:
        output[image_token_mask] = hidden_states[image_token_mask]
    return output, dot, gate_score, rstd_x, rstd_kv
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token 数 | 由 `hidden_states.shape[0]` 推导，`T ≥ 0` |
| `C` | head 分组数 `hc_mult` | 常量 `4` |
| `H` | 隐藏维度 | `128 ≤ H ≤ 8192`，且为 `128` 的倍数 |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `hidden_states` | `[T, C, H]` | bfloat16 / float32 | ND | 残差加在它上面 |
| `kv` | `[T, C+1, H]` | bfloat16 | ND | 前 `C` 列是 key，最后一列是所有 head 共享的 value |
| `weight_xk_fused` | `[C, H]` | float32 | ND | 已融合的 hidden × embedding RMSNorm 权重 |
| `weight_value` | `[H]`（可选） | bfloat16 / float32 | ND | 提供时 value 分支同时做归一化与缩放 |
| `image_token_mask` | `[T]`（可选） | bool | ND | 置位的 token 直接透传，不走门控 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `output` | `[T, C, H]` | 同 `hidden_states` | ND | 门控后的残差输出 |
| `dot` | `[T, C]` | float32 | ND | 归一化前的加权点积 |
| `gate_score` | `[T, C]` | float32 | ND | sigmoid 门控值，不含 value 归一化缩放 |
| `rstd_x` | `[T, C]` | float32 | ND | hidden 分支 RMSNorm 倒数 |
| `rstd_kv` | `[T, C]` 或 `[T, C+1]` | float32 | ND | key 的 RMSNorm 倒数；提供 `weight_value` 时附加 value 的一列 |

`save_for_backward=False` 时，后四个输出保持输出位但塌缩为形状 `(0,)` 的空张量。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `eps` | float64 | 必选 | 有限浮点数 |
| `clamp_value` | float64 | 必选 | 非负有限浮点数，作为 `|dot|` 的下界 |
| `save_for_backward` | bool | `True` | 为 `False` 时后四个统计量塌缩为空张量 |
| `out` | tuple / Tensor | `None` | 可按输出顺序提供预分配输出；`out=hidden_states` 仅允许在 `save_for_backward=False` 时使用 |
| `backend` | str | `None` | 当前后端为 `tilelang` |
| `kernel_id` | str | `None` | 指定具体 kernel ID |

## 约束说明

- 所有输入、输出必须位于同一 NPU，使用连续 ND 格式。
- `hidden_states`、`kv`、`weight_xk_fused` 必填；`weight_value`、`image_token_mask` 可选。
- `hidden_states` 必须为 bfloat16 或 float32；`kv` 必须为 bfloat16；`weight_xk_fused` 必须为 float32；`weight_value` 为 bfloat16 或 float32；`image_token_mask` 为 bool 且形状为 `[T]`。
- `C` 固定为 `4`，`H` 必须为 `128` 的倍数且满足 `128 ≤ H ≤ 8192`。
- `eps` 与 `clamp_value` 必须为有限的 `float` 或 `int`，且 `clamp_value` 不能为负；`save_for_backward` 必须为 bool。
- `out=hidden_states` 仅在 `save_for_backward=False` 时成立。
