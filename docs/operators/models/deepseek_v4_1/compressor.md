# compressor

DeepSeek V4.1 KV 压缩器算子：把 hidden state 经 `wkv`/`wgate` 投影后按 `cmp_ratio` 分组做逐通道 softmax 池化，再对压缩行做整行 RMSNorm，并原地更新 `state_cache`。

**支持模型：**
- DeepseekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | √ |
| Atlas A3 系列产品 | √ |
| Ascend950 系列 | √ |

## 接口

```python
from flashinfer.deepseek_v4_1 import compressor

cmp_kv, softmax_score, kv = compressor(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape=None,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    *,
    cmp_ratio,
    coff=1,
    cache_mode=1,
    grad_enabled=False,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；当 `x` 为 FP16 时，以下 $\operatorname{Cast}_{\tau}$ 中的 $\tau$ 为 `x` 的数据类型。ND/NZ 仅改变物理存储，不改变数学关系。

**投影。** 令 $R$ 为 `cmp_ratio`，$C$ 为 `coff`。对逻辑位置为 $p$ 的 token 计算 KV 和 Gate 投影；`ape=None` 时位置偏置为零：

$$
V_p=X_pW_{kv}^{T},\qquad G_p=X_pW_{gate}^{T}+APE_{p\bmod R}
$$

**分组 Softmax 池化。** 通过 `state_block_table` 定位 `state_cache`，读出跨调用的历史状态，并写回本轮新增状态。对每个完成的压缩组 $g$，将参与池化的 KV 和 Gate 分别记为 $\widetilde V_g$、$\widetilde G_g$。当 $C=1$ 时取本组的 $R$ 行；当 $C=2$ 时将上一组的前 $D$ 列与本组的后 $D$ 列沿 token 轴拼接。对有效位置集合 $I_g$ 逐通道做 Softmax 和加权求和：

$$
\alpha_{g,i,d}=\frac{\exp(\widetilde G_{g,i,d})}
{\sum_{j\in I_g}\exp(\widetilde G_{g,j,d})},\qquad
P_{g,d}=\sum_{i\in I_g}\alpha_{g,i,d}\widetilde V_{g,i,d}
$$

**整行 RMSNorm 与输出。** 令 $\tau$ 为 `x` 的数据类型，$\gamma$ 为 `norm_weight`。先将池化结果舍入到 $\tau$，再用 FP32 计算整行均方值并加权，最后转回 $\tau$：

$$
Z_g=\operatorname{FP32}(\operatorname{Cast}_{\tau}(P_g)),\qquad
Y_{g,d}=\operatorname{Cast}_{\tau}\left(
\frac{Z_{g,d}\gamma_d}{\sqrt{D^{-1}\sum_{j=0}^{D-1}Z_{g,j}^{2}+10^{-6}}}
\right)
$$

**伪代码如下：**

```text
def compressor(x, wkv, wgate, state_cache, norm_weight, ape=None,
               state_block_table=None, cu_seqlens=None, seqused=None,
               start_pos=None, *, cmp_ratio, coff=1, cache_mode=1,
               grad_enabled=False, backend=None, kernel_id=None):
    V = x @ wkv.T
    G = x @ wgate.T
    if ape is not None:
        G = G + ape[pos % cmp_ratio]
    for each completed group g:
        V_g, G_g = gather(V, G, state_cache, state_block_table, start_pos, seqused)
        alpha = softmax(G_g, dim=group_axis)
        P_g = sum(alpha * V_g, dim=group_axis)
        softmax_score[g] = alpha
        kv[g] = P_g
        cmp_kv[g] = cast_to_x_dtype(rmsnorm(cast_to_x_dtype(P_g), norm_weight, 1e-6))
    write new token states to state_cache
    return cmp_kv, softmax_score, kv
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `B` | batch 大小（`[B,S,H]` 输入）或请求数（`[T,H]` 输入） | 由输入推导 |
| `S` | 每个请求的序列长度（`[B,S,H]` 输入） | 由输入推导 |
| `T` | token 总数（`[T,H]` 输入） | 由输入推导 |
| `H` | hidden size | `1024 ≤ H ≤ 10240`，且为 `512` 的倍数 |
| `D` | 压缩通道维度 | `128` 或 `512` |
| `R` | `cmp_ratio`，每组 token 数 | `{2,4,8,16,32,64,128}` |
| `C` | `coff`，重叠分片数 | `1` 或 `2` |
| `blocks` | `state_cache` 物理块数 | `≥ 1`；`cache_mode=2` 时 `≥ B` |
| `block_size` | 每个状态块的槽位数 | `1 ≤ block_size ≤ 1024` |
| `maxBlockNumPerBatch` | 线性块表每请求的列数 | 正整数 |
| `G` | 完成的压缩组数 | `[T,H]` 为 `min(T, T//R+B)`；`[B,S,H]` 为 `B*ceil(S/R)` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[B, S, H]` 或 `[T, H]` | bfloat16 / float16 | ND | 输入 hidden state；`[T,H]` 时必须给 `cu_seqlens`，`[B,S,H]` 时不能给 |
| `wkv` | `[C*D, H]` | 同 `x` | ND | KV 投影权重 |
| `wgate` | `[C*D, H]` | 同 `x` | ND | gate 投影权重，形状须与 `wkv` 相同 |
| `state_cache` | `[blocks, block_size, 2*C*D]` | float32 | ND / strided | 原地更新；允许仅在第 0 维非连续 |
| `norm_weight` | `[D]` | 同 `x` | ND | RMSNorm 权重 |
| `ape` | `[R, C*D]`（可选） | float32 | ND | gate 分数的加性位置偏置 |
| `state_block_table` | `[B]`（`cache_mode=2`）或 `[B, maxBlockNumPerBatch]`（`cache_mode=1`） | int32 | ND | 状态块表；必填 |
| `cu_seqlens` | `[B+1]`（可选） | int32 | ND | `[T,H]` 输入必填；非递减前缀且首元素为 `0` |
| `seqused` | `[B]`（可选） | int32 | ND | 每个请求本次实际 token 数；缺省为段长 |
| `start_pos` | `[B]`（可选） | int32 | ND | 每个请求在序列中的起始位置；缺省为 `0` |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `cmp_kv` | `[B, ceil(S/R), D]`（`[B,S,H]`）、`[T, D]`（TH token 对齐）或 `[G, D]`（其余 `[T,H]`） | 同 `x` | ND | 压缩后的 KV 输出 |
| `softmax_score` | `[B, ceil(S/R), C*R, D]` 或 `[G, C*R, D]` | float32 | ND | 分组 softmax 权重；仅 `grad_enabled=True` 时有意义 |
| `kv` | 同 `softmax_score` | float32 | ND | 池化前投影值；仅 `grad_enabled=True` 时有意义 |

`grad_enabled=False` 时，`softmax_score` 与 `kv` 仍按声明形状分配但未被写入。TH 环回推理（`R=2, C=1, cache_mode=2, grad_enabled=False`）的 `cmp_kv` 使用 token 对齐布局 `[T, D]`，每组写到该组最后一个 token 所在行，其余行清零。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `cmp_ratio` | int64 | 必选 | `{2,4,8,16,32,64,128}` 之一 |
| `coff` | int64 | `1` | `1` 或 `2`；`cache_mode=2` 时必须为 `1` |
| `cache_mode` | int64 | `1` | `1` 线性，`2` 环回 |
| `grad_enabled` | bool | `False` | 为真时写入 `softmax_score` 与 `kv`，并关闭 token 对齐输出 |
| `backend` | str | `None` | 仅限关键字；可选 `"ascendc"` 或 `"catlass_dsl"` |
| `kernel_id` | str | `None` | 仅限关键字；指定具体 kernel ID |

## 约束说明

- 输入、输出必须位于同一 NPU；除 `state_cache` 外，所有输入必须连续且使用 ND 格式。
- `x` 必须为 `[B,S,H]` 或 `[T,H]`，数据类型为 bfloat16 或 float16；`H` 须为 `512` 的倍数且满足 `1024 ≤ H ≤ 10240`。
- `wkv` 与 `wgate` 必须形状相同、为秩 2 的 `[C*D,H]`，且与 `x` 同 dtype；`wkv.shape[0]` 必须能被 `coff` 整除，`wkv.shape[0] // coff` 只能是 `128` 或 `512`。
- `norm_weight` 形状必须为 `[D]` 且与 `x` 同 dtype；`state_cache` 必须为 float32、形状 `[blocks, block_size, 2*C*D]`，`blocks ≥ 1`，`1 ≤ block_size ≤ 1024`。
- `state_cache` 仅允许第 0 维非连续：`stride(1) == 2*C*D`、`stride(2) == 1`、`stride(0) >= block_size*2*C*D`；其余输入不能非连续。
- `ape` 提供时必须为 float32、形状 `[R, C*D]`。
- `state_block_table` 必填且为 int32：`cache_mode=2` 时形状必须为 `[B]` 且 `blocks ≥ B`；`cache_mode=1` 时形状必须为 `[B,maxBlockNumPerBatch]` 且 `maxBlockNumPerBatch ≥ 1`。
- `cu_seqlens` 仅 `[T,H]` 输入必填、`[B,S,H]` 输入必须为 `None`；提供时须为 int32、形状 `[B+1]`、首元素 `0`、单调不减。
- `seqused`、`start_pos` 提供时须为 int32、形状 `[B]`；宿主侧已知值时必须非负，`cu_seqlens` 末项须等于 `T`。
- `cmp_ratio`、`coff`、`cache_mode` 必须为合法整数；`grad_enabled` 必须为 bool；`cache_mode=2` 时 `coff` 必须为 `1`。
- 空输入在 A2、A3、A5 上均支持：仅 `x` 的批维或序列维（`B`/`S` 或 `T`）允许为 `0`；此时 Python 入口完成参数校验后返回对应空形状的三个张量、不启动 kernel，`state_cache` 保持不变；其余张量不能为空。
- 块表索引须在 `[0, blocks)` 内；线性模式下块号 `0` 表示跳过写入，非零块号不得重复；环形模式下块号 `0` 有效，各请求须分配不同物理块。
