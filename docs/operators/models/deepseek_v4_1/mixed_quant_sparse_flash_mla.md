# mixed_quant_sparse_flash_mla

DeepSeek V4.1 混合量化稀疏 MLA 注意力算子，直接消费分页量化 KV 记录，支持 SWA（仅原始窗口分支）与 CSA（原始窗口 + 压缩稀疏分支）。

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
from flashinfer.deepseek_v4_1 import mixed_quant_sparse_flash_mla

out, lse = mixed_quant_sparse_flash_mla(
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
    cmp_topk_length=None,
    sinks=None,
    ori_topk_length=None,
    *,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=0.0,
    return_softmax_lse=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。$\operatorname{cast}_q(\cdot)$ 表示物化为查询张量 $q$ 的 dtype（BF16/FP16）；$\operatorname{dequant}_{\mathrm{e4m3}}(\cdot)$、$\operatorname{dequant}_{\mathrm{fp4}}(\cdot)$ 分别表示 E4M3FN 与 E2M1 反量化；$\langle\cdot,\cdot\rangle$ 表示 $D$ 维内积。

**量化 KV 记录反量化。** 原始 KV 每行 $ORI$ 字节记录包含 $D$ 个 E4M3FN 值 $a_0,\dots,a_{D-1}$ 与 $D/MX$ 个 E8M0 分组指数 $e_0,\dots,e_{D/MX-1}$（每组 $MX$ 维）：

$$
k^{\mathrm{ori}}_j=\operatorname{dequant}_{\mathrm{e4m3}}(a_j)\cdot 2^{e_{\lfloor j/MX\rfloor}-E8B},\qquad 0\le j<D.
$$

压缩 KV 每行 $CMP$ 字节记录包含 $D/2$ 字节打包 FP4（E2M1）半字节 $n_0,\dots,n_{D-1}$（每字节两个 nibble，偶数位在低 nibble）与 $D/CMX$ 字节 E4M3FN 分组 scale $c_0,\dots,c_{D/CMX-1}$（每组 $CMX$ 维）：

$$
k^{\mathrm{cmp}}_j=\operatorname{dequant}_{\mathrm{fp4}}(n_j)\cdot\operatorname{dequant}_{\mathrm{e4m3}}(c_{\lfloor j/CMX\rfloor}),\qquad 0\le j<D.
$$

**可见 KV 与稀疏选择。** 对序列内第 $r$ 个 query（序列 query 长度为 $Q$、原始 KV 长度为 $K$），令 $h=K-Q+r+1$。原始分支可见区间 $[l,h_r)$ 为：

$$
\begin{cases}
l=0,\ h_r=K, & \texttt{ori\_mask\_mode}=0,\\
l=0,\ h_r=\min(K,\max(0,h)), & \texttt{ori\_mask\_mode}=3,\\
l=\max(0,h-(W_l+1)),\ h_r=\min(K,h+\max(0,W_r)), & \texttt{ori\_mask\_mode}=4,\\
l=\max(0,K-Q-W_l),\ h_r=K, & \texttt{ori\_mask\_mode}=5.
\end{cases}
$$

其中 $W_l=\texttt{ori\_win\_left}$、$W_r=\texttt{ori\_win\_right}$。传入 `ori_topk_length` 时，记第 $t$ 个 query 行对应值为 $L_t\ge0$，在上述区间基础上进一步将左边界收紧为 $l\leftarrow\max(l,\ h_r-\max(0,L_t))$，即该行原始分支最多保留从右边界 $h_r$ 向左数 $L_t$ 条 KV（$L_t=0$ 时该行原始分支为空）。该可选输入仅支持 `layout_q="TND"`、`layout_kv="PA_BBND"`、`ori_mask_mode=4`、`ori_win_right=0`、$0\le\texttt{ori\_win\_left}<128$、$H=64$；为 `None` 时行为与不传一致。

当传入 `cmp_kv` 时，第 $t$ 个 query token 从 `cmp_sparse_indices[t]` 取前 $k_t$ 项（$k_t$ 取 `cmp_topk_length[t]` 与 topk 宽度的较小值，未提供 `cmp_topk_length` 时取 topk 宽度），忽略负索引；索引按压缩侧分页表换算为物理记录位置。`cmp_mask_mode=3` 时进一步保留满足 $0\le j<\max(0,\lfloor h/\texttt{cmp\_ratio}\rfloor)$ 的索引。

**Softmax、sink 与输出。** 记第 $t$ 个 query token、第 $h$ 个 head 的可见 KV 向量集合为 $\mathcal V_t$（原始分支与压缩分支可见项合并），查询向量为 $q_{t,h}\in\mathbb{R}^{D}$。缩放因子

$$
\lambda=\begin{cases}
D^{-1/2}, & \texttt{softmax\_scale}\text{ 为 }\mathtt{None}\text{ 或 }0.0,\\
\texttt{softmax\_scale}, & \text{否则}
\end{cases}
$$

注意力分数为 $s_{t,h,j}=\lambda\langle q_{t,h},k_j\rangle$。设有 `sinks` 时 $g_h=\texttt{sinks}[h]$；令

$$
m_{t,h}=\max_{j\in\mathcal V_t}s_{t,h,j},\qquad
d_{t,h}=\sum_{j\in\mathcal V_t}\exp(s_{t,h,j}-m_{t,h}),\qquad
\mathrm{lse}_{t,h}=m_{t,h}+\ln d_{t,h}.
$$

`attn_sink` 只缩放输出，不参与 $\mathrm{lse}_{t,h}$ 与 `max_logits`：

$$
o_{t,h}=\operatorname{cast}_q\left(
\frac{1}{1+\exp(g_h-\mathrm{lse}_{t,h})}
\sum_{j\in\mathcal V_t}\frac{\exp(s_{t,h,j}-m_{t,h})}{d_{t,h}}k_j
\right)
$$

（无 `sinks` 时省略缩放因子）。当行内可见 KV 集合 $\mathcal V_t$ 为空（如 `cmp_topk_length=0`、稀疏索引全无效或原始可见窗口为空）时，输出为 0、$\mathrm{lse}_{t,h}=+\infty$、`max_logits` 为 $-\infty$。

`return_softmax_lse=True` 时返回 $\mathrm{lse}_{t,h}$；否则 `lse` 为形状 `(0,)` 的空 FP32 张量。若调用方通过 `out=(out_buf, lse_stats)` 预分配形状为 `[2, T, H]` 的 `lse_stats`，则 `lse_stats[0]` 写回可见 logits 逐行最大值 `max_logits`、`lse_stats[1]` 写回 $\mathrm{lse}$（与 FlashMLA prefill 返回顺序一致）；`lse_stats` 为 `[T, H]` 时行为不变。

**伪代码如下：**

```text
def mixed_quant_sparse_flash_mla(q, ori_kv, cmp_kv=None, cmp_sparse_indices=None,
                                 ori_block_table=None, cmp_block_table=None,
                                 cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                                 cu_seqlens_cmp_kv=None, seqused_q=None,
                                 seqused_ori_kv=None, seqused_cmp_kv=None,
                                 cmp_topk_length=None, sinks=None,
                                 ori_topk_length=None, *,
                                 cmp_ratio=1, ori_mask_mode=0,
                                 cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1,
                                 layout_q="TND", layout_kv="PA_BBND",
                                 softmax_scale=0.0, return_softmax_lse=False,
                                 out=None, backend=None, kernel_id=None):
    k_ori = dequantize_ori(ori_kv)
    k_cmp = dequantize_cmp(cmp_kv) if cmp_kv is not None else None
    kv_all = concat(k_ori, k_cmp) if k_cmp is not None else k_ori
    lse = empty_like(out, dtype=float32) if return_softmax_lse else empty
    for each query row t and head h:
        visible = visible_ori(t, ori_mask_mode, ori_win_left, ori_win_right, ori_topk_length)
        if k_cmp is not None:
            visible = visible + visible_cmp(t, cmp_sparse_indices,
                                            cmp_topk_length, cmp_ratio, cmp_mask_mode)
        scores = scale(softmax_scale) * q[t, h] @ kv_all[visible].T
        probs, lse[t, h] = softmax(scores)  # max_logits[t,h] / lse[t,h] 仅基于可见 KV
        if sinks is not None:
            probs = probs * sigmoid(lse[t, h] - sinks[h])  # sink 只缩放输出
        out[t, h] = sum(probs * kv_all[visible])
    return out, lse
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | query token/行总数（TND 为 `T`，BSND 为 `B × S`） | `1 ≤ T ≤ 16384` |
| `B` | batch 大小 | 由输入推导 |
| `S` | 每个序列的 query token 数 | 由输入推导 |
| `Q` | 每个序列的 query 长度 | 由输入推导 |
| `K` | 原始 KV 长度 | 由输入推导 |
| `H` | query head 数 | 整数 `1 ≤ H ≤ 128` |
| `D` | 每 head 维度 | 常量 `512` |
| `ORI` | 原始 KV 每行字节数 | 常量 `528` |
| `CMP` | 压缩 KV 每行字节数 | 常量 `288` |
| `MX` | 原始 KV E8M0 scale 分组维数 | 常量 `32` |
| `CMX` | 压缩 KV E4M3FN scale 分组维数 | 常量 `16` |
| `E8B` | E8M0 指数偏置 | 常量 `127` |
| `ori_block_table` | 原始 KV 的 block table | 变量 |
| `block_size` | 每页 token 槽位数 | 变量 |
| `cmp_block_table` | 压缩 KV 的 block table | 变量 |
| `topk` | 每个 query token 的压缩 KV 最大选取数 | 正整数，由 `cmp_sparse_indices` 推导 |
| `ROWS_ORI` | TND 布局原始 KV 行数 | 由 `ori_kv.shape[0]` 推导 |
| `ROWS_CMP` | TND 布局压缩 KV 行数 | 由 `cmp_kv.shape[0]` 推导 |
| `S_kv` | BSND 布局 KV 序列长度 | 由输入推导 |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q` | `[T, H, D]`（TND）或 `[B, S, H, D]`（BSND） | bfloat16 / float16 | ND | 必选，query |
| `ori_kv` | `[ori_block_table, block_size, 1, ORI]`（PA_BBND）、`[ROWS_ORI, 1, ORI]`（TND）或 `[B, S_kv, 1, ORI]`（BSND） | uint8 | ND | 必选，原始 KV 记录 |
| `cmp_kv` | `[cmp_block_table, block_size, 1, CMP]`（PA_BBND）、`[ROWS_CMP, 1, CMP]`（TND）或 `[B, S_kv, 1, CMP]`（BSND） | uint8 | ND | 可选，压缩 KV 记录；省略时走 SWA |
| `cmp_sparse_indices` | `[T, topk]`（TND）或可压平为 `[T, topk]` 的 `[B, S, 1, topk]`（BSND） | int32 | ND | 压缩稀疏索引；传入 `cmp_kv` 时必选，省略 `cmp_kv` 时须为 `None` |
| `ori_block_table` | `[B, ori_block_table]` | int32 | ND | `layout_kv="PA_BBND"` 时必选 |
| `cmp_block_table` | `[B, cmp_block_table]` | int32 | ND | `layout_kv="PA_BBND"` 且传入 `cmp_kv` 时必选 |
| `cu_seqlens_q` | `[B+1]` | int32 | ND | `layout_q="TND"` 时需提供 `cu_seqlens_q` 或 `seqused_q` |
| `cu_seqlens_ori_kv` | `[B+1]` | int32 | ND | `layout_kv="TND"` 时需提供 `cu_seqlens_ori_kv` 或 `seqused_ori_kv` |
| `cu_seqlens_cmp_kv` | `[B+1]` | int32 | ND | `layout_kv="TND"` 且传入 `cmp_kv` 时需提供 `cu_seqlens_cmp_kv` 或 `seqused_cmp_kv` |
| `seqused_q` | `[B]` | int32 | ND | 每个序列的有效 query 长度 |
| `seqused_ori_kv` | `[B]` | int32 | ND | `layout_kv="PA_BBND"` 时必选 |
| `seqused_cmp_kv` | `[B]` | int32 | ND | `layout_kv="PA_BBND"` 且传入 `cmp_kv` 时必选 |
| `cmp_topk_length` | `[T]` | int32 | ND | 可选，每个 query token 的有效 top-k 长度 |
| `sinks` | `[H]` | float32 | ND | 可选，逐 head attention sink 偏置 |
| `ori_topk_length` | `[T, 1]` | int32 | ND | 可选，逐 query 行限制原始分支从右边界向左可见的 KV 条数（$L_t$）；仅支持 `layout_q="TND"`、`layout_kv="PA_BBND"`、`ori_mask_mode=4`、`ori_win_right=0`、`0 ≤ ori_win_left < 128` 且 `H=64`；默认 `None` 时保持原窗口语义 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `out` | 与 `q` 同形状 | 与 `q` 相同（bfloat16 / float16） | ND | 注意力输出 |
| `lse` | `[T, H]`（`return_softmax_lse=True`）或 `(0,)` | float32 | ND | 可见 logits 的标准 log-sum-exp（不含 sink）；为假时为空张量。若 `out=(out, lse_stats)` 传入 `[2, T, H]` 缓冲，则返回该缓冲且 `[0]=max_logits, [1]=lse` |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `cmp_ratio` | int64 | `1` | `1` 或 `2` |
| `ori_mask_mode` | int64 | `0` | `0`、`3`、`4` 或 `5`（`5` 为请求级固定后缀窗口） |
| `cmp_mask_mode` | int64 | `0` | `0` 或 `3`；未传 `cmp_kv` 时须为 `0`；`3` 要求 `ori_mask_mode` 为 `3`、`4` 或 `5` |
| `ori_win_left` | int64 | `-1` | `ori_mask_mode=4` 或 `5` 时须为非负；其他模式忽略 |
| `ori_win_right` | int64 | `-1` | `ori_mask_mode=4` 时须为非负；其他模式忽略 |
| `layout_q` | str | `"TND"` | `"TND"` 或 `"BSND"` |
| `layout_kv` | str | `"PA_BBND"` | `"PA_BBND"`、`"TND"` 或 `"BSND"`；非分页布局时须与 `layout_q` 相同 |
| `softmax_scale` | float64 | `0.0` | `None` 或 `0.0` 时取 $D^{-1/2}$，其余须为正数 |
| `return_softmax_lse` | bool | `False` | 是否返回 `lse` |
| `out` | tuple[Tensor] / None | `None` | 按 `(out, lse)` 顺序提供预分配输出；`return_softmax_lse=True` 且 `lse` 缓冲形状为 `[2, T, H]` 时，`[0]` 写 `max_logits`、`[1]` 写 `lse` |
| `backend` | str | `None` | 指定执行后端 |
| `kernel_id` | str | `None` | 指定具体 kernel ID |

## 约束说明

- 输入、输出必须位于同一 NPU。
- `q` 必须连续；普通输入必须连续；`layout_kv="PA_BBND"` 时 `ori_kv`/`cmp_kv` 仅允许首轴非连续，dims 1..3 必须连续且 `stride(0) >= block_size * 记录字节数`。
- `q` 的 dtype 为 BF16 或 FP16，最后一维必须为 `D=512`，query head 数满足 `1 ≤ H ≤ 128`；`ori_kv`/`cmp_kv` 必须为 uint8，元数据必须为 int32，`sinks` 必须为 float32 `[H]`。
- `layout_q` 取 `"TND"` 或 `"BSND"`；`layout_kv` 取 `"PA_BBND"`、`"TND"` 或 `"BSND"`；非分页布局时 `layout_q == layout_kv`。
- `layout_kv="PA_BBND"` 时必须提供对应 block table 与 `seqused_*`；`layout_kv="TND"` 时必须提供对应 `cu_seqlens_*` 或 `seqused_*`。
- 传入 `cmp_kv` 时必须提供 `cmp_sparse_indices`（CSA 路径）；省略 `cmp_kv` 时 `cmp_sparse_indices` 须为 `None` 且 `cmp_mask_mode=0`（SWA 路径）。
- `cmp_ratio` 只能为 `1` 或 `2`；`cmp_mask_mode` 只能为 `0` 或 `3`；`ori_mask_mode=4` 时必须提供非负的 `ori_win_left`/`ori_win_right`；`ori_mask_mode=5` 时必须提供非负的 `ori_win_left`（`ori_win_right` 忽略）；`softmax_scale` 除 `None`/`0.0` 外必须为正数。
- `ori_topk_length` 非空时必须为连续 int32 `[T, 1]`（`T` 为 query 行总数）且与 `q` 同设备，并满足 `layout_q="TND"`、`layout_kv="PA_BBND"`、`ori_mask_mode=4`、`ori_win_right=0`、`0 ≤ ori_win_left < 128`、`H=64`；其值非负，`0` 表示该 query 行原始 KV 可见集合为空（无压缩分支可见项时该行输出 0、`lse=+inf`、`max_logits=-inf`）。该输入为新增可选参数，默认 `None`，不传时与旧接口行为一致。
- `cmp_sparse_indices` 必须为 int32、每个 query token 一行且 `topk ≥ 1`；`cmp_topk_length` 非空时每个 query token 一个长度。
- `ori_kv` 必须为 `ORI=528` 字节记录，`cmp_kv` 必须为 `CMP=288` 字节记录；分页记录要求 token 页大小至少为 1。
- `cmp_topk_length` 必须为 int32 且元素数等于 query token 总数；`sinks` 形状必须为 `[H]`。
