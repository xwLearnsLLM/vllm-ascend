# sparse_flash_mla_csa

计算原始 KV 与压缩 KV 的联合稀疏注意力，支持独立的 RoPE 输入及可选的 Softmax LogSumExp 输出。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR、Ascend 950DT 系列产品 | √ |

## 接口

```python
from flashinfer.glm_v5 import sparse_flash_mla_csa

out, lse = sparse_flash_mla_csa(
    q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
    q_rope, ori_kv_rope, cmp_kv_rope,
    cmp_mask_mode=3, cmp_ratio=1, softmax_scale=1 / 24,
    sinks=None, return_softmax_lse=False,
    cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None,
    out=None, backend=None, kernel_id=None,
)
```

## 功能说明

计算原始键值（ORI KV）和压缩键值（CMP KV）共享 Key 与 Value 的稀疏注意力。
ORI KV 使用右下对齐的滑动窗口，窗口大小为 128。CMP KV 使用右下对齐因果掩码，
并根据稀疏索引选取参与计算的 Key 和 Value。

### 计算公式

设 $S_1$、$S_2$、$S_3$ 分别为当前序列的 Query、ORI KV 和 CMP KV 长度，
$i$ 为 Query 在该序列内的索引（从 0 开始），$h$ 为 Query 的注意力头索引。
在右下对齐因果模式下，两路 KV 的可见长度分别为

$$
e_i^{\mathrm{ori}}=\max(0,S_2-S_1+i+1),\qquad
e_i^{\mathrm{cmp}}=\max(0,S_3-S_1+i+1).
$$

设 $l_i$ 为 `cmp_topk_length` 对应行的值，CMP KV 的有效索引数为

$$
t_i=\min(l_i,e_i^{\mathrm{cmp}}).
$$

ORI KV 的参与计算范围为
$[\max(0,e_i^{\mathrm{ori}}-128),e_i^{\mathrm{ori}})$，
CMP KV 根据 `cmp_sparse_indices` 的前 $t_i$ 个索引选取。
将两路对应的 KV 特征及 RoPE 特征沿 token 维度拼接，分别记为
$\widetilde{K}_i$ 和 $\widetilde{K}^{\mathrm{rope}}_i$。
其中 $\widetilde{V}_i=\widetilde{K}_i$，$\widetilde{V}_i$ 的特征维度为 512。

对每个 Query 及其注意力头，计算注意力分数

$$
S_{i,h}=\alpha\left(
Q_{i,h}\widetilde{K}_i^{T}
+Q_{i,h}^{\mathrm{rope}}(\widetilde{K}^{\mathrm{rope}}_i)^{T}
\right),
$$

其中 $\alpha=\text{softmax\_scale}$，$Q^{\mathrm{rope}}$ 为 `q_rope`。
未传入 `sinks` 且存在有效 KV 时，两路注意力分数共同执行 Softmax，得到注意力输出

$$
O_{i,h}=\operatorname{softmax}(S_{i,h})\widetilde{V}_i.
$$

传入 `sinks` 时，设 $s_h$ 为第 $h$ 个注意力头的下沉分数。
下沉分数参与归一化，其对应的 Value 为零。归一化分母及注意力输出为

$$
Z_{i,h}=\sum_j\exp(S_{i,h,j})+\exp(s_h),
\qquad
O_{i,h}=\frac{\sum_j\exp(S_{i,h,j})\widetilde{V}_{i,j}}{Z_{i,h}}.
$$

未传入 `sinks` 时，归一化分母仅包含注意力分数的指数和。
当 `return_softmax_lse=True` 时，输出每个 Query、每个注意力头的
Softmax LogSumExp。归一化分数向量非空时，计算公式为

$$
\operatorname{LSE}_{i,h}
=m_{i,h}+\log\sum_j\exp(\widehat{S}_{i,h,j}-m_{i,h}),
\qquad m_{i,h}=\max_j\widehat{S}_{i,h,j},
$$

其中 $\widehat{S}_{i,h}$ 为归一化涉及的分数向量，传入 `sinks` 时包含 $s_h$。

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `B` | 序列数 | BSND 取首维，定长 TND 取 `Tq / S`，变长 TND 取累计长度张量元素数减 1 |
| `S` | 定长场景的每段序列长度 | 16384 |
| `Tq`、`To`、`Tc` | TND 输入中 Query、ORI KV、CMP KV 的 token 总数 | 由各输入张量的首维确定 |

## 参数说明

### 输入

| 参数 | BSND 形状 | TND 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `q` | `[B, S, 64, 512]` | `[Tq, 64, 512]` | BF16 | Query |
| `ori_kv` | `[B, S, 1, 512]` | `[To, 1, 512]` | BF16 | ORI KV |
| `cmp_kv` | `[B, S, 1, 512]` | `[Tc, 1, 512]` | BF16 | CMP KV |
| `cmp_sparse_indices` | `[B, S, 1, 2048]` | `[Tq, 1, 2048]` | INT32 | 每行的 CMP 索引，相对于当前序列 CMP KV 起点 |
| `cmp_topk_length` | `[B, S, 1]` | `[Tq, 1]` | INT32 | 每行有效 CMP 索引前缀的长度，取值 0～2048 |
| `q_rope` | `[B, S, 64, 64]` | `[Tq, 64, 64]` | BF16 | Query RoPE 特征 |
| `ori_kv_rope` | `[B, S, 1, 64]` | `[To, 1, 64]` | BF16 | ORI Key RoPE 特征 |
| `cmp_kv_rope` | `[B, S, 1, 64]` | `[Tc, 1, 64]` | BF16 | CMP Key RoPE 特征 |
| `sinks` | `[64]` | `[64]` | FP32 | 可选的每头 sink logit |
| `cu_seqlens_q`、`cu_seqlens_ori_kv`、`cu_seqlens_cmp_kv` | 省略 | 各自为 `[B+1]` | INT32 | 变长 TND 时同时传入。以零开头、单调不减，末值为各自的 token 总数 |

### 输出

| 参数 | BSND 形状 | TND 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `out` | `[B, S, 64, 512]` | `[Tq, 64, 512]` | BF16 | 注意力输出，形状与 `q` 一致 |
| `lse` | `[B, 1, S, 64]` | `[1, Tq, 64]` | FP32 | `return_softmax_lse=True` 时返回表中形状。默认返回形状为 `[0]` 的张量 |

### 属性

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `cmp_mask_mode` | `int` | `3` | CMP KV 掩码模式，仅支持右下对齐因果模式 3 |
| `cmp_ratio` | `int` | `1` | CMP KV 压缩倍率，仅支持 1 |
| `softmax_scale` | `float` | `1 / 24` | 注意力分数缩放系数。取值须为 FP32 可表示的有限数 |
| `return_softmax_lse` | `bool` | `False` | 是否输出 Softmax LogSumExp |
| `out` | `tuple[torch.Tensor, torch.Tensor]` | `None` | 预分配的注意力输出和 LSE 张量，顺序、形状和类型与返回值一致 |
| `backend` | `str` 或 `Backend` | `None` | 可指定 `catlass_dsl` 后端 |
| `kernel_id` | `str` | `None` | 可指定 `catlass_dsl/glm_v5/sparse_flash_mla_csa/Ascend950` |

## 公共约束与边界

- 输入张量须位于同一 NPU，数据格式为连续 ND。
- BSND 布局下，Q、ORI KV 和 CMP KV 的序列长度均为 16384。
- TND 布局下，未传入累计长度时，三路输入均按每段 16384 个 token 解释。变长场景须同时传入三个累计长度张量，允许三路序列长度不同。
- `cmp_sparse_indices` 的有效前缀须满足 CMP KV 边界和右下对齐因果可见范围。

## 调用示例

示例采用 Ascend 950PR、Ascend 950DT 系列产品和 BSND 布局，`B=1`、
`S=16384`，且 `sinks=None`。

```python
import flashinfer

scale = 1 / 24
out, lse = flashinfer.glm_v5.sparse_flash_mla_csa(
    q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
    q_rope, ori_kv_rope, cmp_kv_rope,
    softmax_scale=scale, return_softmax_lse=True,
)
```
