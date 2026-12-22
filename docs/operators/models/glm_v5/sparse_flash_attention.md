# SparseFlashAttention

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950DT | √ |
| Ascend 950PR | √ |
| Atlas A3系列产品 | × |
| Atlas A2系列产品 | × |
| Atlas 200I/500 A2推理产品 | × |
| Atlas推理系列产品 | × |
| Atlas训练系列产品 | × |

## 功能说明

- **算子功能** `sparse_flash_attention` 根据调用方提供的 `sparse_indices` 选取 Key 和 Value，计算 Query 与所选 Key 的注意力分数，经 Softmax 归一化后对 Value 加权求和，得到 `attention_out`。
- **注意力分数** 算子将内容分量的点积与位置分量的点积相加，再乘以 `scale_value`。位置分量 `query_rope` 和 `key_rope` 均须已完成旋转位置编码。

## `sparse_flash_attention` 算子

### 函数原型

```text
attention_out, softmax_max, softmax_sum = flashinfer.glm_v5.sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sparse_block_size=1,
    layout_query='BSND',
    layout_kv='BSND',
    sparse_mode=3,
    attention_mode=2,
    return_softmax_lse=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

> 该算子归属 `glm_v5` 模型，公共入口为 `flashinfer.glm_v5.sparse_flash_attention`，也可用 `from flashinfer.glm_v5 import sparse_flash_attention` 导入。**该接口不在 `flashinfer` 顶层或 `flashinfer.attention` 注册**。末尾三个仅关键字参数 `out`、`backend`、`kernel_id` 由框架统一注入，含义见[公共入口约定](../../README.md#公共入口约定)。

公共接口的第五个位置参数为 `scale_value`，可通过 `backend="catlass_dsl"` 指定 Ascend 950 后端。[CATLASS DSL 定制接口](../../../../flashinfer/catlass_dsl/models/glm_v5/sparse_flash_attention/README.md)的第五个位置参数为 `block_table`，`scale_value` 须按名称传入。

### 参数说明

> `B` 为批大小，`S1` 为查询长度，`M` 为物理页总数，`P` 为每个样本的页表宽度。连续 KV 与分页 KV 的参数组合见[约束说明](#约束说明)。

| 参数名 | 输入/属性 | 描述 | 数据类型 | 数据格式 | 默认值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `query` | 输入 | 查询张量，形状为 `[B, S1, 64, 512]`。 | `BFLOAT16` | `ND` | `-` |
| `key` | 输入 | 键张量，连续 KV 为 `[1, 16384, 1, 512]`，分页 KV 为 `[M, 128, 1, 512]`。 | `BFLOAT16` | `ND` | `-` |
| `value` | 输入 | 值张量，与 `key` 共用同一份底层张量数据。 | `BFLOAT16` | `ND` | `-` |
| `sparse_indices` | 输入 | 稀疏索引，形状为 `[B, S1, 1, 2048]`，每行有效索引后用 `-1` 填充。 | `INT32` | `ND` | `-` |
| `scale_value` | 属性 | 注意力分数的缩放系数。 | `FLOAT` | `-` | `-` |
| `block_table` | 可选输入 | 逻辑页到物理页的映射，形状为 `[B, P]`。分页 KV 必传，连续 KV 仅支持 `None`。 | `INT32` | `ND` | `None` |
| `actual_seq_lengths_kv` | 可选输入 | 各样本的有效 KV 长度，形状为 `[B]`。分页 KV 必传，连续 KV 仅支持 `None`。 | `INT32` | `ND` | `None` |
| `query_rope` | 输入 | 查询的位置分量，形状为 `[B, S1, 64, 64]`，必须传入有效张量。 | `BFLOAT16` | `ND` | `None` |
| `key_rope` | 输入 | 键的位置分量，前三维与 `key` 一致，最后一维为 `64`，必须传入有效张量。 | `BFLOAT16` | `ND` | `None` |
| `sparse_block_size` | 可选属性 | 每个稀疏索引对应的 Token 数，仅支持 `1`。 | `INT` | `-` | `1` |
| `layout_query` | 可选属性 | 查询张量的排布格式，仅支持 `"BSND"`。 | `STRING` | `-` | `"BSND"` |
| `layout_kv` | 可选属性 | KV 的排布格式，支持 `"BSND"` 和 `"PA_BSND"`。 | `STRING` | `-` | `"BSND"` |
| `sparse_mode` | 可选属性 | 掩码模式，仅支持 `3`，采用右下对齐的因果掩码。 | `INT` | `-` | `3` |
| `attention_mode` | 可选属性 | 注意力计算模式，仅支持 `2`。 | `INT` | `-` | `2` |
| `return_softmax_lse` | 可选属性 | 指定是否返回 `softmax_max` 和 `softmax_sum`。连续 KV 仅支持 `True`，分页 KV 仅支持 `False`。 | `BOOL` | `-` | `False` |
| `out` | 可选输入 | 预分配的输出缓冲区，由 `attention_out`、`softmax_max`、`softmax_sum` 组成的三元组。 | `tuple[Tensor, Tensor, Tensor]` | `ND` | `None` |
| `backend` | 可选属性 | 指定执行后端，支持 `"catlass_dsl"` 或 `None` 自动选择。 | `STRING` / `Backend` | `-` | `None` |
| `kernel_id` | 可选属性 | 指定核 ID，支持 `"catlass_dsl/glm_v5/sparse_flash_attention/Ascend950"` 或 `None` 自动选核。 | `STRING` | `-` | `None` |

### 输出说明

| 输出名 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- |
| `attention_out` | 注意力输出，形状与 `query` 一致。 | `BFLOAT16` | `ND` |
| `softmax_max` | 每行的最大注意力分数，连续 KV 为 `[1, 1, 16384, 64]`，分页 KV 为 `(0,)`。 | `FLOAT32` | `ND` |
| `softmax_sum` | 每行的指数和，连续 KV 为 `[1, 1, 16384, 64]`，分页 KV 为 `(0,)`。 | `FLOAT32` | `ND` |

`return_softmax_lse` 用于指定是否返回 `softmax_max` 和 `softmax_sum`，默认值为 `False`。接口始终返回 `(attention_out, softmax_max, softmax_sum)`。

- 为 `True` 时，`softmax_max` 为每个查询位置、每个查询头的最大注意力分数。`softmax_sum` 为该行各分数减去最大值后取指数的和。
- 为 `False` 时，后两个输出均为形状 `(0,)` 的 FP32 空张量。

## 约束说明

- 查询头数 N1 仅支持 64，KV 头数 N2 仅支持 1。
- 参数 `query`、`key`、`value` 的 D 值相等，均为 512。
- 参数 `query_rope` 和 `key_rope` 须成对传入，Dr 值相等，均为 64。不支持传入 `None` 或空 Tensor。
- 参数 `query`、`key`、`value`、`query_rope`、`key_rope` 的数据类型必须保持一致，仅支持 BF16。
- `key` 和 `value` 须共享同一份底层张量数据，起始地址、形状和步长均须一致。
- `layout_query` 仅支持 `"BSND"`，查询长度 S1 取 `query.shape[1]`。
- `sparse_indices` 的数据类型须为 INT32。每行有效索引须连续存放在行首，其余位置用 `-1` 填充。
- `attention_mode` 仅支持 `2`。
- `scale_value` 须为可用 FP32 表示的有限数。输入张量和指定的 `out` 张量须位于同一设备、内存连续且物理格式为 ND。可使用 `torch_npu.npu_format_cast(tensor, 2)` 转换格式。
- 公共接口不支持图捕获。
- `sparse_block_size` 仅支持 `1`，即每个索引指定一个 Token。`sparse_indices` 的形状须为 `[B,S1,1,2048]`，同一查询位置的 64 个查询头共用一行索引。
- `sparse_mode` 仅支持 `3`，采用右下对齐的因果掩码。设本样本的有效 KV 长度为 L，查询位置 i 从 0 开始，则可见长度为 `C = max(0, L - S1 + i + 1)`。每行有效索引的个数不得超过 `min(C, 2048)`，每个有效索引 j 须满足 `0 ≤ j < C`。无有效索引时，该行 `attention_out` 为零。
- `layout_kv` 与相关参数须满足下表中的组合。

| 约束项 | 连续 KV | 分页 KV |
| --- | --- | --- |
| `layout_kv` | `"BSND"` | `"PA_BSND"` |
| `query` | `[1,16384,64,512]` | `[B,S1,64,512]` |
| `key`、`value` | `[1,16384,1,512]` | `[M,128,1,512]` |
| `query_rope` | `[1,16384,64,64]` | `[B,S1,64,64]` |
| `key_rope` | `[1,16384,1,64]` | `[M,128,1,64]` |
| `block_table` | 须为 `None` | 必传，INT32，形状 `[B,P]` |
| `actual_seq_lengths_kv` | 须为 `None`，L 为 16384 | 必传，INT32，形状 `[B]`，每个元素为对应样本的 L |
| `return_softmax_lse` | 仅支持 `True` | 仅支持 `False` |
| `softmax_max`、`softmax_sum` | 形状均为 `[1,1,16384,64]` | 形状均为 `(0,)` |

分页时，M 为物理页总数，P 为每个样本的页表宽度，每页包含 128 个 Token。有效 KV 长度须满足 `0 ≤ L ≤ 128 × P`。每个样本页表的前 `ceil(L / 128)` 项为有效页号，取值范围为 `[0, M)`。`M × 128`、`P × 128`、页表元素总数和稀疏索引元素总数均不得超过 `2³¹ − 1`。

公共接口在 NPU 上校验稀疏索引、有效长度及物理页号，读取校验结果后再执行注意力计算。

## 调用示例

以下示例使用已准备好的输入张量。`kv` 为共享的 Key 和 Value，`scale_value` 为分数缩放系数。

### BSND

连续 KV，返回 Softmax 统计量。

```python
import flashinfer

attention_out, softmax_max, softmax_sum = flashinfer.glm_v5.sparse_flash_attention(
    query, kv, kv, sparse_indices, scale_value,
    query_rope=query_rope, key_rope=key_rope,
    layout_query="BSND", layout_kv="BSND", sparse_block_size=1,
    sparse_mode=3, attention_mode=2, return_softmax_lse=True,
    backend="catlass_dsl",
)
```

### PA_BSND

分页 KV，后两个输出为空张量。

```python
import flashinfer

attention_out, softmax_max, softmax_sum = flashinfer.glm_v5.sparse_flash_attention(
    query, kv, kv, sparse_indices, scale_value,
    block_table=block_table, actual_seq_lengths_kv=actual_seq_lengths_kv,
    query_rope=query_rope, key_rope=key_rope,
    layout_query="BSND", layout_kv="PA_BSND", sparse_block_size=1,
    sparse_mode=3, attention_mode=2, return_softmax_lse=False,
    backend="catlass_dsl",
)
```

## 实现

| kernel ID | 编译方式 | 依赖 |
| --- | --- | --- |
| `catlass_dsl/glm_v5/sparse_flash_attention/Ascend950` | JIT | CATLASS DSL。未提供 `warp_reduce_sync` 时还需 [Flash Lab 0.2.8](../../../../flashinfer/catlass_dsl/models/glm_v5/sparse_flash_attention/README.md#运行依赖) |

[实现代码](../../../../flashinfer/catlass_dsl/models/glm_v5/sparse_flash_attention/)通过 `flashinfer.glm_v5.sparse_flash_attention` 调用。

## 数值验证

[验证脚本](../../../../tests/operators/models/glm_v5/test_sparse_flash_attention_catlass_dsl.py)覆盖 16K 连续 KV、分页 KV、统计量、输出复用及异常输入。分页 KV 的[参考实现和用例](../../../../flashinfer/operators/models/glm_v5/sparse_flash_attention/cases.py)以 CPU 双精度计算注意力分数和加权和，再将结果转换为 BF16 比较。连续 KV 用零查询校验等权输出及每一行的 Softmax 统计量。
