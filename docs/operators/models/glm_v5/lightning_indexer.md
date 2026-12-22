# LightningIndexer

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

- **算子功能**：`lightning_indexer` 对每个查询 token 计算与可见键的多头加权 ReLU 点积得分，选出得分最高的 Top-$k$ 个键位置索引，并可选返回对应得分。

- **计算公式**：

  $$
  \text{Indices} = \text{Top-}k\left\{[1]_{1\times g} @ \left[(W @ [1]_{1\times S_k}) \odot \text{ReLU}\left(Q_{\text{index}} @ K_{\text{index}}^T\right)\right]\right\}
  $$

  $$
  \text{Values} = \text{Top-}k\left\{[1]_{1\times g} @ \left[(W @ [1]_{1\times S_k}) \odot \text{ReLU}\left(Q_{\text{index}} @ K_{\text{index}}^T\right)\right]\right\}
  $$

  其中：对于单个 token 的 Index Query $Q_{\text{index}} \in \mathbb{R}^{g \times d}$、上下文 Index Key $K_{\text{index}} \in \mathbb{R}^{S_k \times d}$ 与权重 $W \in \mathbb{R}^{g \times 1}$，$g=N_1 \in [1, 128]$ 为查询头数（键头数固定为 `1`），$d=D \in [16, 256]$（16 的倍数）为头维度，$S_k$ 为键序列长度，点积与加权求和采用 FP32 累加。$\text{Values}$ 为与 $\text{Indices}$ 逐槽对应的得分（仅 `return_value=True` 时输出）。`sparse_mode=1` 按右下对齐因果掩码裁剪可见范围（不足 $k$ 个键时索引填 `-1`、得分填 `-inf`），`sparse_mode=0` 为全可见；同分按 key 索引升序打破平局，输出行内索引不保证排序。

## `lightning_indexer` 算子

### 函数原型

```python
sparse_indices, sparse_values = flashinfer.glm_v5.lightning_indexer(
    query,
    key,
    weights,
    *,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    layout,
    topk_length,
    sparse_mode,
    return_value,
    out,
    backend,
    kernel_id,
)
```

> 该算子归属 `glm_v5` 模型，公共入口为 `flashinfer.glm_v5.lightning_indexer`（等价于 `from flashinfer.glm_v5 import lightning_indexer`），**不注册到 `flashinfer` 顶层与 `flashinfer.attention`**。末尾三个仅关键字参数 `out`、`backend`、`kernel_id` 由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

### 参数说明

> **说明：** `B` 为 Batch Size 且 `B ≥ 1`，`S1`、`S2` 分别为 BSND 下 query、key 的序列长度（任意正整数），`T1`、`T2` 分别为 TND 下 query、key 的总 token 数（任意正整数）；查询头数 `N1 ∈ [1, 128]`（`16/32/64/128` 走原生零填充快路径），键头数固定 `N2=1`，头维度 `D ∈ [16, 256]` 且为 16 的倍数（`64/128/256` 走原生快路径），`topk_length ∈ [1, 8192]`。

| 参数名 | 输入/属性 | 描述 | 数据类型 | 数据格式 | 默认值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `query` | 输入 | 查询张量 $Q$。BSND 形状 `[B, S1, N1, D]`，TND 形状 `[T1, N1, D]`，`B/S1/T1 ≥ 1`，`N1 ∈ [1, 128]`，`D ∈ [16, 256]` 且为 16 的倍数。 | `FLOAT16`、`BFLOAT16` | `ND` | `-` |
| `key` | 输入 | 键张量 $K$。BSND 形状 `[B, S2, 1, D]`，TND 形状 `[T2, 1, D]`，`B/S2/T2 ≥ 1`，键头数固定为 `1`。 | `FLOAT16`、`BFLOAT16` | `ND` | `-` |
| `weights` | 输入 | 头权重 $W$。BSND 形状 `[B, S1, N1]`，TND 形状 `[T1, N1]`。 | `FLOAT16`、`BFLOAT16` | `ND` | `-` |
| `actual_seq_lengths_query` | 可选输入 | TND 下各段 query 累积结束位置（非递减非负前缀和），形状 `[num_seqs]`，末项为 `T1`；BSND 仅支持 `None`。 | `INT32` | `ND` | `None` |
| `actual_seq_lengths_key` | 可选输入 | TND 下各段 key 累积结束位置（非递减非负前缀和），形状 `[num_seqs]`，末项为 `T2`；BSND 仅支持 `None`。 | `INT32` | `ND` | `None` |
| `layout` | 可选属性 | 输入排布格式，支持 `"BSND"`、`"TND"`。 | `STRING` | `-` | `"BSND"` |
| `topk_length` | 可选属性 | 每个 token 选出的键数量，支持 `[1, 8192]` 范围内任意正整数。 | `INT` | `-` | `2048` |
| `sparse_mode` | 可选属性 | 掩码模式：`0` 为全可见，`1` 为右下对齐因果掩码。 | `INT` | `-` | `1` |
| `return_value` | 可选属性 | 是否输出 `sparse_values`：`True` 输出对齐得分，`False` 输出空张量。 | `BOOL` | `-` | `False` |
| `out` | 可选输入 | 预分配输出缓冲，由 `sparse_indices_buf` 和 `sparse_values_buf` 组成的二元组（支持连续与非连续张量）。 | `tuple[Tensor, Tensor]` | `ND` | `None` |
| `backend` | 可选属性 | 指定执行后端，支持 `"catlass_dsl"` 或 `None` 自动路由。 | `STRING` / `Backend` | `-` | `None` |
| `kernel_id` | 可选属性 | 指定核 ID，支持 `"catlass_dsl/glm_v5/lightning_indexer/Ascend950"` 或 `None` 自动选核。 | `STRING` | `-` | `None` |

### 输出说明

| 输出名 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- |
| `sparse_indices` | Top-$k$ 相对键索引，行内无序，缺失槽位填 `-1`。BSND 形状 `[B, S1, 1, topk_length]`，TND 形状 `[T1, 1, topk_length]`。 | `INT32` | `ND` |
| `sparse_values` | 与 `sparse_indices` 逐槽对齐的得分，`-1` 槽位填 `-inf`。`return_value=True` 时形状同 `sparse_indices`，`False` 时为 `[0]`。 | `FLOAT16`、`BFLOAT16` | `ND` |

## 约束说明

- 后端为 `catlass_dsl`（JIT），支持 `Ascend 950DT` 与 `Ascend 950PR` 全系列 SKU；运行时动态读取物理 Cube / Vector 核数（如 28/32/36 AIC）并按 PR/DT 访存特征采用差异化分核与工作区策略（含小 `S1` 场景的 2D Split-Q × Split-K 跨核切分）；默认确定性计算，当前不支持 ACLGraph / NPUGraph 图捕获（`NOT_CAPTURABLE`）。
- `query`、`key`、`weights` 须非空、稠密行优先物理存储（`ND` 或 TorchNPU 默认 4D 行优先 `NCHW`，拒绝 `FRACTAL_NZ` 等分形格式）且同设备同 dtype，同时支持连续与非连续张量（连续输入零拷贝直达内核，非连续输入在 runner 层按需连续化）；`actual_seq_lengths_query` / `actual_seq_lengths_key` 兼容 NPU / CPU 与非连续 1D `int32` 张量；传入 `out` 时其缓冲张量支持连续与非连续 ND 视图且须与输出 shape、dtype 一致。
- `B`、`S1`、`S2`、`T1`、`T2` 不设范围拦截（任意正整数均受支持，超大 `S1`/`S2` 自动分块保持有界工作区显存）；支持 `N1 ∈ [1, 128]`、`N2 = 1`、`D ∈ [16, 256]`（16 的倍数）、`topk_length ∈ [1, 8192]`。

## 调用示例

### BSND

```python
import torch
import torch_npu
import flashinfer

device, dtype = "npu:0", torch.bfloat16
B, S1, S2 = 2, 16384, 16384

query = torch_npu.npu_format_cast(torch.randn((B, S1, 32, 128), dtype=dtype, device=device), 2)
key = torch_npu.npu_format_cast(torch.randn((B, S2, 1, 128), dtype=dtype, device=device), 2)
weights = torch_npu.npu_format_cast(torch.randn((B, S1, 32), dtype=dtype, device=device), 2)

sparse_indices, sparse_values = flashinfer.glm_v5.lightning_indexer(
    query,
    key,
    weights,
    layout="BSND",
    topk_length=2048,
    sparse_mode=1,
    return_value=True,
)
# sparse_indices: [2, 16384, 1, 2048] (int32)
# sparse_values:  [2, 16384, 1, 2048] (bfloat16)
```

### TND

```python
import torch
import torch_npu
import flashinfer

device, dtype = "npu:0", torch.bfloat16
# 两段变长序列：(8192, 16384) 与 (16384, 49152)
T1, T2 = 8192 + 16384, 16384 + 49152

query = torch_npu.npu_format_cast(torch.randn((T1, 32, 128), dtype=dtype, device=device), 2)
key = torch_npu.npu_format_cast(torch.randn((T2, 1, 128), dtype=dtype, device=device), 2)
weights = torch_npu.npu_format_cast(torch.randn((T1, 32), dtype=dtype, device=device), 2)
actual_seq_lengths_query = torch.tensor([8192, 24576], dtype=torch.int32, device=device)
actual_seq_lengths_key = torch.tensor([16384, 65536], dtype=torch.int32, device=device)

sparse_indices, sparse_values = flashinfer.glm_v5.lightning_indexer(
    query,
    key,
    weights,
    actual_seq_lengths_query=actual_seq_lengths_query,
    actual_seq_lengths_key=actual_seq_lengths_key,
    layout="TND",
    topk_length=2048,
    sparse_mode=1,
    return_value=False,
)
# sparse_indices: [24576, 1, 2048] (int32，段内相对索引)
# sparse_values:  [0] (bfloat16)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `catlass_dsl/glm_v5/lightning_indexer/Ascend950` | jit | 不可用 |

设备 kernel 位于 [`flashinfer/catlass_dsl/models/glm_v5/lightning_indexer/`](../../../../flashinfer/catlass_dsl/models/glm_v5/lightning_indexer/)，公共定义见 [`operator.py`](../../../../flashinfer/operators/models/glm_v5/lightning_indexer/operator.py)。依赖可选依赖 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra）；设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。

## 数值验证

独立 CPU 参考与样例在 [`cases.py`](../../../../flashinfer/operators/models/glm_v5/lightning_indexer/cases.py)，验收脚本在 [`test_lightning_indexer.py`](../../../../tests/operators/models/glm_v5/test_lightning_indexer.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `sparse_indices` | 0 | 0 |
| `sparse_values` | 0 | 0 |

脚本不取 `aot_runtime`：该 fixture 会设置 `FLASHINFER_NPU_JIT_DISABLE=1`，使调用时编译的后端不可用。

验收口径见 [测试与支持声明](../../../development/testing.md)，本机运行方式见 [tests/README.md](../../../../tests/README.md#怎么跑)。
