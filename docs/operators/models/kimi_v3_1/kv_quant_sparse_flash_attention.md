# kv_quant_sparse_flash_attention

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- **接口功能**

  `flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention` 是针对 **`kimi_k31` 模型**提供的量化稀疏注意力算子，适用于 LTP 和 DCP 推理场景。接口接收按序列拼接的 BF16 或 FP16 Query 和分页存储的量化 KV Cache，返回注意力结果和每个 Query 头的对数指数和（LSE）。

  调用方为每个 Query 提供稀疏索引。算子通过页表定位选中的 Token，按 128 个元素一组反量化 FP8 E4M3FN 数据。所有 Query 头共享一个 KV 头。在 MLA-Absorb 模式下，Key 的前 512 维同时作为 Value，后 64 维 RoPE 只参与 QK 点积。

- **计算公式**

  $$
  \mathrm{Attention}=\mathrm{softmax}\left(
  \frac{Q @ \mathrm{Dequant}(\widetilde{K},\mathrm{Scale}_K)^T}{\sqrt{d_k}}
  \right) @ \mathrm{Dequant}(\widetilde{V},\mathrm{Scale}_V)
  $$

  其中 $\widetilde{K}$、$\widetilde{V}$ 是根据 `sparse_indices` 选取的有效 Key 和 Value，$d_k$ 为每个 Query 头的维度（576），$\mathrm{Dequant}$ 表示按组反量化。Key 和 Value 共享反量化因子，Key 中的 RoPE 部分直接参与点积。公式以 `scale_value = 1 / sqrt(576)` 为例，实际计算使用传入的缩放系数。

  令 $I$ 为当前行中有效且可见的索引集合，$s_j$ 为应用 `scale_value` 后的注意力分数。非空行的 `softmax_lse` 使用自然对数计算：

  $$
  \mathrm{softmax\_lse}=\ln\sum_{j\in I} e^{s_j}
  =m+\ln\sum_{j\in I}e^{s_j-m},\qquad m=\max_{j\in I}s_j
  $$

## 函数原型

```python
flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    layout_query="TND",
    layout_kv="PA_BSND",
    sparse_mode=3,
    out=None,
    backend=None,
    kernel_id=None,
) -> (Tensor, Tensor)
```

## 参数说明

### 常见字段释义

| 命名 | 含义 | 取值或关系 |
| :--- | :--- | :--- |
| B | 批次中的序列数 | 1～64 |
| Q_S | 单条序列的 Query 长度 | 可为 0，各序列可不同 |
| KV_S | 单条序列的有效 KV 长度 | 最大支持 1M（1,048,576 个 Token） |
| Q_T | 所有序列的 Query 长度之和，即 TND 中的 T |  |
| Q_N | Query 头数 | 6、12 或 96 |
| KV_N | 共享的 KV 头数 | 1 |
| Q_D | 每个 Query 头的元素数 | 576 = 512 + 64 |
| KV_D | 每条 KV 记录的字节数 | 656 = 512 + 64 × 2 + 4 × 4 |
| Q_out_D | 每个输出头的元素数 | 512 = Q_D − 64 |
| sparse_size | 每个 Query 的稀疏索引槽位数，含填充 | 2048 |
| block_num | KV Cache 物理页总数 |  |
| block_size | 每个物理页的 Token 数 | 128 |
| max_block_num_per_seq | 覆盖批内最长 KV 序列所需的最少页数，KV_S_max 为批内最大 KV_S | `ceil(KV_S_max / block_size)` |

### kv_quant_sparse_flash_attention

`*` 后的参数只能按关键字传入。其中 `block_table`、`actual_seq_lengths_query` 和 `actual_seq_lengths_kv` 必须显式传入。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `query` | Tensor | 必选 | 按序列顺序拼接的 Query。沿最后一维依次存放 512 维 `q_nope` 和 64 维 `q_rope`，两部分的数据类型相同。 | BFLOAT16、FLOAT16 | ND | (Q_T, Q_N, Q_D) |
| `key` | Tensor | 必选 | 分页 KV Cache。每个 Token 的量化数据、RoPE 和反量化因子按字节拼接。 | float8_e4m3fn | ND | (block_num, block_size, KV_N, KV_D) |
| `value` | Tensor | 必选 | 必须与 `key` 为同一个 Tensor 对象。直接传 `value=key`，不能传副本或新建的视图。 | float8_e4m3fn | ND | 与 `key` 相同 |
| `sparse_indices` | Tensor | 必选 | 每行指定当前序列内从 0 开始的逻辑 Token 编号。有效索引互不重复，连续放在行首，其余槽位填 `-1`。 | INT32 | ND | (Q_T, KV_N, sparse_size) |
| `scale_value` | float 或 int | 必选 | QK 点积的缩放系数。取值须有限且在 FP32 范围内，通常取 `1 / sqrt(576)`。 | FLOAT32 | — | — |
| `block_table` | Tensor | 必选 | 第 b 行将序列 b 的逻辑页号映射为物理页号。使用的物理页号须在 `[0, block_num)` 内。 | INT32 | ND | (B, max_block_num_per_seq) |
| `actual_seq_lengths_query` | Tensor | 必选 | 各序列 Query 长度的累积和，不额外添加起始 0。各项非负且单调不减，末项等于 Q_T。 | INT32 | ND | (B,) |
| `actual_seq_lengths_kv` | Tensor | 必选 | 每条序列各自的有效 KV 长度，不做累加。 | INT32 | ND | (B,) |
| `layout_query` | str | 可选 | Query 的逻辑排布，仅支持默认值 `"TND"`。 | string | — | — |
| `layout_kv` | str | 可选 | 分页 KV 的逻辑排布，仅支持默认值 `"PA_BSND"`。 | string | — | — |
| `sparse_mode` | int | 可选 | `0` 表示对给定的有效索引计算注意力，不加因果掩码。`3` 表示右下对齐的因果掩码，默认值为 `3`。 | int | — | — |
| `out` | tuple[Tensor, Tensor] | 可选 | 默认值为 `None`。传入时按返回顺序将结果写入两个预分配的 Tensor，并返回该元组。 | 同返回值 | ND | 同返回值 |
| `backend` | str | 可选 | 默认值为 `None`，使用本算子的 `"catlass_dsl"` 后端。也可显式传入 `"catlass_dsl"`。 | string | — | — |
| `kernel_id` | str | 可选 | 默认值为 `None`，由运行时选择内核。可指定 `catlass_dsl/kimi_v3_1/kv_quant_sparse_flash_attention/Ascend950`。 | string | — | — |

## 返回值说明

### kv_quant_sparse_flash_attention

固定按 `(attention_out, softmax_lse)` 顺序返回两个 Tensor。空行沿用 [FlashMLA 稀疏解码](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/tests/ref.py#L85-L101) 的约定，`+inf` 表示该行没有有效贡献。合并 DCP 分片结果时应排除这些空行。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `attention_out` | Tensor | 必选 | 按输入 Query 顺序排列的注意力结果，最后一维不含 RoPE，数据类型与 `query` 相同。 | BFLOAT16、FLOAT16 | ND | (Q_T, Q_N, Q_out_D) |
| `softmax_lse` | Tensor | 必选 | 每个 Query、每个头的有效注意力分数的对数指数和。 | FLOAT32 | ND | (1, Q_T, Q_N) |

## 约束说明

- 支持单算子调用，仅支持单卡 eager 前向推理。
- 仅支持 MLA-Absorb 模式，`key` 和 `value` 须传入同一份 Tensor。
- 仅支持 Per-Token-Head-Tile-128 量化。每 128 个 FP8 E4M3FN 元素共享一个 FP32 反量化因子，BF16 RoPE 不参与量化。
- 每条记录依次存储 `k_nope`、`k_rope`、`dequant_scale`，分别占 512、128、16 字节。
- 仅支持 Token 级稀疏选取，不支持滑动窗口及 Attention Sinks。
- 每行有效索引数不超过可见 KV 长度。有效索引数为 0 时，`attention_out` 为全零向量，`softmax_lse` 为正无穷（`+inf`）。

## 确定性计算

默认支持确定性计算。

## 调用示例

需安装匹配的 TorchNPU、CANN、CATLASS DSL 2.2.1 和 C++ 编译器，并启用 JIT。以下两个示例可分别运行。

### LTP 场景（TND、PA_BSND、sparse_mode=3）

两条序列分别有 4 和 8 个 Query，故传入的 Query 结束位置为 `[4, 12]`。KV 长度分别为 1024 和 2048，直接传 `[1024, 2048]`。每行选取全部可见位置。为便于核对结果，令 Query 和 RoPE 为零，反量化后的 Value 为一。所有分数均为零，因此 LSE 等于该行可见长度的自然对数。

```python
import torch
import torch_npu
import flashinfer

torch_npu.npu.set_device(0)
device = "npu:0"
q_lens, kv_lens = [4, 8], [1024, 2048]
t, heads, pages = sum(q_lens), 96, 16
query = torch.zeros((t, heads, 576), dtype=torch.bfloat16, device=device)

# 两条序列各分配 16 页，按原始字节拼接 512 + 128 + 16 字节。
shape = (len(q_lens) * pages, 128, 1)
nope = torch.ones((*shape, 512)).to(torch.float8_e4m3fn)
rope = torch.zeros((*shape, 64), dtype=torch.bfloat16)
scales = torch.ones((*shape, 4), dtype=torch.float32)
cache = torch.cat([x.view(torch.uint8) for x in (nope, rope, scales)], dim=-1)
cache = cache.to(device).view(torch.float8_e4m3fn)
table = torch.arange(shape[0], dtype=torch.int32).reshape(len(q_lens), pages)

indices = torch.full((t, 1, 2048), -1, dtype=torch.int32)
counts = []
for q_len, kv_len in zip(q_lens, kv_lens):
    for i in range(q_len):
        count = kv_len - q_len + i + 1
        indices[len(counts), 0, :count] = torch.arange(count, dtype=torch.int32)
        counts.append(count)

out, lse = flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
    query=query,
    key=cache,
    value=cache,
    sparse_indices=indices.to(device),
    scale_value=576 ** -0.5,
    block_table=table.to(device),
    actual_seq_lengths_query=torch.tensor(q_lens).cumsum(0, dtype=torch.int32).to(device),
    actual_seq_lengths_kv=torch.tensor(kv_lens, dtype=torch.int32, device=device),
    layout_query="TND",
    layout_kv="PA_BSND",
    sparse_mode=3,
)
assert out.shape == (12, 96, 512)
assert lse.dtype == torch.float32 and lse.shape == (1, 12, 96)
torch.testing.assert_close(out.cpu(), torch.ones_like(out.cpu()))
expected = torch.tensor(counts, dtype=torch.float32).view(1, t, 1).expand(1, t, heads)
torch.testing.assert_close(lse.cpu(), expected.log())
```

### DCP 场景（TND、PA_BSND、sparse_mode=0）

以下示例使用 FP16 Query 和 FP8 E4M3FN KV。当前分片包含 48 条序列，每条有 8 个 Query，Q_T 为 384。各行循环使用 0、512、1024、1536、2048 个有效索引。此处使用全零的 Query 和 KV 来单独验证统计量。空行与非空行的注意力结果均为零，但空行的 LSE 为正无穷，非空行的 LSE 为有效索引数的自然对数。

```python
import torch
import torch_npu
import flashinfer

torch_npu.npu.set_device(0)
device = "npu:0"
b, q_len, heads, pages = 48, 8, 6, 16
t = b * q_len
query = torch.zeros((t, heads, 576), dtype=torch.float16, device=device)
cache = torch.zeros((b * pages, 128, 1, 656), dtype=torch.uint8)
cache[..., 640:656] = torch.ones((b * pages, 128, 1, 4), dtype=torch.float32).view(torch.uint8)
cache = cache.view(torch.float8_e4m3fn).to(device)
table = torch.arange(b * pages, dtype=torch.int32).reshape(b, pages)
ends = torch.arange(1, b + 1, dtype=torch.int32) * q_len
lengths = torch.full((b,), pages * 128, dtype=torch.int32)

# 每行保留前 count 个逻辑索引，count 为 0 时整行填 -1。
counts = (torch.arange(t, dtype=torch.int32) % 5) * 512
positions = torch.arange(2048, dtype=torch.int32).view(1, 1, 2048)
indices = torch.where(positions < counts.view(t, 1, 1), positions, -1)

buffers = (
    torch.empty((t, heads, 512), dtype=query.dtype, device=device),
    torch.empty((1, t, heads), dtype=torch.float32, device=device),
)
out, lse = flashinfer.kimi_v3_1.kv_quant_sparse_flash_attention(
    query, cache, cache, indices.to(device), 576 ** -0.5,
    block_table=table.to(device),
    actual_seq_lengths_query=ends.to(device),
    actual_seq_lengths_kv=lengths.to(device),
    sparse_mode=0,
    out=buffers,
    backend="catlass_dsl",
    kernel_id="catlass_dsl/kimi_v3_1/kv_quant_sparse_flash_attention/Ascend950",
)
assert out is buffers[0] and out.dtype == torch.float16
assert out.shape == (384, 6, 512)
assert lse.dtype == torch.float32 and lse.shape == (1, 384, 6)
expected_lse = counts.float().log()
expected_lse[counts == 0] = torch.inf
torch.testing.assert_close(out.cpu(), torch.zeros_like(out.cpu()))
torch.testing.assert_close(lse.cpu(), expected_lse.view(1, t, 1).expand(1, t, heads))
```
