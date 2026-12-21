# LightningIndexer

LightningIndexer 用于 LongCat 模型稀疏注意力的索引生成。一次调用返回每个 query token 的 TopK 个相关 KV 块索引与可选分数。

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      ×     |
|<term>Atlas A3系列产品</term>|      √     |
|<term>Atlas A2系列产品</term>|      √     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

### 算子功能

算子对每个 query token 计算 head 加权 ReLU(QK) 归约分数，按 `kv_block_len` 聚合成块分数后 TopK，支持 sink（`init_num`）与滑窗（`local_num`）强制入选。

计算流程：

1. **位置级打分**：query 与 key 逐 head 点积经 ReLU 过滤，按权重沿 head 维加权求和（FP32 累积）。
2. **因果掩码**（`sparse_mode=3`）：右下对齐下三角。
3. **KV 块聚合**（`kv_block_len > 1`）：相邻块内分数等权平均。
4. **sink 与滑窗保留**：在块分数上叠加标记分（`FLT_MAX` 系），恒高于真实分，保证强制入选。
5. **TopK 选取**：降序稳定排序取前 `sparse_count` 个，对角块换至可见块末位。

## 参数说明

以下参数对应 [`flashinfer.longcat.lightning_indexer`](../../../../flashinfer/operators/models/longcat/lightning_indexer/operator.py)。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `query` | 输入 | 逐头查询向量，形状为 `(T1, N1, D)`。 | BF16 / FP16 | ND |
| `key` | 输入 | 上下文键向量，形状为 `(T2, N2, D)` 或 `(block_num, block_size, N2, D)`。 | BF16 / FP16 | ND |
| `weights` | 输入 | 逐头打分权重，形状为 `(T1, N1)`。 | FP32 | ND |
| `cur_seq_lengths_query` | 输入 | query 累积前缀和 `[B+1]`，TND 时必填。 | INT64 | ND |
| `cur_seq_lengths_key` | 输入 | key 累积前缀和 `[B+1]`，TND/PA_BSND 时必填。 | INT64 | ND |
| `block_table` | 输入 | PA 物理块映射表 `[B, max_block_num_per_seq]`，PA_BSND 时必填。 | INT32 | ND |
| `layout_query` | 属性 | query 排布，默认 `"TND"`。 | str | — |
| `layout_key` | 属性 | key 排布，默认 `"PA_BSND"`。 | str | — |
| `sparse_count` | 属性 | TopK 选取数量，默认 `2048`。 | int | — |
| `kv_block_len` | 属性 | KV 块聚合粒度，默认 `1`。 | int | — |
| `q_block_len` | 属性 | 预留参数，当前仅支持 `1`。 | int | — |
| `init_num` | 属性 | sink 保留数量，默认 `0`。 | int | — |
| `local_num` | 属性 | 滑窗保留数量，默认 `0`。 | int | — |
| `sparse_mode` | 属性 | 掩码模式，默认 `3`。 | int | — |
| `pre_tokens` | 属性 | 预留参数，当前不参与计算。 | int | — |
| `next_tokens` | 属性 | 预留参数，当前不参与计算。 | int | — |
| `return_value` | 属性 | 是否输出分数值，默认 `False`。 | bool | — |
| `out` | 属性 | 按返回顺序提供输出缓冲区。默认 `None`，由框架分配。 | Tensor 元组 | ND |
| `backend` | 属性 | 指定后端，如 `"ascendc"`。默认 `None`。 | str / Backend | — |
| `kernel_id` | 属性 | 指定 Kernel ID，默认 `None`。 | str | — |
| `sparse_indices` | 输出 | TopK 块号，无效槽位 `-1`，形状为 `(T1, N2, K)`。 | INT32 | ND |
| `sparse_values` | 输出 | 分数值（`return_value=True` 时），形状为 `(T1, N2, K)`。 | BF16 / FP16 | ND |

接口返回 `(sparse_indices, sparse_values)` 二元组。

## 约束说明

- query 仅支持 TND 布局。tiling 对 BSND 长度按 `[B]` 逐序列校验，kernel 按 `[B+1]` 累积差分读取，二者矛盾。
- 所有输入均为非空张量。长度张量为 INT64 累积前缀和 `[B+1]`，首元素为 0。
- `kv_block_len` 仅取 `1/2/4/8/16`；`init_num` 在 `[0,16]`、`local_num` 在 `[0,2048]`，均须被 `kv_block_len` 整除。
- `sparse_count` 在 `[1,4096]` 内且为 128 的倍数。
- `sparse_mode` 仅支持 `0`（无掩码）或 `3`（右下对齐下三角因果）。
- `pre_tokens`/`next_tokens` 为预留参数，当前不参与计算，建议传默认值 `9223372036854775807`。

### 维度范围

[Ascend C 后端](../../../../flashinfer/ascendc/models/longcat/lightning_indexer/implementation.py)声明的各维度均为正整数。

| 维度 | 上限 |
| --- | ---: |
| `N1` | 64 |
| `D` | 128 |
| `N2` | 1 |
| `block_size` | 4096 |
| `sparse_count` | 4096 |

### 数据类型与运行条件

- 所有张量须位于同一张 NPU 上。`query`/`key` 统一使用 BF16 或 FP16，`weights` 为 FP32。
- 传入 `out` 时，各缓冲区须符合对应输出的形状和类型。输出之间及输出与输入之间的存储区域不得重叠。
- 当前实现不支持图捕获。运行时需要与目标 SoC 匹配的 AOT 算子包和 ACLNN �，缺包时不会自动触发 JIT 编译。

## 调用说明

### 环境与源码构建

加载 CANN 环境并安装匹配的 PyTorch 和 torch_npu。已安装对应芯片的预编译 wheel 时，可直接运行下方 Python 示例。

从源码构建时，先按[编译、产物与交付](../../../../docs/ascendc_aot.md#源码环境准备)准备依赖，再在仓库根目录执行以下命令。示例以 A2 为目标，A3 请将 Kernel ID 末尾的 `Ascend910B` 替换为 `Ascend910C`。

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check
python -B -m flashinfer.operators build \
  --kernel-id ascendc/longcat/lightning_indexer/native/Ascend910B \
  --output-dir build/lightning-indexer-aot
python -B -m flashinfer.aclnn.build --output-dir build/aclnn
export FLASHINFER_AOT_PATHS="$PWD/build/lightning-indexer-aot"
export FLASHINFER_ACLNN_ADAPTER_PATH="$PWD/build/aclnn"
```

### Python 调用示例

下例使用一个长度为 256 的 query 序列（64 头）、4 个 page 的 BF16 分页 key（页大小 128）、`sparse_count=128`、`kv_block_len=1`，开启 sink=4 与滑窗=32。

```python
import torch
import torch_npu
import flashinfer

torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
torch.manual_seed(0)
T1, N1, D = 256, 64, 128
T2, N2 = 512, 1
block_size = 128
pages = 4


def nd(x):
    return torch_npu.npu_format_cast(x.contiguous().to(device="npu:0", dtype=torch.bfloat16), 2)


query = nd(torch.randn(T1, N1, D))
key_flat = torch.randn(T2, N2, D)
weights = torch.randn(T1, N1, dtype=torch.float32).to("npu:0")

# 分页 key：按页大小拆分并连续化
cu_q = torch.tensor([0, T1], dtype=torch.int64, device="npu:0")
cu_k = torch.tensor([0, T2], dtype=torch.int64, device="npu:0")
key_cache = nd(key_flat.reshape(pages, block_size, N2, D))
block_table = torch.arange(pages, dtype=torch.int32, device="npu:0").unsqueeze(0)

sparse_indices, sparse_values = flashinfer.longcat.lightning_indexer(
    query,
    key_cache,
    weights,
    cur_seq_lengths_query=cu_q,
    cur_seq_lengths_key=cu_k,
    block_table=block_table,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=128,
    kv_block_len=1,
    init_num=4,
    local_num=32,
    backend="ascendc",
)
assert sparse_indices.shape == (T1, N2, 128)
assert sparse_values.shape == (T1, N2, 128)
assert sparse_indices.dtype == torch.int32
```

### 数值验证

在源码环境中，以下命令复用上面构建的算子包和 ACLNN 桥，运行[本算子的测试脚本](../../../../tests/operators/models/longcat/test_lightning_indexer.py)，逐项比较输出与 [PyTorch 参考结果](../../../../flashinfer/operators/models/longcat/lightning_indexer/cases.py)。

```bash
FLASHINFER_OPERATOR_TEST_RELEASE="$PWD/build/lightning-indexer-aot" \
FLASHINFER_OPERATOR_TEST_ADAPTER="$PWD/build/aclnn" \
python -B -m pytest -q tests/operators/models/longcat/test_lightning_indexer.py
```
