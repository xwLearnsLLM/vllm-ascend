# block_indexer_rearrange

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

面向稀疏注意力预处理的 TND 块级 TopK 索引展开，迁移自 gitcode ops-transformer 的 `experimental/attention/block_indexer_rearrange`。把 `topk_indices[T1,N2,blockCount]`（INT32，`-1` 表示空槽）中每个被选中的块索引展开为 `block_size` 个连续 token 索引 `idx*block_size+i`，返回 `topk_output[T1,N2,blockCount*blockSize]`（INT32）。

超出该 token 因果可见 KV 范围（在块网格上为 `s1_idx + cur_kv - cur_q + 1`）的槽位，以及最后一个有效部分块的尾部槽位，一律填 `-1`。`acc_seq_qlen` 和 `acc_seq_kvlen` 是从 0 起算的 `[B+1]` 累积前缀和，`acc_seq_qlen` 必须以 `T1` 结尾。`causal` 只为接口对齐保留，TND 展开本身已经编码了因果规则。`block_size` 取 `[1,8]`，`blockCount` 取 `[1,4096]`，上界来自核内广播和 UB 缓冲限制。仅 eager AOT，不支持图捕获。

## 函数原型

```text
flashinfer.block_indexer_rearrange(
    topk_indices,
    acc_seq_qlen,
    acc_seq_kvlen,
    *,
    causal=False,
    block_size=1,
    validate_metadata=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.block_indexer_rearrange`，同一函数也装在 `flashinfer.attention` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `topk_indices` | 必选 | int32 | `[T1,N2,K]` |
| `acc_seq_qlen` | 必选 | int64 | `[BQ]` |
| `acc_seq_kvlen` | 必选 | int64 | `[BK]` |
| `causal` | 可选 | bool | 默认 `False` |
| `block_size` | 可选 | int64 | 默认 `1`，`[1, 8]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `topk_output` | int32 | `[T1,N2,KW]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T1` | `[1, 1048576]` | `1` |
| `N2` | `[1, 65536]` | `1` |
| `K` | `[1, 4096]` | `1` |
| `BQ` | `[2, 65537]` | `1` |
| `BK` | `[2, 65537]` | `1` |
| `KW` | `[1, 32768]` | `1` |

## dtype 组合

共 1 组，不在表内的组合会被能力检查拒绝。列顺序为 `topk_indices`、`acc_seq_qlen`、`acc_seq_kvlen`、`topk_output`。

```text
  int32, int64, int64, int32
```

## 调用示例

`topk_indices` 的合法填法（每个 token 的有效块数、尾块掩码）由 [`cases.py`](../../../flashinfer/operators/attention/block_indexer_rearrange/cases.py) 的 `make_cpu_inputs` 生成，这里只给调用形态。下面的形状是其首个样例 `tnd_b1_bs4_bc512`：单 batch、`cur_seqlen_q = cur_seqlen_kv = 200`、`block_size=4`、`blockCount=512`。

```python
acc_seq_qlen = torch.tensor([0, 200], dtype=torch.int64).npu()
acc_seq_kvlen = torch.tensor([0, 200], dtype=torch.int64).npu()
topk_indices = ...  # [200, 1, 512] int32，空槽填 -1

out = flashinfer.block_indexer_rearrange(
    topk_indices, acc_seq_qlen, acc_seq_kvlen, causal=True, block_size=4,
)  # [200, 1, 2048]
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/block_indexer_rearrange/native/Ascend910B` | aot | 禁止 |
| `ascendc/attention/block_indexer_rearrange/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/block_indexer_rearrange`，算子类型 `FiBlockIndexerRearrange`，工作区上界 16777216 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/block_indexer_rearrange/cases.py)，脚本是 [`test_block_indexer_rearrange.py`](../../../tests/operators/test_block_indexer_rearrange.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `topk_output` | 0 | 0 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
