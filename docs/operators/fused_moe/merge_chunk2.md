# merge_chunk2

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

返回两路数据和逐 expert 相加的 INT32 计数。两张 group list 分别记录各 expert 在该 chunk 的行数，各表之和须等于对应 chunk 的总行数，允许某个 expert 的计数为 0。每个 expert 内先放 chunk 1，再放 chunk 2。两路 hidden 可不同，均须按 16 对齐且至多 90112。当前设备包支持两个非空 chunk、1 至 1024 个 expert，以及 FP16 或 BF16 数据。

## 函数原型

```text
flashinfer.merge_chunk2(
    input1_chunk1,
    input1_chunk2,
    input2_chunk1,
    input2_chunk2,
    group_list_chunk1,
    group_list_chunk2,
    *,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.merge_chunk2`，同一函数也装在 `flashinfer.fused_moe` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `input1_chunk1` | 必选 | float16 | `[T1,H1]` |
| `input1_chunk2` | 必选 | float16 | `[T2,H1]` |
| `input2_chunk1` | 必选 | float16 | `[T1,H2]` |
| `input2_chunk2` | 必选 | float16 | `[T2,H2]` |
| `group_list_chunk1` | 必选 | int32 | `[E]` |
| `group_list_chunk2` | 必选 | int32 | `[E]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `out1` | float16 | `[T,H1]` |
| `out2` | float16 | `[T,H2]` |
| `group_list` | int32 | `[E]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T1` | `[1, INT32_MAX]` | `1` |
| `T2` | `[1, INT32_MAX]` | `1` |
| `T` | `[2, INT32_MAX]` | `1` |
| `H1` | `[16, 90112]` | `16` |
| `H2` | `[16, 90112]` | `16` |
| `E` | `[1, 1024]` | `1` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `input1_chunk1`、`input1_chunk2`、`input2_chunk1`、`input2_chunk2`、`group_list_chunk1`、`group_list_chunk2`、`out1`、`out2`、`group_list`。

```text
  float16, float16, float16, float16, int32, int32, float16, float16, int32
  bfloat16, bfloat16, bfloat16, bfloat16, int32, int32, bfloat16, bfloat16, int32
```

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/fused_moe/merge_chunk2/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer


def nd(tensor):
    return torch_npu.npu_format_cast(tensor.npu(), 2)


g1 = nd(torch.tensor([2, 0, 3, 1], dtype=torch.int32))
g2 = nd(torch.tensor([1, 4, 0, 1], dtype=torch.int32))
a1, a2 = (nd(torch.randn(6, 32).half()) for _ in range(2))
b1, b2 = (nd(torch.randn(6, 64).half()) for _ in range(2))

out1, out2, group_list = flashinfer.merge_chunk2(a1, a2, b1, b2, g1, g2)
# out1 [12,32]、out2 [12,64]、group_list [4]（逐专家 g1 + g2）
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/fused_moe/merge_chunk2/native/Ascend910B` | aot | 禁止 |
| `ascendc/fused_moe/merge_chunk2/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/moe/merge_chunk2`，算子类型 `FiMergeChunk2`，工作区上界 0 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/fused_moe/merge_chunk2/cases.py)，脚本是 [`test_merge_chunk2.py`](../../../tests/operators/test_merge_chunk2.py)。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
