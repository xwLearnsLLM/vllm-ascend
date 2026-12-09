# histogram

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

接收非空 INT32 向量，ID 取值为 `[0, num_expert)`，返回长度为 `num_expert` 的 INT32 计数。没有 token 的 expert 返回 0。

## 函数原型

```text
flashinfer.histogram(input, num_expert, *, out=None, backend=None, kernel_id=None)
```

公共入口 `flashinfer.histogram`，同一函数也装在 `flashinfer.fused_moe` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `input` | 必选 | int32 | `[T]` |
| `num_expert` | 必选 | int64 | `[1, 16777216]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `counts` | int32 | `[E]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T` | `[1, INT32_MAX]` | `1` |
| `E` | `[1, 16777216]` | `1` |

## dtype 组合

共 1 组，不在表内的组合会被能力检查拒绝。列顺序为 `input`、`counts`。

```text
  int32, int32
```

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/fused_moe/histogram/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer

ids = torch_npu.npu_format_cast(torch.randint(16, (257,), dtype=torch.int32).npu(), 2)

counts = flashinfer.histogram(ids, 16)  # [16] int32，每个专家分到的 token 数
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/fused_moe/histogram/native/Ascend910B` | aot | 禁止 |
| `ascendc/fused_moe/histogram/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/moe/histogram`，算子类型 `FiHistogram`，工作区上界 16793600 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/fused_moe/histogram/cases.py)，脚本是 [`test_histogram.py`](../../../tests/operators/test_histogram.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `counts` | 0 | 0 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
