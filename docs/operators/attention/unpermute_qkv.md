# unpermute_qkv

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

接收连续的 `[split,S,B,heads_per_split,D]`。每个分组内依次存放 Q、K、V。`n_k` 是所有分组合计的 KV 头数，须能被 `split` 整除。返回的 Q、K、V 形状依次为 `[S,B,Nq,D]`、`[S,B,n_k,D]`、`[S,B,n_k,D]`，其中 `Nq = split * heads_per_split - 2*n_k`。FP16 和 BF16 均要求 D 按 16 对齐，一行完整的 Q/K/V 应能放入 180 KiB UB。

## 函数原型

```text
flashinfer.unpermute_qkv(x, n_k, *, out=None, backend=None, kernel_id=None)
```

公共入口 `flashinfer.unpermute_qkv`，同一函数也装在 `flashinfer.attention` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | float16 | `[Split,S,B,Group,D]` |
| `n_k` | 必选 | int64 | `[1, 92160]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `q` | float16 | `[S,B,Nq,D]` |
| `k` | float16 | `[S,B,Nkv,D]` |
| `v` | float16 | `[S,B,Nkv,D]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `Split` | `[1, 92160]` | `1` |
| `S` | `[1, INT32_MAX]` | `1` |
| `B` | `[1, INT32_MAX]` | `1` |
| `Group` | `[1, 92160]` | `1` |
| `D` | `[16, 92160]` | `16` |
| `Nq` | `[1, 92160]` | `1` |
| `Nkv` | `[1, 92160]` | `1` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `x`、`q`、`k`、`v`。

```text
  float16, float16, float16, float16
  bfloat16, bfloat16, bfloat16, bfloat16
```

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/attention/unpermute_qkv/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer

x = torch_npu.npu_format_cast(torch.randn(2, 3, 2, 8, 64).half().npu(), 2)

q, k, v = flashinfer.unpermute_qkv(x, 4)  # [3,2,8,64]、[3,2,4,64]、[3,2,4,64]
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/unpermute_qkv/native/Ascend910B` | aot | 禁止 |
| `ascendc/attention/unpermute_qkv/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/unpermute_qkv`，算子类型 `FiUnpermuteQkv`，工作区上界 16777216 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/unpermute_qkv/cases.py)，脚本是 [`test_unpermute_qkv.py`](../../../tests/operators/test_unpermute_qkv.py)。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
