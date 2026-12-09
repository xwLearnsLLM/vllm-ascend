# permute_qkv

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

接收 `q[S,B,Nq,D]` 和 `k/v[S,B,Nkv,D]`。`split_size` 表示组数。每组顺序存放该组的 Q、K、V 头，返回一个连续的 `[Nq+2*Nkv,S,B,D]` 张量。例如 `Nq=4, Nkv=2, split_size=2` 时，输出头顺序为 `Q0,Q1,K0,V0,Q2,Q3,K1,V1`。

三个输入取相同的 FP16 或 BF16 类型，维度均为正数，存储为连续 ND。四维 NPU 张量可用 `torch_npu.npu_format_cast(t, 2)` 准备。`Nq` 须能被 `Nkv` 整除，`Nkv` 须能被 `split_size` 整除。arch22 还要求 `D` 为 16 的倍数，`Nq <= 4095`，输出最多 `2**31-1` 个元素。`S*B` 为偶数时至少两行 Q 需要放入 180 KiB 的 UB，为奇数时至少一行，每行占 `2*Nq*D` 字节。

## 函数原型

```text
flashinfer.permute_qkv(q, k, v, split_size, *, out=None, backend=None, kernel_id=None)
```

公共入口 `flashinfer.permute_qkv`，同一函数也装在 `flashinfer.attention` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 必选 | float16 | `[S,B,Nq,D]` |
| `k` | 必选 | float16 | `[S,B,Nkv,D]` |
| `v` | 必选 | float16 | `[S,B,Nkv,D]` |
| `split_size` | 必选 | int64 | `[1, 4095]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `output` | float16 | `[Nout,S,B,D]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `S` | `[1, INT32_MAX]` | `1` |
| `B` | `[1, INT32_MAX]` | `1` |
| `Nq` | `[1, 4095]` | `1` |
| `Nkv` | `[1, 4095]` | `1` |
| `Nout` | `[3, 12285]` | `1` |
| `D` | `[16, 92160]` | `16` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `q`、`k`、`v`、`output`。

```text
  float16, float16, float16, float16
  bfloat16, bfloat16, bfloat16, bfloat16
```

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/attention/permute_qkv/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer

q = torch_npu.npu_format_cast(torch.randn(3, 2, 8, 64).half().npu(), 2)
k = torch_npu.npu_format_cast(torch.randn(3, 2, 4, 64).half().npu(), 2)
v = torch_npu.npu_format_cast(torch.randn(3, 2, 4, 64).half().npu(), 2)

packed = flashinfer.permute_qkv(q, k, v, 2)  # [16, 3, 2, 64]
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/permute_qkv/native/Ascend910B` | aot | 禁止 |
| `ascendc/attention/permute_qkv/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/permute_qkv`，算子类型 `FiPermuteQkv`，工作区上界 16777216 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/permute_qkv/cases.py)，脚本是 [`test_permute_qkv.py`](../../../tests/operators/test_permute_qkv.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `output` | 0 | 0 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
