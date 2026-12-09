# grouped_matmul_k_dim

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`、`reference`。未声明图捕获能力。

## 功能说明

`grouped_matmul_k_dim` 使用 Ascend910B/Ascend910C 共用的 arch22 AOT，分组沿共享 K 轴：`x` 为 `[M,TotalK]`（`trans_a=True` 时 `[TotalK,M]`），`weight` 为 `[TotalK,N]`，每组只乘属于自己的一段 K，因此输出是 `[G,M,N]`，每组一块独立结果，不做行方向拼接。

`group_list` 是 INT64 累积前缀而非每组长度：第 `g` 项是第 `g` 组在 K 轴上的**结束**位置，第 0 组从 0 开始，末项必须等于 `TotalK`。公共层在派发前校验非负、非递减与末项，空组（相邻两项相等）合法，其输出由运行前清零保证为 0，不读未初始化显存。

计算类型为 FP16/BF16、Cube 内 FP32 累加，输出可为同类型或 FP32；`fp32_output=True` 对应移植来源 `gmm_k_dim` 的 `type_promotion` 参数。四种 dtype 组合 × `trans_a` 两态对应 8 个 tiling key，纯 cube 核执行，vector 核直接退出。

`tiling` 以 `singleM/singleN=256` 划分基本块，`baseM/baseN/baseK` 由 L0A/L0B/L0C 容量反推；`dimM`、`dimN` 同时不小于 12，或满足 kernel 中另外两种块数比例条件时改用对角线扫描，否则走行优先。当前用例最大 `M=128`、`N=256`，`dimM`/`dimN` 均为 1，对角线扫描分支**未在真机验证**。

限制：仅 ND；`x` 行 stride 与 `N` 不超过 65535（Ascend C matmul 的 stride 上界）；`group_list` 长度与每组 K 长度需为正。本算子与 `grouped_matmul_swiglu_quant` 的分组方向不同——后者按 M 分组、前缀以 M 结束，二者不可互换。

## 函数原型

```text
flashinfer.grouped_matmul_k_dim(
    x,
    weight,
    group_list,
    *,
    trans_a=False,
    fp32_output=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.grouped_matmul_k_dim`，同一函数也装在 `flashinfer.gemm` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | float16 | `[XA,XB]` |
| `weight` | 必选 | float16 | `[WA,N]` |
| `group_list` | 必选 | int64 | `[L]` |
| `trans_a` | 可选 | bool | 默认 `False` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `y` | float16 | `[G,YM,N]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `XA` | `[1, INT32_MAX]` | `1` |
| `XB` | `[1, 65535]` | `1` |
| `WA` | `[1, INT32_MAX]` | `1` |
| `N` | `[1, 65535]` | `1` |
| `L` | `[1, 1048576]` | `1` |
| `G` | `[1, 1048576]` | `1` |
| `YM` | `[1, INT32_MAX]` | `1` |

## dtype 组合

共 4 组，不在表内的组合会被能力检查拒绝。列顺序为 `x`、`weight`、`group_list`、`y`。

```text
  float16, float16, int64, float16
  float16, float16, int64, float32
  bfloat16, bfloat16, int64, bfloat16
  bfloat16, bfloat16, int64, float32
```

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/gemm/grouped_matmul_k_dim/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer

x = torch.randn(64, 96).half().npu()      # [M, K]，K = 32 + 0 + 48 + 16
weight = torch.randn(96, 96).half().npu()  # [K, N]
group_list = torch.tensor([32, 32, 80, 96], dtype=torch.int64).npu()  # K 轴累积前缀

y = flashinfer.grouped_matmul_k_dim(x, weight, group_list)  # [4, 64, 96]
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/gemm/grouped_matmul_k_dim/native/op_package/Ascend910B` | aot | 禁止 |
| `ascendc/gemm/grouped_matmul_k_dim/native/op_package/Ascend910C` | aot | 禁止 |
| `reference/gemm/grouped_matmul_k_dim_v1` | none | — |

设备源码在 `csrc/kernels/gemm/grouped_matmul_k_dim`，算子类型 `FiGroupedMatmulKDim`，工作区上界 16777216 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/gemm/grouped_matmul_k_dim/cases.py)，脚本是 [`test_grouped_matmul_k_dim.py`](../../../tests/operators/test_grouped_matmul_k_dim.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `y` | 0.01 | 0.02 |

`cases.py` 另外定义了 `tolerances`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
