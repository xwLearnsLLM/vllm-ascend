# grouped_matmul_swiglu_quant

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

`grouped_matmul_swiglu_quant` 使用 Ascend910B/Ascend910C 共用的 arch22 AOT：grouped integer GEMM → 反量化 → SwiGLU → 逐 token INT8 量化，返回 `[M,N/2]` INT8 输出与 `[M]` FP32 scale。

A8W8 与 A8W4 按完整组合声明，不是对任意存储 dtype 的笛卡尔积支持。A8W4 的 INT32 carrier 表示打包 INT4，某些 scale 由 INT64 carrier 保存 UINT64 位模式；这属于位解释，不是普通数值 cast。ND/NZ 排布、scale 的 per-channel/per-group 与 K/N 对齐由具体 case/binding 联合限制。

`group_list` 是非负、非递减并以 M 结束的专家前缀，可含空专家。A8W8 的 bias/offset 不作为有效计算语义，显式拒绝；A8W4 的 bias 参数承载辅助矩阵。权重打包必须与 native 的 INT4/NZ 字节顺序一致，不能以 Torch shape/dtype/format 元数据相同代替。

公共层保留量化/裁剪语义与必要值检查，后端 runner 适配真实属性与存储。该实现 AOT-only、NOT_CAPTURABLE；分组 GEMM 不等于提供专家并行或分布式路由。

## 函数原型

```text
flashinfer.grouped_matmul_swiglu_quant(
    x,
    weight,
    weight_scale,
    x_scale,
    group_list,
    *,
    bias=None,
    offset=None,
    swiglu_limit=0.0,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.grouped_matmul_swiglu_quant`，同一函数也装在 `flashinfer.gemm` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | int8 | `[M,K]` |
| `weight` | 必选 | int8 | `[E,K,P]` |
| `weight_scale` | 必选 | float32 | `[E,N]` 或 `[E,G,N]` |
| `x_scale` | 必选 | float32 | `[M]` |
| `weight_assistance_matrix` | 可选 | float32 | `[E,N]` |
| `group_list` | 必选 | int64 | `[L]` |
| `is_enable_weight_assistance_matrix` | 必选 | bool | 默认 `False` |
| `dequant_mode` | 必选 | int64 | 默认 `0`，`[0, 1]` |
| `limited` | 必选 | float64 | 默认 `0.0`，`[0.0, 3.4028234663852886e+38]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `y` | int8 | `[M,D]` |
| `y_scale` | float32 | `[M]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `M` | `[1, 1048576]` | `1` |
| `K` | `[16, 65520]` | `16` |
| `E` | `[1, 4096]` | `1` |
| `P` | `[1, 10240]` | `1` |
| `N` | `[32, 10240]` | `32` |
| `D` | `[16, 5120]` | `16` |
| `G` | `[1, 4096]` | `1` |
| `L` | `[1, 4096]` | `1` |

## dtype 组合

共 4 组，不在表内的组合会被能力检查拒绝。列顺序为 `x`、`weight`、`weight_scale`、`x_scale`、`weight_assistance_matrix`、`group_list`、`y`、`y_scale`。

```text
  int8, int8, float32, float32, float32, int64, int8, float32
  int8, int8, float16, float32, float32, int64, int8, float32
  int8, int8, bfloat16, float32, float32, int64, int8, float32
  int8, int32, int64, float32, float32, int64, int8, float32
```

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/gemm/grouped_matmul_swiglu_quant/cases.py) 的默认样例。下面是 ND 布局的 INT8 权重路径；NZ 权重先经 `torch_npu.npu_format_cast(weight, 29)`，INT4 打包变体的构造见同一个 `sample`。

```python
import torch
import torch_npu
import flashinfer

x = torch.randint(-5, 6, (17, 256), dtype=torch.int8).npu()
weight = torch.randint(-5, 6, (3, 256, 256), dtype=torch.int8).npu()
weight_scale = (torch.rand(3, 256) * 0.004 + 0.002).npu()
x_scale = (torch.rand(17) * 0.05 + 0.01).npu()
group_list = torch.tensor([8, 8, 17], dtype=torch.int64).npu()

y, y_scale = flashinfer.grouped_matmul_swiglu_quant(
    x, weight, weight_scale, x_scale, group_list,
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/gemm/grouped_matmul_swiglu_quant/native/op_package/Ascend910B` | aot | 禁止 |
| `ascendc/gemm/grouped_matmul_swiglu_quant/native/op_package/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/gemm/grouped_matmul_swiglu_quant`，算子类型 `FiGroupedMatmulSwigluQuant`，工作区上界 83886080 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/gemm/grouped_matmul_swiglu_quant/cases.py)，脚本是 [`test_grouped_matmul_swiglu_quant.py`](../../../tests/operators/test_grouped_matmul_swiglu_quant.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `output` | 1 | 0.005 |
| `output_scale` | 1e-07 | 0.01 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
