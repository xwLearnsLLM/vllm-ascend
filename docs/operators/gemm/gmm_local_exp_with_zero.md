# gmm_local_exp_with_zero

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

按每专家 token 数做本地专家分组矩阵乘。非本地的输出行清零。

本算子与 [`gmm_local_exp`](gmm_local_exp.md) 迁自同一来源，共用参数、`group_list` 语义、`trans_b`/`is_b_nz`/`type_promotion` 取值、NZ 权重打包方式和构建命令，只有非本地行的处理不同：本算子把它们清零，`gmm_local_exp` 保留原值。调用契约见该页。

## 函数原型

```text
flashinfer.gmm_local_exp_with_zero(
    x,
    weight,
    group_list,
    exp_start_idx,
    exp_end_idx,
    *,
    trans_a=False,
    trans_b=False,
    is_b_nz=False,
    type_promotion=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.gmm_local_exp_with_zero`，同一函数也装在 `flashinfer.gemm` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | float16 | `[M,K]` |
| `weight` | 必选 | float16 | `[E,W0,W1]` |
| `group_list` | 必选 | int32 | `[G]` |
| `trans_b` | 可选 | bool | 默认 `False` |
| `is_b_nz` | 可选 | bool | 默认 `False` |
| `exp_start_idx` | 必选 | int64 | `[0, INT32_MAX]` |
| `exp_end_idx` | 必选 | int64 | `[1, INT32_MAX]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `y` | float16 | `[M,N]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `M` | `[1, INT32_MAX]` | `1` |
| `K` | `[1, INT32_MAX]` | `1` |
| `E` | `[1, INT32_MAX]` | `1` |
| `W0` | `[1, INT32_MAX]` | `1` |
| `W1` | `[1, INT32_MAX]` | `1` |
| `G` | `[1, INT32_MAX]` | `1` |
| `N` | `[1, INT32_MAX]` | `1` |

## dtype 组合

共 4 组，不在表内的组合会被能力检查拒绝。列顺序为 `x`、`weight`、`group_list`、`y`。

```text
  float16, float16, int32, float16
  float16, float16, int32, float32
  bfloat16, bfloat16, int32, bfloat16
  bfloat16, bfloat16, int32, float32
```

## 调用示例

调用方式与 [`gmm_local_exp`](gmm_local_exp.md#调用示例) 完全一致，把函数名换成 `flashinfer.gmm_local_exp_with_zero` 即可；两者只在非本地行的处理上不同。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/gemm/gmm_local_exp_with_zero/native/Ascend910B` | aot | 禁止 |
| `ascendc/gemm/gmm_local_exp_with_zero/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/gemm/gmm_local_exp_with_zero`，算子类型 `GmmLocalExpWithZero`，工作区上界 16777216 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/gemm/gmm_local_exp_with_zero/cases.py)，脚本是 [`test_gmm_local_exp_with_zero.py`](../../../tests/operators/test_gmm_local_exp_with_zero.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `y` | 0.125 | 0.015 |

`cases.py` 另外定义了 `tolerances`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。

独立 CPU 标杆与全 tiling-key 用例在两个公共算子的 `cases.py`，局部区间、空专家、输出保留、极小输出和非法元数据专项测试在 `tests/operators/test_gmm_local_exp.py`。迁移时修正了 WithZero 空闲尾核清零长度的无符号下溢，未归一两套接口。
