# gmm_local_exp

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

按每专家 token 数做本地专家分组矩阵乘。非本地的输出行保持不变，对全新分配的输出张量而言其内容未定义。

两个算子分别从 ops-transformer PR #12993 迁入，保留独立的原生 OpType、ACLNN 接口和设备实现。

- `x` 为 `[M,K]`；`weight` 仅包含本地专家，非转置为 `[E,K,N]`，`trans_b=True` 时为 `[E,N,K]`，其中 `E = exp_end_idx - exp_start_idx`。
- `group_list` 是 Device 上的一维 INT32 逐专家 token 数，**不是累计边界**。计数必须非负且总和等于 M，token 已按全局专家顺序排列。调用者负责计数有效性；接口不会将整张计数表拷回 Host，kernel 在 Device 上累加并计算切片边界。原 PR Torch wrapper 的 INT64 到 INT32 便利转换不属于原生 ABI；使用这里的接口时显式传 INT32。
- 本地专家区间为左闭右开 `[exp_start_idx, exp_end_idx)`。两者均返回 `[M,N]`，只计算本地专家的行；普通版保留其他行的原值（新分配输出时这些行未定义），WithZero 版将其他行清零。`out=` 可提供预分配输出，并保留对象身份。
- `x`/`weight` 使用相同 FP16 或 BF16；默认输出同 dtype，`type_promotion=True` 输出 FP32。`trans_a=True` 不支持。
- `is_b_nz=True` 表示按 NZ 字节排布读取权重，不执行格式转换，要求 `trans_b=True` 且 K、N 均为 16 的倍数。保留原实现的“ND Tensor 承载已打包 NZ 数据”用法；不能将普通 ND 数值直接标为 NZ。真实 FRACTAL_NZ 描述符同样要求属性与实际字节排布匹配。

## 函数原型

```text
flashinfer.gmm_local_exp(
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

公共入口 `flashinfer.gmm_local_exp`，同一函数也装在 `flashinfer.gemm` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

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

```python
y = flashinfer.gmm_local_exp(
    x, weight, group_list, exp_start_idx, exp_end_idx,
    trans_b=False, is_b_nz=False, type_promotion=False,
)
y_zero = flashinfer.gmm_local_exp_with_zero(
    x, weight, group_list, exp_start_idx, exp_end_idx,
    trans_b=False, is_b_nz=False, type_promotion=False,
)
```

原 PR 的手工打包方式如下（输入 `weight` 的逻辑形状为 `[E,N,K]`）：

```python
packed = weight.reshape(E, N, K // 16, 16).permute(0, 2, 1, 3).contiguous().reshape(E, N, K)
y = flashinfer.gmm_local_exp(x, packed, group_list, start, end, trans_b=True, is_b_nz=True)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/gemm/gmm_local_exp/native/Ascend910B` | aot | 禁止 |
| `ascendc/gemm/gmm_local_exp/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/gemm/gmm_local_exp`，算子类型 `GmmLocalExp`，工作区上界 16777216 字节。

## 构建

声明提供 Ascend910B/Ascend910C 两个目标，A3 真机结果未验证；不声明图捕获支持。构建两套 A2 原生包：

```bash
python -B -m flashinfer.operators build \
  --kernel-id ascendc/gemm/gmm_local_exp/native/Ascend910B \
  --kernel-id ascendc/gemm/gmm_local_exp_with_zero/native/Ascend910B \
  --output-dir build/gmm-release
```

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/gemm/gmm_local_exp/cases.py)，脚本是 [`test_gmm_local_exp.py`](../../../tests/operators/test_gmm_local_exp.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `y` | 0.125 | 0.015 |

`cases.py` 另外定义了 `tolerances`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。

独立 CPU 标杆与全 tiling-key 用例在两个公共算子的 `cases.py`，局部区间、空专家、输出保留、极小输出和非法元数据专项测试在 `tests/operators/test_gmm_local_exp.py`。迁移时修正了 WithZero 空闲尾核清零长度的无符号下溢，未归一两套接口。
