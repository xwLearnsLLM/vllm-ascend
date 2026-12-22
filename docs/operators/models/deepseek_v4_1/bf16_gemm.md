# bf16_gemm

用于 DeepSeek DSV4.1 的 C2 score/KV 联合投影和 LM head 投影。将两组 BF16 矩阵相乘并写入预分配的输出缓冲区。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

支持 28、32 或 36 个 Cube 核，Vector 核数须为 Cube 核数的两倍。已在 28 核和 32 核真机验证，36 核已完成离线选块验证。

## 功能说明

设 `a` 为 `[M, K]` 的输入矩阵，`b` 为 `[N, K]` 的权重矩阵。以 FP32 累加，按 `d` 的类型写回。算子采用 Identity 后处理。

```text
d = a @ b.T
```

## 函数原型

```text
flashinfer.deepseek_v4_1.bf16_gemm(
    a,
    b,
    d,
    *,
    epilogue=None,
    backend=None,
    kernel_id=None,
)
```

`torch.ops.flashinfer.deepseek_v4_1_bf16_gemm` 接受同样的参数。`*` 后的参数按关键字传入。后端自动选择见[公共入口约定](../../README.md#公共入口约定)。

## 参数说明

输入和输出矩阵位于同一张 NPU，采用连续 ND 存储。

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `a` | 必选 | bfloat16 | 输入矩阵，`[M, 5120]` |
| `b` | 必选 | bfloat16 | 权重矩阵，`[N, 5120]` |
| `d` | 必选 | float32 / bfloat16 | 预分配输出，`[M, N]`，类型随投影变化 |
| `epilogue` | 可选 | str | 默认 `None`，与 `"identity"`、`"Identity"` 等价，均使用 Identity |
| `backend` | 可选 | str / Backend | 默认 `None`，可用 `"auto"`、`"ascendc"` 或 `Backend.ASCENDC` |
| `kernel_id` | 可选 | str | 默认 `None`，可指定[实现](#实现)中的 kernel ID |

## 输出说明

函数返回 `None`，将结果写入 `d`。输出与输入的存储区域须互不重叠。

| 模型用法 | 输出 | dtype | 形状 |
| --- | --- | --- | --- |
| C2 score/KV 投影 | `d` | float32 | `[M, 1024]` |
| LM head（TP=1） | `d` | bfloat16 | `[M, 129280]` |

DSV4.1 的联合投影显式分配 FP32 输出，两份宽度为 512 的投影合为 `N=1024`。词表投影从 BF16 输入创建输出，模型中的该快路径适用于 `TP=1`、`M=192/256`，权重形状为 `[129280, 5120]`。

## 维度约束

| 维度 | 取值范围 |
| --- | --- |
| `M` | `[0, 2147483647]`，运行时确定 |
| `N` | `1024` 或 `129280` |
| `K` | `5120` |

`M=0` 时校验张量元数据后返回。`N` 和 `K` 编译期固定。非空输入还须满足显存容量和设备分块限制。Host 分块限制见[选块实现](../../../../csrc/kernels/models/deepseek_v4_1/bf16_gemm/op_host/model_tiling.hpp)。

### 输入校验

- 两个输入的收缩维都须为 `5120`，权重行数须为 `1024` 或 `129280`。非法 `K/N`、矩阵形状、dtype、布局或设备会在启动前报错。
- `epilogue` 仅支持 Identity。其他字符串会在启动前报 `ValueError`。`c`、`alpha`、`compiled_dims`、`trans_a` 和 `trans_b` 均不在接口签名中。
- 非空输入在调度时校验 `backend` 和 `kernel_id`。显式 `kernel_id` 锁定实现，找不到可用实现时会报调度错误。

## dtype 组合

| `a` | `b` | `d` | `N` |
| --- | --- | --- | ---: |
| bfloat16 | bfloat16 | float32 | 1024 |
| bfloat16 | bfloat16 | bfloat16 | 129280 |

## 调用示例

```python
import torch
import torch_npu
import flashinfer

torch_npu.npu.config.allow_internal_format = False

a = torch.randn((128, 5120), dtype=torch.bfloat16, device="npu")
b = torch.randn((1024, 5120), dtype=torch.bfloat16, device="npu")
d = torch.empty((128, 1024), dtype=torch.float32, device="npu")

flashinfer.deepseek_v4_1.bf16_gemm(a, b, d, epilogue="identity")
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/deepseek_v4_1/bf16_gemm/runtime_tiled/Ascend950` | AOT | 禁止 |

Host 根据实际 Cube 核数和 `M` 选择切块，并选择 Cube 直写或混合核入口。算子工作区为 0 字节。 [公共定义](../../../../flashinfer/operators/models/deepseek_v4_1/bf16_gemm/operator.py) · [Ascend C 后端](../../../../flashinfer/ascendc/models/deepseek_v4_1/bf16_gemm/implementation.py) · [设备源码](../../../../csrc/kernels/models/deepseek_v4_1/bf16_gemm/) · [源码构建环境](../../../ascendc_aot.md#源码环境准备)

## 数值验证

设备测试覆盖 6 组 `(M, N)`，包括两种输出类型和含尾块的形状。每组同时调用 Python 和 Torch 入口，比较写入 `d` 的结果与 FP64 CPU 矩阵乘参考。Meta 张量测试检查非法 K/N 和输出类型。 [测试用例](../../../../flashinfer/operators/models/deepseek_v4_1/bf16_gemm/cases.py) · [测试源码](../../../../tests/operators/models/deepseek_v4_1/test_bf16_gemm.py)

| `d` dtype | atol | rtol |
| --- | ---: | ---: |
| float32 | 0.001 | 0.0001 |
| bfloat16 | 0.005 | 0.008 |

在仓库根目录运行测试。第一条可在 CPU 环境运行，第二条需要 Ascend 950 及 AOT 构建环境。 [测试与支持声明](../../../development/testing.md)

```bash
python -B -m pytest -q tests/operators/models/deepseek_v4_1/test_bf16_gemm.py -k rejects
python -B tools/run_regression.py tests/operators/models/deepseek_v4_1/test_bf16_gemm.py
```
