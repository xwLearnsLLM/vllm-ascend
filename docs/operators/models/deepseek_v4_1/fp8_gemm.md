# fp8_gemm

用于 DeepSeek DSV4.1 的 Q-A/SWA-KV 联合投影。支持 MXFP8 × MXFP8 和 MXFP4 × MXFP4，将矩阵乘结果写入 BF16 输出缓冲区。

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

每个操作数包含 E4M3FN 或打包 E2M1 数据矩阵，以及打包的 UE8M0 scale。每行沿 K 轴每 32 个元素共用一个 scale 指数 `e`，对应倍率 `2 ** (e - 127)`。矩阵乘使用反量化后的数值，以 FP32 累加并以 BF16 写回。算子采用 Identity 后处理。

```text
d = dequant(a_data, a_scale) @ dequant(b_data, b_scale).T
```

## 函数原型

```text
flashinfer.deepseek_v4_1.fp8_gemm(
    a,
    b,
    d,
    *,
    recipe=None,
    epilogue=None,
    backend=None,
    kernel_id=None,
)
```

`torch.ops.flashinfer.deepseek_v4_1_fp8_gemm` 接受同样的参数。`*` 后的参数按关键字传入。后端自动选择见[公共入口约定](../../README.md#公共入口约定)。

## 参数说明

所有张量位于同一张 NPU，并采用 ND 格式。

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `a` | 必选 | tuple[Tensor, Tensor] | `(a_data, a_scale)` |
| ↳ `a_data` | 必选 | float8_e4m3fn / int8 | 连续输入矩阵，FP8 为 `[M, 5120]`，FP4 打包后为 `[M, 2560]` |
| ↳ `a_scale` | 必选 | int16 | 列主序的打包 scale，`[M, 80]` |
| `b` | 必选 | tuple[Tensor, Tensor] | `(b_data, b_scale)` |
| ↳ `b_data` | 必选 | 同 `a_data` | 连续权重矩阵，FP8 为 `[1792, 5120]`，FP4 打包后为 `[1792, 2560]` |
| ↳ `b_scale` | 必选 | int16 | 列主序的打包 scale，`[1792, 80]` |
| `d` | 必选 | bfloat16 | 预分配输出，连续存储，`[M, 1792]` |
| `recipe` | 可选 | tuple[int, int, int] | 默认 `None`，等价于 `(1, 1, 32)`。按 A 每行、B 每行、K 每 32 个元素分组，仅支持这一组合 |
| `epilogue` | 可选 | str | 默认 `None`，与 `"identity"`、`"Identity"` 等价，均使用 Identity |
| `backend` | 可选 | str / Backend | 默认 `None`，可用 `"auto"`、`"ascendc"` 或 `Backend.ASCENDC` |
| `kernel_id` | 可选 | str | 默认 `None`，可指定[实现](#实现)中的 kernel ID |

## 输出说明

函数返回 `None`，将结果写入 `d`。输出与数据矩阵及 scale 的存储区域须互不重叠。

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `d` | bfloat16 | `[M, 1792]` |

## 维度约束

| 维度 | 取值范围 |
| --- | --- |
| `M` | `[0, 2147483647]`，运行时确定 |
| `N` | `1792` |
| `K` | `5120` |

`M=0` 时校验张量元数据后返回。`N` 和 `K` 编译期固定。非空输入还须满足显存容量和设备分块限制。 [选块实现](../../../../csrc/kernels/models/deepseek_v4_1/fp8_gemm/op_host/tiling.hpp)

- FP4 沿 K 轴打包。一个 `int8` 字节保存两个连续的 E2M1，低 4 位对应较早的元素，高 4 位对应下一个元素。表中的 `K=5120` 是打包前的逻辑长度。
- 一个 `int16` 打包相邻的两个 K32 指数，低 8 位对应前一组，高 8 位对应后一组。K=5120 时每行包含 160 个 K32 指数，打包成 80 个 `int16`。
- `rows` 为 scale 的逻辑行数。非空 scale 须满足 `stride(0) == 1` 且 `stride(1) >= rows`。允许列间有填充，后端在需要时整理为紧凑列主序。

### 输入校验

- 逻辑 `(K, N)` 固定为 `(5120, 1792)`。非法尺寸、操作数精度混用、FP4 物理形状不符、scale 类型或步幅不合规，以及非 BF16 的输出都会在启动前报错。`recipe` 只接受 `None` 或 `(1, 1, 32)`。调用方须按上述位序构造 FP4 数据和 scale。
- `epilogue` 仅支持 Identity。其他字符串会在启动前报 `ValueError`。`sfd`、`c`、`alpha`、`recipe_a`、`recipe_b`、`compiled_dims`、`disable_ue8m0_cast`、`trans_a` 和 `trans_b` 均不在接口签名中。
- 非空输入在调度时校验 `backend` 和 `kernel_id`。显式 `kernel_id` 锁定实现，找不到可用实现时会报调度错误。

## dtype 组合

| `a_data` | `a_scale` | `b_data` | `b_scale` | `d` |
| --- | --- | --- | --- | --- |
| float8_e4m3fn | int16 | float8_e4m3fn | int16 | bfloat16 |
| int8（打包 E2M1） | int16 | int8（打包 E2M1） | int16 | bfloat16 |

## 调用示例

下面使用指数 `0x7F`，其对应倍率为 1。将连续张量转置，构造列主序 scale。

```python
import torch
import torch_npu
import flashinfer

torch_npu.npu.config.allow_internal_format = False

m, n, k = 32, 1792, 5120
a_data = torch.randn(m, k).to(torch.float8_e4m3fn).npu()
b_data = torch.randn(n, k).to(torch.float8_e4m3fn).npu()
a_scale = torch.full((k // 64, m), 0x7F7F, dtype=torch.int16, device="npu").T
b_scale = torch.full((k // 64, n), 0x7F7F, dtype=torch.int16, device="npu").T
d = torch.empty((m, n), dtype=torch.bfloat16, device="npu")

flashinfer.deepseek_v4_1.fp8_gemm((a_data, a_scale), (b_data, b_scale), d, recipe=(1, 1, 32), epilogue="identity")
```

FP4 调用复用上述 scale 和输出形状。下面用 `0x22` 打包两个 E2M1 的 `1.0`。

```python
a_fp4 = torch.full((m, k // 2), 0x22, dtype=torch.int8, device="npu")
b_fp4 = torch.full((n, k // 2), 0x22, dtype=torch.int8, device="npu")
flashinfer.deepseek_v4_1.fp8_gemm((a_fp4, a_scale), (b_fp4, b_scale), d, recipe=(1, 1, 32))
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/deepseek_v4_1/fp8_gemm/native/Ascend950` | AOT | 禁止 |

Host 根据实际 Cube 核数和 `M` 选择切块，并选择 Cube 直写或混合核入口。算子工作区为 0 字节。 [公共定义](../../../../flashinfer/operators/models/deepseek_v4_1/fp8_gemm/operator.py) · [Ascend C 后端](../../../../flashinfer/ascendc/models/deepseek_v4_1/fp8_gemm/implementation.py) · [设备源码](../../../../csrc/kernels/models/deepseek_v4_1/fp8_gemm/) · [源码构建环境](../../../ascendc_aot.md#源码环境准备)

## 数值验证

设备测试为 FP8 × FP8 和 FP4 × FP4 各覆盖 7 个 `M`，包含非对齐行数和带填充的 scale。每组通过 Python 和 Torch 入口写入 `d`，与 CPU 解包、FP64 反量化及矩阵乘参考比较。输出比较使用 `atol=0.005` 和 `rtol=0.008`。Meta 张量测试检查非法 K/N、recipe、混合输入类型和未按 K 轴打包的 FP4。 [测试用例](../../../../flashinfer/operators/models/deepseek_v4_1/fp8_gemm/cases.py) · [测试源码](../../../../tests/operators/models/deepseek_v4_1/test_fp8_gemm.py)

在仓库根目录运行测试。第一条可在 CPU 环境运行，第二条需要 Ascend 950 及 AOT 构建环境。 [测试与支持声明](../../../development/testing.md)

```bash
python -B -m pytest -q tests/operators/models/deepseek_v4_1/test_fp8_gemm.py -k rejects
python -B tools/run_regression.py tests/operators/models/deepseek_v4_1/test_fp8_gemm.py
```
