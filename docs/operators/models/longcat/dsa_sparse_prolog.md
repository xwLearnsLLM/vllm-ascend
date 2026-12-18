# dsa_sparse_prolog

DsaSparseProlog 用于 DeepSeek Sparse Attention（DSA）模块吸收模式下的前向预处理。一次调用返回多头 Query、压缩 KV、各头共享的 Key 位置分量，以及供 Indexer 和反向计算使用的中间量。

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      ×     |
|<term>Atlas A3系列产品</term>|      √     |
|<term>Atlas A2系列产品</term>|      √     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

LongCat 模型通过 `flashinfer.longcat.dsa_sparse_prolog` 在 DeepSeek Sparse Attention（DSA）吸收模式下完成前向预处理。算子对 `token_x` 做两路投影。

- Query 下投影经 RMSNorm 得到 `qr`，供 Indexer 和上投影使用。上投影结果按头拆分，两部分都乘以 Query 缩放因子。前一部分输出为 `q_nope`，后一部分经旋转位置编码（RoPE）后输出为 `q_pe`。
- KV 联合投影的前一部分经 RMSNorm 和缩放后输出为 `ct_kv`，后一部分只做 RoPE，得到各头共享的 `k_pe`。

算子还返回两路归一化前的向量和均方根倒数。完整公式见[算子 README](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/README.md#计算公式)。

## 函数原型

```text
flashinfer.longcat.dsa_sparse_prolog(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    *,
    rmsnorm_epsilon_cq=1e-05,
    rmsnorm_epsilon_ckv=1e-05,
    mla_scale_q_lora=0.0,
    mla_scale_kv_lora=0.0,
    qk_nope_head_dim=128,
    is_type_demotion=False,
    apply_rope_fusion=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

该算子仅通过 `flashinfer.longcat` 命名空间导出。`*` 后的参数仅支持按关键字传入。`out`、`backend` 和 `kernel_id` 遵循[公共入口约定](../../README.md#公共入口约定)。

## 参数说明

8 个输入须在同一张 NPU 上连续存储，统一使用 `float16` 或 `bfloat16`。除投影权重外，输入均为 ND。下表列出权重参与矩阵乘时的逻辑形状，转置和 NZ 存储方式见[维度约束](#维度约束)。

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `token_x` | 必选 | float16 / bfloat16 | 输入隐藏状态，`[T,He]` 或 `[B,S,He]` |
| `weight_dq` | 必选 | 同 `token_x` | Query 下投影，`[He,Hcq]` |
| `weight_uq_qr` | 必选 | 同 `token_x` | Query 上投影，`[Hcq,N*(D+Dr)]` |
| `weight_dkv_kr` | 必选 | 同 `token_x` | KV 联合投影，`[He,Hckv+Dr]` |
| `rmsnorm_gamma_cq` | 必选 | 同 `token_x` | Query 的 RMSNorm 权重，`[Hcq]` |
| `rmsnorm_gamma_ckv` | 必选 | 同 `token_x` | 压缩 KV 的 RMSNorm 权重，`[Hckv]` |
| `rope_sin` | 必选 | 同 `token_x` | 正弦表，`[T,Dr]` 或 `[B,S,Dr]` |
| `rope_cos` | 必选 | 同 `token_x` | 余弦表，形状与 `rope_sin` 相同 |
| `rmsnorm_epsilon_cq` | 可选 | float64 | Query 的 RMSNorm 稳定项，默认 `1e-5`，范围 `[0, 1]` |
| `rmsnorm_epsilon_ckv` | 可选 | float64 | 压缩 KV 的 RMSNorm 稳定项，默认 `1e-5`，范围 `[0, 1]` |
| `mla_scale_q_lora` | 可选 | float64 | Query 缩放因子，默认 `0.0`，自动推导值为 `sqrt(He/Hcq)` |
| `mla_scale_kv_lora` | 可选 | float64 | 压缩 KV 缩放因子，默认 `0.0`，自动推导值为 `sqrt(He/Hckv)` |
| `qk_nope_head_dim` | 可选 | int64 | 每头非位置编码维度 `D`，默认 `128` |
| `is_type_demotion` | 可选 | bool | 是否将部分 RMSNorm 和非融合 RoPE 中间结果舍入到输入类型，默认 `False` |
| `apply_rope_fusion` | 可选 | bool | 是否对 Query 和 Key 使用融合 RoPE 路径，默认 `False` |

两个缩放参数须为 FP32 可表示的有限数。[Host 端](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/op_host/arch22/dsa_sparse_prolog_tiling.cpp)分别判断每路参数，值 `<= 1e-6` 时自动推导，否则使用传入值。需要保持原尺度时传 `1.0`。

## 输出说明

返回值是按下表排列的九元组。使用 `out=` 时须按此顺序提供全部九个连续 ND 张量，设备、形状和类型须与预期输出一致。输出之间及输出与输入之间的存储区域不得重叠。

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `q_nope` | 同 `token_x` | `[T,N,D]` 或 `[B,S,N,D]` |
| `q_pe` | 同 `token_x` | `[T,N,Dr]` 或 `[B,S,N,Dr]` |
| `ct_kv` | 同 `token_x` | `[T,Hckv]` 或 `[B,S,Hckv]` |
| `k_pe` | 同 `token_x` | `[T,1,Dr]` 或 `[B,S,1,Dr]` |
| `qr` | 同 `token_x` | `[T,Hcq]` 或 `[B,S,Hcq]` |
| `q_m` | 同 `token_x` | `[T,Hcq]` 或 `[B,S,Hcq]` |
| `q_rstd` | float32 | `[T,1]` 或 `[B,S,1]` |
| `ckv_m` | 同 `token_x` | `[T,Hckv]` 或 `[B,S,Hckv]` |
| `ckv_rstd` | float32 | `[T,1]` 或 `[B,S,1]` |

## 维度约束

- 不支持非连续输入。8 个输入张量和通过 `out` 提供的 9 个输出缓冲区均须连续。若切片或转置产生了非连续输入，请先调用 `.contiguous()`。详见[约束说明](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/README.md#约束说明)。
- `T` 为 token 数，`B` 为批大小，`S` 为序列长度。两张 RoPE 表与 `token_x` 的前导维度必须逐维一致。`Dr` 由表的末维确定，所有 Query 头共用同一组位置编码。
- `He`、`Hcq`、`Hckv` 分别为隐藏层、Query 压缩和 KV 压缩维度。`weight_uq_qr` 的逻辑输出宽度须能被 `D + Dr` 整除，商为头数 `N`。每头的前 `D` 列是非位置编码分量，后 `Dr` 列是位置分量。
- 三个权重必须使用相同的格式和方向。设逻辑形状为 `[K,O]`，ND 权重可全部按 `[K,O]` 传入，或全部转置并连续化为 `[O,K]`。将 `[K,O]` 转为 FRACTAL_NZ 时，物理形状为 `[O/16,K/16,16,16]`，`K` 和 `O` 均须为 16 的倍数。

下表列出[后端声明](../../../../flashinfer/ascendc/models/longcat/dsa_sparse_prolog/implementation.py)的单维范围。实际组合还须满足 [arch22 的分块、对齐和片上容量限制](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/README.md#维度范围)。

| 维度 | 取值范围 |
| --- | --- |
| `T`、`S` | `[1, 1048576]` |
| `B` | `[1, 4096]` |
| `He` | `[1, 16384]` |
| `Hcq`、`Hckv` | `[1, 8192]` |
| `Dr` | `[1, 512]` |
| `N` | `[1, 256]` |
| `D` | `[1, 1024]` |
| 二维权重的每一维 | `[1, 32768]` |
| 四维 NZ 权重的前两维 | `[1, 4096]` |

## dtype 组合

| 全部输入 | `q_rstd`、`ckv_rstd` | 其余七个输出 |
| --- | --- | --- |
| bfloat16 | float32 | bfloat16 |
| float16 | float32 | float16 |

## 调用示例

下面使用[完整 Python 示例](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/README.md#python-调用示例)中的输入规格。`He=8192`、`Hcq=1536`、`Hckv=512`、`N=64`、`D=128`、`Dr=64` 时，三个 ND 权重的逻辑形状依次为 `[8192,1536]`、`[1536,12288]` 和 `[8192,576]`。

```python
import flashinfer

q_nope, q_pe, ct_kv, k_pe, qr, q_m, q_rstd, ckv_m, ckv_rstd = flashinfer.longcat.dsa_sparse_prolog(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    rmsnorm_epsilon_cq=1e-6,
    rmsnorm_epsilon_ckv=1e-6,
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/longcat/dsa_sparse_prolog/native/Ascend910B` | aot | 禁止 |
| `ascendc/longcat/dsa_sparse_prolog/native/Ascend910C` | aot | 禁止 |

[公共定义](../../../../flashinfer/operators/models/longcat/dsa_sparse_prolog/operator.py)将算子注册为 `longcat.dsa_sparse_prolog`。[Ascend C 后端](../../../../flashinfer/ascendc/models/longcat/dsa_sparse_prolog/implementation.py)使用 [`DsaSparseProlog` 设备实现](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/)，工作区上界为 128 MiB。源码构建步骤见[环境与源码构建](../../../../csrc/kernels/models/longcat/dsa_sparse_prolog/README.md#环境与源码构建)。

## 数值验证

[接口单元测试](../../../../tests/operators/models/longcat/test_dsa_sparse_prolog_api.py)使用 PyTorch Meta 张量检查 LongCat 命名空间及导出范围、A2/A3 注册信息、输出形状和类型、`out` 复用及非法输入。该测试无需 NPU，其中四维 NZ 权重仅用于检查推形。

[设备数值测试](../../../../tests/operators/models/longcat/test_dsa_sparse_prolog.py)为 A2 和 A3 各收集 [`cases.py`](../../../../flashinfer/operators/models/longcat/dsa_sparse_prolog/cases.py) 中的 6 条用例。去掉仅名称不同的重复项后，共有 5 种配置，覆盖二维和三维输入、BF16 和 FP16、两种 ND 权重方向及显式和自动缩放。所有配置均使用 `is_type_demotion=True`、`apply_rope_fusion=False`。NZ 权重、关闭降精和开启融合 RoPE 的数值结果需另行验证。

在仓库根目录分别运行以下命令。第二条需要对应芯片和[源码构建环境](../../../ascendc_aot.md#源码环境准备)。

```bash
python -B -m pytest -q tests/operators/models/longcat/test_dsa_sparse_prolog_api.py
python -B tools/run_regression.py tests/operators/models/longcat/test_dsa_sparse_prolog.py
```

设备测试通过公开接口计算九个输出，逐项与 PyTorch CPU 参考结果比较，使用以下绝对和相对容差。

| 输出 | atol | rtol |
| --- | --- | --- |
| `q_nope` | 0.08 | 0.05 |
| `q_pe` | 0.08 | 0.05 |
| `ct_kv` | 0.08 | 0.05 |
| `k_pe` | 0.08 | 0.05 |
| `qr` | 0.08 | 0.05 |
| `q_m` | 0.08 | 0.05 |
| `q_rstd` | 0.005 | 0.005 |
| `ckv_m` | 0.08 | 0.05 |
| `ckv_rstd` | 0.005 | 0.005 |

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../../tests/README.md#怎么跑)。
