# swa_prolog

`swa_prolog` 用于 Step5 注意力的 BF16 前向预处理。它融合 Q、K、V 和门控投影、Q/K 逐头 RMSNorm 与旋转位置编码，并将 K、V 量化后原地写入 FP8 分页缓存。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

`flashinfer.step_v5.swa_prolog` 计算 `x @ weight.T`，将投影结果沿末维拆为宽度分别为 `3072`、`192`、`192`、`16` 的 Q、K、V 和 `gate`。每个 rank 有 16 个 Q 头和 1 个 KV 头，每头宽度为 192。

- Q 和 K 分别逐头进行 RMSNorm，按 `positions` 从 `cos` 和 `sin` 取表，对前 `2R` 维进行 RoPE。`zero_centered=True` 时，RMSNorm 使用 `gamma + 1`。投影和归一化结果分别在进入下一步前舍入至 BF16。
- V 使用 BF16 投影结果参与后续量化，`gate` 为 BF16 投影输出。
- 逐 token 将 K、V 转为 E4M3FN，再按 `slot_mapping` 写入分页缓存。每行的 FP32 scale 为 `max(max(abs(row)), 1e-10) / 448`。写入的数据除以 scale，截断到 `[-448, 448]`，经 BF16 舍入后转为 E4M3FN。

## 函数原型

~~~python
q, gate = flashinfer.step_v5.swa_prolog(
    x=x,
    weight=weight,
    q_norm=q_norm,
    k_norm=k_norm,
    cos=cos,
    sin=sin,
    positions=positions,
    eps=eps,
    zero_centered=zero_centered,
    slot_mapping=slot_mapping,
    k_cache=k_cache,
    v_cache=v_cache,
    k_scale=k_scale,
    v_scale=v_scale,
    cacheMode=1,
    backend=None,
    kernel_id=None,
)
~~~

从 `zero_centered` 到 `kernel_id` 均按关键字传入。`backend` 和 `kernel_id` 见[公共入口约定](../../README.md#公共入口约定)。Torch 入口为 `torch.ops.flashinfer.swa_prolog`。直接使用 Torch 入口时，在 `eps` 之后依次传入位置参数 `zero_centered`、`cacheMode`、`slot_mapping`、`k_cache`、`v_cache`、`k_scale`、`v_scale`。

## 参数说明

所有张量须位于同一张 NPU。投影权重支持 ND 和原生 FRACTAL_NZ，其余张量使用普通线性存储。

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | bfloat16 | 输入隐藏状态，`[T,4096]` |
| `weight` | 必选 | bfloat16 | 联合投影权重，逻辑形状 `[3472,4096]` |
| `q_norm` | 必选 | bfloat16 / float32 | Q 的 RMSNorm 权重，`[192]` |
| `k_norm` | 必选 | bfloat16 / float32 | K 的 RMSNorm 权重，`[192]` |
| `cos` | 必选 | bfloat16 / float32 | RoPE 余弦表，`[P,R]` |
| `sin` | 必选 | 同 `cos` | RoPE 正弦表，形状同 `cos` |
| `positions` | 必选 | int32 / int64 | 每个 token 的 RoPE 行索引，`[T]` |
| `eps` | 必选 | float | 有限且非负的 RMSNorm 稳定项 |
| `zero_centered` | 必选 | bool | 为 `True` 时将两个归一化权重各加 1 |
| `slot_mapping` | 必选 | int32 / int64 | 连续的槽位索引，`[T]` |
| `k_cache` | 必选 | float8_e4m3fn | 原地写入的 K 分页缓存，`[B,S,1,192]` |
| `v_cache` | 必选 | float8_e4m3fn | 原地写入的 V 分页缓存，形状同 `k_cache` |
| `k_scale` | 必选 | float32 | 原地写入的 K 量化系数，`[B,S,1]` |
| `v_scale` | 必选 | float32 | 原地写入的 V 量化系数，形状同 `k_scale` |
| `cacheMode` | 可选 | int | 默认值和唯一支持值为 `1`，原地写入 ND 分页 KV 缓存及其 scale |
| `backend` | 可选 | str / Backend | 默认 `None`。可显式指定 `"catlass_dsl"` |
| `kernel_id` | 可选 | str | 默认 `None`。可指定[实现](#实现)中的 kernel ID |

调用时须同时提供 `slot_mapping`、两块缓存和两块 scale。缓存和 scale 可以共用底层存储，各自页面的实际写入范围须互不重叠，并与其他输入张量分开。若 `slot_mapping[i] = s`，第 `i` 个 token 写入第 `s // S` 页的第 `s % S` 行。负数和大于等于 `B*S` 的槽位会被跳过，有效槽位须互异。

## 输出说明

返回 `(q, gate)`，各张量按输入 token 顺序排列。K、V 及其量化系数原地写入调用方提供的缓存和 scale。

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `q` | bfloat16 | `[T,3072]` |
| `gate` | bfloat16 | `[T,16]` |

## 维度约束

| 维度 | 取值范围 |
| --- | --- |
| `T` | 本次调用的 token 数，可为 0 |
| `K`、投影宽度 | 分别为 4096、3472 |
| `P`、`R` | `P > 0`，`R` 为 32 或 96 |
| `B`、`S` | 缓存页数和每页槽位数，均须为正数 |

- `T=0` 时返回形状对应的空张量，分页缓存保持原值。
- `weight` 须连续且首地址按 32 字节对齐。FRACTAL_NZ 权重须来自独立分配，使用零存储偏移。
- 两张 RoPE 表须行内连续，首地址和行跨度均按 32 字节对齐，行间可有填充。调用方须保证 `positions` 在 `[0,P)` 内，并可用 int32 表示。
- KV 缓存采用 ND 线性布局。每页内相邻槽位间隔 192 个 FP8 元素，同页的 scale 连续存放。页间允许填充，KV 缓存首地址和页跨度须按 32 字节对齐。

## dtype 组合

| 张量 | 支持的 dtype | 组合要求 |
| --- | --- | --- |
| `x`、`weight` | bfloat16 | 权重支持 ND 或原生 FRACTAL_NZ |
| `q_norm`、`k_norm` | bfloat16 / float32 | 两个参数可分别选择精度 |
| `cos`、`sin` | bfloat16 / float32 | 两个参数须使用相同精度 |
| `positions`、`slot_mapping` | int32 / int64 | 两个索引参数可分别选择类型 |
| `k_cache`、`v_cache` | float8_e4m3fn | 分页 KV 缓存 |
| `k_scale`、`v_scale` | float32 | 每个槽位一个 scale |

## 调用示例

~~~python
import torch
import torch_npu
import flashinfer

device = "npu"
t = 16
x = torch.randn(t, 4096, dtype=torch.bfloat16, device=device)
weight = torch.randn(3472, 4096, dtype=torch.bfloat16, device=device)
q_norm = torch.ones(192, dtype=torch.float32, device=device)
k_norm = torch.ones_like(q_norm)
cos = torch.ones(t, 96, dtype=torch.bfloat16, device=device)
sin = torch.zeros_like(cos)
positions = torch.arange(t, dtype=torch.int32, device=device)
slot_mapping = torch.arange(t, dtype=torch.int32, device=device)
k_cache = torch.empty((1, t, 1, 192), dtype=torch.float8_e4m3fn, device=device)
v_cache = torch.empty_like(k_cache)
k_scale = torch.empty((1, t, 1), dtype=torch.float32, device=device)
v_scale = torch.empty_like(k_scale)

q, gate = flashinfer.step_v5.swa_prolog(
    x, weight, q_norm, k_norm, cos, sin, positions, 1e-6,
    zero_centered=False,
    slot_mapping=slot_mapping,
    k_cache=k_cache,
    v_cache=v_cache,
    k_scale=k_scale,
    v_scale=v_scale,
    backend="catlass_dsl",
)
~~~

## 实现

| kernel ID | 编译方式 | 首次使用 |
| --- | --- | --- |
| `catlass_dsl/step_v5/swa_prolog/Ascend950` | JIT | 依赖 CANN 开发环境及 `ascend-catlass==2.3.0`，须启用 JIT |

后端根据 token 数、权重布局、RoPE 配置和设备自动选择切块。当前实现的图捕获能力尚未声明。[公共定义](../../../../flashinfer/operators/models/step_v5/swa_prolog/operator.py) · [CATLASS DSL 后端](../../../../flashinfer/catlass_dsl/models/step_v5/swa_prolog/implementation.py)

## 数值验证

[设备测试](../../../../tests/operators/models/step_v5/test_swa_prolog.py)使用[独立 CPU FP64 参考](../../../../flashinfer/operators/models/step_v5/swa_prolog/cases.py)，在投影、归一化和 RoPE 的输出处模拟 BF16 舍入。七组基本用例覆盖零长度、尾块、ND/NZ 权重、两种 RoPE 宽度和索引类型。缓存用例覆盖 Python 和 Torch 入口、无效槽位、页间填充以及 K/V 共用底层存储。有效槽位比较反量化值和 scale，无效槽位与填充检查原始值。

| 输出 | atol | rtol |
| --- | ---: | ---: |
| `q` | 0.02 | 0.01 |
| `gate` | 0 | 0 |
| K/V 缓存反量化值 | 0.03 | 0.08 |
| K/V 缓存 scale | 0 | 0.02 |

在仓库根目录运行以下命令，需使用 Ascend950 及支持 `catlass_dsl` 的环境。[测试与支持声明](../../../development/testing.md)

~~~bash
python -B tools/run_regression.py --soc A5 tests/operators/models/step_v5/test_swa_prolog.py
~~~
