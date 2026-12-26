# mla_prolog_opt

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      √     |
|<term>Atlas A3系列产品</term>|      ×     |
|<term>Atlas A2系列产品</term>|      ×     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

`mla_prolog_opt` 是通用 `attention` 族的 MLA 推理前处理算子。在一次 Cube 和 Vector 混合执行中完成两路投影。

- Query 经过下投影、RMSNorm 和 MXFP8 动态量化，再做上投影。每头的 NoPE 部分乘以吸收到 Query 侧的 Key 权重，RoPE 部分执行旋转位置编码，两部分可分开或沿末轴合并输出。
- KV 经过联合投影，前 512 维做 RMSNorm 和分组量化，后 64 维做旋转位置编码。两部分连同量化因子按槽号写入分页 KV Cache。

完整的[计算公式](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#计算公式)和[流水设计](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#实现方案)见算子 README。

公共入口是 `flashinfer.attention.mla_prolog_opt.mla_prolog_opt`。

## 函数原型

```text
mla_prolog_opt(
    token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
    gamma_cq, gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index,
    scale_x, scale_w_dq, scale_w_uq_qr, scale_w_dkv_kr,
    eps_cq=1e-5, eps_ckv=1e-5, qc_qr_scale=1.0, kc_scale=1.0,
    query_layout=0, weight_layout=0, query_head_major=0,
    *, compile_only=False, backend="auto", kernel_id=None,
)
```

前 16 个张量必选，随后的 7 个属性可按位置或关键字传入。`*` 后的参数只接受关键字。此接口直接返回结果并原地更新缓存，无 `out` 参数。

## 参数说明

`T` 为展平后的 token 数，`H` 为隐藏层维度，`R` 为 Query 压缩维度，`N` 为头数，`D` 为吸收前的 NoPE 维度，`U = N × (D + 64)`。缓存有 `P` 页，每页 `S` 个槽位。所有张量须位于同一 NPU，表中列出逻辑形状。

| 参数名 | dtype | 形状或取值 |
| --- | --- | --- |
| `token_x` | float8_e4m3fn | `[T,H]` |
| `weight_dq`、`weight_uq_qr`、`weight_dkv_kr` | float8_e4m3fn | 依次为 `[H,R]`、`[R,U]`、`[H,576]`，三者使用相同的权重布局 |
| `weight_uk` | bfloat16 | `[N,D,512]`，始终使用 ND |
| `gamma_cq`、`gamma_ckv` | bfloat16 | 分别为 `[R]`、`[512]` |
| `rope_sin`、`rope_cos` | bfloat16 | 均为 `[T,64]` |
| `kv_cache` | float8_e4m3fn | `[P,S,1,656]`，每槽 656 字节，按[缓存格式](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#量化与缓存格式)混合存储 |
| `kr_cache` | bfloat16 | `[0]`，位置编码已存入 `kv_cache` |
| `cache_index` | int32 / int64 | `[T]`，线性槽号，负值跳过该行缓存写入 |
| `scale_x` | float8_e8m0fnu | `[T,H/32]` |
| `scale_w_dq`、`scale_w_uq_qr`、`scale_w_dkv_kr` | float8_e8m0fnu | 依次为 `[R,H/32]`、`[U,R/32]`、`[576,H/32]`，也可分别传 `[⌈H/64⌉,R,2]`、`[R/64,U,2]`、`[⌈H/64⌉,576,2]`，均为 ND |
| `eps_cq`、`eps_ckv` | float | 两路 RMSNorm 的精度补偿项，均默认为 `1e-5` |
| `qc_qr_scale`、`kc_scale` | float | 两路归一化后的尺度校正因子，均默认为 `1.0` |
| `query_layout` | int | `0` 分开输出（默认），`1` 合并输出 |
| `weight_layout` | int | `0` 使用 ND（默认），`1` 使用 FRACTAL_NZ |
| `query_head_major` | int | `0` 保持 token 优先（默认），`1` 将 NoPE 与 RoPE 合并后转为 `[N,T,576]` |

## 输出说明

正常执行时返回以下七元组。两个缓存返回传入的对象，未命中的槽位保持原值。复用同一组输入张量可能复用输出缓冲，跨调用保存数据时应先 `clone()`。

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `query` | bfloat16 | 分开输出为 `[T,N,512]`，合并输出为 `[T,N,576]`，`query_head_major=1` 时为 `[N,T,576]`。合并布局下 NoPE 在前，RoPE 在后 |
| `query_rope` | bfloat16 | 分开输出为 `[T,N,64]`，合并输出或 `query_head_major=1` 时为 `[0]` |
| `kv_cache` | float8_e4m3fn | `[P,S,1,656]` |
| `kr_cache` | bfloat16 | `[0]` |
| `dequant_scale_q_nope` | float32 | `[0]` |
| `query_norm` | float8_e4m3fn | `[T,R]` |
| `dequant_scale_q_norm` | float8_e8m0fnu | `[T,R/32]` |

## 维度约束

- 支持非连续输入。
- `H` 为 32 的倍数，`R` 为不超过 2048 的正整数且为 64 的倍数。NZ 权重可传入格式 29 的二维张量或[打包的四维张量](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#权重与反量化因子排布)。
- 非空输入至少需要一个缓存槽位。非负索引须小于 `P × S` 且互不重复，索引、槽位总数和 `T` 均须在 int32 表示范围内。`T=0` 时返回空的逐 token 输出，缓存保持原值。
- 算子输入参数的维度及完整限制见[约束说明](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#约束说明)。

## 调用示例

以下使用 [T=36、B=9 的调用示例](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#调用示例)中的 `args`。模型维度为 H=7168、R=1536、N=96、D=128，使用 NZ 权重（`weight_layout=1`），合并输出 Query（`query_layout=1`）。

```python
from flashinfer.attention.mla_prolog_opt import mla_prolog_opt

mla_prolog_opt(**args, backend="catlass_dsl", compile_only=True)
query, rope, kv, kr, q_scale, q_norm, norm_scale = mla_prolog_opt(**args, backend="catlass_dsl")
assert query.shape == (36, 96, 576) and rope.numel() == 0
assert kv is args["kv_cache"]
```

`compile_only=True` 要求 `T>0`，返回 `None`，不启动 MLA 内核，不更新缓存。固定设备、核数、模型维度、数据类型及两种布局后，同一进程内切换 token 数或缓存页数可[复用编译产物](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#动态-token-数)。

## 异步执行与 NPUGraph

算子在调用方的当前 NPU 流上提交内核、非连续 KV 的写回和可选的头优先变换。同一流可直接消费返回的 Query 和 KV。调用方跨流生产输入或消费输出时，请用事件或 `wait_stream` 建立依赖，读取 Host 结果或计时时再等待完成。连续调用可能复用同一输出，需要保留时请在下次调用前复制。

Eager 和 NPUGraph 都在内核启动时按值传递六个 FP32 归一化常数、INT32 的 T 和缓存容量，无需初始化设备参数张量。建议传入连续的 INT32 槽号，减少 INT64 转换。

固定权重可在加载时按[权重与反量化因子排布](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/README.md#权重与反量化因子排布)将三路权重 Scale 分别预打包为连续三维张量，并在预热、捕获时传入。这样回放时可省去三次转置。二维输入仍可使用，Eager 可按张量对象、版本和流复用重排结果，推理张量和捕获时会重新排布。预打包后，更新权重也要更新对应的打包张量，仅修改原二维张量不会更新打包结果。

使用 `torch.npu.NPUGraph` 前，在同一设备上预热相同模型规格及布局，确保完成 JIT 和启动器加载。捕获期间使用图内临时空间，绕开 Eager 的启动计划。回放时保留外部张量及其存储，固定地址、形状、步长、类型和标量参数，通过原地写入更新输入内容和槽号。更换 T、缓存容量或地址后需要重新捕获。以下示例沿用上文的 `args`，预热会写入 KV 缓存。

```python
mla_prolog_opt(**args, backend="catlass_dsl")
torch.npu.synchronize()
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    captured = mla_prolog_opt(**args, backend="catlass_dsl")

# 下次调用前将新数据原地写入 args 中的张量。
graph.replay()
query = captured[0]
```

[图回放测试](../../../tests/operators/test_mla_prolog_opt_graph.py)在 Ascend 950 上使用 TorchNPU NPUGraph 和 `TASK_QUEUE_ENABLE=1`，覆盖 H6144、NZ 权重、T 为 4、6、8、16 的分离和合并输出，以及预打包权重因子的原地更新。测试还检查多图交错回放、动态输入、跨流重绑和非连续 KV 写回。图中其他算子、集合通信及模型调度由接入方另行验证。

## 实现

| kernel ID | 后端 | 编译方式 |
| --- | --- | --- |
| `catlass_dsl/attention/mla_prolog_opt/Ascend950` | `catlass_dsl` | JIT |

[公共定义](../../../flashinfer/operators/attention/mla_prolog_opt/operator.py)注册 `attention.mla_prolog_opt`。默认使用 `backend="auto"`，建议显式指定 `backend="catlass_dsl"` 或上表的 `kernel_id`。设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时该后端不可用。

[`implementation.py`](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/implementation.py) 声明后端和支持范围。[`kernels.py`](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/kernels.py) 实现 CATLASS Python 设备内核，[`runner.py`](../../../flashinfer/catlass_dsl/attention/mla_prolog_opt/runner.py) 的 `run` 负责预编译、参数绑定、缓存复用和内核启动。

普通 NPU 推理和预编译由 [Python 入口](../../../flashinfer/attention/mla_prolog_opt.py)经过框架调度调用原始 `run`，保留其启动参数缓存。Meta 和受 PyTorch 调度模式管理的调用经过 `torch.ops.flashinfer.mla_prolog_opt`，该注册接口声明 `kv_cache` 可原地修改，只返回五个非缓存输出。Python 入口将传入的两个缓存补回第三和第四项。

## 数值验证

[接口单元测试](../../../tests/operators/test_mla_prolog_opt_api.py)使用 PyTorch Meta 张量验证公共接口、后端注册、输出形状和类型、缓存对象及非法输入，无需 NPU。在仓库根目录运行

```bash
python -B -m pytest -q tests/operators/test_mla_prolog_opt_api.py
```

[设备数值测试](../../../tests/operators/test_mla_prolog_opt.py)通过公共接口执行用例测试。按 [`cases.py`](../../../flashinfer/operators/attention/mla_prolog_opt/cases.py) 的独立 CPU 参考逐项核对输出，分段检查 KV 缓存并确认未命中槽位保持原值。测试覆盖 ND、格式 29 和手工打包的 NZ 权重、分开与合并输出、空输入和缓存复用。

数值测试按 `绝对误差 ≤ atol + rtol × 参考值的绝对值` 逐元素判定。BF16 和 FP8 的每个非空输出或缓存分段须至少有 99% 的元素满足容差，同时检查最大绝对误差。

| 检查项 | atol | rtol | 附加要求 |
| --- | ---: | ---: | --- |
| BF16 Query、Query RoPE、缓存内的 Key RoPE | 0.02 | 0.01 | 最大绝对误差 ≤ 1 |
| FP8 Query Norm、缓存内的压缩 KV | 1.0 | 0.05 | 最大绝对误差 ≤ 32 |
| 缓存内的 FP32 反量化因子 | 1e-7 | 1e-5 | 每个元素均须满足容差 |
| Query Norm 的 E8M0 因子、未写入的缓存槽 | 0 | 0 | 逐字节一致 |

在 Ascend950 上加载 CANN 并安装依赖后，从仓库根目录运行

```bash
python -B tools/run_regression.py --soc A5 tests/operators/test_mla_prolog_opt.py
```
