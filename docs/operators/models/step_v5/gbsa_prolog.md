# gbsa_prolog

`gbsa_prolog` 用于 Step5 稀疏层、GBSA 之前的 BF16 前向预处理。它融合主投影、indexer 投影、归一化与 RoPE，把主 K/V 量化后原地写入 FP8 分页缓存，并在 verify 阶段更新 TailRing 与 region 摘要。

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

`flashinfer.step_v5.gbsa_prolog` 计算 `x @ weight.T`，将投影结果沿末维拆为宽度分别为 `3072`、`192`、`192`、`1024`、`256`、`256`、`16` 的 Q、K、V、index-Q、index-K、Z 和 `gate`。每个 rank 有 16 个 Q 头、1 个 KV 头、4 个 256 维 index-Q 头，主头宽度为 192。

- Q 和 K 分别逐头 RMSNorm，再对前 64 维做 RoPE。index-Q 做 RMSNorm 后旋转前 32 维，再转为 E4M3FN。index-K 做带 bias 的 LayerNorm 后旋转前 32 维。`zero_centered=True` 或 `index_zero_centered=True` 时，对应 RMSNorm 使用 `gamma + 1`。投影和归一化结果分别在进入下一步前舍入至 BF16。
- V、Z 和 `gate` 使用 BF16 投影结果。indexer scores 为 BF16 投影再转 FP32 后乘 `1/2`。
- 逐 token 将 K、V 转为 E4M3FN，再按 `slots` 写入分页缓存。每行的 FP32 scale 为 `max(max(abs(row)), 1e-10) / 448`。主 K、V 不作为返回值。
- 按 `query_start_loc`、`seq_lens` 和 `ring_base` 把 `[index_k | z]` 写入 `ring`。当 `position % 8 == 7` 时回放 8 行，把摘要写成 E4M3 并更新 `mean`。

## 函数原型

~~~python
q, index_q, index_k, z, scores, gate = flashinfer.step_v5.gbsa_prolog(
    x, weight, score_weight,
    q_norm, k_norm, iq_norm, ik_norm, ik_bias,
    cos, sin, index_cos, index_sin, positions, slots,
    query_start_loc, seq_lens, ring_base, mean, ring, capacity,
    cache_mode=1,
    k_cache=k_cache,
    v_cache=v_cache,
    k_scale=k_scale,
    v_scale=v_scale,
    eps=1e-5,
    index_eps=1e-6,
    zero_centered=True,
    index_zero_centered=True,
    backend=None,
    kernel_id=None,
)
~~~

从 `cache_mode` 到 `kernel_id` 均按关键字传入。`backend` 和 `kernel_id` 见[公共入口约定](../../README.md#公共入口约定)。Torch 入口为 `torch.ops.flashinfer.step_v5_gbsa_prolog`。

## 参数说明

所有张量须位于同一张 NPU。投影权重支持 ND 和原生 FRACTAL_NZ，其余张量使用普通线性存储。

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | bfloat16 | 输入隐藏状态，`[T,4096]` |
| `weight` | 必选 | bfloat16 | 联合投影权重，逻辑形状 `[5008,4096]` |
| `score_weight` | 必选 | bfloat16 | indexer 分数权重，`[4,4096]` |
| `q_norm` / `k_norm` | 必选 | bfloat16 / float32 | 主 Q/K RMSNorm 权重，`[192]` |
| `iq_norm` / `ik_norm` / `ik_bias` | 必选 | bfloat16 / float32 | indexer 归一化参数，`[256]` |
| `cos` / `sin` | 必选 | bfloat16 / float32 | 主 RoPE 表，`[P,32]` |
| `index_cos` / `index_sin` | 必选 | bfloat16 / float32 | indexer RoPE 表，`[P_idx,16]` |
| `positions` | 必选 | int32 / int64 | RoPE 行索引，`[T]` |
| `slots` | 必选 | int32 / int64 | 连续槽位索引，`[T]` |
| `query_start_loc` | 必选 | int32 / int64 | 请求边界，`[B+1]` |
| `seq_lens` | 必选 | int32 / int64 | 各请求序列长度，`[B]` |
| `ring_base` | 必选 | int32 / int64 | 每行 ring 基址，`[T]` |
| `mean` | 必选 | float8_e4m3fn | 原地更新的 region 摘要，`[pages,regions,256]` |
| `ring` | 必选 | bfloat16 | 原地更新的 TailRing，`[rows,512]` |
| `capacity` | 必选 | int | 每个 ring 的行容量 |
| `k_cache` / `v_cache` | 必选 | float8_e4m3fn | 原地写入的分页缓存，`[B,S,1,192]` |
| `k_scale` / `v_scale` | 必选 | float32 | 原地写入的量化系数，`[B,S,1]` |
| `cache_mode` | 可选 | int | 默认值和唯一支持值为 `1` |
| `eps` / `index_eps` | 可选 | float | 默认 `1e-5` / `1e-6` |
| `zero_centered` / `index_zero_centered` | 可选 | bool | 默认 `True` |

负数和越界的 `slots` 会被跳过。`ring_base < 0` 的请求不写 ring 和 mean。

## 输出说明

返回 `(q, index_q, index_k, z, scores, gate)`。K、V 及其量化系数原地写入调用方提供的缓存和 scale。

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `q` | bfloat16 | `[T,16,192]` |
| `index_q` | float8_e4m3fn | `[T,1,4,256]` |
| `index_k` | bfloat16 | `[T,1,256]` |
| `z` | bfloat16 | `[T,1,256]` |
| `scores` | float32 | `[T,1,4]` |
| `gate` | bfloat16 | `[T,16]` |

## 实现

| kernel ID | 编译方式 | 首次使用 |
| --- | --- | --- |
| `catlass_dsl/step_v5/gbsa_prolog/Ascend950` | JIT | 依赖 CANN 开发环境及 `ascend-catlass==2.3.0`，须启用 JIT |

## 数值验证

~~~bash
python -B tools/run_regression.py --soc A5 tests/operators/models/step_v5/test_gbsa_prolog.py
~~~
