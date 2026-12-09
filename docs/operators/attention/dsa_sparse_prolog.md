# dsa_sparse_prolog

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

DSA 稀疏注意力 prolog。把 `token_x` 投影为 `q_nope`、`q_pe`、`ct_kv` 和 `k_pe`，并返回 RMSNorm 的中间量 `qr`、`q_m`、`q_rstd`、`ckv_m` 和 `ckv_rstd`。小于等于 0 的 scale 由 kernel 自行推导。不支持图捕获。

## 函数原型

```text
flashinfer.dsa_sparse_prolog(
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

公共入口 `flashinfer.dsa_sparse_prolog`，同一函数也装在 `flashinfer.attention` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `token_x` | 必选 | float16 | `[T,He]` 或 `[B,S,He]` |
| `weight_dq` | 必选 | float16 | `[Wdq0,Wdq1]` 或 `[NzDq0,NzDq1,16,16]` |
| `weight_uq_qr` | 必选 | float16 | `[Wuq0,Wuq1]` 或 `[NzUq0,NzUq1,16,16]` |
| `weight_dkv_kr` | 必选 | float16 | `[Wkv0,Wkv1]` 或 `[NzKv0,NzKv1,16,16]` |
| `rmsnorm_gamma_cq` | 必选 | float16 | `[Hcq]` |
| `rmsnorm_gamma_ckv` | 必选 | float16 | `[Hckv]` |
| `rope_sin` | 必选 | float16 | `[T,Dr]` 或 `[B,S,Dr]` |
| `rope_cos` | 必选 | float16 | `[T,Dr]` 或 `[B,S,Dr]` |
| `rmsnorm_epsilon_cq` | 可选 | float64 | 默认 `1e-05`，`[0.0, 1.0]` |
| `rmsnorm_epsilon_ckv` | 可选 | float64 | 默认 `1e-05`，`[0.0, 1.0]` |
| `mla_scale_q_lora` | 可选 | float64 | 默认 `0.0`，有限数 |
| `mla_scale_kv_lora` | 可选 | float64 | 默认 `0.0`，有限数 |
| `qk_nope_head_dim` | 可选 | int64 | 默认 `128`，`[1, 1024]` |
| `is_type_demotion` | 可选 | bool | 默认 `False` |
| `apply_rope_fusion` | 可选 | bool | 默认 `False` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `q_nope` | float16 | `[T,N,D]` 或 `[B,S,N,D]` |
| `q_pe` | float16 | `[T,N,Dr]` 或 `[B,S,N,Dr]` |
| `ct_kv` | float16 | `[T,Hckv]` 或 `[B,S,Hckv]` |
| `k_pe` | float16 | `[T,1,Dr]` 或 `[B,S,1,Dr]` |
| `qr` | float16 | `[T,Hcq]` 或 `[B,S,Hcq]` |
| `q_m` | float16 | `[T,Hcq]` 或 `[B,S,Hcq]` |
| `q_rstd` | float32 | `[T,1]` 或 `[B,S,1]` |
| `ckv_m` | float16 | `[T,Hckv]` 或 `[B,S,Hckv]` |
| `ckv_rstd` | float32 | `[T,1]` 或 `[B,S,1]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T` | `[1, 1048576]` | `1` |
| `B` | `[1, 4096]` | `1` |
| `S` | `[1, 1048576]` | `1` |
| `He` | `[1, 16384]` | `1` |
| `Hcq` | `[1, 8192]` | `1` |
| `Hckv` | `[1, 8192]` | `1` |
| `Dr` | `[1, 512]` | `1` |
| `N` | `[1, 256]` | `1` |
| `D` | `[1, 1024]` | `1` |
| `Wdq0` | `[1, 32768]` | `1` |
| `Wdq1` | `[1, 32768]` | `1` |
| `Wuq0` | `[1, 32768]` | `1` |
| `Wuq1` | `[1, 32768]` | `1` |
| `Wkv0` | `[1, 32768]` | `1` |
| `Wkv1` | `[1, 32768]` | `1` |
| `NzDq0` | `[1, 4096]` | `1` |
| `NzDq1` | `[1, 4096]` | `1` |
| `NzUq0` | `[1, 4096]` | `1` |
| `NzUq1` | `[1, 4096]` | `1` |
| `NzKv0` | `[1, 4096]` | `1` |
| `NzKv1` | `[1, 4096]` | `1` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `token_x`、`weight_dq`、`weight_uq_qr`、`weight_dkv_kr`、`rmsnorm_gamma_cq`、`rmsnorm_gamma_ckv`、`rope_sin`、`rope_cos`、`q_nope`、`q_pe`、`ct_kv`、`k_pe`、`qr`、`q_m`、`q_rstd`、`ckv_m`、`ckv_rstd`。

```text
  bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, float32, bfloat16, float32
  float16, float16, float16, float16, float16, float16, float16, float16, float16, float16, float16, float16, float16, float16, float32, float16, float32
```

## 调用示例

三组投影权重和 RoPE 表的构造见 [`cases.py`](../../../flashinfer/operators/attention/dsa_sparse_prolog/cases.py) 的 `rand_weights_fp32` 与 `build_rope_cos_sin`，默认配置是 `hidden_size=8192`、`num_attention_heads=64`、`q_lora_rank=1536`、`kv_lora_rank=512`、`qk_nope_head_dim=128`、`qk_rope_head_dim=64`。九个输出按 [输出说明](#输出说明) 的顺序返回。

```python
q_nope, q_pe, ct_kv, k_pe, qr, q_m, q_rstd, ckv_m, ckv_rstd = flashinfer.dsa_sparse_prolog(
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
| `ascendc/attention/dsa_sparse_prolog/native/Ascend910B` | aot | 禁止 |
| `ascendc/attention/dsa_sparse_prolog/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/dsa_sparse_prolog`，算子类型 `DsaSparseProlog`，工作区上界 134217728 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/dsa_sparse_prolog/cases.py)，脚本是 [`test_dsa_sparse_prolog.py`](../../../tests/operators/test_dsa_sparse_prolog.py)。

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

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
