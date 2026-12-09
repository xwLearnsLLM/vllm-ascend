# mla_prolog

## 产品支持情况

Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

DS4.1 的 MLA prolog 融合算子，固定 `HIDDEN=5120`、`Q_LORA=1280`、`KV_LORA=512`、`HEAD_DIM=512`、`D_NOPE=448`、`D_ROPE=64`；本地 Q head 数 `q_head_num` 取 `[1,64]`（默认 64），用于 TP 切分。返回 `q_output[T,q_head_num,512]` 和未切分的 `qr[T,1280] = q_norm(wq_a(x))`。

`update_kv_cache`（默认 true）保留融合的原地 scatter：按 `slot_indices` 写入 `kv_cache` 对应行，返回 `(q_output, qr)`，未被寻址的行是哨兵值。`update_kv_cache=false` 时既不读 `slot_indices`，也不读写 `kv_cache`，同一行 BF16 RMSNorm + 部分 RoPE 的结果写入新开的 `kv[T,512]` 输出，入口返回 `(q_output, qr, kv)`。两种模式下 `q_output`、`qr` 和融合的 Q RoPE 完全一致，`kv` 不按 `q_head_num` 切分。

`w_qb` 是 `[q_head_num*16,80,16,32]` 的 INT8 NZ 格式，`w_qb_scale` 是 `[q_head_num*512]`。`rms_norm_eps`（默认 1e-6）同时作用于两条 RMSNorm 分支，必须是有限正数。BF16 物化点和 INT8 动态量化已冻结。`T` 取 `[1,4096]`，每次调用是一次 launch。`kv` 在两种模式下都是声明的输出，但融合路径不做 `kv` 的 GM 写回。公共 torch 声明把 `kv_cache` 列为被修改的参数。未声明图捕获能力。

公共入口是 `flashinfer.attention.mla_prolog.mla_prolog`。

## 函数原型

```text
flashinfer::mla_prolog(Tensor x, Tensor w_qa, Tensor gamma_qa, Tensor w_qb, Tensor w_qb_scale,
    Tensor w_kv, Tensor gamma_kv, Tensor rope_cos, Tensor rope_sin, Tensor slot_indices,
    Tensor(a!) kv_cache, *, float rms_norm_eps=1e-6, int q_head_num=64, bool
    update_kv_cache=True, str? backend=None, str? kernel_id=None) -> (Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `x` | 必选 | bfloat16 | `[T,5120]` |
| `w_qa` | 必选 | bfloat16 | `[1280,5120]` |
| `gamma_qa` | 必选 | bfloat16 | `[1280]` |
| `w_qb` | 必选 | int8 | `[QH16,80,16,32]` |
| `w_qb_scale` | 必选 | bfloat16 | `[QH512]` |
| `w_kv` | 必选 | bfloat16 | `[512,5120]` |
| `gamma_kv` | 必选 | bfloat16 | `[512]` |
| `rope_cos` | 必选 | float32 | `[T,1,1,64]` |
| `rope_sin` | 必选 | float32 | `[T,1,1,64]` |
| `slot_indices` | 必选 | int32 | `[T,2]` |
| `kv_cache` | 必选 | bfloat16 | `[22594,128,512]`，原地修改 |
| `rms_norm_eps` | 可选 | float64 | 默认 `1e-6`，有限正数 |
| `q_head_num` | 可选 | int64 | 默认 `64`，`[1, 64]` |
| `update_kv_cache` | 可选 | bool | 默认 `True` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `q_output` | bfloat16 | `[T,H,512]` |
| `qr` | bfloat16 | `[T,1280]` |
| `kv` | bfloat16 | `[T,512]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T` | `[1, 4096]` | `1` |
| `H` | `[1, 64]` | `1` |
| `QH16` | `[16, 1024]` | `16` |
| `QH512` | `[512, 32768]` | `512` |

## dtype 组合

共 1 组，不在表内的组合会被能力检查拒绝。列顺序为 `x`、`w_qa`、`gamma_qa`、`w_qb`、`w_qb_scale`、`w_kv`、`gamma_kv`、`rope_cos`、`rope_sin`、`slot_indices`、`kv_cache`、`q_output`、`qr`、`kv`。

```text
  bfloat16, bfloat16, bfloat16, int8, bfloat16, bfloat16, bfloat16, float32, float32, int32, bfloat16, bfloat16, bfloat16, bfloat16
```

## 调用示例

权重和 cache 的构造见 [`cases.py`](../../../flashinfer/operators/attention/mla_prolog/cases.py)：公共 KV cache 固定为 `[22594,128,512]` BF16（约 2.76 GiB），`w_qb` 需要先用 `pack_weight_nz` 打成 INT8 NZ。

```python
from flashinfer.attention.mla_prolog import mla_prolog

# 融合模式：按 slot_indices 原地更新 kv_cache，返回两个输出
q_output, qr = mla_prolog(
    x, w_qa, gamma_qa, w_qb, w_qb_scale, w_kv, gamma_kv,
    rope_cos, rope_sin, slot_indices, kv_cache,
    rms_norm_eps=1e-6, q_head_num=64,
)

# 诊断模式：不读写 cache，同一批行作为新的 kv 输出返回
q_output, qr, kv = mla_prolog(
    x, w_qa, gamma_qa, w_qb, w_qb_scale, w_kv, gamma_kv,
    rope_cos, rope_sin, slot_indices, kv_cache,
    update_kv_cache=False,
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/mla_prolog/catlass/op_package/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/mla_prolog`，算子类型 `FiMlaProlog`，工作区上界 134217728 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/mla_prolog/cases.py)，脚本是 [`test_mla_prolog.py`](../../../tests/operators/test_mla_prolog.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `q_output` | 0.0156 | 0.0156 |
| `qr` | 0.0156 | 0.0156 |
| `kv` | 0.0156 | 0.0156 |

`cases.py` 另外定义了 `output_count`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
