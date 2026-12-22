# sparse_flash_attention_grad

## 产品支持情况

Ascend950（A5）。后端为 `catlass_dsl`。未声明图捕获能力（`NOT_CAPTURABLE`）。

## 功能说明

MLA 稀疏注意力反向计算（SFAG），基于 CATLASS DSL 实现，根据 sparse_indices 从 key/value 中选取 token 计算注意力梯度。返回 `(dq, dk, dv, dq_rope, dk_rope, d_sinks)` 六个张量，不是单个 Tensor。

- **计算公式**：根据传入的 sparse_indices 对 key 和 value 选取数量为 K 的 token 进行重排，公式如下：

  $$
  \mathrm{selectedKey} = \mathrm{Gather}(\mathrm{key},\ \mathrm{sparse\_indices}[i]),\quad 0 \le i < K
  $$

  $$
  \mathrm{selectedValue} = \mathrm{Gather}(\mathrm{value},\ \mathrm{sparse\_indices}[i]),\quad 0 \le i < K
  $$

  阶段 1：根据矩阵乘法导数规则，计算 $dP$ 和 $dV$：

  $$
  dP_{t,:} = dO_{t,:} @ V^{T}
  $$

  $$
  dV[u] = P_{t,:}^{T} @ dO_{t,:}
  $$

  阶段 2：计算 $dS$：

  $$
  dS_{t,:} = P_{t,:} \odot \left(dP_{t,:} - \mathrm{FlashSoftmaxGrad}(dO, O)\right)
  $$

  阶段 3：计算 $dQ$ 与 $dK$：

  $$
  dQ_{t,:} = dS_{t,:} @ K[u]_{:t,:} \cdot \mathrm{scale\_value}
  $$

  $$
  dK[u]_{:t,:} = dS_{t,:t}^{T} @ Q \cdot \mathrm{scale\_value}
  $$

  提供可选 query_rope 与 key_rope 时，按相同方式计算 $dQ_{\mathrm{rope}}$ 与 $dK_{\mathrm{rope}}$。

- 计算为 MLA absorb 反向：B 支持 1..4096、N1 固定为 64、N2=1、D=512、K 支持 1024、2048、3072、4096、5120、6144、7168、8192；主输入数据类型支持 float16 / bfloat16。
- 仅支持 BSND 布局，query、key 和 value 使用相同布局。
- value 必须显式传入且与 key 同形状；当 value 与 key 共享底层存储（`value.data_ptr() == key.data_ptr()`）时走共享 KV 融合路径，否则走独立 KV 路径。
- 可选 query_rope 与 key_rope 须成对提供（Dr=64）或成对省略（均传 None）；未提供时仅对 512 维主分支计算注意力梯度，dq_rope 与 dk_rope 维持输出位并塌缩为秩 1 空张量 `(0,)`（与 query 同 dtype）。
- 当前支持的固定参数约束与预留参数说明：
  - sparse_block_size 固定为 1，sparse_mode 固定为 3（rightDownCausal），win_left 与 win_right 均要求 INT64_MAX（9223372036854775807），attention_mode 固定为 0。
  - sinks、actual_seq_qlen、actual_seq_kvlen 当前不支持，须传 None；第 6 个返回值 d_sinks 恒为秩 1 空张量 `(0,)`（float32）。
- 所有输入张量必须位于同一 NPU 设备、内存连续且为物理 ND 格式；四维 TorchNPU 默认分配可能带 NCHW 标签，调用前可用 `torch_npu.npu_format_cast(tensor, 2)` 显式准备 ND 存储。
- 索引 KV 梯度采用非确定性 FP32 累加；开启 `torch.use_deterministic_algorithms(True)` 时会拒绝执行。
- 共享 KV 融合主路径要求单序列 KV 长度为 16 的倍数；当序列长度或因果前缀不满足满块条件时，自动切换至边界回退路径完成计算。

主要输入布局约定如下：

| 输入 | BSND |
| --- | --- |
| query / d_out / attn_out | `[B,S1,N1,512]`（attn_out 亦支持 `[B*S1,N1,512]`） |
| key / value | `[B,S2,1,512]` |
| sparse_indices | INT32 `[B,S1,1,K]` |
| softmax_max / softmax_sum | FP32 `[B,1,S1,N1]` |
| query_rope | 可选 `[B,S1,N1,64]` |
| key_rope | 可选 `[B,S2,1,64]` |

当前图声明为 NOT_CAPTURABLE，不从 eager 或编译成功推导图支持。

## 函数原型

```text
flashinfer.glm_v5.sparse_flash_attention_grad(
    query,
    key,
    value,
    sparse_indices,
    d_out,
    attn_out,
    softmax_max,
    softmax_sum,
    scale_value,
    sparse_block_size,
    *,
    query_rope=None,
    key_rope=None,
    sinks=None,
    actual_seq_qlen=None,
    actual_seq_kvlen=None,
    layout='BSND',
    sparse_mode=3,
    win_left=9223372036854775807,
    win_right=9223372036854775807,
    attention_mode=0,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.glm_v5.sparse_flash_attention_grad`（亦可通过 `flashinfer.glm_v5.sparse_flash_attention_grad` 访问，两者指向同一对象）。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `query` | 必选 | float16、bfloat16 | `[B,S1,N1,512]` |
| `key` | 必选 | float16、bfloat16 | `[B,S2,1,512]` |
| `value` | 必选 | float16、bfloat16 | `[B,S2,1,512]`，不可为 `None` |
| `sparse_indices` | 必选 | int32 | `[B,S1,1,K]` |
| `d_out` | 必选 | float16、bfloat16 | `[B,S1,N1,512]`，与 `query` 一致 |
| `attn_out` | 必选 | float16、bfloat16 | `[B,S1,N1,512]`（或 `[B*S1,N1,512]`） |
| `softmax_max` | 必选 | float32 | `[B,1,S1,N1]` |
| `softmax_sum` | 必选 | float32 | `[B,1,S1,N1]` |
| `scale_value` | 必选 | float64 | 转换为 `float32` 后仍为有限正数，通常为 `576**-0.5`（带 RoPE）或 `512**-0.5`（无 RoPE） |
| `sparse_block_size` | 必选 | int64 | 固定 `1` |
| `query_rope` | 可选 | float16、bfloat16 | 默认 `None`；`[B,S1,N1,64]`，须与 `key_rope` 成对提供或省略 |
| `key_rope` | 可选 | float16、bfloat16 | 默认 `None`；`[B,S2,1,64]`，须与 `query_rope` 成对提供或省略 |
| `sinks` | 可选 | float32 | 默认 `None`，当前不支持，须为 `None` |
| `actual_seq_qlen` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `actual_seq_kvlen` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `layout` | 可选 | string | 默认 `'BSND'`，仅支持 `BSND` |
| `sparse_mode` | 可选 | int64 | 默认 `3`，固定 `3`（rightDownCausal） |
| `win_left` | 可选 | int64 | 默认 `9223372036854775807`，固定 `INT64_MAX` |
| `win_right` | 可选 | int64 | 默认 `9223372036854775807`，固定 `INT64_MAX` |
| `attention_mode` | 可选 | int64 | 默认 `0`，固定 `0` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `dq` | 与 `query` 一致 | `[B,S1,N1,512]` |
| `dk` | 与 `key` 一致 | `[B,S2,1,512]` |
| `dv` | 与 `value` 一致 | `[B,S2,1,512]` |
| `dq_rope` | 与 `query` 一致 | `[B,S1,N1,64]`；`query_rope=None` 时为 `(0,)` |
| `dk_rope` | 与 `key` 一致 | `[B,S2,1,64]`；`key_rope=None` 时为 `(0,)` |
| `d_sinks` | float32 | `(0,)`（固定空张量占位） |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `B` | `[1, 4096]` | `1` |
| `S1` | `[1, 1048576]` | `1` |
| `S2` | `[1, 1048576]`（共享 KV 融合主路径要求 16 的倍数） | `1` |
| `N1` | 固定 `64` | `64` |
| `N2` | 固定 `1` | `1` |
| `D` | 固定 `512` | `512` |
| `Dr` | 固定 `64`（提供 RoPE 时） | `64` |
| `K` | `[1024, 8192]`（`1024, 2048, ..., 8192`） | `1024` |

## dtype 组合

共 4 组（`float16` / `bfloat16` × 无 RoPE / 带 RoPE），不在表内的组合会被能力检查拒绝。缺席的可选张量在签名中写作 `none`。

列顺序为 `query`、`key`、`value`、`sparse_indices`、`d_out`、`attn_out`、`softmax_max`、`softmax_sum`、`query_rope`、`key_rope`、`sinks`、`actual_seq_qlen`、`actual_seq_kvlen`、`dq`、`dk`、`dv`、`dq_rope`、`dk_rope`、`d_sinks`。

```text
  float16,  float16,  float16,  int32, float16,  float16,  float32, float32, none,     none,     none, none, none, float16,  float16,  float16,  float16,  float16,  float32
  float16,  float16,  float16,  int32, float16,  float16,  float32, float32, float16,  float16,  none, none, none, float16,  float16,  float16,  float16,  float16,  float32
  bfloat16, bfloat16, bfloat16, int32, bfloat16, bfloat16, float32, float32, none,     none,     none, none, none, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, float32
  bfloat16, bfloat16, bfloat16, int32, bfloat16, bfloat16, float32, float32, bfloat16, bfloat16, none, none, none, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, float32
```

## 调用示例

```python
import flashinfer

# BSND 布局调用
dq, dk, dv, dq_rope, dk_rope, d_sinks = flashinfer.glm_v5.sparse_flash_attention_grad(
    query,
    shared_kv,
    shared_kv,
    sparse_indices,
    d_out,
    attn_out,
    softmax_max,
    softmax_sum,
    576**-0.5,
    1,
    query_rope=query_rope,
    key_rope=key_rope,
    sinks=None,
    layout="BSND",
    sparse_mode=3,
    backend="catlass_dsl",
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `catlass_dsl/glm_v5/sparse_flash_attention_grad/Ascend950` | jit | 不可用 |

设备 kernel 位于 `flashinfer/catlass_dsl/models/glm_v5/sparse_flash_attention_grad/kernels/` 目录（`sfag.py`、`sfag_kernels.py` 等），使用 `catlass.tla`（`@tla.jit`）按需 JIT 编译，无 `csrc/` 源码与 OpDef。依赖可选包 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra），且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。

## 数值验证

样例与容差在 `flashinfer/operators/models/glm_v5/sparse_flash_attention_grad/cases.py`，测试脚本为 `tests/operators/models/glm_v5/test_sparse_flash_attention_grad.py`。

公共接口验收对 FP16 和 BF16 使用相同的容差。每个非空输出的各元素均须满足 `abs(actual - golden) <= atol + rtol * abs(golden)`。

| 输出 | atol | rtol |
| --- | --- | --- |
| `dq` | 0.005 | 0.015 |
| `dk` | 0.005 | 0.015 |
| `dv` | 0.005 | 0.015 |
| `dq_rope` | 0.005 | 0.015 |
| `dk_rope` | 0.005 | 0.015 |
| `d_sinks` | -（空占位） | -（空占位） |

测试脚本不取 `aot_runtime` fixture（该 fixture 会设置 `FLASHINFER_NPU_JIT_DISABLE=1` 导致 JIT 后端不可用）。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
