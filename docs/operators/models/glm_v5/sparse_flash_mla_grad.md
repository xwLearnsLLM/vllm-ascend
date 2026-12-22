# sparse_flash_mla_grad

## 产品支持情况

Ascend950（A5）。后端为 `catlass_dsl`。未声明图捕获能力（`NOT_CAPTURABLE`）。

## 功能说明

MLA 双路稀疏注意力反向计算（SMLAG），基于 CATLASS DSL 实现。在共享 KV（Key 与 Value 共享同一份底层张量）结构下同时计算两路 KV bank 的反向梯度：原始 KV（ori_kv）的 128-token 滑动窗口注意力，以及第二路 KV（cmp_kv）的因果稀疏注意力，并支持可选的三路独立 RoPE（query_rope、ori_key_rope、cmp_key_rope）。固定返回 `(dq, dori_kv, dcmp_kv, dsinks, ori_softmax_l1_norm, cmp_softmax_l1_norm, dq_rope, dori_key_rope, dcmp_key_rope)` 九个张量，不是单个 Tensor。

- **计算公式**：

  阶段 1：拼接滑窗原始 KV 与稀疏选取的第二路 KV：

  $$
  \mathrm{selectedKv} = \mathrm{concat}\!\left(\mathrm{ori\_kv},\ \mathrm{Gather}(\mathrm{cmp\_kv},\ \mathrm{cmp\_sparse\_indices}[i])\right),\quad 0 \le i < K_2
  $$

  阶段 2：计算 $P$、$dP$、$dS$：

  $$
  P = \mathrm{SimpleSoftmax}\!\left(\mathrm{Mask}(Q @ \mathrm{selectedKv}^{T} \cdot \mathrm{softmax\_scale}),\ \mathrm{softmax\_lse}\right)
  $$

  $$
  dP = dO @ \mathrm{selectedKv}^{T}
  $$

  $$
  dS = P \odot \left(dP - \mathrm{SoftmaxGrad}(dO, O)\right)
  $$

  阶段 3：计算 $dQ$ 与 $dKV$（分别累加至 dori_kv 与 dcmp_kv）：

  $$
  dQ = dS @ \mathrm{selectedKv} \cdot \mathrm{softmax\_scale}
  $$

  $$
  dKV = dS^{T} @ Q \cdot \mathrm{softmax\_scale} + P^{T} @ dO
  $$

  提供可选三路 RoPE（query_rope、ori_key_rope、cmp_key_rope）时，按相同方式计算 $dQ_{\mathrm{rope}}$、$d\mathrm{ori\_key\_rope}$ 与 $d\mathrm{cmp\_key\_rope}$；同时对第二路稀疏注意力概率沿 N1 维求均值得到 cmp_softmax_l1_norm。

- 计算规格为 BSND、float16 / bfloat16、B 支持 1..4096、N1 固定为 64、N2=1、D=512、K2 支持 128..8192 内 128 的倍数、ori_win_left=127、ori_win_right=0。
- 仅支持 BSND 布局，layout_q 和 layout_kv 均须为 BSND。
- SCFA 模式（原始 KV 滑窗 + 第二路 KV 稀疏）支持两种第二路 KV 压缩倍率：
  - cmp_ratio=4：4:1 压缩模式，须提供 cmp_residual_kv。
  - cmp_ratio=1：非压缩双 KV bank 模式，cmp_residual_kv 可选（默认 0）。
- **可选三路 RoPE**：query_rope、ori_key_rope、cmp_key_rope 必须同时提供或同时为 None（Dr=64，与 q 同 dtype）。未提供时仅对 512 维主分支计算注意力梯度，后三个输出 dq_rope、dori_key_rope、dcmp_key_rope 维持输出位并塌缩为秩 1 空张量 `(0,)`（与 q 同 dtype）。
- 当前支持的固定参数约束与预留参数说明：
  - ori_mask_mode 固定为 4（滑窗模式），cmp_mask_mode 固定为 3（rightDownCausal），ori_win_left 固定为 127，ori_win_right 固定为 0。
  - ori_sparse_indices、cu_seqlens_q、cu_seqlens_ori_kv、cu_seqlens_cmp_kv、ori_topk_length、sinks 当前不支持，须传 None；对应 dsinks 与 ori_softmax_l1_norm 恒返回秩 1 空张量 `(0,)`（float32）。
  - metadata 为预留参数，当前实现忽略，传 None 即可。
  - seqused_q、seqused_ori_kv、seqused_cmp_kv、cmp_topk_length 支持传入；当有效长度小于张量全长或提供 cmp_topk_length 时，退出融合 kernel 走分块边界回退路径（cmp_topk_length 用于截断第二路稀疏长度）。
- 所有输入张量必须位于同一 NPU 设备、内存连续且为物理 ND 格式；四维 TorchNPU 默认分配可能带 NCHW 标签，调用前可用 `torch_npu.npu_format_cast(tensor, 2)` 显式准备 ND 存储。
- 索引 KV 梯度采用非确定性 FP32 累加；开启 `torch.use_deterministic_algorithms(True)` 时会拒绝执行。

主要输入形状约定如下：

| 输入 | BSND | 说明 |
| --- | --- | --- |
| q / dout / attn_out | `[B,S1,N1,512]` | float16 / bfloat16 |
| softmax_lse | `[B,1,S1,N1]` | float32，前向 log-sum-exp |
| ori_kv | `[B,S2,1,512]` | float16 / bfloat16，必选（128-token 滑窗 KV） |
| cmp_kv | `[B,S3,1,512]` | float16 / bfloat16，必选（压缩或非压缩第二路 KV） |
| cmp_sparse_indices | `[B,S1,1,K2]` | int32，必选；当前 batch 内的索引，无效位用 -1 填充 |
| seqused_q / ori_kv / cmp_kv | 可选 `[B]` | int32，各序列实际有效长度 |
| cmp_residual_kv | 可选 `[B]` | int32，cmp_ratio=4 时必传，取值 0..cmp_ratio-1 |
| cmp_topk_length | 可选 `[B,S1,1]` | int32，非负有效长度 |
| query_rope | 可选 `[B,S1,N1,64]` | float16 / bfloat16，与另两路 RoPE 成组提供 |
| ori_key_rope | 可选 `[B,S2,1,64]` | float16 / bfloat16，与另两路 RoPE 成组提供 |
| cmp_key_rope | 可选 `[B,S3,1,64]` | float16 / bfloat16，与另两路 RoPE 成组提供 |

当前图声明为 NOT_CAPTURABLE，不从 eager 或编译成功推导图支持。

## 函数原型

```text
flashinfer.glm_v5.sparse_flash_mla_grad(
    q,
    dout,
    attn_out,
    softmax_lse,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    softmax_scale,
    cmp_ratio,
    *,
    ori_sparse_indices=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q='BSND',
    layout_kv='BSND',
    query_rope=None,
    ori_key_rope=None,
    cmp_key_rope=None,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.glm_v5.sparse_flash_mla_grad`（亦可通过 `flashinfer.glm_v5.sparse_flash_mla_grad` 访问，两者指向同一对象）。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 必选 | float16、bfloat16 | `[B,S1,N1,512]` |
| `dout` | 必选 | float16、bfloat16 | `[B,S1,N1,512]`，与 `q` 一致 |
| `attn_out` | 必选 | float16、bfloat16 | `[B,S1,N1,512]`，与 `q` 一致 |
| `softmax_lse` | 必选 | float32 | `[B,1,S1,N1]` |
| `ori_kv` | 必选 | float16、bfloat16 | `[B,S2,1,512]`，不可为 `None` |
| `cmp_kv` | 必选 | float16、bfloat16 | `[B,S3,1,512]`，不可为 `None` |
| `cmp_sparse_indices` | 必选 | int32 | `[B,S1,1,K2]`，不可为 `None` |
| `softmax_scale` | 必选 | float64 | 转换为 `float32` 后仍为有限正数；无 RoPE 通常为 `512**-0.5`，带 RoPE 通常为 `576**-0.5` |
| `cmp_ratio` | 必选 | int64 | 仅支持 `1` 或 `4` |
| `ori_sparse_indices` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `cu_seqlens_q` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `cu_seqlens_ori_kv` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `cu_seqlens_cmp_kv` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `seqused_q` | 可选 | int32 | 默认 `None`；`[B]`，范围 `[0, S1]` |
| `seqused_ori_kv` | 可选 | int32 | 默认 `None`；`[B]`，范围 `[0, S2]` |
| `seqused_cmp_kv` | 可选 | int32 | 默认 `None`；`[B]`，范围 `[0, S3]` |
| `cmp_residual_kv` | 可选 | int32 | 默认 `None`；`[B]`，范围 `[0, cmp_ratio - 1]`，`cmp_ratio=4` 时必传 |
| `ori_topk_length` | 可选 | int32 | 默认 `None`，当前不支持，须为 `None` |
| `cmp_topk_length` | 可选 | int32 | 默认 `None`；`[B,S1,1]`，非负整数（上限截断至 `K2`） |
| `sinks` | 可选 | float32 | 默认 `None`，当前不支持，须为 `None` |
| `metadata` | 可选 | int32 | 默认 `None`，预留参数，当前实现忽略 |
| `ori_mask_mode` | 可选 | int64 | 默认 `4`，固定 `4`（滑窗模式） |
| `cmp_mask_mode` | 可选 | int64 | 默认 `3`，固定 `3`（rightDownCausal） |
| `ori_win_left` | 可选 | int64 | 默认 `127`，固定 `127` |
| `ori_win_right` | 可选 | int64 | 默认 `0`，固定 `0` |
| `layout_q` | 可选 | string | 默认 `'BSND'`，仅支持 `BSND` |
| `layout_kv` | 可选 | string | 默认 `'BSND'`，仅支持 `BSND` |
| `query_rope` | 可选 | float16、bfloat16 | 默认 `None`；`[B,S1,N1,64]`，与另两路 RoPE 同时传入或省略 |
| `ori_key_rope` | 可选 | float16、bfloat16 | 默认 `None`；`[B,S2,1,64]`，与另两路 RoPE 同时传入或省略 |
| `cmp_key_rope` | 可选 | float16、bfloat16 | 默认 `None`；`[B,S3,1,64]`，与另两路 RoPE 同时传入或省略 |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `dq` | 与 `q` 一致 | `[B,S1,N1,512]` |
| `dori_kv` | 与 `q` 一致 | `[B,S2,1,512]` |
| `dcmp_kv` | 与 `q` 一致 | `[B,S3,1,512]` |
| `dsinks` | float32 | `(0,)`（固定空张量占位） |
| `ori_softmax_l1_norm` | float32 | `(0,)`（固定空张量占位） |
| `cmp_softmax_l1_norm` | float32 | `[B,S1,1,K2]` |
| `dq_rope` | 与 `q` 一致 | `[B,S1,N1,64]`；未传 RoPE 时为 `(0,)` |
| `dori_key_rope` | 与 `q` 一致 | `[B,S2,1,64]`；未传 RoPE 时为 `(0,)` |
| `dcmp_key_rope` | 与 `q` 一致 | `[B,S3,1,64]`；未传 RoPE 时为 `(0,)` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `B` | `[1, 4096]` | `1` |
| `S1` | `[1, 1048576]` | `1` |
| `S2` | `[1, 1048576]` | `1` |
| `S3` | `[1, 1048576]` | `1` |
| `N1` | 固定 `64` | `64` |
| `N2` | 固定 `1` | `1` |
| `D` | 固定 `512` | `512` |
| `Dr` | 固定 `64`（RoPE 模式） | `64` |
| `K2` | `[128, 8192]` | `128` |

## dtype 组合

共 4 组（`float16` / `bfloat16` × 无 RoPE / 三路 RoPE），不在表内的组合会被能力检查拒绝。缺席的可选张量在签名中写作 `none`。

列顺序为 `q`、`dout`、`attn_out`、`softmax_lse`、`ori_kv`、`cmp_kv`、`cmp_sparse_indices`、`ori_sparse_indices`、`cu_seqlens_q`、`cu_seqlens_ori_kv`、`cu_seqlens_cmp_kv`、`seqused_q`、`seqused_ori_kv`、`seqused_cmp_kv`、`cmp_residual_kv`、`ori_topk_length`、`cmp_topk_length`、`sinks`、`metadata`、`query_rope`、`ori_key_rope`、`cmp_key_rope`、`dq`、`dori_kv`、`dcmp_kv`、`dsinks`、`ori_softmax_l1_norm`、`cmp_softmax_l1_norm`、`dq_rope`、`dori_key_rope`、`dcmp_key_rope`。

```text
  float16,  float16,  float16,  float32, float16,  float16,  int32, none, none, none, none, int32|none, int32|none, int32|none, int32|none, none, int32|none, none, int32|none, none,     none,     none,     float16,  float16,  float16,  float32, float32, float32, float16,  float16,  float16
  float16,  float16,  float16,  float32, float16,  float16,  int32, none, none, none, none, int32|none, int32|none, int32|none, int32|none, none, int32|none, none, int32|none, float16,  float16,  float16,  float16,  float16,  float16,  float32, float32, float32, float16,  float16,  float16
  bfloat16, bfloat16, bfloat16, float32, bfloat16, bfloat16, int32, none, none, none, none, int32|none, int32|none, int32|none, int32|none, none, int32|none, none, int32|none, none,     none,     none,     bfloat16, bfloat16, bfloat16, float32, float32, float32, bfloat16, bfloat16, bfloat16
  bfloat16, bfloat16, bfloat16, float32, bfloat16, bfloat16, int32, none, none, none, none, int32|none, int32|none, int32|none, int32|none, none, int32|none, none, int32|none, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, bfloat16, float32, float32, float32, bfloat16, bfloat16, bfloat16
```

## 调用示例

```python
import flashinfer

# 1) SCFA 4:1 压缩模式（cmp_ratio=4，带三路 RoPE）
(
    dq,
    dori_kv,
    dcmp_kv,
    dsinks,
    ori_softmax_l1_norm,
    cmp_softmax_l1_norm,
    dq_rope,
    dori_key_rope,
    dcmp_key_rope,
) = flashinfer.glm_v5.sparse_flash_mla_grad(
    q,
    dout,
    attn_out,
    softmax_lse,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    576**-0.5,
    4,
    cmp_residual_kv=cmp_residual_kv,
    query_rope=query_rope,
    ori_key_rope=ori_key_rope,
    cmp_key_rope=cmp_key_rope,
    backend="catlass_dsl",
)

# 2) SCFA 非压缩模式（cmp_ratio=1，不含 RoPE，后 3 个输出为 (0,) 空张量）
(
    dq,
    dori_kv,
    dcmp_kv,
    dsinks,
    ori_softmax_l1_norm,
    cmp_softmax_l1_norm,
    dq_rope,
    dori_key_rope,
    dcmp_key_rope,
) = flashinfer.glm_v5.sparse_flash_mla_grad(
    q,
    dout,
    attn_out,
    softmax_lse,
    ori_kv,
    second_kv,
    sparse_indices,
    512**-0.5,
    1,
    backend="catlass_dsl",
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `catlass_dsl/glm_v5/sparse_flash_mla_grad/Ascend950` | jit | 不可用 |

设备 kernel 位于 `flashinfer/catlass_dsl/models/glm_v5/sparse_flash_mla_grad/kernels/` 目录（`smlag.py`、`smlag_kernels.py` 等），使用 `catlass.tla`（`@tla.jit`）按需 JIT 编译，无 `csrc/` 源码与 OpDef。依赖可选包 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra），且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。

## 数值验证

样例与容差在 `flashinfer/operators/models/glm_v5/sparse_flash_mla_grad/cases.py`，测试脚本为 `tests/operators/models/glm_v5/test_sparse_flash_mla_grad.py`。

公共接口验收对 FP16 和 BF16 使用相同的容差。每个非空输出的各元素均须满足 `abs(actual - golden) <= atol + rtol * abs(golden)`。

| 输出 | atol | rtol |
| --- | --- | --- |
| `dq` | 0.005 | 0.015 |
| `dori_kv` | 0.005 | 0.015 |
| `dcmp_kv` | 0.005 | 0.015 |
| `dsinks` | -（空占位） | -（空占位） |
| `ori_softmax_l1_norm` | -（空占位） | -（空占位） |
| `cmp_softmax_l1_norm` | 0.005 | 0.015 |
| `dq_rope` | 0.005 | 0.015 |
| `dori_key_rope` | 0.005 | 0.015 |
| `dcmp_key_rope` | 0.005 | 0.015 |

测试脚本不取 `aot_runtime` fixture（该 fixture 会设置 `FLASHINFER_NPU_JIT_DISABLE=1` 导致 JIT 后端不可用）。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
