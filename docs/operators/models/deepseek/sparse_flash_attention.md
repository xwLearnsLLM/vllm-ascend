# sparse_flash_attention

## 产品支持情况

Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

MLA 稀疏注意力，支持可选的已编码 RoPE 和分页 KV。返回 `(attention_out, softmax_max, softmax_sum)` 三个张量，不是单个 Tensor。

- 计算为 MLA absorb：D=512、KV head=1，Q head 为 1..64 或 128；FP16/BF16。
- query 支持 BSND/TND，KV 支持 BSND/TND/PA_BSND；TND 需要对应前缀长度，分页 KV 需要页表和有效长度。
- 可选 query/key RoPE 成对提供，Dr=64；稀疏块大小为 1..128 的二次幂。
- sparse_mode 仅 0 或 3，分别为 full 与 bottom-right causal；attention_mode 固定 2，pre_tokens/next_tokens 均要求 INT64_MAX，当前不提供额外窗口裁剪。
- 输入与用户 out 必须连续、物理 ND；四维 TorchNPU 默认分配可能带 NCHW 标签，调用方显式准备格式，框架不改写输入或替换用户 out。
- 默认后两个 FP32 输出形状为 `(0,)`；启用 return_softmax_lse 后，BSND 辅助形状为 `[B,1,Sq,H]`，TND 为 `[1,Tq,H]`。

布局只接受 BSND/BSND、TND/TND、BSND/PA_BSND、TND/PA_BSND 四种 query/KV 配对。主要输入如下：

| 输入 | BSND | TND 或分页约定 |
| --- | --- | --- |
| query | `[B,Sq,H,512]` | TND 为 `[Tq,H,512]` |
| key/value | `[B,Sk,1,512]` | TND 为 `[Tkv,1,512]`；PA_BSND 为 `[blocks,block_size,1,512]` |
| sparse_indices | INT32 `[B,Sq,1,Ns]` | TND 为 `[Tq,1,Ns]`；索引是序列内 KV 稀疏块编号，尾部用 -1 填充 |
| actual_seq_lengths_query / kv | 可选 INT32 `[B]` 有效长度 | TND 为非递减前缀和，末项等于总 token；分页 KV 必须提供有效长度 |
| block_table | 不提供 | 分页使用 INT32 `[B,max_blocks]` 物理块号；block_size 为 16..1024 的 16 倍数，且能被 sparse_block_size 整除 |

`scale_value` 要求正有限数。调用前可用 `torch_npu.npu_format_cast(tensor, 2)` 显式准备 ND 存储，特别是四维输入、索引、RoPE 和用户 out；shape 连续本身不保证物理格式标签满足约定。

索引、长度与页表的值约束由公共 validate_values 校验；native ABI 的正尺寸约束保持不变，关闭辅助输出时由 runner 提供内部占位缓冲。当前图声明为 NOT_CAPTURABLE，不从 eager 或编译成功推导图支持。

A2/A3 使用相同公共接口与 runner，各自的包携带各自的冻结原生产物；A3 真机数值未验证。

## 函数原型

```text
flashinfer.deepseek.sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sparse_block_size=1,
    layout_query='BSND',
    layout_kv='BSND',
    sparse_mode=3,
    pre_tokens=9223372036854775807,
    next_tokens=9223372036854775807,
    attention_mode=2,
    return_softmax_lse=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.deepseek.sparse_flash_attention`。该算子归 DeepSeek 模型所有，只装在 `flashinfer.deepseek` 下，不进 `flashinfer` 顶层。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `query` | 必选 | float16 | `[Q0,Q1,H,512]` 或 `[Q0,H,512]` |
| `key` | 必选 | float16 | `[K0,K1,1,512]` 或 `[K0,1,512]` |
| `value` | 必选 | float16 | `[K0,K1,1,512]` 或 `[K0,1,512]` |
| `sparse_indices` | 必选 | int32 | `[Q0,Q1,1,SP]` 或 `[Q0,1,SP]` |
| `block_table` | 可选 | int32 | `[B,NB]` |
| `actual_seq_lengths_query` | 可选 | int32 | `[B]` |
| `actual_seq_lengths_kv` | 可选 | int32 | `[B]` |
| `query_rope` | 可选 | float16 | `[Q0,Q1,H,64]` 或 `[Q0,H,64]` |
| `key_rope` | 可选 | float16 | `[K0,K1,1,64]` 或 `[K0,1,64]` |
| `scale_value` | 必选 | float64 | 有限数 |
| `sparse_block_size` | 可选 | int64 | 默认 `1`，`[1, 128]` |
| `layout_query` | 可选 | string | 默认 `'BSND'` |
| `layout_kv` | 可选 | string | 默认 `'BSND'` |
| `sparse_mode` | 可选 | int64 | 默认 `3`，`[0, 3]` |
| `pre_tokens` | 可选 | int64 | 默认 `9223372036854775807`，固定 `INT64_MAX` |
| `next_tokens` | 可选 | int64 | 默认 `9223372036854775807`，固定 `INT64_MAX` |
| `attention_mode` | 可选 | int64 | 默认 `2`，固定 `2` |
| `return_softmax_lse` | 可选 | bool | 默认 `False` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `attention_out` | float16 | `[Q0,Q1,H,512]` 或 `[Q0,H,512]` |
| `softmax_max` | float32 | `[1]` 或 `[Q0,1,Q1,H]` 或 `[1,Q0,H]` |
| `softmax_sum` | float32 | `[1]` 或 `[Q0,1,Q1,H]` 或 `[1,Q0,H]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `Q0` | `[1, 1048576]` | `1` |
| `Q1` | `[1, 1048576]` | `1` |
| `H` | `[1, 128]` | `1` |
| `K0` | `[1, 1048576]` | `1` |
| `K1` | `[1, 1048576]` | `1` |
| `SP` | `[1, 65536]` | `1` |
| `B` | `[1, 4096]` | `1` |
| `NB` | `[1, 65536]` | `1` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `query`、`key`、`value`、`sparse_indices`、`block_table`、`actual_seq_lengths_query`、`actual_seq_lengths_kv`、`query_rope`、`key_rope`、`attention_out`、`softmax_max`、`softmax_sum`。

```text
  float16, float16, float16, int32, int32, int32, int32, float16, float16, float16, float32, float32
  bfloat16, bfloat16, bfloat16, int32, int32, int32, int32, bfloat16, bfloat16, bfloat16, float32, float32
```

## 调用示例

```python
attention_out, softmax_max, softmax_sum = flashinfer.deepseek.sparse_flash_attention(
    query, key, value, sparse_indices, scale_value,
    query_rope=query_rope, key_rope=key_rope,
    sparse_mode=3, return_softmax_lse=True, backend="ascendc",
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/deepseek/sparse_flash_attention/native/Ascend910B` | aot | 禁止 |
| `ascendc/deepseek/sparse_flash_attention/native/Ascend910C` | aot | 禁止 |

设备源码在 `csrc/kernels/models/deepseek/sparse_flash_attention`，算子类型 `FiSparseFlashAttention`，工作区上界 134217728 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../../flashinfer/operators/models/deepseek/sparse_flash_attention/cases.py)，脚本是 [`test_sparse_flash_attention.py`](../../../../tests/operators/models/deepseek/test_sparse_flash_attention.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `attention_out` | 0.006 | 0.03 |
| `softmax_max` | 0.003 | 0.01 |
| `softmax_sum` | 0.03 | 0.01 |

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../../tests/README.md#怎么跑)。
