# single_prefill_catlass

## 产品支持情况

Ascend950（A5）、Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`、`catlass_dsl`。未声明图捕获能力。

## 功能说明

在 A2/A3/A5 上计算稠密的 `softmax(q @ k.T / sqrt(128)) @ v`。

输入是连续的 FP16 或 BF16 NPU ND 张量，三者共用同一 dtype：`q[S,H,128]`、`k[T,H,128]`、`v[T,H,128]`。`S` 和 `T` 是 `[128,512]` 内 128 的倍数，`H` 取 `[1,8]`，由 Q/K/V 共享，隐含 batch 为 1。只支持 NHD、非因果、无 mask 的注意力：序列长度完全由稠密形状给出，不接受运行期长度张量。可选的 `out` 与 Q 同形同 dtype；输入输出别名会在 dispatch 阶段、懒加载的 package runner 解析之前就被拒绝。

不支持的元数据和选项在分配输出之前就于 dispatch 阶段失败。已安装的 AOT 包走统一的校验加载器，没有包时只能在现有 JIT 策略下编译。这个 eager 入口不支持图捕获，也不声明支持数据相关的 tiling。

公共入口是 `flashinfer.attention.catlass_prefill.single_prefill_with_kv_cache_catlass`。

该入口与普通 `attention.single_prefill` 是不同逻辑 op，不会仅因数学相似就自动混选 CANN。实验 Triton FA 需要独立 registry 作用域；默认生产集合不因此变化。

## 函数原型

```text
flashinfer.attention.catlass_prefill.single_prefill_with_kv_cache_catlass(
    q,
    k,
    v,
    *,
    causal=False,
    kv_layout="NHD",
    custom_mask=None,
    out=None,
    backend="auto",
    kernel_id=None,
)
```

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `q` | 必选 | float16 | `[S,H,D]` |
| `k` | 必选 | float16 | `[T,H,D]` |
| `v` | 必选 | float16 | `[T,H,D]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `out` | float16 | `[S,H,D]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `S` | `[128, 512]` | `128` |
| `T` | `[128, 512]` | `128` |
| `H` | `[1, 8]` | `1` |
| `D` | 固定 `128` | `128` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `q`、`k`、`v`、`out`。

```text
  float16, float16, float16, float16
  bfloat16, bfloat16, bfloat16, bfloat16
```

## 调用示例

```python
output = flashinfer.single_prefill_with_kv_cache_catlass(q, k, v, backend="ascendc")
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/t4/flash_attention/catlass/op_package/Ascend910B` | aot | 允许 |
| `ascendc/t4/flash_attention/catlass/op_package/Ascend910C` | aot | 允许 |
| `ascendc/t4/flash_attention/catlass/op_package/Ascend950` | aot | 允许 |
| `catlass_dsl/attention/single_prefill_catlass/Ascend950` | jit | — |

设备源码在 `csrc/kernels/attention/flash_attention`，算子类型 `FiFlashAttention`，工作区上界 16777216 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/single_prefill_catlass/cases.py)，脚本是 [`test_single_prefill_catlass.py`](../../../tests/operators/test_single_prefill_catlass.py)。该脚本走公共入口的默认选型，覆盖的是上表的 `ascendc` 记录；`catlass_dsl` 记录须显式指定才会执行，本仓没有覆盖它的测试。

| 输出 | atol | rtol |
| --- | --- | --- |
| `out` | 0.004 | 0.008 |

`cases.py` 另外定义了 `tolerances`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
