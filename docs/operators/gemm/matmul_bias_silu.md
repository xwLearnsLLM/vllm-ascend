# matmul_bias_silu

## 产品支持情况

Ascend950（A5）。后端为 `ascendc`。未声明图捕获能力。

## 功能说明

用已注册的 Ascend C kernel 计算 `silu(a @ b + bias)`。

所有张量都是 NPU ND 格式下连续的 BF16：`a[M,K]`、`b[K,N]`、`bias[N]`、`out[M,N]`。`M`、`N`、`K` 必须是 `[16,256]` 内 16 的倍数。dispatcher 会拒绝不支持的形状、dtype 和布局。已校验的安装包会被自动使用，没有包时只有在 JIT 开启的情况下才能编译。这个 eager 入口不支持图捕获。

公共入口是 `flashinfer.gemm.matmul_bias_silu`，顶层 `flashinfer.matmul_bias_silu` 是同一个函数。

## 函数原型

```text
flashinfer.gemm.matmul_bias_silu(
    a,
    b,
    bias,
    out=None,
    *,
    backend: Union[str, Backend, None] = "auto",
    kernel_id: Optional[str] = None,
)
```

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `a` | 必选 | bfloat16 | `[M,K]` |
| `b` | 必选 | bfloat16 | `[K,N]` |
| `bias` | 必选 | bfloat16 | `[N]` |

## 输出说明

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `out` | bfloat16 | `[M,N]` |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `M` | `[16, 256]` | `16` |
| `N` | `[16, 256]` | `16` |
| `K` | `[16, 256]` | `16` |

## 调用示例

形状取自 [`cases.py`](../../../flashinfer/operators/gemm/matmul_bias_silu/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer

a = torch.randn(16, 48).bfloat16().npu()
b = torch.randn(48, 32).bfloat16().npu()
bias = torch.randn(32).bfloat16().npu()

out = flashinfer.matmul_bias_silu(a, b, bias)  # [16, 32]
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/t2/matmul_bias_silu/native/op_package/Ascend950` | aot | 允许 |

设备源码在 `csrc/kernels/gemm/matmul_bias_silu`，算子类型 `FiMatmulBiasSilu`，工作区上界 17039360 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/gemm/matmul_bias_silu/cases.py)，脚本是 [`test_matmul_bias_silu.py`](../../../tests/operators/test_matmul_bias_silu.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `out` | 0.008 | 0.008 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
