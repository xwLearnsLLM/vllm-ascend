# matmul

## 产品支持情况

Ascend950（A5）。后端为 `cann`、`ascendc`、`triton`。未声明图捕获能力。

## 功能说明

通过 CANN、Ascend C AOT 或 Triton JIT 计算 `out = a @ b`。

三个后端接受完全相同的输入：Ascend950 上连续的 ND BF16 张量 `a[M,K]`、`b[K,N]`、`out[M,N]`，`M`/`N`/`K` 是 `[16,256]` 内 16 的倍数。输出分配和校验先于后端执行；输入不会被拷贝、转换或重排，`out` 不能与输入重叠。`backend` 取 `cann`、`ascendc`、`triton` 或 `auto`，`auto` 先消费有效的 tuning 记录，再按配置的确定性顺序选择。Ascend C 要求已安装 AOT 包，且从不回退到 JIT。

eager 执行提交到调用方当前的 NPU stream。要在另一个 stream 上消费结果，需自行做 stream 定序或插入 event。

公共入口是 `flashinfer.gemm.matmul`，顶层 `flashinfer.matmul` 是同一个函数。

## 函数原型

```text
flashinfer.gemm.matmul(
    a,
    b,
    out=None,
    *,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
)
```

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `a` | 必选 | bfloat16 | `[M,K]` |
| `b` | 必选 | bfloat16 | `[K,N]` |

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

形状取自 [`cases.py`](../../../flashinfer/operators/gemm/matmul/cases.py) 的默认样例。

```python
import torch
import torch_npu
import flashinfer

a = torch.randn(32, 48).bfloat16().npu()
b = torch.randn(48, 64).bfloat16().npu()

out = flashinfer.matmul(a, b)                     # [32, 64]，按选型规则挑后端
flashinfer.matmul(a, b, out, backend="triton")    # 写进调用方缓冲并锁定后端
```

## 实现选型

```text
flashinfer.gemm.matmul / flashinfer.matmul
  → Torch functional 或 out
  → gemm._matmul_impl：元数据/输出约定/签名
  → dispatch：按输入、硬件、显式覆盖与能力选择
  → 公共层准备或复用 out
  → run_selected
      cann runner       → 已安装 torch.mm 的 NPU 路径
      ascendc runner    → 本仓已验证 op-package → ACLNN
      triton runner     → 本目录 Triton kernel / JIT / launch
```

三个实现共享 `op="gemm.matmul"`；不同 kernel_id 区分具体实现。当前共同输入是连续 BF16 ND，M/N/K 为 16..256 的 16 倍数。指定 backend 先筛选候选，指定 ID 锁定兼容实现；无调优 winner 时按现有档位选择，不按登记顺序，也不预设 Ascend C 或 Triton 更快。

Ascend C implementation 声明 NativeBinding/BuildConfig，设备源码在 `csrc/kernels/gemm/matmul/op_kernel/arch35/`；Triton implementation 引用本目录 `kernels.py`，runner 负责其编译身份和启动。二者都不是公共接口本体，CANN 则适配已有厂商执行路径。

未提供 out 时公共层在选型后分配，提供 out 时保留对象身份并检查 alias。Ascend C Matmul 是 AOT-only；缺包不会把同一次调用改成另一后端重试。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/gemm/matmul/native/op_package/Ascend950` | aot | 禁止 |
| `cann/gemm/matmul_v1` | none | — |
| `triton/gemm/matmul_v1/Ascend950` | jit | — |

设备源码在 `csrc/kernels/gemm/matmul`，算子类型 `FiMatmul`，工作区上界 0 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/gemm/matmul/cases.py)，脚本是 [`test_matmul.py`](../../../tests/operators/test_matmul.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `out` | 0.008 | 0.008 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
