# deepseek_v4_1.mega_mhc

MegaMHC 在一次调用中更新四路残差和下一层的混合系数，并输出归一化后的 BF16 激活及其 MXFP8 量化结果。

**支持模型** 为采用四路残差的 DeepSeek V4.1。

## 产品支持情况

| 产品 | 是否支持 | 适用范围 |
| --- | :---: | --- |
| Atlas A2 系列 | × | Ascend910B |
| Atlas A3 系列 | × | Ascend910C |
| Ascend950 系列 | √ | 28、32 或 36 个 Cube 核，`ascendc` 后端 |

## 函数原型

公共接口只在 `flashinfer.deepseek_v4_1` 下导出。以下是函数签名，完整示例见[调用示例](#调用示例)。

```python
def mega_mhc(
    x, residual, previous_mix, post_mix, comb_res_mix,
    fn, mix_scales, mix_bases, rmsnorm_weight,
    *,
    sinkhorn_iters=20,
    rmsnorm_eps=7e-6,
    hc_norm_eps=2e-5,
    hc_pre_eps=3e-4,
    hc_post_scale=1.25,
    sinkhorn_eps=2e-6,
    rmsnorm_scale=1.0,
    y_sf_layout="row",
    y_bf16=True,
    y_fp8=True,
    out=None,
    backend=None,
    kernel_id=None,
): ...
```

## 功能说明

### 计算公式

省略 token 下标。用 $B$ 表示按最近偶数舍入到 BF16，用
$\mathrm{rms}(v,\epsilon)=v/\sqrt{\mathrm{mean}(v^2)+\epsilon}$ 表示不带权重的 RMSNorm。

1. 更新残差。$p$ 为 `post_mix`，$C$ 为 `comb_res_mix`，$a$ 为 `residual`。输出 `new_residual` 为
   $$r_{i,d}=B\left(p_i x_d+\sum_{j=0}^{3} C_{j,i}a_{j,d}\right).$$
2. 展平 $r$ 得到 $4H$ 维向量。用 `fn` 投影到 24 维，分别对第 0～3、4～7、8～23 维应用 `mix_scales` 的三个值，随后加上 `mix_bases`。记按组广播的缩放向量为 $s$、偏置为 $b$。
   $$z=\left(\mathrm{rms}(\mathrm{flatten}(r),\mathrm{hc\_norm\_eps})\,\mathrm{fn}^{\mathsf T}\right)\odot s+b.$$
3. `new_previous_mix` 为 $\sigma(z_{0:4})+\mathrm{hc\_pre\_eps}$，`new_post_mix` 为 $\sigma(z_{4:8})\cdot\mathrm{hc\_post\_scale}$。将最后 16 维排成 $4\times4$ 矩阵，逐行 softmax 后加 `sinkhorn_eps`，先做一次列归一化，再交替做行、列归一化共 `sinkhorn_iters - 1` 轮。每次归一化的分母加 `sinkhorn_eps`，得到 `new_comb_res_mix`。
4. 使用输入 `previous_mix` 的系数 $q_i$ 混合新残差，`new_previous_mix` 留给下一层。设 $w$ 为 `rmsnorm_weight`。
   $$u=B\left(\sum_{i=0}^{3}q_i r_i\right),\qquad y=B\left(\mathrm{rms}(u,\mathrm{rmsnorm\_eps})\odot w\cdot\mathrm{rmsnorm\_scale}\right).$$
5. 按行每 32 个 BF16 元素组成一组 $v$。令 $e=\lceil\log_2(\max(10^{-4},\max |v|)/448)\rceil$，量化结果为 $\mathrm{E4M3FN}(v/2^e)$。`y_sf` 按顺序保存带偏置的指数 $e+127$，每两个相邻的 UE8M0 字节打包为一个 int16。

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token 数 | 1～8192 |
| `H` | 隐藏维度 | 2048～7168，512 的倍数 |
| `R` | 残差路数 | 4 |
| `4H` | 展平残差的宽度 | 8192～28672，2048 的倍数 |
| `MF` | 投影输出宽度 | `R + R + R² = 24` |
| `MX` | 共享一个量化指数的元素数 | 32 |
| `P` | 列主序 scale 的列间距 | `4 * ceil(T / 4)` |

## 参数说明

### 输入

九个输入均为必选张量。

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, H]` | bfloat16 | ND | 本层输入 |
| `residual` | `[T, 4, H]` | bfloat16 | ND | 四路残差 |
| `previous_mix` | `[T, 4]` | float32 | ND | 当前用于混合残差的系数 |
| `post_mix` | `[T, 4, 1]` | float32 | ND | 本层输入进入各路新残差的系数 |
| `comb_res_mix` | `[T, 4, 4]` | float32 | ND | 当前组合系数，`[t, j, i]` 是第 `j` 路残差进入第 `i` 路新残差的系数 |
| `fn` | `[24, 4H]` | float32 | ND | 投影矩阵 |
| `mix_scales` | `[3]` | float32 | ND | 投影结果的分组缩放 |
| `mix_bases` | `[24]` | float32 | ND | 投影结果的平移 |
| `rmsnorm_weight` | `[H]` | bfloat16 | ND | 最后一次 RMSNorm 的权重 |

### 属性

以下属性均通过关键字传入。模型常数应与权重对应的配置一致。

| 参数名 | 必选性 | 类型 | 取值与默认值 | 含义 |
| --- | --- | --- | --- | --- |
| `sinkhorn_iters` | 可选 | int | `>= 1`，默认 `20` | Sinkhorn 迭代次数 |
| `rmsnorm_eps` | 可选 | float | `> 0`，默认 `7e-6` | 最后一次 RMSNorm 的系数 |
| `hc_norm_eps` | 可选 | float | `> 0`，默认 `2e-5` | 投影前 RMSNorm 的系数 |
| `hc_pre_eps` | 可选 | float | `> 0`，默认 `3e-4` | 加到 `new_previous_mix` 上的值 |
| `hc_post_scale` | 可选 | float | 有限值，默认 `1.25` | `new_post_mix` 的缩放 |
| `sinkhorn_eps` | 可选 | float | `> 0`，默认 `2e-6` | Sinkhorn 归一化时加到矩阵上的值 |
| `rmsnorm_scale` | 可选 | float | 有限值，默认 `1.0` | 与 `rmsnorm_weight` 相乘的系数 |
| `y_sf_layout` | 可选 | str | `"row"` 或 `"col"`，默认 `"row"` | `y_sf` 的排列方式，见输出说明 |
| `y_bf16` | 可选 | bool | `True` 或 `False`，默认 `True` | 为 `False` 时内核不写回归一化后的 `y`，见输出说明 |
| `y_fp8` | 可选 | bool | `True` 或 `False`，默认 `True` | 为 `False` 时内核不做量化，不写 `y_fp8` 和 `y_sf`，见输出说明 |

### 框架参数

| 参数 | 默认值 | 用法 |
| --- | --- | --- |
| `out` | `None` | 默认分配新输出。也可按返回顺序提供七个连续 ND 缓冲区，形状、类型、设备须匹配，缓冲区不得重叠 |
| `backend` | `None` | 默认优先按形状 JIT。显式指定 `"ascendc"` 走 AOT 包 |
| `kernel_id` | `None` | 指定[实现](#实现)中的完整 ID 走 AOT 包 |

参见[公共入口约定](../../README.md#公共入口约定)。

## 输出说明

### 输出

返回七元组，顺序如下。表中形状为调用方看到的逻辑形状。

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `new_residual` | `[T, 4, H]` | bfloat16 | ND | 新残差 |
| `new_post_mix` | `[T, 4, 1]` | float32 | ND | 下一步的输入混合系数 |
| `new_comb_res_mix` | `[T, 4, 4]` | float32 | ND | 下一步的组合系数 |
| `y` | `[T, H]` | bfloat16 | ND | 归一化后的输出 |
| `new_previous_mix` | `[T, 4]` | float32 | ND | 下一步的残差混合系数 |
| `y_fp8` | `[T, H]` | float8_e4m3fn | ND | `y` 的 FP8 量化 |
| `y_sf` | `[T, H/64]` | int16 | ND | `y_fp8` 的缩放因子，两组指数打包为一个字 |

### Scale 的逻辑形状和存储

`y_sf[t, c]` 保存第 `t` 行第 `64*c` 至 `64*c+63` 个元素的两组指数。两种布局都返回 `[T, H/64]`。

| `y_sf_layout` | 对应布局 | `out[6]` 连续存储形状 | 返回步长 |
| --- | --- | --- | --- |
| `"row"` | `y_routed_sf` | `[T, H/64]` | `(H/64, 1)` |
| `"col"` | `y_gemm_sf` | `[P, H/64]` | `(1, P)` |

列主序返回底层缓冲区的跨步视图，元素偏移为 `t + c*P`。每列末尾的填充不写入。例如 T=193、H=5120 时，列主序 `out[6]` 需要 `[196, 80]` 的连续存储，返回视图为 `[193, 80]`，步长为 `(1, 196)`。

## 公共约束与边界

- 所有输入和调用方提供的输出缓冲区必须在同一块 NPU 上，使用连续 ND 格式。NZ 不支持。返回的列主序 scale 视图可以不连续。
- `T`、`H` 超出范围，输入形状或类型不匹配，或两个输出开关同时关闭时，公共入口拒绝调用。
- 输出开关不改变返回元组长度。关闭 BF16 最终写回时，`y` 仍用作归一化前的中间缓冲区。关闭 FP8 时，`y_fp8` 和 `y_sf` 不写入。请只读取下表指定的有效输出。

| `y_bf16` | `y_fp8` | 除新残差及三组新系数外可读取的输出 | 执行路径 |
| --- | --- | --- | --- |
| `True` | `True` | `y`、`y_fp8`、`y_sf` | JIT 支持两种布局，AOT 仅支持行主序 |
| `True` | `False` | `y` | 仅 JIT |
| `False` | `True` | `y_fp8`、`y_sf` | 仅 JIT |
| `False` | `False` | 无 | 抛出 `ValueError` |

## 调用示例

```python
import torch
import torch_npu
from flashinfer.deepseek_v4_1 import mega_mhc

torch.manual_seed(42)
t, h = 192, 5120
x = torch.randn(t, h).bfloat16().npu()
residual = torch.randn(t, 4, h).bfloat16().npu()
previous_mix = torch.rand(t, 4).npu()
post_mix = torch.rand(t, 4, 1).npu()
comb_res_mix = torch.rand(t, 4, 4).npu()
fn = (torch.rand(24, 4 * h) * 0.1 - 0.05).npu()
mix_scales = torch.rand(3).npu()
mix_bases = torch.rand(24).npu()
rmsnorm_weight = torch.randn(h).bfloat16().npu()

args = (x, residual, previous_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases, rmsnorm_weight)
outputs = mega_mhc(*args)
new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_fp8, y_sf = outputs
assert y.shape == y_fp8.shape == (t, h)
assert y_sf.shape == (t, h // 64)
```

## 图模式与非默认流

默认形状 JIT 路径已在 Ascend950 的 32 核设备上验证固定形状、固定地址的 NPUGraph 捕获和回放。以下示例接续上面的 `args`。保持输入、输出及图对象存活，更新输入时原地改写张量。形状、地址或属性变化后应重新捕获。

```python
torch.npu.synchronize()  # 上一段已执行一次 eager 调用
graph = torch.npu.NPUGraph()
stream = torch.npu.Stream()
with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
    captured = mega_mhc(*args)

x.zero_()
torch.npu.synchronize()
graph.replay()
torch.npu.synchronize()
y_replayed = captured[3]
expected = mega_mhc(*args)
torch.npu.synchronize()
assert torch.equal(y_replayed, expected[3])
```

- 图示例需要 JIT 工具链。请勿设置 `FLASHINFER_NPU_JIT_DISABLE=1` 或指定 `backend`、`kernel_id`。注册的 AOT 入口声明为 `NOT_CAPTURABLE`，框架会拒绝在捕获中调用该入口。
- JIT 和 AOT 均在当前 NPU 流上执行。跨流消费结果时，由调用方建立依赖。JIT 按设备和大小复用工作区，使用同一工作区的调用应串行执行。
- `torch.compile` 追踪时通过 `torch.ops.flashinfer.mega_mhc` 或 `mega_mhc_out` 进入算子。测试覆盖 `backend="eager"`、`fullgraph=True` 和静态、动态两种形状配置。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT | 图能力 |
| --- | --- | --- | --- |
| `ascendc/deepseek_v4_1/mega_mhc/native/Ascend950` | AOT | 禁止 | `NOT_CAPTURABLE` |

[设备源码](../../../../csrc/kernels/models/deepseek_v4_1/mega_mhc)的算子类型为 `FiMegaMhcDeepGemm`，AOT 工作区上界为 24 MiB。上游内核来自 DeepGEMM-Ascend `fd5d22d`，详见[内核来源与许可](../../../../csrc/kernels/models/deepseek_v4_1/mega_mhc/op_kernel/deep_gemm/README.md)和 [DeepJIT 说明](../../../../csrc/kernels/models/deepseek_v4_1/mega_mhc/op_jit/README.md)。

公共入口优先调用[形状 JIT](../../../../flashinfer/ascendc/models/deepseek_v4_1/mega_mhc/shape_jit.py)。首次调用会编译主机桥接模块并缓存各形状的内核。需要 CANN 的 `bisheng`、`ld.lld` 和支持 C++20 `<format>` 的主机编译器。可通过 `ASCEND_HOME_PATH` 和 `FLASHINFER_MHC_CXX` 指定工具链。工具链不可用时会警告并尝试 AOT。显式选择 AOT 或禁用 JIT 时，列主序或单一输出模式会触发 `ValueError`。

两条路径共用分组规则。AOT 的 439 个变体由[生成器](../../../../tools/gen_mega_mhc_deep_gemm_variants.cpp)生成，28、32、36 核分别使用 130、145、164 个变体。主机根据核数、H 和 T 选择 0～438 的 tiling key。

H=5120 保留按 L1 系数缓冲级数和 M 块是否完整划分的 95 个变体。28 核另保留 10 个完整块变体。其中 8 个覆盖 H=3072、T≤96 的完整 M16 块，H=2048、T 为 128 或 256 的完整 M32 块，以及 H 为 2048 或 7168、T 为 160、192 或 224 的 4×7 完整块。其余两个变体均为单波 M32 完整块。H=3072、T=128 时使用 7×4 分组（key 437），H=6144、T 为 192 或 224 时使用 4×7 分组（key 438）。

32 核另保留 8 个短完整块变体。M16 使用三级 L1 系数缓冲，覆盖 H=2560、T 为 176 或 192，以及 H 为 2048、6144 或 7168、T 为 160、176 或 192 的形状。M32 使用两级 L1 系数缓冲，覆盖 H 为 3072、4096、6144 或 7168、T 为 224 或 256 的形状。

32 核在 H=2048、161≤T≤191 且 T≠176 时，使用单独的 M16 尾块变体（key 436），按三级 L1 系数缓冲编译。

32 核在 H 为 4096、6144 或 7168、257≤T≤895 且 T 不是 32 的倍数时，使用 17 个独立的尾块变体（key 414～430）。这些变体按实际 L1 系数级数和 L2 缓存策略区分，最后一个不完整的 Norm/Quant 任务按块处理。

36 核在 H≠5120、T≤384 时，为所有完整 M16 和 M32 块保留 51 个静态变体，覆盖 155 个 (T, H) 组合。其余变体在运行时计算实际级数并判断尾块，编译时按同一 key 可能用到的最大级数检查 L1 容量。构建沿用框架每条 CMake 命令 600 秒的超时设置。

| Cube 核数 | 分组和处理策略 |
| --- | --- |
| 28 | T≤96 为 14×2，T=129～224 为 4×7，其余为 7×4。4×7 一波可处理 224 行 |
| 32 | T≤96 为 16×2。通常为 8×4。当 H 不是 1024 的倍数且 T 在 768～2304 时，若估计主循环步数至少减少 7%，改用 4×8 |
| 36 | 4×9。H=5120 且主块为 32 行时，第二波双缓冲预取投影，第三至第五波可预取完整的 FP8 量化块。T=640～768 时 JIT 还为第三波启用投影双缓冲 |

使用相同 CANN 工具链构建原三核合并包和当前包后，可运行 `python tools/check_mega_mhc_aot_layout.py <原合并包> <原合并包的生成头文件> <当前包>`。原包的 `mega_mhc_deep_gemm_variants.h` 包含 1019 个变体，编译范围为 0～1023。工具按完整模板参数匹配 182 个静态变体，检查 AIC 和 AIV 代码。追加的入口允许末尾对齐填充长度变化，其余静态入口同时检查填充字节，并报告入口偏移变化。共享变体的精度和性能需在对应设备上单独验证。

## 数值验证

[独立 CPU 参考](../../../../flashinfer/operators/models/deepseek_v4_1/mega_mhc/cases.py)使用 FP64 计算，在新残差和混合结果处模拟 BF16 舍入。[算子测试](../../../../tests/operators/models/deepseek_v4_1/test_mega_mhc.py)对前五项应用以下容差。

| 输出 | atol | rtol |
| --- | --- | --- |
| `new_residual` | 0.02 | 0.01 |
| `new_post_mix` | 0.02 | 0.01 |
| `new_comb_res_mix` | 0.02 | 0.01 |
| `y` | 0.02 | 0.01 |
| `new_previous_mix` | 0.02 | 0.01 |

- 将设备的 BF16 `y` 重新量化，要求 FP8 和 scale 与设备输出逐字节一致。与 CPU 参考比较时，FP8 的误差平方和除以参考平方和须小于 `1e-4`，scale 按两个独立的 UE8M0 字节比较，每个指数的绝对差不超过 1。
- 主机测试核对公开命名空间、注册、Ascend950 的三种核数签名、Ascend910B/C 拒绝分派以及 NZ 输入和输出拒绝分派。模拟硬件签名仅检查路由。
- 设备测试核对 JIT 与 AOT 七项输出、非默认流的上游输入和下游消费、FP8 和 BF16 开关、静态与动态 `torch.compile`。图测试在 H=5120、T=96 和 192、行主序双输出下运行，T=192 还会原地更新 `x`，清空七个捕获输出后再次回放，逐字节对比 eager。

Post 使用上游 Cube MAD 和 BF16 写回。FP32 累加结果恰好落在两个 BF16 数的中点时，设备舍入方向可能与 CPU FP64 参考不同。例如 T=1420、H=5120 的一组固定输入在 `y[518, 2863]` 得到 -9.5，FP64 参考为 -9.625，绝对误差 0.125 超过原容差 0.11625。此行为与 DeepGEMM-Ascend `fd5d22d` 一致。

在仓库根目录执行以下命令。环境准备和已有 AOT 包的用法见[测试说明](../../../../tests/README.md#怎么跑)，验收规则见[测试与支持声明](../../../development/testing.md)。

```bash
python -m pytest -v -rs tests/operators/models/deepseek_v4_1/test_mega_mhc.py tests/test_model_namespace.py
```
