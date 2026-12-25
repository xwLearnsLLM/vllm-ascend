# mega_mhc

MegaMHC 在一次调用中更新四路残差和下一层的混合系数，并输出归一化后的 BF16 激活及其 MXFP8、MXFP4 量化结果。

**支持模型：**
- DeepseekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

## 接口

```python
from flashinfer.deepseek_v4_1 import mega_mhc

new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_fp8, y_sf = mega_mhc(
    x,
    residual,
    previous_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    rmsnorm_weight,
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
    y_fp4=False,
    y_fp4_sf_layout="row",
    out=None,
    backend=None,
    kernel_id=None,
)
```

默认返回七个张量。设置 `y_fp4=True` 后，返回值末尾追加 `y_fp4` 和 `y_fp4_sf`，共九个张量。

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。省略 token 下标。用 $\mathrm{rms}(v,\epsilon)=v/\sqrt{\mathrm{mean}(v^2)+\epsilon}$ 表示不带权重的 RMSNorm。

**残差更新。** 令 $p$ 为 `post_mix`，$C$ 为 `comb_res_mix`，$a$ 为 `residual`：

$$
r_{i,d}=b\left(p_i x_d+\sum_{j=0}^{R-1} C_{j,i}a_{j,d}\right).
$$

**混合系数更新。** 展平 $r$ 得到 $FLAT$ 维向量，用 `fn` 投影到 $MF$ 维，分别对第 $0\dots R-1$、$R\dots 2R-1$、$2R\dots MF-1$ 维应用 `mix_scales` 的三个值，随后加上 `mix_bases`。记按组广播的缩放向量为 $s$、偏置为 $\beta$：

$$
z=\left(\mathrm{rms}(\mathrm{flatten}(r),\mathrm{hc\_norm\_eps})\,\mathrm{fn}^{\mathsf T}\right)\odot s+\beta.
$$

`new_previous_mix` 为 $\sigma(z_{0:R})+\mathrm{hc\_pre\_eps}$，`new_post_mix` 为 $\sigma(z_{R:2R})\cdot\mathrm{hc\_post\_scale}$。将最后 $R^2$ 维排成 $R\times R$ 矩阵，逐行 softmax 后加 `sinkhorn_eps`，先做一次列归一化，再交替做行、列归一化共 `sinkhorn_iters - 1` 轮；每次归一化的分母加 `sinkhorn_eps`，得到 `new_comb_res_mix`。

**归一化输出。** 使用输入 `previous_mix` 的系数 $q_i$ 混合新残差，`new_previous_mix` 留给下一层。设 $w$ 为 `rmsnorm_weight`：

$$
u=b\left(\sum_{i=0}^{R-1}q_i r_i\right),\qquad
y=b\left(\mathrm{rms}(u,\mathrm{rmsnorm\_eps})\odot w\cdot\mathrm{rmsnorm\_scale}\right).
$$

**FP8 量化输出。** 按行每 $MX$ 个 BF16 元素组成一组 $v$。令
$e=\lceil\log_2(\max(10^{-4},\max |v|)/F8)\rceil$，量化结果为
$\mathrm{E4M3FN}(v/2^e)$。`y_sf` 按顺序保存带偏置的指数 $e+E8B$，每两个相邻的 UE8M0 字节打包为一个 int16。

**FP4 量化输出。** 对同一组 BF16 元素 $v$，令 $s=\max |v|/7.25$。当 $s$ 为正的正规数时，缩放指数和量化值为

$$
e_4=\lceil\log_2 s\rceil,\qquad q_4=\mathrm{E2M1}_{\mathrm{RNE}}\left(b(v\cdot 2^{-e_4})\right).
$$

`y_fp4_sf` 保存指数 $e_4+E8B$。全零组及 $s$ 为非正规数的组使用指数编码 0。量化按最近值舍入，遇到中点取偶数。`y_fp4` 的每个字节保存相邻两列的 E2M1 编码，偶数列占低四位，奇数列占高四位。

**伪代码如下。**

```text
def mega_mhc(x, residual, previous_mix, post_mix, comb_res_mix,
             fn, mix_scales, mix_bases, rmsnorm_weight, *,
             sinkhorn_iters=20, rmsnorm_eps=7e-6, hc_norm_eps=2e-5,
             hc_pre_eps=3e-4, hc_post_scale=1.25, sinkhorn_eps=2e-6,
             rmsnorm_scale=1.0, y_sf_layout="row", y_bf16=True, y_fp8=True,
             y_fp4=False, y_fp4_sf_layout="row", out=None, backend=None, kernel_id=None):
    new_residual = b(post_mix * x + sum(comb_res_mix * residual, dim=j))
    z = (rms(flatten(new_residual), hc_norm_eps) @ fn.T) * mix_scales + mix_bases
    new_previous_mix = sigmoid(z[:R]) + hc_pre_eps
    new_post_mix = sigmoid(z[R:2 * R]) * hc_post_scale
    new_comb_res_mix = sinkhorn(softmax(z[2 * R:MF].reshape(R, R)) + sinkhorn_eps,
                                iters=sinkhorn_iters, eps=sinkhorn_eps)
    u = b(sum(previous_mix * new_residual, dim=1))
    y = b(rms(u, rmsnorm_eps) * rmsnorm_weight * rmsnorm_scale)
    # y_out、fp8_out 和 sf_out 表示对应的输出缓冲区。关闭写回时仍保留返回位置。
    if y_bf16:
        y_out[:] = y
    if y_fp8:
        fp8_out[:], sf_out[:] = mxfp8_quant(y, layout=y_sf_layout)
    outputs = (new_residual, new_post_mix, new_comb_res_mix, y_out, new_previous_mix, fp8_out, sf_out)
    if y_fp4:
        fp4_out, sf4_out = mxfp4_quant(y, layout=y_fp4_sf_layout, dst_type_max=7.25)
        outputs += (fp4_out, sf4_out)
    return outputs
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token 数 | `1 ≤ T ≤ 8192` |
| `H` | 隐藏维度 | `2048 ≤ H ≤ 7168`，且为 `512` 的倍数 |
| `R` | 残差路数 | 常量 `4` |
| `FLAT` | 展平残差的宽度 `R*H` | `8192～28672`，为 `R*512` 的倍数 |
| `MF` | 投影输出宽度 | `R + R + R² = 24` |
| `MX` | 共享一个量化指数的元素数 | 常量 `32` |
| `NSCALE` | `mix_scales` 长度 | 常量 `3` |
| `P` | 列主序 scale 的列间距 | `R * ceil(T / R)` |
| `F8` | E4M3FN 最大有限值 | 常量 `448` |
| `E8B` | E8M0 指数偏置 | 常量 `127` |

## 参数说明

### 输入

九个输入均为必选张量。

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, H]` | bfloat16 | ND | 本层输入 |
| `residual` | `[T, R, H]` | bfloat16 | ND | 四路残差 |
| `previous_mix` | `[T, R]` | float32 | ND | 当前用于混合残差的系数 |
| `post_mix` | `[T, R, 1]` | float32 | ND | 本层输入进入各路新残差的系数 |
| `comb_res_mix` | `[T, R, R]` | float32 | ND | 当前组合系数，`[t, j, i]` 是第 `j` 路残差进入第 `i` 路新残差的系数 |
| `fn` | `[MF, FLAT]` | float32 | ND | 投影矩阵 |
| `mix_scales` | `[NSCALE]` | float32 | ND | 投影结果的分组缩放 |
| `mix_bases` | `[MF]` | float32 | ND | 投影结果的平移 |
| `rmsnorm_weight` | `[H]` | bfloat16 | ND | 最后一次 RMSNorm 的权重 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `new_residual` | `[T, R, H]` | bfloat16 | ND | 新残差 |
| `new_post_mix` | `[T, R, 1]` | float32 | ND | 下一步的输入混合系数 |
| `new_comb_res_mix` | `[T, R, R]` | float32 | ND | 下一步的组合系数 |
| `y` | `[T, H]` | bfloat16 | ND | 归一化后的输出；`y_bf16=False` 时不写入最终结果 |
| `new_previous_mix` | `[T, R]` | float32 | ND | 下一步的残差混合系数 |
| `y_fp8` | `[T, H]` | float8_e4m3fn | ND | `y` 的 FP8 量化；`y_fp8=False` 时不写入 |
| `y_sf` | `[T, H/(2*MX)]` | int16 | ND | `y_fp8` 的缩放因子，两组指数打包为一个字；`y_fp8=False` 时不写入 |
| `y_fp4` | `[T, H/2]` | int8 | ND | 开启 FP4 时追加。每字节两个 E2M1，偶数列在低四位 |
| `y_fp4_sf` | `[T, H/64]` | int16 | ND | 开启 FP4 时追加。每字打包两个相邻 UE8M0 指数 |

`y_sf[t, c]` 保存第 `t` 行第 `2*MX*c` 至 `2*MX*c+2*MX-1` 个元素的两组指数。`y_sf_layout="col"` 时底层连续存储形状为 `[P, H/(2*MX)]`，返回形如 `[T, H/(2*MX)]`、步长为 `(1, P)` 的跨步视图；每列末尾的填充不写入。例如 `T=193`、`H=5120` 时，列主序输出底层需要 `[196, 80]` 的连续存储，返回视图为 `[193, 80]`、步长 `(1, 196)`。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `sinkhorn_iters` | int64 | `20` | 整数且 `≥ 1` |
| `rmsnorm_eps` | float64 | `7e-6` | `> 0` |
| `hc_norm_eps` | float64 | `2e-5` | `> 0` |
| `hc_pre_eps` | float64 | `3e-4` | `> 0` |
| `hc_post_scale` | float64 | `1.25` | 有限数 |
| `sinkhorn_eps` | float64 | `2e-6` | `> 0` |
| `rmsnorm_scale` | float64 | `1.0` | 有限数 |
| `y_sf_layout` | str | `"row"` | 控制 FP8 缩放因子 `y_sf` 的存储布局，可选 `"row"`（行主序）或 `"col"`（列主序） |
| `y_bf16` | bool | `True` | 只能为 `True` 或 `False` |
| `y_fp8` | bool | `True` | 只能为 `True` 或 `False` |
| `y_fp4` | bool | `False` | 开启后在原七项之后返回打包数据及其缩放因子 |
| `y_fp4_sf_layout` | str | `"row"` | 控制 FP4 缩放因子 `y_fp4_sf` 的存储布局，可选 `"row"`（行主序）或 `"col"`（列主序） |
| `out` | tuple[Tensor] / None | `None` | 可按返回顺序提供七个（开启 FP4 时九个）连续 ND 缓冲区，形状、类型、设备须匹配，缓冲区不得重叠 |
| `backend` | str | `None` | 指定执行后端 |
| `kernel_id` | str | `None` | 指定具体实现 ID |

## 约束说明

- 所有输入和调用方提供的输出缓冲区必须在同一块 NPU 上，使用连续 ND 格式；NZ 不支持。返回的列主序 scale 视图可以不连续。
- `T` 必须在 `[1, 8192]`，`H` 必须为 `512` 的倍数且满足 `2048 ≤ H ≤ 7168`。
- 九个输入张量的形状、数据类型必须与参数表一致，且均为必选张量。
- `y_sf_layout` 仅控制 FP8 缩放因子 `y_sf` 的存储布局，不改变量化数据 `y_fp8` 的布局。默认值 `"row"` 表示行主序，`"col"` 表示列主序。七输出 AOT 入口仅支持 `"row"`。
- 开启 FP4 时，`y_fp4_sf_layout` 独立控制 FP4 缩放因子 `y_fp4_sf` 的存储布局，可与 `y_sf_layout` 分别设置。
- `y_bf16` 与 `y_fp8` 必须为 bool，未开启 FP4 时不能同时为 `False`。
- `sinkhorn_iters` 必须为整数且 `≥ 1`；`rmsnorm_eps`、`hc_norm_eps`、`hc_pre_eps`、`sinkhorn_eps` 必须为正数；`hc_post_scale` 与 `rmsnorm_scale` 必须为有限数。
- `out` 提供时须包含七个（开启 FP4 时九个）与输出表顺序一致的张量；`y_bf16=False` 时 `y` 仍用作归一化前的中间缓冲区，`y_fp8=False` 时 `y_fp8` 与 `y_sf` 不写入。

## MXFP4 输出

开启 `y_fp4=True` 后返回九元组。三个输出开关中至少一个为真。量化输入为归一化后的 BF16 值，每行按 32 个元素分组，采用 `scale_alg=2`、`dst_type_max=7.25` 和就近舍入到偶数。非零常规分组将最大绝对值除以 7.25 后向上取整为二的整数次幂。全零分组指数为 0。列主序缩放因子的存储形状和返回步长与 `y_sf` 相同。

默认按形状 JIT。指定 backend="ascendc"、指定该算子的 kernel_id 或禁用 JIT 时，FP4 走随包发布的独立预编译内核。七输出 ACLNN 入口保持不变。FP4 的两种缩放布局由内核直接写出。请求列主序 FP8 缩放时另行转换布局。

## 图模式与非默认流

默认形状 JIT 和启用 `y_fp4=True` 的 AOT 直调入口可以在预热后捕获 NPUGraph。七输出 AOT 的 ACLNN 入口不支持捕获。各路径使用当前 NPU 流，跨流更新输入或消费输出时需要显式同步。

在图外按相同设备、形状、输出开关、布局和属性执行一次 eager 调用。AOT 直调入口在捕获期间不会加载新内核，若计划未预热或已被缓存淘汰，需要在图外重新预热。下例中的 `args` 为同一设备上的九个输入，`next_x` 与 `args[0]` 形状和类型相同。

```python
import torch
import torch_npu
from flashinfer.deepseek_v4_1 import mega_mhc

options = dict(backend="ascendc", y_fp4=True, y_fp4_sf_layout="row")
mega_mhc(*args, **options)
torch.npu.synchronize()
graph = torch.npu.NPUGraph()
stream = torch.npu.Stream()
with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
    outputs = mega_mhc(*args, **options)

args[0].copy_(next_x)
torch.npu.synchronize()
graph.replay()
torch.npu.synchronize()
y_fp4, y_fp4_sf = outputs[7:9]
```

回放沿用捕获时的张量地址。用原地写入更新输入，并保持输入、输出和图对象存活。若需要保留多次回放的结果，在下一次回放前复制输出。更换设备、张量地址、形状或属性时需要重新捕获。
