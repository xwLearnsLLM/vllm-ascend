# mega_mhc

MegaMHC 在一次调用中更新四路残差和下一层的混合系数，并输出归一化后的 BF16 激活及其 MXFP8 量化结果。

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
)
```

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

**伪代码如下：**

```text
def mega_mhc(x, residual, previous_mix, post_mix, comb_res_mix,
             fn, mix_scales, mix_bases, rmsnorm_weight, *,
             sinkhorn_iters=20, rmsnorm_eps=7e-6, hc_norm_eps=2e-5,
             hc_pre_eps=3e-4, hc_post_scale=1.25, sinkhorn_eps=2e-6,
             rmsnorm_scale=1.0, y_sf_layout="row", y_bf16=True, y_fp8=True,
             out=None, backend=None, kernel_id=None):
    new_residual = b(post_mix * x + sum(comb_res_mix * residual, dim=j))
    z = (rms(flatten(new_residual), hc_norm_eps) @ fn.T) * mix_scales + mix_bases
    new_previous_mix = sigmoid(z[:R]) + hc_pre_eps
    new_post_mix = sigmoid(z[R:2 * R]) * hc_post_scale
    new_comb_res_mix = sinkhorn(softmax(z[2 * R:MF].reshape(R, R)) + sinkhorn_eps,
                                iters=sinkhorn_iters, eps=sinkhorn_eps)
    u = b(sum(previous_mix * new_residual, dim=1))
    y = b(rms(u, rmsnorm_eps) * rmsnorm_weight * rmsnorm_scale)
    y_fp8, y_sf = mxfp8_quant(y, layout=y_sf_layout)
    return new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_fp8, y_sf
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
| `y_sf_layout` | str | `"row"` | `"row"` 或 `"col"` |
| `y_bf16` | bool | `True` | 只能为 `True` 或 `False`；不能与 `y_fp8` 同时为 `False` |
| `y_fp8` | bool | `True` | 只能为 `True` 或 `False`；不能与 `y_bf16` 同时为 `False` |
| `out` | tuple[Tensor] / None | `None` | 可按返回顺序提供七个连续 ND 缓冲区，形状、类型、设备须匹配，缓冲区不得重叠 |
| `backend` | str | `None` | 指定执行后端 |
| `kernel_id` | str | `None` | 指定具体实现 ID |

## 约束说明

- 所有输入和调用方提供的输出缓冲区必须在同一块 NPU 上，使用连续 ND 格式；NZ 不支持。返回的列主序 scale 视图可以不连续。
- `T` 必须在 `[1, 8192]`，`H` 必须为 `512` 的倍数且满足 `2048 ≤ H ≤ 7168`。
- 九个输入张量的形状、数据类型必须与参数表一致，且均为必选张量。
- `y_sf_layout` 只能为 `"row"` 或 `"col"`；`y_bf16` 与 `y_fp8` 必须为 bool 且不能同时为 `False`。
- `sinkhorn_iters` 必须为整数且 `≥ 1`；`rmsnorm_eps`、`hc_norm_eps`、`hc_pre_eps`、`sinkhorn_eps` 必须为正数；`hc_post_scale` 与 `rmsnorm_scale` 必须为有限数。
- `out` 提供时须包含七个与输出表顺序一致的张量；`y_bf16=False` 时 `y` 仍用作归一化前的中间缓冲区，`y_fp8=False` 时 `y_fp8` 与 `y_sf` 不写入。
