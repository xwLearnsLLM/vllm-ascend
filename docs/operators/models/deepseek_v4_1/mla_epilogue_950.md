# mla_epilogue_950

DeepSeek V4.1 分组 attention 输出融合 epilogue 算子：对每个 head 的最后 64 个通道做反 RoPE，随后执行 MXFP8 动态量化与两级矩阵乘，输出 BF16 结果。

**支持模型：**
- DeepseekV41-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

## 接口

```python
from flashinfer.deepseek_v4_1 import mla_epilogue_950

out = mla_epilogue_950(
    x,
    woa,
    wob,
    descale_woa,
    descale_wob,
    rope_sin,
    rope_cos,
    *,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.deepseek_v4_1.mla_epilogue_950`。该算子归 DeepSeek V4.1 模型所有，只装在 `flashinfer.deepseek_v4_1` 下，不进入 `flashinfer` 顶层命名空间。`out`、`backend`、`kernel_id` 由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

## 功能说明

### 计算公式

以下公式按逻辑形状描述。记分组数 $G=\texttt{NG}$，输入 $x$ 的形状为 $[T, 8G, 512]$，组内 8 个 head 拼接后每组宽度为 $K_1=8\times512=4096$。$\operatorname{cast}_{\mathrm{bf16}}(\cdot)$ 表示舍入为 BF16；$\operatorname{dequant}_{\mathrm{e4m3}}(\cdot)$ 表示 E4M3FN 反量化；$\operatorname{dequant}_{\mathrm{mx}}(\cdot)$ 表示按每 32 个 K lane 一个 E8M0 scale 的 MXFP8 反量化。

**反 RoPE。** 对每个 token $t$、head $h$ 和 $k=0,\dots,31$，取 $a=x_{t,h,448+2k}$、$b=x_{t,h,449+2k}$，以及 interleaved 布局偶数 lane 的旋转角 $c_k=\texttt{rope\_cos}[t,2k]$、$s_k=\texttt{rope\_sin}[t,2k]$：

$$
\begin{aligned}
x'_{t,h,448+2k} &= \operatorname{cast}_{\mathrm{bf16}}\left(a c_k + b s_k\right),\\
x'_{t,h,449+2k} &= \operatorname{cast}_{\mathrm{bf16}}\left(b c_k - a s_k\right).
\end{aligned}
$$

其余 448 个通道保持不变。

**MXFP8 动态量化。** 对行向量分组的每 32 个元素，记 $M=\max_j|v_j|$，$e$ 为 $M$ 的 BF16 偏置指数位（零取 $0$），$b=\max(e-8,0)$，则 E8M0 scale 与 E4M3FN 负载为：

$$
\text{scale}=2^{b-127},\qquad
q_j=\operatorname{cast}_{\mathrm{e4m3fn}}\left(\operatorname{clamp}\left(\frac{v_j}{\text{scale}},-448,448\right)\right).
$$

量化按 round-to-nearest-even 舍入。第一级量化作用于反 RoPE 后的激活 $x'$（每组 $g$ 的行宽为 $K_1=4096$）；第一级矩阵乘结果先舍入为 BF16，再沿 $K_2=1024G$ 做第二级 MXFP8 量化。

**两级矩阵乘。** 权重按每 32 个 K lane 一个 E8M0 scale 反量化：

$$
W^{(1)}_{g,n,k}=\operatorname{dequant}_{\mathrm{e4m3}}\left(\texttt{woa}_{g,n,k}\right)\cdot 2^{\texttt{descale\_woa}_{g,n,\lfloor k/32\rfloor}-127},
\quad
W^{(2)}_{o,k}=\operatorname{dequant}_{\mathrm{e4m3}}\left(\texttt{wob}_{o,k}\right)\cdot 2^{\texttt{descale\_wob}_{o,\lfloor k/32\rfloor}-127}.
$$

第一级按组计算并在 FP32 中沿 $K_1$ 累加后舍入为 BF16：

$$
y_{t,g,n}=\operatorname{cast}_{\mathrm{bf16}}\left(\sum_{k=0}^{K_1-1} a^{\mathrm{deq}}_{t,g,k} W^{(1)}_{g,n,k}\right),
\quad n=0,\dots,1023.
$$

对 $y$ 按行重新做 MXFP8 量化得到 $y^{\mathrm{deq}}$，第二级在 FP32 中沿 $K_2$ 累加并舍入为 BF16：

$$
\texttt{out}_{t,o}=\operatorname{cast}_{\mathrm{bf16}}\left(\sum_{k=0}^{K_2-1} y^{\mathrm{deq}}_{t,k} W^{(2)}_{o,k}\right),
\quad o=0,\dots,5119.
$$

**伪代码如下：**

```text
def mla_epilogue_950(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
                 *, out=None, backend=None, kernel_id=None):
    # x: [T, 8G, 512] BF16
    a = inverse_tail_rope(x, rope_sin, rope_cos)          # BF16 [T, 8G, 512]
    a_grp = a.reshape(T, G, 4096)
    aq, asc = mxfp8_quant(a_grp, group_size=32)
    a_deq = mxfp8_dequant(aq, asc)                        # [T, G, 4096]
    w1 = dequant_mxfp8(woa, descale_woa)                  # [G, 1024, 4096]
    y = zeros(T, G, 1024)
    for g in range(G):
        y[:, g] = cast_bf16(a_deq[:, g] @ w1[g].T)         # FP32 accumulate
    yq, ysc = mxfp8_quant(y.reshape(T, 1024 * G), group_size=32)
    y_deq = mxfp8_dequant(yq, ysc)                        # [T, 1024 * G]
    w2 = dequant_mxfp8(wob, descale_wob)                  # [5120, 1024 * G]
    out_t = cast_bf16(y_deq @ w2.T)                       # [T, 5120]
    return out_t
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token/行总数 | `1 ≤ T ≤ 65536` |
| `G`（`NG`） | 分组数 | `1`、`2` 或 `8` |
| `H` | head 数 | `8 × G`，即 `8`、`16` 或 `64` |
| `D` | 每 head 维度 | 常量 `512` |
| `ROPE` | 反 RoPE 通道数 | 常量 `64` |
| `K1` | 第一级矩阵乘归约维 | 常量 `4096` |
| `N1` | 每组第一级输出宽度 | 常量 `1024` |
| `K2` | 第二级矩阵乘归约维 | `1024 × G` |
| `N2` | 最终输出宽度 | 常量 `5120` |
| `MX` | MXFP8 分组大小 | 常量 `32` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 8G, 512]` | bfloat16 | ND | 必选，分组 attention 输出 |
| `woa` | `[G, 1024, 4096]` 或 `[G*1024, 4096]` | float8_e4m3fn | ND | 必选，第一级 MXFP8 权重，支持分组或展平布局 |
| `wob` | `[5120, G*1024]` | float8_e4m3fn | ND | 必选，第二级 MXFP8 权重 |
| `descale_woa` | `[G*1024, 128]` | float8_e8m0fnu | ND | 必选，WoA 每 32 个 K lane 一个 scale |
| `descale_wob` | `[5120, G*32]` | float8_e8m0fnu | ND | 必选，WoB 每 32 个 K lane 一个 scale |
| `rope_sin` | `[T, 64]` | float32 | ND | 必选，反 RoPE sine，按 interleaved 布局 |
| `rope_cos` | `[T, 64]` | float32 | ND | 必选，反 RoPE cosine，按 interleaved 布局 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `out` | `[T, 5120]` | bfloat16 | ND | 第二级投影结果；不传 `out` 时返回新分配输出 |

### 属性

本算子没有自定义属性。`out`、`backend`、`kernel_id` 为框架统一注入参数：`out` 可传入与输出同形状、同 dtype、同设备的连续张量以原地写入结果；`backend` 用于选择后端；`kernel_id` 用于指定具体实现。

## 公共约束与边界

- 输入、输出必须位于同一 NPU。
- 所有输入必须为连续 ND tensor；`out` 传入时也必须连续且与 `x` 同设备。
- `x` 必须为 BF16，形状 `[T, 8G, 512]`，`G` 只能为 `1`、`2` 或 `8`，`1 ≤ T ≤ 65536`，最后一维必须为 `512`。
- `woa` 与 `wob` 必须为 E4M3FN，`descale_woa` 与 `descale_wob` 必须为 E8M0；`descale_woa` 元素数为 `G*1024*128`，`descale_wob` 元素数为 `5120*G*32`。
- `woa` 形状只能为 `[G, 1024, 4096]` 或 `[G*1024, 4096]`；`wob` 形状必须为 `[5120, G*1024]`。
- `rope_sin` 与 `rope_cos` 必须为 FP32，形状均为 `[T, 64]`，按 interleaved 布局解释。
- `out` 不传时每次返回新分配的输出；传入时要求形状为 `[T, 5120]`、dtype 为 BF16、连续且与输入同设备。
- 后端仅支持 `catlass_dsl`，目标 SoC 为 `Ascend950`；依赖可选包 `ascend-catlass==2.3.0`，且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。
- 实现声明为 `CAPTURE_SAFE`，支持 `torch.npu.graph` 捕获与回放；图模式与 eager 使用同一个调用入口，不需要额外的 prepare 步骤，建议在 capture 前先执行一次 eager 调用以填充编译 artifact 缓存。
