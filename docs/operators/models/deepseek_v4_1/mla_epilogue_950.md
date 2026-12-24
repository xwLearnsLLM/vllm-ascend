# mla_epilogue_950

DeepSeek V4.1 分组 attention 输出融合 epilogue 算子：对每个 head 的最后 64 个通道做反 RoPE，随后执行 MXFP8 动态量化与两级矩阵乘，输出 BF16 结果。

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

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。记分组数 $G=\texttt{NG}$，输入 $x$ 的形状为 $[T, H, D]$，其中 $H=HG\cdot G$，组内 $HG$ 个 head 拼接后每组宽度为 $K_1=H\cdot D$。$\operatorname{cast}_{\mathrm{bf16}}(\cdot)$ 表示舍入为 BF16；$\operatorname{dequant}_{\mathrm{e4m3}}(\cdot)$ 表示 E4M3FN 反量化；$\operatorname{dequant}_{\mathrm{mx}}(\cdot)$ 表示按每 $MX$ 个 K lane 一个 E8M0 scale 的 MXFP8 反量化。

**反 RoPE。** 对每个 token $t$、head $h$ 和 $k=0,\dots,ROPE/2-1$，取 $u=x_{t,h,D-ROPE+2k}$、$v=x_{t,h,D-ROPE+2k+1}$，以及 interleaved 布局偶数 lane 的旋转角 $c_k=\texttt{rope\_cos}[t,2k]$、$s_k=\texttt{rope\_sin}[t,2k]$：

$$
\begin{aligned}
x'_{t,h,D-ROPE+2k} &= \operatorname{cast}_{\mathrm{bf16}}\left(u c_k + v s_k\right),\\
x'_{t,h,D-ROPE+2k+1} &= \operatorname{cast}_{\mathrm{bf16}}\left(v c_k - u s_k\right).
\end{aligned}
$$

其余 $D-ROPE$ 个通道保持不变。

**MXFP8 动态量化。** 对行向量分组的每 $MX$ 个元素，记 $M=\max_j|v_j|$，$e$ 为 $M$ 的 BF16 偏置指数位（零取 0），$\beta=\max(e-8,0)$，则 E8M0 scale 与 E4M3FN 负载为：

$$
\text{scale}=2^{\beta-E8B},\qquad
q_j=\operatorname{cast}_{\mathrm{e4m3fn}}\left(\operatorname{clamp}\left(\frac{v_j}{\text{scale}},-F8,F8\right)\right).
$$

量化按 round-to-nearest-even 舍入。第一级量化作用于反 RoPE 后的激活 $x'$（每组 $g$ 的行宽为 $K_1$）；第一级矩阵乘结果先舍入为 BF16，再沿 $K_2=G\cdot N_1$ 做第二级 MXFP8 量化。

**两级矩阵乘。** 权重按每 $MX$ 个 K lane 一个 E8M0 scale 反量化：

$$
W^{(1)}_{g,n,k}=\operatorname{dequant}_{\mathrm{e4m3}}\left(\texttt{woa}_{g,n,k}\right)\cdot 2^{\texttt{descale\_woa}_{g,n,\lfloor k/MX\rfloor}-E8B},
$$

$$
W^{(2)}_{o,k}=\operatorname{dequant}_{\mathrm{e4m3}}\left(\texttt{wob}_{o,k}\right)\cdot 2^{\texttt{descale\_wob}_{o,\lfloor k/MX\rfloor}-E8B}.
$$

第一级按组计算并沿 $K_1$ 累加后舍入为 BF16：

$$
y_{t,g,n}=\operatorname{cast}_{\mathrm{bf16}}\left(\sum_{k=0}^{K_1-1} a^{\mathrm{deq}}_{t,g,k} W^{(1)}_{g,n,k}\right),
\quad n=0,\dots,N_1-1.
$$

对 $y$ 按行重新做 MXFP8 量化得到 $y^{\mathrm{deq}}$，第二级沿 $K_2$ 累加并舍入为 BF16：

$$
\texttt{out}_{t,o}=\operatorname{cast}_{\mathrm{bf16}}\left(\sum_{k=0}^{K_2-1} y^{\mathrm{deq}}_{t,k} W^{(2)}_{o,k}\right),
\quad o=0,\dots,N_2-1.
$$

**伪代码如下：**

```text
def mla_epilogue_950(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos,
                     *, out=None, backend=None, kernel_id=None):
    a = inverse_tail_rope(x, rope_sin, rope_cos)
    aq, asc = mxfp8_quant(a, group_size=MX)
    a_deq = mxfp8_dequant(aq, asc)
    w1 = dequant_mxfp8(woa, descale_woa)
    y = zeros(T, G, N1)
    for g in range(G):
        y[:, g] = b(a_deq[:, g] @ w1[g].T)
    yq, ysc = mxfp8_quant(y, group_size=MX)
    y_deq = mxfp8_dequant(yq, ysc)
    w2 = dequant_mxfp8(wob, descale_wob)
    out = b(y_deq @ w2.T)
    return out
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token/行总数 | `1 ≤ T ≤ 65536` |
| `G`（`NG`） | 分组数 | `1`、`2` 或 `8` |
| `HG` | 每组 head 数 | 常量 `8` |
| `H` | head 数 | `HG × G`，即 `8`、`16` 或 `64` |
| `D` | 每 head 维度 | 常量 `512` |
| `ROPE` | 反 RoPE 通道数 | 常量 `64` |
| `K1` | 第一级矩阵乘归约维 | `H × D = 4096` |
| `N1` | 每组第一级输出宽度 | 常量 `1024` |
| `K2` | 第二级矩阵乘归约维 | `N1 × G` |
| `N2` | 最终输出宽度 | 常量 `5120` |
| `MX` | MXFP8 分组大小 | 常量 `32` |
| `F8` | E4M3FN 最大有限值 | 常量 `448` |
| `E8B` | E8M0 指数偏置 | 常量 `127` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, H, D]` | bfloat16 | ND | 必选，分组 attention 输出 |
| `woa` | `[G, N1, K1]` 或 `[G*N1, K1]` | float8_e4m3fn | ND | 必选，第一级 MXFP8 权重，支持分组或展平布局 |
| `wob` | `[N2, K2]` | float8_e4m3fn | ND | 必选，第二级 MXFP8 权重 |
| `descale_woa` | `[G*N1, K1/MX]` | float8_e8m0fnu | ND | 必选，WoA 每 `MX` 个 K lane 一个 scale |
| `descale_wob` | `[N2, K2/MX]` | float8_e8m0fnu | ND | 必选，WoB 每 `MX` 个 K lane 一个 scale |
| `rope_sin` | `[T, ROPE]` | float32 | ND | 必选，反 RoPE sine，按 interleaved 布局 |
| `rope_cos` | `[T, ROPE]` | float32 | ND | 必选，反 RoPE cosine，按 interleaved 布局 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `out` | `[T, N2]` | bfloat16 | ND | 第二级投影结果；不传 `out` 时返回新分配输出 |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `out` | Tensor / None | `None` | 可传入与输出同形状、同 dtype、同设备的连续张量以原地写入结果 |
| `backend` | str | `None` | 选择后端；当前为 `catlass_dsl` |
| `kernel_id` | str | `None` | 指定具体实现 |

## 约束说明

- 输入、输出必须位于同一 NPU。
- 所有输入必须为连续 ND tensor；`out` 传入时也必须连续且与 `x` 同设备。
- `x` 必须为 BF16，形状 `[T, H, D]`，`H` 为 `8` 的倍数且 `G` 只能为 `1`、`2` 或 `8`，`1 ≤ T ≤ 65536`，`D=512`。
- `woa` 与 `wob` 必须为 E4M3FN，`descale_woa` 与 `descale_wob` 必须为 E8M0；`descale_woa` 元素数为 `G*N1*(K1/MX)`，`descale_wob` 元素数为 `N2*(K2/MX)`。
- `woa` 形状只能为 `[G, N1, K1]` 或 `[G*N1, K1]`；`wob` 形状必须为 `[N2, K2]`。
- `rope_sin` 与 `rope_cos` 必须为 FP32，形状均为 `[T, ROPE]`，按 interleaved 布局解释。
- `out` 不传时每次返回新分配的输出；传入时要求形状为 `[T, N2]`、dtype 为 BF16、连续且与输入同设备。
