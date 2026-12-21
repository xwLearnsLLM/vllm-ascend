# torch.ops.flashinfer.mixed_quant_group_matmul_activation_quant_down

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：面向MoE FFN的专家前馈网络场景，在一次算子调用中融合Gate/Up GroupedMatmul、W2输出随路缩放、门控激活、MXFP8动态量化和Down GroupedMatmul，输出BF16结果。每个专家可独立选择W2A8或W4A8权重路径，适用于已经完成专家路由、且同一专家的token在输入中连续存放的计算场景。

- 计算公式：

  公式中的符号含义如下。

  | 符号 | 含义 |
  | --- | --- |
  | $E$ | 专家数量 |
  | $M_e$ | 专家 $e$ 对应的token数量 |
  | $M$ | 输入token总数，$M=\sum_{e=0}^{E-1}M_e$ |
  | $K$ | Gate/Up Matmul的归约维度 |
  | $N$ | Gate和Up的总输出宽度 |
  | $H$ | 门控激活输出宽度及Down Matmul的归约维度，$H=N/2$ |
  | $D$ | Down Matmul的输出宽度 |
  | $X_e$ | 专家 $e$ 的输入激活，逻辑shape为 $[M_e,K]$ |
  | $s_e^X$ | 专家 $e$ 的输入激活scale，沿 $K$ 方向每32个元素广播一次 |
  | $Z_e$ | 专家 $e$ 的Gate/Up结果，逻辑shape为 $[M_e,N]$ |
  | $S_e$ | 专家 $e$ 的门控激活结果，逻辑shape为 $[M_e,H]$ |
  | $Q_e$、$s_e^Q$ | $S_e$动态量化得到的内部E4M3FN数据及E8M0 scale |
  | $Y_e$ | 专家 $e$ 的最终输出，逻辑shape为 $[M_e,D]$ |

  1. **专家分组**

     `group_list` 保存各专家的 token 数量。根据前缀和确定专家 $e$ 的连续输入区间。

     $$\operatorname{rowBegin}(e)=\sum_{i=0}^{e-1}\text{group\_list}[i]$$

     $$M_e=\text{group\_list}[e]$$

     $$X_e=x[\operatorname{rowBegin}(e):\operatorname{rowBegin}(e)+M_e,:]$$

  2. **Gate/Up GroupedMatmul**

     W2 和 W4 路径使用相同的 MXFP8 输入反量化方式。先将 E4M3FN 值与对应的 K32 E8M0 scale 相乘。

     $$\widetilde{X}_e[m,k]=X_e[m,k]\cdot s_e^X[m,k]$$

     根据 `is_gate_up_weight_w4` 中专家 $e$ 对应的位选择计算路径。

     - **W2 路径（位值为 0）**。每两个 2-bit 权重编码通过所属的 N32×K32 pair LUT 查表，得到两个 E4M3FN 值。完成 FP32 累加后，逐输出通道应用 W2 随路 scale 并转为 BF16。

       $$R_e^{GU}[m,n]=\sum_{k=0}^{K-1}\widetilde{X}_e[m,k]\cdot\operatorname{DecodeW2Lut}(\text{gate\_up\_weight},\text{gate\_up\_weight\_table},e,n,k)$$

       $$Z_e[m,n]=\operatorname{BF16}\!\left(R_e^{GU}[m,n]\cdot s_{e}^{GU,W2}[n]\right)$$

     - **W4 路径（位值为 1）**。先将权重编码按 E2M1 精确解码，再与 `gate_up_weight_scale` 中对应输出通道、对应 K32 组的 E8M0 scale 相乘。记解码后的权重 scale 为 $s_e^{W,GU}[n,g]$。

       $$\widetilde{W}_e^{GU}[n,k]=\operatorname{DecodeE2M1}(\text{gate\_up\_weight},e,n,k)\cdot s_e^{W,GU}[n,\lfloor k/32\rfloor]$$

       $$Z_e[m,n]=\operatorname{BF16}\!\left(\sum_{k=0}^{K-1}\widetilde{X}_e[m,k]\cdot\widetilde{W}_e^{GU}[n,k]\right)$$

       该 W4 专家的 scale 在权重反量化时生效。

  3. **门控激活**

     $Z_e$ 的逻辑列顺序固定为 `[Gate,Up]`，沿最后一维分成两半。

     $$x_{\mathrm{glu}}=Z_e[:,0:H],\qquad x_{\mathrm{linear}}=Z_e[:,H:N]$$

     根据 `activation_type` 选择激活公式。`sigmoid`、`tanh` 和乘法使用 FP32 中间计算。

     - `swiglu`，标准SwiGLU：

       $$S_e=\left(x_{\mathrm{glu}}\cdot\operatorname{sigmoid}(x_{\mathrm{glu}})\right)\odot x_{\mathrm{linear}}$$

     - `swiglu_clamped`，DeepSeek-V4限幅SwiGLU：

       $$\widehat{x}_{\mathrm{glu}}=\min(x_{\mathrm{glu}},10.0)$$

       $$\widehat{x}_{\mathrm{linear}}=\operatorname{clamp}(x_{\mathrm{linear}},-10.0,10.0)$$

       $$S_e=\left(\widehat{x}_{\mathrm{glu}}\cdot\operatorname{sigmoid}(\widehat{x}_{\mathrm{glu}})\right)\odot\widehat{x}_{\mathrm{linear}}$$

     - `situ_glu`，Kimi SiTU-GLU：

       $$\operatorname{SiTU}(x_{\mathrm{glu}})=4.0\cdot\operatorname{tanh}\!\left(\frac{x_{\mathrm{glu}}}{4.0}\right)\cdot\operatorname{sigmoid}(x_{\mathrm{glu}})$$

       $$\operatorname{LinearTanh}(x_{\mathrm{linear}})=25.0\cdot\operatorname{tanh}\!\left(\frac{x_{\mathrm{linear}}}{25.0}\right)$$

       $$S_e=\operatorname{SiTU}(x_{\mathrm{glu}})\odot\operatorname{LinearTanh}(x_{\mathrm{linear}})$$

  4. **MXFP8 动态量化**

     将 $S_e$ 按最近偶数舍入转为 BF16，再沿 $H$ 方向每 32 个元素组成一个 MX 量化组。量化固定采用 cuBLAS 方式，不提供算法选择参数。缩放乘法使用 FP32 中间计算，结果经 BF16 RNE 舍入后再转为 FP8。固定某一 token 行并省略行索引，设第 $g$ 个量化组中的 BF16 元素为 $V_{e,g,j}$，其中 $0\le j<32$。

     $$a_{e,g}=\max_{0\le j<32}\left|V_{e,g,j}\right|$$

     对有限非零的 $a_{e,g}$：

     $$r_{e,g}=\frac{a_{e,g}}{448},\qquad \eta_{e,g}=\max\left(-126,\left\lceil\log_2 r_{e,g}\right\rceil\right),\qquad s_{e,g}^{Q}=2^{\eta_{e,g}}$$

     $$Q_{e,g,j}=\operatorname{cast}_{\mathrm{E4M3FN},\mathrm{RNE},\mathrm{SAT}}\!\left(\operatorname{BF16}\!\left(V_{e,g,j}\cdot\operatorname{BF16}\!\left(\frac{1}{s_{e,g}^{Q}}\right)\right)\right)$$

     $s_{e,g}^{Q}$以带偏置的E8M0编码保存；每64个元素连续保存两个K32 scale。全零组使用单位scale，数值为$2^0=1$，对应E8M0编码`127`，量化结果为0。$Q_e$和$s_e^Q$均为workspace中的内部中间结果，不是接口输出。

  5. **Down GroupedMatmul**

     根据 `is_down_weight_w4` 中专家 $e$ 对应的位选择计算路径。下式中 $s_e^Q[m,g]$ 表示内部 E8M0 编码解码后的实际 scale。

     - **W2 路径（位值为 0）**。W2 权重同样通过 N32×K32 pair LUT 解码。完成 FP32 累加后，逐输出通道应用 W2 随路 scale 并转为 BF16。

       $$R_e^{D}[m,d]=\sum_{h=0}^{H-1}\operatorname{DecodeE4M3FN}(Q_e[m,h])\cdot s_e^Q[m,\lfloor h/32\rfloor]\cdot\operatorname{DecodeW2Lut}(\text{down\_weight},\text{down\_weight\_table},e,d,h)$$

       $$Y_e[m,d]=\operatorname{BF16}\!\left(R_e^{D}[m,d]\cdot s_{e}^{D,W2}[d]\right)$$

     - **W4 路径（位值为 1）**。将 E2M1 权重解码后与 `down_weight_scale` 中对应的 K32 E8M0 scale 相乘，完成权重反量化。记解码后的权重 scale 为 $s_e^{W,D}[d,g]$。

       $$\widetilde{W}_e^{D}[d,h]=\operatorname{DecodeE2M1}(\text{down\_weight},e,d,h)\cdot s_e^{W,D}[d,\lfloor h/32\rfloor]$$

       $$Y_e[m,d]=\operatorname{BF16}\!\left(\sum_{h=0}^{H-1}\left(\operatorname{DecodeE4M3FN}(Q_e[m,h])\cdot s_e^Q[m,\lfloor h/32\rfloor]\right)\cdot\widetilde{W}_e^{D}[d,h]\right)$$

       该 W4 专家的 scale 在权重反量化时生效。

     将各专家的 $Y_e$ 按专家编号顺序拼接，得到最终输出 `y`。

## 函数原型

```text
flashinfer.gemm.mixed_quant_group_matmul_activation_quant_down(
    x,
    gate_up_weight,
    gate_up_weight_scale,
    down_weight,
    down_weight_scale,
    x_scale,
    group_list,
    is_gate_up_weight_w4,
    is_down_weight_w4,
    *,
    gate_up_weight_table=None,
    down_weight_table=None,
    activation_type="swiglu",
    group_list_type=1,
    out=None,
    backend=None,
    kernel_id=None,
)
```

前九个必选输入可按位置传入。`*` 后的参数在传入时须写出参数名。`out`、`backend` 和 `kernel_id` 由 FlashInfer 框架提供，详见[公共入口约定](../README.md#公共入口约定)。

## 参数说明

下表按 Python 接口的签名顺序列出参数，Tensor 的 dtype 均属于 `torch`。其中 `M` 为总 token 数，`E` 为专家数，`K` 为输入宽度，`N` 为 Gate 和 Up 合计输出宽度，`H=N/2` 为激活后的宽度，`D` 为 Down 输出宽度。

形状中以 `_bytes` 结尾的名称表示对应权重或码表的总字节数。由于这些 Tensor 的数据类型为 `uint8`，字节数也就是一维 Tensor 的元素个数。

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） |
| --- | --- | --- | --- | --- | --- | --- |
| `x` | 输入（必选） | MXFP8 输入激活。 | 各专家的 token 按专家编号连续存放，分段长度由 `group_list` 指定。 | `float8_e4m3fn` | ND | 2维, `[M,K]` |
| `gate_up_weight` | 输入（必选） | Gate/Up 的预打包 zN 权重。 | 按专家编号拼接，每段内按 32 列 Gate、32 列 Up 交错排列。各段的编码和长度由 `is_gate_up_weight_w4` 决定。 | `uint8` | ND | 1维, `[gate_up_weight_bytes]` |
| `gate_up_weight_scale` | 输入（必选） | Gate/Up 权重缩放因子。 | W2 按输出通道存储，W4 沿 K 方向每 32 个元素存储一个 E8M0 缩放因子。 | `uint8` | ND | 2维, `[gate_up_weight_scale_rows,N]` |
| `down_weight` | 输入（必选） | Down 的预打包 zN 权重。 | 按专家编号拼接，各段的编码和长度由 `is_down_weight_w4` 决定。 | `uint8` | ND | 1维, `[down_weight_bytes]` |
| `down_weight_scale` | 输入（必选） | Down 权重缩放因子。 | W2 按输出通道存储，W4 沿 H 方向每 32 个元素存储一个 E8M0 缩放因子。 | `uint8` | ND | 2维, `[down_weight_scale_rows,D]` |
| `x_scale` | 输入（必选） | 输入激活的 MX 量化因子。 | 每个 token 沿 K 方向每 32 个元素共享一个 E8M0 量化因子，最后一维依次存放相邻两组的量化因子。 | `float8_e8m0fnu` | ND | 3维, `[M,K/64,2]` |
| `group_list` | 输入（必选） | 各专家的 token 数量。 | 第 e 项表示专家 e 的 token 数，允许为 0。所有元素均须非负，总和须等于 M。 | `int64` | ND | 1维, `[E]` |
| `is_gate_up_weight_w4` | 输入（必选） | Gate/Up 权重位图。 | 每位对应一个专家，0 表示 W2，1 表示 W4。未使用的高位须为 0。 | `uint32` | ND | 1维, `[ceil(E/32)]` |
| `is_down_weight_w4` | 输入（必选） | Down 权重位图。 | 编码方式与 Gate/Up 相同。两个阶段支持的组合见[专家路径](#专家路径)。 | `uint32` | ND | 1维, `[ceil(E/32)]` |
| `gate_up_weight_table` | 输入（可选） | Gate/Up 的 W2 FP8 码表（pair LUT）。 | 默认值为 `None`。Gate/Up 含 W2 专家时必传，按专家编号仅拼接 W2 专家的码表。全为 W4 时可省略。 | `uint8` | ND | 1维, `[gate_up_weight_table_bytes]` |
| `down_weight_table` | 输入（可选） | Down 的 W2 FP8 码表（pair LUT）。 | 默认值为 `None`。Down 含 W2 专家时必传，按专家编号仅拼接 W2 专家的码表。全为 W4 时可省略。 | `uint8` | ND | 1维, `[down_weight_table_bytes]` |
| `activation_type` | 输入（可选） | 所有专家共用的激活类型。 | 默认值为 `"swiglu"`。支持 `"swiglu"`、`"swiglu_clamped"` 和 `"situ_glu"`。 | `str` | — | — |
| `group_list_type` | 输入（可选） | `group_list` 的表示方式。 | 仅支持默认值 `1`，表示按专家统计 token 数量。 | `int` | — | — |
| `out` | 输出（可选） | 预分配的输出 Tensor。 | 默认值为 `None`。省略时由框架分配输出，传入时其存储区域不得与输入重叠。 | `bfloat16` | ND | 2维, `[M,D]` |
| `backend` | 输入（可选） | 执行后端。 | 默认值为 `None`。省略时由框架选择后端。 | `str` 或 `Backend` | — | — |
| `kernel_id` | 输入（可选） | kernel 标识。 | 默认值为 `None`。省略时由框架选择 kernel。 | `str` | — | — |
| `y` | 输出（返回值） | Down 投影结果。 | 每行对应一个输入 token，行顺序与 `x` 一致。 | `bfloat16` | ND | 2维, `[M,D]` |

### 权重缩放因子的行数

`gate_up_weight_scale_rows` 是 `gate_up_weight_scale` 的行数，`down_weight_scale_rows` 是 `down_weight_scale` 的行数。
两个阶段分别按各自的权重位图统计 W2 和 W4 专家数，记为 `E2` 和 `E4`。没有分配到 token 的专家也要计入。

- W2 按输出通道存储缩放因子，每个通道占 8 字节。因此，每个 W2 专家在 `uint8` Tensor 中占 8 行。
- W4 将每个输出通道沿归约维度按 32 个元素分组，每组的缩放因子占 1 字节。因此，每个 W4 专家在 Gate/Up 阶段占 `K/32` 行，在 Down 阶段占 `H/32` 行，其中 `H=N/2`。

| 阶段 | 行数计算公式 | 缩放因子 Tensor 的形状 |
| --- | --- | --- |
| Gate/Up | `gate_up_weight_scale_rows = 8 × E2 + (K/32) × E4` | `[gate_up_weight_scale_rows,N]` |
| Down | `down_weight_scale_rows = 8 × E2 + (H/32) × E4` | `[down_weight_scale_rows,D]` |

例如，`K=512`、`N=256`、`H=128`、`D=512`，两个阶段各有 1 个 W2 专家和 1 个 W4 专家。
Gate/Up 的行数为 `8 + 512/32 = 24`，形状为 `[24,256]`。Down 的行数为 `8 + 128/32 = 12`，形状为 `[12,512]`。

## 约束说明

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：

  - 所有 Tensor 均须位于同一 NPU 上，使用连续 ND 存储。
  - 所有参数的形状和打包长度须与同一组 `E`、`M`、`K`、`N`、`H` 和 `D` 匹配。各维均为正数，`K`、`N`、`D` 分别是 64、128、32 的倍数。
  - 不支持 bias、smooth scale、top-k 路由权重和额外残差输入。
  - 每个零token专家仍须保留完整的权重段、scale 段以及 W2 专家的码表段。
  - 门控激活后的MXFP8动态量化固定采用cuBLAS方式和RNE舍入，不提供量化算法或舍入模式参数。
<!-- end id7 -->

### 专家路径

`is_gate_up_weight_w4` 和 `is_down_weight_w4` 分别指定每个专家在 Gate/Up 和 Down 阶段的权重量化类型。
两个位图均为 `uint32` 类型的 Tensor。每个元素从最低位到最高位依次对应连续 32 个专家，0 表示 W2，1 表示 W4。
如果专家数量不是 32 的倍数，最后一个元素中未使用的高位必须为 0。

例如，有 64 个专家时，两个位图的形状均为 `[2]`。第一个元素对应专家 0～31，第二个元素对应专家 32～63。
若两个位图均为 `[5, 0]`，由于 5 的二进制表示为 `101`，专家 0 和 2 在两个阶段都使用 W4，其余专家都使用 W2。

同一专家在两个阶段的量化类型须符合下表。Gate/Up 使用 W4 时，Down 也必须使用 W4。

| Gate/Up 位 | Down 位 | 专家路径 | Gate/Up、Down 的 scale 编码 |
| :---: | :---: | --- | --- |
| 0 | 0 | W2A8 Gate/Up + W2A8 Down | W2 逐通道、W2 逐通道 |
| 0 | 1 | W2A8 Gate/Up + W4A8 Down | W2 逐通道、W4 K32 |
| 1 | 1 | W4A8 Gate/Up + W4A8 Down | W4 K32、W4 K32 |
| 1 | 0 | 不支持 | 不适用 |

### 权重格式

Gate/Up 和 Down 权重均为预打包的 zN 数据。

- W2 权重使用 2-bit code 和 N32×K32（GS32×32）pair LUT。
- W4 权重使用 MXFP4 E2M1 code 和 K32 E8M0 scale。

输入激活及门控激活后的内部量化结果使用 MXFP8 E4M3FN 编码。

### 权重存储约束

`gate_up_weight` 和 `down_weight` 分别按专家编号从小到大连续拼接各专家的权重。
每个专家的权重量化类型必须与对应阶段的位图一致。W2 权重每 4 个元素占用 1 字节，W4 权重每 2 个元素占用 1 字节。
每个权重 Tensor 的逻辑长度必须等于该阶段所有专家实际占用的字节数之和，专家之间和 Tensor 末尾均不得额外填充。

两个阶段的权重缩放因子均按专家编号顺序拼接。

- W2 每个输出通道存一个小端 64 位字。低 32 位存有限 FP32 缩放因子的位模式，高 32 位和最低 13 位须为零。Gate/Up 按先 Gate 后 Up 的逻辑顺序排列。
- W4 每个输出通道的 E8M0 缩放因子连续存放，编码不得为 `0xFF`。Gate/Up 按 32 列 Gate、32 列 Up 交错排列。W4 专家不占用码表空间。

### 激活类型、变体和目标模型

Gate/Up 结果沿最后一维等分为两部分，前半部分为激活分支，后半部分为线性分支。
所有专家共用同一个 `activation_type`，仅支持下表中的三种取值。各变体的公式和常量固定，见“计算公式”，不提供额外的变体参数。

| `activation_type` | 变种 | 目标模型 |
| :---: | --- | --- |
| `swiglu` | 标准SwiGLU | GLM-5.3 |
| `swiglu_clamped` | 固定阈值10.0的限幅SwiGLU | DeepSeek-V4、DeepSeek-V4.1 |
| `situ_glu` | 固定系数4.0和25.0的SiTU-GLU | Kimi-K3 |

## 确定性计算

默认支持确定性计算。

## 调用说明

### 调用示例

按参数表准备好输入 Tensor 后，通过 `flashinfer.gemm` 调用算子。

```python
from flashinfer.gemm import mixed_quant_group_matmul_activation_quant_down

y = mixed_quant_group_matmul_activation_quant_down(
    x, gate_up_weight, gate_up_weight_scale,
    down_weight, down_weight_scale, x_scale,
    group_list, is_gate_up_weight_w4, is_down_weight_w4,
    gate_up_weight_table=gate_up_weight_table,
    down_weight_table=down_weight_table,
    activation_type="swiglu_clamped",
    group_list_type=1,
)
```

输入为 NPU Tensor，返回形状为 `[M, D]` 的 BF16 Tensor。首次调用由 FlashInfer 注册
`torch.ops.flashinfer.mixed_quant_group_matmul_activation_quant_down`。纯 W4 阶段可以省略该阶段的码表。
