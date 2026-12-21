# grouped_matmul_situ_quant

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

- **接口功能**

  `flashinfer.kimi_v3_1.grouped_matmul_situ_quant` 面向 Kimi 模型的 MoE 推理场景（Decode 和 Prefill），融合分组矩阵乘、反量化、SiTU 激活和 MXFP8 动态量化。各专家按 `group_list` 指定的行范围计算门控和上投影两个分支，经 SiTU 激活和量化后，返回量化结果 `output` 和分块缩放因子 `output_scale`。

  仅支持 MX A8W4 量化。输入激活采用 MXFP8（E4M3FN），权重采用 MXFP4（E2M1），缩放因子采用 E8M0。

  模型通过同一接口调用算子。内核根据输入总行数 `M`（1～4096）和本地专家数 `E`（14 或 28，含空专家）选择行分块大小。平均每个专家的行数 `M / E` 不超过 16、32、48、80 时，依次选择能覆盖该平均值的最小档位，超过 80 时使用 160 行分块。单个专家的行数超过分块大小时，内核分批计算。

- **计算公式**

  设 $E$ 为专家数，$M$ 为输入总行数，专家 $i$ 分到 $M_i$ 行，$\sum_{i=0}^{E-1} M_i=M$。$K$ 为输入宽度，$N$ 为两个分支的总投影宽度。以下公式以一个非空专家为例。

  **分组矩阵乘与 MX 分块反量化**

  专家 $i$ 的输入矩阵 $X_i$ 形状为 $(M_i,K)$，参与矩阵乘的逻辑权重 $W_i$ 形状为 $(K,N)$。输入和权重沿 $K$ 轴每 32 个元素共享一个缩放因子。令 $b(k)=\lfloor k/32\rfloor$，$s_i^X$ 和 $s_i^W$ 分别为解码后的输入和权重缩放因子。先对各块应用缩放因子，再沿 $K$ 轴求和。

  $$C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\,s_i^X[m,b(k)]\right)\left(W_i[k,n]\,s_i^W[b(k),n]\right)$$

  **SiTU 激活**

  将 $C_i$ 转为 BF16，沿最后一维均分为门控分支 $G_i$ 和上投影分支 $U_i$，两者的形状均为 $(M_i,N/2)$。以下运算均按元素执行，$\sigma$ 为 sigmoid 函数。

  $$[G_i,U_i]=\operatorname{BF16}(C_i)$$

  $$V_i=\operatorname{BF16}\!\left(4\tanh(G_i/4)\cdot\sigma(G_i)\cdot25\tanh(U_i/25)\right)$$

  **MXFP8 动态量化**

  对 $V_i$ 的每一行，沿最后一维每 32 个元素划为一块。记块内元素为 $v_j$，最大绝对值为 $a=\max_j|v_j|$。当 $a$ 为有限正数时，计算该块的共享缩放因子 $s$ 和量化值 $y_j$。

  $$p=\max\!\left(-127,\lfloor\log_2 a\rfloor-8\right),\qquad s=2^p$$

  $$y_j=\operatorname{cast}_{\mathrm{E4M3FN},\mathrm{RNE}}\!\left(\operatorname{clip}(v_j/s,-448,448)\right)$$

  其中 RNE 表示舍入到最近值，恰好居中时取偶数。全零块的量化结果为零，缩放因子的 E8M0 编码为 0。按输入行顺序拼接各专家的量化结果得到 `output`，每行相邻两块的缩放因子成对存入 `output_scale`。

## 函数原型

```python
flashinfer.kimi_v3_1.grouped_matmul_situ_quant(
    x,
    weight,
    weight_scale,
    x_scale,
    group_list,
    group_list_type,
    *,
    out=None,
    backend=None,
    kernel_id=None,
) -> (Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 |
| --- | --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 已量化的输入激活，按专家编号依次拼接。 | `torch.float8_e4m3fn` | `ND` | 2 |
| `weight` | Tensor | 必选 | 按专家堆叠的权重。前 `N / 2` 个输出通道对应门控分支，后 `N / 2` 个对应上投影分支。每字节存储两个 E2M1 值，低半字节对应偶数 K 索引，高半字节对应奇数 K 索引。 | `torch.float4_e2m1fn_x2`、`torch.uint8`、`torch.int8` | `ND`、`FRACTAL_NZ`、`FRACTAL_NZ_C0_16` | 3 |
| `weight_scale` | Tensor | 必选 | 权重的 E8M0 缩放因子，沿 K 轴每 32 个值共享一个，转置方式须与 `weight` 一致。 | `torch.float8_e8m0fnu`、`torch.uint8`、`torch.int8` | `ND` | 4 |
| `x_scale` | Tensor | 必选 | 激活的 E8M0 缩放因子，沿 K 轴每 32 个值共享一个。 | `torch.float8_e8m0fnu`、`torch.uint8`、`torch.int8` | `ND` | 3 |
| `group_list` | Tensor | 必选 | 每个专家的行数或累计结束位置，允许专家分到 0 行。 | `torch.int64` | `ND` | 1 |
| `group_list_type` | int | 必选 | `0` 表示各专家在 M 轴上的累计结束位置，`1` 表示各专家的行数。 | — | — | — |
| `out` | tuple[Tensor, Tensor] | 可选 | 预分配的 `(output, output_scale)`。默认值为 `None`，由接口分配输出。 | 与返回值相同 | 均为 `ND` | 2、3 |
| `backend` | str | 可选 | 默认值为 `None`，遵循全局后端配置 `FLASHINFER_NPU_BACKEND`（默认为 `auto`）。调试时可指定 `"catlass_dsl"`。 | — | — | — |
| `kernel_id` | str | 可选 | 默认值为 `None`。调试时可用 `"catlass_dsl/kimi_v3_1/grouped_matmul_situ_quant/Ascend950"` 指定实现。 | — | — | — |

`out`、`backend` 和 `kernel_id` 仅支持按关键字传入，模型调用时可省略。默认配置下，FlashInfer 根据设备和输入选择可用实现，当前在 Ascend 950 上使用 CATLASS DSL。

表中 `ND` 表示稠密存储，兼容 `torch_npu.get_npu_format` 返回的格式编号 `0` 和 `2`。仅 `weight` 支持 NZ 格式，`weight_scale` 仍使用 `ND`。

输入与输出的 shape 如下。`weight` 和 `weight_scale` 的布局见下节。

| 参数名 | shape |
| --- | --- |
| `x` | `(M, K)` |
| `x_scale` | `(M, K / 64, 2)` |
| `group_list` | `(E,)` |
| `output` | `(M, N / 2)` |
| `output_scale` | `(M, N / 128, 2)` |

### MX A8W4 权重布局

每个专家的权重按输出通道存放。计算公式中的 `W_i[k, n]` 对应源权重解包后的 `[i, n, k]`。沿 K 轴每两个 FP4 值打包为一个 Torch 元素，因此 `weight` 的源形状为 `(E, N, K / 2)`。每 64 个权重值对应两个 E8M0 缩放因子，因此 `weight_scale` 的源形状为 `(E, N, K / 64, 2)`。

下表以 Torch 元素为单位，列出连续 ND 源张量及其转置视图。转置只改变传入的形状和步长，底层存储形状与源形状相同。

| 参数名 | 场景 | 源形状（source shape） | 传入形状（view shape） | 传入步长（view stride） |
| --- | --- | --- | --- | --- |
| `weight` | 非转置 | `(E, N, K / 2)` | `(E, N, K / 2)` | `(N * K / 2, K / 2, 1)` |
| `weight` | 转置 | `(E, N, K / 2)` | `(E, K / 2, N)` | `(N * K / 2, 1, K / 2)` |
| `weight_scale` | 非转置 | `(E, N, K / 64, 2)` | `(E, N, K / 64, 2)` | `(N * K / 32, K / 32, 2, 1)` |
| `weight_scale` | 转置 | `(E, N, K / 64, 2)` | `(E, K / 64, N, 2)` | `(N * K / 32, 2, K / 32, 1)` |

- 非转置场景可直接传入连续的源张量。转置场景对两个源张量分别执行 `transpose(1, 2)`。对转置视图再调用 `contiguous()` 会改变上表要求的 stride。
- `weight` 也可使用 FRACTAL_NZ 或 FRACTAL_NZ_C0_16 存储（格式编号 29 或 50）。先对打包后的源权重执行 `torch_npu.npu_format_cast`，再按需转置。物理分块由格式转换生成，不能用 `reshape` 替代。模型已有的 NZ 权重和配套的稠密 `weight_scale` 视图可直接传入。
- `uint8` 和 `int8` 仅承载原始编码。源权重 `[e,n,k]` 的缩放因子位于 `weight_scale[e,n,k//64,(k//32)%2]`，源激活 `[m,k]` 的缩放因子位于 `x_scale[m,k//64,(k//32)%2]`。E8M0 编码 127 表示缩放因子 1。

## 返回值说明

| 返回值名 | 返回值类型 | 必选/可选 | 描述 | 数据类型 | 数据格式 | 维度 |
| --- | --- | --- | --- | --- | --- | --- |
| `output` | Tensor | 必选 | SiTU 激活量化结果，形状为 `(M, N / 2)`，行顺序与 `x` 一致。 | `torch.float8_e4m3fn` | `ND` | 2 |
| `output_scale` | Tensor | 必选 | 输出缩放因子，形状为 `(M, N / 128, 2)`，每行 `N / 64` 个。 | `torch.float8_e8m0fnu` | `ND` | 3 |

第 `m` 行第 `j` 列的反量化值为 `float(output[m,j]) * float(output_scale[m,j//64,(j//32)%2])`。传入 `out` 时，接口写入并返回指定的两个张量。

## 约束说明

- 仅支持前向推理，不支持 NPU 图捕获。所有专家的权重须堆叠为一个 Tensor。
- 支持单算子调用，需安装 `ascend-catlass==2.3.0` 并启用 JIT。
- 所有张量须位于同一张 NPU。`x`、`x_scale` 和 `group_list` 须连续。预分配输出须连续且地址按 4 字节对齐，不得与输入或另一输出重叠。
- `group_list` 允许空专家，所有元素须非负。分组须覆盖全部 `M` 行。
  - `group_list_type=0` 时，各项为累计结束位置，须单调不减且末项等于 `M`。
  - `group_list_type=1` 时，各项为每个专家的行数，总和须等于 `M`。

| 维度 | 含义 | 取值约束 |
| --- | --- | --- |
| `K` | 输入特征数 | 3584 |
| `N` | SiTU 激活前的矩阵乘输出列数 | 6144 |

## 确定性计算

默认支持确定性计算。

## 调用说明

以下示例使用 14 个专家、28 行输入和 ND 权重。字节 `0x22` 编码两个 E2M1 的 1.0，两个 scale 张量中的字节均按 E8M0 解释。

```python
import torch
import torch_npu
import flashinfer

e, m, k, n = 14, 28, 3584, 6144
device = "npu:0"
x = torch.ones((m, k), device=device).to(torch.float8_e4m3fn)
weight = torch.full((e, n, k // 2), 0x22, dtype=torch.uint8, device=device)
weight_scale = torch.full((e, n, k // 64, 2), 121, dtype=torch.uint8, device=device)
x_scale = torch.full((m, k // 64, 2), 121, dtype=torch.uint8, device=device)
group_list = torch.tensor([4, 0] + [2] * (e - 2), dtype=torch.int64, device=device)

# 传入各专家的行数，专家 1 分到 0 行。
y, y_scale = flashinfer.kimi_v3_1.grouped_matmul_situ_quant(x, weight, weight_scale, x_scale, group_list, 1)

# 等价调用。前两个累计结束位置均为 4。
ends = group_list.cumsum(0)
y_prefix, y_scale_prefix = flashinfer.kimi_v3_1.grouped_matmul_situ_quant(
    x, weight, weight_scale, x_scale, ends, group_list_type=0,
)
# y: [28, 3072], torch.float8_e4m3fn
# y_scale: [28, 48, 2], torch.float8_e8m0fnu
```
