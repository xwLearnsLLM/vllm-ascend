# mla_prolog_opt

面向 Ascend 950 的 CATLASS Python MLA Prolog 算子。[公共入口](../../../../docs/operators/attention/mla_prolog_opt.md)为 `flashinfer.attention.mla_prolog_opt.mla_prolog_opt`，支持动态 token 数、分开或合并输出 Query，以及原地更新分页 KV 缓存。[`implementation.py`](implementation.py) 注册后端，[`runner.py` 中的 `run`](runner.py) 负责编译和启动 [`kernels.py` 中的设备内核](kernels.py)。

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      √     |
|<term>Atlas A3系列产品</term>|      ×     |
|<term>Atlas A2系列产品</term>|      ×     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

### 算子功能

该算子在推理时完成多头潜在注意力（Multi-Head Latent Attention，MLA）的前处理，对输入 `token_x` 进行两路投影。

- Query 路径对输入做下投影和 RMSNorm，再做 MXFP8 动态量化，得到各头共享的 `query_norm` 及其反量化因子。上投影后，每个头分别计算吸收 Key 上投影权重后的 $q^N$ 和经过旋转位置编码（RoPE）的 $q^R$。
- Key 路径计算压缩表示 $c^{KV}$ 和旋转位置编码 $k^R$。将 $c^{KV}$ 分组量化后，按 `cache_index` 将量化值、旋转后的 Key 和反量化因子写入同一 KV Cache 槽位。

**整体计算流程**

MM1 和 MM2 读取同一份输入，可并行执行。若某一路投影按 K 维分核（Split-K），Vector 会在该路归一化前合并各核的 FP32 部分和。图中 `R` 为 Query 压缩维度，`N` 为头数，`D` 为每头吸收权重前的 NoPE 维度。

```text
token_x [T, H]（反量化因子 scale_x）
├─ MM1  Query 下投影（weight_dq）→ [T, R]
│  ↓ 合并部分和（仅 Split-K）
│  ↓ Query RMSNorm → 乘 qc_qr_scale
│  ↓ MXFP8 量化（每 32 个通道一组）
│  │  query_norm [T, R] 和 dequant_scale_q_norm [T, R/32]
│  ↓
│  MM3  Query 上投影（weight_uq_qr）→ 按头重排为 [T, N, D+64]
│  ├─ 前 D 维 Qc  → MM4 逐头乘 weight_uk → Query NoPE [T, N, 512]
│  └─ 后 64 维 Qr → RoPE（rope_sin, rope_cos）→ Query RoPE [T, N, 64]
│
└─ MM2  KV 联合投影（weight_dkv_kr）→ [T, 576]
   ↓ 合并部分和（仅 Split-K）
   ├─ 前 512 维 → KV RMSNorm → 乘 kc_scale
   │  └─ FP8 量化（每 128 个通道一组）→ 512 个量化值和 4 个 FP32 因子
   └─ 后 64 维 → RoPE（rope_sin, rope_cos）→ 64 个 BF16 Key 分量
   ↓ 两路打包，按 cache_index 写入 KV Cache（负索引跳过）
   每槽 656 字节 [压缩 KV 512 字节 | 旋转后的 Key 128 字节 | 因子 16 字节]
```

Query 的两路结果按 `query_layout` 写出。取 `0` 时，NoPE 和 RoPE 分别写入 `query` 和 `query_rope`。取 `1` 时，两路直接写入 `query` 末轴的前 512 维和后 64 维，得到 `[T, N, 576]`，`query_rope` 为空。`query_head_major=1` 时，无论 `query_layout` 取何值，都将 NoPE 与 RoPE 合并后转置为 `[N, T, 576]`，`query_rope` 为空。

### 计算公式

输入记为 $x$，其中 token 数为 $T$，头数为 $N$，每头吸收前的 Query NoPE 维度为 $D$。下式的 $\mathrm{MX}(A,W)$ 表示带反量化因子的矩阵乘。激活和权重分别沿 K 轴每 32 个元素共享一个 E8M0 因子，使用 FP32 累加。记 $g(k)=\lfloor k/32\rfloor$，用 $S_A$ 和 $S_W$ 分别表示解码后的激活和权重因子。

$$
\mathrm{MX}(A,W)_{t,o}=\sum_{k=0}^{K-1}(A_{t,k}S_{A,t,g(k)})(W_{k,o}S_{W,o,g(k)}).
$$

**RMSNorm 和 FP8 量化**。对长度为 L 的向量 z，归一化和按因子 s 量化的计算公式为

$$
\begin{aligned}
\mathrm{RMSNorm}(z,\gamma,\epsilon)_i &=
\frac{z_i\gamma_i}{\sqrt{\frac{1}{L}\sum_{j=0}^{L-1}z_j^2+\epsilon}},\\
\mathrm{Q8}(z,s)&=\mathrm{E4M3FN}\bigl(\mathrm{clip}(z/s,-448,448)\bigr).
\end{aligned}
$$

**Query 下投影及归一化（MM1）**。尺度校正因子 $\alpha_q$ 对应 `qc_qr_scale`。

$$
c^Q=\alpha_q\,\mathrm{RMSNorm}\bigl(\mathrm{MX}(x,W^{DQ}),\gamma_{cq},\epsilon_{cq}\bigr).
$$

**Query Norm 及其反量化因子**。对 FP32 的 $c^Q$ 逐行按 32 个通道分组。组 G 的最大绝对值为 $a_G$，非零组按下式计算。全零组的量化值和因子编码均置零。

$$
a_G=\max_{i\in G}|c^Q_i|,\qquad
s^Q_G=2^{\lfloor\log_2 a_G\rfloor-8},\qquad
\widehat c^Q_G=\mathrm{Q8}(c^Q_G,s^Q_G).
$$

**Query 上投影与权重吸收（MM3、MM4）**。MM3 使用 $\widehat c^Q$ 及 $s^Q$ 进行投影。将结果按头拆分，前 D 维为 $q^C$，后 64 维为 $q^{R_0}$。

$$
[q^C,q^{R_0}]=\mathrm{reshape}_{T,N,D+64}
\left(\mathrm{BF16}\left(\mathrm{MX}(\widehat c^Q,W^{UQ,QR})\right)\right).
$$

对第 t 个 token 的第 n 个头，MM4 将 $W^{UK}_n$ 乘到 Query 侧，另一路计算 RoPE。

$$
q^N_{t,n}=\mathrm{BF16}(q^C_{t,n}W^{UK}_n),\qquad
q^R_{t,n}=\mathrm{BF16}(\mathrm{RoPE}_t(q^{R_0}_{t,n})).
$$

**Key 下投影、归一化及位置编码（MM2）**。投影结果沿末轴拆成 512 维与 64 维。尺度校正因子 $\alpha_{kv}$ 对应 `kc_scale`，仅作用于前 512 维的归一化结果。

$$
\begin{aligned}
[v,k^{R_0}] &= \mathrm{MX}(x,W^{DKV,KR}),\\
c^{KV} &= \alpha_{kv}\,\mathrm{RMSNorm}(v,\gamma_{ckv},\epsilon_{ckv}),\\
k^R_t &= \mathrm{BF16}(\mathrm{RoPE}_t(k^{R_0}_t)).
\end{aligned}
$$

**KV Cache 量化**。将每行 $c^{KV}$ 分成 4 组，每组 128 个元素。按组计算 FLOAT 类型的反量化因子 $s^{KV}_G$ 和压缩 KV 的量化值 $k^C_G$。

$$
s^{KV}_G=\frac{\max(10^{-4},\max_{i\in G}|c^{KV}_i|)}{448},\qquad
k^C_G=\mathrm{Q8}(c^{KV}_G,s^{KV}_G).
$$

**旋转位置编码**。Query 和 Key 均按偶、奇通道配对，以 FP32 计算并将结果按前后半区排列。令 $C$ 和 $S$ 分别表示 `rope_cos`、`rope_sin`，对 $0\le j\lt 32$ 有

$$
\begin{aligned}
\mathrm{RoPE}_t(z)_j &= z_{2j}C_{t,j}-z_{2j+1}S_{t,j},\\
\mathrm{RoPE}_t(z)_{j+32} &= z_{2j}S_{t,j+32}+z_{2j+1}C_{t,j+32}.
\end{aligned}
$$

## 参数说明

以下为公共入口和 [`run`](runner.py) 共用的计算参数。`T` 为 token 总数，`H` 为隐藏层维度，`R` 为 Query 压缩维度，`N` 为头数，`D` 为每头吸收前的 NoPE 维度，`U = N × (D + 64)`。`P` 为 KV Cache 页数，`S` 为每页槽位数。表中 Shape 均为逻辑形状。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `token_x` | 输入 | 计算 Query 和 Key 的输入 *x*，Shape 为 `(T,H)`。 | FLOAT8_E4M3FN | ND |
| `weight_dq` | 输入 | Query 下投影权重 *W*<sup>DQ</sup>，Shape 为 `(H,R)`。 | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| `weight_uq_qr` | 输入 | Query 上投影与位置编码的联合权重 *W*<sup>UQ,QR</sup>，Shape 为 `(R,U)`。每头依次占 D 列和 64 列。 | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| `weight_uk` | 输入 | 吸收到 Query 侧的 Key 上投影权重 *W*<sup>UK</sup>，Shape 为 `(N,D,512)`。 | BFLOAT16 | ND |
| `weight_dkv_kr` | 输入 | KV 下投影与 Key 位置编码的联合权重 *W*<sup>DKV,KR</sup>，Shape 为 `(H,576)`。 | FLOAT8_E4M3FN | ND、FRACTAL_NZ |
| `gamma_cq` | 输入 | 计算 *c*<sup>Q</sup> 的 RMSNorm 权重 *γ*<sub>cq</sub>，Shape 为 `(R,)`。 | BFLOAT16 | ND |
| `gamma_ckv` | 输入 | 计算 *c*<sup>KV</sup> 的 RMSNorm 权重 *γ*<sub>ckv</sub>，Shape 为 `(512,)`。 | BFLOAT16 | ND |
| `rope_sin` | 输入 | 旋转位置编码的正弦参数，Shape 为 `(T,64)`，各头共享。 | BFLOAT16 | ND |
| `rope_cos` | 输入 | 旋转位置编码的余弦参数，Shape 为 `(T,64)`，各头共享。 | BFLOAT16 | ND |
| `kv_cache` | 输入/输出 | 分页存储的 KV Cache，Shape 为 `(P,S,1,656)`。按槽位原地更新并返回原张量。 | FLOAT8_E4M3FN | ND |
| `kr_cache` | 输入/输出 | Key 位置编码已存入 `kv_cache`，此处传入 Shape 为 `(0,)` 的空张量并原样返回。 | BFLOAT16 | ND |
| `cache_index` | 输入 | 每个 token 的线性缓存槽号，Shape 为 `(T,)`。负值跳过缓存写入。 | INT32、INT64 | ND |
| `scale_x` | 输入 | `token_x` 的反量化因子，Shape 为 `(T,H/32)`。 | FLOAT8_E8M0 | ND |
| `scale_w_dq` | 输入 | `weight_dq` 的反量化因子，Shape 为 `(R,H/32)` 或 `(⌈H/64⌉,R,2)`。 | FLOAT8_E8M0 | ND |
| `scale_w_uq_qr` | 输入 | `weight_uq_qr` 的反量化因子，Shape 为 `(U,R/32)` 或 `(R/64,U,2)`。 | FLOAT8_E8M0 | ND |
| `scale_w_dkv_kr` | 输入 | `weight_dkv_kr` 的反量化因子，Shape 为 `(576,H/32)` 或 `(⌈H/64⌉,576,2)`。 | FLOAT8_E8M0 | ND |
| `eps_cq` | 属性 | 计算 *c*<sup>Q</sup> 的 RMSNorm 精度补偿项 *ϵ*<sub>cq</sub>，默认值为 `1e-5`。 | FLOAT | - |
| `eps_ckv` | 属性 | 计算 *c*<sup>KV</sup> 的 RMSNorm 精度补偿项 *ϵ*<sub>ckv</sub>，默认值为 `1e-5`。 | FLOAT | - |
| `qc_qr_scale` | 属性 | Query 归一化后的尺度校正因子 *α*<sub>q</sub>，在 MXFP8 量化前生效，默认值为 `1.0`。 | FLOAT | - |
| `kc_scale` | 属性 | 压缩 KV 归一化后的尺度校正因子 *α*<sub>kv</sub>，仅作用于压缩 KV 分量，默认值为 `1.0`。 | FLOAT | - |
| `query_layout` | 属性 | Query 输出布局，默认值为 `0`。`0` 表示分开输出，`1` 表示沿末轴合并输出。 | INT | - |
| `weight_layout` | 属性 | 三路 MXFP8 权重的存储格式，默认值为 `0`。`0` 表示 ND，`1` 表示 FRACTAL_NZ。 | INT | - |
| `query_head_major` | 属性 | Query 轴顺序，默认值为 `0`。取 `1` 时合并 NoPE 与 RoPE 并转置为 `(N,T,576)`。 | INT | - |
| `query` | 输出 | 分开输出时为 *q*<sup>N</sup>，Shape 为 `(T,N,512)`。合并输出时为 [*q*<sup>N</sup>, *q*<sup>R</sup>]，Shape 为 `(T,N,576)`。`query_head_major=1` 时 Shape 为 `(N,T,576)`。 | BFLOAT16 | ND |
| `query_rope` | 输出 | 分开输出时为 *q*<sup>R</sup>，Shape 为 `(T,N,64)`。合并输出或 `query_head_major=1` 时 Shape 为 `(0,)`。 | BFLOAT16 | ND |
| `dequant_scale_q_nope` | 输出 | Query 以 BFLOAT16 输出，无需反量化，返回 Shape 为 `(0,)` 的空张量。 | FLOAT | ND |
| `query_norm` | 输出 | 量化后的 *ĉ*<sup>Q</sup>，同时用于 Query 上投影，Shape 为 `(T,R)`。 | FLOAT8_E4M3FN | ND |
| `dequant_scale_q_norm` | 输出 | `query_norm` 的分组反量化因子 *s*<sup>Q</sup>，Shape 为 `(T,R/32)`。 | FLOAT8_E8M0 | ND |

正常执行时返回 `(query, query_rope, kv_cache, kr_cache, dequant_scale_q_nope, query_norm, dequant_scale_q_norm)`。其中 `kv_cache` 和 `kr_cache` 与传入的对象相同。

### 权重与反量化因子排布

对逻辑形状为 `(K,O)` 的权重，K 为归约维度，O 为输出列数。`weight_dq`、`weight_uq_qr`、`weight_dkv_kr` 使用相同的 `weight_layout`。`weight_uk` 始终使用 ND。

| `weight_layout` | 权重格式 | 权重传入方式 | 权重反量化因子的 Shape 与格式 |
| --- | --- | --- | --- |
| `0` | ND | 二维张量 `(K,O)` | `(O,K/32)` 或 `(⌈K/64⌉,O,2)`，ND |
| `1` | FRACTAL_NZ | 逻辑 Shape 为 `(K,O)` 的格式 29 张量，或连续的四维打包张量 `(O/32,K/16,16,32)` | `(O,K/32)` 或 `(⌈K/64⌉,O,2)`，ND |

使用 `torch_npu.npu_format_cast(weight, 29)` 可将二维 ND 权重转换为格式 29。手工打包时，先将 ND 权重重排为 `(K/16,16,O/32,32)`，再按 `(2,0,1,3)` 置换维度并连续化。仅改变 Shape 会导致权重顺序错误。

三路权重因子可独立选择二维或预打包的三维形式。对于二维因子 `s`，打包后 `packed[g // 2, o, g % 2] = s[o, g]`。若组数为奇数，在末尾补一个编码为 127 的组。建议固定权重在加载时执行一次以下转换，并在预热和捕获时直接传入连续的打包结果，省去每次回放的三次布局转换。激活因子 `scale_x` 保持二维。

```python
def pack_weight_scale(scale):
    bits = scale.view(torch.uint8)
    if bits.shape[1] % 2:
        bits = torch.nn.functional.pad(bits, (0, 1), value=127)
    pairs = bits.reshape(bits.shape[0], -1, 2).transpose(0, 1)
    return pairs.contiguous().view(torch.float8_e8m0fnu)


for name in ("scale_w_dq", "scale_w_uq_qr", "scale_w_dkv_kr"):
    args[name] = pack_weight_scale(args[name])
```

调用方须在图存续期间保持打包张量有效。更新权重时同步原地更新对应打包因子，或在更换存储后重新捕获。二维输入仍支持直接传入，捕获时会记录相应的重排。两种布局共享相同的计算内核和编译缓存。

### 量化与缓存格式

当前实现固定使用 MXFP8 投影、BFLOAT16 Query 及按 token 分组量化的 KV Cache。对应 `MlaPrologV3` 的 `weight_quant_mode=3`、`query_quant_mode=0`、`kv_cache_quant_mode=3`、`ckvkr_repo_mode=1`、`quant_scale_repo_mode=1`、`tile_size=128`，调用 `run` 时无需传入这些模式参数。

FLOAT8_E4M3FN、FLOAT8_E8M0 和 BFLOAT16 分别对应 `torch.float8_e4m3fn`、`torch.float8_e8m0fnu` 和 `torch.bfloat16`。E8M0 的有效编码 e 对应反量化因子 $2^{e-127}$。`kv_cache` 使用 FLOAT8_E4M3FN 张量承载混合类型数据，每个槽位占 656 字节。

| 字节区间（左闭右开） | 内容 | 数据类型 | 元素个数 |
| --- | --- | --- | ---: |
| `[0,512)` | 压缩 KV 的量化值 *k*<sup>C</sup> | FLOAT8_E4M3FN | 512 |
| `[512,640)` | 旋转后的 Key *k*<sup>R</sup> | BFLOAT16 | 64 |
| `[640,656)` | KV 反量化因子 *s*<sup>KV</sup> | FLOAT | 4 |

## 约束说明

- **Shape 约束**
  - 仅支持将批次维和序列维合并为 T 的输入，`T >= 0`。`B` 表示请求数，调用时无需传入。`token_x`、`scale_x`、`rope_sin`、`rope_cos` 和 `cache_index` 的首维必须一致。
  - H 为 32 的倍数。Query 归一化每次处理 64 个通道，R 取不超过 2048 的正整数且为 64 的倍数。KV 压缩维度固定为 512，RoPE 维度固定为 64。
  - `weight_layout=1` 时，三路 MXFP8 权重的 K 为 16 的倍数，O 为 32 的倍数。切换权重格式时，反量化因子仍按 ND 传入。
  - `query_layout=1` 时，`query[..., :512]` 存放 NoPE 分量，`query[..., 512:]` 存放 RoPE 分量。`query_head_major=1` 时，`query[:, :, :512]` 与 `query[:, :, 512:]` 分别存放这两路分量。两种布局均返回 `query_norm` 和 `dequant_scale_q_norm`。

- **数据类型与取值约束**
  - 所有张量须位于同一 NPU。`rope_sin` 和 `rope_cos` 必须成对传入，`kr_cache` 必须传入空张量。
  - 输入及反量化因子应为有限值。`eps_cq` 和 `eps_ckv` 应为有限正数。`qc_qr_scale` 和 `kc_scale` 应为有限值。四个属性在设备端均以 FP32 计算。
  - `query_layout`、`weight_layout` 和 `query_head_major` 的取值均为 `0` 或 `1`。16 个输入张量均须传入。7 个属性可省略，省略时采用参数表中的默认值。

- **KV Cache 约束**
  - T 大于 0 时至少提供一个缓存槽位。有效槽号 i 对应第 `i // S` 页的第 `i % S` 个槽位。测试用例使用 `S=128`。
  - 调用方须保证非负槽号位于 `[0,P*S)` 且在同次调用内互不重复。算子不检查索引上界和重复写入。负槽号仅跳过该行的缓存写入，仍计算 Query。未命中的槽位保持原值。
  - T、`P*S` 和索引值须在 INT32 表示范围内。建议使用连续的 `kv_cache` 和连续的 INT32 索引，减少非连续缓存回拷和索引类型转换。

- **空输入与输出复用约束**
  - `T=0` 时返回空的逐 token 输出，保留原缓存，不启动内核。
  - 连续使用同一组张量对象调用时，命中启动参数缓存可能复用输出缓冲。若需跨调用保留结果，请在下次调用前执行 `clone()`。

下表列出实测覆盖的主要模型规格，其他规格需单独验证。

| H | R | N | D | U | `query_layout` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7168 | 1536 | 12 | 128 | 2304 | 0 |
| 7168 | 1536 | 96 | 128 | 18432 | 1 |
| 6144 | 2048 | 64 | 192 | 16384 | 0、1 |

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| Python API | [T=36、B=9 的调用示例](#调用示例) | 通过 `mla_prolog_opt` 传入 PyTorch 张量，计算 Query 并原地更新 KV Cache。 |
| Python API 预编译 | [动态 token 数](#动态-token-数) | 通过 `mla_prolog_opt(..., compile_only=True)` 准备编译产物，不启动 MLA 内核，不写入 KV Cache。 |

公共入口默认使用 `backend="auto"`，建议显式指定 `backend="catlass_dsl"` 或 `kernel_id="catlass_dsl/attention/mla_prolog_opt/Ascend950"`。这两个关键字由框架处理，底层 `run` 只接收计算参数与 `compile_only`。完整签名见[函数原型](../../../../docs/operators/attention/mla_prolog_opt.md#函数原型)。

按原有顺序显式传入全部属性的调用方式保持不变。只传入 16 个张量时，权重按 ND 读取，Query 的 NoPE 和 RoPE 分开输出。可用关键字单独覆盖属性。合并输出时指定 `query_layout=1`，使用 NZ 权重时指定 `weight_layout=1`。需要 `[N,T,576]` 时指定 `query_head_major=1`。

`compile_only` 是 Python API 的预编译开关，仅支持关键字传参，默认值为 `False`。设为 `True` 时只准备或复用编译产物，返回 `None`，不执行 MLA 计算，也不更新缓存。预编译要求 `T > 0`，传入空样例会抛出 `ValueError`。

### 调用示例

按[环境说明](../../../../docs/getting-started.md#依赖版本)加载 CANN，安装匹配的 PyTorch、torch_npu 及可选依赖 `ascend-catlass`，并确保 FlashInfer 可以导入且 JIT 已启用。

以下示例使用真实 NZ 权重格式。B=9，每个请求 4 个 token，T=36。每个请求使用一页缓存，写入页内第 0 至 3 号槽位。示例以常量构造输入，便于验证接口。接入模型时需换成模型权重、输入对应的量化因子和位置编码。

```python
import torch
import torch_npu
from flashinfer.attention.mla_prolog_opt import mla_prolog_opt

torch.npu.set_device(0)
device = "npu:0"
B, S, T = 9, 128, 36
H, R, N, D = 7168, 1536, 96, 128
U = N * (D + 64)

def fp8(*shape):
    # E4M3FN 的 0x20 表示 0.125
    return torch.full(shape, 0x20, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)

def scale(*shape):
    # E8M0 的 127 表示 1.0
    return torch.full(shape, 127, device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu)

def bf16(*shape):
    return torch.ones(shape, device=device, dtype=torch.bfloat16)

def nz(k, o):
    return torch_npu.npu_format_cast(fp8(k, o), 29)

slots = (torch.arange(B)[:, None] * S + torch.arange(T // B)).reshape(-1)
cache = torch.zeros((B, S, 1, 656), device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
args = dict(
    token_x=fp8(T, H),
    weight_dq=nz(H, R), weight_uq_qr=nz(R, U),
    weight_uk=bf16(N, D, 512), weight_dkv_kr=nz(H, 576),
    gamma_cq=bf16(R), gamma_ckv=bf16(512),
    rope_sin=torch.zeros_like(bf16(T, 64)), rope_cos=bf16(T, 64),
    kv_cache=cache, kr_cache=bf16(0), cache_index=slots.to(device),
    scale_x=scale(T, H // 32), scale_w_dq=scale(R, H // 32),
    scale_w_uq_qr=scale(U, R // 32), scale_w_dkv_kr=scale(576, H // 32),
    eps_cq=1e-5, eps_ckv=1e-5, qc_qr_scale=1.0, kc_scale=1.0,
    query_layout=1, weight_layout=1,
)

mla_prolog_opt(**args, backend="catlass_dsl", compile_only=True)
query, query_rope, kv, kr, q_scale, q_norm, norm_scale = mla_prolog_opt(**args, backend="catlass_dsl")
assert query.shape == (T, N, 576) and query_rope.numel() == 0
assert kv is cache and kr is args["kr_cache"] and q_scale.numel() == 0
assert q_norm.shape == (T, R) and norm_scale.shape == (T, R // 32)
```

### 动态 token 数

同一进程内，固定设备、核数、模型维度、数据类型、权重布局及 Query 布局后，所有非空 T 共享一个 CATLASS 编译对象。即使 T 从 1 变为 2048、跨越多个分块阈值，或 KV 缓存页数发生变化，也会复用该对象。每次按实际 T 分配输出和临时空间。空输入直接返回空输出，不编译也不启动内核。

若希望首个请求也避开编译开销，可在每个推理进程选定设备、准备好权重后，以任意合法的非空样例预编译一次。下例的 `example_args` 和 `request_args` 均按参数表顺序传入 16 个张量及所需的后续属性，预编译和推理时须使用相同的权重布局与 Query 布局。变更 T 时，需同步调整 `token_x`、`scale_x`、`rope_sin`、`rope_cos`、`cache_index` 的首维，并确保缓存能容纳新的槽号。

```python
from flashinfer.attention.mla_prolog_opt import mla_prolog_opt

mla_prolog_opt(*example_args, backend="catlass_dsl", compile_only=True)  # 返回 None，不写 KV 缓存
outputs = mla_prolog_opt(*request_args, backend="catlass_dsl")          # 可以使用与样例不同的 T
```

未预编译时，首次非空调用触发编译。更换模型维度或切换 ND/NZ、分开/合并输出等会创建独立实例。改变 T 后仍需绑定本次输入地址和工作区。此处的复用范围是 CATLASS 内核，不涵盖上层框架的图编译、图捕获或请求调度。

## 实现方案

### 融合计算与数据流

1. **动态绑定**　Host 按实际长度准备完整的连续存储，通过固定形状的首行视图传入 GM 基址。六个 FP32 归一化常数和两个 INT32 尺寸（实际 T 和缓存槽数）作为运行时标量按值传入，图回放时无需初始化参数张量。Cube 与 Vector 依据这两个值和编译期行宽还原完整视图。Query 量化结果和 scale 的字节视图分别复用各自的输出地址。三路 NZ 权重保持静态二维视图，内核恢复 zN 布局。
2. **输入投影**　一次 C1V2 MIX 启动内，Cube 和 Vector 读取相同的实际 T 选择分块及同步方式。互斥分支复用片上缓冲。MM1、MM2 工作区按实际 Split-K 份数分配，内核将一维存储还原为对应行宽。分 K 时由 Vector 合并 FP32 部分和后归一化。
3. **Query 计算**　Vector 计算 RMSNorm，每 32 个通道量化为 E4M3 和 E8M0 scale。Cube 上投影得到 Qc 和 Qr，再用 BF16 Qc 与 `weight_uk` 相乘。分头流水路径用事件通知 Vector 旋转 Qr，连续行块循环使用三个事件槽。当 `query_layout=1` 时，NoPE 和 RoPE 直接写入 576 维输出的对应区域。
4. **KV 更新**　Vector 归一化 Ckv，按 128 通道分组量化，对 Kr 应用 RoPE。每个有效槽写入 512 字节 FP8 Ckv、128 字节 BF16 Kr 和 16 字节 FP32 scale。

### 动态长度与静态权重

编译对象、启动参数和模型张量描述符分别复用。推理张量没有版本计数时，完整启动参数每次重新绑定。换 T 时按新长度准备工作区、输出和输入视图。已编译内核继续复用。

`_weight_binding` 将模型固定的 K、输出列数和 NZ 步长保留为编译期常量，减少各核在首个矩阵乘前的地址计算。`_prepare_scale_a` 和 `_prepare_scale_b` 在设备上处理二维量化因子，连续的预打包权重因子直接绑定到原存储。`run` 在锁内准备启动参数，通过 TorchNPU 任务队列异步下发。

对于连续的三路 MXFP8 权重、BF16 `weight_uk` 和两路 RMSNorm 的 gamma，`_model_view` 按用途和张量对象保留零拷贝描述符。命中前核对对象身份、地址、形状、步长、类型、设备、存储格式及可用的版本号。推理张量的视图与原张量共享存储，原地写入的值对内核可见。使用弱引用在原张量释放时删除对应条目。非连续张量走原有构造路径，需转换的 scale 和按请求创建的输出不进入该缓存。持续复用同一批权重对象时可节省绑定开销。若每次调用都新建权重对象，无法命中这些条目。

### 按形状分块与片上复用

`_dispatch` 在设备端按实际 T 选择计算路径。下表中的 C 表示启动的 Cube 数，M、N、K 后的数字表示分块大小。三条路径都支持 `query_layout=0/1`。空输入由主机直接返回。

| 模型参数 | 输入投影 | 上投影与吸收 |
| --- | --- | --- |
| DCP，H=7168、R=1536、N=12、D=128 | T≤256 时两路 Split-K。T≤128 时，若 MM1 用 N192 能减少总轮数，则从 N128 切换到 N192 | 按 T 选 M32、64、128、256。T≤256 且 C≥12 时最多两轮 |
| LTP，H=7168、R=1536、N=96、D=128 | T≤256 时两路 Split-K，MM1 在 T≤64 时用 K256 与 K192 两个 L0 槽，在 T=65–128 时用两个 K256 槽 | T≤32 时六个 Q 面板常驻 L0A，T≤64 时 Q 在 L1 复用。T=65–128 时缓存六个 K256 面板。T>128 使用 M256 |
| D192，D=192、KV 维度为 512 | T≤8 且 H 为 1024 的倍数、R 为 256 的倍数时，MM1 使用 Split-K。其余 T≤128 走常规 Decode 分块。T>128 且 4N>C 时使用 M256 | T≤128 时逐头衔接 MM3 和 MM4，T=65–80 分开存放两者的 L0C 结果。T>128 时按可用并行度选择按头复用 Wuk 或按行和列分块 |

**核数与任务分配**。Cube 和 Vector 按实际核数跨步分配任务。短序列下，D192 在 N=2C 时展开两轮，LTP 在 N=3C 时展开三轮。DCP 在 C≥12 时按需等待前两轮。C≤12 且 T≤128 时，每头的所有行可由同一 Cube 处理，T≤64 时用 M64，65≤T≤128 时用 M128，减少重复搬运权重。其余分头流水使用三个循环事件槽，尾轮只等待有效任务。DCP 和 LTP 在 T>256 时也使用循环事件槽。DCP 在 T≤128 时两路投影的任务总数为 30 或 22，选择条件为 `ceil(22/C) < ceil(30/C)`。例如 C=28 时由两轮缩至一轮，C=36 时保留原分块。

**D192 的形状约束**。使用接口允许的 H、R 和头数，无需指定完整模型组合。MM1、MM2 的 K 分块在常规 Decode 时为 512，在长序列时为 256，MM3 的 K 分块为 256。遇到非完整 K 块时，相应投影按有效长度搬运。当 T>128 且 4N≤C 时，每头的 512 列拆成四个 128 列块仍可在一轮内分配，因此采用通用的行列分块，避免仅 N 个 Cube 承担 MM4。其余长序列按头复用 Wuk，64 头使用整行 RoPE，其他头数按头和行分块。按头调度且 T=904 时，每个 Cube 按相邻两轮配对，仅在确有下一头时预取其 Wuk。

批量输入的 T 是各请求本次新增 token 数之和。历史 KV 长度影响缓存容量和槽位映射，调用方通过 `cache_index` 指定写入位置。多 token 预测同样按实际新增行数展开。分配大批次时应同时计入 Query、缓存和中间张量的显存用量。

### Cube 与 Vector 流水

以 32 个 Cube、H=7168、R=1536、N=96、D=128、T=32、B=8 为例，MM1 的 1536 列按 128 列分为 12 块，MM2 的 576 列按 192 列分为 3 块。两者均将 K=7168 平分为两段。`_mx_tiles` 将 MM1 的 24 个任务分配给 Cube 0–23，将 MM2 的 6 个任务分配给 Cube 24–29。两路可并行执行，各自的两个 FP32 部分和写入不同区域。

在该组模型参数下，当 T≤64 时，参与 MM1 的每个 Cube 处理 128 列、K=3584。GM 到 L1 保留四次 K896 搬运。每个 K896 面板在 L0 按 K256、K192、K256、K192 的顺序计算。两块 B 数据分别占 32 KiB、24 KiB，各自配有就绪和释放事件。MTE1 可以在 Cube 计算当前块时装入下一块，缩短 MMAD 之间的等待。MX scale 随数据按 8 组和 6 组切分。MM2 仍按 192 列、K256 计算。

以下以 32 个 Cube 上的 LTP 和 H=6144、R=2048、N=64、D=192 为例，说明 `_schedule` 如何交叠计算和数据搬运。

- **提前启动 Query 归一化**。Vector 在投影期间准备 gamma 与归一化参数。对 N=96（T≤128）和 N=64（T≤64 或 T>128）两组输入，Cube 在 MM1 的 Fixpipe 写回完成后通过 `cq_for_norm` 通知 Vector。此时 Query 分支即可处理部分和及 RMSNorm，无需等到 MM2 写回完成。
- **分开通知 Query 和 KV 就绪**。N=96 且 T≤128 时，用 `norm_ready` 和 `ckv_ready` 分别标记 Query 量化和 KV 投影完成。Cube 在等待 Query 量化结果前就把 MM3 的首块权重和 scale 搬入 L1。MM3 写回时，先将 Qc 交给 MM4，再写出 Qr 并通知 Vector 处理 RoPE。
- **重叠 KV 更新与上投影**。MM2 与 Query 量化都完成后，Vector 处理 KV 的归一化、RoPE 和缓存更新，Cube 同时执行 MM3。分头路径按就绪事件交接 Qr，Vector 旋转 Qr 时，Cube 可继续执行 MM4。Fixpipe 和 Vector 各自写入最终位置，合并输出无需单独拼接。
- **预取下一头权重**。对 N=96（T≤128）和 N=64（T≤8 或 65≤T≤128）两组输入，Cube 在当前头的吸收计算和写回期间预取下一头的 MM3 权重及 scale。N=64 且 T>128 时，多个行块复用同一头的 MM4 BF16 权重，减少从 GM 重复读取权重的次数。
- **均衡多核任务**。对于 N=64 的配置，T=129–512 时，MM1 按 192 列切分，与 MM2 合计每 256 行产生 14 个任务。T=769–1024 时，MM1 按 256 列切分，32 个任务占满第一轮。MM2 按 96 列切分，将 24 个任务分配给第二轮，与 Query 归一化重叠。

## 动态版本验证

当前接口的数值验证方法见[单元测试](../../../../docs/operators/attention/mla_prolog_opt.md#数值验证)。在 Ascend 950DT 上，将当前公共入口与迁移前的 `run` 逐例对照，57 条 NZ 记录的七项输出均逐字节相同。固定模型和布局后，每组只使用一个编译产物。

| H | R | N | D | `query_layout` | NZ 记录数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7168 | 1536 | 12 | 128 | 0 | 18 |
| 7168 | 1536 | 96 | 128 | 1 | 23 |
| 6144 | 2048 | 64 | 192 | 0 | 16 |

以下边界验证和[变长调用开销](#变长调用开销)保留迁移前的历史结果。当前公共接口的 57 条实测数据见[动态版本实测性能](#动态版本实测性能)。

Ascend 950DT 上的 38 条基础用例、原 56 条 NZ 测试记录和 84 次变长边界调用通过精度检查。N=12 和 N=64 时均以 T=1 预编译，N=96 时以 T=32 预编译，每组只调用一次 `tla.compile`。测试覆盖空输入、跨分块阈值、长度回切、负索引、非连续缓存和 ND/NZ 权重。后续新增的 N=96、T=36、B=9 用例也通过了七项返回值和未写入缓存槽位的检查。

H=6144、R=2048、N=64、D=192 时，在空编译缓存下以 T=1 预编译，用时 13.37 秒。随后依次调用 T=1、6、80、129、904、2048、6，未再次编译，内核文件和修改时间保持不变。此处只计 `tla.compile`，未计入模块导入与模板准备。建议在模型加载阶段预编译。

此前在相同模型参数下额外测试 T=2048 的随机输入时，有一组的归一化绝对最大值接近 2。设备和 PyTorch 参考对该组给出了相邻的 E8M0 指数，导致 Query 量化值和 scale 超出逐项阈值。当时两版在这条输入上的七项返回值逐字节一致。本轮没有重跑该随机输入。本次性能测试未包含这条额外输入。

## 变长调用开销

以下对比迁移前两版的调用开销，模型参数与[动态版本验证](#动态版本验证)表中相同。每组固定模型，预编译后按正序和反序轮换 8 个 T，逐次调用 `run()` 并同步设备。每版每组共 1,920 次计时，表中为单次平均耗时，包含 Python 参数绑定与设备执行，不含输入准备和编译。普通张量与 `torch.inference_mode()` 分开测试。两组权重测试交替使用数值相同、存储地址不同的模型张量。此项测试只覆盖算子调用，模型整体吞吐还取决于调度和其他算子。

| H | N | 模式 | 对照版本（µs） | 优化版本（µs） | 耗时降幅 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 7168 | 96 | 普通张量 | 887.17 | 742.92 | 16.26% |
| 7168 | 96 | 推理模式 | 1002.28 | 876.45 | 12.55% |
| 7168 | 12 | 普通张量 | 886.07 | 741.24 | 16.34% |
| 7168 | 12 | 推理模式 | 1005.93 | 881.64 | 12.36% |
| 6144 | 64 | 普通张量 | 954.57 | 812.53 | 14.88% |
| 6144 | 64 | 推理模式 | 1133.39 | 1004.42 | 11.38% |
| 7168 | 96 | 交替使用两组权重 | 863.90 | 718.46 | 16.84% |

- H=7168、N=96 时，T 序列为 1、32、64、96、128、256、512、33。
- H=7168、N=12 时，T 序列为 1、7、32、64、128、129、256、512。
- H=6144、N=64 时，T 序列为 1、6、20、60、100、512、904、2048。

固定输入重复调用时，原有启动参数已可复用。在 H=7168、N=96、T≤128 的 18 条记录上，5 轮同步测试的平均耗时从 116.43 µs 变为 116.33 µs，差异小于轮间波动。

## 动态版本实测性能

在 Ascend 950DT 上通过 `mla_prolog_opt(..., backend="catlass_dsl")` 复测 57 条 NZ 记录。对标实现为 CANN 9.3 `MlaPrologV3` 和 cannbot-dsl 0.8.4 `quant_mla_prolog`。T 为总 token 数，B 为映射分页 KV 缓存的请求数。

- **设备耗时**取每条记录 64 次调用的中位数，包括对齐 Query 输出布局时 CANN 的拼接或 cannbot-dsl 的拆分。CATLASS Python 在 55 条记录中同时快于两者。对 57 条记录等权平均后，设备耗时为 96.216 µs，较 CANN 降低 45.78%，较 cannbot-dsl 降低 37.17%。
- **同步调用耗时**包括 Python 接口、主机调度和设备同步。CATLASS Python 在 9 条记录中同时快于两者，详见[同步调用耗时](#同步调用耗时)。
- 本次 CATLASS Python 的 57 条记录均通过七项返回值及未写入缓存槽位检查。两种对标实现的 Query 和量化结果与本次参考计算存在差异，表中数据仅用于性能比较。

指标计算使用同型号设备的统一标定值。下式中 t 为对齐后的设备耗时（秒），U 为 `N × (D + 64)`。

- MFU 统计四次矩阵乘。`F_MX = 2T × (H×R + H×576 + R×U)`，`F_BF16 = 2T × N×D×512`。`MFU = (F_MX / 857.36e12 + F_BF16 / 430.72e12) / t`。
- 有效 MBU 按逻辑输入与必要输出的字节数计算，`MBU = 必需读写字节数 / (3.260274e12 × t)`。每次调用的权重和输入各计一次，缓存仅计有效写入的槽位，排除中间结果和重复搬运。Qnorm 关闭时不计其输出及 scale 字节数。
- 相对提升按 `(对标耗时 − CATLASS Python 耗时) / 对标耗时 × 100%` 计算，负值表示耗时增加。利用率和提升百分比均在耗时舍入前计算。

### H=7168、R=1536、N=12、D=128、`query_layout=0`

18 条记录的设备耗时均低于两个对标值。

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 14.692 | 0.32% | 43.56% | 17.602 | 16.53% | 25.017 | 41.27% |
| 1 | 64 | 14.726 | 0.32% | 43.45% | 17.627 | 16.46% | 24.895 | 40.85% |
| 7 | 8 | 15.218 | 2.17% | 42.33% | 18.176 | 16.27% | 26.736 | 43.08% |
| 32 | 1 | 17.861 | 8.46% | 37.09% | 20.921 | 14.62% | 29.071 | 38.56% |
| 32 | 64 | 17.659 | 8.56% | 37.51% | 21.019 | 15.99% | 29.084 | 39.28% |
| 64 | 1 | 20.250 | 14.92% | 33.86% | 25.689 | 21.17% | 35.957 | 43.68% |
| 64 | 8 | 20.277 | 14.90% | 33.82% | 25.539 | 20.61% | 36.075 | 43.79% |
| 64 | 64 | 20.360 | 14.84% | 33.68% | 25.873 | 21.31% | 36.197 | 43.75% |
| 128 | 1 | 26.974 | 22.41% | 27.15% | 35.928 | 24.92% | 39.302 | 31.37% |
| 128 | 16 | 26.870 | 22.50% | 27.25% | 35.877 | 25.11% | 38.974 | 31.06% |
| 128 | 64 | 26.837 | 22.52% | 27.29% | 35.984 | 25.42% | 39.273 | 31.67% |
| 129 | 7 | 32.332 | 18.84% | 22.67% | 47.377 | 31.76% | 45.980 | 29.68% |
| 256 | 1 | 41.464 | 29.16% | 19.91% | 65.847 | 37.03% | 47.657 | 13.00% |
| 256 | 32 | 41.608 | 29.05% | 19.84% | 65.614 | 36.59% | 47.791 | 12.94% |
| 256 | 64 | 41.677 | 29.01% | 19.80% | 65.608 | 36.48% | 47.989 | 13.15% |
| 511 | 63 | 68.547 | 35.20% | 14.75% | 125.049 | 45.18% | 75.200 | 8.85% |
| 512 | 1 | 68.275 | 35.41% | 14.82% | 125.000 | 45.38% | 74.592 | 8.47% |
| 512 | 64 | 68.416 | 35.34% | 14.79% | 124.877 | 45.21% | 74.899 | 8.66% |

### H=7168、R=1536、N=96、D=128、`query_layout=1`

23 条记录的设备耗时均低于两个对标值。T≤128 的 19 条记录中有 8 条 MBU 达到 80%。

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 19.254 | 0.68% | 91.63% | 27.516 | 30.03% | 31.520 | 38.92% |
| 1 | 24 | 19.302 | 0.68% | 91.40% | 27.586 | 30.03% | 31.510 | 38.74% |
| 1 | 64 | 19.266 | 0.68% | 91.57% | 27.611 | 30.22% | 31.765 | 39.35% |
| 32 | 1 | 22.391 | 18.66% | 83.91% | 33.838 | 33.83% | 34.281 | 34.69% |
| 32 | 8 | 23.281 | 17.95% | 80.70% | 33.733 | 30.99% | 35.271 | 33.99% |
| 32 | 24 | 21.736 | 19.22% | 86.43% | 36.401 | 40.29% | 34.356 | 36.73% |
| 32 | 64 | 22.294 | 18.74% | 84.27% | 34.764 | 35.87% | 34.730 | 35.81% |
| 33 | 7 | 22.463 | 19.18% | 83.80% | 36.362 | 38.22% | 36.534 | 38.51% |
| 36 | 9 | 24.219 | 19.41% | 78.18% | 38.228 | 36.65% | 38.734 | 37.47% |
| 64 | 1 | 27.006 | 30.94% | 73.94% | 42.008 | 35.71% | 40.514 | 33.34% |
| 64 | 16 | 26.000 | 32.14% | 76.80% | 44.750 | 41.90% | 38.947 | 33.24% |
| 64 | 64 | 26.541 | 31.49% | 75.24% | 44.319 | 40.11% | 40.058 | 33.74% |
| 96 | 1 | 31.183 | 40.20% | 67.83% | 56.254 | 44.57% | 49.865 | 37.47% |
| 96 | 24 | 31.248 | 40.11% | 67.69% | 53.555 | 41.65% | 52.371 | 40.33% |
| 96 | 64 | 31.585 | 39.69% | 66.97% | 53.693 | 41.17% | 51.856 | 39.09% |
| 127 | 24 | 34.316 | 48.32% | 64.98% | 65.701 | 47.77% | 52.861 | 35.08% |
| 128 | 1 | 35.201 | 47.48% | 63.45% | 64.062 | 45.05% | 53.845 | 34.63% |
| 128 | 32 | 34.557 | 48.36% | 64.63% | 64.450 | 46.38% | 54.261 | 36.31% |
| 128 | 64 | 34.764 | 48.08% | 64.25% | 64.963 | 46.49% | 53.320 | 34.80% |
| 256 | 16 | 68.633 | 48.70% | 39.43% | 120.490 | 43.04% | 74.679 | 8.10% |
| 511 | 63 | 128.899 | 51.76% | 28.31% | 240.505 | 46.40% | 146.010 | 11.72% |
| 512 | 1 | 128.469 | 52.04% | 28.43% | 241.512 | 46.81% | 145.877 | 11.93% |
| 512 | 64 | 128.872 | 51.88% | 28.34% | 242.581 | 46.87% | 145.994 | 11.73% |

### H=6144、R=2048、N=64、D=192、`query_layout=0`

#### T=1、6、904、2048

5 条记录中有 4 条的设备耗时低于两个对标值。Qnorm 表示调用方是否需要 `query_norm` 和 `dequant_scale_q_norm`。关闭时测试侧丢弃这两项，CATLASS Python 仍执行完整计算并返回七元组。

| T | Qnorm | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 开启 | 22.256 | 0.65% | 88.06% | 24.538 | 9.30% | 34.007 | 34.55% |
| 6 | 开启 | 23.428 | 3.72% | 84.20% | 25.139 | 6.81% | 35.279 | 33.59% |
| 6 | 关闭 | 25.218 | 3.45% | 78.21% | 25.077 | -0.57% | 35.304 | 28.57% |
| 904 | 开启 | 196.374 | 66.79% | 21.70% | 374.111 | 47.51% | 305.151 | 35.65% |
| 2048 | 开启 | 398.144 | 74.64% | 18.03% | 798.612 | 50.15% | 695.563 | 42.76% |

#### B=1，T=512、1024、2048、4096、8192

单个请求连续写入分页 KV 缓存。T=2048 与上一表的输入规格相同，分两次独立测量。5 条记录的设备耗时均低于两个对标值，其中 1 条 MFU 达到 75%。T=4096 的 MFU 接近该阈值，主测为 74.92%，复测为 75.34%。

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 119.428 | 62.20% | 27.32% | 202.812 | 41.11% | 166.572 | 28.30% |
| 1024 | 1 | 211.185 | 70.35% | 21.63% | 403.478 | 47.66% | 325.725 | 35.16% |
| 2048 | 1 | 397.832 | 74.69% | 18.04% | 807.948 | 50.76% | 689.554 | 42.31% |
| 4096 | 1 | 793.220 | 74.92% | 15.63% | 1554.583 | 48.98% | 1362.285 | 41.77% |
| 8192 | 1 | 1556.664 | 76.36% | 14.67% | 3093.636 | 49.68% | 2718.525 | 42.74% |

#### B=T，T=1、20、40、60、80、100

每个请求写入一个 token，分别占用一个缓存页。6 条记录中有 5 条的设备耗时低于两个对标值，1 条 MBU 达到 70%。

| T | B | CATLASS Python 耗时（µs） | CATLASS Python MFU | CATLASS Python MBU | CANN 耗时（µs） | 相对 CANN 提升 | cannbot-dsl 耗时（µs） | 相对 cannbot-dsl 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 23.847 | 0.61% | 82.19% | 24.648 | 3.25% | 33.785 | 29.42% |
| 20 | 20 | 28.961 | 10.02% | 69.35% | 27.664 | -4.69% | 37.963 | 23.71% |
| 40 | 40 | 30.345 | 19.13% | 67.87% | 31.508 | 3.69% | 41.005 | 26.00% |
| 60 | 60 | 33.889 | 25.69% | 62.27% | 35.290 | 3.97% | 44.596 | 24.01% |
| 80 | 80 | 36.326 | 31.95% | 59.50% | 44.062 | 17.56% | 59.261 | 38.70% |
| 100 | 100 | 41.692 | 34.80% | 53.06% | 47.964 | 13.08% | 61.037 | 31.69% |

同卡独立复测时，T=20 和 T=40 的 CATLASS Python 与 CANN 耗时排序发生变化。T=20 分别为 27.211 和 28.974 µs，T=40 分别为 32.162 和 31.602 µs。表格和汇总统一使用首轮完整测量的结果。

### 同步调用耗时

关闭 profiler，逐次测量从调用接口到设备同步完成的时间。每条记录取 64 次的算术平均值，各组按记录等权平均。短序列中主机调用开销占比较高，设备耗时的优势不一定能转化为相同的同步调用收益。

| H | N | T、B 或输出条件 | 记录数 | CATLASS Python（µs） | CANN（µs） | cannbot-dsl（µs） |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 7168 | 12 | T=1–512 | 18 | 221.981 | 144.116 | 1770.312 |
| 7168 | 96 | T=1–512 | 23 | 233.696 | 177.910 | 1733.010 |
| 6144 | 64 | T=1、6、904、2048，含两种 Qnorm 设置 | 5 | 332.525 | 355.065 | 1894.710 |
| 6144 | 64 | B=1，T=512–8192 | 5 | 819.095 | 1323.761 | 2683.629 |
| 6144 | 64 | B=T，T=1–100 | 6 | 232.944 | 132.720 | 1797.076 |
| 合计 | — | 全部记录等权平均 | 57 | 289.938 | 278.534 | 1849.105 |

## 性能测试流程

1. 准备 Ascend 950 设备及匹配的 CANN、PyTorch、torch_npu 和 CATLASS Python 环境，按[调用说明](#调用说明)导入 `mla_prolog_opt`。
2. 按各表列出的模型维度、T 和 B 构造输入。N=12 或 N=64 时设置 `query_layout=0`，分开输出 Query 的 NoPE 和 RoPE。N=96 时设置 `query_layout=1`，沿末轴合并输出。固定随机种子、输入、NZ 权重和缓存索引，为各实现分配独立的 KV 缓存。
3. 每组固定模型与布局，先用一个非空 T 调用 `compile_only=True`，再切换不同的 T 和缓存容量。核对七项输出及未写入的槽位，检查每组只复用一个编译产物。关闭 Qnorm 时，CATLASS Python 仍计入生成这两项输出的开销。
4. 同一用例的三种实现使用同一张卡，各预热 10 次。在 profiler 关闭时交替测量同步调用。另用 torch_npu profiler 采集设备任务，每个实现连续调用 8 次再轮换，正序和逆序各采集 32 次。按调用合计主内核与布局对齐任务的耗时，再计算中位数。两次测量均排除输入生成、权重格式转换和首次编译。
5. 按相同的算力和带宽标定值计算 MFU、有效 MBU，并用对齐后的设备耗时计算相对提升。
