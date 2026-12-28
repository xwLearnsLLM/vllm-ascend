# mla_prolog_950

DeepSeek V4.1 定制的 MXFP8 MLA 推理前处理算子，一次 launch 完成 QA/KV 投影、QA 的 RMSNorm 与 MXFP8 风格动态量化、QB 投影、partial RoPE 及分页 KV cache 原地写回。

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
from flashinfer.deepseek_v4_1 import mla_prolog_950

q_out, qr_out, descale_qr_out = mla_prolog_950(
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    norm_eps=1e-6,
    backend=None,
    kernel_id=None,
)
```

### 加载时准备权重

所有 T 和核数共用同一套连续 ND 权重与缩放因子。已有输入满足下方的形状、类型和存储要求时，可以沿用原调用。需要整理检查点张量时，在加载每一层时调用一次以下接口。

```python
from flashinfer.deepseek_v4_1 import mla_prolog_950, prepare_mla_prolog_950_weights

# 在加载阶段保存返回的六个张量。已符合要求的张量会原样返回。
weights = prepare_mla_prolog_950_weights(
    wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv
)

# 在每次前向计算中复用同一个 weights。这里假定权重已经位于目标 NPU。
q_out, qr_out, descale_qr_out = mla_prolog_950(
    x, descale_x, *weights, norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
)
```

- 六个输入应位于同一个 CPU 或同一张 NPU 上。接口返回同设备、按传参顺序排列的六个张量。若在 CPU 上整理，加载阶段还需把结果移到目标 NPU。
- 可传入参数表中的 FP8 类型或已量化的原始 `uint8` 字节。缩放因子还可传入二维的 `[输出通道数, 输入通道数 // 32]`。接口按字节解释数据，保留逻辑顺序，不做量化。旧内核私有的 NZ 分块缓存不能当作 ND 输入。
- 非连续、有存储偏移或需要格式转换的输入可能在加载时分配新存储。模型应持有转换结果，及时释放用不到的旧引用。
- 前向调用直接读取这六个张量，在 L1 内按计算分块排布。运行时不会拼接、重排或缓存整层权重。图回放期间须保持六个输入的地址有效，替换底层存储后需重新捕获。

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。固定维度符号的取值见“符号与常量”。

**MXFP8 输入与权重的反量化。** 对长度为 $L$ 的向量 $z$ 与形状为 `[*, L/(PAIR*MX), PAIR]` 的 E8M0 scale $s$，令第 $g$ 个 $MX$ 通道组的 E8M0 指数字节为 $e_g=\mathrm{uint8}(s_{\cdot,\lfloor g/PAIR\rfloor,g\bmod PAIR})$，定义

$$
\operatorname{deq}(z,s)_j=\operatorname{dequant}_{\mathrm{e4m3}}(z_j)\cdot 2^{e_{\lfloor j/MX\rfloor}-E8B},\qquad 0\le j<L.
$$

按该定义分别反量化激活与权重，得到 $\tilde X\in\mathbb{R}^{T\times H}$、$\tilde W_{qa}\in\mathbb{R}^{R\times H}$、$\tilde W_{kv}\in\mathbb{R}^{H_{ckv}\times H}$ 与 $\tilde W_{qb}\in\mathbb{R}^{U\times R}$。

**QA/KV 投影与 RMSNorm。** 对长度为 $L$ 的向量 $z$、affine 权重 $\gamma$ 和 $\epsilon$，RMSNorm 定义为

$$
\operatorname{RMSNorm}(z;\gamma,\epsilon)=b\left(z\odot\gamma\left(\frac{1}{L}\sum_{j=0}^{L-1}z_j^2+\epsilon\right)^{-1/2}\right).
$$

两路投影及 QA 的 RMSNorm 为：

$$
A=b\left(\tilde X\tilde W_{qa}^{T}\right),\qquad
Q_r=\operatorname{RMSNorm}(A;\mathrm{norm\_weight\_qr},\epsilon),
$$

$$
V_0=b\left(\tilde X\tilde W_{kv}^{T}\right),\qquad
V=\operatorname{RMSNorm}(V_0;\mathrm{norm\_weight\_kv},\epsilon).
$$

两路 RMSNorm 共用 `norm_eps` 给出的 $\epsilon$。RMSNorm 后的 BF16 中间值仅用于量化。

**QR 的动态 MXFP8 量化与 Q-B 投影。** 对 $Q_r$ 的第 $t$ 行按每 $MX$ 通道分组，第 $g$ 组峰值 $p_{t,g}=\max_{j\in g}|Q_{r,t,j}|$，E8M0 指数与量化值定义为：

$$
e^{qr}_{t,g}=\left\lceil \log_2\left(\frac{\max(p_{t,g},10^{-4})}{F8}\right)\right\rceil+E8B,
$$

$$
Q^q_{r,t,j}=\operatorname{cast}_{\mathrm{e4m3}}\left(\operatorname{clip}\left(Q_{r,t,j}\cdot 2^{E8B-e^{qr}_{t,\lfloor j/MX\rfloor}},-F8,F8\right)\right).
$$

`qr_out` 返回 Q-B 投影使用的 $Q^q_r$，`descale_qr_out` 输出为 $e^{qr}$ 对应的 E8M0 字节张量。按上述规则反量化 $Q^q_r$ 与 $W_{qb}$ 后完成 Q-B 投影：

$$
Q_0=b\left(\tilde Q_r\tilde W_{qb}^{T}\right)\in\mathbb{R}^{T\times U},
$$

再将 $Q_0$ 按每个 head 的 $D$ 维重排为 $[T,N,D]$。

**Partial RoPE。** 对每个 head 向量的最后 $Dr$ 维，以相邻偶、奇通道为一对；前 $D-Dr$ 维保持不变。对第 $t$ 个 token 和 $0\le j<Dr/2$：

$$
\begin{aligned}
\rho_t(z)_{D-Dr+2j}&=b\left(z_{D-Dr+2j}\cos_{t,2j}-z_{D-Dr+2j+1}\sin_{t,2j}\right),\\
\rho_t(z)_{D-Dr+2j+1}&=b\left(z_{D-Dr+2j}\sin_{t,2j+1}+z_{D-Dr+2j+1}\cos_{t,2j+1}\right).
\end{aligned}
$$

对每个 Q head 执行 $\rho_t$ 得到 `q_out` $\in\mathbb{R}^{T\times N\times D}$；对 KV 向量执行 $\rho_t$ 得到 $K_t=\rho_t(V_t)\in\mathbb{R}^{D}$。

**KV cache 量化写回。** 对每个 token 的 $K_t$ 按 MXFP8 规则做 $MX$ 通道分组量化，得到 `Hckv` 字节 E4M3FN payload 与 `Hckv/MX` 字节 E8M0 scale，拼成 `KV_ROW` 字节记录。若 `cache_index[t]` 为扁平槽位号 $u=pB+b$ 且 $0\le u<PB$，则原地写入

$$
\mathrm{kv\_cache}[p,b,0,:]\leftarrow \operatorname{record}(K_t).
$$

负值或越界槽位跳过该 token 的写回；未被寻址的 cache 行保持原值。`kv_cache` 支持页间 padding：当 `stride(0) > B * KV_ROW` 时，逻辑槽位 `u` 的字节偏移为 `(u // B) * stride(0) + (u % B) * KV_ROW`，页内各行仍按 `KV_ROW` 连续排列。

**伪代码如下：**

```text
def mla_prolog_950(x, descale_x, wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
                   norm_weight_qr, norm_weight_kv, rope_sin, rope_cos, cache_index, kv_cache,
                   *, norm_eps=1e-6, backend=None, kernel_id=None):
    xd = dequant_mxfp8(x, descale_x)
    qa = b(xd @ dequant_mxfp8(wqa, descale_wqa).T)
    kv = b(xd @ dequant_mxfp8(wkv, descale_wkv).T)
    qr = rmsnorm(qa, norm_weight_qr, norm_eps)
    qr8, descale_qr_out = quant_mxfp8(qr)
    q_out = b(dequant_mxfp8(qr8, descale_qr_out) @ dequant_mxfp8(wqb, descale_wqb).T)
    q_out = rope(q_out, rope_sin, rope_cos)
    kv = rope(rmsnorm(kv, norm_weight_kv, norm_eps), rope_sin, rope_cos)
    kv8, kv_scale = quant_mxfp8(kv)
    write_cache(kv_cache, cache_index, kv8, kv_scale)
    return q_out, qr8, descale_qr_out
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token 总数 | 由 `x.shape[0]` 推导，正整数 |
| `P` | `kv_cache` 页数 | 正整数 |
| `B` | 每页可容纳的 token 槽位数 | 正整数 |
| `H` | 隐藏层维度 | 常量 `5120` |
| `R` | Query 压缩维度（Q-LoRA） | 常量 `1280` |
| `Hckv` | KV 压缩维度 | 常量 `512` |
| `N` | Q head 数 | 常量 `64` |
| `D` | 每 head 维度 | 常量 `512` |
| `Dr` | 每 head RoPE 维度 | 常量 `64` |
| `U` | Q 上投影输出宽度 | `N × D = 32768` |
| `MX` | 每组 E8M0 scale 覆盖的通道数 | 常量 `32` |
| `PAIR` | 相邻两个 E8M0 字节的打包宽度 | 常量 `2` |
| `F8` | E4M3FN 最大有限值 | 常量 `448` |
| `E8B` | E8M0 指数偏置 | 常量 `127` |
| `KV_ROW` | 分页 KV 每槽字节数 | `Hckv + Hckv/MX = 528` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, H]` | float8_e4m3fn | ND | 已量化的 token 激活 |
| `descale_x` | `[T, H/(PAIR*MX), PAIR]` | float8_e8m0fnu | ND | 激活 scale；每 `MX` 通道一个 E8M0 字节，按 `PAIR` 个通道成对打包 |
| `wqa` | `[R, H]` | float8_e4m3fn | ND | QA 投影权重 |
| `wqb` | `[U, R]` | float8_e4m3fn | ND | QB 投影权重 |
| `wkv` | `[Hckv, H]` | float8_e4m3fn | ND | KV 投影权重 |
| `descale_wqa` | `[R, H/(PAIR*MX), PAIR]` | float8_e8m0fnu | ND | QA 权重 scale |
| `descale_wqb` | `[U, R/(PAIR*MX), PAIR]` | float8_e8m0fnu | ND | QB 权重 scale |
| `descale_wkv` | `[Hckv, H/(PAIR*MX), PAIR]` | float8_e8m0fnu | ND | KV 权重 scale |
| `norm_weight_qr` | `[R]` | bfloat16 | ND | QR 分支的 RMSNorm 权重 |
| `norm_weight_kv` | `[Hckv]` | bfloat16 | ND | KV 分支的 RMSNorm 权重 |
| `rope_sin` | `[T, 1, 1, Dr]` | float32 | ND | 尾部 RoPE 的 sin 表 |
| `rope_cos` | `[T, 1, 1, Dr]` | float32 | ND | 尾部 RoPE 的 cos 表 |
| `cache_index` | `[T]` | int64 | ND | 扁平缓存槽位号；负值和越界值跳过该 token 的缓存写回 |
| `kv_cache` | `[P, B, 1, KV_ROW]` | float8_e4m3fn | ND | 分页 KV cache；每槽先存 `Hckv` 字节 E4M3FN payload，再存 `Hckv/MX` 字节 E8M0 scale 原始字节；页内行连续，页间距可为 padding |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q_out` | `[T, N, D]` | bfloat16 | ND | 尾部完成 RoPE 的 Q；底层缓冲按 16 行对齐，返回切片只包含有效行 |
| `qr_out` | `[T, R]` | float8_e4m3fn | ND | Q-B 投影使用的量化 QR，配合下方 scale 直接用于融合 Indexer |
| `descale_qr_out` | `[T, R/MX]` | float8_e8m0fnu | ND | 每 `MX` 通道一个 E8M0 QR scale |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `norm_eps` | float64 | `1e-6` | 须为有限正数 |
| `backend` | str | `None` | 仅限关键字；指定执行后端 |
| `kernel_id` | str | `None` | 仅限关键字；指定具体 kernel ID |

## 约束说明

- 输入、输出必须位于同一 NPU；除 `kv_cache` 外，所有张量必须连续且存储偏移为 `0`。
- `x` 必须为 `[T, H]` 且 `T > 0`；所有输入张量的 dtype 与形状必须与参数表一致。
- `kv_cache` 的页内行必须连续（`stride(3) == 1`；`B > 1` 时 `stride(1) == KV_ROW`），页步长在 `P > 1` 时须满足 `stride(0) >= B * KV_ROW`，可大于最小行跨度以容纳页间 padding，并允许非零 `storage_offset` 以支持共享 KV 池的多层切片。
- `T`、`P`、`B` 为正整数；`cache_index` 中负值和越界值跳过该 token 的写回，同一调用内有效槽位须互不重复。
- `kv_cache` 不得与任何只读输入共享存储；使用同一缓存槽位的跨流调用由调用方排序。
- 4 维张量在 TorchNPU 上默认标注为 NCHW（format 0），本算子同时接受该标注与显式 ND；其余维度为 ND。
- `norm_eps` 须为有限正数，否则报 `ValueError`。
