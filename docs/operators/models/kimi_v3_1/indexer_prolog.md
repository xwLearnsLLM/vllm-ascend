# indexer_prolog

Kimi V3.1 decode 阶段的 `indexer_prolog` 融合算子。一次调用完成 K/weights 合并投影、MXFP8 Q 投影、Q/K Hadamard 与 FP8 动态量化，以及 K 分支的分页 FP8 cache 写回。

**支持模型：**

- Kimi V3.1（模型标识：`kimi_v3_1`）

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

## 接口

```python
from flashinfer.kimi_v3_1 import indexer_prolog

q_fp8, q_scale, weights = indexer_prolog(
    hidden_states,
    wk_weights,
    q_c,
    q_c_scale,
    wqb_weights,
    wqb_weights_scale,
    ln_w,
    ln_b,
    hadamard,
    k_cache,
    k_scale_cache,
    slots,
    *,
    weights_dtype="bfloat16",
    output_dtype="float8_e4m3fn",
    wqb_layout="auto",
    validate_slots=False,
    synchronize=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口为 `flashinfer.kimi_v3_1.indexer_prolog`，不会导出到 `flashinfer` 顶层或通用 `attention` 命名空间。`out`、`backend`、`kernel_id` 由框架统一提供，分别用于传入预分配输出、选择后端和指定实现。

## 功能说明

### 计算公式

以下公式按逻辑张量形状描述。记 $\operatorname{dequant}_{\mathrm{e4m3}}(\cdot)$ 为 E4M3FN 反量化，$\operatorname{scale}_{\mathrm{e8m0}}(\cdot)=2^{s-127}$ 为 E8M0 指数还原，$\operatorname{cast}_{d}(\cdot)$ 表示物化为 dtype $d$，矩阵乘与归约均使用 FP32 累加。

**1. K/weights 合并投影。** 对 $0\le t<T$、$0\le n<160$：

$$
\mathrm{kw}_{t,n}
=\operatorname{cast}_{\mathrm{bf16}}
\left(\sum_{k=0}^{7167}\mathrm{hidden}_{t,k}\cdot \mathrm{wk}_{n,k}\right).
$$

其中前 128 维进入 K 分支，后 32 维作为 weights 输出：

$$
\mathrm{weights}_{t,i}
=\operatorname{cast}_{\mathrm{weights\_dtype}}
(\mathrm{kw}_{t,128+i}),\qquad 0\le i<32.
$$

**2. MXFP8 Q 投影。** `q_c` 与 `wqb_weights` 均为 E4M3FN 权重，`q_c_scale` 与 `wqb_weights_scale` 为沿 K 维每 32 个元素一组的 E8M0 scale。配对 scale 存储先按逻辑 group 顺序展开，再约束到 1536 维对应的 48 个 group：

$$
\tilde q_{t,k}
=\operatorname{dequant}_{\mathrm{e4m3}}(q\_c_{t,k})\cdot
\operatorname{scale}_{\mathrm{e8m0}}(s^{q}_{t,\lfloor k/32\rfloor}),
$$

$$
\tilde w_{n,k}
=\operatorname{dequant}_{\mathrm{e4m3}}(wqb_{n,k})\cdot
\operatorname{scale}_{\mathrm{e8m0}}(s^{w}_{n,\lfloor k/32\rfloor}).
$$

将 $n\in[0,4096)$ 还原为 head 维与 128 维特征后：

$$
\mathrm{q\_lin}_{t,h,d}
=\operatorname{cast}_{\mathrm{bf16}}
\left(\sum_{k=0}^{1535}\tilde q_{t,k}\cdot
\tilde w_{h\cdot 128+d,k}\right),
\qquad 0\le h<32,\ 0\le d<128.
$$

**3. Q 分支 Hadamard 与量化。** 记 `hadamard` 为 $H\in\mathbb{R}^{128\times128}$：

$$
\mathrm{q\_had}_{t,h,d}
=\operatorname{cast}_{\mathrm{bf16}}
\left(\sum_{j=0}^{127}\mathrm{q\_lin}_{t,h,j}\cdot H_{j,d}\right).
$$

对每个 $(t,h)$ 的 128 维向量 $x$ 执行逐行 FP8 动态量化：

$$
a=\max_d |x_d|,\qquad
s=\frac{a}{448},\qquad
x_d^{\mathrm{fp8}}
=\operatorname{cast}_{\mathrm{e4m3}}
\left(\operatorname{clip}\left(
x_d\cdot\frac{448}{a},-448,448
\right)\right),
$$

其中 $a=0$ 时乘法系数取 0，对应 scale 为 0。量化结果展平为 `q_fp8[T*32,128]`，每行对应一个 FP32 scale，输出为 `q_scale[T*32]`。

**4. K 分支 LayerNorm、Hadamard 与量化。** 对 $\mathrm{kw}_{t,0:128}$ 执行带 affine 参数的 LayerNorm：

$$
\mathrm{k\_norm}_{t,d}
=\operatorname{cast}_{\mathrm{bf16}}
\left(
\frac{\mathrm{kw}_{t,d}-\mu_t}{\sqrt{\sigma_t^2+10^{-6}}}
\cdot \mathrm{ln\_w}_d+\mathrm{ln\_b}_d
\right),
$$

其中 $\mu_t$ 与 $\sigma_t^2$ 分别为 128 维 BF16-FP32 转换后结果的均值与有偏方差。随后：

$$
\mathrm{k\_had}_{t,d}
=\operatorname{cast}_{\mathrm{bf16}}
\left(\sum_{j=0}^{127}\mathrm{k\_norm}_{t,j}\cdot H_{j,d}\right),
$$

并使用与 Q 分支相同的公式得到 `k_fp8[T,128]` 与 `k_scale[T]`。

**5. 分页 cache 写回。** 对合法、无重复的 slot $s_t\in[0,\mathrm{pages}\times128)$：

$$
page_t=\left\lfloor\frac{s_t}{128}\right\rfloor,\qquad
row_t=s_t\bmod128,
$$

$$
\mathrm{k\_cache}[page_t,row_t,0,:]
=\mathrm{k\_fp8}_t,
\qquad
\mathrm{k\_scale\_cache}[page_t,row_t,0,0]
=\mathrm{k\_scale}_t.
$$

两个 cache 均在输入张量上原位更新。`slots` 合法时，不同 token 不共享同一 cache 行。

**伪代码如下：**

```text
def indexer_prolog(hidden_states, wk_weights, q_c, q_c_scale,
                   wqb_weights, wqb_weights_scale, ln_w, ln_b,
                   hadamard, k_cache, k_scale_cache, slots, *,
                   weights_dtype="bfloat16", output_dtype="float8_e4m3fn",
                   wqb_layout="auto", validate_slots=False,
                   synchronize=False):
    kw = bf16(fp32_matmul(hidden_states, wk_weights.T))
    weights = cast(weights_dtype, kw[:, 128:160])

    q = dequant_mxfp8(q_c, q_c_scale) @ dequant_mxfp8(
        wqb_weights, wqb_weights_scale
    ).T
    q = bf16(q).reshape(T, 32, 128)
    q = bf16(fp32_matmul(q, hadamard))
    q_fp8, q_scale = quantize_rows_fp8(q.reshape(T * 32, 128))

    k = layer_norm_fp32(kw[:, :128], ln_w, ln_b, eps=1e-6)
    k = bf16(fp32_matmul(bf16(k), hadamard))
    k_fp8, k_scale = quantize_rows_fp8(k)

    for token, slot in enumerate(slots):
        page, row = divmod(slot, 128)
        k_cache[page, row, 0, :] = k_fp8[token]
        k_scale_cache[page, row, 0, 0] = k_scale[token]

    return view(q_fp8, output_dtype), q_scale, weights
```

## 符号与常量

| 符号或常量 | 含义 | 取值 |
| --- | --- | --- |
| `T` | 展平后的 token 数，即 `batch_size × seq_len` | `1 ≤ T ≤ 256` |
| `B` | batch 大小 | decode 契约中为 `1 ≤ B ≤ 32` |
| `seq` | 每个 batch 的 decode token 数 | 常用 Kimi 契约值为 4 或 8 |
| `HIDDEN` | hidden 与 `wk_weights` 的 K 维 | `7168` |
| `KW_WIDTH` | K/weights 合并投影宽度 | `160` |
| `Q_LORA` | Q low-rank 输入维度 | `1536` |
| `NUM_HEADS` | query head 数 | `32` |
| `HEAD_DIM` | 每个 query head 的维度 | `128` |
| `Q_ROWS` | Q 量化输出行数 | `T × 32` |
| `CACHE_ROWS` | 每页 cache 行数 | `128` |
| `MX_GROUP` | MXFP8 每组维数 | `32` |
| `FP8_MAX` | E4M3FN 最大有限值 | `448.0` |
| `LN_EPS` | LayerNorm 方差稳定项 | `1e-6` |
| `pages` | 分页 K cache 页数 | 由 `k_cache.shape[0]` 推导，至少为 1 |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `hidden_states` | `[T, 7168]` | bfloat16 | ND | 必选且连续，hidden 输入 |
| `wk_weights` | `[160, 7168]` | bfloat16 | ND | 必选且连续，K/weights 合并投影权重 |
| `q_c` | `[T, 1536]` | float8_e4m3fn / uint8 | ND | 必选且连续，MXFP8 Q 低秩结果 |
| `q_c_scale` | `[T, 24, 2]` | float8_e8m0fnu / uint8 | ND | 必选且连续，按 K 维 group32 存储的配对 E8M0 scale |
| `wqb_weights` | ND：`[4096, 1536]`；NZ：`[4096, 1536]`、`[1536, 4096]`、`[48, 256, 16, 32]` 或 `[128, 96, 16, 32]` | float8_e4m3fn / uint8 | ND / FRACTAL_NZ | 必选，Q 投影权重；ND 时须连续，NZ 时按 `wqb_layout` 解释物理布局 |
| `wqb_weights_scale` | `[24, 4096, 2]` | float8_e8m0fnu / uint8 | ND | 必选且连续，`wqb_weights` 的配对 E8M0 scale |
| `ln_w` | `[128]` | float32 | ND | 必选且连续，LayerNorm 仿射权重 |
| `ln_b` | `[128]` | float32 | ND | 必选且连续，LayerNorm 仿射偏置 |
| `hadamard` | `[128, 128]` | bfloat16 | ND | 必选且连续，Q/K 共用的 128 维 Hadamard 变换矩阵 |
| `k_cache` | `[pages, 128, 1, 128]` | float8_e4m3fn / uint8 | ND | 必选，分页 FP8 K cache；页内连续，允许页间 stride 扩展，调用后原位更新 |
| `k_scale_cache` | `[pages, 128, 1, 1]` | float32 | ND | 必选，与 `k_cache` 页数一致；页内连续，允许页间 stride 扩展，调用后原位更新 |
| `slots` | `[T]` | int32 | ND | 必选且连续；合法值域为 `[0, pages × 128)`，开启校验时不允许重复 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q_fp8` | `[T * 32, 128]` | float8_e4m3fn / uint8 | ND | Q 分支逐 head FP8 动态量化输出，由 `output_dtype` 控制 |
| `q_scale` | `[T * 32]` | float32 | ND | Q 分支每个 128 维 head 对应一个 scale |
| `weights` | `[T, 32]` | bfloat16 / float32 | ND | 合并投影的后 32 维，由 `weights_dtype` 控制 |

传入 `out` 时，`out` 必须为按 `(q_fp8, q_scale, weights)` 顺序排列的三元组，所有输出须与输入位于同一设备、连续且 shape/dtype 与上表一致。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `weights_dtype` | str | `"bfloat16"` | `"bfloat16"` 或 `"float32"` |
| `output_dtype` | str | `"float8_e4m3fn"` | `"float8_e4m3fn"` 或 `"uint8"`；`uint8` 是同一 FP8 位布局的字节视图 |
| `wqb_layout` | str | `"auto"` | `"auto"`、`"nd"`、`"nz"` 或 `"nz_transposed"` |
| `validate_slots` | bool | `False` | 为 `True` 时在 host 侧检查 `slots` 范围、容量和重复性，会引入同步；stream capture 期间不可为 `True` |
| `synchronize` | bool | `False` | 为 `True` 时在 kernel 启动后执行设备同步；默认异步执行 |
| `out` | tuple / None | `None` | 可选的 `(q_fp8, q_scale, weights)` 预分配输出 |
| `backend` | str / None | `None` | 当前实现只提供 `catlass_dsl` |
| `kernel_id` | str / None | `None` | 可显式指定 `catlass_dsl/kimi_v3_1/indexer_prolog/Ascend950` |

## 公共约束与边界

- 所有输入和输出必须位于同一 Ascend NPU；当前实现仅支持 Ascend950，其他 SoC 不参与该实现的调度。
- `T` 必须在 `[1, 256]`。当前 Kimi decode 契约使用 `T = batch_size × seq_len`，常见调用覆盖 `B=1..32`、`seq_len=4/8`；接口本身只接收展平后的 `T`。
- `hidden_states`、`wk_weights`、`q_c`、`q_c_scale`、`wqb_weights_scale`、`ln_w`、`ln_b`、`hadamard` 和 `slots` 必须连续。ND `wqb_weights` 也必须连续；FRACTAL_NZ 权重通过 `wqb_layout` 显式识别，不执行隐式转置或重打包。
- `wqb_layout="auto"` 时，NPU format 29 的权重按 `nz` 或 `nz_transposed` 识别；普通 `[4096, 1536]` 张量按 ND 处理。无法满足对应 shape 与 format 时在调度阶段拒绝。
- `k_cache` 至少包含一页，dims 1..3 必须连续，且 `stride(1) == 128`、`stride(3) == 1`；`k_scale_cache` 的页内布局必须满足 `stride(1) == 1`。两者的 page stride 必须不小于一页实际元素数，支持 page 之间存在 padding。
- `k_cache` 与 `k_scale_cache` 必须具有相同页数，且 `pages × 128 >= T`；写回时使用 `page = slot // 128`、`row = slot % 128`。框架只接受 `[pages, 128, 1, 128]` 与 `[pages, 128, 1, 1]` 的 Kimi cache 契约，不动态改变 `block_size`。
- `validate_slots=False` 时不会为检查 slot 内容执行 host/device 同步，调用方必须保证每个 slot 位于 `[0, pages × 128)` 且互不重复；否则可能越界写回或产生覆盖。启用 `validate_slots=True` 后，重复、越界或容量不足会抛出 `ValueError`，但会增加一次 host 同步。
- `hadamard` 由调用方提供。计算按 `q_lin`/`k_norm` 先物化为 BF16，再与 BF16 `hadamard` 做 FP32 累加的方式执行；不会在算子内重新生成或归一化 Hadamard 矩阵。
- Q 投影、FP8 动态量化、K LayerNorm 与 K 量化使用固定的确定性 tile schedule；相同设备、输入和调度的重复执行产生逐位相同的输出及 cache 内容。
- 当前实现依赖可选包 `ascend-catlass`，使用运行时 JIT；设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。
- 当前实现未声明为 `capture_safe`。`validate_slots=True` 和 `synchronize=True` 都会引入额外同步，不应被视为无同步图捕获路径。

## 实现

| kernel_id | 后端 | 目标 SoC | 编译模式 | 确定性 |
| --- | --- | --- | --- | :---: |
| `catlass_dsl/kimi_v3_1/indexer_prolog/Ascend950` | `catlass_dsl` | `Ascend950` | JIT | √ |

- 逻辑声明：[operator.py](../../../../flashinfer/operators/models/kimi_v3_1/indexer_prolog/operator.py)
- 数值样例与 CPU golden：[cases.py](../../../../flashinfer/operators/models/kimi_v3_1/indexer_prolog/cases.py)、[_golden.py](../../../../flashinfer/operators/models/kimi_v3_1/indexer_prolog/_golden.py)
- CATLASS Python DSL 实现：[implementation.py](../../../../flashinfer/catlass_dsl/models/kimi_v3_1/indexer_prolog/implementation.py)、[kernels.py](../../../../flashinfer/catlass_dsl/models/kimi_v3_1/indexer_prolog/kernels.py)
- 运行适配：[runner.py](../../../../flashinfer/catlass_dsl/models/kimi_v3_1/indexer_prolog/runner.py)

## 数值验证

测试脚本为 [`tests/operators/models/kimi_v3_1/test_indexer_prolog.py`](../../../../tests/operators/models/kimi_v3_1/test_indexer_prolog.py)。用例覆盖：

- `T=1/32/64/128/256` 与 `T=B×seq` 的边界和常见组合；
- `weights_dtype=bfloat16/float32`、`output_dtype=float8_e4m3fn/uint8`；
- ND、native FRACTAL_NZ 正向及转置物理视图；
- 连续与页间非连续 paged cache；
- Q 全零等特殊输入；
- 输出逐位确定性、cache 原地写回、Torch schema 注册与 batch/dtype 元数据。

`_golden.py` 同时提供 CPU FP32 小算子链和 FP64 高精度数学标杆。仓储 CI 覆盖 `Ascend910B`、`Ascend910C`、`Ascend950` 的 ARM/x86 AOT 构建；本算子硬件数值用例运行在 `Ascend950` 环境。
