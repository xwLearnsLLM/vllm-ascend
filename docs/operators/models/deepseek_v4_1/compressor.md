# compressor

DeepSeek V4.1 KV 压缩器算子：把 hidden state 经 `wkv`/`wgate` 投影后按 `cmp_ratio` 分组做逐通道 softmax 池化，再对压缩行做整行 FP32 RMSNorm，并原地更新 `state_cache`。

**支持模型：**
- DeepseekV41-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | √ |
| Atlas A3 系列产品 | √ |
| Ascend950 系列 | √ |

模型输入为 BF16，`H=5120`、`D=512`、`cmp_ratio=2`、`coff=1`、`cache_mode=2`、`grad_enabled=False`。单独调用 Compressor 也支持 BSH 布局。

A2、A3 和 A5 共用一套参数校验、输出形状推导、CPU 参考实现和 Torch 注册。框架按当前 SoC 选择后端。

## 功能说明

DeepSeek KV 压缩器。把 hidden state 沿 token 维压缩 `cmp_ratio` 倍：

1. 把每个 token 分别经 `wkv`、`wgate` 投影到 `coff*D` 维（FP32）。
2. 以 `cmp_ratio` 个 token 为一组，对每个通道在 `coff*cmp_ratio` 个（token, 分片）行上做 softmax，用得到的权重对 `wkv` 投影加权求和。
3. 对压缩后的整行做 FP32 RMSNorm（`eps=1e-6`），乘 `norm_weight`，输出 `cmp_kv`。
4. 把本次新 token 的投影写回 `state_cache`，供下一次调用读取上一次未凑齐的组。

几个要点：

- **`coff=2` 重叠**：`wkv`/`wgate` 的输出分成前后两半。组内偶数行取**前一组**的 token 经前半投影，奇数行取**本组**的 token 经后半投影；第 0 组没有前一组，偶数行缺席（权重 0、值 0）。`coff=1` 时组内 `cmp_ratio` 行就是本组的 `cmp_ratio` 个 token。
- **`state_cache`**：按 `[blocks, block_size, 2*coff*D]` 存每个位置的投影，前 `coff*D` 是 `wkv` 投影，后 `coff*D` 是加了 `ape` 的 `wgate` 投影。`start_pos` 之前的位置从 cache 读取；本次 token 的位置在所有组算完后写回，所以同一调用内读到的总是调用前的 cache。
- **`cache_mode=1`（线性）**：`state_block_table` 为 `[B, maxBlockNumPerBatch]`，位置 `pos` 落在表第 `pos // block_size` 列指向的块；块号为 0 表示未分配，不写回，读取时落到第 0 块。
- **`cache_mode=2`（环回）**：只支持 `coff=1`。`state_block_table` 为 `[B]`，每个请求独占一个块，槽位为 `pos % block_size`；只保留最后 `block_size` 个位置。
- **`ape`**：`[cmp_ratio, coff*D]` 的 FP32 加性位置偏置，只加到本次 token 的 gate 分数上；写回 cache 的 gate 已含 `ape`，读取时不再加。
- **输出布局**：`[B,S,H]` 输入的 `cmp_kv` 为 `[B, ceil(S/cmp_ratio), D]`；`[T,H]` 输入默认为 `[min(T, T//cmp_ratio+B), D]`，各请求的完整组依次排列。TH 环回推理（`cmp_ratio=2, coff=1, cache_mode=2, grad_enabled=False`）改用 token 对齐的 `[T, D]`：每组写到该组最后一个 token 所在行，其余行清零。
- **`softmax_score` / `kv`**：FP32 中间量，形状 `[组数, coff*cmp_ratio, D]`（`[B,S,H]` 输入为 `[B, ceil(S/cmp_ratio), coff*cmp_ratio, D]`），仅在 `grad_enabled=True` 时有意义；它们总是按声明形状分配。
- **原地副作用**：`state_cache` 在 Torch schema 中声明为 `Tensor(a!)`（可变参数）；原地更新对调用方可见，不返回新张量。
- **空输入（A2、A3、A5）**：当 `[B,S,H]` 的 `B` 或 `S` 为 0，或 `[T,H]` 的 `T` 为 0 时，Python 入口完成参数校验后直接返回三个对应形状的空张量，跳过 kernel 调度，`state_cache` 保持不变。`wkv`、`wgate`、`state_cache` 和传入的 `ape` 仍须满足各自的形状要求。

`cmp_kv` 中没有对应完整组的行（token 对齐布局以外的情况）不被 kernel 写入，调用方不应读取；测试侧由 `comparison_mask` 排除。

### 数学定义

令 $R$ 为 `cmp_ratio`，$C$ 为 `coff`。对逻辑位置为 $p$ 的 token 计算 KV 和 Gate 投影。`ape=None` 时位置偏置为零。

$$
V_p=X_pW_{kv}^{T},\qquad G_p=X_pW_{gate}^{T}+APE_{p\bmod R}
$$

通过 `state_block_table` 定位 `state_cache`，读出跨调用的历史状态，并写回本轮新增状态。对每个完成的压缩组 $g$，将参与池化的 KV 和 Gate 分别记为 $\widetilde V_g$、$\widetilde G_g$。当 $C=1$ 时取本组的 $R$ 行；当 $C=2$ 时将上一组的前 D 列与本组的后 D 列沿 token 轴拼接。对有效位置集合 $I_g$ 逐通道做 Softmax 和加权求和。

$$
\alpha_{g,i,d}=\frac{\exp(\widetilde G_{g,i,d})}
{\sum_{j\in I_g}\exp(\widetilde G_{g,j,d})},\qquad
P_{g,d}=\sum_{i\in I_g}\alpha_{g,i,d}\widetilde V_{g,i,d}
$$

令 $\tau$ 为 `x` 的数据类型，$\gamma$ 为 `norm_weight`。先将池化结果舍入到 $\tau$，再用 FP32 计算整行均方值并加权，最后转回 $\tau$。

$$
Z_g=\operatorname{FP32}(\operatorname{Cast}_{\tau}(P_g)),\qquad
Y_{g,d}=\operatorname{Cast}_{\tau}\left(
\frac{Z_{g,d}\gamma_d}{\sqrt{D^{-1}\sum_{j=0}^{D-1}Z_{g,j}^{2}+10^{-6}}}
\right)
$$

模型场景每行 512 个元素共用一个归一化因子。`cmp_kv` 的写入位置由布局、压缩参数和起始位置决定。

## 函数原型

```text
flashinfer.deepseek_v4_1.compressor(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape=None,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    *,
    cmp_ratio,
    coff=1,
    cache_mode=1,
    grad_enabled=False,
    backend=None,
    kernel_id=None,
) -> (Tensor, Tensor, Tensor)
```

`flashinfer.deepseek_v4_1.compressor` 与 `torch.ops.flashinfer.compressor` 的参数顺序一致：前五项为必选 Tensor，随后为可选 Tensor，最后为属性；所有属性按关键字传入，其中 `cmp_ratio` 必传。两个入口共用同一个手写 facade（`public_entry`），Torch schema 声明 `state_cache` 为 `Tensor(a!)`、返回三个 Tensor，并同样携带 `backend` / `kernel_id` 两个可选属性，用于把调用固定到某一个已注册实现，缺省时按当前 SoC 自动路由；公共入口不接受 `out`，三个输出都由框架按声明形状分配。`state_block_table` 始终必传（`[T,H]` 与 `[B,S,H]` 都需要），`cu_seqlens` 仅 `[T,H]` 输入必传、`[B,S,H]` 输入必须为 `None`。

## 参数说明

| 参数 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `[B,S,H]` 或 `[T,H]` | bfloat16 或 float16 | `[T,H]` 时必须给 `cu_seqlens`；`[B,S,H]` 时不能给；`B`/`S`/`T` 可为 0 |
| `wkv` | `[coff*D,H]` | 同 `x` | KV 投影权重 |
| `wgate` | `[coff*D,H]` | 同 `x` | gate 投影权重，形状须与 `wkv` 相同 |
| `state_cache` | `[blocks, block_size, 2*coff*D]` | float32 | 原地更新；只允许在第 0 维非连续，`stride(0)` 须不小于 `block_size*2*coff*D` |
| `norm_weight` | `[D]` | 同 `x` | RMSNorm 权重 |
| `ape` | 可选 `[cmp_ratio, coff*D]` | float32 | gate 分数的加性位置偏置 |
| `state_block_table` | `[B]`（`cache_mode=2`）或 `[B,maxBlockNumPerBatch]` | int32 | 必填；环回时 `blocks >= B` |
| `cu_seqlens` | `[B+1]` | int32 | `[T,H]` 输入必填，非递减前缀且首元素为 0；`B=0` 时允许 `[0]` |
| `seqused` | 可选 `[B]` | int32 | 每个请求本次实际 token 数；缺省为段长 |
| `start_pos` | 可选 `[B]` | int32 | 每个请求在序列中的起始位置；缺省为 0 |
| `cmp_ratio` | 标量 | int | 压缩比，`{2,4,8,16,32,64,128}` 之一 |
| `coff` | 标量 | int | `1` 或 `2`；`cache_mode=2` 时必须为 `1` |
| `cache_mode` | 标量 | int | `1` 线性，`2` 环回 |
| `grad_enabled` | 标量 | bool | 为真时写 `softmax_score` 与 `kv`，并关闭 token 对齐输出 |
| `backend` | 标量 | str 或 None | 仅限关键字；指定执行后端，可选 `"ascendc"` 或 `"catlass_dsl"`，缺省按当前 SoC 自动路由 |
| `kernel_id` | 标量 | str 或 None | 仅限关键字；指定完整 Kernel ID，优先于后端选择，缺省由框架调度 |

块表索引须在 `[0,blocks)` 内。线性模式下块号 0 表示跳过写入，非零块号不得重复；环形模式下块号 0 有效，各请求须分配不同物理块，`blocks>=B`。模型示例可使用 `state_cache=[25433,32,1024]`，单请求的 `state_block_table` 形状为 `[1]`。

连续性约定：除 `state_cache` 外，所有输入（`x`、`wkv`、`wgate`、`norm_weight`、`ape`、`state_block_table`、`cu_seqlens`、`seqused`、`start_pos`）都必须连续，否则 `infer` 直接报 `"<name> must be contiguous; got shape ... with strides ..."`；`state_cache` 只允许第 0 维非连续（`stride(1)==2*coff*D`、`stride(2)==1`、`stride(0)>=block_size*2*coff*D`），以 `as_strided` 视图绑定，host 侧不做任何数据拷贝。

## 输出说明

| 输出 | 形状 | dtype |
| --- | --- | --- |
| `cmp_kv` | `[B, ceil(S/cmp_ratio), D]` 或 `[T, D]`（token 对齐）或 `[min(T, T//cmp_ratio+B), D]` | 同 `x` |
| `softmax_score` | `[组数, coff*cmp_ratio, D]` | float32 |
| `kv` | 同 `softmax_score` | float32 |

`grad_enabled=False` 时后两个输出保持声明形状但未写入。

## 维度约束

| 维度 | 范围 | 说明 |
| --- | --- | --- |
| `H` | 1024..10240，512 的倍数 | hidden size |
| `D` | 128 或 512 | `wkv.shape[0] // coff` |
| `cmp_ratio` | 2..128，{2,4,8,16,32,64,128} | 每组 token 数 |
| `coff` | 1 或 2 | 重叠分片数 |
| `block_size` | 1..1024 | `state_cache` 第 1 维 |
| `blocks` | ≥ 1；`cache_mode=2` 时 ≥ B | `state_cache` 第 0 维 |

## dtype 组合

`x`、`wkv`、`wgate`、`norm_weight` 同为 bfloat16 或 float16；`state_cache`、`ape` 固定 float32；控制张量固定 int32。投影、softmax、池化与 RMSNorm 全程 FP32，仅 `cmp_kv` 落回 `x` 的 dtype。

## 调用示例

```python
cmp_kv, softmax_score, kv = flashinfer.deepseek_v4_1.compressor(
    x, wkv, wgate, state_cache, norm_weight,
    ape=ape, state_block_table=block_table, cu_seqlens=cu_seqlens,
    seqused=seqused, start_pos=start_pos,
    cmp_ratio=2, coff=1, cache_mode=2,
)
```

## 实现

| kernel ID | 平台 | 后端 | 编译方式 |
| --- | --- | --- | --- |
| `ascendc/deepseek_v4_1/compressor/native/Ascend910B` | Atlas A2 | `ascendc` | AOT |
| `ascendc/deepseek_v4_1/compressor/native/Ascend910C` | Atlas A3 | `ascendc` | AOT |
| `catlass_dsl/deepseek_v4_1/compressor/Ascend950` | Ascend950（A5） | `catlass_dsl` | 调用时 JIT |

### A2/A3 Ascend C

A2/A3 共用 [arch22 内核](../../../../csrc/kernels/models/deepseek_v4_1/compressor/op_kernel/arch22)，通过 ACLNN 调用对应 SoC 的预编译包。输入的批量和序列长度须为正，环形缓存仅支持推理，启用 `grad_enabled=True` 时请用线性缓存。两个目标均声明 `GraphCapability.CAPTURE_SAFE`。图回放测试 `test_graph_capture_replay_ascendc` 覆盖 Python 和 Torch 入口，比较有效输出及原地更新的 `state_cache`。

### A5 CATLASS DSL

设备 kernel 在 [`flashinfer/catlass_dsl/models/deepseek_v4_1/compressor/kernels.py`](../../../../flashinfer/catlass_dsl/models/deepseek_v4_1/compressor/kernels.py)，是单个 C1V2 混合 kernel（`core_ratio=C1V2`：每个 block 一个 Cube 核、两个 Vector 核）`compressor_fused`，按 `M_TILE * m_parts` 个 token 一轮（wave）推进：

- Cube 侧每轮把 wave 内全部 token 经 `wkv`、`wgate` 投影一次（`tla.mmad`）：两份权重的列沿 N 拼接（前半 `kv`、后半 `gate`），N 切给各核、M tile 切给其余核，无需跨核归约；L1/L0 在 K 方向双缓冲。M tile 随 token 数取 16/32/64/128。tile 从 `M_TILE` 的整数倍开始；最后一轮最后一个 tile 只有 `h = min(M_TILE, 剩余 token)` 行有效：GM→L1 只拷 `h` 行（zN tile 的运行期高度视图），mmad 仍算满 `M_TILE` 行（L1 里前一个 tile 的残留行只喂给不会被写出的行），fixpipe 只写这 `h` 行——所以 host 不再给 `x` 补零，kernel 也不会读到 `x` 的最后一个 token 之后。1024 个 token 以上投影受每核 GM→L1 带宽限制，改用 L0 放得下的最宽 tile（128×256，`K_L0=64`），每核每轮恰好一个 tile；窄 tile 取更长的 K 步（`K_L1` 512；M+N ≤ 64、N ≥ 16 且 H 为 1024 的倍数时取 1024，decode 的投影循环少一半 MTE2 与 flag 往返）。一个 tile 最后一次 L0 拷贝之后它的 L1 缓冲就空闲了：本核下一个 tile（下一个 N 列、本轮下一个 M tile 或下一轮它的首个 M tile）的首个 K 块趁该 tile 的 mmad 收尾与 fixpipe 期间预先搬进这块 L1，该 tile 的 k=0 步直接复用；fixpipe 与下一 tile 首个 mmad 之间用 FIX→CUBE flag 排序，不再在每个 tile 之后 `pipe_barrier(ALL)`。
- 投影写进 `proj`——一个 `RING_ROWS` 行的环形缓冲：`RING_ROWS` 是 `M_TILE` 的整数倍且不小于 `2*wave_rows + coff*cmp_ratio`（`wave_rows = M_TILE*m_parts`）。tile 按 `M_TILE` 对齐，所以没有 tile 跨越环尾；Vector 侧压缩第 `i` 轮（首个组最多向前回看 `coff*cmp_ratio-1` 行进入第 `i-1` 轮）时，Cube 写第 `i+1` 轮，覆盖的是第 `i-1` 轮里已无人读的行；第 `i+2` 轮要等 `sync_all` 释放第 `i` 轮后才开始。环是唯一的投影内存，大小不随 token 数增长（见下文"工作区"）。
- `tla.sync_all()` 结束每一轮：Cube 侧等上一轮的 Vector 核读完工作区再写下一轮，Vector 侧等本轮投影完成，于是第 `i` 轮的压缩与第 `i + 1` 轮的投影重叠。
- Vector 侧对 `proj` 的**所有读取都经 MTE2 GM→UB**（`tla.copy`）：AIV 的标量 GM 读走每核数据缓存，Cube 重写同一地址后没有任何 barrier 或缓存维护能刷新它，所以环上的地址一旦复用，标量读就会拿到旧值。每次 gather 落进一个最多 `STAGE_ROWS` 行的 UB 暂存窗口，`MTE2→VECTOR`（数据就绪）与 `VECTOR→MTE2`（窗口释放）一对 flag 以"令牌"方式交接（初次释放一次，每次 gather 消耗一次、读完归还一次），SIMT 路径与批量 SIMD 路径共用这对 flag 与同一块 UB。窗口恰好覆盖本核在本请求里要处理的各组以及它那份写回区间（连续的组共用一次 gather，decode 每核每请求一次），超出 `STAGE_ROWS` 的组各自 gather；范围跨越环尾时拆成最多两段拷贝。组宽度超过窗口（大 `cmp_ratio`）时按 `STAGE_ROWS/2` 行分块、两块常驻：第 ci+1 块的 gather 与第 ci 块的读取重叠，只有首块的 MTE2 延迟暴露；每块只 gather 一次——先在 UB 上取该块最大值，再把运行的和式按新最大值缩放后累加（最终最大值是各块最大值的最大值，结果即普通 softmax），只有需要最终最大值的 grad 中间量把各块再走一遍；`coff=2` 时只 gather 该块实际读的列半边（前一组 token 读前半、本组 token 读后半），搬运量减半。
- Vector 侧（SIMT）处理最后一个 token 落在本轮的完整组——逐通道 softmax、池化、整行 FP32 RMSNorm（BF16 输入先把池化行舍入到 BF16，与参考 kernel 的边界一致），读写 `state_cache`，写 `cmp_kv` 与可选的中间量。每请求的控制量由每线程一个请求并行读入 UB 并做前缀和；`cores_per_batch` 个核共享一个请求并轮转其组（它必须整除 Vector 核数），单个长请求用满全部核；最宽请求的组数不超过核数一半时（decode 批量），每请求的核数还受 "核数 / 每轮请求数" 限制，使同一轮的每个请求都有自己的一组核、没有核串行地走多个请求各付一次握手；组多的请求仍用满全部核。每线程负责一个通道，池化值留在寄存器；组内不超过 8 行时行循环展开，各行的读取相互重叠，且没有一行来自 `state_cache` 的组走无分支的快路径；RMS 统计量用两级 warp 归约。
- 新 token 的写回由共享该请求的核在投影它的那一轮完成，每个核负责写回区间里连续的一段：SIMT 区域在 UB 里给 gate 半边加上 `ape`（行布局与 cache 行一致），随后 MTE3 把每一段落在连续 cache 行上的安全行一次写出（`VECTOR→MTE3`、`MTE3→MTE2` 两对 flag 排序）；写回区间在窗口里就直接从窗口写，否则按块 gather。环回在一次调用内绕回时，与前缀组读取槽位冲突的少数行由压缩该组的核在读完之后按 `STAGE_ROWS` 行一批重新 gather 并重写。
- 批量 SIMD 路径（`coff=1`、`cmp_ratio ≤ 8`、`head_dim` 为 64 的倍数，grad 请求同样适用）：某请求在本轮的组若全部读投影行（没有一行来自 `state_cache`），且每核至少分到 `FAST_MIN=4` 个组，就不走 SIMT 路径，而是由共享该请求的每个核用一次跨步 MTE2 把自己各组的行（每组 `cmp_ratio` 行连续、组间相隔 `cores_per_batch` 组；某个组跨越环尾时拆成"环尾前的整块 / 跨界块的两半 / 环尾后的整块"最多四段）搬进 128 KB 的 UB 行缓冲（每批最多 `MAXG` 组），用 64 lane 寄存器向量（`tla.vec.func(mode="simd")`，每组的行按 K 分段驻留寄存器以免溢出 vector 栈）完成逐通道 softmax、池化与整行 FP32 RMSNorm，结果打包成 BF16 后一次 MTE3 写回 `cmp_kv`——token 对齐布局下 UB 里偶数行恒为零，一次跨步 MTE3 同时写出 [零行, 输出行]；该批新 token 的写回也从 UB 读取；grad 时每组的 `softmax_score`（`exp(s-max)/Σ`）与 `kv` 值按 64 通道块存进 UB 行集，随批由两次跨步 MTE3 写出，批大小受 UB 字节限制（窗口 + 两份行集 ≤ 128 KB）。写回窗口里落在本轮最后一个完整组之后的行不属于任何批——请求末尾未凑齐一个组的 token，或者跨轮时本轮结束在其内部、而下一轮窗口已不再覆盖的那个组的行——由该请求的第一个核在各批完成后把这几行（不足 `cmp_ratio` 行）MTE2 gather 进已释放的窗口，再经 `_persist_rows` 按 SIMT 路径同一套规则（线性 `state_block_table` 为 0 的块跳过；环回的 `write_start` 之前与前缀组仍在读的槽位跳过，交给前缀重写）写回；grad 请求走同一段代码。行缓冲每批被 MTE2 重写，所以批内用 MTE2→Vector、Vector→MTE3、MTE3→Vector、Vector→MTE2 四对 flag 握手。路径选择按请求统一（SIMT 路径的写回是把请求的行按段分给共享它的核，同一个请求不能一半核走 SIMT），前缀组、`coff=2` 与每核组数不足的请求（decode）仍走 SIMT 路径。

所有张量按一维扁平缓冲绑定，同一份源码覆盖两种布局、非连续 `state_cache` 与缺省的可选输入（绑到单元素占位缓冲）。`cmp_ratio`、`coff`、`cache_mode`、各可选输入是否存在与 `grad_enabled` 是 `tla.Constexpr`：它们在一次调用内全线程一致，前端在编译期折叠其分支，运行期控制流只剩数据相关的选择，其结果都在分支前初始化——这是 TLA AST 预处理器对动态区域的要求。线程数等于 `D`（128 或 512）。

### 工作区与 host 开销

工作区由 `kernels.workspace_spec(ring_rows, n_total)` 在模块级声明：`proj`（FP32 `[RING_ROWS, 2*coff*D]`）、`dummy_f32`/`dummy_i32`（各 1 个元素，给缺省的可选输入做绑定占位），基址 256 字节对齐，总字节 `RING_ROWS*2*coff*D*4 + 8`。`make_plan` 每次调用按规格 `torch.empty` 新建（不写任何数据），launch 后随本次调用释放；模块级不保留任何张量、工作区或绑定，唯一的跨调用缓存是 runner 按 dtype、全部张量形状与 Constexpr 配置索引的已编译 kernel 程序。Python 侧只做校验、tiling、按规格分配、DLPack 绑定与 launch，没有 `.copy_()`、`.contiguous()`、`.zero_()` 或任何数值计算。

`RING_ROWS` 不随 token 数增长：`[T,H]`、`D=512`、`coff=1`、`cmp_ratio=2` 从 T=1024 到 T=65536 都是 2176 行 × 4 KiB = 8,912,904 字节（T=512 为 1152 行 4.5 MiB；decode T=6 为 48 行 192 KiB）；`coff=2`、`cmp_ratio=4`（`[B,S,H]` B=2 S=2048）为 1152 行 × 8 KiB = 9 MiB；最大配置（`coff=2`、`cmp_ratio=128`、`D=512`）为 1280 行 = 10 MiB；`D=128` 至多 4352 行 × 1 KiB ≈ 4.3 MiB。kernel 路径每次调用的 host 开销约 0.25–0.3 ms；经框架公共入口（元数据、路由、输出分配）约 0.8 ms。

依赖可选的 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra）；`FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。runner 按 dtype、全部张量形状与上述 Constexpr 配置缓存已编译 kernel，形状仍是运行期参数。

## 图捕获（NPUGraph）

实现声明 `GraphCapability.CAPTURE_SAFE` 并给出 `GraphReplaySpec`（`strategy="none"`）：测试为 `tests/operators/models/deepseek_v4_1/test_compressor.py::test_graph_capture_replay_catlass_dsl`，带 `requires_soc("Ascend950")`，不取 `aot_runtime`（该 fixture 会置 `FLASHINFER_NPU_JIT_DISABLE=1`，使调用时编译的后端不可用）。

测试先 eager 跑一次（编译并缓存 kernel），再用 `torch.npu.NPUGraph` 捕获整次公共入口调用，随后从复位后的 `state_cache` 连续重放三次，逐元素比对三个输出与 `state_cache` 的原地更新，最后再跑一次 eager 确认捕获没有留下残余状态。A5 用例覆盖 token 对齐（TH 环回 decode）与普通组对齐（TH 线性、`[B,S,H]` `coff=2`）两种输出布局、grad 中间量，以及 `flashinfer.deepseek_v4_1.compressor` 与 `torch.ops.flashinfer.compressor` 两条入口。

A5 捕获期间的行为：workspace 仍由 `make_plan` 每次调用 `torch.empty` 新建（捕获时落在 graph 自己的内存池里），不跨调用缓存任何张量或 workspace；kernel 程序在捕获前已编译并命中 runner 的缓存，捕获只记录绑定与 launch。

A5 实测环境：见 `implementation.py` 中 `GraphReplaySpec.validated_environment`（Ascend950DT，CANN 9.3.0，torch 2.10.0，torch_npu 2.10.0.post6，CATLASS Python 2.3.0）。`GraphReplaySpec.tensor_metadata` 声明了图测试所用 `decode_6x5120` 配置的固定张量形状与 dtype（`x`/`wkv`/`wgate`/`norm_weight`/`state_cache`）。

## 性能

基线是 CANN 9.3.0 内置的 `aclnnCompressor`（ops-transformer 的 A5 AscendC 实现，`MIX_AIC` 单 kernel，由独立 C++ 程序经两段式 aclnn 接口调用）。下表为 msprof 统计的 **device kernel 时间中位数**（Ascend950DT，BF16，`cache_mode=2` 环回除注明外）。"基线"即 `aclnnCompressor`；"本实现"即固定环 + 全 MTE2 staging 的单 kernel `compressor_fused`：

| 场景 | H | D | 基线 kernel | 本实现 | 比值（基线/本实现） |
| --- | --- | --- | --- | --- | --- |
| decode，B=1，T=6，`cmp_ratio=2` | 5120 | 512 | 16.9 µs | 11.0 µs | 1.54× |
| decode，B=1，T=6，`start_pos=5` | 5120 | 512 | 16.4 µs | 11.5 µs | 1.43× |
| decode，B=1，T=8 | 5120 | 512 | 17.8 µs | 9.9 µs | 1.80× |
| decode，B=1，T=32 | 5120 | 512 | 21.8 µs | 11.6 µs | 1.88× |
| decode，B=8×8 token，`start_pos` 混合 | 5120 | 512 | 28.0 µs | 15.3 µs | 1.83× |
| decode，B=32×8 token | 5120 | 512 | 28.6 µs | 24.0 µs | 1.19× |
| decode，B=1，T=6 | 5120 | 128 | 14.7 µs | 7.2 µs | 2.04× |
| decode，B=1，T=8 | 7168 | 512 | 18.8 µs | 10.8 µs | 1.74× |
| prefill，B=1，T=512 | 5120 | 512 | 31.9 µs | 25.5 µs | 1.25× |
| prefill，B=1，T=1024 | 5120 | 512 | — | 36.3 µs | — |
| prefill，B=1，T=2048 | 5120 | 512 | 72.4 µs | 65.4 µs | 1.11× |
| prefill，B=1，T=4096 | 5120 | 512 | 924.8 µs | 123.9 µs | 7.47× |
| prefill，B=1，T=2048，`cmp_ratio=4` | 5120 | 512 | 72.1 µs | 66.1 µs | 1.09× |
| `[B,S,H]` 线性，B=6，S=4，`cmp_ratio=4`，`coff=2` | 5120 | 512 | 24.6 µs | 16.8 µs | 1.46× |
| `[B,S,H]` 线性，B=2，S=2048 | 5120 | 512 | AI Core Error | 129.0 µs | — |
| `[B,S,H]` 线性，B=2，S=2048，`cmp_ratio=4`，`coff=2` | 5120 | 512 | AI Core Error | 273.8 µs | — |

说明：

- 对比口径：基线 `aclnnCompressor` 沿用旧契约（不融合 RMSNorm、packed TH 输出、仅刷新 state 尾部），表中基线时间只含其自身 kernel（投影 + 分组 softmax 池化 + state 尾部刷新），**不含**下游独立的 RMSNorm kernel；本实现单 kernel 额外涵盖 BF16 池化边界舍入、整行 FP32 RMSNorm、TH token 对齐写回与完整 state 写回。因此这是 kernel-to-kernel 设备时间对比，并非等量工作的对比；正确性交叉核对也只用两者语义一致的 grad 中间量 `kv` 与 `softmax_score`，`cmp_kv`/`state_cache` 因契约差异未直接比对。
- prefill 的 Cube 侧在 T≥1024 时受每核 GM→L1 带宽限制（msprof `aic_mte2_ratio` 约 0.88–0.96，128×256 的 tile 每轮 3.75 MB/核 ≈ 29 µs）。
- `coff=2` 长序列的 Cube 工作量是 `coff=1` 的两倍（每个 M tile 重读两份权重），Vector 侧的 MTE2 gather 还会与 Cube 争抢 L2 带宽，SIMT 整组路径仍是整行搬运。
- decode 的剩余开销为固定开销（启动 + 一轮 `sync_all` + 首个 MTE2 延迟，约 4 µs）。
- 基线 `aclnnCompressor` 在本机**间歇性**报 AI Core Error（EZ9999，"fixpipe 写 GM 地址非法"）：`[B,S,H]` 线性 B=2、S=2048 两个 case 稳定复现，decode/prefill 多个 shape 也偶发（同一确定性输入重跑有时又能通过），所以基线一列是成功运行的 profile 中位数；两个稳定出错的 shape 无基线数字。
- host 侧：基线经 C++ 两段式 aclnn 调用每次约 0.5 ms（含 `GetWorkspaceSize` 与 workspace 分配），本实现 kernel 路径约 0.25–0.3 ms、公共入口约 0.8 ms（框架层元数据/路由/输出分配占主导）。
- 上述数字是单算子 kernel 时间，未做端到端模型推理测量。

## 数值验证

样例与容差在 [`cases.py`](../../../../flashinfer/operators/models/deepseek_v4_1/compressor/cases.py)，脚本是 [`test_compressor.py`](../../../../tests/operators/models/deepseek_v4_1/test_compressor.py)。CPU 参考把一个请求建模为其完整组读取的行序列：`start_pos` 之前的位置来自 cache，新 token 来自投影。

| 输出 | atol | rtol |
| --- | --- | --- |
| `cmp_kv` | 0.015625 | 0.008 |
| `softmax_score`（仅 grad） | 1e-5 | 1e-5 |
| `kv`（仅 grad） | 1e-4 | 1e-4 |

Ascend950 实测：`cmp_kv` 最大绝对误差 7.8e-3（BF16）、6.1e-5（FP16）；`softmax_score` 1.2e-7；`kv` 为 0。用例覆盖 TH 环回（含奇数前缀、多请求、32 token、非零 `ape`、预填 cache 前缀、无 `seqused`/`start_pos`）、TH 线性、`[B,S,H]` 线性（含 `coff=2` 且 `start_pos>0` 的前缀组）、FP16，以及 `grad_enabled=True` 的中间量；空输入在公共入口下单独验证输出为空且 `state_cache` 不变；脚本另在不依赖公共样例的情况下逐元素核对 `state_cache` 的原地更新与第 0 维非连续的 `state_cache`。

[`test_compressor_sweep.py`](../../../../tests/operators/models/deepseek_v4_1/test_compressor_sweep.py) 是随机泛化精度扫描：对布局、dtype、H、D、`cmp_ratio`、`coff`、`cache_mode`、`ape`、`grad_enabled`、请求数（1–6）、段长、`seqused`/`start_pos` 是否存在及取值、`block_size`、零号块、第 0 维非连续与预填 cache 随机取值，经公共入口与同一份独立模型比对全部输出（`cmp_kv` 仅比已定义行、grad 中间量、原地 `state_cache`）。默认 24 条；`FLASHINFER_COMPRESSOR_SWEEP_CASES=300` 跑完整矩阵。随机范围较宽时（请求数至 8、`start_pos` 至 600、`block_size` 至 256、段长至 257）最大误差 `cmp_kv` 0.015625（BF16 1 ULP）、`state_cache` 4.0e-5、`softmax_score` 6.2e-6、`kv` 2.8e-5。

[`test_compressor.py`](../../../../tests/operators/models/deepseek_v4_1/test_compressor.py) 另覆盖约束与回归用例：除 `state_cache` 外的输入与 `out` 非连续必须报错（`state_cache` 第 0 维非连续仍被接受）、`proj` 环形状与字节数由 tiling 决定且每次 `make_plan` 新建（T=6…32768）、不足一个 M tile 的尾部（T=1…33 等）与长序列多轮环回、批量 SIMD 路径的尾组 token 写回与环回前缀重写（见下）。

`test_batched_path_persists_the_trailing_tokens` 是批量 SIMD 路径写回的回归测试：请求末尾未凑齐一个组的 token（以及跨轮时本轮结束在其内部的那个组的行）在 `state_cache` 里必须由请求首核写回；用例覆盖 TH/`[B,S,H]`、`cache_mode` 1/2、BF16/FP16、带 `ape`、带预填前缀、第 0 维非连续 `state_cache`（D=128，两请求各 131 token），以及 B=3 S=1501、D=512 的多轮用例，逐元素比对 `state_cache` 与全部输出。

`test_compressor_sweep.py` 另有 17 条定向边界用例（`test_directed_edges`：非 2 次幂与 1/1023/1024 的 `block_size`、`cmp_ratio` 4 与 128 下带奇数前缀的环回绕回、0 token 请求、带部分请求与前缀的 token 对齐输出、H=10240 fp16 + grad、strided cache 的 coff 2）和一条回归用例 `test_batched_path_persists_tail_group_tokens`（多请求 D=128 批量路径尾组 token 的写回，线性与环回各一）。

公共用例共 13 条。A2/A3 使用其中的 12 条，排除环形缓存的梯度用例。Ascend950 的 CATLASS DSL 实现（`catlass_dsl/deepseek_v4_1/compressor/Ascend950`）全部运行；用例不取 `aot_runtime`（该 fixture 会设 `FLASHINFER_NPU_JIT_DISABLE=1`，使调用时编译的后端不可用）。

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../../tests/README.md#怎么跑)。
