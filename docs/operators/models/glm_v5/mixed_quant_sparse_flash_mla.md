# mixed_quant_sparse_flash_mla

## 产品支持情况

- **Ascend950DT / Ascend950PR（A5）**：`catlass_dsl` JIT 后端，Group-128 **FP8 E4M3FN** 656 字节分页缓存。需要 `catlass-dsl` extra（`ascend-catlass==2.3.0`）并启用 JIT，支持 eager 和预热后的 ACL Graph。
- **Ascend910B（A2） / Ascend910C（A3）**：`ascendc` AOT 后端（共享 `arch22` 源码，A2 已实机验证，A3 已交叉编译、真机待验证），Group-128 **有符号 INT8** 656 字节分页缓存，支持 `N1 ∈ {4, 8, 16, 64}`、变长 `cu_seqlens_q` 与尾部 padding 行。推理专用。

## 功能说明

GLM V5 的双路量化稀疏注意力（QSMLA）在 Prefill 和 Decode 时都使用 CSA 模式。使用 GLM 的 128 通道一组、FP32 scale 缓存格式，固定 `cmp_ratio=1`、`ori_mask_mode=4` 和 `cmp_mask_mode=3`。对请求内从零开始的第 `r` 个 Query，ORI、CMP 各自用本路实际长度计算可见右端点 `e=max(0, length-S1+r+1)`。

- ORI 读取 `[max(0,e-128),e)` 内的原始 KV。
- CMP 检查前 `min(2048,e)` 个逻辑索引，遇到首个 `-1` 停止。越界 token 和无效物理页不参与计算，重复合法项各自计入。
- 两路拼接后共同做 softmax。QK 使用 512 个 NoPE 和 64 个已旋转的 RoPE 通道，PV 只使用 512 个 NoPE 通道。

令 $I=I_{\mathrm{ORI}}\mathbin{\Vert}I_{\mathrm{CMP}}$ 为两路有效条目拼接得到的序列，保留重复项。对每个 Query 头 $h$，$k_j=[k_j^{\mathrm{NoPE}},k_j^{\mathrm{RoPE}}]$，$v_j=k_j^{\mathrm{NoPE}}$，$\alpha$ 为 `softmax_scale`。当 $I$ 非空时，两路共享同一个分母：

$$
\ell_{hj}=\alpha\,q_h^\top k_j,\qquad
Z_h=\sum_{j\in I}\exp(\ell_{hj}),\qquad
O_h=\frac{\sum_{j\in I}\exp(\ell_{hj})\,v_j}{Z_h},\qquad
\mathrm{LSE}_h=\log Z_h.
$$

此处不加入 sink 项，也不对 ORI、CMP 分别做 softmax。

## 函数原型

GLM V5 版本仅在 `flashinfer.glm_v5` 下提供。执行 `from flashinfer import glm_v5` 后，可用 `glm_v5.mixed_quant_sparse_flash_mla(...)` 调用。

```python
import flashinfer

flashinfer.glm_v5.mixed_quant_sparse_flash_mla(
    query, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
    cmp_sparse_indices, ori_lengths, cmp_lengths, *,
    cu_seqlens_q=None, return_softmax_lse=False, softmax_scale=1 / 24,
    out=None, backend=None, kernel_id=None,
)
```

## 参数说明

输入须位于同一张 NPU 上。除 `ori_kv`、`cmp_kv` 的首轴外，所有输入均须连续。`B` 为请求数，`T` 为全部请求的 Query token 总数。每个请求的 Query 长度 `S1` 由相邻偏移量之差给出。单请求支持 `S1=1～65536`，变长批次允许个别请求为空。`B=1～20`、`S1=1～20` 和 Prefill `S1=1024、4096、8192` 是模型性能采样点，不是接口上限。更大的批次和更长的请求按同一规则执行，实际规模受可用显存和 INT32 行号范围约束。`S2` 为有效 KV 长度，受各自页表容量约束，最大为 `128*8192=1048576`。

| 参数 | 类型、形状及约束 |
| --- | --- |
| `query` | BF16，TND `[T,N1,576]`，`B` 和 `T` 均为正数且小于 `2**31`。A5 固定 `N1=64`；A2/A3（INT8 路径）支持 `N1 ∈ {4, 8, 16, 64}`。RoPE 已由调用方编码。 |
| `ori_kv`、`cmp_kv` | 各自的分页缓存 `[P,128,1,656]`，`1 ≤ P < 2**25`。A5 接受 `uint8` 或 `float8_e4m3fn`（FP8 E4M3FN NoPE，支持首轴非连续页）；A2/A3 接受连续 `int8`（有符号 INT8 NoPE）。 |
| `ori_block_table`、`cmp_block_table` | INT32 `[B,W]`，`1 ≤ W ≤ 8192`。两路页数和页表宽度可以不同。 |
| `cmp_sparse_indices` | INT32 `[T,2048]` 或 `[T,1,2048]`，每行是请求内的逻辑 token 下标。 |
| `ori_lengths`、`cmp_lengths` | INT32 `[B]`，各路有效 KV 长度在对应的 `[0,128*W]` 内。 |
| `cu_seqlens_q` | 可选 INT32 `[B+1]`，从 `0` 到 `T` 非递减（A2/A3 支持 `cu_seqlens_q[-1] < T` 的尾部 padding 行），允许单个请求为空。省略时各请求等长，`T=B*S1`。 |
| `return_softmax_lse` | 设为 `True` 时保存每行每个头的 log-sum-exp。 |
| `softmax_scale` | QK 分数的缩放因子，须为可表示成 FP32 的有限数，默认 `1/24`。 |
| `out` | 可选的 `(attention_out, softmax_lse)` 连续输出缓冲区，形状和类型见下表。 |
| `backend`、`kernel_id` | 可显式指定 `backend="catlass_dsl"`（A5）、`backend="ascendc"`（A2/A3）或下表中的实现 ID；默认 `auto` 按芯片与 KV 数据类型自动路由。 |

`ori_kv` 和 `cmp_kv` 在 A5 上可以独立使用页间有间隔的基础格式视图，例如一路为 `pool[1::2]`、另一路连续；页内必须连续（`stride(1)=656`、`stride(3)=1`），多页时 `stride(0) ≥ 128*656 = 83968`，不支持重叠页或广播页。A2/A3 的 INT8 `ascendc` 路径要求两路 KV 均为连续张量（`stride(0) = 128*656 = 83968`）。每路页表中的物理页号 `p` 以该路视图为准，页内第 `a` 条记录的起始地址相对页首偏移 `656*a` 字节。

每条记录依次存放 512 字节量化 NoPE（A5 为 E4M3FN，A2/A3 为有符号 INT8）、128 字节 BF16 RoPE 和 16 字节 FP32 scale。第 `g` 个 scale 作用于 NoPE 通道 `[128*g,128*(g+1))`。旧的 648 字节、页尾 E8M0 缓存不能直接按新布局解释，需要重新打包。见 [pack_pages](../../../../flashinfer/operators/models/glm_v5/_online_reference.py) 与 [pack_int8_pages](../../../../flashinfer/operators/models/glm_v5/mixed_quant_sparse_flash_mla/reference.py)。

## 输出说明

| 返回值 | 形状与类型 |
| --- | --- |
| `attention_out` | BF16 `[T,N1,512]`。 |
| `softmax_lse` | FP32，开启 LSE 时为 `[1,T,N1]`，关闭时为 `[0]`。 |

两路都没有有效 KV 的行（以及 A2/A3 尾部 padding 行），`attention_out` 为零；开启 LSE 时，A5 返回 `0.0`，A2/A3 返回 `-inf`。

## 实现

| kernel ID | 编译方式 | 图能力 |
| --- | --- | --- |
| `catlass_dsl/glm_v5/mixed_quant_sparse_flash_mla/Ascend950` | `jit` | `capture_safe`，须预热 |
| `ascendc/glm_v5/mixed_quant_sparse_flash_mla/native/Ascend910B` | `aot` | `capture_safe`（910B3 `torch.npu.NPUGraph` 已验证） |
| `ascendc/glm_v5/mixed_quant_sparse_flash_mla/native/Ascend910C` | `aot` | `capture_safe`（共享 `arch22` 实现，A3 仅交叉编译，真机回放待验证） |

[Runner](../../../../flashinfer/catlass_dsl/models/glm_v5/mixed_quant_sparse_flash_mla/runner.py) 通过 `PreparedLaunch` 向当前 TorchNPU 流提交一次 [融合核](../../../../flashinfer/catlass_dsl/models/glm_v5/mixed_quant_sparse_flash_mla/kernels.py)。核内读取实时长度、偏移与两路页表，先处理右对齐的 ORI 窗口，再按原槽位处理 CMP，沿用同一行的 Online Softmax 状态。设置 `FLASHINFER_NPU_JIT_DISABLE=1` 会拒绝该实现。

**Host 分发**：A5 上的普通 eager 调用会按张量的形状、类型、步长、物理格式及算子参数复用已验证的 Runner 和输出规格，不需要预加载 ACLNN adapter。每次仍绑定当前输入并分配新输出。`ori_lengths` 和 `cmp_lengths` 可以传同一个张量，也可以在后续调用改为独立张量。`out=`、编译和捕图通过已注册的 Torch 算子调用同一设备核。设置 `FLASHINFER_NPU_DISABLE_FASTPATH=1` 可关闭专用分发。

**分核**：支持 1～36 个 Cube 核的配置，无需传入核数。每次调用读取设备核数及可用的设备、当前流配额。每个混合块使用 1 个 Cube 和 2 个 Vector，启动块数为 `min(T, 可用 Cube 数, 可用 Vector 数 // 2)`。各块从自己的块号开始，按启动块数为步长处理 Query 行。28/56、32/64 配置下，主核最多分别启动 28、32 个块。ACL Graph 在捕图时确定分核，调整配额后需重新捕图。

**核内流水**：长 Query 使用 64 位地址偏移，不再按 8192 行拆分提交。Cube 搬入 Q 的同时，Vector 读取逻辑索引和页表，变长时按全局行号二分查找 `cu_seqlens_q`。物理索引保留在 UB，仅通过每行 32 字节的控制区通知 Cube 需要处理多少块。当前行最后一块 KV 完成打包后，Vector 复用原始 KV 缓冲区预取下一行索引和页表，与当前行的收尾计算重叠。详见[共享流水实现](../../../../flashinfer/catlass_dsl/models/glm_v5/quant_sparse_flash_attention/qsfa_online_pipeline.py)。

**分块计算**：设备端以 128 个槽为一块做 Online Softmax。设上一步的最大值、分母、分子为 `m, d, n`，当前块有效分数为 `x`：

```text
m_new = max(m, max(x))
r = exp(m - m_new)             # 历史结果的缩放系数
p = exp(x - m_new)             # 无效槽的权重为 0
d_new = r * d + sum(p)         # FP32
n_new = r * n + BF16(p) @ V    # BF16 输入，FP32 累加
```

分母为正时，最后输出 `BF16(n/d)` 和可选的 `m + log(d)`；空行按输出说明处理。没有虚拟项时，最大值初始化为最小有限 FP32 值，分母、分子均为零。Vector 确定最后一个有效块的位置，计算时只跳过全无效的尾块，不压紧中间空槽，也不按物理地址重排。预取下一块 KV 不改变当前块的舍入顺序。

### ACL Graph

支持 `torch.npu.NPUGraph` 和 `torch.compile(..., backend="npugraph_ex", fullgraph=True, dynamic=False)`。捕图和 eager 使用相同的融合核和分核策略。捕图时由 [算子捕图适配层](../../../../flashinfer/catlass_dsl/models/glm_v5/_capture.py) 用零拷贝 DLPack 视图为提交队列保留张量，避免图内临时空间上的流事件阻止内存池保存状态。

使用 `torch.compile` 直接传入首轴非连续的 KV 时，设置 `options={"clone_input": False}`，并在预热、捕图和回放时保持 KV 地址和步长不变。否则当前 `npugraph_ex` 默认会在算子外把输入复制成连续张量，改变预热时的布局。原生 `torch.npu.NPUGraph` 不需要该选项。改变页步长后应重新捕图。

捕图前用相同的形状、数据类型和选项预热。使用 `torch.npu.NPUGraph` 时，回放期间保持张量地址固定，可原地修改数据、长度、页表及已传入的 `cu_seqlens_q`。eager 检查偏移量的值，捕图和回放不读回 CPU；调用方必须保证每次更新后的偏移量合法。TorchNPU 2.14.0 支持在 `TASK_QUEUE_ENABLE=0` 或 `1` 下捕图，取 `2` 时运行时会拒绝开始捕图。

## 数值验证

[专项测试](../../../../tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py) 使用[确定性样例](../../../../flashinfer/operators/models/glm_v5/mixed_quant_sparse_flash_mla/cases.py)，覆盖 `S1=1～20`、Prefill、跨块峰值变化和近抵消、部分尾页、空行、FP8 视图、两路 KV 独立页步长、变长回放、非默认流和 `out=`。公共接口验收按输出逐元素比较，注意力输出使用 `atol=0.006, rtol=0.02`，LSE 使用 `atol=0.0001, rtol=0`。双标杆测试另行检查逐 token 相对 L2。[CPU 标杆](../../../../flashinfer/operators/models/glm_v5/_online_reference.py) 直接读取相同的打包字节。各条路径均先用 FP32 乘反量化因子，再转 BF16 得到模型定义的 K/V。低精度标杆逐块模拟上述舍入顺序；高精度标杆将这些输入提升到 FP64，独立做整行 softmax 和加权求和，不复用设备归约。对每个 token 将 64 个头展平，计算 `||Y-Yref||₂ / max(||Yref||₂,1e-8)`。所有行相对 BF16 计算路径均须小于 `0.012`，相对 FP64 路径均须小于 `0.014`。LSE 绝对误差上限为 `1e-4`。

短序列测试还使用 `golden(..., dense_fp32=True)` 复现 GLM 模型测试的计算口径：反量化后取有效的 BF16 K/V，整行在 FP32 计算 QK、softmax 和 PV，不在中间舍入概率。按每个 token、每个头分别计算相对 L2，最大值须小于 `0.01`。

```bash
TASK_QUEUE_ENABLE=1 python -B tools/run_regression.py --soc A5 \
  tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py
```
