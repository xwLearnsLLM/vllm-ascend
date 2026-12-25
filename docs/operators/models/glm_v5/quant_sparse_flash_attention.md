# quant_sparse_flash_attention

## 产品支持情况

Ascend950DT / Ascend950PR（A5），推理专用，支持 eager 和预热后的 ACL Graph。安装 `catlass-dsl` extra（`ascend-catlass==2.3.0`），加载 CANN 与 TorchNPU 环境，并启用 JIT。

## 功能说明

GLM V5 的单路量化稀疏注意力（QSFA）从一个分页 KV 池中按稀疏索引选取 token。每个 token 的 512 个 FP8 NoPE 通道分为四组，每组乘对应的 FP32 scale 后恢复到 BF16。QK 使用 512 个 NoPE 和 64 个预先旋转的 RoPE 通道。仅显式传入 `sinks` 时，softmax 分母才包含每个头的 sink 项。PV 只累加选中 token 的 NoPE 通道。

对一个 Query 的第 $h$ 个头，记经过 `sparse_mode`、`topk_lengths` 和页表筛选后的有效索引序列为 $I$。令 $k_j=[k_j^{\mathrm{NoPE}},k_j^{\mathrm{RoPE}}]$，$v_j=k_j^{\mathrm{NoPE}}$，未传 `sinks` 时 $b_h=0$，传入时 $b_h=\exp(\mathrm{sinks}[h])$，$\alpha$ 为 `softmax_scale`。当 $Z_h>0$ 且可见范围非空时，计算为：

$$
\ell_{hj}=\alpha\,q_h^\top k_j,\qquad
Z_h=b_h+\sum_{j\in I}\exp(\ell_{hj}),\qquad
O_h=\frac{\sum_{j\in I}\exp(\ell_{hj})\,v_j}{Z_h},\qquad
\mathrm{LSE}_h=\log Z_h.
$$

sink 只参与归一化，不提供 value。例如只有一个有效项且分数为零时，省略 `sinks` 会输出该项的 V；显式传入全零 `sinks` 则输出 V 的一半。因果掩码下没有可见 KV 的行按下文的空行规则返回。

## 函数原型

GLM V5 版本仅在 `flashinfer.glm_v5` 下提供。执行 `from flashinfer import glm_v5` 后，可用 `glm_v5.quant_sparse_flash_attention(...)` 调用。

```python
import flashinfer

flashinfer.glm_v5.quant_sparse_flash_attention(
    query, kv, sparse_indices, block_table, kv_lengths, *,
    cu_seqlens_q=None, topk_lengths=None, sinks=None,
    softmax_scale=576**-0.5, sparse_mode=3, return_softmax_lse=False,
    out=None, backend=None, kernel_id=None,
)
```

## 参数说明

输入须位于同一张 NPU 上。除 `kv` 的首轴外，所有输入均须连续。`B` 为请求数，`T` 为所有请求的 Query token 总数。每个请求的 Query 长度 `S1` 由相邻偏移量之差给出。单请求支持 `S1=1～65536`，变长批次允许个别请求为空。`B=1～20`、`S1=1～20` 和 Prefill `S1=1024、4096、8192` 是模型性能采样点，不是接口上限。更大的批次和更长的请求按同一规则执行，实际规模受可用显存和 INT32 行号范围约束。`S2` 为有效 KV 长度，受各自页表容量约束，最大为 `128*8192=1048576`。

| 参数 | 类型、形状及约束 |
| --- | --- |
| `query` | BF16，TND `[T,64,576]`，各请求顺序拼接，`B` 和 `T` 均须小于 `2**31`。 |
| `kv` | `uint8` 或 `float8_e4m3fn` 字节视图 `[P,128,1,656]`，`1 ≤ P < 2**25`。每条记录依次保存 512 字节 E4M3FN NoPE、128 字节 BF16 RoPE 和 16 字节 FP32 scale。 |
| `sparse_indices` | INT32 `[T,2048]` 或 `[T,1,2048]`。使用请求内逻辑 token 下标。`-1`、越界索引和无效页只屏蔽当前槽，不截断后续有效项；重复项分别计入。 |
| `block_table` | INT32 `[B,W]`，`1 ≤ W ≤ 8192`。每个条目是相应逻辑页对应的物理页号。 |
| `kv_lengths` | INT32 `[B]`，每个请求的有效 KV 长度，范围为 `[0,128*W]`。 |
| `cu_seqlens_q` | 可选 INT32 `[B+1]`，从 `0` 到 `T` 的非递减累计偏移。省略时要求 `T` 为 `B` 的正整数倍。 |
| `topk_lengths` | 可选 INT32 `[T]` 或 `[T,1]`，限制每个 Query 检查的前缀槽数，最多 2048。 |
| `sinks` | 可选 FP32 `[64]`，每头一个零 value 虚拟项的 logit。`None` 表示没有虚拟项。 |
| `softmax_scale` | 可表示成 FP32 的有限数，默认 `1/24`。 |
| `sparse_mode` | `3` 为右对齐因果掩码。请求内第 `r` 行的可见范围为 `[0,max(0,kv_length-S1+r+1))`。`0` 允许从整个有效 KV 范围选取稀疏项。 |
| `return_softmax_lse` | 设为 `True` 时返回每行每头的 log-sum-exp。 |
| `out` | 可选的连续输出缓冲区 `(attention_out, softmax_lse)`，形状及类型见下表。 |
| `backend`、`kernel_id` | 可用 `backend="catlass_dsl"` 或下表中的实现 ID 显式选择。当前只有这一条实现，在满足支持条件时 `auto` 也会选中它。 |

`kv` 支持页间有间隔的基础格式视图，例如 `pool[1::2]`。页内必须连续（`stride(1)=656`、`stride(3)=1`），多页时 `stride(0) ≥ 128*656 = 83968`，不支持重叠页或广播页。页表中的物理页号 `p` 以传入的视图为准。内核直接从 `kv.data_ptr() + p*kv.stride(0) + a*656` 读取页内第 `a` 条记录，不复制整个 KV 池。两种 KV 类型均为每元素 1 字节。

## 输出说明

| 返回值 | 形状与类型 |
| --- | --- |
| `attention_out` | BF16 `[T,64,512]`。 |
| `softmax_lse` | FP32，开启时为 `[1,T,64]`，关闭时为 `[0]`。无有效槽时输出为零，LSE 为 `-inf`；仅当可见长度为正且显式提供 `sinks` 时，此类行的 LSE 为 `sinks`。 |

## 实现

| kernel ID | 编译方式 | 图能力 |
| --- | --- | --- |
| `catlass_dsl/glm_v5/quant_sparse_flash_attention/Ascend950` | `jit` | `capture_safe`，须预热 |

[Runner](../../../../flashinfer/catlass_dsl/models/glm_v5/quant_sparse_flash_attention/runner.py) 在等长时按形状确定请求边界，变长时在设备端读取 `cu_seqlens_q`。通过 `PreparedLaunch` 向当前 TorchNPU 流提交一次 [融合核](../../../../flashinfer/catlass_dsl/models/glm_v5/quant_sparse_flash_attention/kernels.py)。页表解析、注意力计算和空可见范围的 LSE 处理均在核内完成。设置 `FLASHINFER_NPU_JIT_DISABLE=1` 会拒绝该实现。

**Host 分发**：A5 上的普通 eager 调用会按张量的形状、类型、步长、物理格式及算子参数复用已验证的 Runner 和输出规格，不需要预加载 ACLNN adapter。每次仍绑定当前输入并分配新输出。`out=`、编译和捕图通过已注册的 Torch 算子调用同一设备核。设置 `FLASHINFER_NPU_DISABLE_FASTPATH=1` 可关闭专用分发。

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

分母为正时，最后输出 `BF16(n/d)` 和可选的 `m + log(d)`；空行按输出说明处理。没有虚拟项时，最大值初始化为最小有限 FP32 值，分母、分子均为零。Vector 确定最后一个有效块的位置，计算时只跳过全无效的尾块，不压紧中间空槽，也不按物理地址重排。预取下一块 KV 不改变当前块的舍入顺序。 显式传入 `sinks` 时，每头从 `m=sinks[h], d=1, n=0` 开始。

### ACL Graph

支持 `torch.npu.NPUGraph` 和 `torch.compile(..., backend="npugraph_ex", fullgraph=True, dynamic=False)`。eager 和捕图共用同一个 Runner 和融合核。未提供 `cu_seqlens_q` 时，按 `T // B` 选择等长路径。显式提供时，设备在每次执行时读取偏移量。即使捕图时各请求等长，回放时也可以在 `B` 和 `T` 不变的前提下调整各请求的 Query 长度。

使用 `torch.compile` 直接传入首轴非连续的 KV 时，设置 `options={"clone_input": False}`，并在预热、捕图和回放时保持 KV 地址和步长不变。否则当前 `npugraph_ex` 默认会在算子外把输入复制成连续张量，改变预热时的布局。原生 `torch.npu.NPUGraph` 不需要该选项。改变页步长后应重新捕图。

捕图时，[算子捕图适配层](../../../../flashinfer/catlass_dsl/models/glm_v5/_capture.py) 用零拷贝 DLPack 视图为提交队列保留张量，避免图内临时空间上的流事件阻止内存池保存状态。内核参数仍绑定原始张量。

- 先用相同的张量形状、类型和调用选项完成 JIT 预热。TorchNPU 2.14.0 下请在进程启动前设置 `TASK_QUEUE_ENABLE=0` 或 `1`。取 `2` 时运行时会拒绝开始捕图。
- 回放期间保持输入及预分配输出的地址不变。可以原地更新 Query、KV、页表、稀疏索引、有效长度以及已传入的 `cu_seqlens_q`、`topk_lengths` 和 `sinks`。改变形状、可选参数的有无、掩码、缩放系数或 LSE 开关时需重新预热和捕图。
- eager 检查偏移量是否从 `0` 开始、非递减且以 `T` 结束。捕图和回放期间不会将偏移量读回 CPU，调用方每次更新时都须满足上述条件。

```python
import torch
import torch_npu
import flashinfer

# args 为已准备好的五个必选输入，next_lengths 与 kv_lengths 同形状、同类型。
f = flashinfer.glm_v5.quant_sparse_flash_attention
args = (query, kv, sparse_indices, block_table, kv_lengths)
with torch.inference_mode():
    f(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        attention_out, softmax_lse = f(*args)
    kv_lengths.copy_(next_lengths)
    graph.replay()
    # 本次结果写入捕图时返回的 attention_out，下一次回放会覆盖它。
```

设备代码移植自 [QuantSparseFlashAttention 的 4de4acabfa10 版本](https://github.com/aaaakai/QuantSparseFlashAttention/tree/4de4acabfa103a91219526592e2f507f744a9640/operator)。

## 数值验证

[专项测试](../../../../tests/operators/models/glm_v5/test_quant_sparse_flash_attention.py) 覆盖 `S1=1～20`、等长与变长请求、两种掩码、可选 Top-K、sinks、空可见范围、FP8 视图、KV 首轴非连续、非默认流和 `out=`。图回放测试核对 eager 与捕图提交的编译内核及分核数量，并在原地更新输入后将回放结果与 eager 逐元素比较。[CPU 标杆](../../../../flashinfer/operators/models/glm_v5/_online_reference.py) 直接读取相同的打包字节。各条路径均先用 FP32 乘反量化因子，再转 BF16 得到模型定义的 K/V。低精度标杆逐块模拟上述舍入顺序；高精度标杆将这些输入提升到 FP64，独立做整行 softmax 和加权求和，不复用设备归约。输出使用 `atol=0.005, rtol=0.025`，LSE 使用 `atol=0.001, rtol=0.0005`。

短序列测试还使用 `golden(..., dense_fp32=True)` 复现 GLM 模型测试的计算口径：反量化后取有效的 BF16 K/V，整行在 FP32 计算 QK、softmax 和 PV，不在中间舍入概率。以每个 token 的 64 个头整体计算相对 L2，要求小于 `0.008`。

```bash
TASK_QUEUE_ENABLE=1 python -B tools/run_regression.py --soc A5 \
  tests/operators/models/glm_v5/test_quant_sparse_flash_attention.py
```
