# compressor

面向 Ascend 950 的 CATLASS Python Compressor 算子。公共入口为
[`flashinfer.deepseek_v4_1.compressor`](../../../../../docs/operators/models/deepseek_v4_1/compressor.md)：
把每个 token 经 `wkv`、`wgate` 投影后按 `cmp_ratio` 分组做逐通道 softmax 池化，
再对压缩后的整行做 FP32 RMSNorm，并原地更新 `state_cache`。
[`implementation.py`](implementation.py) 注册后端，[`runner.py`](runner.py) 负责编译与启动
[`kernels.py`](kernels.py) 中的单个 C1V2 混合 kernel `compressor_fused`。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR&950DT 系列产品 | √ |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

本算子依赖 CATLASS Python 2.3.0（可选依赖 `ascend-catlass`），安装方式：

```bash
python -m pip install .[catlass-dsl]
```

或在已有环境中单独安装：

```bash
python -m pip install "ascend-catlass==2.3.0"
```

`FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。

## 接口

```python
import flashinfer

cmp_kv, softmax_score, kv = flashinfer.deepseek_v4_1.compressor(
    x, wkv, wgate, state_cache, norm_weight,
    ape=ape, state_block_table=block_table, cu_seqlens=cu_seqlens,
    seqused=seqused, start_pos=start_pos,
    cmp_ratio=2, coff=1, cache_mode=2, backend="catlass_dsl",
)
```

框架注册的算子 ID 为 `deepseek_v4_1.compressor`，公共入口为
`flashinfer.deepseek_v4_1.compressor`，后端实现 ID 为
`catlass_dsl/deepseek_v4_1/compressor/Ascend950`。实现使用 JIT，注册为 `CAPTURE_SAFE`。
PyTorch Meta 与调度模式调用经过 `torch.ops.flashinfer.compressor`，该桥声明
`state_cache` 为 `Tensor(a!)`（原地修改），并同时携带 `backend` / `kernel_id` 两个
可选属性。`state_block_table` 必传；`cu_seqlens`
仅在 `[T,H]` 输入时必传，`[B,S,H]` 输入必须为 `None`。

### 图模式

在非默认 capture stream 上直接调用 `flashinfer.deepseek_v4_1.compressor(...)` 捕获和重放，
无需预先 prepare。以下用法在 950DT 环境验证（支持 `auto_dispatch_capture=False` 与
`auto_dispatch_capture=True`）：

```python
import torch
import torch_npu
import flashinfer

stream = torch.npu.Stream(device=x.device)
with torch.npu.stream(stream):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
        cmp_kv, softmax_score, kv = flashinfer.deepseek_v4_1.compressor(
            x, wkv, wgate, state_cache, norm_weight,
            ape=ape, state_block_table=block_table, cu_seqlens=cu_seqlens,
            seqused=seqused, start_pos=start_pos,
            cmp_ratio=2, coff=1, cache_mode=2,
        )
    graph.replay()
```

重放复用捕获时的输入地址、形状、类型与 `state_cache` 绑定；激活内容可在重放前原地更新。
捕获期间 workspace 仍由 `make_plan` 每次调用新建，落在 graph 自己的内存池里，不跨调用缓存。
`GraphReplaySpec.tensor_metadata` 声明了图用例 `decode_6x5120` 的固定张量形状与 dtype。

## 形状与约束

- 输入为 `[B,S,H]` 或 `[T,H]`；`H` 为 1024..10240 且为 512 的倍数，`D` 为 128 或 512，
  `cmp_ratio ∈ {2,4,8,16,32,64,128}`，`coff ∈ {1,2}`，`block_size ∈ [1,1024]`。
- `x`、`wkv`、`wgate`、`norm_weight` 同为 bfloat16 或 float16；`state_cache`、`ape`
  固定 float32；控制张量固定 int32。投影、softmax、池化与 RMSNorm 全程 FP32，仅
  `cmp_kv` 落回输入 dtype。
- 除 `state_cache` 外所有输入必须连续；`state_cache` 只允许第 0 维非连续，以
  `as_strided` 视图绑定，不做数据拷贝。
- `cache_mode=1`（线性）：`state_block_table` 为 `[B, maxBlockNumPerBatch]`，块号 0
  表示跳过写入；`cache_mode=2`（环回）：只支持 `coff=1`，`state_block_table` 为 `[B]`，
  每个请求独占一个块，槽位为 `pos % block_size`，`blocks >= B`。
- 空输入（`x` 的 `B`/`S`/`T` 为 0）不发射 kernel，输出为空形状，`state_cache` 不变。
- 块表索引须在 `[0, blocks)` 内；线性模式非零块号不得重复。

更多参数、输出形状、数学定义与性能见
[`docs/operators/models/deepseek_v4_1/compressor.md`](../../../../../docs/operators/models/deepseek_v4_1/compressor.md)。

## 测试

```bash
python -B -m pytest tests/operators/models/deepseek_v4_1/test_compressor.py \
    tests/operators/models/deepseek_v4_1/test_compressor_contract.py \
    tests/operators/models/deepseek_v4_1/test_compressor_sweep.py
```

公共用例 13 条覆盖 BF16/FP16、环回/线性、`coff=2`、`ape`、grad 中间量、空输入与
第 0 维非连续的 `state_cache`；sweep 默认 24 条（`FLASHINFER_COMPRESSOR_SWEEP_CASES=300`
跑完整矩阵）并附 17 条定向边界；图捕获用例覆盖 5 个配置 × 2 条入口。
