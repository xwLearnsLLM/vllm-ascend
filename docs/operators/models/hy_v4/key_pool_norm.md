# key_pool_norm

## 产品支持情况

`flashinfer.hy_v4.key_pool_norm` 面向 Ascend950（A5），使用 Ascend C 后端。已在 Ascend 950DT 上验证公开接口和 ACL Graph 固定地址回放。

## 功能说明

KeyPoolNorm 将 HY V4 的每组 `R = cmp_ratio` 个 token 压缩为一行 Key。对一个完整组 `X`（形状为 `[R, H]`），先计算两路投影，再对每个输出通道沿组内 token 维做 softmax 加权求和。

```python
K = X @ wk.T
G = X @ gate_weight.T
P = softmax(G + ape, dim=0)
y = (P * K).sum(dim=0)
```

`state_cache`、`cache_block_table` 和 `start_pos` 决定调用模式。仅传其中一项或两项会触发 `ValueError`。

| 调用模式 | 三个缓存参数 | 分组与尾部处理 |
| --- | --- | --- |
| 无缓存 | 全部为 `None` | 每条序列从头分组。只投影完整组，跳过不足一组的尾部。 |
| 分页缓存 | 全部传入 | 按 `start_pos` 从缓存取出上一组尚未凑齐的投影，与当前输入拼接。将本次末尾未成组的新投影原地写入缓存。 |

无缓存时可传入 `rms_norm_weight`，对每行池化结果的 128 个通道做 RMSNorm。此时同时传入 `cos` 和 `sin` 可启用 RoPE。前 64 个通道保留归一化结果，后 64 个通道按相邻奇偶通道配对旋转，先存放 32 个实部，再存放 32 个虚部。RMSNorm 和 RoPE 均使用 FP32 计算，最后统一转换为 BF16。省略权重和旋转因子时直接返回 FP32 池化结果。

```python
scale = rsqrt(y.square().mean(dim=-1, keepdim=True) + norm_eps)
y = y * scale * rms_norm_weight
if cos is not None:
    even, odd = y[..., 64::2], y[..., 65::2]
    y = torch.cat((y[..., :64], even * cos - odd * sin, odd * cos + even * sin), dim=-1)
pooled_key = y.bfloat16()
```

调用方按每个完整组首个 token 的原始位置准备旋转因子。对于 `S=9`、`R=4`，每条序列提供第 0 和第 4 个 token 对应的两行因子。尾部第 8 个 token 跳过。与先输出 BF16 再单独执行 RoPE 的路径相比，融合路径省去一次中间舍入，后 64 个通道可能出现数值差异。

## 函数原型

```text
flashinfer.hy_v4.key_pool_norm(
    hidden_states,
    wk,
    gate_weight,
    ape,
    state_cache=None,
    cache_block_table=None,
    start_pos=None,
    *,
    cos=None,
    sin=None,
    cu_seqlens=None,
    cmp_ratio=4,
    norm_eps=1e-6,
    rotary_mode=1,
    rms_norm_weight=None,
    backend=None,
    kernel_id=None,
)
```

`*` 后的参数仅支持按关键字传入。该接口使用单一 Torch Schema `flashinfer::key_pool_norm`，由算子分配并返回一个新张量，签名中无 `out=` 参数。

## 参数说明

`B` 为序列数，`S` 为 BSH 中每条序列本次输入的 token 数，`T` 为 TH 中所有序列本次输入的 token 总数。`H` 为输入维度，`D` 为投影维度，`R` 为压缩率。`N` 为物理页数，`BS` 为每页的 token 数，`L` 为每条序列的页表长度。

| 参数 | 方向 | 类型 | 形状 | 说明 |
| --- | --- | --- | --- | --- |
| `hidden_states` | 输入 | FP32、FP16 或 BF16 | `[B, S, H]` 或 `[T, H]` | BSH 为等长序列，TH 为按序列拼接的变长输入。 |
| `wk` | 输入 | 同 `hidden_states` | `[D, H]` | Key 投影权重。 |
| `gate_weight` | 输入 | 同 `hidden_states` | `[D, H]` | 门控投影权重。 |
| `ape` | 输入 | FP32 | `[R, D]` | 加到门控投影上的组内位置偏置。 |
| `state_cache` | 输入、原地更新 | FP32 | `[N, BS, 2*D]` | 前 D 列存 K，后 D 列存加偏置前的 G。 |
| `cache_block_table` | 输入 | INT32 | `[B, L]` | 将每条序列的逻辑页映射到物理页。 |
| `start_pos` | 输入 | INT32 | `[B]` | 每条序列本次首个 token 的绝对位置，从 0 开始。 |
| `cos`、`sin` | 输入 | FP32 | `[B, S // R, 32]` | 两者同时传入或同时省略。启用 RoPE 需使用无缓存模式，传入 `rms_norm_weight` 并设置 `rotary_mode=1`。 |
| `cu_seqlens` | 输入 | INT32 | `[B+1]` | TH 必传的累积长度，首项为 0，末项为 T，单调不减。BSH 传 `None`。 |
| `cmp_ratio` | 输入 | int | 标量 | 压缩率 R，默认 4，取值见下表。 |
| `norm_eps` | 输入 | float | 标量 | RMSNorm 的稳定项，须为 FP32 可表示范围内的有限正数，默认 `1e-6`。 |
| `rotary_mode` | 输入 | int | 标量 | 默认 1，表示相邻通道配对、实部和虚部分半输出。省略旋转因子时可取 0 或 1。 |
| `rms_norm_weight` | 输入 | FP32 | `[D]` | 仅无缓存时可传。分页缓存模式须为 `None`。 |
| `backend` | 输入 | str 或 `flashinfer.Backend` | — | 默认为 `None`，可指定 `"ascendc"`。 |
| `kernel_id` | 输入 | str | — | 默认为 `None`，可指定下方实现表中的 Kernel ID。 |
| `pooled_key` | 返回值 | 见下表 | 见输出说明 | 每个完整组对应一行压缩后的 Key。 |

### 维度约束及 dtype 组合

| 模式 | 布局 | 输入及投影权重 | H | D | R | 输出 |
| --- | --- | --- | --- | --- | --- | --- |
| 无缓存 | BSH | FP32 | 128 | 128 | 4 | FP32 |
| 无缓存，融合 RMSNorm，可选 RoPE | BSH | FP32 | 128 | 128 | 4 | BF16 |
| 分页缓存 | BSH、TH | FP32 | 128 | 128 | 4 | FP32 |
| 分页缓存 | BSH、TH | FP16 或 BF16 | 1024 至 10240，且为 512 的倍数 | 128 或 512 | 2 至 128 | 同输入 |

- 所有张量须位于同一张 NPU，使用 ND 格式。`hidden_states` 的元素数上限为 `2**32 - 1`。
- 除 `state_cache` 外，所有输入张量须连续。`state_cache` 允许页间留空，步长为 `(page_stride, 2*D, 1)`，其中 `BS*2*D <= page_stride <= 2**31 - 1`，单位为元素。
- 分页缓存要求 `1 <= BS <= 1024`、`L >= 1`。物理页 0 保留。调用方须保证每个访问位置 `p >= 0`，且 `p // BS < L`。序列 `b` 的物理页号 `cache_block_table[b, p // BS]` 须在 `[1, N-1]` 内，页内偏移为 `p % BS`。

## 输出说明

对于起始位置为 `p`、本次长度为 `s` 的序列，本次新完成的组数为 `m = (p + s) // R - p // R`。分页缓存模式按容量分配输出，超出有效行的部分未定义。

| 模式 | `pooled_key` 形状 | 有效范围 |
| --- | --- | --- |
| 无缓存 BSH | `[B, S // R, D]` | 全部有效。`S < R` 时返回 `[B, 0, D]`。 |
| 分页缓存 BSH | `[B, (S + R - 1) // R, D]` | 每条序列从第 0 行起读取前 `m` 行，`s = S`。 |
| 分页缓存 TH | `[min(T, T // R + B), D]` | `s = cu_seqlens[b+1] - cu_seqlens[b]`。按序列顺序紧密排列，读取前 `sum(m)` 行。 |

例如 `R=4`、`p=3`、`s=2` 时，缓存中的 3 个 token 与第一个新 token 组成一组，输出 1 行。第二个新 token 的投影写回缓存，供下次调用使用。

## 调用示例

下例在 Ascend950 上演示无缓存融合模式和分页缓存模式，两个调用使用相同的投影权重。

```python
import torch
import torch_npu
import flashinfer

B, S, H, D = 16, 4, 128, 128
x = torch.randn(B, S, H, dtype=torch.float32, device="npu")
wk = torch.randn(D, H, dtype=torch.float32, device="npu")
gate = torch.randn_like(wk)
ape = torch.zeros(4, D, dtype=torch.float32, device="npu")
gamma = torch.ones(D, dtype=torch.float32, device="npu")

# 每条序列输出一行，融合 RMSNorm 和 BF16 转换。
pooled = flashinfer.hy_v4.key_pool_norm(x, wk, gate, ape, rms_norm_weight=gamma)
assert pooled.shape == (B, 1, D) and pooled.dtype == torch.bfloat16

# 示例中每条序列从不同位置开始，按完整组的首个位置生成旋转因子。
positions = torch.arange(B, device="npu")[:, None] + torch.arange(S // 4, device="npu") * 4
inv_freq = 10000.0 ** (-torch.arange(32, dtype=torch.float32, device="npu") / 32)
phase = positions[..., None].float() * inv_freq
rotated = flashinfer.hy_v4.key_pool_norm(
    x, wk, gate, ape, rms_norm_weight=gamma, cos=phase.cos(), sin=phase.sin()
)
assert rotated.shape == (B, S // 4, D) and rotated.dtype == torch.bfloat16

# 每条序列独占一页，物理页 0 保留。前 3 个 token 只更新缓存。
cache = torch.zeros(B + 1, 16, 2 * D, dtype=torch.float32, device="npu")
table = torch.arange(1, B + 1, dtype=torch.int32, device="npu").view(B, 1)
start = torch.zeros(B, dtype=torch.int32, device="npu")
flashinfer.hy_v4.key_pool_norm(x[:, :3].contiguous(), wk, gate, ape, cache, table, start)

# 追加第 4 个 token，与缓存中的 3 个 token 合成一组。
start.fill_(3)
pooled = flashinfer.hy_v4.key_pool_norm(x[:, 3:].contiguous(), wk, gate, ape, cache, table, start)
assert pooled.shape == (B, 1, D) and pooled.dtype == torch.float32
```

## 实现

| 后端 | SoC | 编译方式 | Kernel ID |
| --- | --- | --- | --- |
| `ascendc` | `Ascend950` | AOT | `ascendc/hy_v4/key_pool_norm/native/Ascend950` |

[公共接口](../../../../flashinfer/operators/models/hy_v4/key_pool_norm/operator.py) · [实现声明](../../../../flashinfer/ascendc/models/hy_v4/key_pool_norm/implementation.py) · [设备源码](../../../../csrc/kernels/models/hy_v4/key_pool_norm/op_kernel/key_pool_norm.cpp)

## ACL Graph

实现声明为 `CAPTURE_SAFE`。捕获前先用目标输入预热公开接口。回放时固定张量地址、形状、步长、dtype、设备和主机端参数，原地更新输入内容。分页缓存模式可原地更新 `start_pos` 和缓存内容。切换模式、更换缓冲区或改变输入形状时需重新捕获。

## 数值验证

- [CPU 参考实现](../../../../flashinfer/operators/models/hy_v4/key_pool_norm/cases.py)使用 FP64 计算无缓存池化、RMSNorm 和可选 RoPE，覆盖空输入、非整组尾部、长序列及 `[1024, 4, 128]`。分页缓存另有用例检查有效输出及尾部写回。
- [公开接口测试](../../../../tests/operators/models/hy_v4/test_key_pool_norm.py)在 Ascend 950DT、CANN 9.3.0、torch_npu 2.11.0.post3 上验证了 19 组 ACL Graph 用例。每组交替更新输入并回放 4 次，有效输出和更新后的整份缓存均与对应 Eager 结果一致。覆盖 FP32 无缓存、融合 RMSNorm、融合 RMSNorm 和 RoPE，以及 FP32、FP16、BF16 的分页 BSH 和 TH。
