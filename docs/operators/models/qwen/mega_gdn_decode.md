# mega_gdn_decode

`flashinfer.qwen.mega_gdn_decode` 将 Qwen 线性注意力（Gated DeltaNet, GDN）Decode / MTP-Verify 阶段的 QKVZ/BA 投影、因果卷积、RecoverSSM verify、门控归一化和本地 O 投影融合为一次设备调用。

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      ×     |
|<term>Atlas A3系列产品</term>|      √     |
|<term>Atlas A2系列产品</term>|      √     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 函数原型

```python
from flashinfer.qwen import mega_gdn_decode

o_local = mega_gdn_decode(
    x, qkvz_weight, ba_weight, o_weight, conv_weight, a_log, dt_bias,
    gated_norm_weight, conv_cache, checkpoint_state, replay_cache,
    query_start_loc, state_indices,
    qkvz_scale=qkvz_scale, ba_scale=ba_scale, o_scale=o_scale,
    gated_eps=1e-6, backend="ascendc",
)
```

PyTorch Custom Op 仅注册单一 AtenIR Schema：`flashinfer::mega_gdn_decode(...) -> Tensor`。输出 `o_local` 由算子内部自动新创建并返回（不再提供 `out=` 或 `mega_gdn_decode_out`）；`conv_cache` 与 `replay_cache` 原地更新，`checkpoint_state` 只读。

## 参数与几何约束

| 变量 | 取值或语义 |
| --- | --- |
| `(H,K,V)` | `(5120,8,24)`、`(2048,16,32)`、`(4096,4,16)`、`(2560,8,24)`、`(2560,16,48)`、`(2048,8,16)` |
| `Dk,Dv,W` | `128,128,4` |
| packed 输入 | BF16 `x[T,H]`，`0 <= T <= min(N*S, 2^31-1)`，`1 <= N <= M` |
| 元数据 | `query_start_loc[N+1]` 与 `state_indices[N]` 各自使用 INT32 或 INT64 |
| 状态 | BF16 `conv_cache[M,S+2,C]` 和 FP32 `replay_cache[M,V,S,257]` 原地更新；BF16 或 FP32 `checkpoint_state[M,V,128,128]` 只读 |
| 输出 | 算子内部新创建的 BF16 `o_local[T,H]`。`T=0` 时返回空输出，状态保持原值 |

设 `Z=128V`、`C=256K+Z`、`P=C+Z`。QKVZ、BA、O 的逻辑权重分别为 `[P,H]`、`[2V,H]`、`[H,Z]`，各自独立选择 BF16 ND 或动态 W8A8（连续 4D ND 承载 INT8 NZ 字节 `[ceil(O/32),ceil(I/16),16,32]` + BF16 通道 scale `[O]`）。

三个状态缓存支持连续 ND 或仅第 0 轴带步长的共享页 ND 视图（槽内连续，首槽地址与字节步长均 32B 对齐）。Ascend910B 与 Ascend910C 图能力均为 `CAPTURE_SAFE`，支持 `NPUGraph` / ACL Graph 固定地址捕获与重放。

原生构建目标：`ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910B`、`ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C`。
