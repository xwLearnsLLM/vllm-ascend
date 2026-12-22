# glm_kda_pd_verify

## 产品支持情况

CATLASS C++ 的 Ascend C 实现面向 Ascend910B（A2）和 Ascend910C（A3），采用 arch22。公开算子名称为 `glm_kda_pd_verify`，后端目录为 `flashinfer/ascendc/models/glm/glm_kda_pd_verify`，原生源码位于 `csrc/kernels/models/glm/glm_kda_pd_verify`。

## 功能说明

在 GLM 普通 PD 的输入投影及集合通信完成后，接收请求 owner 上的完整 QKV 和门投影。一次调用执行四抽头因果卷积、SiLU、最多六步 RecoverSSM Verify 和 sigmoid 门控 RMSNorm，更新卷积历史和候选恢复记录。返回值由模型展平后交给输出投影。后续采样决定接受长度，模型根据 Verify 记录执行 Commit。

本实现来自 FLA #1513 的 `118e9197cdcb535c128e1ddf6c615eb28d394e36`。编译使用本仓 CATLASS v2.2.0（`6c0a3242`）与 ACLNN op package 构建链；原 FLA 依赖版本为 `3a6b6697`，迁移后需重新验收。[来源 PR](https://github.com/flashserve/flash-linear-attention-npu/pull/1513)

## 函数原型

```python
flashinfer.glm.glm_kda_pd_verify(
    qkv, g1, beta, g2, conv_weights, conv_history,
    a_log, dt_bias, norm_weight, checkpoint,
    query_start_loc, state_indices, conv_num_accepted,
    correction, key_gate, decay_cache, normalized_key_cache,
    *, lower_bound=-5.0, norm_eps=1e-6,
    backend="auto", kernel_id=None,
)
```

该算子归 GLM 模型所有，仅从 `flashinfer.glm` 导出，不注册到 `flashinfer` 顶层或 `flashinfer.attention`。

## 参数说明

令 B 为请求数、C 为 token 容量、P 为状态页数、R 为记录容量，R≥B。每个请求有 64 个 head，每个 head 的 K/V 维度均为 128。

| 参数 | 类型 | 形状与语义 |
|---|---|---|
| qkv | BF16 | [C,24576]，卷积前按 Q、K、V 排列 |
| g1、beta、g2 | BF16 | [1,C,64,128]、[1,C,64]、[C,64,128] |
| conv_weights | BF16 | [4,24576] |
| conv_history | BF16 | [P,8,24576]，就地写原始投影历史 |
| a_log、dt_bias | FP32 | [64]、[8192] |
| norm_weight | FP32 或 BF16 | [128] |
| checkpoint | BF16 | [P,64,128,128]，维度顺序 V、K，只读 |
| query_start_loc | INT32 | [B+1]，设备端前缀，从 0 开始、单调、末项≤C，相邻差为 0～6 |
| state_indices | INT32 | [B]，页 0 为空页，活动写入请求独占有效页 |
| conv_num_accepted | INT32 | [B]，上一轮接受数，选取旧卷积历史窗口 |
| correction | FP32 | [R,64,6,128]，就地写候选校正向量 |
| key_gate | BF16 | [R,64,6,256]，每行前 128 项写 raw K，后 128 项保留 |
| decay_cache、normalized_key_cache | BF16 | 各 [R,64,6,128]，就地写单步衰减、归一化 K |
| lower_bound、norm_eps | float | 门下界 [-5,0)，归一化 epsilon 为正有限数 |

六份缓存张量（`conv_history`、`checkpoint`、`correction`、`key_gate`、`decay_cache`、`normalized_key_cache`）均支持各自独立的外层非连续视图：要求末维 `stride == 1`、非单元素轴步长为正、视图内部不重叠、非负 `storage_offset` 且不越底层 storage 边界；支持任意外层 padding（不要求 16 元素/32B 对齐）、合法外层轴置换与非零 `storage_offset`，且保留原地别名与底层保护区数据不变。其中 `checkpoint` 受 CATLASS `Nd2NzParams::srcDValue`（`uint16_t`）约束，要求 V 维步长 `stride(2) ∈ [128, 65535]`。`state_indices` 允许正步长非连续 1D 视图；其余激活输入连续，所有张量位于同一设备，五份可变缓存不得与任意其他输入或输出重叠。精度契约采用模型域内有限值。

## 输出说明

返回 BF16 [C,64,128]。有效窗的门前读出先舍入 BF16，再进行 FP32 RMSNorm 和 sigmoid 门控，最终舍入 BF16。空页输出与图容量尾部为零。空请求、空页的历史与记录保留原值，checkpoint 保持原值。五份可变输入在 Torch schema 中显式声明 mutation alias。

## 实现

| 产品 | 后端 | 编译方式 | kernel |
|---|---|---|---|
| Ascend910B | ascendc | CATLASS C++、ACLNN AOT，缺包时明确报错 | `ascendc/glm/glm_kda_pd_verify/catlass/Ascend910B` |
| Ascend910C | ascendc | 同一 arch22 设备源码，独立 A3 编译产物 | `ascendc/glm/glm_kda_pd_verify/catlass/Ascend910C` |

每个任务处理一个请求的一个 head。AIV 准备 Q/K 卷积、归一化、衰减和高低位探测行，AIC 用 CATLASS 矩阵乘读取 BF16 checkpoint，AIV 再完成 V 卷积、六步前代、记录写回与门控输出。不同任务组用 GM 循环槽交接，三组流水通过组末屏障保证可见性和安全复用。

## 数值验证

公共入口与独立逐 token CPU 标杆对照，检查输出、五份可变缓冲、checkpoint 只读及记录保留区。主用例 B=10、S=6、C=192，共 60 个有效 token。补充覆盖短窗、空请求、空页、状态 padding、非连续页号及重复调用。

2026-12-18 在 Ascend910B3、CANN 9.2.0、torch 2.12.0+cpu、torch_npu 2.12.0 上通过公共接口与六缓存非连续验收（`test_glm_kda_pd_verify.py` 51 项与 `test_glm_pd_base_formats.py` 全量通过）。覆盖六份缓存同时非 32B 对齐外层 padding、合法外层轴置换、非零 `storage_offset`、独立步长、完整 storage 保护区校验、非法布局拦截及非连续 NPU Graph 回放；NPU Graph（B=10, C=192, 64-call）实测：连续布局 P50=60.15 us、32B 对齐外层 padding P50=60.18 us、全六缓存非对齐+轴置换+非零 offset P50=90.88 us。数值容差沿用 #1513 对独立逐 token CPU 标杆的 `atol=0.008, rtol=0.01`；卷积历史、未写区、只读 checkpoint 逐字节检查。图回放 B=1 和 B=10，回放间更改设备上的前缀、页号、接受数及输入，覆盖空序列和空页。

A2 与 A3 的 CATLASS C++ AOT 包均构建通过。A3 尚无真机数值和图回放证据，其 descriptor 保持 `NOT_CAPTURABLE`，捕获时明确报错。A2 在完成加载与预热后支持图回放。本次移植没有重新对比 Triton 性能，不据此宣称新的加速比。

复现命令（在 CANN 与 TorchNPU 环境中，并已初始化本仓 CATLASS 子模块）：

```bash
python -m flashinfer.operators generate
python -m flashinfer.operators check
python -m flashinfer.aclnn.build --output-dir build/glm-adapter
python -m flashinfer.operators build \
  --kernel-id ascendc/glm/glm_kda_pd_verify/catlass/Ascend910B \
  --output-dir build/glm-a2
python -m flashinfer.operators build \
  --kernel-id ascendc/glm/glm_kda_pd_verify/catlass/Ascend910C \
  --output-dir build/glm-a3
FLASHINFER_OPERATOR_TEST_RELEASE=build/glm-a2 \
FLASHINFER_OPERATOR_TEST_ADAPTER=build/glm-adapter \
python -m pytest -q tests/test_glm_pd_base_formats.py tests/operators/models/glm/test_glm_kda_pd_verify.py
```

测试辅助数据与 CPU reference 位于 `flashinfer/operators/models/glm/glm_kda_pd_verify/`。
