# 后端与算子支持

面向终端用户和后端开发者：本页用于按算子、dtype、SoC 和测试覆盖选择已有实现。支持标签来自源码登记与测试定义，不能当作当前机器的运行验收结果。

## 支持标签

- **Supported**：目标后端有注册、可调用 runner 和对应数值测试定义。
- **Partial**：有实现，但存在显著 envelope/组合限制，或测试没有覆盖完整登记域；具体限制见表。
- **Not supported**：没有该公共语义对应的内建注册或实现。

`dtype` 列是 Descriptor 可接收的 Tensor 存储类型集合，包含索引、scale 和辅助输出类型；它不代表任意 Tensor 可以混用这些类型。完整组合由 CapabilityCase、NativeBinding 和 runner 校验。`none` 表示可选输入缺省，不是数值 dtype。

## 后端摘要

运行 `python -m flashinfer list-kernels --all` 查看当前环境的完整默认登记表和各后端数量。每行给出实现 ID、逻辑 op、后端、声明 SoC 和图能力。SoC 为 `*` 表示能力声明没有限制 SoC。要查看某条记录的完整 dtype、布局、尺寸及组合约束，可从同一注册表取出能力声明。

```python
from flashinfer.runtime import get_global_registry
cap = get_global_registry().get("cann/gemm/matmul_v1").capability
print(cap.to_dict())
```

| backend | 执行方式 | 主要边界 |
| --- | --- | --- |
| `cann` | 调用已安装的 Torch/TorchNPU/CANN 算子或组合 | 各算子单独限制 SoC、dtype 和布局 |
| `ascendc` | 本仓 v2 op-package，ACLNN + TorchNPU 桥 | 每个原生实现绑定一个物理 SoC |
| `triton` | 后端目录内的 Triton kernel，首次需要时 JIT | 例如 Matmul 与 Gemma fused Add RMSNorm |
| `tilelang` | 后端目录内的 TileLang kernel，调用时 JIT | 当前只有 `deepseek_v4_1.engram_gate_fwd` 的 Ascend950 一条记录；需要可选依赖 `tilelang`，且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用 |
| `catlass_dsl` | CATLASS DSL（`catlass.tla`）kernel，调用时 JIT | Ascend950 的 `single_prefill_catlass`、`mla_prolog_opt`、`attention.quant_lightning_indexer`、`deepseek_v4_1.compressor`、`deepseek_v4_1.quant_lightning_indexer`、`glm_v5.lightning_indexer`、`glm_v5.sparse_flash_mla_csa`、`glm_v5.quant_sparse_flash_attention`、`glm_v5.mixed_qsfa_gather`、`glm_v5.mixed_quant_sparse_flash_mla`、`deepseek_v4_1.mixed_quant_sparse_flash_mla`、`kimi_v3_1.indexer_prolog` 和 `kimi_v3_1.grouped_matmul_situ_quant`。需要可选依赖 `ascend-catlass`，且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用 |
| `reference` | 显式参考计算 | 由调用者显式选择 |

`custom`、`external` 是运行时扩展入口，当前没有内建数学算子记录；`aclnn`、`ascendc_aot`、`ascendc_jit` 是代码接受的后端枚举，当前全局目录没有对应记录。枚举存在不等于后端已部署。

## 算子族摘要

| 算子族 | CANN | Ascend C | Triton | reference | CATLASS DSL |
| --- | --- | --- | --- | --- | --- |
| Attention | Partial | Partial | Not supported | Partial | Partial |
| GEMM | Partial | Partial | Partial | Partial | Not supported |
| MoE | Partial | Partial | Not supported | Partial | Not supported |
| Norm | Supported | Not supported | Supported | Partial | Not supported |
| Activation | Supported | Not supported | Not supported | Partial | Not supported |
| RoPE | Supported | Not supported | Not supported | Partial | Not supported |
| Sampling | Supported | Not supported | Not supported | Partial | Not supported |
| KV cache | Partial | Not supported | Not supported | Partial | Not supported |
| State merge | Supported | Not supported | Not supported | Partial | Not supported |

族级标签归纳下表收录的实现与测试定义。新增登记随上方命令即时可查，专项支持说明按验证范围收录。

## 算子登记矩阵

尺寸区间为包含端点；`/ n` 表示维度必须是 n 的倍数。SoC 列保留代码声明值；可路由值以硬件归一化和精确匹配为准。Ascend910_93xx 归一为 Ascend910C，与 Ascend910B 区分。下表 A3 为登记及测试定义范围，真机数值未验证；其余目标的运行证据也须单独记录。

| 逻辑算子 | backend | 存储 dtype | 声明 SoC | 状态与约束 | 测试定义 |
| --- | --- | --- | --- | --- | --- |
| <a id="op-activation-gelu-and-mul"></a>`activation.gelu_and_mul` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `activation.gelu_and_mul` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-activation-gelu-tanh-and-mul"></a>`activation.gelu_tanh_and_mul` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `activation.gelu_tanh_and_mul` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-activation-silu-and-mul"></a>`activation.silu_and_mul` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `activation.silu_and_mul` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-ascendc-single-prefill-catlass"></a>`ascendc.single_prefill_catlass` | `ascendc` | bfloat16, float16 | Ascend950 | **Partial** — S=128..512 / 128; T=128..512 / 128; H=1..8 / 1; D=128..128 / 128；physical=ND；公共 Tensor 契约准入；原生 dtype 组合数=2；missing 后按策略 JIT | [test_single_prefill_catlass](../../tests/operators/test_single_prefill_catlass.py) |
| `ascendc.single_prefill_catlass` | `ascendc` | bfloat16, float16 | Ascend910B | **Partial** — 相同 dense/NHD、非 causal envelope；S/T=128..512 / 128、H=1..8、D=128；独立 arch22 tiling/工作区；missing 后按策略 JIT | [test_single_prefill_catlass](../../tests/operators/test_single_prefill_catlass.py) |
| `ascendc.single_prefill_catlass` | `ascendc` | bfloat16, float16 | Ascend910C | **Partial** — 共用 arch22 源码/runner；A3 真机数值未验证； 相同 dense/NHD、非 causal envelope；S/T=128..512 / 128、H=1..8、D=128；独立 arch22 tiling/工作区；missing 后按策略 JIT | [test_single_prefill_catlass](../../tests/operators/test_single_prefill_catlass.py) |
| `ascendc.single_prefill_catlass` | `catlass_dsl` | bfloat16, float16 | Ascend950 | **Partial** — 同一公共入口的 JIT 实现，须显式选 `backend="catlass_dsl"` 或该 kernel ID，默认 auto 先命中同 op 的 `ascendc` 记录；S/T=128..512 / 128、H=1..8、D=128；physical=ND；要求可选依赖 `ascend-catlass` 且 JIT 未禁用 | [test_single_prefill_catlass_dsl](../../tests/operators/test_single_prefill_catlass_dsl.py) |
| <a id="op-attention-batch-decode-paged"></a>`attention.batch_decode_paged` | `cann` | bfloat16, float16 | Ascend950 | **Partial** — logical=NHD,HND；head_dim 为 64 或 128 | 无（本仓不实现该 kernel） |
| <a id="op-attention-batch-prefill-paged"></a>`attention.batch_prefill_paged` | `cann` | bfloat16, float16 | Ascend950 | **Partial** — logical=NHD,HND；head_dim 为 64 或 128 | 无（本仓不实现该 kernel） |
| <a id="op-attention-batch-prefill-ragged"></a>`attention.batch_prefill_ragged` | `cann` | bfloat16, float16 | Ascend950 | **Partial** — logical=NHD,HND；head_dim 为 64 或 128 | 无（本仓不实现该 kernel） |
| <a id="op-attention-decode"></a>`attention.decode` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-attention-prefill"></a>`attention.prefill` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-attention-single-decode"></a>`attention.single_decode` | `cann` | bfloat16, float16 | Ascend950 | **Partial** — logical=NHD,HND；head_dim 为 64 或 128 | 无（本仓不实现该 kernel） |
| <a id="op-attention-single-prefill"></a>`attention.single_prefill` | `cann` | bfloat16, float16 | Ascend950 | **Partial** — logical=NHD,HND；head_dim 为 64 或 128 | 无（本仓不实现该 kernel） |
| <a id="op-attention-permute-qkv"></a>`attention.permute_qkv` | `ascendc` | bfloat16, float16 | Ascend910B | **Partial** — 连续 ND，按组重排 Q/K/V；D 为 16 的倍数，受 UB 与偏移限制；AOT-only | [test_permute_qkv](../../tests/operators/test_permute_qkv.py) |
| `attention.permute_qkv` | `ascendc` | bfloat16, float16 | Ascend910C | **Partial** — 共用 arch22 源码，A3 已交叉编译，真机精度待验证 | [test_permute_qkv](../../tests/operators/test_permute_qkv.py) |
| <a id="op-attention-unpermute-qkv"></a>`attention.unpermute_qkv` | `ascendc` | bfloat16, float16 | Ascend910B | **Partial** — 按 split 拆出 Q/K/V，整行须容纳于 180 KiB UB | [test_unpermute_qkv](../../tests/operators/test_unpermute_qkv.py) |
| `attention.unpermute_qkv` | `ascendc` | bfloat16, float16 | Ascend910C | **Partial** — arch22 交叉编译，真机精度待验证 | [test_unpermute_qkv](../../tests/operators/test_unpermute_qkv.py) |
| <a id="op-attention-mla-prolog-opt"></a>[`attention.mla_prolog_opt`](../operators/attention/mla_prolog_opt.md) | `catlass_dsl` | float8_e4m3fn, float8_e8m0fnu, bfloat16, float32, int32, int64 | Ascend950 | **Partial** — MXFP8 投影，ND 或 FRACTAL_NZ 权重，BF16 Query，656 字节分页缓存槽。建议指定 `backend="catlass_dsl"`，依赖 `ascend-catlass` 和 JIT | [接口](../../tests/operators/test_mla_prolog_opt_api.py)、[数值](../../tests/operators/test_mla_prolog_opt.py) |
| <a id="op-attention-quant-lightning-indexer"></a>`attention.quant_lightning_indexer` | `catlass_dsl` | float8_e4m3fn, float8_e8m0fnu, bfloat16, float32, int32 | Ascend950 | **Partial** — 统一 MXFP8 分页（PA128）量化闪电索引，支持非 DCP 与 DCP 两种模式；允许 key/key_scale 0 轴非连续；JIT-only（依赖 `ascend-catlass`）；`capture_safe` | [test_quant_lightning_indexer](../../tests/operators/test_quant_lightning_indexer.py) |
| <a id="op-step-v5-index-region-score"></a>`step_v5.index_region_score` | `ascendc` | float8_e4m3fn, float16, bfloat16, float32, int32 | Ascend950 | **Partial** — 分页因果，FP8 D256，FP16/BF16 D128/256，G=1 或 4 的倍数，H=4..128 的 4 倍数；Full 与 TopK-only 均追加当前 region | [test_index_region_score](../../tests/operators/models/step_v5/test_index_region_score.py) |
| <a id="op-deepseek-v4-1-mla-epilogue"></a>[`deepseek_v4_1.mla_epilogue_950`](../operators/models/deepseek_v4_1/mla_epilogue_950.md) | `catlass_dsl` | bfloat16, float8_e4m3fn, float8_e8m0fnu, float32 | Ascend950 | **Partial** — 分组 attention 输出反 RoPE + 两级 MXFP8 投影，NG 为 1/2/8，连续 ND；`capture_safe`（支持 `torch.npu.graph`）；需可选依赖 `ascend-catlass` 且 JIT 未禁用 | [数值与图模式](../../tests/operators/models/deepseek_v4_1/test_mla_epilogue_950.py) |
| <a id="op-deepseek-v4-1-compressor"></a>[`deepseek_v4_1.compressor`](../operators/models/deepseek_v4_1/compressor.md) | `catlass_dsl` | bfloat16, float16, float32, int32, none | Ascend950 | **Partial** — 逐通道 softmax 池化 + 整行 FP32 RMSNorm，线性/环回 state cache 原地更新；D=128 或 512；H 为 512 的倍数，1024..10240；cmp_ratio ∈ {2..128}，coff ∈ {1,2}，环回 cache 仅 coff=1；ND，`state_cache` 仅第 0 维可非连续；`capture_safe`（支持 `torch.npu.graph`）；需可选依赖 `ascend-catlass` 且 JIT 未禁用 | [数值](../../tests/operators/models/deepseek_v4_1/test_compressor.py)、[随机扫描](../../tests/operators/models/deepseek_v4_1/test_compressor_sweep.py) |
| <a id="op-deepseek-v4-1-quant-sparse-lightning-indexer"></a>[`deepseek_v4_1.quant_sparse_lightning_indexer`](../operators/models/deepseek_v4_1/quant_sparse_lightning_indexer.md) | `catlass_dsl` | int8, int16, uint8, int32, bfloat16 | Ascend950 | **Partial** — MXFP4, H=4..32 (step 4), D=128, TopK=1..4096, paged Decode, JIT | [数值](../../tests/operators/models/deepseek_v4_1/test_quant_sparse_lightning_indexer.py)、[契约](../../tests/operators/models/deepseek_v4_1/test_quant_sparse_lightning_indexer_contract.py) |
| <a id="op-deepseek-v4-1-bf16-gemm"></a>`deepseek_v4_1.bf16_gemm` | `ascendc` | bfloat16, float32 | Ascend950 | **Partial** — DSV4.1 C2 与 LM head；固定 K/N；NT、连续 ND、Identity；AOT 动态切块 | [test_bf16_gemm](../../tests/operators/models/deepseek_v4_1/test_bf16_gemm.py) |
| <a id="op-deepseek-v4-1-fp8-gemm"></a>`deepseek_v4_1.fp8_gemm` | `ascendc` | float8_e4m3fn, int8, int16, bfloat16 | Ascend950 | **Partial** — DSV4.1 Q-A/SWA-KV MXFP8/MXFP4；固定 K/N；NT、K32 UE8M0、Identity；AOT 动态切块 | [test_fp8_gemm](../../tests/operators/models/deepseek_v4_1/test_fp8_gemm.py) |
| <a id="op-deepseek-v4-1-engram-gate-fwd"></a>`deepseek_v4_1.engram_gate_fwd` | `tilelang` | bfloat16, float32, bool | Ascend950 | **Partial** — 2 组完整能力组合（随 save_for_backward 切换辅助输出）；hc_mult=4；hidden_size 为 128 的倍数，上限 8192；连续 ND；JIT-only | [test_engram_gate_fwd](../../tests/operators/models/deepseek_v4_1/test_engram_gate_fwd.py) |
| <a id="op-deepseek-v4-1-quant-lightning-indexer"></a>[`deepseek_v4_1.quant_lightning_indexer`](../operators/models/deepseek_v4_1/quant_lightning_indexer.md) | `catlass_dsl` | int8, int16, uint8, bfloat16, int32 | Ascend950 | **Partial** — MXFP4 稠密 decode 索引器；32 头 D=128、page_kv 64/128、kvlen 为 16384 倍数、topk 512/2048、候选块容量 2048；任意 T；每个连续同 `indices` 请求 run 的 `context_lens` 位于 `[0, kvlen]` 且每行不超过末行（末行为该请求 KV 上界与最大值，前面行可非单调），页表访问项属于 `[0, P)`；分页 `kv_cache` 允许第 0 维 padding；`NOT_CAPTURABLE`；需可选依赖 `ascend-catlass` 且 JIT 未禁用 | [test_quant_lightning_indexer](../../tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer.py) |
| <a id="op-deepseek-v4-1-mega-gate"></a>`deepseek_v4_1.mega_gate` | `ascendc` | bfloat16 | Ascend950 | **Supported** — [接口约束](../operators/models/deepseek_v4_1/mega_gate.md#约束说明) | [test_mega_gate](../../tests/operators/models/deepseek_v4_1/test_mega_gate.py) |
| <a id="op-deepseek-v4-1-mega-mhc"></a>[`deepseek_v4_1.mega_mhc`](../operators/models/deepseek_v4_1/mega_mhc.md) | `ascendc` | bfloat16, float32, float8_e4m3fn, int8, int16 | Ascend950 | **Partial** — 连续 ND，T=1～8192，H=2048～7168 且为 512 的倍数。支持 28、32、36 核。形状 JIT 和 FP4 AOT 直调入口预热后支持固定地址的 NPUGraph。七输出 AOT 仅支持行主序双输出，图能力为 `NOT_CAPTURABLE` | [test_mega_mhc](../../tests/operators/models/deepseek_v4_1/test_mega_mhc.py) |
| <a id="op-deepseek-v4-1-mixed-quant-sparse-flash-mla"></a>`deepseek_v4_1.mixed_quant_sparse_flash_mla` | `catlass_dsl` | bfloat16, float16, uint8, int32, float32, none | Ascend950 | **Partial** — Tokens=1..16384; Heads=1..128; D=512；`TND`/`BSND` 与 `PA_BBND`（支持 `ori_kv`/`cmp_kv` 首轴非连续）；528 B FP8 + 288 B FP4 分页记录，覆盖 SWA/CSA/Draft；`capture_safe`（支持 `torch.npu.graph`）；需可选依赖 `ascend-catlass` 且 JIT 未禁用 | [test_mixed_quant_sparse_flash_mla](../../tests/operators/models/deepseek_v4_1/test_mixed_quant_sparse_flash_mla.py) |
| <a id="op-glm-v5-lightning-indexer"></a>[`glm_v5.lightning_indexer`](../operators/models/glm_v5/lightning_indexer.md) | `catlass_dsl` | bfloat16, float16, int32 | Ascend950 | **Partial** — 支持 Ascend950DT 与 Ascend950PR（动态核数 + PR/DT 差异化分核）；BSND（任意 B≥1）/TND；任意正整数 S1/S2/T1/T2；N1∈[1,128], N2=1, D∈[16,256]（16 倍数）, topk_length∈[1,8192]；支持 `sparse_mode=0/1` 与 `return_value=False/True`；支持连续与非连续 ND 张量；JIT-only，依赖 `ascend-catlass` | [test_lightning_indexer](../../tests/operators/models/glm_v5/test_lightning_indexer.py) |
| <a id="op-glm-v5-sparse-flash-mla-csa"></a>[`glm_v5.sparse_flash_mla_csa`](../operators/models/glm_v5/sparse_flash_mla_csa.md) | `catlass_dsl` | bfloat16, int32, float32 | Ascend950 | **Partial** — BSND / TND, RoPE, sinks, LSE, JIT-only | [test_sparse_flash_mla_csa](../../tests/operators/models/glm_v5/test_sparse_flash_mla_csa.py) |
| <a id="op-glm-v5-quant-sparse-flash-attention"></a>[`glm_v5.quant_sparse_flash_attention`](../operators/models/glm_v5/quant_sparse_flash_attention.md) | `catlass_dsl` | bfloat16, uint8, float8_e4m3fn, int32, float32, none | Ascend950 | **Partial** — 等长或变长 TND，单路 656 字节记录，128 个 NoPE 通道共享一个 FP32 scale；支持 KV 首轴非连续；预热后 `capture_safe`。JIT 依赖 `ascend-catlass`，支持 `auto` 或显式选择 `catlass_dsl` | [test_quant_sparse_flash_attention](../../tests/operators/models/glm_v5/test_quant_sparse_flash_attention.py) |
| <a id="op-glm-v5-mixed-qsfa-gather"></a>[`glm_v5.mixed_qsfa_gather`](../operators/models/glm_v5/mixed_qsfa_gather.md) | `catlass_dsl` | bfloat16, uint8, int32, none | Ascend950 | **Partial** — compact miss plan Host 回填 + 2048-token FP8 QSFA 融合；T≥1，H∈[1,64]，Host 池页数 ≤ 16385，Hot 池按 128-token 分页；返回 `[T,H,512]`；JIT 依赖 `ascend-catlass` | [test_mixed_qsfa_gather](../../tests/operators/models/glm_v5/test_mixed_qsfa_gather.py) |
| <a id="op-glm-v5-mixed-quant-sparse-flash-mla"></a>[`glm_v5.mixed_quant_sparse_flash_mla`](../operators/models/glm_v5/mixed_quant_sparse_flash_mla.md) | `catlass_dsl` | bfloat16, uint8, float8_e4m3fn, int32, float32, none | Ascend950 | **Partial** — 等长或变长 TND，双路 CSA，656 字节记录，128 个 NoPE 通道共享一个 FP32 scale；两路 KV 支持独立页步长；预热后 `capture_safe`。JIT 依赖 `ascend-catlass`，支持 `auto` 或显式选择 `catlass_dsl` | [test_mixed_quant_sparse_flash_mla](../../tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py) |
| `glm_v5.mixed_quant_sparse_flash_mla` | `ascendc` | bfloat16, int8, int32, float32, none | Ascend910B | **Partial** — 等长或变长 TND（支持尾部 padding 行），双路 CSA，连续 656 字节有符号 INT8 记录（128 通道共享 FP32 scale），`N1 ∈ {4, 8, 16, 64}`；`capture_safe`；AOT-only | [test_mixed_quant_sparse_flash_mla](../../tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py) |
| `glm_v5.mixed_quant_sparse_flash_mla` | `ascendc` | bfloat16, int8, int32, float32, none | Ascend910C | **Partial** — 与 Ascend910B 共用 arch22 源码；`capture_safe`（A3 已交叉编译，真机数值与图回放待验证）；AOT-only | [test_mixed_quant_sparse_flash_mla](../../tests/operators/models/glm_v5/test_mixed_quant_sparse_flash_mla.py) |
| <a id="op-glm-v5-sparse-flash-attention-grad"></a>[`glm_v5.sparse_flash_attention_grad`](../operators/models/glm_v5/sparse_flash_attention_grad.md) | `catlass_dsl` | bfloat16, float16, int32, float32, none | Ascend950 | **Partial** — BSND，物理 ND，B=1..4096，N1=64，N2=1，D=512，可选 RoPE（64 维），S1、S2=1..1048576，TopK=1024..8192 / 1024，稀疏块大小为 1；需启用 JIT，不支持图捕获或确定性执行 | [test_sparse_flash_attention_grad](../../tests/operators/models/glm_v5/test_sparse_flash_attention_grad.py) |
| <a id="op-glm-v5-sparse-flash-mla-grad"></a>[`glm_v5.sparse_flash_mla_grad`](../operators/models/glm_v5/sparse_flash_mla_grad.md) | `catlass_dsl` | bfloat16, float16, int32, float32, none | Ascend950 | **Partial** — BSND，物理 ND，B=1..4096，N1=64，N2=1，D=512，可选 RoPE（64 维），S1、S2、S3=1..1048576，TopK=128..8192 / 128，滑窗 128，压缩比 1 或 4；需启用 JIT，不支持图捕获或确定性执行 | [test_sparse_flash_mla_grad](../../tests/operators/models/glm_v5/test_sparse_flash_mla_grad.py) |
| <a id="op-glm-v5-hisparse-pre-qlih"></a>`glm_v5.hisparse_pre_qlih` | `ascendc` | int16, int32 | Ascend910C | **Partial** — PreQLIH（AICPU）汇总三张块表，从物理标签恢复槽位映射，枚举空槽并生成请求元数据。15 个必选张量、8 个原地缓冲和可选投影缓存，主 KV 页大小 1～4096 的 2 次幂。AOT-only | [test_hisparse_pre_qlih](../../tests/operators/models/glm_v5/test_hisparse_pre_qlih.py) |
| `glm_v5.hisparse_pre_qlih` | `ascendc` | int16, int32 | Ascend950 | **Partial** — PreQLIH（AICPU）汇总三张块表，从物理标签恢复槽位映射，枚举空槽并生成请求元数据。15 个必选张量、8 个原地缓冲和可选投影缓存，主 KV 页大小 1～4096 的 2 次幂。AOT-only | [test_hisparse_pre_qlih](../../tests/operators/models/glm_v5/test_hisparse_pre_qlih.py) |
| <a id="op-glm-v5-hisparse-post-qlih"></a>`glm_v5.hisparse_post_qlih` | `ascendc` | int32, uint16 | Ascend910C | **Partial** — PostQLIH（AICPU）按复制计划提交物理标签，并按 QLIH 聚合分数为下一步腾出热槽。meta=[B,6]，scores=[B,S]，热槽深度 1～32768。AOT-only | [test_hisparse_post_qlih](../../tests/operators/models/glm_v5/test_hisparse_post_qlih.py) |
| `glm_v5.hisparse_post_qlih` | `ascendc` | int32, uint16 | Ascend950 | **Partial** — PostQLIH（AICPU）按复制计划提交物理标签，并按 QLIH 聚合分数为下一步腾出热槽。meta=[B,6]，scores=[B,S]，热槽深度 1～32768。AOT-only | [test_hisparse_post_qlih](../../tests/operators/models/glm_v5/test_hisparse_post_qlih.py) |
| <a id="op-glm-v5-hisparse-fused-quant-lightning-indexer-hit"></a>`glm_v5.hisparse_fused_quant_lightning_indexer_hit` | `ascendc` | int16, bfloat16, float16, int8, uint16, int32 | Ascend910C | **Partial** — QLIH（AI Core）按因果可见范围计算 TopK，区分常驻、命中和缺失项，生成跨路去重的复制计划。H=1～64，每请求 1～14 路，7 个原地输出。AOT-only | [test_hisparse_fused_quant_lightning_indexer_hit](../../tests/operators/models/glm_v5/test_hisparse_fused_quant_lightning_indexer_hit.py) |
| `glm_v5.hisparse_fused_quant_lightning_indexer_hit` | `ascendc` | int16, bfloat16, float32, float8_e4m3fn, uint16, int32 | Ascend950 | **Partial** — QLIH（AI Core）按因果可见范围计算 TopK，区分常驻、命中和缺失项，生成跨路去重的复制计划。H=1～64，每请求 1～14 路，7 个原地输出。AOT-only | [test_hisparse_fused_quant_lightning_indexer_hit](../../tests/operators/models/glm_v5/test_hisparse_fused_quant_lightning_indexer_hit.py) |
| <a id="op-glm-v5-hisparse-fused-scatter-copy-quant-sparse-flash-attention"></a>`glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention` | `ascendc` | bfloat16, float16, int8, int32 | Ascend910C | **Partial** — AI Core 任务，返回 attention_out=[T,H,512]，hbm_kv_bytes 原地改写；Query 支持 576 维或 512+64 维分离输入，H 为 1..128 的二次幂；KV 行 656 字节 int8；15 个必选输入、1 个可选输入和 1 个输出；B=1..134217727；T≤16B；TopK=2048；回填计划=[B,1,32768]；AOT-only | [test_hisparse_fused_scatter_copy_quant_sparse_flash_attention](../../tests/operators/models/glm_v5/test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py) |
| `glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention` | `ascendc` | bfloat16, float16, int8, int32 | Ascend950 | **Partial** — 共用同一份源码目录，支持 BF16 专用流水，KV 行按 FP8 E4M3FN 解释（张量仍为 int8）；AI Core 任务，返回 attention_out=[T,H,512]，hbm_kv_bytes 原地改写；Query 支持 576 维或 512+64 维分离输入，H 为 1..128 的二次幂；15 个必选输入、1 个可选输入和 1 个输出；B=1..134217727；T≤16B；TopK=2048；回填计划=[B,1,32768]；AOT-only | [test_hisparse_fused_scatter_copy_quant_sparse_flash_attention](../../tests/operators/models/glm_v5/test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py) |
| <a id="op-hy-v4-key-pool-norm"></a>`hy_v4.key_pool_norm` | `ascendc` | float32, float16, bfloat16 | Ascend950 | **Partial** — 无缓存限 FP32 BSH，Ascend 950DT 实测通过 | [test_key_pool_norm](../../tests/operators/models/hy_v4/test_key_pool_norm.py) |
| <a id="op-hy-v4-pool-key-indexer-metadata"></a>[`hy_v4.pool_key_indexer_metadata`](../operators/models/hy_v4/pool_key_indexer.md#pool_key_indexer_metadata) | `ascendc` | int64, int32 | Ascend950 | BSND/TND/PA，`topk` 为 token 预算，`pool_tail_k` 确定 B≤256；每请求（TND 每段）Q≤32768 token 且不超过逻辑 KV，K≤262144 个完整池 | [test_pool_key_indexer_metadata](../../tests/operators/models/hy_v4/pool_key_indexer/test_pool_key_indexer_metadata.py) |
| <a id="op-hy-v4-pool-key-indexer"></a>[`hy_v4.pool_key_indexer`](../operators/models/hy_v4/pool_key_indexer.md#主算子) | `ascendc` | float8_e4m3fn, float32, int32, none | Ascend950 | 必传 `metadata`，N1=4/8/16/32/64，D=128，`pool_size` 1..128，`topk` 512/1024/2048 token；每请求最多 262144 个完整池，PA 页表宽度 `block_num` 1..16384；[模型分页解码快核 B=1..256](../operators/models/hy_v4/pool_key_indexer.md#调度策略) | [网络](../../tests/operators/models/hy_v4/pool_key_indexer/test_pool_key_indexer_network.py)、[通用](../../tests/operators/models/hy_v4/pool_key_indexer/test_pool_key_indexer_general.py)、[QLIV2 对比](../../tests/operators/models/hy_v4/pool_key_indexer/perf_pool_key_indexer_network.py) |
| <a id="op-kimi-v3-1-grouped-matmul-situ-quant"></a>[`kimi_v3_1.grouped_matmul_situ_quant`](../operators/models/kimi_v3_1/grouped_matmul_situ_quant.md) | `catlass_dsl` | MXFP8 × MXFP4，E8M0 scale | Ascend950（950DT 验证） | Kimi MoE 推理，由同一内核根据平均每专家行数选择分块大小，支持 14 或 28 专家，K=3584，投影宽度 6144 | [test_grouped_matmul_situ_quant](../../tests/operators/models/kimi_v3_1/test_grouped_matmul_situ_quant.py) |
| <a id="op-deepseek-v4-1-mla-prolog-950"></a>[`deepseek_v4_1.mla_prolog_950`](../operators/models/deepseek_v4_1/mla_prolog_950.md) | `catlass_dsl` | float8_e4m3fn, float8_e8m0fnu, bfloat16, float32, int64 | Ascend950 | **Partial** — DeepSeek V4.1 定制算子；固定 H=5120、R=1280、N=64、D=512；MXFP8 激活与权重、ND（`kv_cache` 支持页间 padding，4 维张量可为 TorchNPU 默认 NCHW 标注）；528 字节分页缓存；CAPTURE_SAFE | [test_mla_prolog_950](../../tests/operators/models/deepseek_v4_1/test_mla_prolog_950.py) |
| <a id="op-longcat-dsa-sparse-prolog"></a>`longcat.dsa_sparse_prolog` | `ascendc` | bfloat16, float16, float32 | Ascend910B | **Partial** — AOT-only。输入统一为 BF16 或 FP16，仅两项 rstd 输出为 FP32。[数值用例](../operators/models/longcat/dsa_sparse_prolog.md#数值验证)覆盖二维和三维输入、两种 ND 权重方向及显式或自动缩放 | [数值测试](../../tests/operators/models/longcat/test_dsa_sparse_prolog.py)、[接口 UT](../../tests/operators/models/longcat/test_dsa_sparse_prolog_api.py) |
| `longcat.dsa_sparse_prolog` | `ascendc` | bfloat16, float16, float32 | Ascend910C | **Partial** — AOT-only。与 Ascend910B 共用 arch22 源码、runner 和两组 dtype 组合，A3 真机数值未验证 | [数值测试](../../tests/operators/models/longcat/test_dsa_sparse_prolog.py)、[接口 UT](../../tests/operators/models/longcat/test_dsa_sparse_prolog_api.py) |
| <a id="op-kimi-v3-1-indexer-prolog"></a>[`kimi_v3_1.indexer_prolog`](../operators/models/kimi_v3_1/indexer_prolog.md) | `catlass_dsl` | bfloat16, float32, float8_e4m3fn, float8_e8m0fnu, int32, uint8 | Ascend950 | **Partial** — T=1..256；ND/FRACTAL_NZ 权重；分页 FP8 K-cache 原地更新；JIT-only，依赖 `ascend-catlass` | [test_indexer_prolog](../../tests/operators/models/kimi_v3_1/test_indexer_prolog.py) |
| <a id="op-kimi-v3-1-kv-quant-sparse-flash-attention"></a>[`kimi_v3_1.kv_quant_sparse_flash_attention`](../operators/models/kimi_v3_1/kv_quant_sparse_flash_attention.md) | `catlass_dsl` | bfloat16, float16, float8_e4m3fn, int32 | Ascend950 | Kimi LTP/DCP 统一量化稀疏注意力，TND 查询，6/12/96 头，分页 FP8 KV | [test_kv_quant_sparse_flash_attention](../../tests/operators/models/kimi_v3_1/test_kv_quant_sparse_flash_attention.py) |
| <a id="op-longcat-lightning-indexer"></a>`longcat.lightning_indexer` | `ascendc` | bfloat16, float16, float32, int32, int64 | Ascend910B | **Partial** — TND query + TND/PA_BSND key；D=128；KV head=1；INT64 累积长度；真机逐 token index 精确匹配；AOT-only | [数值测试](../../tests/operators/models/longcat/test_lightning_indexer.py)、[接口 UT](../../tests/operators/models/longcat/test_lightning_indexer_api.py) |
| `longcat.lightning_indexer` | `ascendc` | bfloat16, float16, float32, int32, int64 | Ascend910C | **Partial** — 与 Ascend910B 共用 arch22 源码和 runner；AOT-only | [数值测试](../../tests/operators/models/longcat/test_lightning_indexer.py)、[接口 UT](../../tests/operators/models/longcat/test_lightning_indexer_api.py) |
| <a id="op-qwen-mega-gdn-decode"></a>`qwen.mega_gdn_decode` | `ascendc` | bfloat16, int8, float32, int32, int64 | Ascend910B | **Supported** — 6 组模型几何 × 8 量化组合 × Dense/Paged 缓存，图能力 `CAPTURE_SAFE` | `tests/operators/models/qwen/test_mega_gdn_decode.py` |
| `qwen.mega_gdn_decode` | `ascendc` | bfloat16, int8, float32, int32, int64 | Ascend910C | **Supported** — 同架构 24 核泛化注册，图能力 `CAPTURE_SAFE` | `tests/operators/models/qwen/test_mega_gdn_decode.py` |
| <a id="op-cascade-merge-state"></a>`cascade.merge_state` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `cascade.merge_state` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-cascade-merge-states"></a>`cascade.merge_states` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `cascade.merge_states` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-decode-cudnn-batch-decode-with-kv-cache"></a>`decode.cudnn_batch_decode_with_kv_cache` | `cann` | bfloat16, float16, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `decode.cudnn_batch_decode_with_kv_cache` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-fused-moe-cutlass-fused-moe"></a>`fused_moe.cutlass_fused_moe` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Partial** — A3 统一声明 Ascend910C，93xx 硬件名归一到该值；A3 真机数值未验证 | 无（本仓不实现该 kernel） |
| `fused_moe.cutlass_fused_moe` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-fused-moe-histogram"></a>`fused_moe.histogram` | `ascendc` | int32 | Ascend910B | **Partial** — 非空 token 向量，按 expert 精确计数 | [test_histogram](../../tests/operators/test_histogram.py) |
| `fused_moe.histogram` | `ascendc` | int32 | Ascend910C | **Partial** — arch22 交叉编译，真机精度待验证 | [test_histogram](../../tests/operators/test_histogram.py) |
| <a id="op-fused-moe-merge-chunk2"></a>`fused_moe.merge_chunk2` | `ascendc` | bfloat16, float16, int32 | Ascend910B | **Partial** — 合并两个非空 chunk，计数表为 INT32，支持不同 hidden | [test_merge_chunk2](../../tests/operators/test_merge_chunk2.py) |
| `fused_moe.merge_chunk2` | `ascendc` | bfloat16, float16, int32 | Ascend910C | **Partial** — arch22 交叉编译，真机精度待验证 | [test_merge_chunk2](../../tests/operators/test_merge_chunk2.py) |
| <a id="op-fused-moe-trtllm-fp8-block-scale-moe"></a>`fused_moe.trtllm_fp8_block_scale_moe` | `cann` | bfloat16, float16, float32, float8_e4m3fn, int32, int64 | Ascend950 | **Partial** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `fused_moe.trtllm_fp8_block_scale_moe` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-fused-moe-trtllm-fp8-per-tensor-scale-moe"></a>`fused_moe.trtllm_fp8_per_tensor_scale_moe` | `cann` | bfloat16, float16, float32, float8_e4m3fn, int32, int64 | Ascend950 | **Partial** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `fused_moe.trtllm_fp8_per_tensor_scale_moe` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-gemm-bmm-bf16"></a>`gemm.bmm_bf16` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `gemm.bmm_bf16` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-gemm-bmm-fp8"></a>`gemm.bmm_fp8` | `cann` | float32, float8_e4m3fn, float8_e5m2 | Ascend950 | **Partial** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `gemm.bmm_fp8` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-gemm-gemm-fp8-nt-groupwise"></a>`gemm.gemm_fp8_nt_groupwise` | `cann` | float32, float8_e4m3fn, float8_e5m2 | Ascend950 | **Partial** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `gemm.gemm_fp8_nt_groupwise` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-gemm-grouped-matmul-swiglu-quant"></a>`gemm.grouped_matmul_swiglu_quant` | `ascendc` | bfloat16, float16, float32, int32, int64, int8 | Ascend910B | **Partial** — 7 组完整能力组合；A8W8/A8W4 carrier/scale 组合；ND/NZ 与对齐按 binding；AOT-only；原生 dtype 组合数=4 | [test_grouped_matmul_swiglu_quant](../../tests/operators/test_grouped_matmul_swiglu_quant.py) |
| `gemm.grouped_matmul_swiglu_quant` | `ascendc` | bfloat16, float16, float32, int32, int64, int8 | Ascend910C | **Partial** — 共用 arch22 源码/runner；A3 真机数值未验证； 7 组完整能力组合；A8W8/A8W4 carrier/scale 组合；ND/NZ 与对齐按 binding；AOT-only；原生 dtype 组合数=4 | [test_grouped_matmul_swiglu_quant](../../tests/operators/test_grouped_matmul_swiglu_quant.py) |
| <a id="op-gemm-matmul"></a>`gemm.matmul` | `ascendc` | bfloat16 | Ascend950 | **Partial** — M=16..256 / 16; N=16..256 / 16; K=16..256 / 16；physical=ND；公共 Tensor 契约准入 | [test_matmul](../../tests/operators/test_matmul.py) |
| `gemm.matmul` | `cann` | bfloat16 | Ascend950 | **Partial** — M=16..256 / 16; K=16..256 / 16; N=16..256 / 16；physical=ND；公共 Tensor 契约准入 | [test_matmul](../../tests/operators/test_matmul.py) |
| `gemm.matmul` | `triton` | bfloat16 | Ascend950 | **Partial** — M=16..256 / 16; K=16..256 / 16; N=16..256 / 16；physical=ND；公共 Tensor 契约准入 | [test_matmul](../../tests/operators/test_matmul.py) |
| <a id="op-gemm-matmul-bias-silu"></a>`gemm.matmul_bias_silu` | `ascendc` | bfloat16 | Ascend950 | **Partial** — physical=ND；公共 Tensor 契约准入；M/N/K 为 16..256 的 16 倍数；missing 后按策略 JIT | [test_matmul_bias_silu](../../tests/operators/test_matmul_bias_silu.py) |
| <a id="op-gemm-mm-bf16"></a>`gemm.mm_bf16` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `gemm.mm_bf16` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-gemm-segment-gemm"></a>`gemm.segment_gemm` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `gemm.segment_gemm` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-glm-glm-kda-pd-verify"></a>`glm.glm_kda_pd_verify` | `ascendc` | bfloat16, float32, int32 | Ascend910B | **Partial** — CATLASS C++；H64/D128/S≤6，普通 PD 投影后的融合段；AOT-only | [test_glm_kda_pd_verify](../../tests/operators/models/glm/test_glm_kda_pd_verify.py) |
| `glm.glm_kda_pd_verify` | `ascendc` | bfloat16, float32, int32 | Ascend910C | **Partial** — 共用 arch22 源码；A3 真机数值未验证 | [test_glm_kda_pd_verify](../../tests/operators/models/glm/test_glm_kda_pd_verify.py) |
| <a id="op-glm-flash-kda"></a>`glm.flash_kda` | `ascendc` | bfloat16, float32, int64 | Ascend910B | **Partial** — 2 组完整能力组合；B=1, H=4/8, K=V=128, T=1..131072；连续 ND；支持变长与 KV/VK 状态；AOT-only；原生 dtype 组合数=1 | [test_flash_kda](../../tests/operators/models/glm/test_flash_kda.py) |
| `glm.flash_kda` | `ascendc` | bfloat16, float32, int64 | Ascend910C | **Partial** — 共用 arch22 源码/runner；A3 真机数值未验证； 2 组完整能力组合；B=1, H=4/8, K=V=128, T=1..131072；连续 ND；支持变长与 KV/VK 状态；AOT-only；原生 dtype 组合数=1 | [test_flash_kda](../../tests/operators/models/glm/test_flash_kda.py) |
| <a id="op-norm-fused-add-rmsnorm"></a>`norm.fused_add_rmsnorm` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `norm.fused_add_rmsnorm` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-norm-gemma-fused-add-rmsnorm"></a>`norm.gemma_fused_add_rmsnorm` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| `norm.gemma_fused_add_rmsnorm` | `triton` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| <a id="op-norm-gemma-rmsnorm"></a>`norm.gemma_rmsnorm` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `norm.gemma_rmsnorm` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-norm-layernorm"></a>`norm.layernorm` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `norm.layernorm` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-norm-rmsnorm"></a>`norm.rmsnorm` | `cann` | bfloat16, float16, float32 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `norm.rmsnorm` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-page-append-paged-kv-cache"></a>`page.append_paged_kv_cache` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend950 | **Partial** — logical=NHD,HND | 无（本仓不实现该 kernel） |
| `page.append_paged_kv_cache` | `reference` | bfloat16, float16, float32, int32, int64 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=NHD,HND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-rope-apply-rope"></a>`rope.apply_rope` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `rope.apply_rope` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-rope-apply-rope-inplace"></a>`rope.apply_rope_inplace` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `rope.apply_rope_inplace` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-rope-apply-rope-pos-ids"></a>`rope.apply_rope_pos_ids` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `rope.apply_rope_pos_ids` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-rope-apply-rope-pos-ids-inplace"></a>`rope.apply_rope_pos_ids_inplace` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `rope.apply_rope_pos_ids_inplace` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-rope-apply-rope-with-cos-sin-cache"></a>`rope.apply_rope_with_cos_sin_cache` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `rope.apply_rope_with_cos_sin_cache` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-rope-apply-rope-with-cos-sin-cache-inplace"></a>`rope.apply_rope_with_cos_sin_cache_inplace` | `cann` | bfloat16, float16, float32, int32, int64 | Ascend910B, Ascend910C, Ascend950 | **Supported** — 使用公共 Tensor 契约及 runner 校验；存在目标后端数值测试定义 | 无（本仓不实现该 kernel） |
| `rope.apply_rope_with_cos_sin_cache_inplace` | `reference` | 由完整组合约束 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — 显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-chain-speculative-sampling"></a>`sampling.chain_speculative_sampling` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.chain_speculative_sampling` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-min-p-sampling-from-probs"></a>`sampling.min_p_sampling_from_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.min_p_sampling_from_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-sampling-from-logits"></a>`sampling.sampling_from_logits` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.sampling_from_logits` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-sampling-from-probs"></a>`sampling.sampling_from_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.sampling_from_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-top-k-mask-logits"></a>`sampling.top_k_mask_logits` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.top_k_mask_logits` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-top-k-renorm-probs"></a>`sampling.top_k_renorm_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.top_k_renorm_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-top-k-sampling-from-probs"></a>`sampling.top_k_sampling_from_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.top_k_sampling_from_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-top-k-top-p-sampling-from-probs"></a>`sampling.top_k_top_p_sampling_from_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.top_k_top_p_sampling_from_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-top-p-renorm-probs"></a>`sampling.top_p_renorm_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.top_p_renorm_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-sampling-top-p-sampling-from-probs"></a>`sampling.top_p_sampling_from_probs` | `cann` | bfloat16, float16, float32 | Ascend950 | **Supported** — logical=ND | 无（本仓不实现该 kernel） |
| `sampling.top_p_sampling_from_probs` | `reference` | bfloat16, float16, float32 | 未按 SoC 限制（仍受执行实现约束） | **Partial** — logical=ND；显式参考；Host/数值对照测试不覆盖所有登记组合 | 无（本仓不实现该 kernel） |
| <a id="op-step-v5-swa-prolog"></a>`step_v5.swa_prolog` | `catlass_dsl` | bfloat16, float32, int32, int64, float8_e4m3fn | Ascend950 | **Supported** — Step5 BF16，K=4096，Q/KV 头数 16/1，head_dim=192，原地写入 FP8 分页 KV 缓存 | [test_swa_prolog](../../tests/operators/models/step_v5/test_swa_prolog.py) |

上述限制来自每个后端的 `implementation.py`、Support/NativeBinding 与 runner，而非旧文档计数。测试定义存在不表示执行过当前 dtype × shape × 设备矩阵。

## 图与实验实现

图能力枚举中，`cann/attention/single_decode_fia_v1` 为 `needs_param_update`，`attention.quant_flash_attn` 与 `attention.quant_flash_attn_metadata` 的六个 Ascend C 实现、`attention.quant_lightning_indexer`（`catlass_dsl/attention/quant_lightning_indexer/Ascend950`）、`deepseek_v4_1.compressor`（`catlass_dsl/deepseek_v4_1/compressor/Ascend950`）、`glm_v5.quant_sparse_flash_attention`、`glm_v5.mixed_quant_sparse_flash_mla` 以及 `deepseek_v4_1.mixed_quant_sparse_flash_mla`（`catlass_dsl/deepseek_v4_1/mixed_quant_sparse_flash_mla/Ascend950`）为 `capture_safe`，其余默认实现声明 `not_capturable`。类名中的 `CUDAGraph`、固定 buffer 或 FakeTensor 不增加这个范围。

实验 Triton FA 的作者记录采用独立 scope；可从对应的实验 scope 查询。其支持域与默认 CATLASS FA 的同名公共入口仍须分别核对。代码：[IMPLEMENTATION](../../flashinfer/triton/attention/single_prefill_catlass/implementation.py)。

## 安装与构建边界

包的声明版本取自 `pyproject.toml` 的 `project.version`（`setup.cfg` 保持同值），遵循 PEP 440：`主版本.次版本.修订号`，可带 `.devN` 开发版本段，该段表示尚未发布，排序早于同版本的预发布与正式版。版本号只描述源码版本，不编码芯片、Torch/TorchNPU 或 Python。

交付 wheel 的文件名分四段，每段只说明一件事：

| 分段 | 取值 | 说明 |
| --- | --- | --- |
| 包名 | `flashinfer_ascend_<芯片>` | 出包时选定的芯片，取值见下段 |
| 版本 | `project.version` | 源码版本，规则见上 |
| Python 与 ABI | `py3-none` | 包内不含 CPython 扩展模块，故不绑定解释器版本与 ABI；可用解释器的下限另由 `requires-python` 声明为 `>=3.10` |
| 平台 | `manylinux_<glibc>_<架构>` | 由包内二进制实际要求的 glibc 推导，不低于 `2.17` |

以上为 AOT 出包的结果；源码构建不走该路径，tag 保持构建后端的默认值。已验证的依赖版本组合见 [依赖版本](../getting-started.md#依赖版本)，该组合取自 A5 开发环境，不构成其他产品或版本组合的验证。

普通 wheel 按本地芯片出包，一个芯片一个包：A2 为 `flashinfer_ascend_a2`，A3 为 `flashinfer_ascend_a3`，A5 为 `flashinfer_ascend_a5`。四种构建模式及其互斥关系见 [编译、产物与交付](../ascendc_aot.md#原生桥与-wheel)；源码模式不提供 AOT-only 二进制，PREBUILT 仍校验产物和桥的身份，原生登记仅保留实际交付项。

构建依赖包括匹配的 CANN/Torch/TorchNPU 头文件与库、C++17 编译器。CATLASS 声明钉定 revision，头树由构建方提供。安装后执行仍需要相应运行栈，框架不隐式安装依赖。代码：[aot_mode](../../setup.py#L20)、[BuildPy](../../setup.py#L90)、[pyproject.toml](../../pyproject.toml)。

相关说明：[文档导航](../README.md)、[规划与差距](../roadmap.md)。
