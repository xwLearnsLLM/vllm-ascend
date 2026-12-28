# 算子文档索引

本仓自己实现并提供数值验收的算子，每个算子一页。页内结构一致：产品支持情况、功能说明、函数原型、参数说明、输出说明、实现和数值验证。

其余接口不在此列：透传 CANN 厂商算子、走 Triton 的 `norm.gemma_fused_add_rmsnorm`，以及只有 reference 声明、没有可在 NPU 上执行的生产实现的 `attention.decode` 和 `attention.prefill`。逐项支持范围见各族总览和 [后端矩阵](../backends/overview.md)。

## 两种分类

算子按两种方式归类，目录层级就是区分：

- **通用族分类**：沿用原生 FlashInfer 的族划分（attention、gemm、fused_moe、norm、activation、rope、sampling、page 等），算子放 `<族>/<算子>/`，调用写 `flashinfer.<算子>` 或 `flashinfer.<族>.<算子>`。本页除`模型`以外的各节都属于这一类。
- **按模型分类**：归某个模型所有的算子放 `models/<model>/<算子>/`，调用只能写 `flashinfer.<model>.<算子>`，**不进 `flashinfer` 顶层**。见下面的[模型](#模型)一节。

归属判定与两类各自的交付件清单，见 [新增按模型划分的算子](../development/adding-a-model-operator.md)。

## 公共入口约定

声明了导出的算子由框架在导入时装配成公共函数，同时装进 `flashinfer` 顶层和所在族模块（`flashinfer.attention`、`flashinfer.gemm`、`flashinfer.fused_moe`），两处是同一个对象；重名会直接报错，不会悄悄覆盖既有 API。

归模型所有的算子是例外：它只装进 `flashinfer.<model>`，**不进顶层**，因为两个模型可以各有一份同名算子。见下面的[模型](#模型)一节和 [新增按模型划分的算子](../development/adding-a-model-operator.md)。

函数签名就是算子 schema 的参数，末尾再追加三个仅关键字参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `out` | `None` | 不传则由框架分配输出。传入时改调 `_out` 变体写进调用方的缓冲，须按该页 `输出说明` 的顺序给齐每个输出；只有一个输出时可以直接给一个 Tensor |
| `backend` | `None` | 指定后端，接受字符串或 `Backend` 枚举；不传按 [后端路由](../concepts/backend-routing.md) 选择 |
| `kernel_id` | `None` | 指定具体 kernel，取值见该页 `实现` 表 |

`glm_kda_pd_verify`、`mla_prolog_opt`、`single_prefill_catlass`、`matmul`、`matmul_bias_silu` 以及模型命名空间下的 `deepseek_v4_1.compressor`、`hy_v4.key_pool_norm`、`deepseek_v4_1.quant_lightning_indexer`（含 `quant_lightning_indexer_metadata`）使用手写入口，签名以所在页的 `函数原型` 为准。其中 `hy_v4.key_pool_norm` 与 QLI 支持 `backend` 和 `kernel_id`，由算子分配输出，不接受 `out`。

装配逻辑在 [`flashinfer/operators/runtime.py`](../../flashinfer/operators/runtime.py) 的 `public_function`。

## Attention

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`quant_flash_attn`](attention/quant_flash_attn.md) | A5、A2、A3 | C4A4（分页/稠密）/ INT8（分页）量化注意力主算子 |
| [`quant_flash_attn_metadata`](attention/quant_flash_attn_metadata.md) | A5、A2、A3 | 为主算子生成设备侧调度表 |
| [`mixed_quant_flash_attn`](attention/mixed_quant_flash_attn.md) | A5 | BF16 Q / FP4 KV 混合量化分页 GQA |
| [`mixed_quant_flash_attn_metadata`](attention/mixed_quant_flash_attn_metadata.md) | A5 | 为混合量化主算子生成 FA/FD 调度表 |
| [`single_prefill_catlass`](attention/single_prefill_catlass.md) | A5、A2、A3 | 单请求稠密 prefill，CATLASS 实现 |
| [`mla_prolog_opt`](attention/mla_prolog_opt.md) | A5 | CATLASS Python MXFP8 MLA 前处理，支持动态 token 数、Query 分开或合并输出、可选 `[N,T,576]` 头优先布局、分页 KV 缓存原地更新 |
| [`block_indexer_rearrange`](attention/block_indexer_rearrange.md) | A2、A3 | TND 块级 TopK 索引展开 |
| [`quant_lightning_indexer`](attention/quant_lightning_indexer.md) | A5 | 统一 MXFP8 分页量化闪电索引 |
| [`permute_qkv`](attention/permute_qkv.md) | A2、A3 | 按组重排并拼接 Q/K/V 头 |
| [`unpermute_qkv`](attention/unpermute_qkv.md) | A2、A3 | 从打包头还原 Q/K/V |

## 模型

归某个模型所有、而不是归通用族所有的算子。调用入口是 `flashinfer.<model>.<算子>`，源码在每一棵树的 `models/<model>/<算子>/` 下。两种分类的区别、交付件清单与新增模型的步骤见 [新增按模型划分的算子](../development/adding-a-model-operator.md)。

### DeepSeek V4.1 (`deepseek_v4_1`)

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`bf16_gemm`](models/deepseek_v4_1/bf16_gemm.md) | A5 | DSV4.1 C2 与 LM head BF16 矩阵乘，固定 K/N，动态 M |
| [`fp8_gemm`](models/deepseek_v4_1/fp8_gemm.md) | A5 | DSV4.1 Q-A/SWA-KV MXFP8/MXFP4 矩阵乘，固定 K/N，动态 M |
| [`mega_gate`](models/deepseek_v4_1/mega_gate.md) | A5 | 融合 BF16 门控投影、TopK 路由与专家副本映射 |
| [`mega_mhc`](models/deepseek_v4_1/mega_mhc.md) | A5 | 四路残差混合、混合系数更新、RMSNorm 和 MXFP8 量化，支持 BF16 与 FP8 输出 |
| [`engram_gate_fwd`](models/deepseek_v4_1/engram_gate_fwd.md) | A5 | Engram 门控前向，RMSNorm 点积经钳位带符号开方与 sigmoid 成门 |
| [`quant_lightning_indexer`](models/deepseek_v4_1/quant_lightning_indexer.md) | A5 | MXFP4 分页 QLI，产出 token TopK、块候选与 `compact_lens` |

### HY V4

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`key_pool_norm`](models/hy_v4/key_pool_norm.md) | A5 | Key 分组压缩、分页缓存与无缓存 RMSNorm、RoPE 融合 |
| [`pool_key_indexer_metadata`](models/hy_v4/pool_key_indexer.md#pool_key_indexer_metadata) | A5 | 按有效长度生成调度计划；每请求最多 32768 个 Q token、262144 个完整 K 池 |
| [`pool_key_indexer`](models/hy_v4/pool_key_indexer.md#主算子) | A5 | 输出请求内 token 索引；[模型 Fast 路径](models/hy_v4/pool_key_indexer.md#调度策略)支持 B=1..256 的稠密 Prefill 及分页 Decode/Prefill |

### Kimi V3.1

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`indexer_prolog`](models/kimi_v3_1/indexer_prolog.md) | A5 | Kimi V3.1 decode 的 indexer prologue 融合，T=1..256，权重输出支持 BF16/FP32 |
| [`kv_quant_sparse_flash_attention`](models/kimi_v3_1/kv_quant_sparse_flash_attention.md) | A5 | Kimi LTP/DCP 统一分页量化稀疏注意力，CATLASS DSL 实现 |
| [`grouped_matmul_situ_quant`](models/kimi_v3_1/grouped_matmul_situ_quant.md) | A5 | 用于 Kimi V3.1 MoE 推理，融合分组矩阵乘、反量化、SiTU 激活和 MXFP8 动态量化 |

### Step V5

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`index_region_score`](models/step_v5/index_region_score.md) | A5 | 分页历史 region 加权评分、TopK 选择与当前 region 追加 |
| [`swa_prolog`](models/step_v5/swa_prolog.md) | A5 | Step5 BF16 稠密投影、Q/K RMSNorm 与 RoPE，原地写入 FP8 分页 KV 缓存 |
| [`gbsa_prolog`](models/step_v5/gbsa_prolog.md) | A5 | Step5 稀疏层投影、归一化与 RoPE，原地写入 FP8 分页 KV 和 verify 摘要 |

### LongCat

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`dsa_sparse_prolog`](models/longcat/dsa_sparse_prolog.md) | A2、A3 | DSA 前向预处理，包含 Query 和 KV 投影、RMSNorm、缩放与 RoPE |
| [`lightning_indexer`](models/longcat/lightning_indexer.md) | A2、A3 | 稀疏注意力索引生成：为每个 token 选取 TopK 个相关 KV 块，支持 sink/滑窗强制保留 |

### DeepSeek V4.1

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`mixed_quant_sparse_flash_mla`](models/deepseek_v4_1/mixed_quant_sparse_flash_mla.md) | A5 | DeepSeek V4.1 混合量化稀疏 MLA（528B FP8 + 288B FP4，CATLASS DSL） |
| [`mla_epilogue_950`](models/deepseek_v4_1/mla_epilogue_950.md) | A5 | DeepSeek V4.1 分组 attention 输出融合反 RoPE、MXFP8 量化与两级投影（CATLASS DSL） |
| [`mla_prolog_950`](models/deepseek_v4_1/mla_prolog_950.md) | A5 | DS4.1 定制的 MXFP8 MLA 前处理，单 MIX kernel 完成 QA/KV 投影、RMSNorm、QR 动态量化、QB 投影、尾部 RoPE 与分页 KV cache 写回 |
| [`compressor`](models/deepseek_v4_1/compressor.md) | A5 | KV 压缩器：逐通道 softmax 池化加整行 RMSNorm，含线性/环回 state cache 原地更新 |
| [`quant_sparse_lightning_indexer`](models/deepseek_v4_1/quant_sparse_lightning_indexer.md) | A5 | DeepSeek V4.1 MXFP4 稀疏索引器，支持分页 Decode 和候选 KV 快照复用 |

### GLM

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`glm_kda_pd_verify`](models/glm/glm_kda_pd_verify.md) | A2、A3 | 普通 PD 卷积、RecoverSSM Verify 与门控 RMSNorm，含历史和候选记录原地写回 |

### GLM V5

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`lightning_indexer`](models/glm_v5/lightning_indexer.md) | A5 | 稀疏注意力全可见 / 右对齐因果 TopK 索引打分 |
| [`sparse_flash_attention`](models/glm_v5/sparse_flash_attention.md) | A5 | 稀疏注意力前向，支持 16K 连续 KV 和分页 KV |
| [`sparse_flash_mla_csa`](models/glm_v5/sparse_flash_mla_csa.md) | A5 | 双 KV 稀疏 MLA 与独立 RoPE，支持 BSND 和 TND |
| [`quant_sparse_flash_attention`](models/glm_v5/quant_sparse_flash_attention.md) | A5 | 单路分页 FP8 稀疏注意力（QSFA），支持变长 Query、逐行 Top-K 长度和逐头 sink |
| [`mixed_qsfa_gather`](models/glm_v5/mixed_qsfa_gather.md) | A5 | Host 池 compact plan 回填与 656 字节 FP8 稀疏注意力的融合算子 |
| [`mixed_quant_sparse_flash_mla`](models/glm_v5/mixed_quant_sparse_flash_mla.md) | A5、A2、A3 | 双路分页稀疏 MLA（QSMLA）：A5 为 FP8 `catlass_dsl`，A2/A3 为有符号 INT8 `ascendc`，支持变长 Query、128-token 滑窗与稀疏 KV 共享 softmax |
| [`sparse_flash_attention_grad`](models/glm_v5/sparse_flash_attention_grad.md) | A5 | BSND 稀疏注意力反向，计算 Q、K、V 和可选的 RoPE 梯度 |
| [`sparse_flash_mla_grad`](models/glm_v5/sparse_flash_mla_grad.md) | A5 | BSND 双路 MLA 反向，结合 128-token 滑窗与因果稀疏注意力 |
| [`hisparse_pre_qlih`](models/glm_v5/hisparse_pre_qlih.md) | A3、A5 | PreQLIH（AICPU）汇总三张块表，从物理标签恢复槽位映射，枚举空槽并生成请求元数据 |
| [`hisparse_post_qlih`](models/glm_v5/hisparse_post_qlih.md) | A3、A5 | PostQLIH（AICPU）按复制计划提交物理标签，并按 QLIH 聚合分数为下一步腾出热槽 |
| [`hisparse_fused_quant_lightning_indexer_hit`](models/glm_v5/hisparse_fused_quant_lightning_indexer_hit.md) | A3、A5 | QLIH（AI Core）按因果可见范围计算 TopK，区分常驻、命中和缺失项，生成跨路去重的复制计划 |
| [`hisparse_fused_scatter_copy_quant_sparse_flash_attention`](models/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention.md) | A3、A5 | HiSparse 融合回填与稀疏注意力算子（AI Core）：按请求回填 HBM 热缓存并计算稀疏 MLA 注意力，支持分离 Query 与 RoPE 输入，返回 `[T,H,512]` |

### Qwen

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`mega_gdn_decode`](models/qwen/mega_gdn_decode.md) | A2、A3 | GDN Decode / MTP-Verify 单核大融合（QKVZ/BA 投影、因果卷积、RecoverSSM verify、门控归一化与 O 投影） |

### GLM

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`flash_kda`](models/glm/flash_kda.md) | A2、A3 | Chunk-32 融合 Kimi Delta Attention 前向，支持变长与 KV/VK 状态读写 |

## GEMM

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`matmul`](gemm/matmul.md) | A5 | 稠密矩阵乘，三后端共享同一契约 |
| [`matmul_bias_silu`](gemm/matmul_bias_silu.md) | A5 | 矩阵乘 + bias + SiLU |
| [`grouped_matmul_k_dim`](gemm/grouped_matmul_k_dim.md) | A2、A3 | 沿共享 K 轴的分组矩阵乘 |
| [`grouped_matmul_swiglu_quant`](gemm/grouped_matmul_swiglu_quant.md) | A2、A3 | 分组整数 GEMM + 反量化 + SwiGLU + INT8 量化 |
| [`gmm_local_exp`](gemm/gmm_local_exp.md) | A2、A3 | 本地专家分组矩阵乘，非本地行保留原值 |
| [`gmm_local_exp_with_zero`](gemm/gmm_local_exp_with_zero.md) | A2、A3 | 本地专家分组矩阵乘，非本地行清零 |
| [`mixed_quant_group_matmul_activation_quant_down`](gemm/mixed_quant_group_matmul_activation_quant_down.md) | A5 | 混合 W2/W4 分组矩阵乘、门控激活、量化与 Down 投影 |

## MoE

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`histogram`](fused_moe/histogram.md) | A2、A3 | 统计每个专家的 token 数 |
| [`merge_chunk2`](fused_moe/merge_chunk2.md) | A2、A3 | 按专家合并两路特征并累加计数 |

## 族总览

下面三页只讲路由层：同族接口分别落到哪个后端、支持域到哪里为止，不重复单算子的参数细节。

| 页面 | 覆盖 |
| --- | --- |
| [Attention 接口与实现范围](attention.md) | single/batch CANN 路线、CATLASS 与 arch22 的分工 |
| [GEMM、量化融合与 MoE](gemm.md) | 相近矩阵接口的区别与 MoE 组合接口 |
| [其他 Tensor 算子](tensor-ops.md) | 逐元素与归约类接口的参数与路由 |
