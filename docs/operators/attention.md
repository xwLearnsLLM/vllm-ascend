# Attention 接口与实现范围

面向集成者：本页区分当前可调用的 single/batch CANN、独立 CATLASS FA 和 arch22 SFA，避免把同族接口当成同一实现或支持域。

## 公共接口

| 路线 | 入口 | 实现与边界 |
| --- | --- | --- |
| single prefill/decode | `single_prefill_with_kv_cache`、`single_decode_with_kv_cache` | CANN FIA；FP16/BF16，NHD/HND、GQA 等以公共校验和 runner 为准 |
| batch paged/ragged prefill | 对应 BatchPrefill wrapper 的 plan/run | 真实 Tensor 路径为 CANN；组合逐请求 gather/FIA/拼接，不等于完整 fused scheduler |
| batch paged decode | BatchDecode wrapper 的 plan/run | CANN 路径，计划与 workspace 由 wrapper 持有；名字带 CUDAGraph 不扩大图能力 |
| 独立 dense CATLASS | [`single_prefill_catlass`](attention/single_prefill_catlass.md) | Ascend910B/Ascend910C/Ascend950、本仓 AOT，允许声明范围内的缺包 JIT |
| DSA 稀疏注意力预处理 | [`dsa_sparse_prolog`](models/longcat/dsa_sparse_prolog.md) | 归 LongCat 模型所有，入口为 `flashinfer.longcat.dsa_sparse_prolog`。A2/A3 使用 Ascend C 预编译包，返回 Query、压缩 KV、单头 Key 位置分量和归一化中间量 |
| MLA 前处理 | [`mla_prolog_opt`](attention/mla_prolog_opt.md) | Ascend950，CATLASS Python JIT，支持 MXFP8 投影、动态 token 数和分页 KV 缓存原地更新 |
| Lightning Indexer | [`lightning_indexer`](models/longcat/lightning_indexer.md) | 归 LongCat 模型所有，入口为 `flashinfer.longcat.lightning_indexer`。A2/A3 使用 Ascend C 预编译包，头加权 ReLU(QK) 归约 + 块聚合 TopK，输出稀疏索引与可选分数 |
| MLA sparse | [`sparse_flash_attention`](models/deepseek/sparse_flash_attention.md) | 归 DeepSeek 模型所有，入口是 `flashinfer.deepseek.sparse_flash_attention`；Ascend910B/Ascend910C 共用 arch22、本仓 AOT-only；没有同 op 的 CANN/Triton 生产实现 |
| C4A4 分页 / 稠密 GQA | [`quant_flash_attn_metadata`](attention/quant_flash_attn_metadata.md)、[`quant_flash_attn`](attention/quant_flash_attn.md) | 面向 Ascend950 的 AICPU 调度与 Ascend C AOT 实现，支持 `TND`/`BSND`/`BNSD`、分页与稠密 KV、标准/打包 `q_descale`、隐式/显式因果掩码及静态 V 反量化系数 |
| INT8 分页 GQA | [`quant_flash_attn`](attention/quant_flash_attn.md#arch22-int8-分页模式) | Ascend910B/Ascend910C，使用 `quant_mode=12` |
| 混合量化分页 GQA | [`mixed_quant_flash_attn_metadata`](attention/mixed_quant_flash_attn_metadata.md)、[`mixed_quant_flash_attn`](attention/mixed_quant_flash_attn.md) | 面向 Ascend950 的 AICPU 调度与 Ascend C AOT 实现，BF16 Q 和 FP4 KV |
| 分组 QKV 重排 | [`permute_qkv`](attention/permute_qkv.md)、[`unpermute_qkv`](attention/unpermute_qkv.md) | Ascend910B/Ascend910C，arch22 向量核 AOT |
| GDN packed prefill | [`mega_gdn_prefill`](models/qwen/mega_gdn_prefill.md) | 归 Qwen 模型所有，入口为 `flashinfer.qwen.mega_gdn_prefill`。A2/A3，固定 chunk32，支持 BF16 和 INT8 投影 |

普通 single 的 auto 会读取全局默认，普通 batch Tensor 的非 reference plan 分支固定请求 cann；它们不是任意后端的统一占位接口。完整规则见 [后端路由](../concepts/backend-routing.md)。本仓自己实现的 attention 算子每个一页，另见 [算子文档索引](README.md)。

## 支持与缺口

普通 CANN Attention 的登记范围主要是 Ascend950，个别兼容入口另有 Ascend910B/Ascend910C 声明；按 [逐项矩阵](../backends/overview.md) 核对，不按设备目录名外推。

混合 BatchAttention、量化 KV provider 和完整上游 MLA/sparse/POD wrapper 尚未形成默认 NPU 产品面。保留的 Host 合同不是可运行后端说明；接口与图扩展目标集中在 [规划](../roadmap.md)。

源码：[single 前端](../../flashinfer/_single_attention.py)、[batch 前端](../../flashinfer/attention/public_batch.py)。单算子的声明位置见各自页面的实现一节。
