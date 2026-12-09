# GEMM、量化融合与 MoE

面向集成者和算子开发者：本页说明相近矩阵接口的区别、Matmul 三后端选型，以及 grouped/量化融合算子的实际约定。

## 普通与分段 GEMM

| 接口 | 当前实现 | 限制 |
| --- | --- | --- |
| `mm_bf16` / `bmm_bf16` | CANN | 名称保留上游，声明含 BF16/FP16/FP32；按真实输入与 SoC 校验 |
| `bmm_fp8` | CANN grouped matmul | Ascend950、E4M3/E5M2 输入与相应 scale/output 约定 |
| `gemm_fp8_nt_groupwise` | CANN | Ascend950、NT 与分组 scale 布局；不提供所有上游低精度格式 |
| `SegmentGEMMWrapper` | CANN | run-only：构造后 run，不增加上游没有的 plan 步骤 |
| `matmul` | CANN / Ascend C / Triton | 相同公共 BF16/ND 契约，当前三者均为 Ascend950 的限定尺寸域 |
| `matmul_bias_silu` | Ascend C | `silu(A @ B + bias)`，BF16、ND、M/N/K 为 16..256 的 16 倍数 |

## MoE 组合接口

`fused_moe`、`fp8_per_tensor_scale_moe`、`fp8_block_scale_moe` 使用已有 CANN 原语组合与受限外部接入。它们不提供上游全部 backend、激活、量化方式和 moe_ep API。

CANN MoE 与其他通用实现统一以 `Ascend910C` 声明 A3，硬件名 `Ascend910_93xx` 归一为该值。GMM 的 B/C 变体共享源码与 runner，A2 和 A3 的包分别收集各自产物；A3 真机数值未验证。Matmul/FP8 等现有 A5 限定域不因共享源码而扩大，按 [矩阵](../backends/overview.md) 判断。

单算子说明见 [算子文档索引](README.md)。

源码：[公共 GEMM](../../flashinfer/gemm.py)、[Ascend C](../../flashinfer/ascendc/gemm/)、[CANN](../../flashinfer/cann/gemm/)、[Triton Matmul](../../flashinfer/triton/gemm/matmul/)、[MoE 适配](../../flashinfer/cann/fused_moe/)。
