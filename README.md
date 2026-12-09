# FlashInfer-Ascend

对标生态实现，统一算子接口，提供昇腾高性能算子实现。支持自定义算子接入与灵活发布，助力模型 Day 0 开箱即用。

**FlashInfer-Ascend** 是面向昇腾 NPU 的推理算子适配框架，在 FlashInfer 风格的 Python API 下集成 CANN、Ascend C、Triton 和 CATLASS DSL 实现。框架根据输入元数据、计算语义、硬件能力和用户配置选择实现，并提供原生算子的构建、加载与交付机制。

[核心特性](#核心特性) · [目录结构](#目录结构) · [算子支持](#算子支持) · [后端与硬件](#后端与硬件) · [安装](#安装) · [快速上手](#快速上手) · [源码构建](#源码构建) · [测试](#测试) · [开发路线](#开发路线)

## 核心特性

---

- **统一接口与多后端实现**：以逻辑 `op` 关联公共 API、能力声明和后端 runner；提供直接函数、plan/run 与 run-only 接口，按算子契约对接推理框架。
- **基于能力的路由**：将 Tensor 元数据及量化、融合等计算语义映射到标准调用签名，按 dtype、shape、逻辑与物理布局、SoC 和实现约束筛选候选；支持算子自定义属性及合法组合校验。
- **可配置、可诊断的调度**：提供全局策略及接口声明的 `backend` / `kernel_id` 覆盖入口，输出候选拒绝原因和选择依据；有效离线调优记录优先，无记录时按配置、`priority` 和 kernel ID 确定选择。
- **Ascend C AOT 构建与交付**：从算子定义、原生 ABI 和 CMake 配置生成构建元数据与类型化 ACLNN 适配，统一校验源码、依赖、环境和产物身份，并通过 TorchNPU 桥执行。
- **Ascend C 多架构管理**：A2/A3 共用 arch22 源码和 runner，A5 使用 arch35 实现；每个物理 SoC 独立绑定 Descriptor、构建身份和二进制，一个芯片发布一个 wheel。
- **声明式算子扩展**：开发者维护公共定义、后端 implementation/runner、设备实现和独立数值样例；框架负责目录发现、索引、摘要、构建缓存和打包，并为带 schema 的直接算子生成 functional/out/FakeTensor 接入。

仅当实现声明与全局策略均允许时，AOT 缺包才进入 JIT；加载、校验和执行异常直接传播。`reference` 为显式选择的参考后端，用于语义与数值对照。

## 目录结构

---

```text
flashinfer-ascend/
 ├── flashinfer/              # Python 包：公共 API、路由、后端实现与构建入口
 │   ├── operators/           # 逻辑算子的公共定义与独立数值样例
 │   ├── runtime/             # 能力声明、调用签名与路由决策
 │   ├── ascendc/             # Ascend C 后端实现声明与 runner
 │   ├── cann/                # CANN 厂商算子适配
 │   ├── triton/              # Triton 后端实现与 kernel
 │   ├── catlass_dsl/         # CATLASS DSL 后端实现与 kernel
 │   ├── reference/           # 显式选择的参考实现
 │   ├── jit/                 # recipe、spec 冻结、编译与算子包加载
 │   ├── aot/                 # AOT 构建、冻结与 wheel 发布
 │   ├── aclnn/               # Torch/ACLNN 原生桥构建
 │   └── tuning/              # 离线调优记录的存储与查询
 ├── csrc/                    # Ascend C 设备源码、CMake 与生成的 recipe
 │   ├── kernels/             # 按 domain/op 组织的 host/device/tiling 实现
 │   └── aclnn_torch_adapter/ # 原生桥的公共头与适配源码
 ├── tests/                   # 算子数值正确性脚本，一个算子一个文件
 ├── tools/                   # 回归入口、源码审计与调优采集
 ├── examples/                # 一个接口多后端调用的可运行示例
 ├── docs/                    # 项目文档，入口见 docs/README.md
 ├── 3rdparty/                # 子模块，含固定版本的 CATLASS
 └── setup.py                 # 构建与打包入口
```

## 算子支持

---

| 算子族 | 实现示例 | 接口与约束 |
| --- | --- | --- |
| Attention | Prefill/Decode、Paged/Ragged KV、CATLASS dense prefill、受限 MLA 场景的 Sparse Flash Attention | [Attention](docs/operators/attention.md) |
| GEMM | FP16/BF16/FP32 MM/BMM、FP8 BMM/分组 GEMM、分段 GEMM、Matmul、MatmulBiasSiLU、GMM + SwiGLU + 量化 | [GEMM](docs/operators/gemm.md) |
| MoE | 融合专家计算、FP8 per-tensor 与 block-scale 实现 | [MoE](docs/operators/gemm.md) |
| Sparse Indexer | Index Region Score 区域打分与 TopK 选择 | [Index Region Score](docs/operators/attention/index_region_score.md) |
| Norm / Activation | RMSNorm、LayerNorm、Gemma 变体、SiLU/GELU 门控融合 | [Tensor 算子](docs/operators/tensor-ops.md) |
| RoPE | 位置编码、position ID、cache 与 inplace 形式 | [RoPE](docs/operators/tensor-ops.md) |
| Sampling | Top-K、Top-P、Min-P、联合采样及链式投机采样 | [Sampling](docs/operators/tensor-ops.md) |
| KV cache / 状态合并 | Paged KV append、单状态与多状态合并 | [KV 与状态操作](docs/operators/tensor-ops.md) |

> [!NOTE] 说明
>
> 本表按算子族给出实现举例，不表示每个组合都已验证。本仓自己实现的算子每个一页，索引见 [算子文档](docs/operators/README.md)。逐项的 op × backend × dtype × SoC 登记及对应测试见 [后端支持矩阵](docs/backends/overview.md)；登记只说明框架知道该实现及其能力声明，数值、编译、安装和图模式结论需要各自的运行证据。

Mixed BatchAttention 的默认 NPU provider、完整 MLA/块稀疏 Attention、上游量化转换及通信模块尚未接入；NPU 上的 PDL 参数按兼容契约关闭。未接入部分的扩展目标见 [规划与能力差距](docs/roadmap.md)。

## 后端与硬件

---

| backend | 实现来源 | 构建方式 |
| --- | --- | --- |
| `cann` | 已安装的 Torch/TorchNPU/CANN API 或组合 | 本框架无设备编译步骤 |
| `ascendc` | 本仓 Ascend C 原生实现，v2 ACLNN op-package | AOT；部分实现允许受控缺包 JIT |
| `triton` | Matmul、Gemma fused Add RMSNorm 的 Triton kernel | JIT |
| `catlass_dsl` | CATLASS DSL 写的 dense prefill kernel，仅 Ascend950 一条记录 | JIT；需可选依赖 `ascend-catlass-dsl` |
| `reference` | 显式参考实现 | 随 Python 包提供 |

| 产品系列 | 物理 SoC | 源码架构 | wheel 包名 | 原生 AOT 算子示例 |
| --- | --- | --- | --- | --- |
| A2 | `Ascend910B` | arch22 | `flashinfer_ascend_a2` | GMM/SwiGLU/量化、SFA、DsaSparseProlog、PermuteQkv、UnpermuteQkv、Histogram、MergeChunk2、CATLASS prefill |
| A3 | `Ascend910C` | arch22 | `flashinfer_ascend_a3` | 同 A2 |
| A5 | `Ascend950` | arch35 | `flashinfer_ascend_a5` | Matmul、MatmulBiasSiLU、CATLASS prefill |

A2/A3 共享 arch22 源码架构，但各自出包，产物严格绑定物理 SoC。A3 的编译目标和测试入口已登记，真机数值及安装验证尚未完成。`python -m flashinfer list-kernels --all` 逐项列出当前环境的实现 ID、后端、声明 SoC 和图能力。选择规则与覆盖入口见 [后端路由](docs/concepts/backend-routing.md)。

## 安装

---

预编译包按目标芯片、主机平台和运行栈匹配选取。NPU 执行依赖匹配的 Torch/TorchNPU/CANN，Triton 实现另需 Triton Ascend；导入名均为 `flashinfer`，同一环境只安装一个芯片的包。

```bash
python -m pip install ./flashinfer_ascend_a2-0.1.0.dev0-py3-none-linux_aarch64.whl
python -m flashinfer show-config
```

示例为 A2 的 aarch64 发行包，A3 为 `flashinfer_ascend_a3`，A5 为 `flashinfer_ascend_a5`。完整的环境要求、导入位置核对和装后自检见 [开始使用](docs/getting-started.md)。

## 快速上手

---

以下示例通过 CANN 后端执行矩阵乘并验证输出：

```python
import torch
import torch_npu
import flashinfer

a = torch.ones((16, 32), dtype=torch.bfloat16, device="npu")
b = torch.ones((32, 16), dtype=torch.bfloat16, device="npu")
y = flashinfer.mm_bf16(a, b, backend="cann")

expected = torch.full((16, 16), 32, dtype=torch.bfloat16)
torch.testing.assert_close(y.cpu(), expected)
```

`backend` 和 `kernel_id` 只适用于声明这些参数的接口。更多调用、诊断与 selftest 见 [开始使用](docs/getting-started.md)。

## 源码构建

---

源码构建需要 CANN 开发工具、CMake、C++17 编译器和子模块固定的 CATLASS。环境准备、`generate/check/build` 流程、原生桥构建、四种 wheel 构建模式及发布矩阵统一见 [编译、产物与交付](docs/ascendc_aot.md)。

```bash
python -B setup.py bdist_wheel
```

默认构建按本机芯片出包，编译该芯片的完整 AOT 集合并打包原生桥，结果写入 `dist/`。A2、A3、A5 分别交付 `flashinfer_ascend_a2`、`flashinfer_ascend_a3`、`flashinfer_ascend_a5`，每个包只含本芯片的原生产物；实际打包的 kernel ID 记录在包内 `flashinfer/data/wheel.json`。

## 测试

---

测试只覆盖算子数值正确性，一个算子一个脚本，全部位于 `tests/operators/`。

```bash
python -B tools/run_regression.py
```

全部用例都要真实编译或加载产物，入口不分档位。按算子收窄用 `-k`，指定芯片用 `--soc A2|A3|A5`；skip 或零用例对应非零退出码。用例只按 `backend="ascendc"` 的已声明实现展开（见 `flashinfer/operators/pytest_support.py` 的 `aot_params`），因此 CANN 厂商算子透传、Triton 与 `catlass_dsl` 实现的数值正确性在本仓**未验证**。覆盖面、验收口径与产物复用见 [测试与支持声明](docs/development/testing.md)。

## 开发与扩展

---

公共算子定义位于 `flashinfer/operators/<domain>/<op>/`，后端实现位于 `flashinfer/<backend>/<domain>/<op>/`，Ascend C 计算源码位于 `csrc/kernels/`。新增算子通过公共定义描述语义，通过各实现声明支持域与执行入口，并提供独立数值样例；生成元数据和交付资源由框架管理。

分层与文件职责见 [架构与术语](docs/concepts/architecture.md)，完整接入流程见 [接入算子与新增后端](docs/development/adding-an-operator.md)，维护与审计入口见 [仓库工具](tools/README.md)，提交规范见 [贡献约定](CONTRIBUTING.md)。

## 开发路线

---

| 方向 | 当前基础 | 扩展目标 |
| --- | --- | --- |
| 图模式 | 受限 CANN single-decode 参数更新接口；生产 Ascend C 实现保持 `NOT_CAPTURABLE` | 原生 AOT 图执行、资源准备复用、更多 Attention 场景的 capture/replay 验证 |
| 调优 | 显式离线测量、记录存储与查询，路由复用有效结果 | 通用 AutoTuner 执行上下文、tactic 搜索及完整执行身份失效管理 |
| 接口与后端一致性 | 部分 FlashInfer API 适配、统一逻辑 op 与多后端路由 | 补齐模型工作负载所需的参数与量化组合、等价后端及框架集成验证 |

设计范围、验收条件与兼容性差距见 [规划与能力差距](docs/roadmap.md)。

## 文档

---

[文档导航](docs/README.md) 给出完整目录与按用途的阅读路径，包含安装与调用、架构与路由、算子接口、算子接入、编译交付、配置参考、测试验收、特性设计与规划。

## 贡献、许可与致谢

---

协作规则见 [贡献约定](CONTRIBUTING.md)。项目使用 [Apache-2.0](LICENSE)；移植代码的版权头与来源注释保留在各自源文件内，许可全文见 [LICENSES/](LICENSES/)，其中包含 [CANN 开源许可](LICENSES/CANN-Open-Software-License-2.0.txt) 与 [BSD-3-Clause (Huawei)](LICENSES/BSD-3-Clause-Huawei.txt)。

本仓的 API 分类与调用风格参考 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)。上游致谢：FlashInfer is inspired by [FlashAttention](https://github.com/dao-AILab/flash-attention/), [vLLM](https://github.com/vllm-project/vllm), [stream-K](https://arxiv.org/abs/2301.03598), [CUTLASS](https://github.com/nvidia/cutlass), and [AITemplate](https://github.com/facebookincubator/AITemplate).

## Citation

---

FlashInfer 上游论文：

```bibtex
@article{ye2025flashinfer,
    title = {FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving},
    author = {
      Ye, Zihao and
      Chen, Lequn and
      Lai, Ruihang and
      Lin, Wuwei and
      Zhang, Yineng and
      Wang, Stephanie and
      Chen, Tianqi and
      Kasikci, Baris and
      Grover, Vinod and
      Krishnamurthy, Arvind and
      Ceze, Luis
    },
    journal = {arXiv preprint arXiv:2501.01005},
    year = {2025},
    url = {https://arxiv.org/abs/2501.01005}
}
```
