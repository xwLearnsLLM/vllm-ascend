# 文档导航

---

本仓在 FlashInfer 风格 API 下提供昇腾算子的登记、路由、构建和执行适配。文档以当前代码为依据，分别说明已有实现、支持限制和待实现目标。

## 文档目录结构

```text
docs/
├── README.md                     # 文档导航（本页）
├── getting-started.md            # 安装、导入核对与第一个调用
├── ascendc_aot.md                # 编译、产物与交付
├── npu_graph_extensions.md       # 图模式接口与范围
├── tuning.md                     # 离线调优的测量、查询与记录
├── roadmap.md                    # 规划与能力差距
├── concepts/                     # 概念与机制
│   ├── architecture.md           # 架构、分层与术语
│   └── backend-routing.md        # 后端路由与失败语义
├── backends/                     # 支持范围
│   └── overview.md               # 后端与算子登记矩阵
├── operators/                    # 算子接口与约束
│   ├── README.md                 # 自研算子索引
│   ├── attention.md              # Attention 路由与支持域总览
│   ├── attention/                # 自研 attention 算子，一算子一页
│   ├── gemm.md                   # GEMM、量化融合与 MoE 总览
│   ├── gemm/                     # 自研 GEMM 算子，一算子一页
│   ├── fused_moe/                # 自研 MoE 算子，一算子一页
│   ├── models/<model>/           # 归模型所有的算子，一算子一页
│   └── tensor-ops.md             # Norm、Activation、RoPE、Sampling、KV
├── development/                  # 开发与维护
│   ├── adding-an-operator.md     # 接入通用族算子与新增后端
│   ├── adding-a-model-operator.md  # 接入按模型划分的算子（models/<model>/）
│   ├── configuration.md          # 环境变量、CLI 与配置作用域
│   └── testing.md                # 测试与支持声明
└── features/                     # 跨算子执行机制的设计主文
    ├── README.md                 # 特性设计索引
    ├── wrapper-and-aclgraph-design.md  # Wrapper、原生准备复用与 NPU 图模式设计
    └── autotuner-design.md       # AutoTuner 候选、测量、缓存与执行交接设计
```

## 核心文档导航

**快速跳转**：[入门](#入门) | [概念与机制](#概念与机制) | [算子接口](#算子接口) | [开发与维护](#开发与维护) | [构建与交付](#构建与交付) | [特性与规划](#特性与规划)

### 入门

| 内容 | 说明 |
| --- | --- |
| [getting-started](getting-started.md) | 安装 wheel、核对导入位置、第一个 Tensor 调用与装后 selftest |
| [backends/overview](backends/overview.md) | op × backend × dtype × SoC 的实际登记、支持标签与对应测试定义 |
| [development/configuration](development/configuration.md) | 全部环境变量、CLI 子命令与配置作用域，运行期与构建期分列 |

### 概念与机制

| 内容 | 说明 |
| --- | --- |
| [concepts/architecture](concepts/architecture.md) | 分层、术语、一次调用的完整路径，以及作者目录与框架职责的边界 |
| [concepts/backend-routing](concepts/backend-routing.md) | 候选筛选与选择规则、显式覆盖入口、拒绝原因、回退与失败语义 |

### 算子接口

| 内容 | 说明 |
| --- | --- |
| [operators/README](operators/README.md) | 自研算子索引，按族列出 SoC、用途与文档入口 |
| [operators/attention](operators/attention.md) | Attention 各路线分别落到哪个后端，以及支持域的边界 |
| [operators/gemm](operators/gemm.md) | 相近矩阵接口的区别与 MoE 组合接口 |
| [operators/tensor-ops](operators/tensor-ops.md) | Norm、Activation、RoPE、Sampling、KV 与状态合并的参数与路由 |

### 开发与维护

| 内容 | 说明 |
| --- | --- |
| [development/adding-an-operator](development/adding-an-operator.md) | **通用族分类**（attention、gemm、fused_moe 等，沿用原生 FlashInfer 的族划分）：作者文件、公共定义、实现声明、设备入口与验收 |
| [development/adding-a-model-operator](development/adding-a-model-operator.md) | **按模型分类**（`models/<model>/`，接口是 `flashinfer.<model>.<算子>`）：两种分类的区别与归属判定、逐后端交付件清单、新增模型的完整流程 |
| [development/testing](development/testing.md) | 当前覆盖面与缺口、回归入口、用已有产物跑单算子验收、独立 golden 与容差、装后验证 |
| [../tools/README](../tools/README.md) | 源码审计、工具检查与显式调优采集的入口 |

### 构建与交付

| 内容 | 说明 |
| --- | --- |
| [ascendc_aot](ascendc_aot.md) | 声明到构建身份、源码环境准备、generate/freeze/build、原生产物与执行、Triton 与 CANN、原生桥与 wheel 的四种构建模式 |

### 特性与规划

| 内容 | 说明 |
| --- | --- |
| [features/README](features/README.md) | 跨算子执行机制的设计主文索引，以及设计与已实现接口的区分约定 |
| [npu_graph_extensions](npu_graph_extensions.md) | 当前可用的 NPU 图参数更新接口、适用范围与扩展方式 |
| [tuning](tuning.md) | 显式候选采集、存储与有效性判定、冠军记录查询与发布治理 |
| [roadmap](roadmap.md) | 图模式、Tuning、接口与后端一致性的扩展目标与交付顺序 |

## 支持状态的含义

登记只说明框架知道该实现及其能力声明；测试定义只说明有可执行的覆盖入口。数值、编译、安装、图模式和性能结论需要分别对应实际运行证据。没有接通的后端不作为当前实现介绍，待补能力集中放在 [规划与能力差距](roadmap.md)。设计文档中的新模块、协议和示例明确标为设计，不作为已实现 API。

## 事实来源

- 公共语义：`flashinfer/operators/<domain>/<op>/operator.py` 及既有领域前端。
- 后端能力和执行：`flashinfer/<backend>/<domain>/<op>/implementation.py`、`runner.py`。
- 原生计算：`csrc/kernels/<domain>/<op>/`；Triton 计算：对应后端目录的 `kernels.py`。
- 归模型所有的算子在上面每一处都多一级 `models/<model>/`，见 [新增按模型划分的算子](development/adding-a-model-operator.md)。

历史任务报告、临时测试输出、旧扫描快照和演示附件不作为正式文档维护。生成 JSON 与本地测量留在构建/运行目录；正式文档不使用内部任务号或优先级编号。
