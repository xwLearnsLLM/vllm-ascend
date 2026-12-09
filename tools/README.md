# 仓库工具

本目录提供源码审计、回归验证、调优采集和兼容性维护工具。文件按职责命名；工具在仓库根目录以 `python -B -m tools.<模块名>` 执行。工具脚本不随 wheel 分发，运行时 API 和构建入口由 `flashinfer` 包提供。

## 验证与回归

| 工具 | 职责 | 环境要求 |
| --- | --- | --- |
| [run_regression.py](run_regression.py) | 跑一遍算子套件，保存日志、JUnit 与真实退出码；skip 或零选中记为失败 | 匹配本机 SoC 的真实设备与 AOT 产物 |
| [check_imports.py](check_imports.py) | 扫描包模块并报告导入错误 | 安装被扫描模块的依赖 |
| [check_torch_compile.py](check_torch_compile.py) | 检查 torch.compile、输出复用和 mutation；包含 graph-break 正向对照 | Torch 编译后端；CPU 或接口支持的 NPU |

```bash
python -B tools/run_regression.py
python -B -m tools.check_torch_compile --device cpu
```

## 路由审计

| 工具 | 职责 | 验证范围 |
| --- | --- | --- |
| [audit_dispatch_selection.py](audit_dispatch_selection.py) | 保存并比较固定元数据样例的路由结果、拒绝信息和实现身份 | 不分配 Tensor，不执行 kernel；样例不是完整支持矩阵 |
| [routing_capability_demo.py](routing_capability_demo.py) | 在私有 registry 中验证标准字段、自定义属性及关联约束 | 元数据场景；不修改生产登记或扩展支持范围 |

```bash
python -B -m tools.audit_dispatch_selection --write build/dispatch-before.json
python -B -m tools.audit_dispatch_selection --compare build/dispatch-before.json
```

路由审计只读元数据，不分配 Tensor、不执行 kernel；`torch.compile` 检查另属执行条件。设备 capture/replay 的支持范围由具体 Descriptor 及其真机证据限定，见 [图模式说明](../docs/npu_graph_extensions.md)。

## 调优与记录导出

| 工具 | 职责 | 环境要求 |
| --- | --- | --- |
| [collect_gemma_tuning.py](collect_gemma_tuning.py) | 显式测量 Gemma normalization 的 BLOCK=128/256 配置，记录数值校验与原始测量 | 真实 NPU、Triton Ascend；可指定 CPU affinity 与干扰条件 |
| [tune_flash_attention.py](tune_flash_attention.py) | 在独立 registry 中校验并测量 CATLASS AOT 与 Triton FA 候选 | 匹配支持域的真实 NPU、AOT 产物和 Triton Ascend |
| [export_tuning_data.py](export_tuning_data.py) | 将审核过的原始记录导出为受大小限制的 SoC 分组数据 | 不进行测量或编译；输出目录须为新目录 |

```bash
python -B -m tools.collect_gemma_tuning --help
python -B -m tools.tune_flash_attention --help
python -B -m tools.export_tuning_data --output-dir build/tuning-release
```

采集、数据存储与发布契约见 [离线调优](../docs/tuning.md)。没有输入记录时，导出命令生成空 manifest；该结果不构成性能测量或支持证据。

## API 兼容性维护

| 工具 | 职责 |
| --- | --- |
| [audit_operator_surface.py](audit_operator_surface.py) | 静态提取上游公开接口与测试中的调用方式 |
| [build_operator_comparison.py](build_operator_comparison.py) | 关联上游接口、本地登记和审核过的候选映射 |

源码分析使用 `--upstream` 指定的 FlashInfer checkout，默认位置为本仓相邻的 `flashinfer-ori`。`build_operator_comparison.py` 的候选映射规则由 `--rules` 显式提供，仓库不再内置规则文件，也不再维护集中的兼容性台账。静态匹配只记录接口事实，不代替数值或设备验证。

`metadata/` 只保留 `attention_operator_operations.json`：它是 Attention 算子运行时的操作目录，由 `flashinfer/attention/holistic.py` 在导入时加载，并随 wheel 打进 `flashinfer/data/`。生成报告、测量数据和编译缓存写入 `build/` 等输出目录。

## 算子构建

原生算子通过统一 CLI 生成、冻结与构建，按 `kernel_id` 选择实现：

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check
python -B -m flashinfer.operators build --kernel-id ascendc/attention/sparse_flash_attention/native/Ascend910B --output-dir build/sfa-aot
```

多目标 AOT、原生桥和 wheel 配置见 [编译与交付](../docs/ascendc_aot.md)，数值与安装验收见 [测试说明](../tests/README.md)。
