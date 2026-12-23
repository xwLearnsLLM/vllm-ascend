# 接入算子与新增后端

面向算子开发者：本页说明必须手写的文件、框架生成的内容，以及从公共接口到设备验收的完整工作流。

## 先区分逻辑算子和实现

新增计算语义，新增公共 `operator.py`；给已有算子增加后端，则复用其逻辑 op、参数和输出语义，只新增后端 implementation/runner 与计算实现。公共层不按 backend 复制一份接口，也不把 Ascend C 的原生参数顺序强加给 Triton/CANN。

## 两种分类

本仓的算子有两种分类方式。本页描述**通用族分类**：沿用原生 FlashInfer 的族划分（attention、gemm、fused_moe、norm 等），算子放 `<族>/<算子>/`，公共接口同时进 `flashinfer` 顶层和所在族模块。

归某个模型所有的算子属于另一种分类：每一棵树里多一级 `models/<model>/`，公共接口是 `flashinfer.<model>.<算子>`，不进顶层。其归属判定、交付件清单与新增流程单独成页，见 [新增按模型划分的算子](adding-a-model-operator.md)。两页的公共定义写法、实现声明、设备入口与验收规则完全相同，本页以下内容对两类算子同样适用。

## 作者文件

已有算子族的常规 PR 提交本算子的定义、实现、独立数值样例和一份审核记录。特有的输入约束或边界行为放在算子专项测试里，面向用户的新参数写入对应算子页。根 README、通用测试和发布检查只在框架行为变化时更新。

| 文件 | 作者职责 |
| --- | --- |
| `flashinfer/operators/<domain>/<op>/operator.py` | OperatorDefinition：公共 schema、输出名、元数据 infer、必要值校验；既有富接口可引用 public_entry |
| 同目录 `cases.py` | 新 schema 直接算子必须提供独立 CPU golden、样例、参数矩阵和逐输出容差；必要时验证某项功能实际生效 |
| `flashinfer/<backend>/<domain>/<op>/implementation.py` | 后端声明、Support、runner/工厂；原生实现还声明 NativeBinding/BuildConfig |
| 同目录 `runner.py` | 选型后将逻辑参数适配到后端，处理真实启动、workspace、stream 和资源寿命 |
| `csrc/kernels/<domain>/<op>/op_kernel/` | Ascend C 设备实现；统一入口与实际提供的 arch22/arch35 分支 |
| 同算子 `op_host/`、按需 `include/` | OpDef、infer、host tiling/workspace、共享布局 |
| 同算子可选 CMake | 扩展 host/device 编译选项，纳入构建身份 |
| Triton 后端目录的 `kernels.py` | 实际 Python 设备 kernel，不放到 csrc |

CANN runner 调用已有原生 API；reference 按相同后端声明协议提供显式参考。全仓只有根目录 `LICENSE` 一份许可全文（CANN 开源许可）；移植源文件开头保留版权行与来源注释，不再逐文件写授权声明，也不在每个算子目录维护重复许可证或手填 provenance JSON。

## 交付件清单：AscendC、catlass_dsl 与 tilelang

本仓自研 kernel 有两类写法，交付件的数量和位置不同：AscendC 把计算写在 `csrc/` 的 C++ 源码里，走 AOT 编译和打包；catlass_dsl 和 tilelang 把计算写在后端目录的 Python DSL 里，调用时 JIT 编译。下面三张表按 kernel 代码、接口注册、测试脚本、算子文档四项列出各自的实际文件，路径取自仓库现有算子。

### AscendC

范本：`gemm.matmul`，本仓唯一同时有 Ascend C、CANN 和 Triton 三套实现的算子。下表是它的 Ascend C 这一份。

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| kernel 代码 | [`csrc/kernels/gemm/matmul/op_kernel/`](../../csrc/kernels/gemm/matmul/op_kernel/) | `native.cpp` 定义具名 `__global__ __aicore__` 入口 `fi_matmul`，按 `__CCE_AICORE__` 选择 `arch22/`、`arch35/` 或 `common/` 下的实现头；matmul 只提供 `arch35/`，其他架构直接 `#error` |
| kernel 代码 | 同算子 [`op_host/`](../../csrc/kernels/gemm/matmul/op_host/) | OpDef、推形与 host tiling。算子大时拆成 `*_def.cpp`、`*_infershape.cpp`、`*_tiling.cpp` / `*_tiling.h`，matmul 小到放在一个 `matmul.cpp` 里；host/device 共享的布局放 `include/`，matmul 的 tiling 结构在 [`include/flashinfer_ascend/matmul_tiling.h`](../../csrc/kernels/gemm/matmul/include/flashinfer_ascend/matmul_tiling.h) |
| kernel 代码 | 同算子 `CMakeLists.txt` | 只在 `BuildConfig` 显式启用时生效，用于追加 host/kernel 编译选项；matmul 没有 |
| 接口注册 | [`flashinfer/ascendc/gemm/matmul/implementation.py`](../../flashinfer/ascendc/gemm/matmul/implementation.py) 的 `IMPLEMENTATION` | 填 `Support`、`BuildConfig`（`device`/`host`/`op_type`/`tiling`/`task_type`/`sync_policy`）、`NativeBinding`（Tensor 顺序、`dtype_signatures`、属性）与 `workspace_bound`；ABI 相同的多目标改用 `AscendCImplementation.for_targets(...)` 一次声明全部 SoC |
| 接口注册 | 同目录 [`runner.py`](../../flashinfer/ascendc/gemm/matmul/runner.py) | 可选。需要准入判断、常量或参数改写时提供；纯标准 Tensor 适配可省略，框架用默认 runner，例如 `flashinfer/ascendc/fused_moe/histogram/` 只有 `implementation.py` |
| 接口注册 | [`flashinfer/operators/gemm/matmul/operator.py`](../../flashinfer/operators/gemm/matmul/operator.py) 的 `OPERATOR` | 新语义才新增：`schema`、`output_names`、`tensor_shapes`、`infer` |
| 测试脚本 | 逻辑 op 目录的 [`cases.py`](../../flashinfer/operators/gemm/matmul/cases.py) | 必需：`golden`（独立 CPU 参考）、`sample`、`CASE_PARAMETERS`、`TOLERANCES`。数值验收的全部输入与容差都来自这里 |
| 测试脚本 | [`tests/operators/test_matmul.py`](../../tests/operators/test_matmul.py) | 必需，且各脚本形状一致，只有 `OP` 不同；硬件门控由实现声明带入，脚本不重复写 |
| 算子文档 | [`docs/operators/gemm/matmul.md`](../operators/gemm/matmul.md) | 必需：一算子一页，章节固定为产品支持情况、功能说明、函数原型、参数说明、输出说明、实现、数值验证 |
| 算子文档 | [`docs/operators/README.md`](../operators/README.md) 对应族的表格 | 索引加一行：算子、SoC、一句话用途 |
| 算子文档 | [`docs/backends/overview.md`](../backends/overview.md) | 逐 `op × backend × dtype × SoC` 一行，写明支持域与测试入口；多 SoC 分行 |
| 算子文档 | 可选的 `csrc/kernels/<domain>/<op>/README.md` | 只有部分移植算子有，用于记录上游来源的参数表、约束和原工程构建命令 |

逻辑目录名与 `csrc` 目录名不一致时，由 `AscendCImplementation` 的 `source_dir=` 显式指向，例如 `fused_moe/histogram` 的源码在 `csrc/kernels/moe/histogram`。`flashinfer/data/` 下的 registry、manifest 与 recipe 全部由 `python -B -m flashinfer.operators generate` 生成且不入库；`__init__.py`、领域汇总、Torch 注册器和 `flashinfer/selftest.py` 的清单在常规新增时都不改。

### catlass_dsl

下表以 `catlass_dsl/attention/single_prefill_catlass/Ascend950` 为例，给已有的逻辑算子增加一个后端。

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| kernel 代码 | [`flashinfer/catlass_dsl/attention/single_prefill_catlass/kernels.py`](../../flashinfer/catlass_dsl/attention/single_prefill_catlass/kernels.py) | `@tla.jit` 装饰的设备函数，`import catlass.tla as tla`。没有 `csrc/` 源码、没有 OpDef、没有 CMake |
| 接口注册 | 同目录 [`implementation.py`](../../flashinfer/catlass_dsl/attention/single_prefill_catlass/implementation.py) 的 `IMPLEMENTATION` | `CatlassDslImplementation`，填 `kernel_id`、`target_soc`、`Support`、`KernelConstraints`、`source=PythonKernel(language="catlass_dsl")`、`runner_factory` |
| 接口注册 | 同目录 [`runner.py`](../../flashinfer/catlass_dsl/attention/single_prefill_catlass/runner.py) | 必需：负责 `tla.compile`、`from_dlpack` 包装、block 数，以及按 `(device, dtype)` 缓存已编译结果 |
| 接口注册 | 逻辑 op 的 `operator.py` | 已有逻辑 op 时复用，不新增 |
| 测试脚本 | [`test_single_prefill_catlass_dsl.py`](../../tests/operators/test_single_prefill_catlass_dsl.py) | `public_cases(OP, backend="catlass_dsl")` 配合 `check_public_case(..., backend="catlass_dsl")` 展开并指定该后端。 |
| 算子文档 | 对应的 [`docs/operators/<族>/<算子>.md`](../operators/) 的 `实现` 表 | 加一行 kernel ID，编译方式写 `jit`，并写明它不被默认路由选中 |
| 算子文档 | [`docs/backends/overview.md`](../backends/overview.md) | 与 Ascend C 记录分行，注明依赖 `ascend-catlass`、须显式选择，以及是否有测试覆盖 |

框架按 `flashinfer/<backend>/<domain>/<op>/implementation.py` 的路径自动发现实现，目录名 `catlass_dsl` 即 `Backend.CATLASS_DSL` 的值，无需改动任何注册表。该后端依赖可选的 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra），且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。

### tilelang

范本：`tilelang/deepseek/engram_gate_fwd/Ascend950`，全仓唯一一条 tilelang 记录，且是按模型划分的算子，所以路径带 `models/<model>/`。

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| kernel 代码 | [`flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/kernels.py`](../../flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/kernels.py) | `@tilelang.jit` 装饰的工厂返回 `@T.prim_func`，`from tilelang.ascend import language as T` 与 `language.simd as S`。没有 `csrc/` 源码、没有 OpDef、没有 CMake |
| 接口注册 | 同目录 [`implementation.py`](../../flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/implementation.py) 的 `IMPLEMENTATION` | `TileLangImplementation`，填 `kernel_id`、`target_soc`、`Support`、`source=PythonKernel(language="tilelang")`、`runner_factory` |
| 接口注册 | 同目录 [`runner.py`](../../flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/runner.py) | 必需：拒绝 JIT 被禁的场景、给出缺依赖时的明确报错、从设备属性取 vector core 数，并按全部特化参数缓存已编译 kernel |
| 接口注册 | 逻辑 op 的 [`operator.py`](../../flashinfer/operators/models/deepseek_v4_1/engram_gate_fwd/operator.py) | 新语义才新增：`schema`、`output_names`、`tensor_shapes`、`infer` |
| 测试脚本 | 逻辑 op 目录的 [`cases.py`](../../flashinfer/operators/models/deepseek_v4_1/engram_gate_fwd/cases.py) | 必需，与 Ascend C 同一份协议 |
| 测试脚本 | [`tests/operators/models/deepseek_v4_1/test_engram_gate_fwd.py`](../../tests/operators/models/deepseek_v4_1/test_engram_gate_fwd.py) | 必需。不取 `aot_runtime`：该 fixture 会设 `FLASHINFER_NPU_JIT_DISABLE=1`，使调用时编译的后端不可用。用 `public_cases(OP, backend="tilelang")` 展开，并在调用上钉住 backend |
| 算子文档 | [`docs/operators/models/deepseek_v4_1/engram_gate_fwd.md`](../operators/models/deepseek_v4_1/engram_gate_fwd.md) | 必需：一算子一页 |
| 算子文档 | [`docs/operators/README.md`](../operators/README.md) 与 [`docs/backends/overview.md`](../backends/overview.md) | 索引与逐 `op × backend × dtype × SoC` 各加一行 |

发现方式同上，目录名 `tilelang` 即 `Backend.TILELANG` 的值。该后端依赖可选的 `tilelang`（`pyproject.toml` 的 `tilelang` extra，`tilelang.ascend` 方言随上游 wheel 提供），且 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。

声明上有两处与 Ascend C 不同，都来自框架构造签名的方式：缺席的可选张量在签名里 dtype 写作字面量 `"none"`，所以 `Support.dtypes` 要带上它；逐张量的 `physical_layouts` 对可选张量无法判定，改用 `contiguous=True` 配合 `infer` 里的布局校验。另外 `auxiliary_outputs` 是精确匹配而非可选集合，辅助输出随参数开关的算子要为每种取值各写一个 `CapabilityCase`。

## 公共定义

带 schema 的定义由框架生成公开函数、Torch functional/out、PrivateUse1 和 FakeTensor 接线。`infer(arguments, layouts)` 只读取元数据，返回 Invocation 的逻辑输入、OutputSpec、属性和 InferenceSpec；FakeTensor 时 layouts 为 None。

`validate_values` 在成功选型后执行必要的值检查。infer 不探测设备或编译器、不 dispatch、不分配真实输出、不启动 kernel。量化 scale/zero-point、融合顺序、辅助输出与 mask 语义必须明确，不从 dtype 名字推断。

常规新增目录不逐项修改 `__init__.py`、领域汇总、Torch 注册器或 selftest 清单。新领域需要把其领域出口接到通用 `install_exports`，已有富接口继续保持原签名与生命周期。

## 实现声明

| 类型 | 作者提供 | 框架派生 |
| --- | --- | --- |
| Support / DimRange | 真实 SoC、dtype、布局、具名维度、组合限制 | CapabilitySpec、维度轴映射与准入 |
| CANNImplementation | operator、support、runner | backend、ID 默认值、Descriptor |
| TritonImplementation / PythonKernel | operator、support、源码、runner 或工厂 | 源摘要、JIT 身份和 Descriptor |
| AscendCImplementation | operator、support、binding、build、必要工厂与 workspace 上界 | 原生 Descriptor、recipe、源闭包与延迟 runner |
| NativeBinding | Tensor/属性有序 ABI、可选性、完整合法 dtype 组合、存储解释 | 标准 Tensor 适配和契约校验 |
| BuildConfig | device/host 源码、OpDef、tiling、可选依赖与编译规则 | 目录默认值、构建摘要和 CMake 接入 |

`runner=` 和 `runner_factory=` 只能选一个。普通 Python 工厂接收 Descriptor；Ascend C 工厂接收已验证模块、spec 和 recipe。作者不填写 digest、冻结指纹或安装产物路径。

Ascend C 构建在 OpDef codegen 后强制校验 NativeBinding 与对应 ACLNN 头的参数名、顺序和类型，生成并编译该算子的类型化适配文件。新增算子只需维护真实 OpDef 和 NativeBinding；不维护生成适配源码或身份 JSON。失配必须修复声明或 OpDef，不能绕过生成步骤。

带 schema 的直接算子自动生成 `domain="operator"` 能力绑定；它不代替 AttentionPlan 的 profile/POD 协议。图能力默认保持 `NOT_CAPTURABLE`，只有完成匹配设备的捕获/重放证据后才修改声明。

## 设备 kernel 入口

作者在设备源码中直接定义具名的 `__global__ __aicore__` 函数，并在 `BuildConfig.device_entry` 中填写同一名称；默认值为 `fi_<算子名>`。构建强制核对它与 OpDef codegen 的 `opInterface.value` 一致，再由编译器检查真实定义。框架不使用 `FI_DEVICE_ENTRY` 重命名当前算子的源码入口。

matmul 用的就是默认值：`csrc/kernels/gemm/matmul/op_kernel/native.cpp` 里定义 `fi_matmul`，`BuildConfig` 写 `device_entry="fi_matmul"`。其他实现的实际取值，用 `python -m flashinfer list-kernels --all` 选出 kernel 后读对应 `implementation.py` 的 `BuildConfig`。

自定义名称需同步源码、`device_entry` 和 OpDef 的接口配置；失配终止构建。B/C 等多目标可以共享同一个源码入口，分别编译为各自的产物。源码入口、路由 `kernel_id`、ACLNN `host_entry` 各有用途；最终设备 ELF 符号由 CANN 按 OpType、摘要和 tiling key 生成，不等于源码函数名。

## 多目标与 CMake

ABI 和支持规则相同的多目标原生实现使用 `AscendCImplementation.for_targets(...)`，以规范 SoC 名声明真实目标：Ascend910B、Ascend910C、Ascend950。A2/A3 的共同目标集合使用 `flashinfer.runtime.targets.ARCH22_SOCS`；`default_target="Ascend910B"` 可保留既有 B recipe 文件名。每个目标拥有独立 Descriptor/recipe/spec/产物，runner 不按 arch22/arch35 分支；原生 ABI 或语义不同则分别声明适配。

设备入口按 `__CCE_AICORE__` 选择已有架构实现，没有分支的架构明确编译失败。A2/A3 目录同为 arch22 不能证明两种产品均已接入；OpDef、tiler 和能力声明都要对应实际产品。A2、A3、A5 各自出包，每个 wheel 只收集本芯片已声明的变体；OpDef 使用框架传入的 `FI_COMPUTE_UNIT`，不硬编码 ascend910b。A3 设备名 Ascend910_93xx 归一为 Ascend910C，编译单元为 ascend910_93，仍与 B 严格区分。

算子 CMake 在 BuildConfig 中显式启用。可提供以下 hook：

```cmake
function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
endfunction()

function(flashinfer_configure_kernel target)
  flashinfer_kernel_compile_options(${target} -O2 --cce-auto-sync=on)
endfunction()
```

host hook 接收 CMake target，kernel hook 接收逻辑 handle。使用框架 helper 追加选项；重复直接调用 CANN setter 可能覆盖已有选项。CMake、其本地输入、头和适配源码均进入闭包。

## 生成与验收

1. 定义数学语义、支持域、输出、原生 ABI 和独立 golden。
2. 写公共定义、后端声明、runner、计算实现和必要 CMake。
3. 静态生成、检查、冻结并构建；审阅生成结果，不手改 JSON。
4. 检查拒绝路径、显式/自动路由、out/FakeTensor 和依赖错误。
5. 在目标设备执行数值、非默认流、队列、AOT/缓存与安装验证。

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check
python -B -m flashinfer.operators build --kernel-id ascendc/gemm/matmul/native/op_package/Ascend950 --output-dir build/matmul-aot
```

该 build 会冻结完整原生目录再只编译所选项，外部依赖要求见 [编译与交付](../ascendc_aot.md)。kernel ID 取自 `python -m flashinfer list-kernels --all`；matmul 的 Ascend C 实现只声明 Ascend950，其他算子按各自声明的 SoC 替换。


通用测试用这些审核记录精确核对注册表、分 SoC 的 wheel 内容和 selftest 执行范围。运行 `python -m flashinfer list-kernels --all` 可查看当前环境的实际登记。

通用 AOT 验收按原生声明的物理 SoC 自动收集 cases，复用 out 身份、非默认 stream、队列、缺包/损坏包等场景；新增语义仍要补专门正反例。验收定义不等于真机通过，具体规则见 [测试规范](testing.md)。

## 可直接阅读的实现

| 范本 | 公共定义 | 后端和源码 |
| --- | --- | --- |
| 三后端 Matmul | [operator/cases](../../flashinfer/operators/gemm/matmul/) | [CANN](../../flashinfer/cann/gemm/matmul/)、[Ascend C](../../flashinfer/ascendc/gemm/matmul/)、[Triton](../../flashinfer/triton/gemm/matmul/)、[原生源码](../../csrc/kernels/gemm/matmul/) |

一份逻辑定义带三套后端声明：三者共享同一公共 schema、输出语义和 `out=`/`backend=`/`kernel_id=` 入口，各自只写本后端的 Support、runner 和计算实现。归模型所有的算子在此之上多一级 `models/<model>/`，参考实现见 [新增按模型划分的算子](adding-a-model-operator.md#参考实现)。

公共协议代码：[definition](../../flashinfer/operators/definition.py)、[作者类型](../../flashinfer/operators/author_api.py)、[原生类型](../../flashinfer/ascendc/definition.py)、[生成](../../flashinfer/operators/authoring.py)、[执行编排](../../flashinfer/operators/runtime.py)。
