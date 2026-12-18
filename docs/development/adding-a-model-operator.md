# 新增按模型划分的算子

本仓的算子有两种分类方式。本页面向算子开发者，说明按模型划分的那一种：归属判定、目录布局、交付件清单，以及新增一个模型从定义到可调用的完整流程。

通用族算子见 [接入算子与新增后端](adding-an-operator.md)。两页在公共定义写法、实现声明、设备 kernel 入口、多目标与 CMake、生成与验收规则上完全一致，本页只描述差异部分。

## 两种分类

| | 通用族分类 | 按模型分类 |
| --- | --- | --- |
| 依据 | 沿用原生 FlashInfer 的族划分：attention、gemm、fused_moe、norm、activation、rope、sampling、page、cascade、decode | 归属于某一个模型 |
| 目录 | `<族>/<算子>/` | `models/<model>/<算子>/` |
| `OperatorDefinition` | `domain="<族>"`，不填 `model` | `domain="<model>"` 且 `model="<model>"` |
| `op` | `<族>.<算子>` | `<model>.<算子>` |
| 公共接口 | `flashinfer.<算子>` 与 `flashinfer.<族>.<算子>`，指向同一对象 | 仅 `flashinfer.<model>.<算子>`，**不注册到 `flashinfer` 顶层** |
| kernel ID | `<backend>/<族>/<算子>/…` | `<backend>/<model>/<算子>/…` |
| 算子页 | `docs/operators/<族>/<算子>.md` | `docs/operators/models/<model>/<算子>.md` |
| 测试脚本 | `tests/operators/test_<算子>.py` | `tests/operators/models/<model>/test_<算子>.py` |
| 参考实现 | `gemm.matmul` | `deepseek.sparse_flash_attention` |

两种分类并存，目录层级即区分依据，框架不维护任何名单。

### 归属判定

判定依据是算子的语义归属，而非当前调用方。

- 该算子在其他模型下语义不变、可直接复用，归通用族。DeepSeek 推理链路中使用的稠密矩阵乘仍然是 `gemm.matmul`，不因调用方而改变归属。
- 该算子的 schema、mask 语义、量化约定或 KV 布局依附于某一模型的结构，脱离该模型即不再成立，归按模型分类。

归属不明确时按通用族处理：通用族算子可在后续被其他模型复用，而模型算子的公共接口自声明起即固定在 `flashinfer.<model>` 之下。

### 公共接口的命名空间约束

两个模型可以各自提供一份同名算子，例如 `flashinfer.deepseek.sparse_flash_attention` 与 `flashinfer.kimi.sparse_flash_attention`，顶层命名空间无法同时容纳两者。因此 `install_exports` 在装配顶层时跳过归模型所有的记录，`flashinfer.sparse_flash_attention` 不存在。通用族算子的装配规则不变，仍同时注册到顶层与所属族模块。

## 参考实现

下文以 `deepseek.sparse_flash_attention` 为例说明目录布局。跨模型对照可参考 [`longcat.dsa_sparse_prolog`](../operators/models/longcat/dsa_sparse_prolog.md)。

```text
flashinfer/operators/models/__init__.py                              # 一行 docstring
flashinfer/operators/models/deepseek/__init__.py                     # 一行 docstring
flashinfer/operators/models/deepseek/sparse_flash_attention/
    operator.py                                                      # OperatorDefinition
    cases.py                                                         # golden / sample / 参数矩阵 / 容差
flashinfer/ascendc/models/__init__.py
flashinfer/ascendc/models/deepseek/__init__.py
flashinfer/ascendc/models/deepseek/sparse_flash_attention/
    implementation.py                                                # Support / BuildConfig / NativeBinding
    runner.py                                                        # 准入与原生适配
csrc/kernels/models/deepseek/sparse_flash_attention/
    op_kernel/sparse_flash_attention.cpp                             # 具名设备入口
    op_kernel/arch22/                                                # 实际提供的架构分支
    op_host/                                                         # OpDef、推形、tiling
    CMakeLists.txt
tests/operators/models/deepseek/test_sparse_flash_attention.py
docs/operators/models/deepseek/sparse_flash_attention.md
```

对应链接：[公共定义与样例](../../flashinfer/operators/models/deepseek/sparse_flash_attention/)、[Ascend C 声明与 runner](../../flashinfer/ascendc/models/deepseek/sparse_flash_attention/)、[设备源码](../../csrc/kernels/models/deepseek/sparse_flash_attention/)、[测试脚本](../../tests/operators/models/deepseek/test_sparse_flash_attention.py)、[算子页](../operators/models/deepseek/sparse_flash_attention.md)。

## 公共定义中的模型字段

```python
OPERATOR = OperatorDefinition(
    name="sparse_flash_attention",
    domain="deepseek",
    model="deepseek",
    op="deepseek.sparse_flash_attention",
    schema="(Tensor query, Tensor key, Tensor value, ...) -> (Tensor, Tensor, Tensor)",
    output_names=("attention_out", "softmax_max", "softmax_sum"),
    infer=infer,
)
```

`model` 与 `domain` 取值不一致时 `__post_init__` 直接抛错：模型即 domain，不另行引入命名空间维度，`op` 相应读作 `<model>.<算子>`。目录中的模型名与 `model` 不符时，同样在发现阶段被拒绝。

其余字段（`schema`、`output_names`、`infer`、`validate_values`、`tensor_shapes`、`description`）的写法与通用族算子完全一致，见 [接入算子](adding-an-operator.md#公共定义)。

## 交付件清单

模板中的 `<model>`、`<op>` 替换为实际名称。标注"一次"的文件在该模型的第一个算子落地时建立，之后不再变更。

### 公共层（必需）

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| 包标记（一次） | `flashinfer/operators/models/__init__.py` | 仅一行 docstring，写法与通用族的 `flashinfer/operators/<族>/__init__.py` 相同。首个模型落地时建立 |
| 包标记（每模型一次） | `flashinfer/operators/models/<model>/__init__.py` | 同上，一行 docstring |
| 逻辑定义 | `flashinfer/operators/models/<model>/<op>/operator.py` 的 `OPERATOR` | 上一节的模型字段，以及公共 schema、输出名、元数据 infer 与必要的值校验 |
| 数值样例 | 同目录 `cases.py` | 必需：`golden`（独立 CPU 参考）、`sample`、`CASE_PARAMETERS`、`TOLERANCES`。数值验收的全部输入与容差均取自此处 |

算子叶子目录的 `__init__.py` 非必需：发现按目录进行，不依赖导入路径。仓内两种形式均有，DeepSeek SFA 的叶子目录未放置。`models/` 与 `models/<model>/` 两级建议放置，与通用族的 `flashinfer/operators/<族>/__init__.py` 保持一致。

### Ascend C 后端

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| 包标记（各一次） | `flashinfer/ascendc/models/__init__.py`、`flashinfer/ascendc/models/<model>/__init__.py` | 各一行 docstring |
| 实现声明 | `flashinfer/ascendc/models/<model>/<op>/implementation.py` | `AscendCImplementation`，多 SoC 使用 `for_targets(...)`；填写 `Support`、`BuildConfig`、`NativeBinding` 与 `workspace_bound`。设备源码目录与逻辑目录同名时无需填写 `source_dir=`，框架按 `models/<model>/<op>` 推导；仅当 `csrc` 下使用其他名称时才显式指定 |
| runner | 同目录 `runner.py` | 需要准入判断、常量或参数改写时提供；仅标准 Tensor 适配时可省略，框架使用默认 runner |
| 设备源码 | `csrc/kernels/models/<model>/<op>/op_kernel/` | 具名 `__global__ __aicore__` 入口，按 `__CCE_AICORE__` 选择 `arch22/`、`arch35/` 或 `common/` 下的实现头 |
| host | 同算子 `op_host/` | OpDef、推形、host tiling/workspace；共享布局按需放入 `include/` |
| CMake | 同算子 `CMakeLists.txt` | 可选，仅在 `BuildConfig` 显式启用时生效 |

`BuildConfig`、`NativeBinding`、`device_entry` 与多目标 `for_targets(...)` 的填写方式与通用族算子无差异，见 [接入算子](adding-an-operator.md#实现声明)。

### 其他后端

cann、triton、catlass_dsl 位于同一层级：`flashinfer/<backend>/models/<model>/<op>/`，文件组成与各后端在通用族下的同类实现相同（`implementation.py` 加所需的 `runner.py`，Triton 与 catlass_dsl 另有 `kernels.py`），同样建议补齐 `models/` 与 `models/<model>/` 两级 `__init__.py`。

发现逻辑对所有后端一致：`discover_implementations` 逐 `Backend` 扫描 `flashinfer/<backend>/` 下的通用族目录与 `models/` 目录，不存在按后端区分的分支。因此一个模型算子可以同时拥有多个后端实现，各自的 kernel ID 以自身后端为前缀（`ascendc/<model>/<op>/…`、`catlass_dsl/<model>/<op>/…`），公共接口仍然只有 `flashinfer.<model>.<op>` 一个入口，不随后端数量变化。

登记同样不需要额外步骤。全局 registry 在首次访问时由 catalog 直接装配：`registry._builtin_descriptors()` 取 catalog 中除 Ascend C 以外的全部实现，`ascendc_descriptors()` 取 Ascend C 实现，两处都不按 domain 或目录过滤。模型算子的实现因此与通用族实现一同进入 registry，在 `python -m flashinfer list-kernels --all` 中同列，并按所属后端归入各自的实现栈，由调度在运行期按 `Support` 与 SoC 选择，与通用族算子的多后端共存方式相同。

DeepSeek SFA 目前仅声明了 Ascend C 一种实现，因此 cann、triton、catlass_dsl 三棵树下尚无 `models/` 目录。首个使用该后端的模型自行建立即可，框架按目录发现，无需修改注册表。

### 测试

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| 精度脚本 | `tests/operators/models/<model>/test_<op>.py` | 与通用族脚本逐字相同，仅 `OP = "<model>.<op>"` 不同。`conftest` 按 `operator.model` 解析为 `flashinfer.<model>.<op>`，即调用方实际使用的入口 |

目录不需要 `__init__.py`。硬件门控由实现声明带入，脚本中不重复声明。

### 文档

| 交付件 | 文件 | 说明 |
| --- | --- | --- |
| 算子页 | `docs/operators/models/<model>/<op>.md` | 一算子一页，章节与通用族算子页一致：产品支持情况、功能说明、函数原型、参数说明、输出说明、实现、数值验证。函数原型写 `flashinfer.<model>.<op>` |
| 索引 | [`docs/operators/README.md`](../operators/README.md) 的`模型`一节 | 新模型增加一个 `### <Model>` 小节，每个算子一行：算子、SoC、一句话用途 |
| 后端矩阵 | [`docs/backends/overview.md`](../backends/overview.md) | 逐 `op × backend × dtype × SoC` 一行，写明支持域与测试入口；多 SoC 分行列出 |

## 框架派生项

下列事实由框架推导，作者无需声明：

| 事实 | 取值 | 由谁给出 |
| --- | --- | --- |
| kernel ID（Ascend C） | `ascendc/<model>/<op>/native/<soc>`，`for_targets` 派生形式 | `models` 是文件系统层级，**不进入身份**；ID 中为 `<model>/<op>` |
| kernel ID（cann / triton / catlass_dsl / reference） | `<backend>/<model>/<op>/<name>`，`name` 不填时为 `default` | `PythonImplementation` 以 `operator.domain` 拼接，模型即 domain。两类后端显式填写 `kernel_id=` 时均以声明为准 |
| 设备源码目录 | `csrc/kernels/models/<model>/<op>` | `OperatorDefinition.relative_directory` |
| 公共接口 | `flashinfer.<model>.<op>` | [`flashinfer/models.py`](../../flashinfer/models.py) 按 catalog 构建模块并写入 `sys.modules` |
| 顶层命名空间 | 不注册 | `install_exports` 跳过归模型所有的记录 |
| 打包 | 自动纳入 | `packages.find` 的隐式命名空间，新目录随 wheel 发布 |

仓内不存在 `flashinfer/deepseek/` 目录，也无需为每个模型维护手写模块：`flashinfer.<model>` 在导入 `flashinfer` 时按 catalog 生成。

## 新增模型的完整流程

框架代码中不出现任何模型名，目录层级即声明。以下以新增模型 kimi、算子 `fused_attention` 为例，全程不修改框架文件：

1. **建立公共层**：建立 `flashinfer/operators/models/kimi/__init__.py` 与 `flashinfer/operators/models/kimi/<op>/`，编写 `operator.py`（`domain="kimi"`、`model="kimi"`、`op="kimi.<op>"`）与 `cases.py`。
2. **建立后端层**：为每个需要支持的后端建立 `flashinfer/<backend>/models/kimi/<op>/`（含两级 `__init__.py`），编写 `implementation.py` 及所需的 `runner.py`、`kernels.py`。
3. **建立设备源码**：Ascend C 实现另建 `csrc/kernels/models/kimi/<op>/`，放置 `op_kernel/`、`op_host/` 与可选的 CMake。
4. **建立测试**：`tests/operators/models/kimi/test_<op>.py`。
5. **编写文档**：`docs/operators/models/kimi/<op>.md`，并在算子索引与后端矩阵各增加一行。
6. **生成与验收**：以目标 `Ascend910B` 为例

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check
python -B -m flashinfer.operators build \
  --kernel-id ascendc/kimi/fused_attention/native/Ascend910B \
  --output-dir build/kimi-aot
python -B tools/run_regression.py tests/operators/models/kimi/test_fused_attention.py
```

完成后公共接口即可用：

```python
import flashinfer

out = flashinfer.kimi.fused_attention(...)
# 等价写法：from flashinfer.kimi import fused_attention
```

`flashinfer/models.py`、`flashinfer/__init__.py`、各级注册表与 `pyproject.toml` 均无需改动。该结论由 [`tests/test_model_namespace.py`](../../tests/test_model_namespace.py) 的 `test_a_new_model_is_directories_only` 约束：该用例在临时目录中构造一个 kimi 算子及四个后端实现，调用真实的 `discover` / `discover_implementations`，不触及仓内文件。

## 与通用族算子一致的部分

后端路由与选择规则、`Support` 能力匹配与拒绝语义、`out=` / `backend=` / `kernel_id=` 三个仅关键字参数、AOT 冻结与构建、wheel 收集、selftest、精度验收入口，模型算子与通用族算子使用同一套机制，不存在分支。`python -m flashinfer list-kernels --all` 中两者并列。

## 结构约束与测试

[`tests/test_model_namespace.py`](../../tests/test_model_namespace.py) 是本仓唯一检查结构而非数值的脚本，不依赖 NPU 与 Torch，共七条用例：

| 用例 | 约束的事实 |
| --- | --- |
| `test_the_catalog_carries_the_model_and_derives_its_module` | catalog 携带 `model` 字段并据此推导模块路径 |
| `test_every_tree_carries_the_operator_under_the_model_directory` | 三棵树在同一相对路径下携带该算子，kernel ID 形如 `<backend>/<model>/<op>` |
| `test_the_model_level_does_not_shrink_the_pinned_source_set` | `models/` 这一级不缩小 digest 覆盖的源码集合，树根共享模块与通用族算子同样被纳入 |
| `test_a_model_operator_is_not_reachable_from_the_flat_namespace` | 不在 `flashinfer` 顶层，仅在 `flashinfer.<model>` 下 |
| `test_a_new_model_is_directories_only` | 新增模型仅需建立目录，且同一算子可同时拥有四个后端的实现 |
| `test_a_model_name_that_disagrees_with_its_directory_is_rejected` | 目录名与 `model` 不符时被拒绝 |
| `test_a_declaration_directly_under_models_is_rejected` | 声明直接落在 `models/` 下时被拒绝，必须是 `models/<model>/<op>/` |

本脚本不需要设备，可直接执行：

```bash
python -B -m pytest tests/test_model_namespace.py
```

相关页：[接入算子与新增后端](adding-an-operator.md)、[架构与分层](../concepts/architecture.md)、[算子索引](../operators/README.md)、[测试规范](testing.md)。
