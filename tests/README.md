# 测试目录说明

本页说明本目录的组织与运行方式。验收口径与发布规则见 [测试与支持声明](../docs/development/testing.md)。

## 测试范围

测试目标唯一：**算子数值正确性**。每个算子一个脚本，经公开 API 调用，与算子作者写在 `cases.py` 中的独立 CPU 参考按其容差逐输出比对。例外是 `test_model_namespace.py`（固定模型维度的目录结构与公共命名空间），以及 QLI 内置于 `test_quant_lightning_indexer.py` 的契约/API/非法参数与路由/图能力声明测试。

除上述例外外，AOT 打包、安装、缓存复用、图捕获实现与性能等验证面仍**无**自动化用例，各算子数值测试通过不构成这些验证面的证据；相关 QLI 独立脚本见下文“手动/慢速脚本”。

## 目录

| 路径 | 职责 |
| --- | --- |
| `conftest.py` | 按芯片筛选用例、选择设备、隔离路由缓存。导入期不引入 Torch 与 NPU，无设备环境亦可完成 collect |
| `operators/conftest.py` | 设备 fixture、本机芯片的 AOT 产物准备、共享比对逻辑 |
| `operators/test_<算子>.py` | 单个算子：全部已声明实现 × 各自的全部用例 |
| `operators/models/<model>/test_<算子>.py` | 同上，归模型所有的算子；经 `flashinfer.<model>.<算子>` 调用 |
| `test_model_namespace.py` | 本目录唯一不做数值比对的脚本：模型维度的目录结构与命名空间，含"新增模型无需改动框架"一项 |

`conftest.py` 决定**选中哪些用例**，`operators/conftest.py` 决定**如何执行**。

## 脚本结构

各脚本结构一致，仅 `OP` 不同：

```python
OP = "gemm.matmul"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)
```

两个辅助函数都在 `operators/conftest.py`：

- **`public_cases(OP)` 展开参数。** 从 `aot_params(OP)` 取该算子已声明的 Ascend C 实现（`aot_params` 按 `backend="ascendc"` 过滤，同一算子的 CANN、Triton、`catlass_dsl` 记录不在展开范围内），每个实现再与其自身用例集相乘。实现携带的 `requires_soc` 与 `real_compile` 标记随参数一并传递，因此脚本不声明任何硬件门控，新增实现无需改动脚本。
- **`check_public_case(...)` 执行比对。** 走公开默认路由而非指定 kernel id，该路径与调用方实际执行路径一致。逐输出比对；`atol == rtol == 0` 时额外要求 dtype 精确一致；带 schema 的公开调用还要求输出为 ND 存储。

## 用例与容差的位置

均位于 `flashinfer/operators/<domain>/<算子>/cases.py`，由算子作者维护；本目录不存放输入数据与参考实现。

必须提供：

| 名字 | 含义 |
| --- | --- |
| `CASE_PARAMETERS` | 配置字典的序列，一条一个用例 |
| `TOLERANCES` | `(atol, rtol)` 的序列，一个输出一条 |
| `sample(torch, torch_npu, **配置)` | 返回 `(args, options, expected)`。**单输出返回裸张量，多输出返回序列** |

可选钩子：

| 名字 | 用途 |
| --- | --- |
| `parameters_for(kernel_id)` | 实现仅支持部分输入时，收窄其用例集 |
| `tolerances(配置)` | 容差随用例变化 |
| `output_count(配置)` | 输出个数随用例变化 |
| `comparison_mask(输出序号, 参考)` | 只比对有效区域 |
| `verify_mutation(...)` | 原地改写、无返回值的算子，用它代替逐输出比对 |

## 怎么跑

```bash
python -B -m pytest -p no:cacheprovider -q tests
```

默认只执行本机芯片的实现，其余芯片的用例**deselect 而非 skip**——它们是未验证，不是通过；条数在终端摘要中输出。

| 开关 | 作用 |
| --- | --- |
| `--soc auto`（默认） | 本机芯片 |
| `--soc A2` / `A3` / `A5` | 指定 Ascend910B / Ascend910C / Ascend950；与本机不符时直接报错，不做降级执行 |
| `--soc all` | 不按芯片过滤 |
| `--collect-only --soc A5` | 在任意机器上查看指定芯片将选中哪些用例 |

| 环境变量 | 作用 |
| --- | --- |
| `FLASHINFER_TEST_NPU_DEVICE` | 指定设备序号 |
| `FLASHINFER_OPERATOR_TEST_RELEASE` | 指向已有 AOT 产物，跳过首次构建 |
| `FLASHINFER_OPERATOR_TEST_ADAPTER` | 指向已有 ACLNN 桥 |
| `FLASHINFER_AOT_CACHE_DIR` | 复用编译缓存 |

首次运行会为本机芯片构建全部生产 AOT 包，耗时取决于算子数量。带日志与 JUnit 的回归入口为 `python -B tools/run_regression.py`。

### 手动/慢速脚本

以下 QLI 独立脚本不会被 pytest 自动收集，保留为需 Ascend 950 的手动/慢速验证，不与默认 100 条主数值验收混跑。需先激活算子环境并设置 `PYTHONPATH=.`：

- `tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_edges_npu.py`
- `tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_plan_npu.py`

DeepInfer parity 与 benchmark 脚本同样为手动范围，且另需可选依赖 `deep_gemm` / `deep_select`（可通过 `QLI_DEEPGEMM_PATH` / `QLI_DEEPSELECT_PATH` 指定）：

- `tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_deepinfer_parity_npu.py`
- `tests/operators/models/deepseek_v4_1/bench_quant_lightning_indexer.py`

QLI 的默认主数值验收为 100 条；设置 `FLASHINFER_QLI_FULL_CASES=1` 可运行保留的 300 条广义形状回归，契约/API 测试随主测试文件一起执行，详见 [QLI README](../flashinfer/catlass_dsl/models/deepseek_v4_1/quant_lightning_indexer/README.md)。

### 复用已有产物

仅验证单个算子、不构建本机全量产物时，可按 kernel ID 单独编译一份产物，再用上表中的变量指向它。以 A5 的 `matmul` 为例：

```bash
python -B -m flashinfer.operators build \
  --kernel-id "ascendc/gemm/matmul/native/op_package/Ascend950" \
  --cache-dir build/aot-cache --output-dir build/matmul-aot
FLASHINFER_OPERATOR_TEST_RELEASE="$PWD/build/matmul-aot" \
FLASHINFER_OPERATOR_TEST_ADAPTER="$PWD/build/aclnn" \
python -B tools/run_regression.py tests/operators/test_matmul.py
```

产物与桥已存在时只需执行后半段。多个算子可共用一个产物目录与同一个桥：`build` 每增加一个算子即增加一行 `--kernel-id`，测试侧一并列出对应脚本。ID 与各自声明的 SoC 由 `python -m flashinfer list-kernels --all` 获取；跨芯片的 ID 不能混入同一次构建。

`-k` 为子串匹配：`-k matmul` 会一并选中 `grouped_matmul_k_dim` 等名称，而它们不在该产物目录中，按脚本路径指定更准确。归模型所有的算子脚本位于 `tests/operators/models/<model>/`，用法相同，例如 `tests/operators/models/deepseek_v4_1/test_mega_gate.py`。

两处缓存路径含义不同：`--cache-dir` 是 `build` 命令自身的编译缓存，上表中的 `FLASHINFER_AOT_CACHE_DIR` 用于 pytest fixture 构建产物。构建命令本身见 [编译与交付](../docs/ascendc_aot.md)。

## 改过算子声明或 cases.py 之后

必须重新生成并重冻，否则运行测试将报 `SourceRef digest mismatch`：

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.aot --freeze --all
```

`cases.py` 在冻结的源摘要范围内，修改它等同于修改算子。`build/` 不入库，冻结产物属于各台机器本地，更换机器需重新执行。
