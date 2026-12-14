# 测试目录说明

本页讲这个目录怎么组织、怎么跑。验收口径和发布规则见 [测试与支持声明](../docs/development/testing.md)。

## 测什么，不测什么

只测一件事：**算子数值正确性**。一个算子一个脚本，走公开 API 调用，和作者写在 `cases.py` 里的独立 CPU 参考按作者容差逐输出比对。唯一的例外是 `test_model_namespace.py`，它钉住模型维度的目录结构和公共命名空间。

API/元数据校验、路由选择、编译与缓存、AOT 打包、安装、图捕获、性能都**没有**自动化用例。测试全绿不代表这些面有证据。

## 目录

| 路径 | 职责 |
| --- | --- |
| `conftest.py` | 按芯片挑用例、选设备、隔离路由缓存。导入时不碰 Torch 和 NPU，所以没有卡也能 collect |
| `operators/conftest.py` | 设备 fixture、本机芯片的 AOT 产物准备、共享比对逻辑 |
| `operators/test_<算子>.py` | 一个算子：全部已声明实现 × 各自的全部用例 |
| `operators/models/<model>/test_<算子>.py` | 同上，归模型所有的算子；走 `flashinfer.<model>.<算子>` |
| `test_model_namespace.py` | 这里唯一不测数值的脚本：模型维度的目录结构与命名空间，含"新增一个模型不用改框架"这条 |

`conftest.py` 决定**哪些用例跑**，`operators/conftest.py` 决定**怎么跑**。

## 一个脚本长什么样

各脚本形状完全一致，只有 `OP` 不同：

```python
OP = "gemm.matmul"


@pytest.mark.parametrize("configuration", public_cases(OP))
def test_numerical_acceptance(npu_runtime, aot_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration)
```

两个辅助函数都在 `operators/conftest.py`：

- **`public_cases(OP)` 负责展开参数。** 从 `aot_params(OP)` 取该算子已声明的 Ascend C 实现（`aot_params` 按 `backend="ascendc"` 过滤，同 op 的 CANN/Triton/`catlass_dsl` 记录不展开），每个实现再乘以它自己的用例集。实现自带的 `requires_soc` / `real_compile` 标记随参数一起带下来——所以脚本里不写任何硬件门控，加实现不用改脚本。
- **`check_public_case(...)` 负责比对。** 调公开默认路由而不是钉死 kernel id，因为那才是调用方实际走的路径。逐输出比；`atol == rtol == 0` 时额外要求 dtype 精确一致；带 schema 的公开调用还要求输出是 ND 存储。

## 用例和容差写在哪

都在 `flashinfer/operators/<domain>/<算子>/cases.py`，由算子作者维护，测试目录里不放输入数据和参考实现。

必须提供：

| 名字 | 含义 |
| --- | --- |
| `CASE_PARAMETERS` | 配置字典的序列，一条一个用例 |
| `TOLERANCES` | `(atol, rtol)` 的序列，一个输出一条 |
| `sample(torch, torch_npu, **配置)` | 返回 `(args, options, expected)`。**单输出返回裸张量，多输出返回序列** |

可选钩子：

| 名字 | 用途 |
| --- | --- |
| `parameters_for(kernel_id)` | 某个实现只支持部分输入时，收窄它的用例集 |
| `tolerances(配置)` | 容差随用例变 |
| `output_count(配置)` | 输出个数随用例变 |
| `comparison_mask(输出序号, 参考)` | 只比对有效区域 |
| `verify_mutation(...)` | 原地改写、无返回值的算子，用它代替逐输出比对 |

## 怎么跑

```bash
python -B -m pytest -p no:cacheprovider -q tests
```

默认只跑本机芯片的实现，其余芯片的用例**deselect 而不是 skip**——它们是未验证，不是通过，条数在终端摘要里打出来。

| 开关 | 作用 |
| --- | --- |
| `--soc auto`（默认） | 本机芯片 |
| `--soc A2` / `A3` / `A5` | 指定 Ascend910B / Ascend910C / Ascend950；和本机不符直接报错，不会假跑 |
| `--soc all` | 不按芯片过滤 |
| `--collect-only --soc A5` | 在任意机器上查看另一块芯片会选中哪些用例 |

| 环境变量 | 作用 |
| --- | --- |
| `FLASHINFER_TEST_NPU_DEVICE` | 指定设备序号 |
| `FLASHINFER_OPERATOR_TEST_RELEASE` | 指向已有 AOT 产物，跳过首次构建 |
| `FLASHINFER_OPERATOR_TEST_ADAPTER` | 指向已有 ACLNN 桥 |
| `FLASHINFER_AOT_CACHE_DIR` | 复用编译缓存 |

首次运行会为本机芯片构建全部生产 AOT 包，耗时取决于算子数量。带日志和 JUnit 的回归入口是 `python -B tools/run_regression.py`。

### 用已有产物跑

不想为了一个算子构建整机全量时，按 kernel ID 单独编译一份产物，再用上面表里的变量指过去。以 A5 的 `matmul` 为例：

```bash
python -B -m flashinfer.operators build \
  --kernel-id "ascendc/gemm/matmul/native/op_package/Ascend950" \
  --cache-dir build/aot-cache --output-dir build/matmul-aot
FLASHINFER_OPERATOR_TEST_RELEASE="$PWD/build/matmul-aot" \
FLASHINFER_OPERATOR_TEST_ADAPTER="$PWD/build/aclnn" \
python -B tools/run_regression.py tests/operators/test_matmul.py
```

产物和桥已经有了就只跑后半段。多个算子可以共用一个产物目录和同一个桥：`build` 每多一个算子就多一行 `--kernel-id`，测试侧把对应脚本一起列上。ID 和各自声明的 SoC 从 `python -m flashinfer list-kernels --all` 取，跨芯片的 ID 不能混进同一次构建。

用 `-k` 过滤要留意它是子串匹配：`-k matmul` 会把 `grouped_matmul_k_dim` 这类名字一起选上，而它们不在这个产物目录里，按脚本路径列更准。归模型所有的算子脚本在 `tests/operators/models/<model>/` 下，用法相同，例如 `tests/operators/models/deepseek/test_sparse_flash_attention.py`。

两条缓存路径不是一回事：`--cache-dir` 是 `build` 命令自己的编译缓存，表里的 `FLASHINFER_AOT_CACHE_DIR` 是 pytest fixture 构建产物时用的。构建命令本身见 [编译与交付](../docs/ascendc_aot.md)。

## 改过算子声明或 cases.py 之后

必须重新生成并重冻，否则跑测试直接报 `SourceRef digest mismatch`：

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.aot --freeze --all
```

`cases.py` 在冻结的源摘要之内，改它等同于改算子。`build/` 不入库，所以冻结产物是每台机器各自的，换机器要重做一遍。

## 覆盖现状

本仓自己实现（ascendc）的算子全部有脚本。脚本能不能真的跑起来由本机芯片决定：`mla_prolog` 只声明 Ascend910C，`index_region_score`、`matmul`、`matmul_bias_silu` 只声明 Ascend950，在 Ascend910B 上这几个会被取消选择，其余都已验过精度。

没有 Ascend C 实现的接口因此没有脚本：透传的 CANN 厂商算子、走 Triton 的 `norm.gemma_fused_add_rmsnorm`，以及只有 reference 声明的 `attention.decode` 和 `attention.prefill`，它们的数值正确性在本仓**未验证**。同一个算子若同时有 Ascend C 与非 Ascend C 实现（`single_prefill_catlass` 有 `ascendc`、`triton`、`catlass_dsl` 三种），脚本只跑其中的 Ascend C 记录。
