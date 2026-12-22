# 开始使用

面向终端用户和集成者：本页说明如何安装本仓产物、确认导入位置，并在已声明的设备范围内调用算子。

## 运行环境

包声明 Python `>=3.10`，该下限来自 Torch 而非本项目源码。NPU 调用需要匹配的 Torch、TorchNPU 和 CANN；Triton 实现还需要匹配的 Triton Ascend 工具链。

## 依赖版本

下表是本仓当前已验证过的一组版本组合，取自 A5（Ascend950）开发环境。仓库不再提供环境定义文件，依赖由使用方按下表自行安装。其他产品或其他版本组合没有在本仓验证过，表中版本也不扩大任何算子的声明支持域。

| 依赖 | 版本 | 用途 |
| --- | --- | --- |
| Python | `>=3.10` | 解释器；下限由 Torch 的 `Requires-Python` 决定，非本项目源码限制 |
| torch | `2.10.0+cpu` | 张量与 dispatcher 基座 |
| torch-npu | `2.10.0.post7` | NPU 后端与 ACLNN 桥所依赖的 Torch 扩展 |
| triton-ascend | `3.6.0` | Triton 实现的编译与运行 |
| numpy | `1.26.4` | 参考计算与测试数据 |
| setuptools | `>=61,<81` | 构建后端，下限与 `pyproject.toml` 的 `build-system` 一致 |
| wheel | 不限 | 构建后端 |
| ninja | 不限 | Ascend C 构建 |
| pytest | `>=8.3.2,<9` | 算子数值验收 |
| pyyaml | 不限 | 构建与元数据处理 |
| ascend-catlass | `2.3.0` | 可选，`catlass_dsl` 后端；由 `pip install .[catlass-dsl]` 带入 |
| tilelang | `0.1.16` | 可选，`tilelang` 后端；由 `pip install .[tilelang]` 带入 |

Torch 与 torch-npu 分别来自 `https://download.pytorch.org/whl/cpu` 和 `https://mirrors.huaweicloud.com/ascend/repos/pypi`。CANN 本体与 `set_env.sh` 不由 pip 安装；`set_env.sh` 暴露的 Python 工具另需 `pandas>=2.2,<2.3`、`matplotlib`、`loguru`、`pydantic`、`plotly`、`absl-py`、`msguard` 和 `opentelemetry-exporter-otlp-proto-grpc`/`-http` `1.33.1`，它们是 CANN 工具的依赖而非本仓运行时依赖。

### 升级可选依赖

两个可选依赖都用 `==` 固定。换版本时以下位置需要保持一致：

1. `pyproject.toml` 中对应 extra 的版本
2. 本页的版本表
3. 运行期缺包报错：`flashinfer/tilelang/models/deepseek_v4_1/engram_gate_fwd/runner.py` 含版本号，`flashinfer/catlass_dsl/attention/single_prefill_catlass/runner.py` 含包名
4. 包名发生变化时，还包括 `README.md`、[支持矩阵](backends/overview.md) 与[新增算子](development/adding-an-operator.md)中引用该包的位置

几点约束：

- CATLASS 的 Python 实现自 2.3.0 起由 `ascend-catlass` 提供，`ascend-catlass-dsl` 退化为同版本的兼容壳。两者都提供 `catlass` 导入名，**换版本前须先 `pip uninstall -y ascend-catlass ascend-catlass-dsl`**，否则残留包会接管导入，报错出现在 catlass 内部而非版本层面。
- `3rdparty/catlass` 的 C++ 版本由 `flashinfer/jit/recipe.py` 的 `CATLASS_REVISION` 单独固定，与 Python 包 `ascend-catlass` 相互独立（当前同为 v2.3.0）。submodule 指针与 `CATLASS_REVISION` 必须同时修改，否则报 `dependency catlass revision mismatch`；修改后须重跑 `python -B -m flashinfer.aot --freeze --all`，否则 `load_contract` 校验摘要不一致。
- `tilelang` 的编译缓存按版本分目录（`~/.tilelang/cache/<版本>/`），升级后不会命中旧版本产物，无需手工清理。

`tilelang` 与 `catlass_dsl` 均在调用时编译，依赖版本直接决定生成代码能否编译通过，**升级后须在目标 SoC 真机上重跑该后端的数值验收**；流水线不执行 pytest。验收入口为 `tests/operators/models/deepseek_v4_1/test_engram_gate_fwd.py`（tilelang）、`tests/operators/test_single_prefill_catlass_dsl.py` 与 `tests/operators/models/deepseek_v4_1/test_compressor.py`（catlass_dsl）。

先加载本机 CANN 环境，再使用装有依赖的解释器：

```bash
python -B -c 'import torch,torch_npu;print(torch.npu.is_available(),torch.npu.device_count())'
```

设备不可见时先修复环境。不要把无设备导致的 skip 当作验收通过。当前各算子的目标 SoC、dtype 和布局见 [支持矩阵](backends/overview.md)。

## 安装与导入

使用与芯片、主机平台和运行栈匹配的 wheel；A2 选择 `flashinfer_ascend_a2`，A3 选择 `flashinfer_ascend_a3`，A5 选择 `flashinfer_ascend_a5`。导入名均为 `flashinfer`，同一环境只安装一种；pip 不自动探测 NPU。以下示例对应 A2/aarch64：

```bash
python -m pip install --force-reinstall ./flashinfer_ascend_a2-*-py3-none-manylinux_*_aarch64.whl
python -B -c 'import flashinfer;print(flashinfer.__file__)'
python -B -m flashinfer --help
python -B -m flashinfer show-config
```

验证 wheel 时从源码目录外运行，并确认 `flashinfer.__file__` 位于目标虚拟环境。已有 editable 安装可能抢先解析源码；使用干净环境，不以 `--system-site-packages` 共享环境。需要复用依赖路径时在安装 wheel 后配置纯路径文件，再次核对导入位置。

## 一个 Tensor 调用

`mm_bf16` 的 CANN 声明覆盖 Ascend910B/Ascend910C/Ascend950；实际 dtype/布局仍须符合该接口约定：

```python
import torch
import torch_npu
import flashinfer

a = torch.ones((16, 16), dtype=torch.bfloat16, device="npu")
b = torch.ones((16, 16), dtype=torch.bfloat16, device="npu")
y = flashinfer.mm_bf16(a, b, backend="cann")
print(y.shape, y.dtype)
```

普通 `matmul` 的三个内建实现当前都限定 Ascend950 和其 BF16 支持域；不要从 `torch.mm` 在其他产品可用，推断本仓 `gemm.matmul` 的登记范围也相同。细节见 [GEMM](operators/gemm.md)。

## 选择与诊断

`backend` 和 `kernel_id` 只用于声明这些参数的接口。部分上游兼容门面保留原签名，通过全局配置选择；普通 batch Attention 的 Tensor 路径固定 CANN。覆盖差异和拒绝原因见 [路由说明](concepts/backend-routing.md)。

```python
from flashinfer.runtime import get_global_registry

for item in get_global_registry().descriptors(op="gemm.matmul"):
    print(item.kernel_id, item.backend.value, item.compile_mode.value)
```

`python -m flashinfer list-kernels` 默认列出原生生产声明，加 `--all` 可查看全部后端。Reference 需要显式选择，不是执行失败时的自动 CPU 兜底。

## AOT 与装后检查

AOT-only 算子需要匹配的预编译包和原生桥。公共函数首次调用自动注册 Torch/ACLNN 接口，无需启用开关。源码模式不提供二进制；缺包、损坏或目标不匹配不能通过手改指纹绕过。

A5 上可对已安装的 Matmul 单项执行；其他算子按 `list-kernels` 给出的 ID 和本机芯片替换：

```bash
python -B -m flashinfer selftest --kernel-id ascendc/gemm/matmul/native/op_package/Ascend950
```

不指定 ID 时，安装包 selftest 从 wheel 元数据选择实际 SoC 的条目，并打印本机项数及随包总数。可用 `python -m flashinfer list-kernels` 查看包里的原生 kernel ID。其他 SoC 不计为 PASS，A3 真机数值未验证；各目标需分别验收，所选范围必须零失败、零跳过。编译与 PREBUILT 打包见 [交付说明](ascendc_aot.md)，完整验收规则见 [测试规范](development/testing.md)。
