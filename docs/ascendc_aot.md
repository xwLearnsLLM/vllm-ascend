# 编译、产物与交付

面向算子开发者和发布维护者：本页说明声明如何成为可校验产物，以及 AOT、JIT、原生桥和 wheel 的边界。

## 声明与构建身份

作者维护 `OperatorDefinition` 与后端实现声明；Ascend C 使用 `Support`、`NativeBinding`、`BuildConfig`。生成器计算本地源码闭包、CMake 和适配代码摘要，输出 recipe/Descriptor/索引，freeze 再绑定源码、依赖、能力、ABI 和构建环境形成 `JitSpec`。

| 对象 | 回答的问题 | 维护方式 |
| --- | --- | --- |
| OperatorDefinition | 公共调用计算什么、输出是什么 | 作者维护公共语义 |
| Descriptor | 哪个实现支持哪些输入、如何交给 runner | 后端声明派生 |
| v2 recipe | 怎样构建、原生 Tensor/属性顺序是什么 | BuildConfig/NativeBinding 派生 |
| JitSpec | 这次编译单元的完整身份是什么 | 框架冻结 |
| artifact / manifest | 实际交付哪些字节、怎样验证和加载 | 构建与导出生成 |

recipe 和 spec 不替代 capability；编译通过不扩大硬件支持。修改源码、头文件、CMake、能力或 ABI 后重新生成、冻结并构建，不手填 SHA 或改 manifest 消除失配。

设备源码直接声明算子自己的具名入口，例如 `fi_matmul`、`fi_flash_attention`。v2 构建核对 `device_entry` 与 OpDef 生成的 `opInterface.value`，保留源码函数名进行编译；不注入 `FI_DEVICE_ENTRY` 重命名宏。

## 源码与包内资源

```text
flashinfer/operators/<domain>/<op>/       公共定义、数值 cases
flashinfer/<backend>/<domain>/<op>/       实现声明、runner；Triton 还包含 kernel
csrc/kernels/<domain>/<op>/               Ascend C host/device/tiling
flashinfer/operators/models/<model>/<op>/ 归模型所有的算子，三棵树同样多一级 models/<model>
flashinfer/<backend>/models/<model>/<op>/ 同上，每个后端一份
csrc/kernels/models/<model>/<op>/         同上，设备源码
csrc/cmake/operator/                      带额外构建文件或 aicpu 任务的 CANN 模板
csrc/cmake/op_package/                    其余 op_package 产物的默认 CANN 模板
build/generated/csrc/recipes/             生成 recipe
build/generated/flashinfer/data/          生成索引、Descriptor、冻结 spec，以及 AOT 构建发布的 op_packages/ 和 aclnn/
安装包 flashinfer/data/                    只读交付资源、构建输入和可选二进制
```

全部 recipe 由算子声明生成到 `build/generated/csrc/recipes/`，仓库不再保留手写 recipe。两套 CMake 模板的选择见 `flashinfer/jit/recipe.py` 的 `_build_inputs`：recipe 声明了 `extra_build_files` 或 `task_type="aicpu"` 走 `csrc/cmake/operator/`，其余走 `csrc/cmake/op_package/`。

源码模式发现 Python 声明；安装模式校验随包索引和源码身份，资源损坏不会静默切换到旁边的源码 checkout。缓存和 scratch 位于可写运行/构建目录，不向 site-packages 写产物。

## 源码环境准备

源码构建使用 Python `>=3.10`，前提是已激活装有匹配 Torch/TorchNPU 的环境并加载了 CANN 的 `set_env.sh`；Ascend C 编译另需 CANN 开发工具、CMake 和 C++17 编译器。各依赖的匹配版本见 [开始使用](getting-started.md#依赖版本)。

```bash
python -m pip install 'setuptools>=61,<81' wheel 'pytest>=8.3.2,<9'
git submodule update --init --recursive
export FLASHINFER_CATLASS_ROOT="$PWD/3rdparty/catlass"
python -B -c 'import torch,torch_npu;print(torch.npu.is_available(),torch.npu.device_count())'
```

设备自检应返回 `True` 且设备数大于零；看不到设备先修环境，不要把 skip 当通过。CATLASS 由子模块固定在 v2.2.0，`FLASHINFER_CATLASS_ROOT` 可改指同一 commit 的外部 checkout。只做 Python 层开发时用 `FLASHINFER_AOT_ALL=0 python -m pip install -e .` 装成源码模式，原生二进制按需单独构建。

## 生成、冻结和构建

在依赖齐全的源码环境中：

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check
python -B -m flashinfer.operators build --kernel-id ascendc/gemm/matmul/native/op_package/Ascend950 --output-dir build/matmul-aot
```

`generate/check` 不调用设备编译器。`build` 在新 checkout 中冻结完整原生元数据目录，然后只编译并导出所选实现；因此仍需准备目录中声明的外部依赖，包括已有 CATLASS 项。它不把未选项目的二进制一起编译。

批量发布也可使用已有 AOT 入口：

```bash
python -B -m flashinfer.aot --freeze --all
python -B -m flashinfer.aot --all --cache-dir build/aot-cache --output-dir build/aot-release
```

全包构建按可用 CPU（`sched_getaffinity`，非主机总核数）自动分配并行度：每个包内 CMake 使用 `CPU 数 / 8` 个编译任务（下限 2，上限 16），并发包数为 `CPU 数 / 每包任务数`（上限 8），两层相乘不超过可用 CPU。固定的小并行度会让大型构建机闲置，并使最重的 kernel 触发每包编译超时。`FLASHINFER_NPU_BUILD_JOBS` 覆盖每包任务数；`--jobs N` 可指定并行包数，`--jobs 1` 可串行构建。发布清单保持登记顺序。

冻结与构建核验依赖根、固定 revision、头文件及环境身份。CATLASS 根通过 `FLASHINFER_CATLASS_ROOT` 或 AOT 的 `--dependency-root catlass=...` 指定；wheel 不携带完整 CATLASS 头树。通用动态依赖根为 `FLASHINFER_<NAME>_ROOT`。

CATLASS 固定为 [v2.2.0](https://gitcode.com/cann/catlass/tree/v2.2.0)，commit `6c0a3242b2effd861ac91aab1999f2226b643614`。A2/A3 共用 arch22，与 A5/arch35 使用独立设备实现、Descriptor 和产物，公共 prefill 接口和 runner 相同；A3 真机数值未验证。编译与数值测试定义见 [test_single_prefill_catlass](../tests/operators/test_single_prefill_catlass.py)。交叉编译不等于目标设备运行通过。

## 原生产物与执行

公开原生构建采用 `schema_version=2`、`op_package`。包包含 ACLNN host API、推形/tiling 库、设备二进制和元数据。公开配置和发布入口拒绝旧 v1/raw/host_shared 格式。

构建时，框架将 `NativeBinding` 与 OpDef 生成的 ACLNN 头逐参数核对，参数名、顺序或类型失配会终止构建。`fi_aclnn_adapter.cpp` 在 vendor 库中导出 recipe 指纹。框架另行生成 `fi_aclnn_submit.cpp`，通过公共头 `csrc/aclnn_torch_adapter/aclnn_adapter.h` 调用 `EXEC_NPU_CMD`，将编译产物 `fi_aclnn_submit.so` 随算子包交付。首次调用校验并绑定这两个库，算子作者只需维护原有声明。

`AotKernelRunner` 优先搜索并验证匹配 AOT，再通过 runner 工厂绑定 Tensor 调用。只有 missing 且实现允许回落、全局策略也允许时才 JIT；corrupt、加载失败和身份冲突不触发重编。所有候选不兼容可能汇总为 missing，之后仍遵守该策略。

原生 runner 通过 `torch.ops.flashinfer_aclnn._execute` 进入 C++。调用线程按签名转换 Tensor、列表与属性，执行 `GetWorkspaceSize` 取得 executor，再分配工作区。第二阶段由 TorchNPU 的 `OpCommand` 提交到调用时的当前 NPU 流。回调持有下发所需的参数和工作区，调用方可以继续使用自己的 `out`。

首次激活前可准备互不冲突的可信包集合并同进程使用。**`ASCEND_CUSTOM_OPP_PATH` 的读取时点是 NPU 设备初始化，不是第一次执行自定义算子**：设备一旦初始化，之后追加的 vendor 一律不生效，按名请求该算子会在 `GetWorkspaceSize` 阶段失败，而自动调度则会静默改用其他实现、丢掉 AOT 产物。由于调用方总是先把张量搬上卡，op-package 加载器在首次用到算子时才设置该变量已经太晚，因此 `import flashinfer` 时就会把随安装分发的 vendor 路径写入该变量（见 `flashinfer/jit/vendors.py`）；只发布本机 SoC 的 vendor，所以一个 wheel 内多颗芯片的同名 vendor 不会相撞。CANN 在第一个点处截断该路径，而安装路径通常落在 `python3.11` 下，因此带点的安装发布的是一条无点别名：`${TMPDIR:-/tmp}/flashinfer-vendors-<uid>/<安装路径摘要>/packages/vendors/<vendor>`。别名名称只由安装位置决定，所以同一部署在任何进程、任何机器上都是同一条路径；这条路径会被读取 `ASCEND_CUSTOM_OPP_PATH` 的构建工具记进编译命令，带进程号的路径会让相同源码在每个 worker、每台机器上各编译一次。别名目录由 `FLASHINFER_NPU_VENDOR_ALIAS_DIR` 覆盖；都不可用时发布安装路径本身，不再发布任何带进程号的路径。op-package 加载器在首次用到算子时注册同一条别名，所以同一个包在该变量里只占一条，带点安装又没有可用别名目录时它会直接报错并提示设置该变量，而不是注册一条会被截断的路径。在 `import flashinfer` 之前就初始化设备的进程仍然赶不上，需要自行在启动前设好该变量。同名 generation 热替换或激活后追加 vendor 需要新进程。缓存字节替换不会改变已经绑定的 runner。

## Triton 与 CANN

Triton 的设备源码位于其后端算子目录。runner 负责特化、模块和 grid，复用适用的编译缓存/验证设施或自身 launcher。`compile_mode=JIT` 的候选过滤与实际编译许可分别检查。

CANN 适配调用已安装的厂商 API 或组合，本仓不重编厂商内置 kernel。`compile_mode=NONE` 仅表示本仓没有构建步骤，不推断第三方 API 内部是否使用编译或缓存。

## 原生桥与 wheel

源码开发可显式构建原生桥：

```bash
python -B -m flashinfer.aclnn.build --output-dir build/aclnn
export FLASHINFER_ACLNN_ADAPTER_PATH="$PWD/build/aclnn"
```

桥需要匹配的 Torch/TorchNPU/CANN 头与库以及 C++17 编译器。它与设备编译是不同构建单元；设备参数不应直接冒充 host 编译选项。

| 构建模式 | 实际行为 |
| --- | --- |
| 默认或 `FLASHINFER_AOT_ALL=1` | 探测本地芯片，构建该芯片的完整生产 AOT 集合；一个芯片一个包 |
| `FLASHINFER_AOT_CONFIG` | 按 recipe/implementation 选择分组内全部已声明目标；不重定向冻结 spec 的 target_soc |
| `FLASHINFER_AOT_PREBUILT` | 按芯片筛选、校验已有包与桥，并恢复匹配的冻结 spec，不调用编译器；包内目标必须属于本芯片 |
| `FLASHINFER_AOT_ALL=0` | 源码模式，不提供生产 AOT 二进制 |

ALL、CONFIG、PREBUILT 互斥。`FLASHINFER_AOT_SOCS` 接受 Ascend910B、Ascend910C、Ascend950 或分组名 a2、a3、a5；显式选择时不探测设备。一个 wheel 只对应一个芯片，重复目标或一次选中多个芯片都拒绝。省略时 PREBUILT 从产物分组推导，其他模式探测本地芯片，未知芯片报错。构建机不必有目标 NPU，但工具链与依赖必须齐全，运行必须按 SoC 分别验证。

```bash
python -B setup.py bdist_wheel
```

AOT 构建在写入 wheel 的同时，把 `op_packages/` 与 `aclnn/` 发布到 `build/generated/flashinfer/data/`，即 `_resources.data_root()` 对源码树解析出的目录，也是 `jit/discovery.py` 与 `aclnn/_native.py` 的搜索根。因此在仓库根目录下 `import flashinfer`（此时源码树排在已安装 wheel 之前）无需任何环境变量即可调用生产算子。发布是镜像而非累积：上一次构建留下的包会被替换，不会比它的源码活得更久。`FLASHINFER_AOT_ALL=0` 不产出二进制也不发布，源码树保留已有产物（包按指纹寻址，源码变更后自然不再匹配）。`data/wheel.json` 只写入 wheel：源码树不是交付包，不声明分组身份。

线上发布按显式矩阵分别出包：

```bash
python -B -m flashinfer.aot.wheels --soc Ascend910B --soc Ascend910C --soc Ascend950 --output-dir dist
```

包名为 `flashinfer_ascend_a2`、`flashinfer_ascend_a3`、`flashinfer_ascend_a5`，版本取自项目版本，平台 tag 由包内二进制实际要求的 glibc 决定，形如 `flashinfer_ascend_a2-<版本>-py3-none-manylinux_<glibc>_aarch64.whl`；各段含义见 [安装与构建边界](backends/overview.md#安装与构建边界)。三个包导入名均为 `flashinfer`，同一环境只安装一个。原生 Descriptor、冻结 spec、recipe 与包内二进制保持精确一致。每个包只收集本芯片的目标条目：a2 收 Ascend910B，a3 收 Ascend910C，a5 收 Ascend950。上面的发布 CLI 按 `--soc` 逐个出包，三个 `--soc` 生成三个文件。包内 `data/wheel.json` 记录分组、物理 SoC 列表及精确 ID 集合；每个 Descriptor/recipe/spec/产物仍只绑定一个 SoC。

完整发布包含源码资源、Python 适配、索引及所选二进制。PREBUILT 子集不能当作全量算子包；默认 selftest 仅执行实际本机 SoC 的随包条目，打印本机项数/总项数；其他 SoC 不计为 PASS，需在对应设备另验。也可使用明确 ID 的 selftest，规则见 [开始使用](getting-started.md) 与 [测试规范](development/testing.md)。

代码入口：[作者生成](../flashinfer/operators/authoring.py)、[冻结](../flashinfer/aot/declarations.py)、[共享构建](../flashinfer/jit/build.py)、[延迟绑定](../flashinfer/jit/runtime.py)、[包验证](../flashinfer/jit/op_package.py)、[Torch 适配](../flashinfer/jit/tensor_adapter.py)、[打包](../setup.py)。
