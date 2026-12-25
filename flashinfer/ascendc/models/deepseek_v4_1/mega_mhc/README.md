# MegaMHC 的 Ascend C 实现

[公共接口、计算公式和形状约束](../../../../../docs/operators/models/deepseek_v4_1/mega_mhc.md)适用于 Ascend950 的 28、32 和 36 核设备。模型入口为 `flashinfer.deepseek_v4_1.mega_mhc`。

## 执行与内存

| 路径 | 入口 | 输出与工作区 |
| --- | --- | --- |
| 默认形状 JIT | [shape_jit.py](shape_jit.py) 加载 [bridge.cpp](../../../../../csrc/kernels/models/deepseek_v4_1/mega_mhc/op_jit/bridge.cpp) | 按设备和字节数复用工作区。可选行主序、列主序和单一输出 |
| 七输出 AOT | [implementation.py](implementation.py) 声明原生 ABI，[runner.py](runner.py) 经 ACLNN 调用 `FiMegaMhcDeepGemm` | 工作区上界 24 MiB。仅支持行主序 BF16 + FP8 双输出 |
| FP4 AOT | `runner.py` 加载独立的混合核二进制 | 每次在当前流申请工作区。FP4 和 FP8 缩放因子的布局可独立选择 |

各路径使用相同的[主机分组计划](../../../../../csrc/kernels/models/deepseek_v4_1/mega_mhc/op_kernel/deep_gemm/mega_mhc_plan.hpp)。更改分组规则后，从仓库根目录按[生成器](../../../../../tools/gen_mega_mhc_deep_gemm_variants.cpp)文件头的步骤更新变体表，重新构建 AOT 包并核对入口布局。

## 图模式与流

- 使用默认形状 JIT 时，先在图外以相同形状和属性执行一次 eager 调用。捕获和回放示例见[图模式与非默认流](../../../../../docs/operators/models/deepseek_v4_1/mega_mhc.md#图模式与非默认流)。
- 七输出 ACLNN 入口仍声明为 `NOT_CAPTURABLE`。
- 启用 `y_fp4=True` 的 AOT 直调入口支持预热后捕获。缓存只保留设备入口和分组信息。捕获时使用当前输入、输出、工作区和流。32 核 H=5120 且 T 为 1、16、32、64 时，预热同时加载 eager 和图回放入口。图捕获使用八份启动参数，eager 保留两份。
- 各路径均使用当前 NPU 流。JIT 的工作区按设备和大小共享，跨流使用同一工作区时须串行调度。

## 36 核 FP4 AOT 实验选项

默认仍运行原有 36 核通用入口。要测试实验实现，在启动 Python 进程前设置 `FLASHINFER_MHC_FP4_OPT36=1`，调用时传入 `backend="ascendc", y_fp4=True`。关闭选项后重新启动进程并重新预热、捕获。新入口和启动库必须来自同一次构建。

- 仅 H=4608 和 H=5120 启用实验实现，保持 4 个 K 分组、每组 9 个核。FP4 与 FP8 复用归一化后 BF16 的分组最大值，两者分别计算缩放因子。
- H=5120 的高频 T 使用静态入口，T=1、16、32、64 同时预热图专用入口。其余长度使用动态入口。H=4608 每行使用 3 个宽度为 1536 的 Norm 分块，T=1024 另有静态入口。
- 开关不改变其他核型、七输出 ACLNN 入口或形状 JIT。启用前需在原生 36 核设备上完成精度、图回放和性能对照。

## 验证

[算子测试](../../../../../tests/operators/models/deepseek_v4_1/test_mega_mhc.py)检查注册与分派、输入和输出布局、非默认流依赖、七项输出及 FP4 量化一致性以及更新输入后的图回放。独立 CPU 参考与误差阈值见 [cases.py](../../../../operators/models/deepseek_v4_1/mega_mhc/cases.py)。
