# 测试与支持声明

面向开发者和发布维护者：本页规定怎样证明算子数值正确，以及哪些验证面目前**没有**自动化证据——避免把静态声明或 skip 写成运行成功。

## 当前覆盖面

测试已收敛为单一职责：算子数值正确性。每个本仓自己实现的算子一个脚本，位于 `tests/operators/test_<算子>.py`。

| 验证面 | 自动化证据 |
| --- | --- |
| 数值 | 有。独立 CPU golden，逐 dtype/shape/语义组合及作者容差 |
| API/元数据 | 无。参数与输出、非法输入、FakeTensor、alias/mutation 由公开调用间接经过，没有针对性用例 |
| 路由 | 无。候选选择、显式覆盖、拒绝理由不再有用例 |
| 编译与缓存 | 无。脚本会真实编译或加载产物，但不检查冷热路径、身份失效与跨进程复用 |
| AOT | 无。缺包策略、损坏拒绝、身份冲突不再有用例 |
| 安装 | 无自动用例；`python -m flashinfer selftest` 仍可手工执行 |
| 图 | 无。目前没有任何实现声明 `graph_replay`，详见 [图模式](../npu_graph_extensions.md) |
| 性能 | 无。本仓从未做过同口径性能测量 |

没有设备、依赖或产物导致的 skip 均不计为成功。缺少关键依赖必须明确报告；不能靠放宽校验或精度阈值使测试变绿。

## 回归入口

```bash
python -B tools/run_regression.py
```

全部用例都要真实编译或加载产物，没有更便宜的档位可选，因此入口不再分 profile。它保留日志、JUnit、pytest 原始退出码；有 skip 或没有执行用例时返回失败。

默认按本机芯片执行，异芯片实现记为 deselected 并在结尾打印条数——它们是**未验证**，不是通过。`--soc A2`、`--soc A3`、`--soc A5` 可显式指定 Ascend910B、Ascend910C、Ascend950；`--collect-only` 可查看全部芯片的用例。目录职责见 [tests/README.md](../../tests/README.md)。

新 checkout 先加载本机 CANN，设置 `FLASHINFER_CATLASS_ROOT`，再运行 `python -B -m flashinfer.operators generate` 和 `python -B -m flashinfer.aot --freeze --all`。**改动算子声明或 `cases.py` 后必须重新生成并重冻**，否则 `load_contract` 会报 `source declaration differs from frozen Ascend C metadata`。

pytest 会为本机用例构建设备包和 ACLNN 桥，在第一条算子执行前设置已校验的 vendor 路径。已有产物时可以指过去跳过这次构建；开关、取值和具体配方见 [tests/README.md](../../tests/README.md#怎么跑)。

## 独立 golden 与容差

CPU 参考计算要独立于目标 runner，覆盖真实量化、裁剪、mask、空专家、可选输入及输出组合。需要 FP64 对照时先复制到 CPU 再计算；不要把设备不支持的 dtype 转换当作高精度参考。

容差写在对应算子的 `cases.py` 里，按算子和 dtype 维护，不把某个 Norm 的阈值套到所有算子。整数输出用 `(0, 0)` 精确比较，框架会同时钉死 dtype。验证必须让被测特性实际生效，例如裁剪阈值应产生可观测变化。固定输入与种子便于复现，但单个样例不代表全部合法范围。

## 算子验收机制

脚本的参数化来自 `public_cases(OP)`：它从 `aot_params(OP)` 取该算子已声明的 Ascend C 实现——`aot_params` 按 `backend="ascendc"` 过滤，同 op 的 CANN、Triton、`catlass_dsl` 记录不在展开范围内——再从逻辑算子的 `cases.py` 取 `sample`、`CASE_PARAMETERS` 和 `TOLERANCES`。实现支持不同输入时提供 `parameters_for(kernel_id)` 返回该实现的非空样例集。实现参数自带 `requires_soc` 与 `real_compile` 标记，脚本不重复声明硬件门控。

`check_public_case` 走**公开默认路由**而不是钉死 kernel id，逐输出比对；`atol == rtol == 0` 时额外要求 dtype 精确一致，带 schema 的公开调用还要求输出为 ND 存储。

精度脚本只覆盖 Ascend C 实现：既要算子有作者参考实现（`cases.py`），又要该实现的 backend 是 `ascendc`。CANN 厂商算子透传、Triton 与 `catlass_dsl` 实现都不在覆盖范围内，它们的数值正确性在本仓**未验证**——`single_prefill_catlass` 这类算子即使有 `cases.py`，其 Triton 与 `catlass_dsl` 记录同样没有跑过。

## 装后验证

从干净环境、源码目录外运行：

```bash
python -B -m flashinfer selftest --kernel-id ascendc/attention/sparse_flash_attention/native/Ascend910B
```

只打包一个 AOT 子集时只验对应范围。源码模式默认 selftest 检查全部生产登记；安装包按 wheel 元数据检查实际本机 SoC 的条目并打印范围。A2 与 A3 各有自己的包，需要在对应产品上分别执行各自的条目，其他 SoC 不计为 PASS。显式 ID 锁定该实现，异 SoC 在数值执行前拒绝。必须解释目标设备不匹配与缺包；单设备的部分通过不能写成整个矩阵通过。

改过 ABI、kernel 源码或 `cases.py` 之后必须重新生成并重冻构建身份，否则构建以 `SourceRef digest mismatch` 失败，重冻命令见 [tests/README.md](../../tests/README.md#改过算子声明或-casespy-之后)。调优记录见 [Tuning](../tuning.md)。图声明和调优记录不能用模拟计时、类名、固定 buffer 或源代码能编译来代替真机证据。
