# 示例

本目录只放一样东西：**能体现"一个接口、多个后端"的可运行示例**。

算子数值验收在 [tests/](../tests/README.md)，框架自检与审计在 [tools/](../tools/README.md)，说明文字在 [docs/](../docs/README.md)。历史任务复现、临时脚本和演示附件不在这里维护。

## 目录

| 文件 | 演示什么 |
| --- | --- |
| [matmul_multi_backend.py](matmul_multi_backend.py) | 同一个 `flashinfer.matmul` 调用分别走 CANN、Ascend C AOT 和 Triton JIT：登记了哪些实现、本机路由选了谁、其余候选为什么被拒、每份输出各自与作者参考比对 |

## 为什么是 matmul

`gemm.matmul` 是本仓唯一一个三种执行后端都按同一份契约实现的算子：

| kernel_id | 实现来源 | 编译方式 |
| --- | --- | --- |
| `cann/gemm/matmul_v1` | CANN 厂商实现 | 本仓无编译步骤 |
| `ascendc/gemm/matmul/native/op_package/Ascend950` | 本仓 Ascend C | AOT，不回退 JIT |
| `triton/gemm/matmul_v1/Ascend950` | Triton | JIT |

三者共享同一个能力声明、接受同样的输入，由路由按硬件与策略选择。这正是仓库的核心定位，所以一个示例就够。

## 怎么跑

```bash
python examples/matmul_multi_backend.py
```

| 开关 | 作用 |
| --- | --- |
| `--soc A2` / `A3` / `A5` | 在任意机器上查看另一块芯片会选中哪个实现；与本机不符时只解释、不执行 |
| `--list-only` | 只列登记与路由，不执行 |
| `--device N` | 指定 NPU 设备序号 |

前两段（登记、路由）只读声明，不需要 NPU，也不分配张量、不启动 kernel。

**执行段需要 Ascend950**：三个实现都只声明了这一块芯片。在 A2/A3 上运行会逐个打印后端不可用的原因，以 `NOT EXECUTED` 结束并返回非零退出码——跑不了就不算过。

Ascend C 后端还需要它的 AOT 包已构建，见 [编译、产物与交付](../docs/ascendc_aot.md)：

```bash
python -B setup.py bdist_wheel
```

输入、独立的 FP64 CPU 参考和容差全部来自算子作者的 `flashinfer/operators/gemm/matmul/cases.py`。示例自己不带测试数据，也不写任何容差数字。

## 加新示例的标准

- **一个文件一个主题**，文件名说清主题；不带芯片代号，除非示例本身是芯片专属
- **docstring 第一行说演示什么**，紧跟一条可复制的运行命令，路径写仓库相对路径
- **自验证**：跑完打印结果，退出码有意义；没执行到的部分明确说没执行，不混进成功
- **不写性能数字**，不放客户模型 shape，不写具体机器的绝对路径，不带内部任务号
- 只用来证明框架没坏的脚本属于 `tests/` 或 `tools/`，不属于这里
