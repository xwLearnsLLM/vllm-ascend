# mixed_qsfa_gather

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950DT | √ |
| Ascend 950PR | √ |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |

## 功能说明

`mixed_qsfa_gather` 将 HiSparse 的 Host 缓存回填与 GLM V5 的 quant_mode=2 稀疏注意力融合到一次 CATLASS DSL kernel 启动中：

1. 按 compact miss plan 将缺失的 656 字节 KV record 从已注册的 Host 池搬运到 NPU Hot 缓存；
2. 对完整 2048 个 top-k 槽位执行 FP8 E4M3FN NoPE 解量化、BF16 RoPE、FP32 softmax 与 BF16 输出。

`miss_counts` 只门控 Host 到 Hot 的回填范围；列坐标不小于 `miss_counts[row]` 的槽位视为 Hot 命中，保留调用方已有的 Hot 内容，但仍参与注意力计算。源行号或目标行号非法（负数、越界）的槽位不会写入 Hot。

## 函数原型

该算子归属 `glm_v5` 模型，公共入口为 `flashinfer.glm_v5.mixed_qsfa_gather`（不注册到 `flashinfer` 顶层或 `flashinfer.attention`）。

```python
attention_out = flashinfer.glm_v5.mixed_qsfa_gather(
    query,
    host_device_address,
    host_rows,
    hot_kv,
    miss_host_physical_rows,
    miss_device_physical_rows,
    *,
    host_kv=None,
    miss_counts=None,
    softmax_scale=1.0 / 24.0,
    sparse_mode=3,
    decode_batch=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

末三个仅关键字参数 `out`、`backend`、`kernel_id` 由框架统一注入，含义见[公共入口约定](../../README.md#公共入口约定)。

## 参数说明

| 参数 | 输入/属性 | 描述 | 数据类型 | 默认值 |
| :--- | :--- | :--- | :--- | :--- |
| `query` | 输入 | TND 查询，形状 `[T,H,576]`，`1 ≤ H ≤ 64` | BF16 | - |
| `host_device_address` | 输入 | 通过 `aclrtHostRegister` 注册后的 Host 池设备地址 | INT | - |
| `host_rows` | 输入 | Host 池行数，必须为 128 的倍数，且不超过 16385 页 | INT | - |
| `hot_kv` | 输入 | Hot 缓存页，形状 `[P,128,1,656]`，`1 ≤ P < 2**25` | uint8 | - |
| `miss_host_physical_rows` | 输入 | compact plan 的 Host 物理行号，形状 `[T,2048]` | INT32 | - |
| `miss_device_physical_rows` | 输入 | compact plan 的 Hot 目标物理行号，形状 `[T,2048]` | INT32 | - |
| `host_kv` | 可选输入 | 已注册 Host 池的 CPU 视图 `[host_rows,656]`；用于形状/生命周期约束，可为空 | uint8 | `None` |
| `miss_counts` | 可选输入 | 每行有效 miss 数 `[T]`；省略表示全部 2048 列均回填 | INT32 | `None` |
| `softmax_scale` | 可选属性 | 注意力缩放系数，有限 FP32 | FLOAT | `1/24` |
| `sparse_mode` | 可选属性 | `0` 全可见；`3` 右下对齐因果 | INT | `3` |
| `decode_batch` | 可选属性 | 将每行 Query 视为独立请求的 decode 元数据布局 | BOOL | `False` |

656 字节 KV record 布局：`[0,512)` 为 FP8 E4M3FN NoPE，`[512,640)` 为 64 个 BF16 RoPE 值，`[640,656)` 为 4 个 FP32 group scale；每 128 个 NoPE 通道共享一个 scale。Host 与 Hot 池按 128 token 分页。

## 输出说明

| 输出名 | 形状与类型 | 说明 |
| :--- | :--- | :--- |
| `attention_out` | BF16 `[T,H,512]` | 每个 query/head 的 NoPE 加权结果 |

当 `miss_host_physical_rows` 或 `miss_device_physical_rows` 为负/越界时对应槽位被掩码为概率 0；所有槽位均无效时该行输出全零。`miss_counts` 之外的 Hot 命中列不会被改写。

## 约束与说明

- 后端为 `catlass_dsl`，仅支持 Ascend950，需要运行时 JIT 与 `ascend-catlass`；`FLASHINFER_NPU_JIT_DISABLE=1` 时不可用。
- 输入张量须在同一个 NPU 设备上且连续（`host_kv` 为 CPU uint8）。
- Host 池的注册映射生命周期必须覆盖 kernel 执行；传入 `host_kv` 时框架会保持该 CPU 视图存活。
- `host_rows` 与 Hot 池大小受内核地址计算和 Host 页上限约束；`host_rows` 最大 16385 页。
- 回填只复制 plan 中有效且位于 Hot 池范围内的目标行；连续目标优化路径被移除，所有目标逐行带边界检查写入。
- 当前实现不声明 NPUGraph `capture_safe`；内部 `capture_full_miss_graph` 辅助入口会持有填充后的 Query 缓冲，避免共享填充缓存在捕获后被释放。

## 实现

| kernel ID | 编译方式 |
| :--- | :--- |
| `catlass_dsl/glm_v5/mixed_qsfa_gather/Ascend950` | `jit` |

主要代码：

- 公共契约：[operator.py](../../../../flashinfer/operators/models/glm_v5/mixed_qsfa_gather/operator.py)
- 独立 CPU 参考与样例：[cases.py](../../../../flashinfer/operators/models/glm_v5/mixed_qsfa_gather/cases.py)
- Runner：[runner.py](../../../../flashinfer/catlass_dsl/models/glm_v5/mixed_qsfa_gather/runner.py)
- CATLASS DSL kernel：[kernels.py](../../../../flashinfer/catlass_dsl/models/glm_v5/mixed_qsfa_gather/kernels.py)、[kernel.py](../../../../flashinfer/catlass_dsl/models/glm_v5/mixed_qsfa_gather/kernel.py)

## 数值验证

[专项测试](../../../../tests/operators/models/glm_v5/test_mixed_qsfa_gather.py) 通过公共 API `flashinfer.glm_v5.mixed_qsfa_gather` 调用，覆盖不同 miss 比例、Head 数和 `sparse_mode`，与独立 CPU 参考比对注意力输出；回填场景同时校验非法源/目标行不会污染 Hot 池。

```bash
python -B -m pytest -p no:cacheprovider -q \
  tests/operators/models/glm_v5/test_mixed_qsfa_gather.py --soc A5
```
