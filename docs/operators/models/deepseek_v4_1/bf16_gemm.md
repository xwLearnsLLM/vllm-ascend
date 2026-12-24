# bf16_gemm

用于 DeepSeek V4.1 的 C2 score/KV 联合投影和 LM head 投影，将两组 BF16 矩阵相乘并写入预分配的输出缓冲区。

**支持模型：**
- DeepseekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

## 接口

```python
from flashinfer.deepseek_v4_1 import bf16_gemm

bf16_gemm(
    a,
    b,
    d,
    *,
    epilogue=None,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。

**C2 score/KV 联合投影与 LM head 投影。**

$$
d = a b^{\mathsf T}
$$

结果写入预分配输出 `d`，数据类型随投影类型变化。

**伪代码如下：**

```text
def bf16_gemm(a, b, d, *, epilogue=None, backend=None, kernel_id=None):
    d[...] = a @ b.T
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `M` | token 数 | `0 ≤ M ≤ 2147483647`，运行时确定 |
| `K` | 收缩维 | 常量 `5120` |
| `N` | 输出宽度 | `1024` 或 `129280` |
| `a` | 输入矩阵 | `[M, K]` |
| `b` | 权重矩阵 | `[N, K]` |
| `d` | 输出矩阵 | `[M, N]` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `a` | `[M, K]` | bfloat16 | ND | 输入矩阵 |
| `b` | `[N, K]` | bfloat16 | ND | 权重矩阵 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `d` | `[M, N]` | float32（`N=1024`）或 bfloat16（`N=129280`） | ND | 预分配输出缓冲区；函数返回 `None`，结果原地写入 `d` |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `epilogue` | str | `None` | 仅支持 `None`、`"identity"`、`"Identity"` |
| `backend` | str | `None` | 可选 `"auto"`、`"ascendc"` 或 `Backend.ASCENDC` |
| `kernel_id` | str | `None` | 指定具体 kernel ID |

## 约束说明

- 输入、输出必须位于同一 NPU，且 `a`、`b`、`d` 均为秩 2 的连续 ND 张量。
- `a`、`b` 必须为 BF16；`d` 的 dtype 由 `N` 决定：`N=1024` 时必须为 float32，`N=129280` 时必须为 bfloat16。
- 仅支持 `K=5120`、`N` 为 `1024` 或 `129280`，且 `d.shape` 必须等于 `(M, N)`。
- 输出与输入的存储区域须互不重叠。
- `M=0` 时校验张量元数据后返回，不启动 kernel。
- `epilogue` 仅接受 Identity（`None`、`"identity"` 或 `"Identity"`），其他字符串报 `ValueError`。
