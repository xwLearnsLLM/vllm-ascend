# fp8_gemm

用于 DeepSeek V4.1 的 Q-A/SWA-KV 联合投影，支持 MXFP8 × MXFP8 与 MXFP4 × MXFP4，并将结果写入预分配的 BF16 输出缓冲区。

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
from flashinfer.deepseek_v4_1 import fp8_gemm

fp8_gemm(
    a,
    b,
    d,
    *,
    recipe=None,
    epilogue=None,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。

**量化操作数反量化与矩阵乘。**

每个操作数包含 E4M3FN 或打包 E2M1 数据矩阵，以及打包的 UE8M0 scale。每行沿 K 轴每 $MX$ 个元素共用一个 scale 指数 $e$，对应倍率 $2^{e-127}$。反量化后按逻辑形状计算：

$$
d = \operatorname{dequant}(a_{\mathrm{data}}, a_{\mathrm{scale}})
    \operatorname{dequant}(b_{\mathrm{data}}, b_{\mathrm{scale}})^{\mathsf T}
$$

输出按 BF16 写入 `d`。

**伪代码如下：**

```text
def fp8_gemm(a, b, d, *, recipe=None, epilogue=None, backend=None, kernel_id=None):
    a_data, a_scale = a
    b_data, b_scale = b
    d[...] = dequant(a_data, a_scale) @ dequant(b_data, b_scale).T
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `M` | token 数 | `0 ≤ M ≤ 2147483647`，运行时确定 |
| `K` | 收缩维（打包前逻辑长度） | 常量 `5120` |
| `N` | 输出宽度 | 常量 `1792` |
| `MX` | 每组 scale 覆盖的 K 元素数 | 常量 `32` |
| `a_data` | A 数据矩阵 | FP8 为 `[M, K]`，FP4 为 `[M, K/2]` |
| `a_scale` | A 打包 scale | `[M, K/(2*MX)]` |
| `b_data` | B 数据矩阵 | FP8 为 `[N, K]`，FP4 为 `[N, K/2]` |
| `b_scale` | B 打包 scale | `[N, K/(2*MX)]` |
| `d` | 输出矩阵 | `[M, N]` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `a` | `(a_data, a_scale)` | tuple | ND | 输入操作数 |
| `a_data` | `[M, K]`（FP8）或 `[M, K/2]`（FP4） | float8_e4m3fn / int8 | ND | 连续输入矩阵；FP4 为打包 E2M1 |
| `a_scale` | `[M, K/(2*MX)]` | int16 | ND | 列主序的打包 UE8M0 scale |
| `b` | `(b_data, b_scale)` | tuple | ND | 权重操作数 |
| `b_data` | `[N, K]`（FP8）或 `[N, K/2]`（FP4） | 同 `a_data` | ND | 连续权重矩阵；FP4 为打包 E2M1 |
| `b_scale` | `[N, K/(2*MX)]` | int16 | ND | 列主序的打包 UE8M0 scale |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `d` | `[M, N]` | bfloat16 | ND | 预分配输出缓冲区；函数返回 `None`，结果原地写入 `d` |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `recipe` | tuple[int, int, int] | `None` | 仅支持 `None` 或 `(1, 1, 32)` |
| `epilogue` | str | `None` | 仅支持 `None`、`"identity"`、`"Identity"` |
| `backend` | str | `None` | 可选 `"auto"`、`"ascendc"` 或 `Backend.ASCENDC` |
| `kernel_id` | str | `None` | 指定具体 kernel ID |

## 约束说明

- 输入、输出必须位于同一 NPU；`a_data`、`b_data`、`d` 必须为连续 ND 张量，所有张量采用 ND 格式。
- 仅支持 `K=5120`、`N=1792`；`a_data` 与 `b_data` 必须同为 `float8_e4m3fn` 或同为 `int8`（打包 E2M1），`d` 必须为 BF16 且形状为 `[M, N]`。
- `a_scale` 与 `b_scale` 必须为 `int16`，形状分别为 `[M, K/(2*MX)]` 与 `[N, K/(2*MX)]`，且须为列主序：`stride(0) == 1`、`stride(1) >= rows`。允许列间填充。
- FP4 沿 K 轴打包：一个 `int8` 字节保存两个连续的 E2M1，低 4 位对应较早元素，高 4 位对应下一个元素。一个 `int16` 打包相邻的两个 $MX$ 组指数，低 8 位对应前一组，高 8 位对应后一组。
- 输出与数据矩阵及 scale 的存储区域须互不重叠。
- `M=0` 时校验张量元数据后返回，不启动 kernel。
- `recipe` 仅接受 `None` 或 `(1, 1, 32)`；`epilogue` 仅接受 Identity（`None`、`"identity"` 或 `"Identity"`），其他值报 `ValueError`。
