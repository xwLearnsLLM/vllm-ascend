"""输入签名：dispatch 与 JIT cache key 的输入侧。

签名一旦构建即不可变、可哈希。dispatch 决策缓存与
JIT cache key都以它为输入侧。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import sys
from typing import Any, Dict, Iterable, Optional, Tuple

from .schema import InferenceSpec


@dataclass(frozen=True)
class InputSignature:
    """一次算子调用的输入侧特征快照。

    字段取舍：
    - ``op``              语义算子名（如 ``attention.decode``），与实现无关
    - ``dtypes``          各张量输入的 dtype 名，按参数顺序
    - ``shapes``          各张量输入的完整 shape
    - ``layouts``         各张量输入的 layout 名（无 layout 语义的输入填空串）
    - ``specializations`` 非张量特化参数（causal、量化格式等），排序后的键值对
    - ``physical_layouts`` 各输入的 NPU 物理排布 ND / NZ；空串表示未知，
      空元组表示全部未知。其他 CANN 格式保持未知，不猜作 ND 或 NZ
    - ``inference``       结构化精度/量化/Attention/融合等调用事实，缺省不改变旧身份
    """

    op: str
    dtypes: Tuple[str, ...] = ()
    shapes: Tuple[Tuple[int, ...], ...] = ()
    layouts: Tuple[str, ...] = ()
    specializations: Tuple[Tuple[str, str], ...] = ()
    physical_layouts: Tuple[str, ...] = ()
    inference: Optional[InferenceSpec] = None

    def __post_init__(self) -> None:
        if self.inference is not None:
            value = self.inference
            if isinstance(value, dict):
                value = InferenceSpec.from_dict(value)
            if not isinstance(value, InferenceSpec):
                raise ValueError("inference must be InferenceSpec or None")
            object.__setattr__(self, "inference", value if value.to_dict() else None)
        try:
            physical_layouts = tuple(self.physical_layouts)
        except TypeError as exc:
            raise ValueError("physical_layouts must contain ND / NZ / empty string values") from exc
        if isinstance(self.physical_layouts, str) or any(
            not isinstance(layout, str) or layout not in ("", "ND", "NZ") for layout in physical_layouts
        ):
            raise ValueError("physical_layouts must contain ND / NZ / empty string values")
        object.__setattr__(
            self,
            "physical_layouts",
            physical_layouts if any(physical_layouts) else (),
        )
        object.__setattr__(self, "dtypes", tuple(str(d) for d in self.dtypes))
        object.__setattr__(self, "shapes", tuple(tuple(int(x) for x in s) for s in self.shapes))
        object.__setattr__(self, "layouts", tuple(str(v) for v in self.layouts))
        object.__setattr__(
            self,
            "specializations",
            tuple(sorted((str(k), str(v)) for k, v in self.specializations)),
        )
        if self.inference is not None:
            functional = dict(self.inference.feature_values())
            for name, key in (
                ("compute_dtype", "compute.dtype"),
                ("accumulator_dtype", "accumulator.dtype"),
                ("causal", "attention.causal"),
                ("pos_encoding", "position.encoding"),
            ):
                actual = functional.get(key)
                if actual not in (None, "") and any(k == name and v != str(actual) for k, v in self.specializations):
                    raise ValueError(f"inference {name} contradicts specializations")
            if self.inference.deterministic and any(
                k == "deterministic" and v != "True" for k, v in self.specializations
            ):
                raise ValueError("inference deterministic contradicts specializations")

    def to_dict(self) -> Dict[str, Any]:
        """稳定序列化形式（cache key 的 JSON payload 来源）。"""
        value = {
            "op": self.op,
            "dtypes": list(self.dtypes),
            "shapes": [list(s) for s in self.shapes],
            "layouts": list(self.layouts),
            "specializations": [list(kv) for kv in self.specializations],
        }
        # 未知排布是默认值，不改变历史签名的序列化形式。
        if self.physical_layouts:
            value["physical_layouts"] = list(self.physical_layouts)
        if self.inference is not None:
            value["inference"] = self.inference.to_dict()
        return value


def tensor_spec(tensor: Any) -> Tuple[str, Tuple[int, ...]]:
    """从张量对象提取 ``(dtype 名, shape)``。

    只依赖 ``.dtype`` / ``.shape`` 属性协议，不 import torch——
    host 单测可用轻量假对象。
    """
    dtype = str(getattr(tensor, "dtype", "unknown")).removeprefix("torch.")
    return dtype, tuple(map(int, getattr(tensor, "shape", ())))


_NPU_LAYOUTS = {0: "ND", 1: "ND", 2: "ND", 29: "NZ", 30: "ND"}
# Installed only after the optional native adapter has been verified and loaded.
_batch_format_query = None


def _tensor_physical_layout(tensor: Any) -> str:
    """只查询 NPU 张量元数据；host / 假张量不依赖 torch_npu。

    实测 torch_npu.get_npu_format 返回 Format(IntEnum)，旧版可能返回 int；
    ND=2，FRACTAL_NZ=29。NCHW/NHWC/NCDHW 与 ND 同归一到 "ND"，NZ 的 C0 变体不合并。
    """
    if getattr(getattr(tensor, "device", None), "type", None) not in (
        "npu",
        "privateuseone",
    ):
        return ""
    try:
        module = sys.modules.get("torch_npu")
        if module is None:
            import torch_npu as module
        return _NPU_LAYOUTS.get(module.get_npu_format(tensor), "")
    except Exception:
        return ""


def batch_format_codes(tensors):
    if _batch_format_query is None or not tensors:
        return None
    torch, query = _batch_format_query  # pylint: disable=unpacking-non-sequence
    plain_types = (torch.Tensor, torch.nn.Parameter)
    if (
        all(type(t) in plain_types for t in tensors)
        and tensors[0].device.type in ("npu", "privateuseone")
        and all(t.device == tensors[0].device for t in tensors)
        and not torch.overrides.has_torch_function(tensors)
        and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
    ):
        try:
            codes = tuple(query(tensors))
        except RuntimeError:
            # Preserve per-operand unknown formats if one query fails.
            return None
        return codes if len(codes) == len(tensors) else None
    return None


def _physical_layouts(tensors, known=None):
    if known is not None and tensors:
        # Optional and Host operands have no NPU format. A missing slot
        # must not force us to query every known NPU operand a second time.
        return tuple(
            _NPU_LAYOUTS.get(code, "") if (code := known.get(id(t))) is not None else _tensor_physical_layout(t)
            for t in tensors
        )
    codes = batch_format_codes(tensors)
    if codes is not None:
        return tuple(_NPU_LAYOUTS.get(code, "") for code in codes)
    return tuple(map(_tensor_physical_layout, tensors))


@lru_cache(maxsize=512)
def _tensor_signature(op, specs, layouts, physical_layouts, specializations):
    return InputSignature(
        op=op,
        dtypes=tuple(dtype for dtype, _ in specs),
        shapes=tuple(shape for _, shape in specs),
        layouts=layouts,
        physical_layouts=physical_layouts,
        specializations=specializations,
    )


@lru_cache(maxsize=512)
def with_nd_output(signature, dtype, shape):
    """Include a prospective contiguous output in dispatch before allocating it."""
    count = len(signature.dtypes)
    physical = (signature.physical_layouts + ("",) * count)[:count]
    return replace(
        signature,
        dtypes=signature.dtypes + (dtype,),
        shapes=signature.shapes + (shape,),
        layouts=signature.layouts + ("",),
        physical_layouts=physical + ("ND",),
    )


def build_signature(
    op: str,
    tensors: Iterable[Any],
    layouts: Optional[Iterable[str]] = None,
    specializations: Optional[Dict[str, Any]] = None,
    inference: Optional[InferenceSpec] = None,
    *,
    physical_layouts: Optional[Iterable[str]] = None,
    absent_dtype: Optional[str] = None,
) -> InputSignature:
    """从调用实参构建签名。``layouts`` 与张量一一对应，缺省为空串。

    物理排布从 NPU 张量查询，查询失败时未知；不从逻辑 layout / stride 推测，
    不执行格式转换。手工构造 InputSignature 的调用方需自行提供物理排布。
    inference 由公共语义入口显式构造，不能仅根据 Tensor dtype 推测量化方式。
    """
    tensors = tuple(tensors)
    specs = tuple(map(tensor_spec, tensors))
    if absent_dtype is not None:
        specs = tuple((absent_dtype, spec[1]) if tensor is None else spec for tensor, spec in zip(tensors, specs))
    layout_tuple = tuple(str(v) for v in layouts) if layouts is not None else ("",) * len(tensors)
    if len(layout_tuple) != len(tensors):
        raise ValueError("layouts 数量与张量数量不一致")
    if physical_layouts is None:
        physical = _physical_layouts(tensors)
    else:
        physical = tuple(str(v) for v in physical_layouts)
        if len(physical) != len(tensors):
            raise ValueError("physical_layouts 数量与张量数量不一致")
    options = tuple(sorted((str(k), str(v)) for k, v in specializations.items())) if specializations else ()
    if inference is None:
        return _tensor_signature(op, specs, layout_tuple, physical, options)
    return InputSignature(
        op=op,
        dtypes=tuple(s[0] for s in specs),
        shapes=tuple(s[1] for s in specs),
        layouts=layout_tuple,
        physical_layouts=physical,
        specializations=options,
        inference=inference,
    )
