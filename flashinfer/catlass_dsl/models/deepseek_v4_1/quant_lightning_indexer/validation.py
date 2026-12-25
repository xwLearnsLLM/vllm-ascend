"""Input validation for the QLI metadata builder and main operator.

All host-side checks live here (and only here); the public facade and the DSL
implementation call the same functions.  Exception types are consistent:

* ``TypeError``: wrong Python type/container (non-Tensor inputs, ``bool`` for an
  integer option, non-``bool`` ``return_value``, non-QLI metadata object);
* ``ValueError``: right type but an invalid value/shape/dtype/device/stride or a
  metadata tensor incompatible with the current request;
* ``NotImplementedError``: a recognized but unsupported configuration
  (``qk_dtype != torch.int8``, ``kvlen`` not a multiple of 16384, ``topk``
  outside ``{512, 2048}``).

No tensor content is read.  The private metadata attribute protocol used by
both entry points lives at the end of this module so validation and metadata
view access share one contract module.
"""

from dataclasses import dataclass

from . import layout


def _torch():
    import torch

    return torch


def _require_int(value, name):
    if type(value) is not int:
        raise TypeError(f"{name} must be an int (bool is not accepted)")
    return value


def _check_npu_tensor(t, name, dtype, ndim, device=None, *, contiguous=True):
    torch = _torch()
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}")
    if t.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got {tuple(t.shape)}")
    dev = t.device
    if dev.type != "npu":
        raise ValueError(f"{name} must be on NPU")
    if device is not None and dev != device:
        raise ValueError(f"{name} must be on the same device as the other inputs")
    if contiguous and not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return dev


def validate_metadata_args(context_lens, block_table, indices, page_kv, qk_dtype, kvlen):
    """Validate metadata-builder arguments and return ``(device, rows)``."""
    torch = _torch()
    _require_int(page_kv, "page_kv")
    if page_kv not in layout.PAGE_KV_VALUES:
        raise ValueError("page_kv must be 64 or 128")
    if not isinstance(qk_dtype, torch.dtype):
        raise TypeError("qk_dtype must be a torch.dtype")
    if qk_dtype != torch.int8:
        raise NotImplementedError("QLI currently supports only qk_dtype=torch.int8 (packed FP4)")
    _require_int(kvlen, "kvlen")
    if kvlen <= 0:
        raise ValueError("kvlen must be a positive integer")
    if kvlen % page_kv:
        raise ValueError("kvlen must be a multiple of page_kv")
    if kvlen % layout.KVLEN_ALIGNMENT:
        raise NotImplementedError(f"QLI currently requires kvlen aligned to {layout.KVLEN_ALIGNMENT}")
    device = _check_npu_tensor(context_lens, "context_lens", torch.int32, 1)
    _check_npu_tensor(block_table, "block_table", torch.int32, 2, device=device)
    _check_npu_tensor(indices, "indices", torch.int32, 1, device=device)
    rows = context_lens.shape[0]
    if rows <= 0:
        raise ValueError("context_lens must have at least one row")
    if block_table.shape[0] != rows or indices.shape[0] != rows:
        raise ValueError("context_lens, block_table and indices must have the same row count T")
    expected_pages = kvlen // page_kv
    if block_table.shape[1] != expected_pages:
        raise ValueError(f"block_table columns must be kvlen // page_kv = {expected_pages}, got {block_table.shape[1]}")
    return device, rows


def validate_operator_args(q, kv_cache, weights, metadata, *, topk, return_value):
    """Validate the main operator inputs and return ``(q_data, q_sf, MetadataView)``.

    ``metadata`` must be the metadata Tensor returned by
    ``quant_lightning_indexer_metadata``; compatibility of its configuration
    with ``topk`` and the current layout constants is checked here as well.
    """
    torch = _torch()
    _require_int(topk, "topk")
    if topk not in layout.TOPK_RANGE:
        raise NotImplementedError(f"topk must be one of {layout.TOPK_RANGE}")
    if type(return_value) is not bool:
        raise TypeError("return_value must be bool")
    if not is_metadata(metadata, torch):
        raise TypeError("metadata must be returned by quant_lightning_indexer_metadata")
    view = read_metadata(metadata)
    config = view.config
    if len(config) != 9:
        raise TypeError("metadata must be returned by quant_lightning_indexer_metadata")
    (
        rows,
        max_pages,
        page_kv,
        qk_dtype,
        kvlen,
        block_size,
        candidate_capacity,
        _,
        topk_range,
    ) = config
    if view.page_kv != page_kv or view.qk_dtype != qk_dtype or view.kvlen != kvlen:
        raise ValueError("metadata configuration attributes are inconsistent")
    if (
        topk not in topk_range
        or block_size != layout.CANDIDATE_BLOCK_SIZE
        or (candidate_capacity != layout.CANDIDATE_CAPACITY)
    ):
        raise ValueError("metadata does not match the current QLI configuration")
    if not isinstance(q, (tuple, list)):
        raise TypeError("q must be a (q_data, q_sf) tuple")
    if len(q) != 2:
        raise ValueError("q must be a (q_data, q_sf) tuple")
    q_data, q_sf = q
    Tensor = torch.Tensor
    if not isinstance(q_data, Tensor):
        raise TypeError("q_data must be a Tensor")
    if q_data.dtype != torch.int8:
        raise ValueError("q_data must be torch.int8")
    device = q_data.device
    if device.type != "npu":
        raise ValueError("q_data must be on NPU")
    if metadata.device != device:
        raise ValueError("metadata must be on the same device as the other inputs")
    if not q_data.is_contiguous():
        raise ValueError("q_data must be contiguous")
    q_shape = q_data.shape
    if q_shape != (rows, 1, layout.QUERY_GROUPS, layout.PACKED_HEAD_DIM):
        raise ValueError(f"q_data must be int8 [T,1,32,64] with T={rows}, got {tuple(q_shape)}")
    if not isinstance(q_sf, Tensor):
        raise TypeError("q_sf must be a Tensor")
    if q_sf.dtype != torch.int16:
        raise ValueError("q_sf must be torch.int16")
    if q_sf.device != device:
        raise ValueError("q_sf must be on the same device as the other inputs")
    if not q_sf.is_contiguous():
        raise ValueError("q_sf must be contiguous")
    sf_shape = q_sf.shape
    if sf_shape != (rows, 1, layout.QUERY_GROUPS, 2):
        raise ValueError(f"q_sf must be int16 [T,1,32,2] with T={rows}, got {tuple(sf_shape)}")
    if not isinstance(weights, Tensor):
        raise TypeError("weights must be a Tensor")
    if weights.dtype != torch.bfloat16:
        raise ValueError("weights must be torch.bfloat16")
    if weights.device != device:
        raise ValueError("weights must be on the same device as the other inputs")
    if not weights.is_contiguous():
        raise ValueError("weights must be contiguous")
    w_shape = weights.shape
    if w_shape != (rows, layout.QUERY_GROUPS):
        raise ValueError(f"weights must be bfloat16 [T,32] with T={rows}, got {tuple(w_shape)}")
    if not isinstance(kv_cache, Tensor):
        raise TypeError("kv_cache must be a Tensor")
    if kv_cache.dtype != torch.uint8:
        raise ValueError("kv_cache must be torch.uint8")
    if kv_cache.device != device:
        raise ValueError("kv_cache must be on the same device as the other inputs")
    kv_shape = kv_cache.shape
    if len(kv_shape) != 4:
        raise ValueError(f"kv_cache must be 4-D, got {tuple(kv_shape)}")
    if kv_shape[1] != page_kv or kv_shape[2] != 1 or kv_shape[3] != 68:
        raise ValueError("kv_cache must be uint8 [P,page_kv,1,68] matching metadata")
    kv_strides = kv_cache.stride()
    if kv_strides[3] != 1 or kv_strides[1] != 68 or kv_strides[0] < page_kv * 68 or kv_strides[0] % 4 != 0:
        raise ValueError(
            "invalid kv_cache strides (require stride(3)==1, stride(1)==68, stride(0)>=page_kv*68, stride(0)%4==0)"
        )
    if kv_cache.data_ptr() % 4:
        raise ValueError("kv_cache data_ptr must be 4-byte aligned")
    # ``max_pages`` is part of the metadata configuration; no public check reads it.
    del max_pages
    return q_data, q_sf, view


ATTR_CONFIG = "_qli_config"
ATTR_CONTEXT_LENS = "_qli_context_lens"
ATTR_BLOCK_TABLE = "_qli_block_table"
ATTR_INDICES = "_qli_indices"
ATTR_PAGE_KV = "_qli_page_kv"
ATTR_QK_DTYPE = "_qli_qk_dtype"
ATTR_KVLEN = "_qli_kvlen"
ATTR_VISIBLE = "_qli_visible"
ATTR_COMPACT_LENS = "_qli_compact_lens"
ATTR_BLOCK_COUNTS = "_qli_block_counts"
ATTR_CHUNKS = "_qli_chunks"
ATTR_SCHEDULE = "_qli_schedule"
ATTR_SCHEDULES = "_qli_schedules"

ALL_ATTRIBUTES = (
    ATTR_CONFIG,
    ATTR_CONTEXT_LENS,
    ATTR_BLOCK_TABLE,
    ATTR_INDICES,
    ATTR_PAGE_KV,
    ATTR_QK_DTYPE,
    ATTR_KVLEN,
    ATTR_VISIBLE,
    ATTR_COMPACT_LENS,
    ATTR_BLOCK_COUNTS,
    ATTR_CHUNKS,
    ATTR_SCHEDULE,
    ATTR_SCHEDULES,
)


@dataclass(frozen=True)
class MetadataView:
    """Typed read-only view of the private metadata attribute protocol."""

    config: tuple
    context_lens: object
    block_table: object
    indices: object
    page_kv: int
    qk_dtype: object
    kvlen: int
    visible: object
    compact_lens: object
    block_counts: object
    chunks: tuple
    schedule: object
    schedules: tuple

    @property
    def rows(self):
        return int(self.config[0])

    @property
    def max_pages(self):
        return int(self.config[1])

    @property
    def block_size(self):
        return int(self.config[5])

    @property
    def candidate_capacity(self):
        return int(self.config[6])

    @property
    def topk_range(self):
        return self.config[8]


def is_metadata(value, torch):
    """Return whether ``value`` advertises the complete QLI metadata protocol."""
    return isinstance(value, torch.Tensor) and all(hasattr(value, attribute) for attribute in ALL_ATTRIBUTES)


def read_metadata(metadata):
    """Read the private protocol into a :class:`MetadataView`."""
    config = metadata._qli_config
    return MetadataView(
        config=config,
        context_lens=metadata._qli_context_lens,
        block_table=metadata._qli_block_table,
        indices=metadata._qli_indices,
        page_kv=metadata._qli_page_kv,
        qk_dtype=metadata._qli_qk_dtype,
        kvlen=metadata._qli_kvlen,
        visible=metadata._qli_visible,
        compact_lens=metadata._qli_compact_lens,
        block_counts=metadata._qli_block_counts,
        chunks=tuple(metadata._qli_chunks),
        schedule=metadata._qli_schedule,
        schedules=tuple(metadata._qli_schedules),
    )


def attach_metadata(
    metadata,
    *,
    config,
    context_lens,
    block_table,
    indices,
    page_kv,
    qk_dtype,
    kvlen,
    visible,
    compact_lens,
    block_counts,
    chunks,
    schedule,
    schedules,
):
    """Attach the private protocol attributes to the returned metadata Tensor."""
    metadata._qli_context_lens = context_lens
    metadata._qli_block_table = block_table
    metadata._qli_indices = indices
    metadata._qli_page_kv = page_kv
    metadata._qli_qk_dtype = qk_dtype
    metadata._qli_kvlen = kvlen
    metadata._qli_visible = visible
    metadata._qli_compact_lens = compact_lens
    metadata._qli_block_counts = block_counts
    metadata._qli_chunks = chunks
    metadata._qli_schedule = schedule
    metadata._qli_schedules = schedules
    metadata._qli_config = config
    return metadata
