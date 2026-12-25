from dataclasses import replace
from contextlib import contextmanager
from contextvars import ContextVar
from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner
from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import MAX_BATCH, STATUS_SHAPE

_status = ContextVar('pki_status', default=None)


@contextmanager
def validation_status(buffer):
    """Bind one private int32 device buffer of STATUS_SHAPE to a launch or capture."""
    token = _status.set(buffer)
    try:
        yield buffer
    finally:
        _status.reset(token)


def check_status(buffer):
    """Explicit synchronization point, only for use outside capture."""
    code = int(buffer.min().item())
    if code < 0:
        raise ValueError(
            {
                -2: 'invalid PKI length or plan',
                -3: 'invalid PKI page or capacity',
                -4: 'stale PKI metadata',
                -5: 'block_table required for PA metadata and forbidden for dense metadata',
            }.get(code, 'invalid PKI status')
        )


def admission(recipe, signature):
    s = signature.shapes
    if len(s) != 9 or s[-1] != (0,):
        return ('expected seven inputs, indices and an empty values tensor',)

    def expand(x, rank):
        return (1,) * (rank - len(x)) + x

    key = expand(s[1], 4)
    if not key[1]:
        key = (s[0][0] if len(s[0]) == 4 else 1, 1, 1, 128)
    shapes = (
        expand(s[0], 4),
        key,
        expand(s[2], 3),
        expand(s[3], 3),
        key[:-1],
        s[5] if len(s[5]) == 2 else (MAX_BATCH if len(s[0]) == 3 else s[0][0], 1),
        s[6],
        expand(s[7], 3),
        STATUS_SHAPE,
    )
    dtypes = signature.dtypes[:5] + ('int32',) * 4
    attrs = dict(signature.specializations)
    attrs['tensor_contiguity'] = '1' * 9
    return native_admission(
        recipe,
        replace(
            signature, shapes=shapes, dtypes=dtypes, physical_layouts=('ND',) * 9, specializations=tuple(attrs.items())
        ),
    )


def make_runner(module, spec, recipe):
    import torch
    import torch_npu

    native = package_tensor_runner(module, recipe, spec=spec)

    def nd(x):
        return x if torch_npu.get_npu_format(x) == 2 else torch_npu.npu_format_cast(x, 2)

    def run(q, k, weights, qs, ks, table, metadata, indices, values, **attrs):
        packed = q.ndim == 3
        b = MAX_BATCH if packed else q.shape[0]
        if packed:
            q, weights, qs, indices = (x.unsqueeze(0) for x in (q, weights, qs, indices))
            if table is None:
                k, ks = k.unsqueeze(0), ks.unsqueeze(0)
        if not k.numel():
            k = q.new_empty((q.shape[0], 1, 1, 128))
            ks = qs.new_empty(k.shape[:-1])
        if table is None:
            # Dense never reads the table. Keep this ABI placeholder in the
            # current allocation pool, not a device cache shared across graphs.
            table = indices.new_empty((b, 1))
        status = _status.get()
        if status is None:
            status = indices.new_empty(STATUS_SHAPE)
        elif (
            status.shape != STATUS_SHAPE
            or status.dtype != torch.int32
            or status.device != q.device
            or not status.is_contiguous()
        ):
            rows, words = STATUS_SHAPE
            raise ValueError(f'PKI status must be contiguous int32 [{rows},{words}] on query device')
        native(nd(q), nd(k), nd(weights), nd(qs), nd(ks), table, nd(metadata), indices, status, **attrs)

    return run
