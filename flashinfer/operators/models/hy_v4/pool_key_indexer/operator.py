from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

FP8 = 'float8_e4m3fn'
PLAN_WORDS = 2176
MAX_CORE_GROUPS = 36
STATUS_SHAPE = (MAX_CORE_GROUPS, 16)  # Private native output, including inactive groups.
MAX_BATCH = 256
MAX_ROWS = 32768  # Query tokens per request, including each TND segment.
MAX_POOLS = 262144  # Complete pools per request, including each segment of a packed key.
MAX_BLOCKS = 2**24
MAX_TABLE_WIDTH = 16384

# Compute mode: low byte holds tokens per pool. Empty dense keys use a
# one-pool ABI placeholder, so their logical capacity needs its own bit.
MODE_PAGED, MODE_PACKED, MODE_EMPTY_KEY = 1 << 8, 1 << 9, 1 << 10


def infer(arguments, layouts):
    a = arguments
    q, k, table = a['query'], a['key'], a['block_table']
    packed, pa = q.ndim == 3, table is not None
    if q.ndim != (3 if packed else 4) or q.shape[-2] not in (4, 8, 16, 32, 64) or q.shape[-1] != 128:
        raise ValueError('invalid query rank, Hq or D')
    if pa and table.ndim != 2:
        raise ValueError('expected rank-2 block_table')
    # Dense packed batch count is available only in the device plan.
    b = (table.shape[0] if pa else MAX_BATCH) if packed else q.shape[0]
    if not 1 <= b <= MAX_BATCH or not 1 <= q.shape[-3] <= MAX_ROWS * (b if packed else 1):
        raise ValueError(f'expected B 1..{MAX_BATCH} and Q 1..{MAX_ROWS} for BSND or 1..{MAX_ROWS}*B total for TND')
    if not 1 <= a['pool_size'] <= 128 or a['topk'] not in (512, 1024, 2048):
        raise ValueError('expected pool_size 1..128 and topk 512/1024/2048')
    if k.ndim != (3 if packed and not pa else 4) or k.shape[-2:] != (1, 128):
        raise ValueError('key must be single-head D128 with matching query layout; paged key requires block_table')
    if pa:
        if not 1 <= k.shape[0] <= MAX_BLOCKS or not 16 <= k.shape[1] <= 1024 or k.shape[1] % 16:
            raise ValueError('PA requires 1..2**24 physical blocks and 16-aligned block_size 16..1024')
        if not 1 <= table.shape[1] <= MAX_TABLE_WIDTH:
            raise ValueError(f'PA requires block_table width 1..{MAX_TABLE_WIDTH}')
    elif packed:
        if k.shape[0] > MAX_BATCH * MAX_POOLS:
            raise ValueError(f'TND key supports up to {MAX_BATCH * MAX_POOLS} pools total and {MAX_POOLS} per request')
    elif k.shape[0] != b or k.shape[1] > MAX_POOLS:
        raise ValueError(
            f'BSND key requires matching batch and 0..{MAX_POOLS} pools per request; PA requires block_table'
        )
    specs = dict(
        query=(q.shape, FP8),
        key=(k.shape, FP8),
        weights=(q.shape[:-1], 'float32'),
        query_dequant_scale=(q.shape[:-1], 'float32'),
        key_dequant_scale=(k.shape[:-1], 'float32'),
    )
    if pa:
        specs.update(block_table=((b, table.shape[1]), 'int32'))
    specs['metadata'] = ((PLAN_WORDS,), 'int32')
    for name, (shape, dtype) in specs.items():
        x = a[name]
        if (
            x is None
            or x.shape != shape
            or str(x.dtype) != 'torch.' + dtype
            or x.device != q.device
            or not x.is_contiguous()
        ):
            raise ValueError(f'expected contiguous {name} {shape} {dtype} on query device')
    names = ('query', 'key', 'weights', 'query_dequant_scale', 'key_dequant_scale', 'block_table')
    mode = a['pool_size'] | (MODE_PAGED if pa else 0) | (MODE_PACKED if packed else 0)
    if not k.numel():
        mode |= MODE_EMPTY_KEY
    return Invocation(
        tuple(a[n] for n in (*names, 'metadata')),
        (OutputSpec((*q.shape[:-2], a['topk']), 'int32', q.device), OutputSpec((0,), 'float32', q.device)),
        {'mode': mode, 'topk': a['topk']},
        InferenceSpec(compute_dtype=FP8),
    )


OPERATOR = OperatorDefinition(
    name='pool_key_indexer',
    domain='hy_v4',
    model='hy_v4',
    op='hy_v4.pool_key_indexer',
    schema=(
        '(Tensor query, Tensor key, Tensor weights, Tensor query_dequant_scale, Tensor key_dequant_scale, '
        'int topk, int pool_size, Tensor metadata, *, Tensor? block_table=None) -> (Tensor, Tensor)'
    ),
    output_names=('sparse_indices', 'sparse_values'),
    infer=infer,
    tensor_shapes=(('B', 'S', 'H', 'D'), ('N', 'K', 'V', 'D')),
    description=(
        'Select HY V4 token indices on A5. Pass metadata by position or keyword as a required non-None Tensor '
        'returned by flashinfer.hy_v4.pool_key_indexer_metadata with matching topk and pool_size. '
        f'Queries support up to {MAX_ROWS} tokens per request (up to {MAX_ROWS}*B total for TND). '
        f'Keys support 0..{MAX_POOLS} complete pools per request (up to 2**26 total for TND). '
        f'Pass block_table only for paged keys, with width 1..{MAX_TABLE_WIDTH} and up to 2**24 physical blocks. '
        'The BSND FP8 model path uses Hq=16, D=128, one key head, pool_size=4 and topk=2048. '
        f'For B=1..{MAX_BATCH}, paged keys are fast-kernel candidates at any valid S1 and can mix decode lengths '
        'of 1..8 rows without extra query padding. Each request must fit its page table. '
        'Dense BSND is a fast-kernel candidate at S1>=8.'
    ),
)
