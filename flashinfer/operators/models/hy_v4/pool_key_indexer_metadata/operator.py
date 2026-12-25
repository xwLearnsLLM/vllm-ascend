from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import MAX_BATCH, MAX_POOLS, MAX_ROWS, PLAN_WORDS
from flashinfer.runtime import InferenceSpec

# Metadata length_mask ABI, mirrored in common/pool_key_indexer_plan.h.
HEAD_COUNTS = (4, 8, 16, 32, 64)
HAS_QUERY, HAS_KEY, GENERAL, PACKED, PAGED = 1, 2, 4, 8, 16
POOL_SHIFT, SLOT_SHIFT, HEAD_SHIFT = 5, 13, 25
UNKNOWN_ROWS, UNKNOWN_POOLS = 1 << 28, 1 << 29
LAUNCH_ROWS = 8  # Dense fast schedules require at least one full block in a request.


def infer(arguments, layouts):
    a = arguments
    tail = a['pool_tail_k']
    if tail is None or tail.ndim != 1:
        raise ValueError('pool_tail_k must be a vector')
    b, p = tail.numel(), a['pool_size']
    rows = MAX_ROWS if a['max_seqlen_q'] is None else a['max_seqlen_q']
    cap = MAX_POOLS if a['max_seqlen_k'] is None else a['max_seqlen_k']
    if not (1 <= b <= MAX_BATCH and 0 <= cap <= MAX_POOLS and 1 <= rows <= MAX_ROWS):
        raise ValueError(
            f'expected batch_size 1..{MAX_BATCH}, max_seqlen_q 1..{MAX_ROWS} tokens, max_seqlen_k 0..{MAX_POOLS} pools'
        )
    if not 1 <= p <= 128 or a['topk'] not in (512, 1024, 2048):
        raise ValueError('expected pool_size 1..128 and topk 512/1024/2048')
    if a['num_heads_q'] not in HEAD_COUNTS:
        raise ValueError('invalid num_heads_q')
    packed = a['layout_q'] == 'TND'
    pa = a['layout_k'] == 'PA_BBND'
    if a['layout_q'] not in ('BSND', 'TND') or a['layout_k'] not in (None, 'PA_BBND', a['layout_q']):
        raise ValueError('layout_q must be BSND or TND; layout_k must match layout_q or be PA_BBND')

    def length(side, cumulative):
        cu, used = a['cu_seqlens_' + side], a['seqused_' + side]
        if not cumulative:
            if cu is not None:
                raise ValueError(f'cu_seqlens_{side} requires TND; use seqused_{side} instead')
            return used
        if used is not None or cu is None or cu.shape != (b + 1,):
            raise ValueError(f'TND requires cu_seqlens_{side} [B+1] and forbids seqused_{side}')
        return cu

    q, k = length('q', packed), length('k', packed and not pa)
    if pa and k is None:
        raise ValueError('PA requires seqused_k in complete pools')
    for side, vector in [('q', q), ('k', k)]:
        if vector is None and a['max_seqlen_' + side] is None:
            raise ValueError(f'BSND requires seqused_{side} or max_seqlen_{side}')
    for name, x in [
        ('cu_seqlens_q' if packed else 'seqused_q', q),
        ('cu_seqlens_k' if packed and not pa else 'seqused_k', k),
        ('pool_tail_k', tail),
    ]:
        size = b + int(name.startswith('cu_seqlens_'))
        if x is not None and (
            tuple(x.shape) != (size,)
            or str(x.dtype) not in ('torch.int32', 'torch.int64')
            or x.device != tail.device
            or not x.is_contiguous()
        ):
            raise ValueError(f'expected contiguous {name} int32/int64 [{size}] on tail device')
    # Missing vectors alias the mandatory residual; the device never reads those slots.
    inputs = (tail if q is None else q, tail if k is None else k, tail)
    # This is eligibility only: the device picks General, a packed fast schedule, or v7.
    # Unknown max_seqlen_q uses MAX_ROWS here and retains the UNKNOWN_ROWS bit below.
    model = not packed and p == 4 and a['topk'] == 2048 and a['num_heads_q'] == 16
    fast_candidate = model and (pa or rows >= LAUNCH_ROWS)
    flags = (HAS_QUERY if q is not None else 0) | (HAS_KEY if k is not None else 0)
    flags |= (PACKED if packed else 0) | (PAGED if pa else 0)
    if not fast_candidate:
        pool_slots = a['topk'] // p
        flags |= GENERAL | (p << POOL_SHIFT) | (pool_slots << SLOT_SHIFT)
    flags |= HEAD_COUNTS.index(a['num_heads_q']) << HEAD_SHIFT
    if a['max_seqlen_q'] is None:
        flags |= UNKNOWN_ROWS
    if a['max_seqlen_k'] is None:
        flags |= UNKNOWN_POOLS
    attrs = dict(max_seqlen_q=rows, max_seqlen_k=cap, length_mask=flags)
    return Invocation(
        inputs,
        (OutputSpec((PLAN_WORDS,), 'int32', tail.device),),
        attrs,
        InferenceSpec(compute_dtype=str(tail.dtype).removeprefix('torch.')),
    )


OPERATOR = OperatorDefinition(
    name='pool_key_indexer_metadata',
    domain='hy_v4',
    model='hy_v4',
    op='hy_v4.pool_key_indexer_metadata',
    schema=(
        '(int num_heads_q, int topk, int pool_size, Tensor pool_tail_k, *, '
        'Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, '
        'Tensor? seqused_k=None, int? max_seqlen_q=None, int? max_seqlen_k=None, '
        'str layout_q="BSND", str? layout_k=None) -> Tensor'
    ),
    output_names=('plan',),
    infer=infer,
    tensor_shapes=(('Q',), ('K',), ('B',), ('P',)),
    description=(
        'Build the HY V4 pool indexer schedule on A5. Pass pool_tail_k by position or keyword as a required '
        'non-None Tensor of shape [B] (int32 or int64). Pass zeros for complete pools. '
        'topk counts tokens; pool_size is the number of tokens per pool. '
        f'max_seqlen_q (1..{MAX_ROWS}) bounds query tokens per request or TND segment. '
        f'If omitted, provide seqused_q or cu_seqlens_q; the per-request limit is {MAX_ROWS}. '
        f'max_seqlen_k limits complete pools per request to 0..{MAX_POOLS}, including each TND segment. '
        f'If omitted, provide seqused_k or cu_seqlens_k; the per-request limit is {MAX_POOLS}. '
        'PA_BBND always requires seqused_k in complete pools. Use seqused_q for mixed or padded BSND lengths. '
        'If supplied, max_seqlen_q must match the physical BSND query length. '
        'The device selects the schedule from the active query lengths and pool counts.'
    ),
)
