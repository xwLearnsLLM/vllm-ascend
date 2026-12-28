"""Deterministic demand-fill examples and independent CPU expectations."""

from .operator import INPUT_NAMES, MUTATES_ARGS

OUTPUT_NAMES = MUTATES_ARGS
TOLERANCES = ()

CASE_PARAMETERS = (
    {"block": 1},
    {"block": 128, "routes": 14},
    {"block": 4096},
    {"evict": True, "routes": 14},
    {"evict": True, "routes": 1},
)


def make_inputs(torch, *, block=128, routes=4, evict=False):
    def ints(x):
        return torch.tensor(x, dtype=torch.int32)

    def full(*shape):
        return torch.full(shape, -1, dtype=torch.int32)

    depth = 128
    length = 4096 if evict else max(block, 128)
    pages = (length + block - 1) // block
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    inverse = full(1, pages + 1)
    inverse[0, 1:] = torch.arange(pages) * block
    tags = full(1, depth)
    src, dst = full(1, 32768), full(1, 32768)
    src[0, 0], dst[0, 0] = 0, 0
    scores = torch.zeros(1, length, dtype=torch.uint16)
    if evict:
        tags[0, 1:] = block + torch.arange(1, depth)
        scores[0, :depth] = torch.arange(depth, 0, -1).to(torch.uint16)
    expected = tags.clone()
    expected[0, 0] = block
    if evict:
        expected[0, -2:] = -1
    meta = ints([[0, depth, 1 if evict else depth, routes, length, length]])
    args = [
        meta,
        scores,
        src,
        dst,
        ints([1]),
        source,
        inverse,
        tags,
        full(1, depth),
        2 if evict else 0,
        3,
        block,
    ]
    # Empty slots are now scratch. Only the committed tags survive.
    return args, {"tags": expected}


def sample(torch, torch_npu, **configuration):
    args, expected = make_inputs(torch, **configuration)
    args = [torch_npu.npu_format_cast(x.npu(), 2) if isinstance(x, torch.Tensor) else x for x in args]
    return args, {}, expected


def verify_mutation(torch, args, expected):
    for name, want in expected.items():
        actual = args[INPUT_NAMES.index(name)].cpu()
        torch.testing.assert_close(actual, want, rtol=0, atol=0, msg=name)
    return (0.0,) * len(expected)
