"""Deterministic demand-fill examples and independent CPU expectations."""

from .operator import INPUT_NAMES, MUTATES_ARGS

OUTPUT_NAMES = MUTATES_ARGS
TOLERANCES = ()

CASE_PARAMETERS = (
    {"block": 1, "null": -1},
    {"block": 128, "routes": 14},
    {"block": 4096, "null": -1, "routes": 5},
    {"block": 128, "reuse": True},
)


def make_inputs(torch, *, block=128, null=0, routes=1, reuse=False):
    def ints(x):
        return torch.tensor(x, dtype=torch.int32)

    def full(*shape):
        return torch.full(shape, -9, dtype=torch.int32)

    depth = max(block, 128)
    pitch = max(block * 2, 128)
    length = block + routes
    # The final page is resident. Physical page 1 is offloaded.
    args = [
        ints([0, routes]),
        ints([0] * routes),
        ints([length]),
        ints([0]),
        ints([[1, 0]]),
        ints([[null, 3]]),
        ints([[5]]),
        full(3, 1, 2),
        full(1),
        full(1),
        full(1, depth).fill_(-1),
        full(1, 3),
        full(1, pitch).short(),
        full(1, depth),
        full(1, 6),
        2,
        block,
        null,
        full(1, depth + 3).fill_(-1) if reuse else None,
    ]
    tags = full(1, depth).fill_(-1)
    slots = full(1, pitch).short()
    slots[0, :block] = -2
    slots[0, block:length] = -1
    if reuse:
        args[10][0, 0] = block
        tags[0, 0] = block
        slots[0, 0] = 0
    free = full(1, depth)
    free[0, : block - int(reuse)] = torch.arange(int(reuse), block)
    expected = [
        ints([[[1, 0]], [[null, 6]], [[10, null]]]),
        ints([1]),
        ints([routes]),
        tags,
        ints([[-1, 0, -1]]),
        slots,
        free,
        ints([[0, block, block - int(reuse), routes, length, block]]),
    ]
    result = dict(zip(MUTATES_ARGS[:-1], expected, strict=True))
    if reuse:
        result["projection_state"] = torch.cat((ints([[1, length, 0]]), tags), dim=1)
    return args, result


def sample(torch, torch_npu, **configuration):
    args, expected = make_inputs(torch, **configuration)
    args = [torch_npu.npu_format_cast(x.npu(), 2) if isinstance(x, torch.Tensor) else x for x in args]
    return args, {}, expected


def verify_mutation(torch, args, expected):
    for name, want in expected.items():
        actual = args[-1 if name == "projection_state" else INPUT_NAMES.index(name)].cpu()
        torch.testing.assert_close(actual, want, rtol=0, atol=0, msg=name)
    return (0.0,) * len(expected)
