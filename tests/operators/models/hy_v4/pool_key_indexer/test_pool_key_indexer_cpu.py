"""Host-only wire contracts. Run without torch_npu, AOT, or a visible device."""

from bisect import bisect_right
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import PLAN_WORDS, STATUS_SHAPE
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import golden
from tests.operators.models.hy_v4.pool_key_indexer._support import expected_core_groups


def test_core_groups_uses_both_device_limits_or_runner_override(monkeypatch):
    monkeypatch.delenv('PKI_TEST_CORE_GROUPS', raising=False)
    props = SimpleNamespace(cube_core_num=36, vector_core_num=57)

    def get_device_properties(device):
        assert device == 3
        return props

    runtime = SimpleNamespace(npu=SimpleNamespace(get_device_properties=get_device_properties))
    assert expected_core_groups(runtime, 3) == 28
    props.cube_core_num = 26
    assert expected_core_groups(runtime, 3) == 26
    props.cube_core_num, props.vector_core_num = 40, 80
    assert expected_core_groups(runtime, 3) == 36
    for cube, vector, want in [(40, 67, 33), (35, 80, 35), (36, 71, 35)]:
        props.cube_core_num, props.vector_core_num = cube, vector
        assert expected_core_groups(runtime, 3) == want
    for cores in (18, 28, 32, 33, 35, 36):
        monkeypatch.setenv('PKI_TEST_CORE_GROUPS', str(cores))
        assert expected_core_groups(None, None) == cores  # Does not require a device query.
    for invalid in ('0', '37', 'wide'):
        monkeypatch.setenv('PKI_TEST_CORE_GROUPS', invalid)
        with pytest.raises(ValueError, match='PKI_TEST_CORE_GROUPS'):
            expected_core_groups(None, None)


def test_status_is_private_to_native_recipe_and_admission():
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.implementation import IMPLEMENTATION
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import admission
    from flashinfer.runtime.signature import InputSignature

    root = Path(__file__).resolve().parents[5]
    recipe = IMPLEMENTATION.prepare_outputs(root)['recipe']
    binding_status = IMPLEMENTATION.native.tensors[-1]
    assert (binding_status.name, binding_status.role, binding_status.dtype, binding_status.shape) == (
        'status',
        'output',
        'int32',
        (36, 16),
    )
    assert recipe.tensor_parameters[-1] == binding_status
    assert recipe.tensor_parameters[6].shape == (PLAN_WORDS,) == (2176,)
    assert IMPLEMENTATION.operator.output_names == ('sparse_indices', 'sparse_values')
    signature = InputSignature(
        op=IMPLEMENTATION.op,
        shapes=(
            (1, 6, 16, 128),
            (1, 128, 1, 128),
            (1, 6, 16),
            (1, 6, 16),
            (1, 128, 1),
            (),
            (2176,),
            (1, 6, 2048),
            (0,),
        ),
        dtypes=('float8_e4m3fn',) * 2 + ('float32',) * 3 + ('none', 'int32', 'int32', 'float32'),
    )
    assert admission(recipe, signature) == ()
    old_status = replace(binding_status, shape=(32, 16))
    old_recipe = replace(recipe, tensor_parameters=(*recipe.tensor_parameters[:-1], old_status))
    assert 'status' in admission(old_recipe, signature)[0]


def test_runner_status_context_allocates_and_checks_full_native_shape(monkeypatch):
    from flashinfer.ascendc.models.hy_v4.pool_key_indexer import runner

    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(get_npu_format=lambda _: 2))
    seen = []
    monkeypatch.setattr(runner, 'package_tensor_runner', lambda *a, **kw: lambda *args: seen.append(args[-1]))
    call = runner.make_runner(None, None, None)
    q = torch.empty((1, 1, 4, 128), dtype=torch.float8_e4m3fn)
    k = q[:, :, :1]
    w = torch.ones(q.shape[:-1])
    plan = torch.empty(PLAN_WORDS, dtype=torch.int32)
    args = q, k, w, w, w[:, :, :1], None, plan, plan.new_empty((1, 1, 512)), w.new_empty(0)
    call(*args)
    assert seen[-1].shape == STATUS_SHAPE and seen[-1].dtype == torch.int32

    status = plan.new_zeros(STATUS_SHAPE)
    with runner.validation_status(status) as bound:
        for invalid in (plan.new_empty((32, 16)), status.float(), plan.new_empty((16, 36)).T, status.to('meta')):
            with runner.validation_status(invalid), pytest.raises(ValueError, match=r'PKI status.*\[36,16\]'):
                call(*args)
        call(*args)
        assert seen[-1] is bound is status
    assert len(seen) == 2
    call(*args)
    assert seen[-1] is not status
    status[-1, 0] = -3
    with pytest.raises(ValueError, match='page or capacity'):
        runner.check_status(status)


@pytest.mark.parametrize(
    'cores,rows,pools,version,count,tile',
    [
        (18, 32288, 8192, 6, 256, 128),
        (28, 4096, 2048, 6, 140, 32),
        (28, 32288, 8192, 6, 256, 128),
        (28, 32296, 8192, 7, 4037, 8),
        (28, 32768, 8192, 7, 4096, 8),
        (32, 32768, 8192, 6, 256, 128),
        (36, 4096, 2048, 9, 144, 32),  # 512 launches; pack 2 would require 260 entries.
        # At pack 16, 33/34/35/36 cores spend 231/238/245/252 entries on balanced
        # launches. The other 25/18/11/4 entries give each of those cores one extra launch.
        (33, 29768, 8192, 9, 256, 128),
        (33, 29776, 8192, 7, 3722, 8),
        (34, 30615, 8192, 9, 256, 128),
        (34, 30616, 8192, 7, 3827, 8),
        (35, 31448, 8192, 9, 256, 128),
        (35, 31456, 8192, 7, 3932, 8),
        (36, 32295, 8192, 9, 256, 128),  # Seven remaining rows run outside the table.
        (36, 32296, 8192, 7, 4037, 8),
    ],
)
def test_prefill_wire_capacity_and_exact_row_cover(cores, rows, pools, version, count, tile):
    # C=28, Q4096: 8 groups own 19 launches and 20 own 18; pack 2 needs 260 entries.
    # At pack 16, 252 entries fit 28*144 launches, with up to four extra entries.
    words = golden(torch, torch.tensor([[rows, pools, 0]]), pools, core_groups=cores)
    assert words[:5].tolist() == [version, 0, cores, 1, count]
    assert words[12].item() == tile
    if version == 7:
        assert words[16].item() == count
        assert words[2064:2066].tolist() == [pools + 1, rows]
        assert not words[24:2064].any() and not words[2066:].any()
        return

    prefix = words[80 : 81 + cores].tolist()
    assert prefix[0] == 0 and prefix[-1] == count
    cap = 117 if version == 9 else 113
    assert not words[81 + cores : cap].any()
    assert words[cap : cap + 5].tolist() == [pools + 1, 0x48595032, rows, 0, 0]
    assert not words[24:80].any() and not words[cap + 5 : 128].any()
    tasks = words[128:].reshape(-1, 8)
    assert not tasks[count:].any()
    assigned = []
    start = 4 * pools - rows
    for lo, hi in zip(prefix[:-1], prefix[1:], strict=True):
        assert lo < hi
        for req, first, nrows, stride, last, split, merge, policy in tasks[lo:hi].tolist():
            assert (req, split, merge) == (0, 0, -1)
            step = stride or 8 * cores
            assert 0 < nrows <= tile and nrows % 8 == 0
            task_rows = [first + step * i for i in range(nrows // 8)]
            visible = [(start + r + 7) // 4 for r in task_rows]
            assert last == visible[-1]
            assert policy & 0xFFFFFFFF == sum(((g > 6144) + (g > 9216)) << (2 * i) for i, g in enumerate(visible))
            assigned.extend(task_rows)
    assert sorted(assigned) == list(range(0, rows - rows % 8, 8))


@pytest.mark.parametrize(
    'cores,version,desc_end,cap', [(32, 6, 72, 113), (33, 9, 78, 117), (35, 9, 78, 117), (36, 9, 78, 117)]
)
def test_prefill_wire_wave_descriptors_and_last_prefix(cores, version, desc_end, cap):
    spare = cores // 4
    rows = 8 * (cores + spare) + 5
    start = 4 * 65536 + 3 - rows
    words = golden(torch, torch.tensor([[rows, 65536, 3]]), 65536, core_groups=cores)
    assert words[:5].tolist() == [version, 0, cores, 1, cores]
    assert words[cap : cap + 5].tolist() == [65537, 0x48595032, rows, 4, 8 * spare]
    assert words[80 : 81 + cores].tolist() == list(range(cores + 1))
    assert not words[81 + cores : cap].any() and not words[cap + 5 : 128].any()
    assert not words[desc_end:80].any()
    desc = words[24:desc_end].view(torch.uint16).view(-1, 3)
    tags = desc.view(torch.uint8)[:, 4:]
    assert tags[:cores, 1].tolist() == list(range(0, 2 * cores, 2))
    assert not desc[cores:].any()
    for i in range(spare):
        own = slice(4 * i, 4 * i + 4)
        end = (start + 8 * i + 7) // 4
        stride = end // 512 * 128
        assert tags[own, 0].tolist() == [8 * i] * 4
        assert desc[own, :2].tolist() == [[i * stride, stride] for i in range(3)] + [[3 * stride, end - 3 * stride]]
    assert not desc[4 * spare : cores, :2].any()
    tasks = words[128:].view(256, 8)
    assert tasks[:cores, 1:4].tolist() == [[8 * (spare + i), 8, 0] for i in range(cores)]
    assert not tasks[cores:].any()


def test_v9_wave_can_make_a_previously_full_task_table_fit():
    rows = 32296  # 4037 launches: 36*112 regular, plus five that can shard over 35 groups.
    words = golden(torch, torch.tensor([[rows, 65536, 0]]), 65536, core_groups=36)
    assert words[:5].tolist() == [9, 0, 36, 1, 252]
    assert words[116:122].tolist() == [252, 65537, 0x48595032, rows, 7, 40]
    assert words[128:132].tolist() == [0, 40, 128, 0]
    # With G=8192 the same Q falls back to v7 (tested above); G=65537
    # bypasses wave packing even though each core's launches could fit.
    long = golden(torch, torch.tensor([[rows, 65537, 0]]), 65537, core_groups=36)
    assert long[:5].tolist() == [7, 0, 36, 1, 4037]
    assert long[2064:2066].tolist() == [65538, rows] and not long[24:2064].any()


def test_v9_preserves_policy_for_launch_16_and_clears_unused_tasks():
    # Scheduling without skew or a wave means the last launch of core 35
    # ends at G-1; through the preceding launch it is still in the wide window.
    rows, pools = 32256, 9218
    words = golden(torch, torch.tensor([[rows, pools, 0]]), pools, core_groups=36)
    assert words[:5].tolist() == [9, 0, 36, 1, 252] and words[12].item() == 128
    assert words[117:122].tolist() == [9219, 0x48595032, rows, 0, 0]
    assert words[115:117].tolist() == [245, 252]
    tasks = words[128:].view(256, 8)
    # Each group has exactly 112 launches, so there is no skew and the
    # implicit row step is 288.
    assert tasks[251, :7].tolist() == [0, rows - 16 * 288 + 280, 128, 0, 9217, 0, -1]
    assert tasks[251, 7].item() & 0xFFFFFFFF == 0x95555555
    assert not tasks[252:].any()


@pytest.mark.parametrize(
    'cores,batch,pools,mode',
    [
        (23, 6, 4097, 'direct'),
        (24, 6, 4097, 'wave'),
        (27, 7, 4097, 'direct'),
        (28, 7, 4097, 'wave'),
        (23, 8, 65536, 'direct'),
        (24, 8, 65536, 'compact'),
        (28, 8, 65536, 'balanced'),
        (28, 8, 65537, 'balanced'),
        (32, 8, 65537, 'wave'),
        (28, 29, 4097, 'direct'),
        (18, 8, 8192, 'direct'),
        (36, 8, 6143, 'compact'),
        (36, 6, 4097, 'wave'),
        (35, 7, 4097, 'wave'),
        (33, 8, 65537, 'wave'),
        (36, 36, 4097, 'direct'),
        (36, 37, 4097, 'direct'),
    ],
)
def test_q6_wire_boundaries(cores, batch, pools, mode):
    words = golden(torch, torch.tensor([[6, pools, 3]] * batch), pools, core_groups=cores)
    if mode == 'balanced':
        assert words[:5].tolist() == [6, 0, 28, 8, 28]
        assert words[12:16].tolist() == [6, 256, 2, 6]
        assert words[23:80:8].tolist() == [4] * 4 + [3] * 4
        assert not words[80:2064].any() and words[2064].item() == pools + 1
        return
    if mode == 'direct':
        assert words[:5].tolist() == [6, 0, cores, batch, batch]
        assert words[12:16].tolist() == [6, 256, 1, 6]
        assert words[2064].item() == pools + 1
        assert words[16 : 16 + batch * 8 : 8].tolist() == list(range(0, batch * 6, 6))
        slack = words[16 + batch * 8 : 2064].clone()
        if batch == 8 and pools <= 65536:
            assert words[113].item() == pools + 1  # The legacy capacity copy is retained.
            slack[113 - (16 + batch * 8)] = 0
        assert not slack.any() and not words[2065:].any()
        return

    assert words[113].item() == pools + 1
    tasks = words[128:384].reshape(32, 8)
    if mode == 'compact':
        assert words[:5].tolist() == [6, 0, 24, batch, 24]
        assert words[12:16].tolist() == [2, 256, 0, 6]
        assert words[80:105].tolist() == list(range(25)) and not words[105:113].any()
        assert tasks[:24, :3].tolist() == [[b, r, 2] for b in range(8) for r in (0, 2, 4)]
        assert not tasks[24:].any()
    else:
        assert words[:5].tolist() == [6, 0, cores, batch, 32]
        assert words[12:16].tolist() == [6, 256, 0, 6]
        assert tasks[: 4 * batch, 5:].tolist() == [
            [4, 2 * j if j < 3 else -1, j] for _ in range(batch) for j in range(4)
        ]
        assert not tasks[4 * batch :].any()


@pytest.mark.parametrize('cores', [33, 35, 36])
def test_v6_legacy_shards_and_partners_stay_in_32_slots(cores):
    for pools, base, cap in (([512] * 4 + [12288] * 4, 128, 113), ([1, 511, 2048, 2049] + [32768] * 12, 144, 400)):
        lengths = torch.tensor([[6, g, 0] for g in pools])
        legacy = golden(torch, lengths, max(pools), core_groups=32)
        wide = golden(torch, lengths, max(pools), core_groups=cores)
        assert wide[:5].tolist() == [6, 0, cores, len(pools), 32]
        assert wide[cap].item() == max(pools) + 1
        assert wide[base : base + 32 * 8].view(32, 8)[-1, 5] > 0
        assert torch.equal(wide[3:], legacy[3:])
        if len(pools) == 16:
            assert wide[401:417].tolist() == [2] + [0] * 15
            assert not wide[417:].any()


def test_balanced_decode_spends_groups_on_the_longest_requests():
    pools = [511, 513, 2048, 4097, 8192, 32768, 33231, 33282] * 2
    lengths = torch.tensor([[6, g, i % 4] for i, g in enumerate(pools)])
    plan = golden(torch, lengths, max(pools), core_groups=28)
    assert plan[:5].tolist() == [6, 0, 28, 16, 28]
    assert plan[12:16].tolist() == [6, 256, 2, 6]
    assert plan[23:144:8].tolist() == [1, 1, 1, 1, 1, 3, 3, 3] * 2
    assert plan[2064].item() == 33283 and not plan[144:2064].any()


@pytest.mark.parametrize(
    'cores,version,base,end', [(18, 5, 2080, 2176), (28, 5, 2080, 2176), (32, 5, 2080, 2176), (36, 8, 2064, 2172)]
)
def test_general_wire_row_advance_below_and_at_pair_boundary(cores, version, base, end):
    for rows, group in ((2 * cores - 2, 1), (2 * cores, 2), (2 * cores + 1, 1)):
        words = golden(
            torch,
            torch.tensor([[rows, 600, 0]]),
            core_groups=cores,
            options=dict(num_heads_q=8, max_seqlen_q=rows, max_seqlen_k=600),
        )
        assert words[:2].tolist() == [version, 0] and words[14:16].tolist() == [group * cores, 0]
        assert words[9].item() == (cores if version == 8 else 0)
        jobs = words[base:end].reshape(-1, 3)
        assert jobs[:cores, 0].tolist() == list(range(0, group * cores, group))
        assert not jobs[cores:].any() and not jobs[:, 1:].any() and not words[end:].any()
        if version == 5:
            assert not words[2064:2080].any()


@pytest.mark.parametrize('cores,parts', [(18, 4), (28, 4), (32, 8), (36, 8)])
def test_general_packed_split_merge_and_idle_jobs(cores, parts):
    # Eight tokens per pool leave room for eight lists in the output row.
    words = golden(
        torch,
        torch.tensor([[1, 65536, 0], [0, 0, 0], [1, 65536, 1], [1, 65536, 3]]),
        core_groups=cores,
        options=dict(layout_q='TND', max_seqlen_q=1, max_seqlen_k=65536, topk=1024, pool_size=8),
    )
    assert words[:7].tolist() == [8 if cores == 36 else 5, 0, 1048847, 4, 3, 196608, 16]
    assert words[14:16].tolist() == [cores, 1]
    records = words[16:48].view(4, 8)
    assert records[:, :4].tolist() == [
        [0, 0, 1, 65536],
        [1, 65536, 0, 0],
        [1, 65536, 1, 65536],
        [2, 131072, 1, 65536],
    ]
    split = [parts, 128, 65536 // parts]
    assert records[:, 5:].tolist() == [split, [1, 128, 0], split, split]
    base = 2064 if cores == 36 else 2080
    jobs = words[base : base + 3 * cores].view(-1, 3).tolist()
    # Three rows spread each part over three consecutive groups, skipping the empty TND request.
    assert jobs[:3] == [[r, 0, parts] for r in range(3)]
    assert jobs[3 : 3 * parts] == [[r, p, 0] for p in range(1, parts) for r in range(3)]
    assert jobs[3 * parts :] == [[3, i // 3, 0] for i in range(3 * parts, cores)]
    assert not words[base + 3 * cores :].any()


@pytest.mark.parametrize('cores', [33, 35, 36])
@pytest.mark.parametrize('batch', [36, 37, 255, 256])
def test_v8_wire_last_job_and_full_batch_records(cores, batch):
    rows = 1 if batch < 255 else 2
    records = torch.tensor([[rows, 16, b % 4] for b in range(batch)])
    opts = dict(num_heads_q=8, topk=512, max_seqlen_q=rows, max_seqlen_k=16)
    words = golden(torch, records, core_groups=cores, options=opts)
    assert words.dtype == torch.int32 and len(words) == 2176
    assert words[:10].tolist() == [8, 0, 1048708, batch, batch * rows, batch * 16, 8, rows, 17, cores]
    assert words[14:16].tolist() == [cores * rows, 0]
    last = 16 + 8 * (batch - 1)
    assert words[last : last + 8].tolist() == [
        rows * (batch - 1),
        16 * (batch - 1),
        rows,
        16,
        64 + (batch - 1) % 4 - rows,
        1,
        128,
        0,
    ]
    assert not words[last + 8 : 2064].any()
    jobs = words[2064:2172].view(36, 3)
    assert jobs[cores - 1].tolist() == [(cores - 1) * rows, 0, 0]
    assert not jobs[cores:].any() and not words[2172:].any()
    advance = words[14].item()
    assert not jobs[:, 1:].any()
    visited = [
        r + j for first in jobs[:cores, 0].tolist() for r in range(first, batch * rows, advance) for j in range(rows)
    ]
    assert sorted(visited) == list(range(batch * rows))

    # The legacy offset is inside the v8 array and not aligned to a v8 job.
    # Treating v8 as v5 would read part words as firstRow and lose ownership.
    assert not words[2080:].view(32, 3)[:, 0].any()
    legacy = golden(torch, records, core_groups=32, options=opts)
    assert legacy[:2].tolist() == [5, 0] and legacy[9].item() == 0
    assert torch.equal(words[16:2064], legacy[16:2064])
    assert not legacy[2064:2080].any()
    assert legacy[2080:].view(32, 3)[:, 0].tolist() == list(range(0, 32 * rows, rows))


@pytest.mark.parametrize('cores', [18, 28, 32, 36])
def test_v7_wire_round_robin_core_and_lane_coverage(cores):
    lengths = [8] * cores + [9]
    words = golden(torch, torch.tensor([[q, 4, b % 4] for b, q in enumerate(lengths)]), 4, core_groups=cores)
    assert words[:5].tolist() == [7, 0, cores, cores + 1, cores + 2]
    assert words[14].item() == 3
    ends = words[16 : 16 + 8 * len(lengths) : 8].tolist()
    assert ends == list(range(1, cores + 1)) + [cores + 2]
    live = []
    for lane in range(2 * words[2].item()):
        for block in range(lane // 2, ends[-1], words[2].item()):
            req = bisect_right(ends, block)
            row = 8 * (block - (ends[req - 1] if req else 0)) + 4 * (lane % 2)
            live.extend((req, i) for i in range(row, min(row + 4, lengths[req])))
    assert sorted(live) == [(b, r) for b, n in enumerate(lengths) for r in range(n)]
