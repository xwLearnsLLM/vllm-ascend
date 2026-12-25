import os

from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import MAX_CORE_GROUPS
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.cases import (
    BALANCED_CORE_GROUPS,
    BALANCED_DECODE,
    FAST_VERSION,
    GENERAL_VERSION,
    GENERAL_WIDE_VERSION,
    LEGACY_CORE_SLOTS,
    LEGACY_MAX_POOLS,
    PREFILL_WIDE_VERSION,
    device_core_groups,
)


def expected_core_groups(torch_npu, device):
    """Select test expectations only; the native host always queries its platform."""
    override = os.environ.get('PKI_TEST_CORE_GROUPS')
    if override is None:
        return device_core_groups(torch_npu, device)
    try:
        cores = int(override)
    except ValueError:
        cores = 0
    if not 1 <= cores <= MAX_CORE_GROUPS:
        raise ValueError(f'PKI_TEST_CORE_GROUPS must be an integer in [1, {MAX_CORE_GROUPS}]')
    return cores


def general_version(cores):
    return GENERAL_VERSION if cores <= LEGACY_CORE_SLOTS else GENERAL_WIDE_VERSION


def prefill_version(cores):
    """Version for dense B1 cases whose launches fit in the task table."""
    return FAST_VERSION if cores <= LEGACY_CORE_SLOTS else PREFILL_WIDE_VERSION


def assert_q6_header(words, batch, longest, cores):
    """Check the v6 header independently of the plan used by the consumer."""
    if batch in (8, 16) and cores == BALANCED_CORE_GROUPS and longest >= 6144:
        assignments = words[23 : 16 + 8 * batch : 8]
        count, tasks, tile, direct = cores, assignments.sum().item(), 6, BALANCED_DECODE
        assert batch <= tasks <= cores and bool(((assignments >= 1) & (assignments <= 8)).all())
        assert not words[16 + 8 * batch : 2064].any() and not words[2065:].any()
    elif batch == 8 and 24 <= cores and longest <= LEGACY_MAX_POOLS and (cores < LEGACY_CORE_SLOTS or longest < 6144):
        count, tasks, tile, direct = 24, 24, 2, 0
    elif (6 <= batch <= 8 and 4 * batch <= cores) or (
        batch == 16 and cores >= LEGACY_CORE_SLOTS and longest <= LEGACY_MAX_POOLS
    ):
        count, tasks, tile, direct = cores, LEGACY_CORE_SLOTS, 6, 0
    else:
        count, tasks, tile, direct = cores, batch, 6, 1
    assert words[:5].tolist() == [FAST_VERSION, 0, count, batch, tasks]
    assert words[12].item() == tile and words[14].item() == direct
