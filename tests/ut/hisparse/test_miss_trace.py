# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify per-replay refill accounting without a model or an NPU."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from vllm_ascend.hisparse.miss_trace import MissTrace


def layer(counts, followers=0, *, draft=False, leader=True, plan=True):
    group = SimpleNamespace(
        followers=[None] * followers, shared_topk=SimpleNamespace(swap_counts=counts), _uses_resolve_plan=plan
    )
    runtime = SimpleNamespace(index_group=group, is_group_leader=leader)
    return SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=runtime, draft_layer=draft))


def batch(starts, *, has_prefill=False):
    n = len(starts) - 1
    return SimpleNamespace(
        num_reqs=n,
        has_prefill=has_prefill,
        idx_mapping_np=np.arange(n + 1, dtype=np.int32),
        query_start_loc_np=np.asarray([*starts, 99], dtype=np.int32),
    )


class TestMissTrace(unittest.TestCase):
    def test_mixed_queries_ignore_padding_draft_and_follower_reuse(self):
        counts = torch.tensor([0, 2048, 9, 1025, 0, 0, 1024, 0, 0, 0, 987], dtype=torch.int32)
        single = layer(counts)
        trace = MissTrace(
            {
                "solo": single,
                "alias": single,
                "shared": layer(torch.tensor([1, 2, 0, 3, 0, 0, 4, 0, 0, 0, 888], dtype=torch.int32), 3),
                "reuse": layer(counts, leader=False),
                "draft": layer(counts, draft=True),
                "unused": layer(counts, plan=False),
                "other": None,
            }
        )
        b = batch([0, 1, 3, 6, 10])
        trace.record(b)
        counts.zero_()
        trace.sources[1][:3] = torch.tensor([2, 0, 1])
        b.idx_mapping_np[0] = 4
        b.query_start_loc_np[1] = 2
        trace.record(b)
        data = trace.result()
        self.assertEqual(data["groups"], [{"leader": "solo", "layers": 1}, {"leader": "shared", "layers": 4}])
        first, second = data["steps"]
        self.assertEqual(first["misses"], [[0, 2057, 1025, 1024], [1, 2, 3, 4]])
        self.assertEqual(second["misses"], [[0, 0, 0, 0], [2, 1, 3, 4]])
        self.assertEqual(first["slots"], [0, 1, 2, 3])
        self.assertEqual(second["slots"], [4, 1, 2, 3])

    def test_step_numbers_and_capacity(self):
        trace = MissTrace({"layer": layer(torch.tensor([1024, 1025]))}, capacity=1)
        for b in (None, batch([0, 1], has_prefill=True), batch([0, 3]), batch([0, 1, 2]), batch([0, 1])):
            trace.record(b)
        data = trace.result()
        self.assertEqual((data["executions"], data["skipped"], data["dropped"]), (5, 3, 1))
        self.assertEqual(data["steps"][0]["step"], 3)
        self.assertEqual(data["steps"][0]["misses"], [[1024, 1025]])

    def test_no_valid_group(self):
        with self.assertRaisesRegex(ValueError, "ResolvePlan"):
            MissTrace({"non_plan": layer(None, plan=False)})
