# SPDX-License-Identifier: Apache-2.0
"""Check a complete shared-TopK group without a device or global vLLM config."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import torch

from vllm_ascend.attention import sfa_hisparse as sfa
from vllm_ascend.hisparse.ascend_hisparse_cache_handle import AscendHiSparseCacheHandle


class TestHiSparseCopySFA(unittest.TestCase):
    def test_shared_plan_and_layer_ownership(self):
        for mode in ("off", "leader", "all"):
            with self.subTest(mode=mode):
                self._run_group(mode)

    def _run_group(self, mode):
        rows, k = 3, 2048
        # Exercise a non-zero speculative step and a padded output row.
        section = slice(rows, 2 * rows)
        matrix = torch.full((2 * rows, k), -1, dtype=torch.int32)
        shared = NS(
            physical_topk_indices=matrix.clone(),
            device_topk_rows=matrix.clone(),
            swap_host_physical_rows=matrix.clone(),
            swap_device_physical_rows=matrix.clone(),
            swap_counts=torch.zeros(2 * rows, dtype=torch.int32),
        )
        workspace = NS(first_refs=torch.empty(rows * (k + 8), dtype=torch.int32))
        group = NS(
            shared_topk=shared,
            use_c8_overlap=True,
            copy_stream=MagicMock(),
            device_global_indices=None,
            lru_slots=None,
            swap_stats=None,
        )
        metadata = NS(
            num_prefills=0,
            num_decode_tokens=rows,
            req_id_per_token=torch.zeros(rows, dtype=torch.int32),
            query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
            seq_lens=None,
            block_size=128,
        )
        calls = []

        def resolve(*args, overlap_plan):
            calls.append("resolve")
            self.assertEqual(overlap_plan.shape, (rows, k + 8 if mode == "off" else 2))
            args[11].fill_(99)
            args[17][0, 0], args[18][0, 0], args[19][0] = 11, 22, 1
            overlap_plan[:, :2] = torch.tensor([[1, k], [1, k], [0, 0]])

        def copy_sfa(query, rope, kv, host, indices, plan, src, dst, counts, scale):
            calls.append("copy")
            self.assertEqual(kv, host)
            self.assertEqual(indices.data_ptr(), shared.physical_topk_indices[section].data_ptr())
            self.assertEqual(plan.data_ptr(), workspace.first_refs.data_ptr())
            self.assertEqual(plan.tolist(), [[1, k], [1, k], [0, 0]])
            self.assertEqual((src[0, 0], dst[0, 0], counts[0]), (11, 22, 1))
            return query + host

        def physical(query, rope, kv, indices, *, overlap_inputs, **kwargs):
            calls.append("overlap" if overlap_inputs is not None else "sfa")
            self.assertEqual(indices[0, 0], 99)
            return query + kv

        def resolver(cache):
            def consume(req, **kwargs):
                runtime = cache.runtime
                self.assertTrue(runtime._swap_staged)
                runtime._swap_staged = False
                return shared.physical_topk_indices[runtime._step_rows(rows)]

            return consume

        def layer(i):
            ops = NS(
                workspace=workspace,
                attention_lengths=(torch.arange(8), None),
                attention_capacity=2048,
                overlap_host_cache=i,
                hisparse_resolve_residency=resolve,
            )
            rt = NS(
                is_group_leader=i == 0,
                index_group=group,
                cache_ops=ops,
                hot=NS(cache=i, block_size=128, attention_block_stride=576),
                host_cache=i,
                _step_rows=Mock(return_value=section),
                _swap_rows=Mock(side_effect=lambda sl: calls.append("gather")),
                _swap_staged=False,
                _layer_ready_event=Mock(),
                request_state_indices=None,
                hot_block_table=None,
                region_stride=8192,
                hot_buffer_stride=8192,
                max_union_rows=8192,
            )
            cache = NS(
                runtime=rt, host_block_table=1, source_block_table=1, view=rt.hot, block_table=1, slot_mapping=None
            )
            handle = AscendHiSparseCacheHandle.__new__(AscendHiSparseCacheHandle)
            handle.cache = cache
            handle._all_hit_plan = matrix
            impl = sfa.AscendHiSparseImpl.__new__(sfa.AscendHiSparseImpl)
            impl.hisparse_cache = cache
            impl.ascend_hisparse_cache_handle = handle
            impl.index_group = NS(physical_kv_cache=lambda index: index)
            impl.index_group_index = i
            impl._use_resolve_plan = i == 0
            impl._copy_sfa_mode = mode
            impl.scale = 0.125
            impl.enable_sparse_sfa_c8 = True
            impl._attention_physical = physical
            return impl

        layers = [layer(i) for i in range(4)]
        group.leader, *group.followers = [layer.hisparse_cache.runtime for layer in layers]
        q = torch.ones(rows + 1, 1, 1)
        with (
            patch.object(torch.accelerator, "current_stream", return_value=Mock()),
            patch.object(sfa, "get_residency_resolver", resolver),
            patch.object(
                torch.ops._C_ascend,
                "hisparse_fused_scatter_copy_quant_sparse_flash_attention",
                copy_sfa,
                create=True,
            ),
        ):
            for i, impl in enumerate(layers):
                out = impl._execute_sparse_flash_attention_process(q, q, None, matrix[:rows], metadata, None, None)
                self.assertEqual(out.flatten().tolist(), [i + 1] * rows + [0])
                impl.hisparse_cache.runtime._step_rows.assert_called_once_with(rows)
        if mode == "all":
            self.assertEqual(calls, ["resolve"] + ["copy"] * 4)
            group.copy_stream.wait_stream.assert_not_called()
        else:
            expected = ["overlap"] * 4 if mode == "off" else ["copy", "sfa", "sfa", "sfa"]
            self.assertEqual(calls, ["resolve"] + ["gather"] * 3 + expected)
            for rt in group.followers:
                rt._swap_rows.assert_called_once_with(section)
                self.assertFalse(rt._swap_staged)
        self.assertTrue((shared.physical_topk_indices[:rows] == -1).all())
