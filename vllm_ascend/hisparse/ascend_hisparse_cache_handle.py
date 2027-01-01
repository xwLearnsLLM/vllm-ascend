# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Publish an Ascend C8 refill plan over a Core-owned HiSparse cache."""

from functools import lru_cache
from importlib import import_module
from operator import attrgetter
from weakref import proxy

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS
from vllm_ascend.utils import vllm_version_is

# Select the Core API once, but always read the current cache binding.
get_residency_resolver = attrgetter("resolve_residency")
get_host_block_table = attrgetter("host_block_table")
get_hot_stride = attrgetter("hot_buffer_stride")


@lru_cache(maxsize=2)
def get_copy_sfa(dtype):
    """Bind the production AOT runner once, before touching residency or capturing a graph."""
    try:
        from flashinfer.runtime import current_hardware, get_global_registry

        soc = current_hardware().soc_model
        if {"Ascend910C": torch.int8, "Ascend950": torch.float8_e4m3fn}.get(soc) != dtype:
            return None
        name = "hisparse_fused_scatter_copy_quant_sparse_flash_attention"
        copy_sfa = getattr(import_module(f"flashinfer.operators.models.glm_v5.{name}.interface"), name)
        runner = get_global_registry().get(f"ascendc/glm_v5/{name}/native/{soc}").runner
        runner.resolve_aot_module()
    except (ImportError, AttributeError, KeyError, OSError, RuntimeError):
        # FlashInfer-Ascend is optional. Never retry a failed submission after committing a plan.
        return None
    return copy_sfa


def _copy_query_ends(starts, states, zeros, ends):
    # Full graphs extend FIA offsets even for unbound requests (e.g. BS15 captured as 16).
    # Copy-SFA requires a zero sentinel there. A nonempty segment with zero KV length
    # invalidates the whole batch. Use the live binding on each graph replay.
    torch.where(states >= 0, starts[1:], zeros, out=ends)


def _copy_workspace(runtime):
    # The group is consumed on the compute stream before the next leader.
    # The workspace manager additionally separates ubatches and lanes.
    device, size = runtime.device, runtime.max_num_reqs

    def allocate():
        with torch.inference_mode(False):
            ids = torch.empty((size, 1, 32768), dtype=torch.int32, device=device)
            counts = torch.empty(size, dtype=torch.int32, device=device)
            pages = torch.empty(size * 8192, dtype=torch.int32, device=device)  # 1M tokens at page size 128
            return ids, torch.empty_like(ids), counts, torch.zeros_like(counts), torch.empty_like(counts), pages

    return current_workspace_manager().get_persistent_resource(("hisparse_copy_sfa", device, size), allocate)


class AscendHiSparseCacheHandle:
    def __init__(self, cache: HiSparseCacheHandle, *, overlap=True, copy_sfa=None) -> None:
        self.cache = cache
        runtime = cache.runtime
        # Core sets draft_layer on the handle immediately before binding the
        # runtime. Expose it to the backend without owning the handle.
        runtime._ascend_c8_cache = proxy(cache)
        group = runtime.index_group
        self._overlap = overlap
        if runtime.is_group_leader:
            group.use_c8_overlap = False
            group.use_copy_sfa = False
            group._copy_sfa = copy_sfa
            if copy_sfa is not None:
                group._copy_buffers = _copy_workspace(runtime)
                # Only A3 has an INT8 Copy-SFA runner. The same stream and storage are
                # reused after the last follower has consumed the group's plan.
                group._post_mask = None
                slots = runtime.hot_buffer_stride
                if runtime.kv_dtype == torch.int8 and slots < 32768 and slots % 512 == 0:
                    size, device = runtime.max_num_reqs, runtime.device
                    group._post_mask = current_workspace_manager().get_persistent_resource(
                        ("hisparse_post_resolve", device, size, slots),
                        lambda: torch.empty((size, 8 + slots // 32), device=device, dtype=torch.int32),
                    )
        elif copy_sfa is None:
            group._copy_sfa = None
        if overlap and not runtime.is_group_leader:
            rows, topk = runtime.index_group.shared_topk.physical_topk_indices.shape
            device = runtime.device

            def allocate():
                with torch.inference_mode(False):
                    plan = torch.full((rows, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=device)
                    plan[:, topk:].zero_()
                return plan

            # The bitmap and plan never change. Mutable resolver output and Host
            # bindings retain their original group and layer lifetimes.
            key = ("ascend_hisparse_all_hit", device, torch.int32, rows, topk, HOST_PLAN_BITMAP_WORDS)
            self._all_hit_plan = current_workspace_manager().get_persistent_resource(key, allocate)

    @staticmethod
    def disable_group(cache: HiSparseCacheHandle) -> None:
        """Disable C8 overlap for the entire group before workspace preparation and binding."""
        group = cache.runtime.index_group
        group.use_c8_overlap = group.use_copy_sfa = False
        group._copy_sfa = None
        for member in (group.leader, *group.followers):
            member._ascend_c8_cache = None

    @property
    def is_active(self) -> bool:
        return bool(getattr(self.cache.runtime.index_group, "use_c8_overlap", False))

    def refresh_c8_overlap(self, attn_metadata) -> bool:
        """Decide once per group and batch whether C8 overlap is active."""
        cache = self.cache
        group = cache.runtime.index_group
        ops = cache.runtime.cache_ops
        if (
            attn_metadata is None
            or not attn_metadata.c8_overlap
            or getattr(group.leader, "_ascend_c8_cache", None) is None
            or ops is None
            or ops.overlap_host_cache is None
        ):
            active = False
        elif attn_metadata.num_prefills:
            # Only the forward context knows whether a mixed batch is running eagerly.
            active = (
                not group.followers
                and not cache.draft_layer
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
            )
        else:
            # v0.36.0 keeps the per-batch fields on the cache handle itself;
            # vLLM main moved them under the forward view.
            prefetch = cache.prefetch_decode_group if vllm_version_is("0.36.0") else cache.forward.prefetch_decode_group
            active = prefetch or not group.followers
        group.use_copy_sfa = (
            active
            and not attn_metadata.num_prefills
            and getattr(group, "_copy_sfa", None) is not None
            and self._can_copy(attn_metadata)
        )
        group.use_c8_overlap = active and self._overlap and not group.use_copy_sfa
        return group.use_c8_overlap

    @property
    def use_copy_sfa(self) -> bool:
        return getattr(self.cache.runtime.index_group, "use_copy_sfa", False)

    def _can_copy(self, metadata) -> bool:
        cache = self.cache
        runtime = cache.runtime
        group = runtime.index_group
        forward = getattr(cache, "forward", None)
        if forward is not None and (forward.request_offset or forward.token_offset):
            return False
        b, t = metadata.num_reqs, metadata.num_decode_tokens
        block = metadata.block_size
        source = get_host_block_table(cache)
        states = runtime.request_state_indices
        return (
            0 < b <= runtime.max_num_reqs
            and b <= t <= 16 * b
            and t <= runtime.max_swap_rows
            and 0 < block <= 4096
            and block.bit_count() == 1
            and cache.view is not None
            and cache.view.block_size == runtime.hot.block_size == block
            and runtime.row_width == 656
            and runtime.host_cache.shape[0] % block == 0
            and 2048 <= runtime.max_union_rows <= runtime.hot_buffer_stride <= 32768
            and runtime.cache_ops.urma_group is None
            and not getattr(group, "_ascend_gather_plan", False)
            and metadata.query_start_loc is not None
            and metadata.query_start_loc.numel() == b + 1
            and metadata.seq_lens is not None
            and metadata.seq_lens.numel() >= b
            and cache.slot_mapping is not None
            and cache.slot_mapping.numel() >= t
            and states is not None
            and states.numel() >= b
            and source is not None
            and source.shape[0] >= b
            and cache.block_table is not None
            and cache.block_table.shape[0] == group.device_global_indices.size(0)
            and b * cache.block_table.size(1) <= group._copy_buffers[-1].numel()
            and runtime.hot_block_table.size(0) >= b
        )

    def copy_attention(self, logical, query, rope, metadata, scale):
        """Commit once on the leader. Each layer refills its own KV from the same logical plan."""
        cache = self.cache
        runtime = cache.runtime
        group = runtime.index_group
        ops = runtime.cache_ops
        shared = group.shared_topk
        b, t, block = metadata.num_reqs, query.size(0), metadata.block_size
        starts, lengths = metadata.query_start_loc, metadata.seq_lens[:b]
        leader = group.leader._ascend_c8_cache
        resident = leader.block_table
        source = get_host_block_table(leader)[:b]
        hot = group.leader.hot_block_table[:b]
        src, dst, counts, first_fill, ends, pages = group._copy_buffers
        table = pages[: b * resident.size(1)].view(b, -1)
        plan = (
            shared.device_topk_rows[:t].unsqueeze(1),
            shared.physical_topk_indices[:t].unsqueeze(1),
            shared.valid_topk_counts[:t],
            src[:b],
            dst[:b],
            counts[:b],
        )
        deferred = group._post_mask is not None and bool(group.followers) and block == 128
        if runtime.is_group_leader:
            mask = group._post_mask[:b] if deferred else None
            ws = ops.workspace
            fast = ws.fast_residency_resolver
            _copy_query_ends(starts, runtime.request_state_indices[:b], first_fill[:b], ends[:b])
            ws.native.hisparse_resolve_residency.copy_sfa(
                logical,
                metadata.req_id_per_token[:t],
                runtime.request_state_indices[:b],
                source,
                resident,
                hot,
                starts,
                lengths,
                cache.slot_mapping[:t],
                group.device_global_indices,
                group.lru_slots,
                group.swap_stats,
                fast.cached_tokens if fast is not None else None,
                ws.errors[:t],
                ws.first_refs[: t * 2048].view(t, 2048),
                shared.swap_host_physical_rows[:t],
                shared.swap_device_physical_rows[:t],
                shared.swap_counts[:t],
                *plan,
                table,
                runtime.host_cache.size(0),
                runtime.hot.cache.size(0) * block,
                block,
                runtime.max_union_rows,
                **({"post_mask": mask} if deferred else {}),
            )
            if deferred:
                group.copy_stream.wait_stream(torch.accelerator.current_stream())
                with group.copy_stream:
                    ws.native.hisparse_post_resolve(
                        mask, *plan[3:], source, group.device_global_indices, group.lru_slots
                    )
        output = group._copy_sfa(
            query,
            runtime.hot.cache.view(torch.int8).unsqueeze(2),
            ops.overlap_host_cache.view(torch.int8).view(-1, block, 1, 656),
            source,
            table,
            hot,
            ends[:b],
            lengths,
            first_fill[:b],
            *plan,
            scale_value=scale,
            resident_block_null_value=0,
            query_rope=rope,
        )
        if deferred and runtime is group.followers[-1]:
            torch.accelerator.current_stream().wait_stream(group.copy_stream)
        return output

    def enable_gather_plan(self) -> None:
        self.cache.runtime.index_group._ascend_gather_plan = True

    def all_hit_inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self._all_hit_plan
        if not 0 < rows <= plan.shape[0]:
            raise ValueError("HiSparse follower rows exceed the all-hit plan capacity")
        host = self.cache.runtime.cache_ops.overlap_host_cache
        assert host is not None
        return plan[:rows], host

    def resolve_residency(
        self,
        request_ids: torch.Tensor,
        logical_topk: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
        *,
        prefetch_followers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve the leader and optionally emit a compact refill list for its followers."""
        cache = self.cache
        runtime = cache.runtime
        ops = runtime.cache_ops
        assert ops.workspace is not None and cache.view is not None
        host = ops.overlap_host_cache
        assert host is not None
        rows, topk = logical_topk.shape
        group = runtime.index_group
        if vllm_version_is("0.36.0"):
            shared_rows = runtime._step_rows(rows)
            first_request = 0
        else:
            shared_rows = runtime._step_rows(rows, cache.forward.token_offset)
            first_request = cache.forward.request_offset
        shared = group.shared_topk
        physical = shared.physical_topk_indices[shared_rows]
        plan_width = ops.workspace.plan_width(topk)
        plan = ops.workspace.first_refs[: rows * plan_width].view(rows, plan_width)
        host_block_table = get_host_block_table(cache)
        assert host_block_table is not None
        hot_block_table = runtime.hot_block_table
        request_state_indices = runtime.request_state_indices
        if first_request:
            # Request IDs are local to this microbatch, while the tables cover the whole step.
            assert request_state_indices is not None
            hot_block_table = hot_block_table[first_request:]
            request_state_indices = request_state_indices[first_request:]
            host_block_table = host_block_table[first_request:]
        ops.hisparse_resolve_residency(
            runtime.host_cache,
            runtime.hot.cache,
            hot_block_table,
            logical_topk,
            shared.device_topk_rows[shared_rows],
            group.device_global_indices,
            group.lru_slots,
            request_state_indices,
            get_hot_stride(runtime),
            runtime.max_union_rows,
            group.swap_stats,
            physical,
            runtime.hot.attention_block_stride,
            request_ids.contiguous(),
            host_block_table,
            block_size,
            None,
            shared.swap_host_physical_rows[shared_rows] if prefetch_followers else None,
            shared.swap_device_physical_rows[shared_rows] if prefetch_followers else None,
            shared.swap_counts[shared_rows] if prefetch_followers else None,
            cache.block_table,
            cache.view.block_size,
            num_valid_rows,
            overlap_plan=plan,
        )
        if prefetch_followers:
            self._stage_followers(shared_rows)
        return physical, plan, host

    def _stage_followers(self, shared_rows: slice) -> None:
        # Match Core's single copy-stream submission for the whole group.
        # The fused operator handles the leader. Followers still wait on
        # separate events so each can run as soon as its own rows are ready.
        group = self.cache.runtime.index_group
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        with group.copy_stream:
            for follower in group.followers:
                follower._swap_rows(shared_rows)
                if not vllm_version_is("0.36.0"):
                    follower._mark_staged(group.copy_stream)
                    continue
                if follower._layer_ready_event is None:
                    follower._layer_ready_event = torch.Event()
                follower._layer_ready_event.record(group.copy_stream)
                follower._swap_staged = True
