# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check CPU placement around allocation without registering real Host memory."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.hisparse import host_pool


class TestHostAllocation(unittest.TestCase):
    def setUp(self):
        self.mask = {2, 3, 7}

        stack = ExitStack()
        self.addCleanup(stack.close)

        def bind(pid, cpus):
            self.assertEqual(pid, 0)
            self.mask = set(cpus)

        stack.enter_context(patch.object(host_pool.os, "sched_getaffinity", side_effect=lambda pid: self.mask.copy()))
        self.bind = stack.enter_context(patch.object(host_pool.os, "sched_setaffinity", side_effect=bind))
        self.resolve_cpus = host_pool._local_pool_cpus
        self.topo = stack.enter_context(patch.object(host_pool, "_local_pool_cpus", return_value=(5, [1, 2, 3])))

    def test_restores_affinity_on_allocation_error(self):
        with self.assertRaisesRegex(RuntimeError, "allocation failed"), host_pool._local_host_allocation():
            self.assertEqual(self.mask, {2, 3})
            raise RuntimeError("allocation failed")
        self.assertEqual(self.mask, {2, 3, 7})

    def test_unavailable_or_disallowed_cpus_keep_original_affinity(self):
        for cpus in ([], [1], [2]):
            with self.subTest(cpus=cpus):
                self.topo.return_value = (5, cpus)
                self.bind.side_effect = PermissionError
                with host_pool._local_host_allocation():
                    self.assertEqual(self.mask, {2, 3, 7})
                self.assertEqual(self.bind.call_count, int(cpus == [2]))
                self.bind.reset_mock()

    def test_dual_chip_host_placement_uses_physical_die(self):
        config = SimpleNamespace(enable_cpu_binding=True, hisparse_host_numa_nodes=(3, 0, 4, 1))
        profile = SimpleNamespace(device_addressing_mode=host_pool.DeviceAddressingMode.DUAL_CHIP_CARD)
        with (
            patch("vllm_ascend.ascend_config.get_ascend_config", return_value=config),
            patch.object(host_pool, "get_current_hardware_profile", return_value=profile),
            patch.object(host_pool, "allocate_mapped_host", side_effect=lambda *a, **kw: self.mask.copy()),
            patch.object(host_pool.torch.npu, "current_device", return_value=0),
            patch("vllm.platforms.current_platform") as platform,
            patch.object(host_pool.Path, "read_text", autospec=True, return_value="1-3\n") as cpus,
            patch("vllm_ascend.hisparse.fused_ops.fused_ops_enabled") as fused,
        ):
            self.topo.side_effect = self.resolve_cpus
            platform.visible_device_id_to_physical_device_id.return_value = 2
            for enabled in (False, True):
                fused.return_value = enabled
                self.assertEqual(host_pool._allocate_private_pool(32, memfabric=False), {2, 3})
                self.assertEqual(cpus.call_args.args[0], host_pool.Path("/sys/devices/system/node/node4/cpulist"))
                self.assertEqual(self.mask, {2, 3, 7})
            self.assertEqual(host_pool._allocate_private_pool(32, memfabric=True), {2, 3, 7})
            platform.visible_device_id_to_physical_device_id.return_value = 4
            self.assertEqual(host_pool._allocate_private_pool(32, memfabric=False), {2, 3, 7})
            config.hisparse_host_numa_nodes = ()
            platform.visible_device_id_to_physical_device_id.side_effect = AssertionError("unexpected lookup")
            self.assertEqual(host_pool._allocate_private_pool(32, memfabric=False), {2, 3, 7})

    def test_cluster_topology_only_places_private_fused_pools(self):
        for fused, memfabric, enabled, expected in (
            (False, False, True, {2, 3, 7}),
            (True, True, True, {2, 3, 7}),
            (True, False, False, {2, 3, 7}),
            (True, False, True, {2, 3}),
        ):
            with (
                self.subTest(fused=fused, memfabric=memfabric, enabled=enabled),
                patch("vllm_ascend.hisparse.fused_ops.fused_ops_enabled", return_value=fused),
                patch(
                    "vllm_ascend.ascend_config.get_ascend_config",
                    return_value=SimpleNamespace(enable_cpu_binding=enabled),
                ),
                patch.object(host_pool, "get_current_hardware_profile") as profile,
                patch.object(host_pool, "allocate_mapped_host", side_effect=lambda *a, **kw: self.mask.copy()),
            ):
                profile.return_value.supports.return_value = True
                self.assertEqual(host_pool._allocate_private_pool(32, memfabric=memfabric), expected)
                self.assertEqual(self.mask, {2, 3, 7})
