# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Opt in with --worker-cls vllm_ascend.worker.hisparse_profile_worker.HiSparseProfileWorker.

Use V2 and start/stop profiling around decode. The JSON alongside each DP0 TP
trace stores misses[group][request] per main-model forward, excluding draft runs.
Request slots are batch-local scheduler state, not user request identifiers.
"""

import json
from pathlib import Path

from vllm_ascend.hisparse.miss_trace import MissTrace
from vllm_ascend.worker.worker import NPUWorker


class HiSparseProfileWorker(NPUWorker):
    _miss_trace: MissTrace | None = None

    def profile(self, is_start=True, profile_prefix=None, **kwargs):
        if self.parallel_config.data_parallel_rank != 0:
            return
        if is_start:
            trace = MissTrace(self.model_runner.compilation_config.static_forward_context)
            super().profile(True, profile_prefix, **kwargs)
            self._miss_trace = trace
            prefix = f"{profile_prefix}_" if profile_prefix else ""
            self._miss_path = Path(self.profiler_config.torch_profiler_dir) / f"{prefix}dp0_misses_rank{self.rank}.json"
            return

        trace, self._miss_trace = self._miss_trace, None
        super().profile(False, profile_prefix, **kwargs)
        if trace is not None:
            self._miss_path.parent.mkdir(parents=True, exist_ok=True)
            self._miss_path.write_text(json.dumps(trace.result()), encoding="utf-8")

    def execute_model(self, scheduler_output):
        output = super().execute_model(scheduler_output)
        if self._miss_trace is not None:
            state = self.model_runner.execute_model_state
            self._miss_trace.record(state.input_batch if state is not None else None)
        return output
