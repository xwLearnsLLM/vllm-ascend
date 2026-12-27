# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import shutil
import subprocess
from pathlib import Path

import pytest


def test_slot_projection_and_eviction(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is required for the host kernel test")
    source = Path(__file__).with_name("qlih_cpu.cpp")
    binary = tmp_path / "qlih_cpu"
    include = source.parents[3] / "csrc/attention"
    subprocess.run([compiler, "-std=c++17", "-O2", f"-I{include}", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)
