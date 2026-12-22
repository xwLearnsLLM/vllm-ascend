# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Shared BSND bounds for sparse attention backward operators and CATLASS entry points."""

MAX_SEQUENCE_LENGTH = 1 << 20
_FLOAT32_MAX = 3.4028234663852886e38


def validate_sequence_lengths(*lengths):
    for axis, length in enumerate(lengths, start=1):
        if not 1 <= length <= MAX_SEQUENCE_LENGTH:
            raise ValueError(f"BSND sequence length S{axis} must be in [1, {MAX_SEQUENCE_LENGTH}]")


def validate_scale(name, value):
    # Half the smallest float32 subnormal rounds to zero on conversion.
    if type(value) not in (float, int) or not 2.0**-150 < value <= _FLOAT32_MAX:
        raise ValueError(f"{name} must be finite and positive after float32 conversion")
