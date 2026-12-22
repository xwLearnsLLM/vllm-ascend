# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""CATLASS DSL SFAG for Ascend950."""

__all__ = ["sparse_flash_attention_grad", "run_sfag"]  # pylint: disable=undefined-all-variable


def __getattr__(name):
    if name in __all__:
        from .kernels import sfag

        return getattr(sfag, name)
    raise AttributeError(name)
