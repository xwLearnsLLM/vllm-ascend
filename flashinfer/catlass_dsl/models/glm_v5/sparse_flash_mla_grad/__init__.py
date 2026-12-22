# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""CATLASS DSL SMLAG for Ascend950."""

__all__ = ["sparse_flash_mla_grad", "run_smlag"]  # pylint: disable=undefined-all-variable


def __getattr__(name):
    if name in __all__:
        from .kernels import smlag

        return getattr(smlag, name)
    raise AttributeError(name)
