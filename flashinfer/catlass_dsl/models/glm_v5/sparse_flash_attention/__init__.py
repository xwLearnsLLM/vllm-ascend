# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""GLM sparse attention on Ascend 950."""

from .layout import model_sfa as sparse_flash_attention

__all__ = ["sparse_flash_attention"]
