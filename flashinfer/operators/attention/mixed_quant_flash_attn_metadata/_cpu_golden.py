# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.

"""CPU model of the mixed quantized flash attention SectionStreamK metadata in QFA record order."""

from flashinfer.operators.attention.quant_flash_attn_metadata._cpu_golden import section_stream_k

from .operator import KernelSplitMode

RECORD_WORDS = 16


def forward_metadata(
    *, dim, heads, kv_heads, q_lengths, kv_lengths, used_q, bn_split_mode, mask_mode, aic, aiv, max_q=-1
):
    """Generate the header, all FA records, and all FD records."""
    effective_q = q_lengths if used_q is None else used_q
    m_tile = 16 if max_q == 1 else 32
    n_tile = 512 if dim == 128 else 256
    grouped = bn_split_mode == KernelSplitMode.BN2_S1G_S2
    sections = section_stream_k(
        dim=dim,
        heads=heads,
        kv_heads=kv_heads,
        q_lengths=effective_q,
        kv_lengths=kv_lengths,
        qscale_layout="N2TGD" if grouped else "TND",
        mask_mode=mask_mode,
        m_tile=m_tile,
        s2_tile=n_tile,
        aic=aic,
        aiv=aiv,
        query_pair_bytes=4,
    )
    need_init = any(
        q == 0 or q < span or kv == 0 or (mask_mode == 3 and q > kv)
        for span, q, kv in zip(q_lengths, effective_q, kv_lengths)
    )
    header = [
        len(sections),
        int(any(fd for _, fd in sections)),
        m_tile,
        n_tile,
        aic,
        aiv,
        int(grouped),
        *([0] * 8),
        int(need_init),
    ]
    fa_words, fd_words = [], []
    start = (0, 0, 0)
    for fa, fd in sections:
        for end, slot in fa:
            fa_words.extend((*start, *end, slot, *([0] * 9)))
            start = end
        fa_words.extend([0] * (RECORD_WORDS * (aic - len(fa))))
        for record in fd:
            fd_words.extend(record)
            fd_words.extend([0] * (RECORD_WORDS - len(record)))
        fd_words.extend([0] * (RECORD_WORDS * (aiv - len(fd))))
    return header + fa_words + fd_words


def schedule_words(words):
    """Validate the header and return the number of initialized words."""
    if len(words) < RECORD_WORDS:
        raise ValueError("truncated metadata header")
    count, has_fd, m_tile, n_tile, aic, aiv, grouped = words[:7]
    if has_fd not in (0, 1) or grouped not in (0, 1) or words[15] not in (0, 1):
        raise ValueError("invalid metadata flags")
    if m_tile not in (16, 32) or n_tile not in (256, 512) or count < 1 or aic < 1 or aiv != 2 * aic:
        raise ValueError("invalid section table dimensions")
    used = RECORD_WORDS * (1 + count * (aic + aiv))
    if used > len(words):
        raise ValueError("truncated section table")
    return used


def section_offsets(words):
    """Yield the FA and FD offsets for each section."""
    schedule_words(words)
    count = words[0]
    aic, aiv = words[4:6]
    fd_base = RECORD_WORDS * (1 + count * aic)
    for section in range(count):
        yield RECORD_WORDS * (1 + section * aic), fd_base + section * aiv * RECORD_WORDS
