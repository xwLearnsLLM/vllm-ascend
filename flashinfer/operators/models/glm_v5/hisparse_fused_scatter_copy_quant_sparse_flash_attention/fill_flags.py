"""Optional per-step metadata preparation for callers sharing a HiSparse LIM plan."""


def prepare_copy_sfa_fill(lim_first_fill, offloaded_tokens, hot_capacity, *, out):
    """Prepare a separate int32[B] CopySFA flag without reading back device data.

    L and C count offloaded and allocated Hot tokens, not TopK or miss counts.
    Pass a distinct caller-owned buffer. If all requests are known to be full,
    use lim_first_fill directly instead of calling this helper.
    """
    if out is lim_first_fill or out.data_ptr() == lim_first_fill.data_ptr():
        raise ValueError("CopySFA flags must not overwrite LIM flags")
    out.copy_(lim_first_fill)
    out.masked_fill_((offloaded_tokens > 0) & (offloaded_tokens < hot_capacity), 1)
