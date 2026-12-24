"""Per-invocation launch grids for GLM quantized sparse attention."""


def attention_cores(npu, device):
    """Return the mixed-kernel and vector-only budgets on the caller's stream."""
    props = npu.get_device_properties(device)
    cubes = int(props.cube_core_num)
    vectors = int(getattr(props, "vector_core_num", 2 * cubes))
    # Device properties alone do not reflect stream quotas. Do not cache the
    # quota by device: two streams on the same NPU can have different limits.
    limits = []
    if hasattr(npu, "get_device_limit"):
        limits.append(npu.get_device_limit(device.index))
    if hasattr(npu, "get_stream_limit"):
        limits.append(npu.get_stream_limit(npu.current_stream(device)))
    for limit in limits:
        if limit["cube_core_num"] > 0:
            cubes = min(cubes, limit["cube_core_num"])
        if limit["vector_core_num"] > 0:
            vectors = min(vectors, limit["vector_core_num"])

    # A mixed block waits on both vector sub-blocks. The page resolver is vector only.
    mixed = min(cubes, vectors // 2)
    if mixed < 1:
        raise RuntimeError("GLM sparse attention needs at least one Cube and two Vector cores")
    return mixed, vectors
