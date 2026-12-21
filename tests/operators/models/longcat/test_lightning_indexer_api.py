"""Host-only checks for the public lightning indexer API. Meta tensors never launch the Ascend C kernel."""

import pytest

import flashinfer
from flashinfer.operators.catalog import definition
from flashinfer.operators.implementation import implementations

OP = "longcat.lightning_indexer"


def _meta_inputs(token_total=64, kv_total=256, heads=4, dtype="bfloat16"):
    import torch

    def tensor(*shape, dt=None):
        return torch.empty(shape, dtype=getattr(torch, dt or dtype), device="meta")

    return dict(
        query=tensor(token_total, heads, 128),
        key=tensor(kv_total, 1, 128),
        weights=tensor(token_total, heads, dt="float32"),
        cur_seq_lengths_query=torch.tensor([0, token_total], dtype=torch.int64, device="meta"),
        cur_seq_lengths_key=torch.tensor([0, kv_total], dtype=torch.int64, device="meta"),
        block_table=None,
    )


def test_longcat_exports_and_ascendc_targets():
    from flashinfer.longcat import lightning_indexer

    operator = definition(OP)
    assert operator.model == operator.domain == "longcat"
    assert operator.relative_directory == "models/longcat/lightning_indexer"
    assert lightning_indexer is flashinfer.longcat.lightning_indexer
    assert not hasattr(flashinfer, "lightning_indexer")
    assert not hasattr(flashinfer.attention, "lightning_indexer")
    kernels = {
        impl.kernel_id: impl.native.source_dir
        for impl in implementations(backend="ascendc", domain="longcat")
        if impl.op == OP
    }
    for soc in ("Ascend910B", "Ascend910C"):
        kernel_id = f"ascendc/longcat/lightning_indexer/native/{soc}"
        assert kernels[kernel_id] == "csrc/kernels/models/longcat/lightning_indexer"


@pytest.mark.parametrize("heads,dtype", [(4, "bfloat16"), (8, "float16")])
def test_output_metadata(heads, dtype):
    import torch

    inputs = _meta_inputs(heads=heads, dtype=dtype)
    outputs = flashinfer.longcat.lightning_indexer(
        inputs["query"],
        inputs["key"],
        inputs["weights"],
        cur_seq_lengths_query=inputs["cur_seq_lengths_query"],
        cur_seq_lengths_key=inputs["cur_seq_lengths_key"],
        layout_query="TND",
        layout_key="TND",
        sparse_count=128,
    )
    assert definition(OP).output_names == ("sparse_indices", "sparse_values")
    assert len(outputs) == 2
    assert outputs[0].shape == (64, 1, 128)
    assert outputs[1].shape == (64, 1, 128)
    assert outputs[0].dtype == torch.int32
    assert outputs[1].dtype == getattr(torch, dtype)


def test_out_requires_both_matching_buffers():
    inputs = _meta_inputs()
    args = (inputs["query"], inputs["key"], inputs["weights"])
    options = dict(
        cur_seq_lengths_query=inputs["cur_seq_lengths_query"],
        cur_seq_lengths_key=inputs["cur_seq_lengths_key"],
        layout_query="TND",
        layout_key="TND",
        sparse_count=128,
    )
    buffers = list(flashinfer.longcat.lightning_indexer(*args, **options))
    result = flashinfer.longcat.lightning_indexer(*args, **dict(options, out=buffers))
    assert len(result) == 2 and all(x is y for x, y in zip(result, buffers))
    with pytest.raises(ValueError, match="every declared output"):
        flashinfer.longcat.lightning_indexer(*args, **dict(options, out=buffers[:-1]))
    buffers[0] = buffers[0].bfloat16()  # sparse_indices must be int32
    with pytest.raises(ValueError, match="out shape/dtype"):
        flashinfer.longcat.lightning_indexer(*args, **dict(options, out=buffers))


@pytest.mark.parametrize(
    "name,shape,reason",
    [
        ("query", (64, 4, 256), "head dim"),
        ("key", (256, 2, 128), "key head num"),
        ("weights", (64, 4, 1), "weights rank"),
    ],
)
def test_invalid_input_shape(name, shape, reason):
    inputs = _meta_inputs()
    inputs[name] = inputs[name].new_empty(shape)
    args = (inputs["query"], inputs["key"], inputs["weights"])
    options = dict(
        cur_seq_lengths_query=inputs["cur_seq_lengths_query"],
        cur_seq_lengths_key=inputs["cur_seq_lengths_key"],
        layout_query="TND",
        layout_key="TND",
        sparse_count=128,
    )
    with pytest.raises(ValueError, match=reason):
        flashinfer.longcat.lightning_indexer(*args, **options)


def test_mixed_input_dtypes():
    inputs = _meta_inputs()
    inputs["key"] = inputs["key"].float()
    args = (inputs["query"], inputs["key"], inputs["weights"])
    options = dict(
        cur_seq_lengths_query=inputs["cur_seq_lengths_query"],
        cur_seq_lengths_key=inputs["cur_seq_lengths_key"],
        layout_query="TND",
        layout_key="TND",
        sparse_count=128,
    )
    with pytest.raises(ValueError, match="dtype"):
        flashinfer.longcat.lightning_indexer(*args, **options)


@pytest.mark.parametrize(
    "name,value,reason",
    [
        ("sparse_count", 100, "divisible by 128"),
        ("sparse_count", 8192, "sparse_count"),
        ("kv_block_len", 3, "kv_block_len"),
        ("q_block_len", 2, "q_block_len"),
        ("init_num", 17, "init_num"),
        ("local_num", 2049, "local_num"),
        ("sparse_mode", 1, "sparse_mode"),
    ],
)
def test_invalid_attributes(name, value, reason):
    inputs = _meta_inputs()
    args = (inputs["query"], inputs["key"], inputs["weights"])
    options = dict(
        cur_seq_lengths_query=inputs["cur_seq_lengths_query"],
        cur_seq_lengths_key=inputs["cur_seq_lengths_key"],
        layout_query="TND",
        layout_key="TND",
        sparse_count=128,
    )
    with pytest.raises(ValueError, match=reason):
        flashinfer.longcat.lightning_indexer(*args, **dict(options, **{name: value}))
