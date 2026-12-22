"""The 17-tensor ordinary Verify contract, including its five mutation aliases."""

from flashinfer.operators.definition import OperatorDefinition

NAMES = (
    "qkv",
    "g1",
    "beta",
    "g2",
    "conv_weights",
    "conv_history",
    "a_log",
    "dt_bias",
    "norm_weight",
    "checkpoint",
    "query_start_loc",
    "state_indices",
    "conv_num_accepted",
    "correction",
    "key_gate",
    "decay_cache",
    "normalized_key_cache",
)
MUTABLE = (
    "conv_history",
    "correction",
    "key_gate",
    "decay_cache",
    "normalized_key_cache",
)


def torch_declarations():
    from flashinfer.operators.models.glm.glm_kda_pd_verify.entry import _execute, _meta
    from flashinfer.jit.torch_library import AscendCOp

    aliases = {name: chr(97 + i) for i, name in enumerate(MUTABLE)}
    arguments = ", ".join((f"Tensor({aliases[name]}!)" if name in aliases else "Tensor") + " " + name for name in NAMES)
    schema = (
        "(" + arguments + ", *, float lower_bound=-5.0, float norm_eps=1e-6, "
        'str? backend="auto", str? kernel_id=None) -> Tensor'
    )
    return (AscendCOp("flashinfer::glm_kda_pd_verify", schema, _execute, _meta, MUTABLE),)


OPERATOR = OperatorDefinition(
    name="glm_kda_pd_verify",
    domain="glm",
    model="glm",
    op="glm.glm_kda_pd_verify",
    public_entry="flashinfer.operators.models.glm.glm_kda_pd_verify.entry:glm_kda_pd_verify",
    torch_declarations=torch_declarations,
    tensor_shapes=(
        ("C", 24576),
        (1, "C", "H", 128),
        (1, "C", "H"),
        ("C", "H", 128),
        (4, 24576),
        ("P", 8, 24576),
        ("H",),
        (8192,),
        (128,),
        ("P", "H", 128, 128),
        ("Bplus1",),
        ("B",),
        ("B",),
        ("R", "H", 6, 128),
        ("R", "H", 6, 256),
        ("R", "H", 6, 128),
        ("R", "H", 6, 128),
        ("C", "H", 128),
    ),
    description="Ascend910B/Ascend910C ordinary RecoverSSM Verify after projections; H64/S0-6, "
    "BF16 activations, BF16 readonly checkpoint, and outer-strided caches (conv_history, checkpoint, correction, key_gate, decay_cache, normalized_key_cache).",
)
