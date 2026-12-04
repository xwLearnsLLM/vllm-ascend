"""Backend-independent declaration for rope.apply_rope_pos_ids."""

from flashinfer.operators.definition import OperatorDefinition

OPERATOR = OperatorDefinition(
    name='apply_rope_pos_ids',
    domain='rope',
    op='rope.apply_rope_pos_ids',
    public_entry='flashinfer.rope:apply_rope_pos_ids',
)
