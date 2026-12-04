"""Backend-independent declaration for cascade.merge_state."""

from flashinfer.operators.definition import OperatorDefinition

OPERATOR = OperatorDefinition(
    name='merge_state', domain='cascade', op='cascade.merge_state', public_entry='flashinfer.cascade:merge_state'
)
