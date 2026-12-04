"""Backend-independent declaration for cascade.merge_states."""

from flashinfer.operators.definition import OperatorDefinition

OPERATOR = OperatorDefinition(
    name='merge_states', domain='cascade', op='cascade.merge_states', public_entry='flashinfer.cascade:merge_states'
)
