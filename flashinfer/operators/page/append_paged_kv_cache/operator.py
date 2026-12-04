"""Backend-independent declaration for page.append_paged_kv_cache."""

from flashinfer.operators.definition import OperatorDefinition

OPERATOR = OperatorDefinition(
    name='append_paged_kv_cache',
    domain='page',
    op='page.append_paged_kv_cache',
    public_entry='flashinfer.page:append_paged_kv_cache',
)
