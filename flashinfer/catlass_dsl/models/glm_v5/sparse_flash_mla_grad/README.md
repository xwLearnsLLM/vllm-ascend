# SMLAG on Ascend 950

Sparse flash MLA backward implemented with CATLASS DSL.

```python
from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_mla_grad import run_smlag

grads = run_smlag(
    query, d_out, attn_out, lse, original_kv, compressed_kv,
    compressed_sparse_indices, scale,
    query_rope, original_key_rope, compressed_key_rope,
)
```

The three RoPE arguments are optional together. The entry always returns a
9-tuple `(dq, dori_kv, dcmp_kv, dsinks, ori_softmax_l1_norm,
cmp_softmax_l1_norm, dq_rope, dori_key_rope, dcmp_key_rope)`, with the last
three outputs collapsing to empty `(0,)` tensors when RoPE is omitted.

For SCFA uncompressed dual KV banks, pass `cmp_ratio=1` explicitly:

```python
grads = run_smlag(
    query, d_out, attn_out, lse, original_kv, uncompressed_second_kv,
    sparse_indices, scale, query_rope, original_key_rope, second_key_rope,
    cmp_ratio=1,
)
```

The path supports only `BSND` `float16`/`bfloat16` tensors with `B` in `[1, 4096]`,
`N1=64`, one head per KV bank, `D=512`, `TopK` in `[128, 8192]`
(multiples of 128), a 128-token original-KV sliding window, and causal
second-bank selection. Compression ratio 4 supports 4:1 compressed KV; ratio 1
supports uncompressed dual-bank SCFA.

The implementation requires an Ascend 950 device, TorchNPU and
`ascend-catlass`. The repository targets version 2.3.0.
