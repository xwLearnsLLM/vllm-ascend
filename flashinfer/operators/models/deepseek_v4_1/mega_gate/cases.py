"""Independent CPU routing reference for the public entry."""


def golden(torch, x, weight, t, shared, scale, rank, **kwargs):
    score = torch.nn.functional.softplus(x.float() @ weight.float().T).sqrt()
    adjusted = score + kwargs.get("bias", 0.0)
    if "image_bias" in kwargs:
        adjusted = torch.where(kwargs["image_token_mask"][:, None], score + kwargs["image_bias"], adjusted)
    ids = adjusted.topk(t).indices
    if "fix_routing_mask" in kwargs:
        ids = torch.where(kwargs["fix_routing_mask"][:, None], kwargs["unmapped_topk_idx"], ids)
    values = score.gather(1, ids)
    values = values / (values.sum(1, keepdim=True) + 1e-20) * scale
    if shared:
        extra = torch.arange(shared).expand(x.shape[0], -1) + weight.shape[0]
        ids = torch.cat((ids, extra), 1)
        values = torch.cat((values, torch.ones_like(extra, dtype=values.dtype)), 1)
    if "to_physical_map" in kwargs:
        replica = (torch.arange(x.shape[0])[:, None] * 23333 + rank) % kwargs["logical_count"][ids]
        ids = kwargs["to_physical_map"][ids, replica].long()
    if "mask" in kwargs:
        ids[~kwargs["mask"]] = -1
        values[~kwargs["mask"]] = 0
    return ids, values


def sample(torch, torch_npu, *, m=17, n=128, k=512, t=6, shared=0, mode="plain"):
    rng = torch.Generator().manual_seed(134)
    x = torch.randn(m, k, generator=rng).bfloat16()
    weight = (torch.randn(n, k, generator=rng) / k**0.5).bfloat16()
    kwargs = {}
    if mode != "plain":
        kwargs.update(
            bias=torch.randn(n, generator=rng),
            to_physical_map=torch.arange((n + shared) * 2, dtype=torch.int32).reshape(-1, 2),
            logical_count=torch.full((n + shared,), 2, dtype=torch.int32),
        )
    if mode == "mixed":
        rows = torch.arange(m)
        kwargs.update(
            mask=rows % 4 != 0,
            image_bias=-kwargs["bias"],
            image_token_mask=rows % 2 == 0,
            fix_routing_mask=rows % 3 == 0,
            unmapped_topk_idx=torch.arange(t).repeat(m, 1),
        )
    expected = golden(torch, x, weight, t, shared, 1.5, 1, **kwargs)

    def nd(tensor):
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    return (
        (nd(x), nd(weight), t, bool(shared), shared, 1.5, 1),
        {key: nd(value) for key, value in kwargs.items()},
        expected,
    )


CASE_PARAMETERS = (
    {},
    dict(m=1, n=4, k=128, t=1),
    dict(m=32, n=384, mode="map"),
    dict(m=19, n=128, t=4, shared=2, mode="mixed"),
    dict(m=512, n=128, mode="map"),
    dict(m=7, n=64, t=32),
)
TOLERANCES = ((0, 0), (2e-4, 2e-4))
