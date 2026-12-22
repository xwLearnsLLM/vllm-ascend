"""Independent FP32 checks for the public CSA API on Ascend950."""

import pytest
import torch


def test_sparse_flash_mla_csa_public_namespace():
    import flashinfer
    from flashinfer.glm_v5 import sparse_flash_mla_csa

    assert sparse_flash_mla_csa is flashinfer.glm_v5.sparse_flash_mla_csa
    assert "sparse_flash_mla_csa" in flashinfer.glm_v5.__all__
    assert not hasattr(flashinfer, "sparse_flash_mla_csa")
    assert not hasattr(flashinfer.attention, "sparse_flash_mla_csa")


def check(call, device, *, batch=1, layout="BSND", with_sinks=False, want_lse=False, use_out=False):
    import torch_npu

    n = 16384
    torch.manual_seed(271)

    def nd(tensor):
        return torch_npu.npu_format_cast(tensor, 2)

    def data(heads, width):
        return nd(torch.empty((batch, n, heads, width), device=device, dtype=torch.bfloat16).uniform_(-0.5, 0.5))

    q, ori, cmp = (data(h, 512) for h in (64, 1, 1))
    qr, kr, cr = (data(h, 64) for h in (64, 1, 1))
    columns = torch.arange(2048, dtype=torch.int32)
    indices = columns.expand(n, -1).clone()
    lengths = torch.arange(1, n + 1, dtype=torch.int32).clamp_max(2048)
    indices[3, :4] = torch.tensor([2, 0, 1, 1], dtype=torch.int32)
    # Matching endpoints are insufficient to coalesce a CMP copy.
    indices[511, 8] = 63
    lengths[2048] = 129
    indices[2048, 0] = 2000
    indices = indices.unsqueeze(0).expand(batch, -1, -1).contiguous()
    lengths = lengths.unsqueeze(0).expand(batch, -1).contiguous()
    if batch > 1:
        lengths[-1, 2048] = 257
    args = (
        q,
        ori,
        cmp,
        nd(indices.view(batch, n, 1, 2048).to(device)),
        nd(lengths.view(batch, n, 1).to(device)),
        qr,
        kr,
        cr,
    )
    if layout == "TND":
        args = tuple(t.flatten(0, 1) for t in args)
    host_sinks = torch.linspace(-8, 8, 64, dtype=torch.float32) if with_sinks else None
    expect_lse = ((batch, 1, n, 64) if layout == "BSND" else (1, batch * n, 64)) if want_lse else (0,)
    buffers = (
        {"out": (nd(torch.empty_like(args[0])), nd(torch.empty(expect_lse, dtype=torch.float32, device=device)))}
        if use_out
        else {}
    )
    out, lse = call(
        *args, sinks=None if host_sinks is None else host_sinks.to(device), return_softmax_lse=want_lse, **buffers
    )
    if use_out:
        assert out is buffers["out"][0] and lse is buffers["out"][1]
    assert torch_npu.get_npu_format(out) == torch_npu.get_npu_format(lse) == 2
    assert out.shape == args[0].shape
    assert tuple(lse.shape) == expect_lse and lse.dtype == torch.float32
    out = out.view_as(q)
    if want_lse:
        lse = lse.view(batch, n, 64)
    for b in sorted({0, batch - 1}):
        for row in (0, 3, 127, 128, 511, 2047, 2048, 2049, 8192, n - 1):
            start = max(0, row - 127)
            idx = indices[b, row, : int(lengths[b, row])].long().to(device)
            v = torch.cat((ori[b, start : row + 1, 0], cmp[b, idx, 0])).cpu().float()
            vr = torch.cat((kr[b, start : row + 1, 0], cr[b, idx, 0])).cpu().float()
            score = (q[b, row].cpu().float() @ v.T + qr[b, row].cpu().float() @ vr.T) / 24
            if host_sinks is not None:
                score = torch.cat((score, host_sinks[:, None]), dim=-1)
            expected = score.softmax(-1)[:, : v.shape[0]] @ v
            torch.testing.assert_close(out[b, row].cpu().float(), expected, atol=0.015, rtol=0.02)
            if want_lse:
                torch.testing.assert_close(lse[b, row].cpu(), score.logsumexp(-1), atol=0.002, rtol=0.001)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(
    "batch,layout,with_sinks,want_lse,use_out",
    [
        (1, "BSND", False, False, False),
        (1, "TND", True, True, False),
        (2, "BSND", True, False, True),
        (2, "TND", False, True, False),
        (8, "TND", False, False, False),
        (8, "TND", True, True, False),
    ],
)
def test_sparse_flash_mla_csa_dispatch(batch, layout, with_sinks, want_lse, use_out):
    import flashinfer

    check(
        flashinfer.glm_v5.sparse_flash_mla_csa,
        "npu",
        batch=batch,
        layout=layout,
        with_sinks=with_sinks,
        want_lse=want_lse,
        use_out=use_out,
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("with_sinks,short_cmp", [(False, False), (True, False), (False, True), (True, True)])
def test_sparse_flash_mla_csa_variable_tnd(with_sinks, short_cmp):
    import flashinfer

    q_bounds, ori_bounds = (0, 5, 143), (0, 7, 140)
    cmp_bounds = (0, 8, 138 if short_cmp else 149)
    generator = torch.Generator().manual_seed(514)

    def data(rows, heads, width):
        return torch.rand(rows, heads, width, generator=generator).sub_(0.5).bfloat16()

    q, ori, cmp = (data(bounds[-1], h, 512) for bounds, h in zip((q_bounds, ori_bounds, cmp_bounds), (64, 1, 1)))
    qr, kr, cr = (data(bounds[-1], h, 64) for bounds, h in zip((q_bounds, ori_bounds, cmp_bounds), (64, 1, 1)))
    idx = torch.full((q.shape[0], 1, 2048), -1, dtype=torch.int32)
    lengths = torch.zeros((q.shape[0], 1), dtype=torch.int32)
    coordinates = []
    for b in range(2):
        for row in range(q_bounds[b], q_bounds[b + 1]):
            visible = max(0, cmp_bounds[b + 1] - cmp_bounds[b] - q_bounds[b + 1] + row + 1)
            selected = torch.randperm(visible, generator=generator)
            idx[row, 0, :visible] = selected
            lengths[row, 0] = visible
            end = max(ori_bounds[b], ori_bounds[b + 1] - q_bounds[b + 1] + row + 1)
            coordinates.append((slice(max(ori_bounds[b], end - 128), end), selected + cmp_bounds[b]))

    sinks = torch.linspace(-2, 2, 64) if with_sinks else None
    cu = [torch.tensor(bounds, dtype=torch.int32, device="npu") for bounds in (q_bounds, ori_bounds, cmp_bounds)]
    out, lse = flashinfer.glm_v5.sparse_flash_mla_csa(
        *(t.npu() for t in (q, ori, cmp, idx, lengths, qr, kr, cr)),
        cu_seqlens_q=cu[0],
        cu_seqlens_ori_kv=cu[1],
        cu_seqlens_cmp_kv=cu[2],
        sinks=None if sinks is None else sinks.npu(),
        return_softmax_lse=True,
    )
    out, lse = out.cpu().float(), lse.cpu()
    for row in (0, 4, 5, 6, 10, 132, 142):
        ori_range, cmp_indices = coordinates[row]
        v = torch.cat((ori[ori_range, 0], cmp[cmp_indices, 0])).float()
        rope = torch.cat((kr[ori_range, 0], cr[cmp_indices, 0])).float()
        score = (q[row].float() @ v.T + qr[row].float() @ rope.T) / 24
        if sinks is not None:
            score = torch.cat((score, sinks[:, None]), dim=-1)
        expected = score.softmax(-1)[:, : v.shape[0]] @ v
        torch.testing.assert_close(out[row], expected, atol=0.015, rtol=0.02)
        torch.testing.assert_close(lse[0, row], score.logsumexp(-1), atol=0.002, rtol=0.001)
