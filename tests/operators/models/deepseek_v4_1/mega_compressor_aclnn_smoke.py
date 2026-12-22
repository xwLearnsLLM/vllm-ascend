"""Standalone ACLNN symbol smoke on A2; PyTorch is used only for tensors and a reference."""

import ctypes as C
import os
import sys

import torch
import torch_npu
import flashinfer
from flashinfer.operators.models.deepseek_v4_1.mega_compressor import reference

lib = C.CDLL(os.environ['MEGA_ACLNN_LIBRARY'])
opapi = C.CDLL('libopapi.so')
vp, i64, u64 = C.c_void_p, C.c_int64, C.c_uint64
arr = C.POINTER(i64)
create = opapi.aclCreateTensor
create.argtypes = (arr, u64, C.c_int, arr, i64, C.c_int, arr, u64, vp)
create.restype = vp
destroy = opapi.aclDestroyTensor
destroy.argtypes = (vp,)
query = lib.aclnnFiMegaCompressorGetWorkspaceSize
query.argtypes = (
    (vp,) * 22 + (i64,) * 3 + (C.c_bool, C.c_double, C.c_double) + (vp,) * 3 + (C.POINTER(u64), C.POINTER(vp))
)
query.restype = C.c_int
run = lib.aclnnFiMegaCompressor
run.argtypes = vp, u64, vp, vp
run.restype = C.c_int
acl = C.CDLL('libascendcl.so')
acl.aclGetRecentErrMsg.restype = C.c_char_p


def check(status, stage):
    if status:
        raise RuntimeError((stage, status, acl.aclGetRecentErrMsg()))


def descriptor(t):
    fmt = torch_npu.get_npu_format(t)
    if fmt == 29:
        storage = ((t.size(1) + 31) // 32, (t.size(0) + 15) // 16, 16, 32)
    else:
        # Base views use flat storage, except the K API requires logical ND caches.
        fmt = 2
        storage = (t.untyped_storage().nbytes() // t.element_size(),) if not t.is_contiguous() else tuple(t.shape)
    shape, stride = tuple(t.shape), tuple(t.stride())
    typ = {torch.int8: 2, torch.float16: 1, torch.float32: 0, torch.int32: 3, torch.bfloat16: 27}[t.dtype]
    ret = create(
        (i64 * len(shape))(*shape),
        len(shape),
        typ,
        (i64 * len(stride))(*stride),
        t.storage_offset(),
        fmt,
        (i64 * len(storage))(*storage),
        len(storage),
        t.untyped_storage().data_ptr(),
    )
    assert ret
    return ret


def case(tokens, *, strided=False, use_ape=False, skip_all=False):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    x, qr, wq, wq_b_scale, ww, sin, cos = reference.device_inputs(reference.query_inputs(tokens, 20261213), torch_npu)
    softmax_scale = 128**-0.5
    g = torch.Generator().manual_seed(20261213)

    def rnd(shape, dtype):
        return (torch.randn(shape, generator=g) * 0.05).to(dtype).npu()

    bf = torch.bfloat16
    wkv, wgate = rnd((512, 5120), bf), rnd((512, 5120), bf)
    state = rnd((8, 128, 1024), torch.float32)
    gamma = rnd((512,), bf) + 1
    wk, gammak = rnd((128, 512), bf), rnd((128,), bf) + 1
    slots = torch.tensor([[-1, -1] if i == 0 else [0, i] for i in range(tokens)], dtype=torch.int32).npu()
    key = torch.full((8, 64, 128), 11, dtype=torch.int8, device=x.device)
    scale, long = rnd((8, 64, 1), torch.float16), rnd((8, 64, 512), bf)
    if strided:

        def expand(t):
            base = torch.full((9, 132, t.shape[-1] + 2), 13, dtype=t.dtype, device=t.device)
            view = base[1:, 2:130:2, 1:-1]
            view.copy_(t)
            return base, view

        bases, views = zip(*(expand(t) for t in (key, scale, long)))
        key, scale, long = views
        originals = tuple(base.clone() for base in bases)
    if skip_all:
        slots.fill_(-1)
    if tokens == 0:
        slots = slots.reshape(0, 2)

    def intdev(values):
        return torch.tensor(values, dtype=torch.int32).npu()

    table, cu, used, start = intdev([0]), intdev([0, tokens]), intdev([tokens]), intdev([0])
    ape = rnd((2, 512), torch.float32) if use_ape else None
    args = (
        x,
        qr,
        wq,
        wq_b_scale,
        ww,
        sin,
        cos,
        wkv,
        wgate,
        state,
        gamma,
        wk,
        gammak,
        slots,
        key,
        scale,
        long,
        table,
        cu,
        used,
        start,
        ape,
    )
    refs = tuple(t.clone() if i in (9, 14, 15, 16) else t for i, t in enumerate(args))
    ref = flashinfer.deepseek_v4_1.mega_compressor(*refs, softmax_scale=softmax_scale)
    out = tuple(torch.empty_like(t) for t in ref)
    torch.npu.synchronize()
    descs = [descriptor(t) if t is not None else None for t in (*args, *out)]
    size, exe = u64(), vp()
    try:
        check(
            query(*descs[:22], 2, 1, 2, False, softmax_scale, 1e-6, *descs[22:], C.byref(size), C.byref(exe)),
            'workspace',
        )
        print('workspace', size.value, flush=True)
        buffer = torch.empty(size.value, dtype=torch.uint8, device=x.device) if size.value else None
        check(
            run(
                buffer.data_ptr() if buffer is not None else None,
                size.value,
                exe,
                torch.npu.current_stream().npu_stream,
            ),
            'execute',
        )
        torch.npu.synchronize()
        failed = []
        for name, a, b in zip(
            ('q', 'q_descale', 'weights', 'state', 'key', 'scale', 'long'),
            (*out, *(args[i] for i in (9, 14, 15, 16))),
            (*ref, *(refs[i] for i in (9, 14, 15, 16))),
        ):
            ac, bc = a.cpu(), b.cpu()
            if not ac.numel():
                assert ac.shape == bc.shape and ac.dtype == bc.dtype
                continue
            different = ac.view(torch.int16) != bc.view(torch.int16) if name == "scale" else ac != bc
            n = different.sum().item()
            print(
                name,
                n,
                '/',
                ac.numel(),
                'maxabs',
                (ac.float() - bc.float()).abs().max().item(),
                'row counts',
                different.reshape(ac.shape[0], -1).sum(dim=1).tolist(),
                flush=True,
            )
            if n:
                indices = different.nonzero()
                print(name, [(tuple(i.tolist()), ac[tuple(i)].item(), bc[tuple(i)].item()) for i in indices[:5]])
                if (
                    name != 'scale'
                    or not torch.equal(torch.isnan(ac), torch.isnan(bc))
                    or not torch.equal(ac[~torch.isnan(ac)], bc[~torch.isnan(bc)])
                ):
                    failed.append(name)
        if strided:
            for base, expected_base, reference_cache in zip(bases, originals, refs[14:17]):
                expected_base[1:, 2:130:2, 1:-1].copy_(reference_cache)
                torch.testing.assert_close(base.cpu(), expected_base.cpu(), atol=0, rtol=0, equal_nan=True)
        assert not failed, failed
        print('PASS', tokens, strided, use_ape, skip_all, '3 outputs and 4 caches', flush=True)
    finally:
        for d in descs:
            if d:
                destroy(d)


if __name__ == "__main__":
    supported = ("default", "strided", "ape", "skip", "empty")
    for name in sys.argv[1:] or supported:
        if name not in supported:
            raise SystemExit(f"Unknown case {name!r}; choose from {supported}")
        case(0 if name == 'empty' else 6, strided=name == 'strided', use_ape=name == 'ape', skip_all=name == 'skip')
