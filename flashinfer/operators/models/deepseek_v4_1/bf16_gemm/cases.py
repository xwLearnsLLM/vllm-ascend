"""DSV4.1 C2 and LM-head cases and a sampled high-precision CPU reference."""

CASE_PARAMETERS = ((13, 1024), (128, 1024), (1024, 1024), (1, 129280), (17, 129280), (129, 129280))


def sample(torch, torch_npu, m, n):
    torch_npu.npu.config.allow_internal_format = False
    generator = torch.Generator().manual_seed(103)
    a_cpu = torch.randn((m, 5120), generator=generator, dtype=torch.bfloat16)
    # Repeat a small weight bank so the CPU reference covers the full output,
    # including tile boundaries, without allocating an FP64 LM-head matrix.
    bank = torch.randn((32, 5120), generator=generator, dtype=torch.bfloat16)
    a = a_cpu.npu()
    b = bank.npu().repeat(n // bank.size(0), 1)
    d = torch.empty((m, n), device=a.device, dtype=torch.float32 if n == 1024 else torch.bfloat16)
    expected = (a_cpu.double() @ bank.double().T).to(d.dtype).repeat(1, n // bank.size(0))
    return (a, b, d), expected


def verify_mutation(torch, args, expected):
    if expected.dtype == torch.float32:
        torch.testing.assert_close(args[2].cpu(), expected, rtol=1e-4, atol=1e-3)
    else:
        torch.testing.assert_close(args[2].cpu(), expected, rtol=0.008, atol=0.005)
