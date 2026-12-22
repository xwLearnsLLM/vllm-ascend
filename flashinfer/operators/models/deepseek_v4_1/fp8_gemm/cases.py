"""DSV4.1 packed MXFP8 cases and a K32 dequantized FP64 CPU reference."""

CASE_PARAMETERS = (1, 15, 32, 192, 256, 257, 1024)


def sample(torch, torch_npu, m, *, padded_scales=False, packed_fp4=False):
    torch_npu.npu.config.allow_internal_format = False
    generator = torch.Generator().manual_seed(103)
    k, n = 5120, 1792

    def operand(rows):
        if packed_fp4:
            codes = torch.randint(0, 16, (rows, k), generator=generator)
            packed_data = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.int8)
            magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
            values = magnitudes[codes & 7] * torch.where(codes < 8, 1, -1)
        else:
            packed_data = torch.randn((rows, k), generator=generator).to(torch.float8_e4m3fn)
            values = packed_data.double()
        exponent = torch.randint(125, 129, (rows, k // 32), generator=generator)
        packed = (exponent[:, ::2] | (exponent[:, 1::2] << 8)).to(torch.int16)
        physical_rows = rows + 8 if padded_scales else rows
        scale = torch.empty((k // 64, physical_rows), dtype=torch.int16, device="npu").T[:rows]
        scale.copy_(packed.npu())
        reference = values * torch.exp2(exponent.double() - 127).repeat_interleave(32, dim=1)
        return (packed_data.npu(), scale), reference

    a, ra = operand(m)
    b, rb = operand(n)
    d = torch.empty((m, n), dtype=torch.bfloat16, device=a[0].device)
    return (a, b, d), (ra @ rb.T).to(torch.bfloat16)


def verify_mutation(torch, args, expected):
    torch.testing.assert_close(args[2].cpu(), expected, rtol=0.008, atol=0.005)
