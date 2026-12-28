"""Independent FP64 mathematical oracle for the encoded Kimi records."""


def golden(query, record_rows, scale=576**-0.5):
    import torch

    t, h, _ = query.shape
    output = torch.zeros((t, h, 512), dtype=query.dtype)
    lse = torch.full((1, t, h), torch.inf, dtype=torch.float32)
    for row, records in enumerate(record_rows):
        if not len(records):
            continue
        codes = records[:, :512].contiguous().view(torch.float8_e4m3fn).double()
        scales = records[:, 640:].contiguous().view(torch.float32).double()
        values = (codes.reshape(-1, 4, 128) * scales[:, :, None]).reshape(-1, 512)
        rope = records[:, 512:640].contiguous().view(query.dtype).double()
        logits = query[row].double() @ torch.cat((values, rope), dim=1).T * scale
        output[row] = (torch.softmax(logits, dim=-1) @ values).to(query.dtype)
        lse[0, row] = torch.logsumexp(logits, dim=-1).float()
    return output, lse
