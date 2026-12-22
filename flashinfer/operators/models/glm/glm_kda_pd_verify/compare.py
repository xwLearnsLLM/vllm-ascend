"""FLA #1513 CPU tolerance and exact mutation/storage-region checks."""

import torch

from .cases import MUTABLE


def exact(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def compare_values(actual, expected, name):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.01, msg=name)
    return {
        "count": actual.numel(),
        "max_abs": float((actual.float() - expected.float()).abs().max()) if actual.numel() else 0.0,
    }


def check(original, actual_case, actual_output, expected_case, expected_output):
    output = actual_output.cpu()
    assert output.is_contiguous() and output.shape == expected_output.shape
    changed = {n: torch.zeros_like(t, dtype=torch.bool) for n, t in original.backing.items()}
    active, first, last = [], [], []
    rows = []
    starts = original.tensors["query_start_loc"].tolist()
    for row, page in enumerate(original.tensors["state_indices"].tolist()):
        begin, end = starts[row : row + 2]
        if not page:
            assert exact(output[begin:end], torch.zeros_like(output[begin:end]))
        if not page or begin == end:
            continue
        length = end - begin
        rows.append((row, length))
        active.extend(range(begin, end))
        first.append(begin)
        last.append(end - 1)
        history = original.tensors["conv_history"]
        torch.as_strided(
            changed["conv_history"],
            history.shape,
            history.stride(),
            history.storage_offset(),
        )[page, : length + 2] = True
        for name in MUTABLE[1:]:
            tensor = original.tensors[name]
            torch.as_strided(changed[name], tensor.shape, tensor.stride(), tensor.storage_offset())[
                row, :, :length, :128
            ] = True
    result = {}
    for region, indices in [
        ("all_active", active),
        ("first_step", first),
        ("last_step", last),
    ]:
        result["gated/" + region] = compare_values(output[indices], expected_output[indices], "gated/" + region)
    assert exact(output[starts[-1] :], torch.zeros_like(output[starts[-1] :]))
    for name, raw in original.backing.items():
        actual_raw = actual_case.backing[name].cpu()
        assert exact(actual_raw[~changed[name]], raw[~changed[name]]), name + ": readonly or guard changed"
        if name == "conv_history":
            assert exact(actual_raw, expected_case.backing[name]), "history mismatch"
        elif name in MUTABLE:
            a, e = actual_case.tensors[name].cpu(), expected_case.tensors[name]
            for region, select in [
                ("all_active", lambda length: slice(0, length)),
                ("first_step", lambda length: slice(0, 1)),
                ("last_step", lambda length: slice(length - 1, length)),
            ]:
                aa = [a[r, :, select(length), :128].reshape(-1) for r, length in rows]
                ee = [e[r, :, select(length), :128].reshape(-1) for r, length in rows]
                result[name + "/" + region] = compare_values(
                    torch.cat(aa) if aa else a.reshape(-1)[:0],
                    torch.cat(ee) if ee else e.reshape(-1)[:0],
                    name + "/" + region,
                )
    return result
