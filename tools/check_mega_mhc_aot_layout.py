"""Compare Ascend950 MegaMHC AOT images built with the same CANN toolchain.

Use a combined baseline and a compact candidate, each with its generated
variant table. Check every static specialization, including local functions
and padding except for trailing zeros on appended entries. Report section shifts. Shared keys need device tests.
"""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_image(path, key_count):
    if path.is_dir():
        matches = list(path.rglob("FiMegaMhcDeepGemm_*.o"))
        require(len(matches) == 1, f"Expected one MegaMHC kernel under {path}, found {len(matches)}")
        path = matches[0]
    readelf = shutil.which("readelf")
    if readelf is None:
        raise FileNotFoundError("GNU readelf is required to inspect MegaMHC AOT images")
    readelf = str(Path(readelf).resolve(strict=True))
    image = path.read_bytes()
    print(path.name, hashlib.sha256(image).hexdigest())
    sections = subprocess.check_output([readelf, "-WS", "--", str(path)], text=True)
    match = re.search(r"\[\s*(\d+)\]\s+\.text\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)", sections)
    require(match, f"No .text in {path}")
    address, offset, size = (int(x, 16) for x in match.groups()[1:])
    text = image[offset : offset + size]
    require(len(text) == size, f"Truncated text in {path}")
    symbols = subprocess.check_output([readelf, "-Ws", "--", str(path)], text=True)
    entries = {}
    for line in symbols.splitlines():
        fields = line.split()
        if len(fields) != 8 or fields[3:5] != ["FUNC", "GLOBAL"] or fields[6] != match[1]:
            continue
        name = re.fullmatch(r"FiMegaMhcDeepGemm_\w+_(\d+)_mix_(aic|aiv)", fields[7])
        if name:
            key = int(name[1]), name[2]
            start = int(fields[1], 16) - address
            length = int(fields[2])
            require(key not in entries and 0 <= start < start + length <= size, f"Invalid entry {key}")
            entries[key] = start, length
    expected = {(i, engine) for i in range(key_count) for engine in ("aic", "aiv")}
    require(entries.keys() == expected, f"Unexpected tiling key set in {path}")
    return text, entries


def code_ranges(path, key_count):
    """Include local vector functions and alignment up to the next global entry."""
    text, entries = read_image(path, key_count)
    result = {}
    end = len(text)
    for key, (start, size) in sorted(entries.items(), key=lambda row: row[1][0], reverse=True):
        require(start + size <= end, f"Overlapping entries at {key}")
        result[key] = start, size, text[start:end]
        end = start
    return result


def variants(path):
    source = path.read_text(encoding="utf-8")
    table = source.split("kKernelVariants[] = {", 1)[1].split("};", 1)[0]
    rows = [tuple(field.strip() for field in row.split(",")) for row in re.findall(r"\{([^{}]+)\}", table)]
    require(rows and all(len(row) == 12 for row in rows), f"Invalid variants in {path}")
    # A shared key can have the same maximum stage count as an exact tail.
    boundary = re.search(r"kFirstWideTailVariant\s*=\s*(\d+)u", source)
    first_wide = int(boundary[1]) if boundary else len(rows)
    for group in (rows[:first_wide], rows[first_wide:]):
        require(len(set(group)) == len(group), f"Duplicate variants in {path}")
    return rows


def check(reference, candidate, mapping, cores, first_wide):
    for engine in ("aic", "aiv"):
        shifts = set()
        for old, new in mapping:
            before, size, code = reference[old, engine]
            after, actual_size, actual = candidate[new, engine]
            label = f"{cores} cores, {engine} key {old} -> {new}"
            require(size == actual_size, f"Function size changed at {label}")
            if new >= first_wide:
                # The original image padded some full-block entries. Appended
                # entries have different neighbours. Check all non-padding bytes.
                require(code[:size] == actual[:size], f"Instructions changed at {label}")
                require(code[size:].rstrip(b"\0") == actual[size:].rstrip(b"\0"), f"Local code changed at {label}")
            else:
                require(code == actual, f"Instructions or padding changed at {label}")
            shifts.add(after - before)
        print(f"{cores} cores {engine}: {len(mapping)} static entries match, byte shifts {sorted(shifts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Original 1024-key combined image or package")
    parser.add_argument("reference_table", type=Path, help="Generated header for the original image")
    parser.add_argument("candidate", type=Path, help="Compact image or package")
    args = parser.parse_args()
    table = (
        Path(__file__).resolve().parents[1]
        / "csrc/kernels/models/deepseek_v4_1/mega_mhc/op_host/arch35/mega_mhc_deep_gemm_variants.h"
    )
    original = variants(args.reference_table)
    current = variants(table)
    require(len(original) == 1019 and len(current) == 439, "Recheck the variant counts")
    first_wide = 414
    reference = code_ranges(args.reference, 1024)
    candidate = code_ranges(args.candidate, len(current))
    old_keys = {row: key for key, row in enumerate(original)}
    for cores, count in ((28, 42), (32, 58), (36, 82)):
        mapping = []
        for key, row in enumerate(current):
            if row[0] == f"{cores}u" and (row[1] == "5120u" or row[8] == "true" or key >= first_wide):
                require(row in old_keys, f"No baseline for key {key}")
                mapping.append((old_keys[row], key))
        require(len(mapping) == count, f"Recheck static keys for {cores} cores")
        check(reference, candidate, mapping, cores, first_wide)


if __name__ == "__main__":
    main()
