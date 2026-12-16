"""Read defined ELF symbols without probing a compiler or requiring binutils."""

import struct

from flashinfer.runtime import SchemaError


def elf_symbols(payload: bytes, *, machine: int, elf_type: int, dynamic_only: bool = False):
    """Validate ELF64 little endian and return defined global/weak functions."""
    if len(payload) < 64 or payload[:6] != b"\x7fELF\x02\x01":
        raise SchemaError("expected a little-endian ELF64 artifact")
    header = struct.unpack_from("<HHIQQQIHHHHHH", payload, 16)
    if header[0] != elf_type or header[1] != machine:
        raise SchemaError(
            "ELF type/machine mismatch: got %s/%#x, expected %s/%#x" % (header[0], header[1], elf_type, machine)
        )
    offset, size, count = header[5], header[10], header[11]
    if size != 64 or not count or offset + size * count > len(payload):
        raise SchemaError("invalid ELF section table")
    sections = [struct.unpack_from("<IIQQQQIIQQ", payload, offset + i * size) for i in range(count)]
    names = set()
    for section in sections:
        if section[1] not in ((11,) if dynamic_only else (2, 11)):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        if section[6] >= count or section[9] != 24 or section[5] % 24:
            raise SchemaError("invalid ELF symbol table")
        strings = sections[section[6]]
        if strings[4] + strings[5] > len(payload) or section[4] + section[5] > len(payload):
            raise SchemaError("ELF symbol/string table is truncated")
        data = payload[strings[4] : strings[4] + strings[5]]
        for pos in range(section[4], section[4] + section[5], 24):
            name, info, _, index, _, _ = struct.unpack_from("<IBBHQQ", payload, pos)
            if info >> 4 in (1, 2) and info & 15 in (2, 10) and index != 0:
                end = data.find(b"\0", name)
                if end < 0:
                    raise SchemaError("invalid ELF symbol name")
                names.add(data[name:end].decode("utf-8"))
    return frozenset(names)


def elf_glibc_requirement(payload: bytes):
    """Return the highest ``(major, minor)`` glibc version the ELF asks for.

    Read from ``.gnu.version_r``, the table the dynamic linker itself checks, so
    the answer is the requirement the loader enforces rather than a guess from
    the build host. ``None`` when the object names no glibc version.
    """
    if len(payload) < 64 or payload[:6] != b"\x7fELF\x02\x01":
        raise SchemaError("expected a little-endian ELF64 artifact")
    header = struct.unpack_from("<HHIQQQIHHHHHH", payload, 16)
    offset, size, count = header[5], header[10], header[11]
    if size != 64 or not count or offset + size * count > len(payload):
        raise SchemaError("invalid ELF section table")
    sections = [struct.unpack_from("<IIQQQQIIQQ", payload, offset + i * size) for i in range(count)]
    highest = None
    for section in sections:
        if section[1] != 0x6FFFFFFE:  # SHT_GNU_verneed
            continue
        if section[6] >= count:
            raise SchemaError("invalid ELF version requirement table")
        strings = sections[section[6]]
        if strings[4] + strings[5] > len(payload) or section[4] + section[5] > len(payload):
            raise SchemaError("ELF version/string table is truncated")
        data = payload[strings[4] : strings[4] + strings[5]]
        entry = section[4]
        end = section[4] + section[5]
        for _ in range(section[7] or 1 << 16):  # sh_info counts the Verneed entries.
            if entry + 16 > end:
                raise SchemaError("ELF version requirement entry is truncated")
            _, aux_count, _, aux_offset, next_offset = struct.unpack_from("<HHIII", payload, entry)
            auxiliary = entry + aux_offset
            for _ in range(aux_count):
                if auxiliary + 16 > end:
                    raise SchemaError("ELF version requirement entry is truncated")
                _, _, _, name, aux_next = struct.unpack_from("<IHHII", payload, auxiliary)
                stop = data.find(b"\0", name)
                if stop < 0:
                    raise SchemaError("invalid ELF version name")
                label = data[name:stop].decode("utf-8")
                if label.startswith("GLIBC_"):
                    parts = label[6:].split(".")
                    if len(parts) >= 2 and all(p.isdigit() for p in parts[:2]):
                        version = (int(parts[0]), int(parts[1]))
                        highest = version if highest is None else max(highest, version)
                if not aux_next:
                    break
                auxiliary += aux_next
            if not next_offset:
                break
            entry += next_offset
    return highest
