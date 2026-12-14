"""Read Americas 1.0.2.1 XSX compute captures without modifying shaders or roots.

Each .inputs record is 32 ASCII hex digits, two little-endian byte lengths,
then shader and root DXBC containers. The application's E2DC PRIV layout
below is inferred from this capture. It is not a general Xbox or DXBC ABI.
Compare binding keys only, excluding sampler filtering and addressing state.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re
import struct
import zlib


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def part(data, offset, size):
    require(0 <= offset <= len(data) and 0 <= size <= len(data) - offset,
            f"range {offset}+{size} outside {len(data)} bytes")
    return data[offset:offset + size]


def read(data, offset, fmt):
    return struct.unpack("<" + fmt, part(data, offset, struct.calcsize("<" + fmt)))


def records(stream):
    # Refuse oversized records before allocating or decompressing any data.
    while header := stream.read(40):
        require(len(header) == 40, "truncated .inputs header")
        key, a, b = read(header, 0, "32sII")
        require(re.fullmatch(rb"[0-9a-fA-F]{32}", key), "invalid .inputs hash")
        require(0 < a <= 16 << 20 and 0 < b <= 1 << 20, "invalid .inputs lengths")
        shader, root = stream.read(a), stream.read(b)
        require(len(shader) == a and len(root) == b, "truncated .inputs payload")
        yield key.decode().lower(), shader, root


def chunks(data):
    size, count = read(data, 24, "II")
    require(data[:4] == b"DXBC" and size == len(data) and 0 < count <= 64,
            "invalid DXBC container")
    result = {}
    end = 32 + count * 4
    for off in sorted(read(data, 32, f"{count}I")):
        name, length = read(data, off, "4sI")
        require(off >= end and name not in result, "overlapping or duplicate DXBC chunk")
        result[name] = part(data, off + 8, length)
        end = off + 8 + length
    return result


def native(dxil):
    shader, words, magic = read(dxil, 0, "II4s")
    tag, n, start = read(dxil, 24, "4sII")
    require(shader >> 16 == 5 and words * 4 == len(dxil) and magic == b"DXIL"
            and tag == b"XDAT" and start == 36 and n <= 64, "expected XDAT compute")
    entries = [read(dxil, start + 12 * i, "III") for i in range(n)]
    end, blob = start + n * 12, None
    for kind, off, size in sorted(entries, key=lambda row: row[1]):
        require(end <= off and off + size <= len(dxil), "invalid XDAT directory")
        end = off + size
        if kind == 13:
            require(blob is None, "duplicate XBCH entry")
            blob = part(dxil, off, size)
    require(blob, "missing XBCH entry")
    tag, version, packed, size = read(blob, 0, "4sIQQ")
    require(tag == b"XBCH" and version == 3 and packed == len(blob) - 24
            and 0 < size <= 16 << 20, "invalid XBCH envelope")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(blob[24:], size + 1)
    require(decoder.eof and not decoder.unused_data and len(raw) == size
            and read(raw, 0, "4sIQ") == (b"FSSM", 0x101, size - 16), "invalid FSSM stream")
    data = raw[16:]
    rec, = read(data, 96, "Q")
    require(rec >= 104, "invalid FSSM compute offset")
    code, length = read(data, rec, "QQ")
    layout, used, n, m = read(data, rec + 40, "QQII")
    require(length > 0 and length % 4 == 0, "invalid compute code length")
    end = rec + 136
    for offset, size in sorted(((code, length), (layout, n * 20), (used, m * 20))):
        if size:
            require(offset >= end and offset + size <= len(data), "invalid FSSM ranges")
            end = offset + size
    return (struct.iter_unpack("<5I", part(data, layout, n * 20) if n else b""),
            struct.iter_unpack("<5I", part(data, used, m * 20) if m else b""),
            read(data, rec + 124, "3I"))


@dataclass
class Layout:
    flags: int
    # Parameter ABI and public register names are separate comparisons.
    params: list[tuple[str, int]] = field(default_factory=list)
    # (slot, descriptor ordinal) -> (kind, space, register). Non-table
    # arguments occupy ordinal zero. Sampler ordinals are independent.
    keys: dict[tuple[int, int], tuple[str, int, int]] = field(default_factory=dict)
    samplers: list[tuple[str, int, int]] = field(default_factory=list)


def private(data):
    magic, count, flags, sizes, views, ns = read(data, 0, "HH4B")
    require(magic == 0xe2dc and count <= 64 and not flags & ~12, "unsupported PRIV header")
    result = Layout(flags << 8)
    pos = 8
    tables = constants = descriptors = 0
    for slot in range(count):
        header, = read(data, pos, "H")
        pos += 2
        kind = header & 3
        if kind == 1:
            words = (header >> 2) & 31
            require(words, "empty PRIV root constant")
            constants += words
            result.params.append(("constants", words))
            result.keys[slot, 0] = ("b", 0, header >> 7)
        elif kind == 2:
            require(not header & 12, "unsupported PRIV root descriptor")
            descriptors += 1
            result.params.append(("srv", 2))
            result.keys[slot, 0] = ("t", (header >> 4) & 3, header >> 6)
        else:
            require(kind == 0 and header >> 4, "unsupported PRIV parameter")
            tables += 1
            result.params.append(("table", 1))
            space = (header >> 2) & 3
            ordinal = 0
            # Empty runs take one zero byte. Nonempty runs encode count
            # and bit width followed by MSB-first packed register numbers.
            for letter in "tubs":
                if part(data, pos, 1) == b"\0":
                    pos += 1
                    continue
                run, = read(data, pos, "H")
                pos += 2
                n, width = run >> 4, (run & 15) + 3
                require(0 < n <= (header >> 4) - ordinal, "invalid PRIV table run")
                size = (n * width + 7) // 8
                bits = int.from_bytes(part(data, pos, size), "big")
                pos += size
                for j in range(n):
                    reg = (bits >> (size * 8 - (j + 1) * width)) & ((1 << width) - 1)
                    result.keys[slot, ordinal] = (letter, space, reg)
                    ordinal += 1
            require(ordinal == header >> 4, "incomplete PRIV table")
    require(tables == (sizes & 7) and constants == sizes >> 3 and descriptors == views,
            "inconsistent PRIV parameter counts")
    for _ in range(ns):
        key = part(data, pos, 9)[8]
        pos += 9
        result.samplers.append(("s", key >> 6, key & 63))
    keys = [*result.keys.values(), *result.samplers]
    require(len(keys) == len(set(keys)), "repeated PRIV register")
    require(len(data) == ((pos + 3) & ~3) and not any(data[pos:]), "invalid PRIV padding")
    return result


def registered(data):
    version, count, start, ns, samplers, flags = read(data, 0, "6I")
    require(version == 2 and count <= 64 and ns <= 128, "expected RTS0 version 1.1")
    result = Layout(flags)
    for slot in range(count):
        kind, visibility, offset = read(data, start + slot * 12, "3I")
        require(visibility == 0, "expected compute-visible RTS0 arguments")
        if kind == 0:
            result.params.append(("table", 1))
            n, ranges = read(data, offset, "II")
            require(0 < n <= 1024, "invalid RTS0 range count")
            end = 0
            for i in range(n):
                t, size, reg, space, _, first = read(data, ranges + i * 24, "6I")
                if first == 0xffffffff:
                    first = end
                end = first + size
                require(t < 4 and size and end <= 4096 and reg + size <= 1 << 32,
                        "unsupported RTS0 range")
                for j in range(size):
                    require((slot, first + j) not in result.keys, "overlapping RTS0 ranges")
                    result.keys[slot, first + j] = ("tubs"[t], space, reg + j)
        elif kind in (1, 3):
            reg, space, value = read(data, offset, "3I")
            result.params.append(("constants", value) if kind == 1 else ("srv", 2))
            result.keys[slot, 0] = ("b" if kind == 1 else "t", space, reg)
        else:
            raise ValueError(f"unsupported RTS0 parameter type {kind}")
    for i in range(ns):
        reg, space, visibility = read(data, samplers + 52 * i + 40, "3I")
        require(visibility == 0, "expected compute-visible RTS0 sampler")
        result.samplers.append(("s", space, reg))
    return result


def check_shader(source, dxil, psv):
    layout, used, group = native(dxil)
    size, = read(psv, 0, "I")
    require(size >= 48 and psv[28:29] == b"\x05" and read(psv, 40, "3I") == group,
            "PSV0 stage or group differs from FSSM")
    count, = read(psv, 4 + size, "I")
    reflected = Counter()
    if count:
        require(read(psv, 8 + size, "I") == (24,), "unsupported PSV0 resource stride")
        resources = part(psv, 12 + size, count * 24)
        for kind, space, reg, last, _, _ in struct.iter_unpack("<6I", resources):
            require(1 <= kind <= 9 and reg == last, "unsupported PSV0 resource range")
            reflected[("-sbtttuuuu"[kind], space, reg)] += 1

    # FSSM has one record per physical declaration, including unused views.
    # The second list names only those consumed and must cover PSV0 exactly.
    seen, bases, occupied = set(), {}, set()
    flags = 0
    for kind, offset, words, reg, user in layout:
        slot = user >> 8
        if kind != 4:
            # All members of a table share one pointer. Other arguments
            # and the implicit heap pointers must occupy disjoint SGPRs.
            base = user & 255
            require(words and base + words <= 32, "invalid FSSM user register range")
            if (kind, slot) not in bases:
                window = set(range(base, base + words))
                require(occupied.isdisjoint(window), "overlapping FSSM user registers")
                occupied.update(window)
                bases[kind, slot] = base
            require(bases[kind, slot] == base, "inconsistent FSSM table pointer")
        if kind in (5, 6):
            flag = 1 << (kind + 5)
            require(not flags & flag and (offset, words, reg) == (0, 1, 0),
                    "invalid FSSM direct heap declaration")
            flags |= flag
            continue
        require(kind in (0, 1, 3, 4) and offset % 8 == 0, "unsupported FSSM root type")
        if kind == 4:
            require(slot < len(source.samplers) and not words and not offset,
                    "invalid FSSM sampler declaration")
            key = source.samplers[slot]
        else:
            require(slot < len(source.params) and source.params[slot] == (
                {0: "constants", 1: "srv", 3: "table"}[kind], words), "FSSM/PRIV parameter mismatch")
            key = source.keys.get((slot, offset // 8))
        address = (kind, offset, user)
        require(key and key[2] == reg and address not in seen, "FSSM/PRIV register mismatch")
        seen.add(address)
    require(flags == source.flags and len(seen) == len(source.keys) + len(source.samplers),
            "FSSM/PRIV heap or declaration count mismatch")
    for tag, offset, reg, _, meta in used:
        kind, letter = tag >> 8, tag & 255
        user = meta >> 8
        require((kind, offset, user) in seen and letter < 4, "undeclared FSSM used binding")
        slot = user >> 8
        key = source.samplers[slot] if kind == 4 else source.keys[slot, offset // 8]
        require(key[0] == "tsbu"[letter] and key[2] == reg and reflected[key] == 1,
                f"FSSM/PRIV/PSV0 disagree at slot {slot}, offset {offset}")
        reflected[key] -= 1
    require(not any(reflected.values()), "unmatched PSV0 declaration")
    return {key for key in reflected if key[0] == "s"}


def compare(source, root):
    if source.params != root.params:
        yield "parameters", f"{source.params} vs {root.params}"
    if source.flags != root.flags:
        yield "flags", f"{source.flags:#x} vs {root.flags:#x}"

    def label(key):
        return f"{key[0]}{key[2]} space{key[1]}" if key else "absent"

    # Compare both directions. An extra registered entry also changes the
    # logical layout even when every declaration in the shader is covered.
    for slot, index in sorted(source.keys.keys() | root.keys.keys()):
        a, b = source.keys.get((slot, index)), root.keys.get((slot, index))
        if a != b:
            category = "table" if (slot < len(source.params) and
                                   source.params[slot][0] == "table") else "root"
            yield category, f"slot {slot}[{index}] {label(a)} vs {label(b)}"
    for i in range(max(len(source.samplers), len(root.samplers))):
        a = source.samplers[i] if i < len(source.samplers) else None
        b = root.samplers[i] if i < len(root.samplers) else None
        if a != b:
            yield "sampler", f"sampler[{i}] {label(a)} vs {label(b)}"


def summarize(path, prefixes):
    counts = Counter()
    roots, layouts, found = set(), set(), set()
    total = 0
    with path.open("rb") as stream:
        for total, (key, shader, raw) in enumerate(records(stream), 1):
            try:
                parts = chunks(shader)
                require(parts[b"HASH"][4:].hex() == key, "capture key differs from HASH")
                source = private(parts[b"PRIV"])
                samplers = check_shader(source, parts[b"DXIL"], parts[b"PSV0"])
                root = registered(chunks(raw)[b"RTS0"])
            except (KeyError, ValueError, zlib.error) as error:
                raise ValueError(f"record {total} {key} — {error}") from error
            roots.add(raw)
            layouts.add(parts[b"PRIV"])
            selected = {p for p in prefixes if key.startswith(p)}
            found.update(selected)
            differences = set()
            if selected:
                print(f"record {total} {key}  PRIV vs registered RTS0")
            for category, description in compare(source, root):
                differences.add(category)
                if selected:
                    print(f"  {category}  {description}")
            if selected and not differences:
                print("  equal")
            counts.update(differences)
            # A declaration elsewhere in the list can satisfy the same
            # reflected key. Keep order differences separate from absence.
            counts["missing"] += not samplers.issubset(root.samplers)
            counts["physical"] += not differences.intersection({"parameters", "flags"})
            counts["equal"] += not differences
    require(total, "empty .inputs file")
    require(found == set(prefixes), f"unmatched hash prefix {sorted(set(prefixes) - found)}")
    print(f"records={total} distinct_priv={len(layouts)} distinct_roots={len(roots)}")
    print(f"PRIV/FSSM/PSV0 consistent={total}  root parameters+flags equal={counts['physical']}"
          f"  all binding keys equal={counts['equal']}")
    print("records differing from RTS0  " + "  ".join(
        f"{kind}={counts[kind]}" for kind in ("parameters", "flags", "table", "root", "sampler")))
    print(f"records missing a reflected sampler key in RTS0={counts['missing']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--hash", action="append", default=[], type=str.lower, metavar="PREFIX",
                        help="show all differences for this shader hash prefix (repeatable)")
    args = parser.parse_args()
    if not all(re.fullmatch("[0-9a-f]{1,32}", prefix) for prefix in args.hash):
        parser.error("hash prefixes must be 1 to 32 hex digits")
    try:
        summarize(args.inputs, args.hash)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
