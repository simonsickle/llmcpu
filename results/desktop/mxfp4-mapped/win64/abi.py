"""Portable checks for the x64 MXFP4 bridge. Uses only the Python standard library."""
from hashlib import sha256
import re
import struct

NAMES = ["llmcpu_mx_mapped_" + suffix for suffix in ("dual", "2", "3")]
FAIL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
PASS = "PASS mapped reference rows=309760 widths=1..16 E8M0=256"
FALLBACK = "llmcpu MXFP4 x8 mapped fallback"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(path):
    return digest(path.read_bytes())


def valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def full_coverage(log):
    return log.splitlines() == [PASS, FALLBACK, "Entered 3 of 3 Win64 assembly wrappers"]


def validate_probe(case, negative, positive, calls):
    require(case in ("v1", "v2"), "Unknown probe")
    require(negative.splitlines() == [FAIL], "The deliberate XMM6 clobber escaped detection")
    if case == "v1":
        require(positive.splitlines() == [PASS, FALLBACK, "Entered 1 of 3 Win64 assembly wrappers"]
                and not full_coverage(positive), "Expected the historical one-wrapper rejection")
    else:
        require(full_coverage(positive), "Missing Win64 wrapper or incorrect mapped result")
    require(sorted(calls) == sorted(NAMES[:1] if case == "v1" else NAMES), "Call-site mismatch")


def validate_coff(record):
    """Require real x64 unwind rows for the three Windows entry points."""
    require(record["machine"] == 0x8664 and valid_hash(record["file_sha256"]), "COFF machine")
    require(set(record["symbols"]) == set(NAMES), "COFF exports")
    sizes = record["sections"]
    require(set(sizes) == {".text", ".rdata", ".pdata", ".xdata"} and
            all(valid_hash(s["sha256"]) and s["bytes"] > 0 for s in sizes.values()), "COFF sections")
    pdata = bytes.fromhex(record["pdata"])
    xdata = bytes.fromhex(record["xdata"])
    for name, data, size in ((".pdata", pdata, 36), (".xdata", xdata, 156)):
        require(len(data) == size and sizes[name] == dict(sha256=digest(data), bytes=size),
                "Unwind section mismatch " + name)
    # IMAGE_REL_AMD64_ADDR32NB relocations on each RUNTIME_FUNCTION field.
    require(record["pdata_relocations"] == [[4*i, ".xdata" if i%3 == 2 else ".text", 3]
                                            for i in range(9)], "Incorrect .pdata relocations")
    last = 0
    for i, name in enumerate(NAMES):
        begin, end, info = struct.unpack_from("<III", pdata, 12*i)
        require(last <= begin < end <= sizes[".text"]["bytes"] and info == 52*i and
                begin == record["symbols"][name], "Wrong runtime function " + name)
        last = end
        row = xdata[info:info+52]
        require(row[:4] == bytes((1, 74, 24, 0)), "UNWIND_INFO header")
        # UWOP_SAVE_XMM128 stores the offset in 16-byte units.
        for j, pc in enumerate((74, 65, 56, 50, 44, 38, 32, 26, 20, 14)):
            reg = 15-j
            require(struct.unpack_from("<BBH", row, 4+j*4) == (pc, reg*16+8, reg-6),
                    f"{name} XMM{reg} unwind slot")
        # UWOP_ALLOC_LARGE for 21 eight-byte slots, then RSI and RDI pushes.
        require(row[44:] == bytes((9, 1, 21, 0, 2, 0x60, 1, 0x70)), "Unwind stack recovery")
    require(last == sizes[".text"]["bytes"], "Unexpected trailing code")
    references = record["references"]
    require(len(references) == 18, "Expected 18 PC-relative constants")
    position = 0
    for site, section, kind, addend in references:
        require(position <= site <= last-4 and section == ".rdata" and kind == 4 and
                0 <= addend < sizes[".rdata"]["bytes"], "Invalid PC-relative constant")
        position = site+4
    require(record["image_bytes"] == ((last+63)//64)*64 + sizes[".rdata"]["bytes"]
            and valid_hash(record["image_sha256"]), "Relocated image size")


def coff(data, with_image=False):
    """Read the COFF symbol table and small raw unwind sections directly."""
    machine, count, _, symoff, nsyms, opt, _ = struct.unpack_from("<HHIIIHH", data)
    require(machine == 0x8664 and opt == 0 and 4 <= count <= 64, "Expected AMD64 COFF object")
    stroff = symoff + 18*nsyms
    require(20+40*count <= symoff < stroff <= len(data)-4, "COFF symbol table")
    names = {}
    exports = {}
    sections = {}
    for i in range(count):
        label, _, _, n, ptr, rel, _, nr, _, _ = struct.unpack_from("<8sIIIIIIHHI", data, 20+i*40)
        name = label.rstrip(b"\0").decode("ascii")
        require(len(data) >= ptr+n and len(data) >= rel+10*nr and name not in sections, "COFF range")
        sections[name] = (i+1, data[ptr:ptr+n], rel, nr)
    i = 0
    while i < nsyms:
        raw, value, sec, _, kind, aux = struct.unpack_from("<8sIhHBB", data, symoff+18*i)
        if raw[:4] == bytes(4):
            offset = stroff + int.from_bytes(raw[4:], "little")
            require(stroff+4 <= offset < len(data), "COFF symbol name")
            raw = data[offset:data.index(b"\0", offset)]
        name = names[i] = raw.rstrip(b"\0").decode("ascii")
        if kind == 2 and sec == sections[".text"][0]:
            require(name not in exports, "Duplicate export")
            exports[name] = value
        i += 1+aux
    require(i == nsyms, "Truncated COFF auxiliary record")
    _, pdata, rel, nr = sections[".pdata"]
    relocations = []
    for i in range(nr):
        offset, symbol, kind = struct.unpack_from("<IIH", data, rel+10*i)
        relocations.append([offset, names[symbol], kind])
    # Lay out the two read-only sections together, so all internal
    # PC-relative displacements stay valid after the ELF linker moves them.
    _, text, rel, nr = sections[".text"]
    _, constants, _, cr = sections[".rdata"]
    require(cr == 0, "Unexpected relocation in constant table")
    start = (len(text)+63)//64*64
    image = bytearray(text + bytes(start-len(text)) + constants)
    references = []
    for i in range(nr):
        site, symbol, kind = struct.unpack_from("<IIH", data, rel+10*i)
        require(kind == 4 and names[symbol] == ".rdata", "Expected IMAGE_REL_AMD64_REL32")
        addend = struct.unpack_from("<i", text, site)[0]
        references.append([site, names[symbol], kind, addend])
        struct.pack_into("<i", image, site, start+addend-site-4)
    kept = {name: dict(bytes=len(part), sha256=digest(part)) for name, (_,part,_,_) in sections.items()
            if name in (".text",".rdata",".pdata",".xdata")}
    result = dict(machine=machine, file_sha256=digest(data), symbols=exports, sections=kept,
                  references=references, image_bytes=len(image), image_sha256=digest(image),
                  pdata=pdata.hex(), xdata=sections[".xdata"][1].hex(), pdata_relocations=relocations)
    validate_coff(result)
    return (result, bytes(image)) if with_image else result


def elf_table(data):
    require(data[:6] == b"\x7fELF\x02\x01", "Expected little-endian ELF64")
    offset = struct.unpack_from("<Q", data, 40)[0]
    width, count, index = struct.unpack_from("<HHH", data, 58)
    require(width == 64 and index < count and offset+count*width <= len(data), "ELF section table")
    table = [struct.unpack_from("<IIQQQQIIQQ", data, offset+i*width) for i in range(count)]
    names = data[table[index][4]:table[index][4]+table[index][5]]
    out = {}
    for entry in table:
        name = names[entry[0]:names.index(b"\0", entry[0])].decode("ascii")
        if name in (".text", ".rodata", ".rela.text"):
            part = data[entry[4]:entry[4]+entry[5]]
            require(len(part) == entry[5] > 0 and name not in out, "Invalid ELF section")
            out[name] = (entry[3],part)
    return out


def elf_sections(data):
    out = {name: dict(bytes=len(part), sha256=digest(part)) for name, (_,part) in elf_table(data).items()}
    require(len(out) == 3, "Incomplete ELF object")
    return out
