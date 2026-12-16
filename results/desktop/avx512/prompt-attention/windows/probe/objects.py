"""Check all four Windows prompt entry points before and after the Linux link."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
PRIOR = Path("results/desktop/avx512/windows-paired/probe/objects.py")
ROOT = next(parent for parent in HERE.parents if (parent/PRIOR).is_file())
EXPECTED = "c6ec7d9ea53beb420ad2190478a6cefda00766a71230dad9370897528e452bb7"


def digest(data):
    return sha256(data).hexdigest()


if digest((ROOT/PRIOR).read_bytes()) != EXPECTED:
    raise ValueError("Changed object reader")
spec = spec_from_file_location("paired_objects", ROOT/PRIOR)
reader = module_from_spec(spec)
spec.loader.exec_module(reader)
# This private module instance uses the original relocation checks and
# the prompt operator's four externally visible symbol names.
NAMES = {"llmcpu_fa512_"+k for k in ("scores", "values", "pack", "classify")}
reader.NAMES = NAMES
coff, elf, need = reader.coff, reader.elf, reader.need


def caller(data, code, entries):
    """Require the identical instruction span at its actual linked symbol addresses."""
    need(data[:7] == b"\x7fELF\x02\x01\x01", "Expected little-endian ELF64")
    kind, machine = struct.unpack_from("<HH", data, 16)
    need(kind in (2, 3) and machine == 62, "Expected x86-64 executable")
    pos = struct.unpack_from("<Q", data, 40)[0]
    size, count, names = struct.unpack_from("<HHH", data, 58)
    need(size == 64 and 0 < names < count, "Section header")
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, pos+size*i) for i in range(count)]

    def body(h):
        return reader.part(data, h[4], h[5])

    labels = body(headers[names])
    idx, = (i for i,h in enumerate(headers) if reader.string(labels, h[0]) == ".text")
    text = headers[idx]
    need(text[1] == 1 and text[2]&4, "Non-executable text")
    where = body(text).find(code)
    need(where >= 0 and body(text).count(code) == 1, "Linked instruction span changed")
    table, = (h for h in headers if h[1] == 2)
    need(table[9] == 24, "Symbol table")
    strings = body(headers[table[6]])
    found = {}
    for name, info, _, section, value, _ in struct.iter_unpack("<IBBHQQ", body(table)):
        if info>>4 != 1:
            continue
        label = reader.string(strings, name)
        if label in NAMES:
            need(section == idx and label not in found, "Unexpected linked symbol "+label)
            found[label] = value-text[3]-where
    need(found == entries, "Link changed entry point offsets")


def inspect(windows, linux=None, binary=None, reference=None):
    raw = windows.read_bytes()
    code, entries, metadata = coff(raw)
    report = dict(bytes=len(code), offsets=entries, imports=[], text_relocations=0,
                  coff_sha256=digest(raw), text_sha256=digest(code), metadata=metadata)
    if linux:
        data = linux.read_bytes()
        need(elf(data) == (code, entries), "Objcopy changed instructions or entry points")
        report["elf_sha256"] = digest(data)
    if binary:
        need(linux, "The caller requires the ELF object")
        data = binary.read_bytes()
        caller(data, code, entries)
        report["caller_sha256"] = digest(data)
    if reference:
        data = reference.read_bytes()
        need(coff(data) == (code, entries, metadata), "Different CMake object")
        report["reference_sha256"] = digest(data)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("linux", type=Path, nargs="?")
    parser.add_argument("--caller", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.windows, args.linux, args.caller, args.reference), sort_keys=True))
