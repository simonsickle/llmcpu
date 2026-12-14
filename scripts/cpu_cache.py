"""Read cache sizes and sharing masks without changing any system settings."""
import ctypes
import functools
import json
import os
from pathlib import Path
import struct


def windows_caches():
    # GetLogicalProcessorInformationEx(RelationCache). This build is x64.
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OSError("The Windows desktop build requires 64-bit Python.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetLogicalProcessorInformationEx
    length = ctypes.c_uint32()
    query(2, None, ctypes.byref(length))
    data = ctypes.create_string_buffer(length.value)
    if not query(2, data, ctypes.byref(length)):
        raise ctypes.WinError(ctypes.get_last_error())
    offset = 0
    while offset < length.value:
        kind, size, level, ways, line, capacity, typ, count = struct.unpack_from("<IIBBHII18xH", data, offset)
        # Earlier SDKs reserve the GroupCount field and report one mask.
        count = count or 1
        if kind != 2 or size < 40 + 16*count or offset + size > length.value:
            raise OSError("Invalid Windows cache topology record")
        mask = 0
        for j in range(count):
            bits, group = struct.unpack_from("<QH", data, offset + 40 + 16*j)
            mask |= bits << (64*group)
        if typ in (0, 2):
            yield (level, capacity, line, ways, mask)
        offset += size


def linux_caches():
    for entry in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        def read(name):
            return (entry / name).read_text(encoding="ascii").strip()
        if read("type") not in ("Unified", "Data"):
            continue
        capacity = read("size")
        factor = {"K": 1024, "M": 1024**2, "G": 1024**3}.get(capacity[-1], 1)
        size = int(capacity[:-1] if factor != 1 else capacity) * factor
        yield (int(read("level")), size, int(read("coherency_line_size")),
               int(read("ways_of_associativity")), int(read("shared_cpu_map").replace(",", ""), 16))


@functools.cache
def topology():
    records = windows_caches() if os.name == "nt" else linux_caches()
    return tuple(sorted(set(records)))


def desktop_layout(records):
    """Check the exact processor numbering and L2 sharing assumed by the preset."""
    l2 = {(size, mask) for level, size, _, _, mask in records if level == 2}
    p = {(2 << 20, 3 << i) for i in range(0, 16, 2)}
    e = {(4 << 20, 15 << i) for i in range(16, 32, 4)}
    return l2 == p | e


def report():
    rows = {}
    for level, size, line, ways, mask in topology():
        record = rows.setdefault((level, size, line, ways), dict(
            level=level, capacity_bytes=size, line_bytes=line, ways=ways, sharing_masks=[]))
        record["sharing_masks"].append(hex(mask))
    return dict(logical_processors=os.cpu_count(), caches=list(rows.values()),
                matches_desktop_layout=desktop_layout(topology()))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
