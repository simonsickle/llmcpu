"""Read cache sizes and sharing masks without changing any system settings."""
import ctypes
import functools
import json
import os
from pathlib import Path
import struct


def _quota_limit(limit, cgroup, membership):
    # A cgroup v2 parent can throttle a child even when the child's own
    # cpu.max says "max". Also check the visible root in containers.
    groups = [cgroup]
    try:
        for line in membership.read_text().splitlines():
            if line.startswith("0::/"):
                parts = Path(line[3:]).parts[1:]
                if ".." not in parts:
                    for part in parts:
                        groups.append(groups[-1] / part)
                break
    except (OSError, UnicodeError):
        pass
    for group in groups:
        try:
            quota, period = map(int, (group / "cpu.max").read_text(encoding="ascii").split())
        except (OSError, ValueError):
            continue  # Missing, unlimited or malformed.
        if quota > 0 and period > 0:
            # Round fractional CPUs up as in the standalone runner.
            limit = min(limit, (quota + period - 1) // period)
    return limit


def linux_worker_limit(limit, mask=None, *, cgroup=Path("/sys/fs/cgroup"),
                       membership=Path("/proc/self/cgroup"), cpus=Path("/sys/devices/system/cpu")):
    """Size an automatic Linux worker pool without changing process affinity."""
    limit = _quota_limit(limit, cgroup, membership)
    bits = int(mask, 16) if mask else 0
    if bits > 0:
        limit = min(limit, bits.bit_count())
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return limit
    if bits > 0:
        allowed = {cpu for cpu in allowed if bits & (1 << cpu)}
    limit = min(limit, max(1, len(allowed)))
    if limit == 1:
        return limit

    # Count only distinct cores with an allowed hardware thread. In
    # particular, a taskset need not include the first sibling of a core.
    cores = set()
    for cpu in sorted(allowed):
        path = cpus / f"cpu{cpu}" / "topology" / "thread_siblings"
        try:
            siblings = int(path.read_text(encoding="ascii").replace(",", ""), 16)
        except (OSError, ValueError):
            return limit
        if siblings <= 0 or not (siblings & (1 << cpu)):
            return limit
        cores.add(siblings)
        if len(cores) == limit:
            break
    return len(cores)


def windows_affinity():
    """Return the current process mask only on a single x64 processor group."""
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetActiveProcessorGroupCount.restype = ctypes.c_ushort
        if kernel.GetActiveProcessorGroupCount() != 1:
            return None
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.GetCurrentProcess())
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
            # A zero result can mean the process spans multiple groups.
            return process.value & system.value or None
    except (AttributeError, OSError):
        pass
    return None


def windows_worker_limit(limit, mask, affinity):
    """Cap implicit counts. The user's explicit mask goes to the runtime unchanged."""
    bits = int(mask, 16) if mask else 0
    if affinity:
        usable = affinity & bits if bits > 0 else affinity
        limit = min(limit, max(1, usable.bit_count()))
    elif bits > 0:
        limit = min(limit, bits.bit_count())
    return limit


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
