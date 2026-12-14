"""Rotate fresh local processes and measure launch through a correct natural answer."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from bench_desktop import QUESTION, evidence
from local import ROOT, chat, cpu_options, resolve_model, running
import weight_cache


def copy_unbuffered(source, path):
    """Windows CopyFileExW with NO_BUFFERING | FAIL_IF_EXISTS."""
    import ctypes as c
    from ctypes import wintypes as w
    copy = c.WinDLL("kernel32", use_last_error=True).CopyFileExW
    copy.argtypes = [w.LPCWSTR, w.LPCWSTR, c.c_void_p, c.c_void_p, c.c_void_p, w.DWORD]
    copy.restype = w.BOOL
    if not copy(str(source), str(path), None, None, None, 0x1001):
        raise c.WinError(c.get_last_error())
    if path.stat().st_size != source.stat().st_size:
        raise RuntimeError("Incomplete test copy")


@contextlib.contextmanager
def trial_files(model, engine, fresh_gguf, fresh_pack):
    """New local files via unbuffered I/O. Never evict system-wide caches."""
    if not fresh_gguf and not fresh_pack:
        yield model, None
        return
    base = ROOT / "local-runs"
    base.mkdir(exist_ok=True)
    use_pack = engine.removeprefix("cpu-") in weight_cache.PREPARED
    sources = weight_cache.shards(model) if fresh_gguf else []
    if use_pack:
        original = weight_cache.check(model)
        info = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    size = sum(p.stat().st_size for p in sources)
    if use_pack:
        size += sum(s["bytes"] for s in info["packed"].values())
    if shutil.disk_usage(base).free < size + (1 << 30):
        raise OSError(f"Insufficient space for a {size/2**30:.1f} GiB private test copy")
    with tempfile.TemporaryDirectory(dir=base, prefix="bench-copy-") as temp:
        dest = Path(temp)
        for source in sources:
            copy_unbuffered(source, dest / source.name)
        selected = dest / model.name if fresh_gguf else model
        if use_pack:
            for filename in info["packed"]:
                path = dest / filename
                copy_unbuffered(original / filename, path)
                info["packed"][filename] = weight_cache.identity(path)
            # Bind the temporary manifest to our copies, retaining the
            # original content hashes. Rehashing here would warm every page.
            for source in sources:
                info["sha256"][str(dest / source.name)] = info["sha256"].pop(str(source))
            info["sources"] = weight_cache.sources(selected)
            (dest / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
        yield selected, dest if use_pack else None


def process_counters(pid):
    """Resident pages include shared mappings. Faults include soft faults, not just reads from storage."""
    result = dict(working_mib=None, page_faults=None, kernel_s=None, user_s=None)
    if os.name != "nt":
        status = Path("/proc") / str(pid) / "status"
        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    result["working_mib"] = int(line.split()[1])/1024
        return result
    import ctypes as c
    from ctypes import wintypes as w

    class Counters(c.Structure):
        _fields_ = [("cb", w.DWORD), ("faults", w.DWORD),
                    ("peak", c.c_size_t), ("working", c.c_size_t), ("other", c.c_size_t * 6)]

    k = c.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    k.OpenProcess.restype = w.HANDLE
    k.CloseHandle.argtypes = [w.HANDLE]
    k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
    k.GetProcessTimes.argtypes = [w.HANDLE] + [c.POINTER(w.FILETIME)] * 4
    handle = k.OpenProcess(0x0400 | 0x0010, False, pid)
    if not handle:
        return result
    try:
        info = Counters()
        info.cb = c.sizeof(info)
        if k.K32GetProcessMemoryInfo(handle, c.byref(info), info.cb):
            result.update(working_mib=info.working/2**20, page_faults=info.faults)
        fields = [w.FILETIME() for _ in range(4)]
        if k.GetProcessTimes(handle, *(c.byref(field) for field in fields)):
            for name, value in zip(("kernel_s", "user_s"), fields[2:]):
                result[name] = (value.dwHighDateTime << 32 | value.dwLowDateTime)/1e7
    finally:
        k.CloseHandle(handle)
    return result


def trial(name, model, variant, ctx, pack_dir=None):
    backend, _, mode = variant.partition("-")
    threads, mask = (8, None) if backend == "cuda" else cpu_options(model, None, None)
    flags = ["-lv", "4"]
    if mode not in ("mapped", "stream-gguf", *weight_cache.PREPARED):
        flags.append("--no-warmup")
    with running(model, backend, threads, ctx, mask=mask, weights=mode or "repack",
                 bench=True, extra=flags, pack_dir=pack_dir) as c:
        ready = process_counters(c.pid)
        question = [dict(role="user", content=QUESTION)]
        first = chat(c, question, 512, display=False, cache=False)
        end = time.perf_counter() - c.started
        after = process_counters(c.pid)
    if (first["text"].strip().rstrip(".").lower() != "paris" or first["finish"] != "stop" or
            first["timings"].get("cache_n", 0)):
        raise RuntimeError(f"Invalid first answer from {name} {variant}")
    if mode in weight_cache.PREPARED and not any(line.startswith("llmcpu mapped ") for line in c.evidence):
        raise RuntimeError("No packed mapping evidence")
    if mode == "stream" and name != "qwen38" and "llmcpu selected expert read-ahead" not in c.evidence:
        raise RuntimeError("Missing selected expert read-ahead evidence")
    if mode == "stream-gguf" and name != "qwen38" and "llmcpu enabled GGUF expert streaming" not in c.evidence:
        raise RuntimeError("Missing GGUF expert streaming evidence")
    if backend == "cuda" and not any("offloaded " in line for line in c.evidence):
        raise RuntimeError("Missing CUDA offload evidence")
    return dict(model=model.name, engine=variant, ctx=ctx, threads=threads, mask=mask, batch=c.batch,
                checkpoints_disabled=c.checkpoints_disabled, ready_s=c.setup,
                first_s=end-first["wall_s"]+first["ttft_s"], visible_s=end-first["wall_s"]+first["visible_s"],
                finished_s=end, ready_mib=ready["working_mib"], finished_mib=after["working_mib"],
                ready_counters=ready, finished_counters=after, chat=first, evidence=c.evidence)


def command_trial(name, variant, ctx):
    """Include interpreter start, file discovery, server launch, chat and shutdown."""
    backend, _, mode = variant.partition("-")
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "scripts/local.py"), name, QUESTION,
           "--backend", backend, "--weights", mode or "repack", "--ctx", str(ctx), "--steps", "512"]
    env = dict(os.environ, LLMCPU_REPORT_COMMAND="1")
    first = last = None
    answer = bytearray()
    with tempfile.TemporaryFile() as log:
        start = time.perf_counter()
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
                              env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            for piece in iter(lambda: proc.stdout.read(1), b""):
                if piece.strip():
                    last = time.perf_counter() - start
                    if first is None:
                        first = last
                answer.extend(piece)
            status = proc.wait()
            elapsed = time.perf_counter() - start
        log.seek(0)
        lines = log.read().decode("utf-8", "replace").splitlines()
    records = [json.loads(line.removeprefix("LLMCPU_RESULT ")) for line in lines
               if line.startswith("LLMCPU_RESULT ")]
    if status or len(records) != 1:
        raise RuntimeError(f"Command exited with status {status}: " + "\n".join(lines[-5:])[:1000])
    record = records[0]
    evidence(variant, record["evidence"])
    chat_result = record["chat"]
    if (not first or not last or chat_result["finish"] != "stop" or chat_result["timings"].get("cache_n", 0)
            or answer.decode("utf-8").strip() != chat_result["text"].strip()
            or answer.decode("utf-8").strip().lower().rstrip(".") != "paris"):
        raise RuntimeError(f"Invalid console answer from {name} {variant}")
    return dict(model=name, engine=variant, ctx=ctx, visible_s=first,
                answer_s=last, exit_s=elapsed, **record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4", "inkling2", "qwen38"])
    p.add_argument("--engines", nargs="+", default=["stock", "cpu-repack", "cpu-adaptive", "cpu-mapped", "cuda"],
                   choices=["stock", "cpu-repack", "cpu-packed", "cpu-mapped", "cpu-resident", "cuda",
                            "cpu-stream", "cpu-stream-gguf", "cpu-preload", "cpu-adaptive"])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--command", action="store_true",
                   help="Measure the entire Python launcher command, including first and last answer bytes and exit")
    p.add_argument("--fresh-pack", action="store_true",
                   help="Windows only. Copy an entire pack per trial using unbuffered I/O before timing.")
    p.add_argument("--fresh-gguf", action="store_true",
                   help="Windows only. Copy every GGUF shard and any required pack before each trial.")
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("startup-%Y%m%d-%H%M%S.jsonl"))
    args = p.parse_args()
    if args.trials < 1 or args.ctx < 1024:
        p.error("Use a positive trial count and a context of at least 1024.")
    if args.command and (args.fresh_pack or args.fresh_gguf):
        p.error("The command benchmark uses normal file caching.")
    if args.fresh_pack and (os.name != "nt" or
                            any(e.removeprefix("cpu-") not in weight_cache.PREPARED for e in args.engines)):
        p.error("--fresh-pack requires Windows and prepared CPU weights.")
    if args.fresh_gguf and os.name != "nt":
        p.error("--fresh-gguf requires Windows for unbuffered copies.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        for model in args.models:
            original = resolve_model(model)
            times = {v: [] for v in args.engines}
            for i in range(args.trials):
                off = i % len(args.engines)
                for engine in args.engines[off:] + args.engines[:off]:
                    if args.command:
                        data = command_trial(model, engine, args.ctx)
                        times[engine].append(data["answer_s"])
                        print(json.dumps(dict(trial=i+1, **data)), file=f, flush=True)
                        print(f"{model} {engine} first text {data['visible_s']:.3f}s, "
                              f"last text {data['answer_s']:.3f}s, exit {data['exit_s']:.3f}s", flush=True)
                        continue
                    with trial_files(original, engine, args.fresh_gguf, args.fresh_pack) as (path, folder):
                        data = trial(model, path, engine, args.ctx, pack_dir=folder)
                    times[engine].append(data["finished_s"])
                    print(json.dumps(dict(trial=i+1, fresh_gguf=args.fresh_gguf, fresh_pack=folder is not None,
                                          **data)), file=f, flush=True)
                    print(f"{model} {engine} loaded {data['ready_s']:.3f}s, "
                          f"visible {data['visible_s']:.3f}s, end {data['finished_s']:.3f}s", flush=True)
            for engine, values in times.items():
                print(f"{model} {engine} median launch through answer {statistics.median(values):.3f}s",
                      flush=True)


if __name__ == "__main__":
    main()
