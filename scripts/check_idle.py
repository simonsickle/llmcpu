"""Linux lifecycle checks for the idle handoff. Run with a tiny local GGUF."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import bench_barrier as workers
from bench_idle import MARKER, policy
import local


def wait_until(predicate, reason):
    limit = time.monotonic() + 10
    while time.monotonic() < limit:
        if predicate():
            return
        time.sleep(.02)
    raise RuntimeError(reason)


def test_case(model, binary, cpus, name):
    # Capture the actual exit code. local.running() may force-kill a hung
    # child after ten seconds and a successful HTTP reply alone misses that.
    popen = subprocess.Popen
    children = {}

    def spawn(cmd, *args, **kwargs):
        child = popen(cmd, *args, **kwargs)
        if cmd[0] == str(binary):
            children[child.pid] = child, kwargs["stderr"]
        return child

    def lines():
        # Do not move the log file offset shared with the server.
        fd = log.fileno()
        return local.trace_evidence(os.pread(fd, os.fstat(fd).st_size, 0))

    def delivered():
        return [int(x.split()[-1]) for x in lines() if x.startswith("llmcpu delivered ")]

    def hit():
        index = len(delivered())
        row = local.measure(client, ids, 4, len(ids))
        if parked:
            def done():
                events = lines()
                start = -1
                n = 0
                for j, event in enumerate(events):
                    if event.startswith("llmcpu delivered "):
                        n += 1
                        if n == index + 4:
                            start = j
                return start >= 0 and MARKER in events[start+1:]
            wait_until(done, "No handoff after completed request")
        if backend == "cpu" and delivered()[index:] != row["tokens"]:
            raise ValueError("Stream differs from delivery trace")
        return row["tokens"]

    def interrupt_stream(sigint):
        index = len(delivered())
        data = dict(prompt=ids, temperature=0, seed=1, n_predict=512,
                    ignore_eos=True, cache_prompt=False, return_tokens=True)
        with closing(local.events(client, "/completion", data)) as stream:
            for _, chunk in stream:
                if chunk.get("tokens"):
                    break
            else:
                raise RuntimeError("No partial output")
            if sigint:
                child.send_signal(signal.SIGINT)
        if sigint:
            child.wait(timeout=10)
            return
        # The previous idle marker must precede the partial tokens.
        def cancelled():
            events = lines()
            tokens = [i for i, e in enumerate(events) if e.startswith("llmcpu delivered ")]
            return len(tokens) > index and MARKER in events[tokens[-1]+1:]
        wait_until(cancelled, "Cancelled stream did not return to idle")
        if not 0 < len(delivered()) - index < 512:
            raise RuntimeError("Stream was not cancelled early")

    env, extra = policy("idle")
    backend = "stock" if name == "stock" else "cpu"
    parked = name not in ("default", "disabled", "stock", "one", "invalid")
    if name in ("default", "switch"):
        env.pop("LLMCPU_IDLE_PARK")
    if name == "invalid":
        env["LLMCPU_IDLE_PARK"] = "1wrong"
    if name == "disabled":
        extra = policy("off")[1]  # feature on, both independent poll controls off
    if name == "reload":
        extra = ("--sleep-idle-seconds", "1")
    mask = workers.requested_mask(cpus, False, False)
    threads = 1 if name == "one" else 2
    batch = 1 if name == "split" else threads
    with patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=binary), \
            patch.object(subprocess, "Popen", new=spawn):
        interrupted = False
        try:
            with local.running(model, backend, threads, 2048, bench=True, extra=extra, park_idle=name == "switch",
                               record_ids=backend == "cpu", weights="repack", mask=mask,
                               batch_threads=batch, batch_mask=mask) as client:
                child, log = children[client.pid]
                ids = client.json("/tokenize", dict(content="Name the colors of the rainbow.", add_special=True))["tokens"]
                expected = hit()
                if name == "reload":
                    wait_until(lambda: client.json("/props").get("is_sleeping") is True, "No idle unload")
                if name == "disconnect":
                    interrupt_stream(False)
                if hit() != expected:
                    raise RuntimeError("Token IDs changed after idle or cancellation")
                if name == "sigint":
                    child.send_signal(signal.SIGINT)
                    child.wait(timeout=10)
                if name == "interrupt":
                    raise KeyboardInterrupt
                if name == "active_sigint":
                    interrupt_stream(True)
        except KeyboardInterrupt:
            if name != "interrupt":
                raise
            interrupted = True
    if child.returncode != 0 or interrupted != (name == "interrupt"):
        raise RuntimeError(f"{name} failed cleanup, child exit {child.returncode}")
    if any(s.startswith("llmcpu idle ") for s in client.evidence) != parked:
        raise RuntimeError(f"Wrong idle dispatch for {name}")
    print(name, "OK", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--binary", type=Path)
    args = p.parse_args()
    if sys.platform != "linux" or len(os.sched_getaffinity(0)) < 2:
        p.error("Use Linux and at least two CPUs")
    binary = args.binary.resolve(strict=True) if args.binary else local.runtime("cpu", None, {})
    cpus = sorted(os.sched_getaffinity(0))
    for name in ("default", "disabled", "stock", "one", "invalid", "normal", "switch", "split", "reload",
                 "disconnect", "sigint", "interrupt", "active_sigint"):
        test_case(args.model, binary, cpus, name)


if __name__ == "__main__":
    main()
