"""Observe complete JSON Lines and command exit. Adapted from the window CLI experiment."""
import os
import selectors
import signal
import subprocess
import time

from validate import need


def transfer(proc, content, start, deadline):
    """Drain both pipes while writing input. Timestamp the read containing each newline.

    A child can start its server after reading one request. Blocking until
    all of stdin is written could delay the first observed response.
    """
    sent = 0
    stdout, stderr = bytearray(), bytearray()
    arrivals = [] if start is not None else None
    with selectors.DefaultSelector() as sel:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            os.set_blocking(stream.fileno(), False)
            sel.register(stream, selectors.EVENT_WRITE if stream is proc.stdin else selectors.EVENT_READ)
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Command exceeded its time limit")
            for key, _ in sel.select(remaining):
                stream = key.fileobj
                try:
                    if stream is proc.stdin:
                        try:
                            sent += os.write(key.fd, content[sent:sent+4096])
                            if sent < len(content):
                                continue
                        except BrokenPipeError:
                            pass
                    else:
                        buf = os.read(key.fd, 65536)
                        if buf:
                            if stream is proc.stdout:
                                if arrivals is not None:
                                    now = time.perf_counter_ns() - start
                                    arrivals.extend([now] * buf.count(b"\n"))
                                stdout.extend(buf)
                            else:
                                stderr.extend(buf)
                            continue
                except BlockingIOError:
                    continue
                sel.unregister(stream)
                stream.close()
    code = proc.wait(timeout=max(0., deadline-time.monotonic()))
    elapsed = time.perf_counter_ns()-start if start is not None else None
    need(code == 0 and not stderr, f"Command status {code}. {stderr[-1500:].decode(errors='replace')}")
    need(sent == len(content), "CLI exited before consuming the request stream")
    return bytes(stdout), elapsed, arrivals


def execute(cmd, root, env, data, smoke):
    deadline = time.monotonic() + 900
    start = None if smoke else time.perf_counter_ns()
    with subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0, start_new_session=True) as proc:
        try:
            return transfer(proc, data, start, deadline)
        except BaseException:
            # A timeout can leave the bundled server holding the model.
            # Only this newly created CLI session belongs to this launch.
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise
