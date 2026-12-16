# The pipe reader yields a notification when the output side is ready.
# No input thread can remain blocked on an open pipe during shutdown.
_COMPLETED = object()


def live_rows(lines, poller, steps, ctx):
    fd = lines.fileno()
    if not stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise ValueError("--live needs a pipe on standard input.")
    poller.register(fd, select.POLLIN)
    fragment = bytearray()
    line = 1
    while True:
        # Completions take priority even when the input is a continuous
        # stream of blank lines or an unfinished request.
        ready = poller.poll()
        if any(key != fd for key, _ in ready):
            yield _COMPLETED
            continue
        if not ready:
            continue
        chunk = os.read(fd, 8192)
        if not chunk:
            if fragment:
                yield from requests([fragment.decode("utf-8")], steps, ctx, start=line)
            return

        # Decode after framing so UTF-8 code points can span reads. Avoid
        # scanning the full fragment on each read of a long line.
        parts = chunk.split(b"\n")
        fragment.extend(parts[0])
        if len(parts) == 1:
            continue
        parts[0] = fragment
        fragment = bytearray(parts.pop())
        yield from requests((part.decode("utf-8") for part in parts), steps, ctx, start=line)
        line += len(parts)


def process_live(client, items, slots, ctx, raw, poller):
    free = deque(range(slots))
    pending, finished = {}, {}
    first = submitted = 0
    exhausted = False
    receive, send = os.pipe()
    try:
        poller.register(receive, select.POLLIN)
        with ThreadPoolExecutor(max_workers=slots) as pool:
            while pending or not exhausted:
                if not exhausted and free and submitted - first < slots * 2:
                    item = next(items, None)
                    if item is None:
                        exhausted = True
                        continue
                    if item is not _COMPLETED:
                        slot = free.popleft()
                        job = pool.submit(complete, client, item, slot, ctx, raw)
                        pending[slot] = (submitted, job)
                        submitted += 1
                        # One byte per slot. No slot can be reused until
                        # its byte is consumed, so writers cannot fill the pipe.
                        job.add_done_callback(lambda _, s=slot: os.write(send, bytes([s])))
                        continue

                # At capacity, wait only for completions. Otherwise live_rows
                # has already seen the notification while waiting for input.
                for slot in os.read(receive, slots):
                    i, job = pending.pop(slot)
                    finished[i] = job.result()
                    free.append(slot)
                while first in finished:
                    yield finished.pop(first)
                    first += 1
    finally:
        # Executor shutdown joins all callbacks before either fd closes.
        os.close(send)
        os.close(receive)


def live_error(args, prefix_mode):
    live = vars(args).get("live", False)
    if type(live) is not bool or live and (
            sys.platform != "linux" or vars(args).get("input", "-") != "-" or prefix_mode is not None or
            type(args.slots) is not int or args.slots not in (2, 4, 8)):
        return "--live needs a Linux stdin pipe, 2, 4 or 8 slots and no prefix mode."
    return None
