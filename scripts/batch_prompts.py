"""Run a JSON Lines queue of independent greedy prompts on one local CPU model."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
import itertools
import json
import os
from pathlib import Path
import select
import stat
import sys

import local


@dataclass(frozen=True)
class Request:
    line: int
    key: str | int
    prompt: str
    steps: int


def requests(lines, steps, ctx, *, start=1):
    for line, text in enumerate(lines, start):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"Line {line} is invalid JSON at column {error.colno}.") from error
        if not isinstance(row, dict) or set(row) - {"id", "prompt", "steps"}:
            raise ValueError(f"Line {line} must be an object with prompt and optional id and steps.")
        key, prompt, count = row.get("id", line), row.get("prompt"), row.get("steps", steps)
        if type(key) not in (str, int):
            raise ValueError(f"Line {line} needs a string or integer id.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Line {line} needs a nonempty prompt string.")
        if type(count) is not int or not 1 <= count <= ctx - 3:
            raise ValueError(f"Line {line} needs between 1 and {ctx - 3} steps.")
        yield Request(line, key, prompt, count)


def verify_pool(client, slots, ctx, model, *, prefix=False, partial_prefix=False,
                oss_reads=False, slot_gaps=False, extend_rewind=False):
    props = client.json("/props")
    rows = client.json("/slots")
    if (Path(props.get("model_path", "")).resolve() != model.resolve() or props.get("total_slots") != slots or
            props.get("default_generation_settings", {}).get("n_ctx") != ctx or
            not isinstance(rows, list) or len(rows) != slots or
            {s.get("id") for s in rows} != set(range(slots)) or
            any(s.get("is_processing") is not False or s.get("speculative") is not False or
                s.get("n_ctx") != ctx for s in rows)):
        raise RuntimeError("Unexpected CPU slot count, state or context size.")
    if prefix and slots == 4:
        alias = next((k for k in local.PREFIX_SLOT_MODELS if model.name == local.MODEL_FILES[k]), None)
        required = {"llmcpu_prefix_slots": slots, "llmcpu_prefix_block": local.PREFIX_BLOCK}
        if alias in local.PREFIX_DENSE_WORKERS:
            required["llmcpu_prefix_dense"] = alias
        if (alias is None or ctx != local.PREFIX_CTX or partial_prefix or slot_gaps or oss_reads or extend_rewind or
                any(type(row["id"]) is not int or
                    {k for k in row if k.startswith("llmcpu_")} != required.keys() or
                    any(type(row[k]) is not type(value) or row[k] != value for k, value in required.items())
                    for row in rows)):
            raise RuntimeError("Missing four independent prefix caches. Rebuild the bundled desktop server.")
        return
    if any("llmcpu_prefix_slots" in row for row in rows):
        raise RuntimeError("Unexpected prefix slot count.")
    if oss_reads:
        if (not prefix or slots != 1 or ctx != local.PREFIX_CTX or
                model.name != local.MODEL_FILES[local.PREFIX_OSS] or rows[0].get("llmcpu_prefix_reads") != "layer"):
            raise RuntimeError("Missing GPT-OSS layer reads. Rebuild the bundled server or omit --tuned-ops.")
    elif any("llmcpu_prefix_reads" in s for s in rows):
        raise RuntimeError("Unexpected GPT-OSS layer reads.")
    if extend_rewind:
        if (extend_rewind is not True or not prefix or slots != 1 or ctx != local.PREFIX_CTX or
                model.name != local.MODEL_FILES[local.PREFIX_OSS] or
                rows[0].get("llmcpu_prefix_rewind") != "even-384"):
            raise RuntimeError("Missing GPT-OSS rewind support. Rebuild the bundled server or omit --extend-rewind.")
    elif any("llmcpu_prefix_rewind" in s for s in rows):
        raise RuntimeError("Unexpected GPT-OSS rewind mode.")
    policy = "pool8" if slots == 8 else "exact"
    if slots > 1 and any(s.get("llmcpu_slot_policy") != policy for s in rows):
        raise RuntimeError("Missing independent CPU slots. Rebuild the bundled desktop server or use --slots 1.")
    if slot_gaps:
        if slots != 8 or ctx != 256 or any(s.get("llmcpu_slot_gaps") != "rows-v3" for s in rows):
            raise RuntimeError("Missing indexed slot attention. Rebuild the bundled desktop server or omit --slot-gaps.")
    elif any("llmcpu_slot_gaps" in s for s in rows):
        raise RuntimeError("Unexpected indexed slot attention.")
    if prefix:
        block = rows[0].get("llmcpu_prefix_block")
        if slots != 1 or type(block) is not int or block != local.PREFIX_BLOCK:
            raise RuntimeError("Missing 256-token prefix blocks. Rebuild the bundled desktop server.")
        dense = next((name for name in local.PREFIX_DENSE_WORKERS if model.name == local.MODEL_FILES[name]), None)
        tile = rows[0].get("llmcpu_prefix_partial")
        step = local.PREFIX_DENSE_TILE if dense else local.PREFIX_TILE
        if partial_prefix and (type(tile) is not int or tile != step):
            raise RuntimeError("Missing Qwen partial prefix support. Rebuild the bundled desktop server.")
        if not partial_prefix and "llmcpu_prefix_partial" in rows[0]:
            raise RuntimeError("Unexpected partial prefix mode.")
        oss = local.PREFIX_OSS if model.name == local.MODEL_FILES[local.PREFIX_OSS] else None
        if rows[0].get("llmcpu_prefix_oss") != oss:
            raise RuntimeError("Unexpected GPT-OSS prefix model. Rebuild the bundled desktop server.")
        if rows[0].get("llmcpu_prefix_dense") != dense:
            raise RuntimeError("Unexpected dense prefix model. Rebuild the bundled desktop server.")


def prompt_ids(client, item, ctx, raw, *, final=None):
    if final is not None:
        ids = final.prompt(item.prompt)
    else:
        text = item.prompt
        if not raw:
            messages = local.user_turn([], text)
            text = client.json("/apply-template", local.chat_template(client, messages, False))["prompt"]
        ids = client.json("/tokenize", dict(content=text, add_special=True, parse_special=True))["tokens"]
    if not ids or len(ids) + item.steps + 2 > ctx:
        raise ValueError(f"Line {item.line} has {len(ids)} prompt tokens. "
                         f"Reserve {item.steps} output tokens and two spare positions within --ctx {ctx}.")
    return ids


def reusable(previous, current):
    # Keep the final token of each prompt outside the saved blocks. This
    # also prevents credit for any matching tokens in an earlier answer.
    limit = min(len(previous), len(current)) - 1
    block = local.PREFIX_BLOCK
    common = 0
    while common + block <= limit and previous[common:common+block] == current[common:common+block]:
        common += block
    return common


def partial_reusable(previous, current):
    """Keep both original terminal chunks on the same CPU attention path."""
    cut = reusable(previous, current)
    a, b = len(previous) - cut, len(current) - cut
    if max(a, b) > local.PREFIX_BLOCK or (a >= 64) != (b >= 64):
        return cut
    tile = local.PREFIX_TILE
    end = min(len(previous), len(current)) - (64 if a >= 64 else tile)
    while cut + tile <= end and previous[cut:cut+tile] == current[cut:cut+tile]:
        cut += tile
    return cut


def dense_partial_reusable(previous, current):
    """Keep a full attention tile in both final Q4_K_M prompt chunks."""
    cut = reusable(previous, current)
    longest = max(len(previous), len(current))
    if longest > local.PREFIX_CTX or longest - cut > local.PREFIX_BLOCK:
        return cut
    tile = local.PREFIX_DENSE_TILE
    end = min(len(previous), len(current)) - 64
    while cut + tile <= end and previous[cut:cut+tile] == current[cut:cut+tile]:
        cut += tile
    return cut


def prefix_order(prompts, credit=reusable):
    """Maximize reusable prompt IDs inside a window with fixed endpoints."""
    original = list(range(len(prompts)))
    if len(prompts) < 4:
        return original
    # Eligible final tiles form a separate branch after complete blocks,
    # tagged by attention path. Groups remain nested for either policy.
    # Each block prefix earns a hit for each consecutive pair in its group.
    # Finish the current group before leaving it, and enter the last row's
    # group as late as possible. A group containing both ends may need two
    # runs. The difference below enforces these rules at every depth.
    remaining = original[1:-1]
    final = [credit(p, prompts[-1]) for p in prompts]
    order = [0]
    while remaining:
        current = prompts[order[-1]]
        best = max(remaining, key=lambda i: credit(current, prompts[i]) - final[i])
        order.append(best)
        remaining.remove(best)
    order.append(original[-1])

    def hits(indices):
        return sum(credit(prompts[i], prompts[j]) for i, j in itertools.pairwise(indices))

    return order if hits(order) > hits(original) else original


def prefix_tail_order(prompts, credit=reusable):
    """Maximize hits without adding any predecessors of the second row."""
    if len(prompts) < 3:
        return list(range(len(prompts)))
    # Any prefix of row zero deeper than both the second and last rows
    # must finish before row one in every optimal fixed-endpoint order.
    # Keep those hits, then prioritize row one. Continue by finishing
    # the deepest available group, breaking ties by original ordinal.
    overlap = credit(prompts[0], prompts[-1])
    remaining = list(range(1, len(prompts)))
    order = [0]
    while remaining:
        current = prompts[order[-1]]
        best = max(remaining, key=lambda i: credit(current, prompts[i]))
        if remaining[0] == 1 and credit(current, prompts[best]) <= overlap:
            best = 1
        order.append(best)
        remaining.remove(best)
    return order


def complete_ids(client, item, slot, ids, previous=None, *, credit=reusable, ring_total=None, final=None,
                 read_graphs=None, extend_rewind=False):
    if not ids:
        raise ValueError(f"Line {item.line} has zero prompt tokens.")
    expected = credit(previous, ids) if previous else 0
    if ring_total is not None and expected:
        # Only a cut at ring column zero can discard more than half the
        # ring. An earlier reuse could not have passed this cut if the old
        # prompt has at most one remaining microbatch.
        limit = 384 if extend_rewind and expected % 512 == 0 else local.PREFIX_BLOCK
        if not (0 < len(previous) - expected <= local.PREFIX_BLOCK and
                len(previous) <= ring_total <= expected + limit):
            expected = 0
    payload = dict(id_slot=slot, prompt=ids, n_predict=item.steps, seed=1,
                   temperature=0, cache_prompt=bool(previous), ignore_eos=False)
    if final is not None:
        payload["return_tokens"] = True
    result = client.json("/completion", payload)
    n, reason = result["tokens_predicted"], result["stop_type"]
    t, settings = result["timings"], result["generation_settings"]
    cached = t.get("cache_n", 0 if previous is None else None)
    if (result["id_slot"] != slot or result["index"] != 0 or not result["stop"] or result["truncated"] or
            (ring_total is not None and (type(n) is not int or type(t["predicted_n"]) is not int)) or
            reason not in ("eos", "limit", "word") or not 1 <= n <= item.steps or
            (reason == "limit" and n != item.steps) or not isinstance(result["content"], str) or
            type(cached) is not int or cached != expected or type(t.get("prompt_n")) is not int or
            t["prompt_n"] <= 0 or cached + t["prompt_n"] != len(ids) or
            t.get("draft_n", 0) or t["predicted_n"] != n or
            settings["temperature"] != 0 or settings["n_predict"] != item.steps or settings["ignore_eos"] or
            settings["backend_sampling"]):
        raise RuntimeError(f"Unexpected completion or slot assignment for line {item.line}.")
    if read_graphs is not None:
        # A cached block needs no graph. The first sampled ID comes from
        # the terminal prompt graph and the last ID never enters the cache.
        block = local.PREFIX_BLOCK
        remaining = t["prompt_n"]
        while remaining:
            width = min(block, remaining)
            remaining -= width
            read_graphs.append((width, remaining == 0))
        read_graphs.extend([(1, True)] * (n - 1))
    if final is not None:
        text, status = final.extract(result)
        return dict(id=item.key, response=text, stop=reason, prompt_tokens=len(ids), generated_tokens=n,
                    answer_status=status)
    return dict(id=item.key, response=result["content"], stop=reason, prompt_tokens=len(ids), generated_tokens=n)


def complete(client, item, slot, ctx, raw):
    return complete_ids(client, item, slot, prompt_ids(client, item, ctx, raw))


def prefix_slot(previous, touched, ids):
    # Break ties in favor of the most recent hit or the oldest miss.
    hits = [reusable(prior, ids) for prior in previous]
    slot = max(range(len(previous)), key=lambda i: (hits[i], touched[i] if hits[i] else -touched[i]))
    # If only an opening section matches, preserve that branch while
    # another slot has no complete, nonterminal block worth retaining.
    limit = min(len(previous[slot]), len(ids)) - 1
    if not hits[slot] or hits[slot] + local.PREFIX_BLOCK <= limit:
        free = [i for i, prior in enumerate(previous) if len(prior) <= local.PREFIX_BLOCK]
        if free:
            return min(free, key=touched.__getitem__)
    return slot


def prefix_slots_queue(client, items, ctx, raw):
    previous = [[] for _ in range(4)]
    touched = [0] * 4
    # Do not read another line until this reply has been delivered.
    for index, item in enumerate(items, 1):
        ids = prompt_ids(client, item, ctx, raw)
        slot = prefix_slot(previous, touched, ids)
        reply = complete_ids(client, item, slot, ids, previous[slot])
        previous[slot] = ids
        touched[slot] = index
        yield reply


def prefix_queue(client, items, ctx, raw, reuse, window=1, *, partial_prefix=False, dense_partial=False):
    credit = partial_reusable if partial_prefix else reusable
    if dense_partial:
        if not partial_prefix or not reuse or window != 1 or ctx != local.PREFIX_CTX:
            raise ValueError("Dense partial reuse needs one 2048-token slot in input order.")
        credit = dense_partial_reusable
    send = partial(complete_ids, credit=credit) if partial_prefix else complete_ids
    # Submit the first row immediately. Preserve both endpoints whenever
    # another window might follow, without reading ahead to check for EOF.
    stream = iter(items)
    previous = []
    for item in stream:
        ids = prompt_ids(client, item, ctx, raw)
        yield send(client, item, 0, ids, previous)
        if reuse:
            previous = ids
        if window == 1:
            continue
        rows = [item, *itertools.islice(stream, window - 1)]
        prompts = [ids] + [prompt_ids(client, row, ctx, raw) for row in rows[1:]]
        ready = {}
        first = 1
        tail = len(rows) < window
        # At EOF no later window needs the last row's cache. Score the
        # remaining groups with the same credit rule as the server.
        order = prefix_tail_order(prompts, credit) if tail else prefix_order(prompts, credit)
        for i in order[1:]:
            ready[i] = send(client, rows[i], 0, prompts[i], previous)
            previous = prompts[i]
            while first in ready:
                yield ready.pop(first)
                first += 1
        if tail:
            return


def oss_prefix_queue(client, items, ctx, raw, reuse, *, answer_only=False, read_graphs=None,
                     extend_rewind=False):
    # The final sampled token never enters KV.
    previous, total = [], 0
    options = {}
    if not raw:
        from oss_answer import FinalAnswer
        options["final"] = FinalAnswer(client, answer_only=answer_only)
    for item in items:
        ids = prompt_ids(client, item, ctx, raw, **options)
        result = complete_ids(client, item, 0, ids, previous, ring_total=total,
                              read_graphs=read_graphs, extend_rewind=extend_rewind, **options)
        if reuse:
            previous = ids
            total = len(ids) + result["generated_tokens"] - 1
        yield result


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


def process(client, items, slots, ctx, raw):
    # A finished slot can accept a new request immediately. Bound the
    # number waiting for a slow earlier row before writing in input order.
    free = deque(range(slots))
    pending, finished = {}, {}
    stream = iter(items)
    first = submitted = 0
    exhausted = False
    with ThreadPoolExecutor(max_workers=slots) as pool:
        while True:
            while free and not exhausted and submitted - first < slots * 2:
                item = next(stream, None)
                if item is None:
                    exhausted = True
                    break
                slot = free.popleft()
                job = pool.submit(complete, client, item, slot, ctx, raw)
                pending[job] = (submitted, slot)
                submitted += 1
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in done:
                i, slot = pending.pop(job)
                finished[i] = job.result()
                free.append(slot)
            while first in finished:
                yield finished.pop(first)
                first += 1


def prefix_options_error(args, mode, window):
    if mode is not None and args.slots == 4 and (
            type(args.slots) is not int or not local.prefix_slots_host() or mode != "reuse" or
            args.model not in local.PREFIX_SLOT_MODELS or args.weights != "mapped" or
            type(args.ctx) is not int or args.ctx != local.PREFIX_CTX or
            args.threads is not None and (type(args.threads) is not int or args.threads != 3) or
            window not in (None, 1) or vars(args).get("live")):
        return ("Four prefix slots need --reuse-prefix on granite-moe, qwen3-0.6b, "
                "qwen2.5-1.5b or qwen3-4b on Linux x86-64, "
                "--ctx 2048 --threads 3 --weights mapped. Omit --prefix-window and --live.")
    gaps = vars(args).get("slot_gaps", False)
    if type(gaps) is not bool or gaps and (
            mode is not None or window not in (None, 1) or args.model not in local.EIGHT_SLOT_MODELS or
            args.weights != "repack" or type(args.slots) is not int or args.slots != 8 or
            type(args.ctx) is not int or args.ctx != 256 or type(args.threads) is not int or args.threads != 3):
        return ("--slot-gaps needs granite-moe or qwen3-0.6b, eight repacked slots, "
                "256 positions and three CPU workers. Omit prefix modes.")
    model = args.model
    tuned = vars(args).get("tuned_ops", False)
    extend = vars(args).get("extend_rewind", False)
    if type(extend) is not bool or extend and (
            mode != "reuse" or model != local.PREFIX_OSS or window not in (None, 1) or
            type(args.slots) is not int or args.slots != 1 or args.weights != "mapped" or
            type(args.ctx) is not int or args.ctx != local.PREFIX_CTX):
        return "--extend-rewind requires --reuse-prefix on one mapped GPT-OSS slot at 2048 positions."
    if tuned is True and mode is None:
        threads = 3 if args.threads is None else args.threads
        if (window not in (None, 1) or vars(args).get("partial_prefix", False) or
                not local.q4_queue(model, args.slots, args.ctx, args.weights, threads)):
            return ("Independent --tuned-ops needs qwen2.5-1.5b with --slots 2 or 4, --ctx 256, "
                    "--weights mapped and three workers.")
    elif type(tuned) is not bool or tuned and (
            model not in local.TUNED_PREFIX_MODELS or mode is None or window not in (None, 1) or
            vars(args).get("partial_prefix", False) or args.weights != "mapped" or
            type(args.slots) is not int or args.slots != 1 or type(args.ctx) is not int or
            args.ctx not in local.PREFIX_CONTEXTS[model] or
            args.threads is not None and (type(args.threads) is not int or args.threads != 3)):
        return ("--tuned-ops needs qwen3-0.6b, qwen3-4b or gpt-oss-20b with --reuse-prefix or "
                "--recompute-prefix, one mapped slot and three workers. Omit --partial-prefix and --prefix-window.")
    if tuned and model == local.PREFIX_OSS and sys.platform != "linux":
        return "GPT-OSS --tuned-ops queues require Linux."
    partial_prefix = vars(args).get("partial_prefix", False)
    if type(partial_prefix) is not bool or partial_prefix and (
            mode != "reuse" or model not in local.PARTIAL_PREFIX_MODELS or
            args.threads is not None and (type(args.threads) is not int or args.threads != 3) or
            args.slots != 1 or args.ctx != local.PREFIX_CTX or args.weights != "mapped"):
        return ("--partial-prefix requires --reuse-prefix on one mapped Qwen3 0.6B, Qwen3 4B or "
                "Qwen2.5 1.5B slot with --ctx 2048 and --threads 3.")
    if model not in local.PREFIX_DENSE_WORKERS:
        return None
    if mode is None and model not in local.DENSE_SLOT_WORKERS:
        return f"{model} requires --reuse-prefix or --recompute-prefix."
    if window not in (None, 1) and (
            mode != "reuse" or partial_prefix or args.slots != 1 or args.weights != "mapped" or
            args.ctx not in local.PREFIX_CONTEXTS[model]):
        return (f"{model} --prefix-window needs --reuse-prefix on one mapped slot "
                "with --ctx 2048 or 4096. Omit --partial-prefix.")
    limit = local.PREFIX_DENSE_WORKERS[model]
    if mode and args.threads is not None and (type(args.threads) is not int or not 1 <= args.threads <= limit):
        return f"Use 1–{limit} workers for prefix blocks on {model}."
    if mode and args.ctx == local.PREFIX_DENSE_LONG and args.threads not in (None, 3):
        return f"Use --threads 3 with --ctx 4096 for prefix blocks on {model}."
    return None


def run(args, lines, *, prefix_mode=None, prefix_window=1):
    if prefix_mode not in (None, "reuse", "recompute"):
        raise ValueError("Unknown prefix mode.")
    if type(prefix_window) is not int or (prefix_window != 1 and
            (prefix_mode != "reuse" or not 4 <= prefix_window <= 64)):
        raise ValueError("Grouping needs --reuse-prefix and a window of 4 to 64 rows.")
    if args.model == local.PREFIX_OSS and prefix_mode is None:
        raise ValueError("GPT-OSS requires --reuse-prefix or --recompute-prefix.")
    if args.model == local.PREFIX_OSS and prefix_window != 1:
        raise ValueError("GPT-OSS prefix blocks use input order. Omit --prefix-window.")
    problem = prefix_options_error(args, prefix_mode, prefix_window)
    if problem:
        raise ValueError(problem)
    answer_only = getattr(args, "answer_only", False) is True
    if answer_only and (args.model != local.PREFIX_OSS or args.raw or not prefix_mode):
        raise ValueError("--answer-only requires GPT-OSS chat with --reuse-prefix or --recompute-prefix.")
    partial_prefix = vars(args).get("partial_prefix", False)
    problem = live_error(args, prefix_mode)
    if problem:
        raise ValueError(problem)
    poller = select.poll() if vars(args).get("live") else None
    if poller is None:
        rows = requests(lines, args.steps, args.ctx)
    else:
        rows = live_rows(lines, poller, args.steps, args.ctx)
    first = next(rows, None)
    if first is None:
        if partial_prefix:
            raise ValueError("--partial-prefix needs at least one prompt.")
        return
    if args.slots == 8 and args.model not in local.EIGHT_SLOT_MODELS:
        raise ValueError("Eight slots require granite-moe or qwen3-0.6b.")
    model = local.resolve_model(args.model)
    tuned = vars(args).get("tuned_ops", False)
    dense_long = (prefix_mode is not None and args.model in local.PREFIX_DENSE_WORKERS and
                  args.ctx == local.PREFIX_DENSE_LONG)
    prefix_slots = prefix_mode is not None and args.slots == 4
    fixed = partial_prefix or tuned or dense_long or prefix_slots
    threads, mask = local.cpu_options(model, 3 if fixed else args.threads, args.mask)
    if args.model == "granite-moe" and args.slots > 1 and threads > 16:
        raise ValueError("Granite's 32-row router needs at least two rows per worker. "
                         "Use --threads 16 or fewer, or --slots 1.")
    # Qwen2.5 also supports concurrent requests. Prefix slots keep
    # histories for a single active request and use the prefix policy.
    dense = (args.model if prefix_mode is None and args.slots > 1 and
             args.model in local.DENSE_SLOT_WORKERS else None)
    gap_options = {"slot_gaps": True} if vars(args).get("slot_gaps") else {}
    prefix = prefix_mode is not None
    read_graphs = [] if tuned and args.model == local.PREFIX_OSS else None
    rewind = {"extend_rewind": True} if vars(args).get("extend_rewind") else {}
    with local.running(model, "cpu", threads, args.ctx, weights=args.weights, mask=mask,
                       one_shot=True, tuned_ops=tuned, independent_slots=args.slots, independent_alias=dense,
                       independent_prefix=args.model if prefix else None, independent_partial=partial_prefix,
                       **gap_options, **rewind) as client:
        verify_pool(client, args.slots, args.ctx, model, prefix=prefix, partial_prefix=partial_prefix,
                    oss_reads=read_graphs is not None,
                    **gap_options, **rewind)
        items = itertools.chain((first,), rows)
        if prefix and args.model == local.PREFIX_OSS:
            yield from oss_prefix_queue(client, items, args.ctx, args.raw, prefix_mode == "reuse",
                                        answer_only=answer_only, read_graphs=read_graphs, **rewind)
        elif prefix_slots:
            yield from prefix_slots_queue(client, items, args.ctx, args.raw)
        elif prefix:
            yield from prefix_queue(client, items, args.ctx, args.raw, prefix_mode == "reuse", prefix_window,
                                    partial_prefix=partial_prefix,
                                    dense_partial=partial_prefix and args.model in local.PREFIX_DENSE_WORKERS)
        elif poller is not None:
            yield from process_live(client, items, args.slots, args.ctx, args.raw, poller)
        else:
            yield from process(client, items, args.slots, args.ctx, args.raw)
    if gap_options:
        used = "llmcpu indexed slot rows" in client.evidence
        status = "ran" if used else "was not observed"
        print(f"{args.model} Indexed slot attention {status}.", file=sys.stderr)
    # The launcher collects actual operator markers when the server closes.
    if read_graphs is not None:
        print(f"{args.model} {local.expert_read_status(client.evidence, graphs=read_graphs)}", file=sys.stderr)
    elif tuned and not prefix:
        print(f"{args.model} {local.q4_queue_status(args.slots, client.evidence)}", file=sys.stderr)
    elif tuned:
        print(f"{args.model} {local.prompt_attention_status(client.evidence)}", file=sys.stderr)
        four = args.model == "qwen3-4b"
        print(f"{args.model} {local.paired_attention_status(client.evidence, four_queries=four)}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        'Each nonblank line takes a JSON object such as {"id":1,"prompt":"Name two planets."}. '
        'Outputs are JSON objects in the same order. Prefix modes use one mapped slot with 2048 '
        'tokens by default. Use 4096 on granite-moe or qwen3-0.6b and 8192 on qwen3-0.6b only. '
        'Qwen2.5 1.5B and Qwen3 4B also support 4096 positions with three workers and complete blocks. '
        'Qwen3 4B requires --reuse-prefix or --recompute-prefix. '
        'GPT-OSS requires --reuse-prefix or --recompute-prefix, 2048 tokens and 1–16 workers. '
        'For GPT-OSS reuse, count the previous prompt tokens after the last shared block and all but '
        'the final generated token. Without --extend-rewind a count above 256 triggers recomputation. '
        'GPT-OSS chat returns a complete final answer or null with an answer_status. '
        'Raw mode returns unparsed text. '
        'Other queues default to four 512-token slots and repacked weights.'))
    p.add_argument("model", choices=tuple(dict.fromkeys((*local.PREFIX_CONTEXTS, *local.DENSE_SLOT_WORKERS))))
    p.add_argument("input", nargs="?", default="-", help="UTF-8 JSON Lines input file, or - for stdin")
    p.add_argument("--slot-gaps", action="store_true",
                   help="Try grouping separated active requests on Granite or Qwen3 0.6B. "
                        "Selects --slots 8 --ctx 256 --threads 3 --weights repack. Reports use on stderr.")
    p.add_argument("--slots", type=int, choices=(1, 2, 4, 8),
                   help="CPU requests in flight, or saved prompts with --reuse-prefix. "
                        "Use 8 with --ctx 256 and repacked Granite or Qwen3 0.6B.")
    p.add_argument("--ctx", type=int, choices=(256, 512, 2048, 4096, 8192), help="Context tokens per request")
    p.add_argument("--steps", type=int, default=64, help="Maximum generated tokens, overridable per line")
    p.add_argument("--weights", choices=("repack", "mapped"))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--reuse-prefix", dest="prefix_mode", action="store_const", const="reuse",
                       help="Reuse complete 256-token blocks shared with the preceding prompt. "
                            "On Linux x86-64 add --slots 4 for four prompt histories on granite-moe, "
                            "qwen3-0.6b, qwen2.5-1.5b or qwen3-4b. Use --ctx 2048 and three workers. "
                            "Replies are sequential.")
    modes.add_argument("--recompute-prefix", dest="prefix_mode", action="store_const", const="recompute",
                       help="Recompute every prompt using the same 256-token blocks.")
    p.add_argument("--tuned-ops", action="store_true",
                   help="Try grouped Q4_K on qwen2.5-1.5b with --ctx 256 --weights mapped "
                        "and --slots 2 or 4 (default 4 for independent prompts). "
                        "With complete prefix blocks in input order, request AVX-512 attention on Qwen3 "
                        "or selected expert reads on GPT-OSS 20B (Linux). "
                        "Uses three workers and reports actual use on stderr.")
    p.add_argument("--partial-prefix", action="store_true",
                   help="Experimental. Extend --reuse-prefix on mapped Qwen3 0.6B by groups of 16, "
                        "or on Qwen2.5 1.5B and Qwen3 4B by groups of 32. Uses --ctx 2048 with three workers. "
                        "Only Qwen3 0.6B can combine this with --prefix-window. Omit --tuned-ops.")
    p.add_argument("--prefix-window", type=int, metavar="N",
                   help="Group 4 to 64 rows with --reuse-prefix on Granite, Qwen3 0.6B, "
                        "Qwen2.5 1.5B or Qwen3 4B. Omit --tuned-ops. "
                        "Output stays in order. Later rows can wait for the window to fill. "
                        "A short final window can move its last request, including with --partial-prefix.")
    p.add_argument("--live", action="store_true",
                   help="Serve bursts on a Linux stdin pipe without waiting for another line or EOF. "
                        "Use 2, 4 or 8 independent slots. Replies stay in input order.")
    p.add_argument("--raw", action="store_true", help="Complete plain text without applying the chat template")
    p.add_argument("--extend-rewind", action="store_true",
                   help="With --reuse-prefix on GPT-OSS, allow up to 384 committed tokens after a shared "
                        "multiple of 512. At most 256 can belong to the previous prompt.")
    p.add_argument("--answer-only", action="store_true",
                   help="GPT-OSS prefix modes only. Change the prompt to start in the final channel. "
                        "Returns null with an answer_status if the answer is incomplete. May affect accuracy.")
    p.add_argument("--threads", type=int,
                   help="Shared workers, up to 16 for parallel Granite and 64 for parallel or single-slot "
                        "2048-token prefix Qwen2.5. Four prefix slots and 4096-token dense Qwen prefix modes "
                        "use three workers.")
    p.add_argument("--mask", help="Hex CPU affinity mask")
    args = p.parse_args()
    prefix = args.prefix_mode is not None
    if args.answer_only and (args.model != local.PREFIX_OSS or args.raw or not prefix):
        p.error("--answer-only requires GPT-OSS chat with --reuse-prefix or --recompute-prefix.")
    if args.slot_gaps:
        args.slots = args.slots or 8
        args.ctx = args.ctx or 256
        if args.threads is None:
            args.threads = 3
    args.slots = args.slots or (1 if prefix else 4)
    problem = live_error(args, args.prefix_mode)
    if problem:
        p.error(problem)
    args.ctx = args.ctx or (local.PREFIX_CTX if prefix else 512)
    args.weights = args.weights or ("mapped" if prefix else "repack")
    if args.slots == 8 and (args.model not in local.EIGHT_SLOT_MODELS or args.ctx != 256 or
                            args.weights != "repack" or prefix):
        p.error("--slots 8 requires granite-moe or qwen3-0.6b with --ctx 256 --weights repack.")
    if args.model == local.PREFIX_OSS:
        if not prefix:
            p.error("GPT-OSS requires --reuse-prefix or --recompute-prefix.")
        if args.threads is not None and args.threads > 16:
            p.error("Use at most 16 workers for GPT-OSS prefix blocks.")
        if args.prefix_window is not None:
            p.error("GPT-OSS prefix blocks use input order. Omit --prefix-window.")
    problem = prefix_options_error(args, args.prefix_mode, args.prefix_window)
    if problem:
        p.error(problem)
    if prefix and (args.ctx not in local.PREFIX_CONTEXTS.get(args.model, ()) or
                   args.slots not in (1, 4) or args.weights != "mapped"):
        contexts = ", ".join(str(n) for n in local.PREFIX_CONTEXTS[args.model])
        p.error(f"Use --slots 1 --weights mapped with --ctx chosen from {contexts} for {args.model}.")
    if not prefix and args.ctx not in (256, 512):
        p.error("Use --reuse-prefix or --recompute-prefix with contexts larger than 512.")
    if args.partial_prefix or (prefix and args.slots == 4):
        args.threads = 3
    if args.prefix_window is not None and (args.prefix_mode != "reuse" or not 4 <= args.prefix_window <= 64):
        p.error("--prefix-window requires --reuse-prefix and a value from 4 to 64.")
    if not 1 <= args.steps <= args.ctx - 3 or args.threads is not None and not 1 <= args.threads <= 256:
        p.error("Use a positive output limit that fits the context and 1–256 CPU workers.")
    try:
        if args.mask:
            value = int(args.mask, 16)
            if value < 0 or value.bit_length() > (64 if sys.platform == "win32" else 512):
                raise ValueError("Unsupported CPU mask.")
            args.mask = hex(value)

        def emit(lines):
            for result in run(args, lines, prefix_mode=args.prefix_mode, prefix_window=args.prefix_window or 1):
                print(json.dumps(result, allow_nan=False), flush=True)

        if args.input == "-":
            emit(sys.stdin)
        else:
            with open(args.input, encoding="utf-8") as lines:
                emit(lines)
    except (ValueError, RuntimeError, OSError) as error:
        p.exit(1, f"{p.prog} failed. {error}\n")


if __name__ == "__main__":
    main()
