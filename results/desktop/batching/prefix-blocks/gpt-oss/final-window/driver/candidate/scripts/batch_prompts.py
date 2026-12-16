"""Run a JSON Lines queue of independent greedy prompts on one local CPU model."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import sys

import local


@dataclass(frozen=True)
class Request:
    line: int
    key: str | int
    prompt: str
    steps: int


def requests(lines, steps, ctx):
    for line, text in enumerate(lines, 1):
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


def verify_pool(client, slots, ctx, model, *, prefix=False):
    props = client.json("/props")
    rows = client.json("/slots")
    if (Path(props.get("model_path", "")).resolve() != model.resolve() or props.get("total_slots") != slots or
            props.get("default_generation_settings", {}).get("n_ctx") != ctx or
            not isinstance(rows, list) or len(rows) != slots or
            {s.get("id") for s in rows} != set(range(slots)) or
            any(s.get("is_processing") is not False or s.get("speculative") is not False or
                s.get("n_ctx") != ctx for s in rows)):
        raise RuntimeError("Unexpected CPU slot count, state or context size.")
    if slots > 1 and any(s.get("llmcpu_slot_policy") != "exact" for s in rows):
        raise RuntimeError("Missing independent CPU slots. Rebuild the bundled desktop server or use --slots 1.")
    if prefix:
        block = rows[0].get("llmcpu_prefix_block")
        if slots != 1 or type(block) is not int or block != local.PREFIX_BLOCK:
            raise RuntimeError("Missing 256-token prefix blocks. Rebuild the bundled desktop server.")
        oss = local.PREFIX_OSS if model.name == local.MODEL_FILES[local.PREFIX_OSS] else None
        if rows[0].get("llmcpu_prefix_oss") != oss:
            raise RuntimeError("Unexpected GPT-OSS prefix model. Rebuild the bundled desktop server.")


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


def prefix_order(prompts):
    """Maximize complete blocks reused inside a window with fixed endpoints."""
    original = list(range(len(prompts)))
    if len(prompts) < 4:
        return original
    # Each block prefix earns a hit for each consecutive pair in its group.
    # Finish the current group before leaving it, and enter the last row's
    # group as late as possible. A group containing both ends may need two
    # runs. The difference below enforces these rules at every depth.
    remaining = original[1:-1]
    final = [reusable(p, prompts[-1]) for p in prompts]
    order = [0]
    while remaining:
        current = prompts[order[-1]]
        best = max(remaining, key=lambda i: reusable(current, prompts[i]) - final[i])
        order.append(best)
        remaining.remove(best)
    order.append(original[-1])

    def hits(indices):
        return sum(reusable(prompts[i], prompts[j]) for i, j in itertools.pairwise(indices))

    return order if hits(order) > hits(original) else original


def complete_ids(client, item, slot, ids, previous=None, *, ring_total=None, final=None):
    expected = reusable(previous, ids) if previous else 0
    if ring_total is not None and not 1 <= ring_total - expected <= local.PREFIX_BLOCK:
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
            cached + t["prompt_n"] != len(ids) or t.get("draft_n", 0) or t["predicted_n"] != n or
            settings["temperature"] != 0 or settings["n_predict"] != item.steps or settings["ignore_eos"] or
            settings["backend_sampling"]):
        raise RuntimeError(f"Unexpected completion or slot assignment for line {item.line}.")
    if final is not None:
        text, status = final.extract(result)
        return dict(id=item.key, response=text, stop=reason, prompt_tokens=len(ids), generated_tokens=n,
                    answer_status=status)
    return dict(id=item.key, response=result["content"], stop=reason, prompt_tokens=len(ids), generated_tokens=n)


def complete(client, item, slot, ctx, raw):
    return complete_ids(client, item, slot, prompt_ids(client, item, ctx, raw))


def prefix_queue(client, items, ctx, raw, reuse, window=1):
    # Submit the first row immediately. Keeping the last row fixed as well
    # preserves the number of cached blocks across window boundaries.
    stream = iter(items)
    previous = []
    for item in stream:
        ids = prompt_ids(client, item, ctx, raw)
        yield complete_ids(client, item, 0, ids, previous)
        if reuse:
            previous = ids
        if window == 1:
            continue
        rows = [item, *itertools.islice(stream, window - 1)]
        prompts = [ids] + [prompt_ids(client, row, ctx, raw) for row in rows[1:]]
        ready = {}
        first = 1
        for i in prefix_order(prompts)[1:]:
            ready[i] = complete_ids(client, rows[i], 0, prompts[i], previous)
            previous = prompts[i]
            while first in ready:
                yield ready.pop(first)
                first += 1


def oss_prefix_queue(client, items, ctx, raw, reuse, *, answer_only=False):
    # A 512-cell ring can rewind one complete block without moving the
    # surviving attention window. The final sampled token never enters KV.
    previous, total = [], 0
    options = {}
    if answer_only:
        from oss_answer import FinalAnswer
        options["final"] = FinalAnswer(client)
    for item in items:
        ids = prompt_ids(client, item, ctx, raw, **options)
        result = complete_ids(client, item, 0, ids, previous, ring_total=total, **options)
        if reuse:
            previous = ids
            total = len(ids) + result["generated_tokens"] - 1
        yield result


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
    answer_only = getattr(args, "answer_only", False) is True
    if answer_only and (args.model != local.PREFIX_OSS or args.raw or not prefix_mode):
        raise ValueError("--answer-only requires GPT-OSS chat with --reuse-prefix or --recompute-prefix.")
    rows = requests(lines, args.steps, args.ctx)
    first = next(rows, None)
    if first is None:
        return
    model = local.resolve_model(args.model)
    threads, mask = local.cpu_options(model, args.threads, args.mask)
    if args.model == "granite-moe" and args.slots > 1 and threads > 16:
        raise ValueError("Granite's 32-row router needs at least two rows per worker. "
                         "Use --threads 16 or fewer, or --slots 1.")
    dense = args.model if args.slots > 1 and args.model in local.DENSE_SLOT_WORKERS else None
    prefix = prefix_mode is not None
    with local.running(model, "cpu", threads, args.ctx, weights=args.weights, mask=mask,
                       one_shot=True, independent_slots=args.slots, independent_alias=dense,
                       independent_prefix=args.model if prefix else None) as client:
        verify_pool(client, args.slots, args.ctx, model, prefix=prefix)
        items = itertools.chain((first,), rows)
        if prefix and args.model == local.PREFIX_OSS:
            yield from oss_prefix_queue(client, items, args.ctx, args.raw, prefix_mode == "reuse",
                                        answer_only=answer_only)
        elif prefix:
            yield from prefix_queue(client, items, args.ctx, args.raw, prefix_mode == "reuse", prefix_window)
        else:
            yield from process(client, items, args.slots, args.ctx, args.raw)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        'Each nonblank line takes a JSON object such as {"id":1,"prompt":"Name two planets."}. '
        'Outputs are JSON objects in the same order. Prefix modes use one mapped 2048-token slot '
        'on granite-moe, qwen3-0.6b or gpt-oss-20b. '
        'On GPT-OSS, reuse requires at most 256 tokens after the last shared block, including '
        'all but the last generated token. Use 1–16 workers. '
        'Other queues default to four 512-token slots and repacked weights.'))
    p.add_argument("model", choices=("granite-moe", "qwen3-0.6b", *local.DENSE_SLOT_WORKERS, local.PREFIX_OSS))
    p.add_argument("input", nargs="?", default="-", help="UTF-8 JSON Lines input file, or - for stdin")
    p.add_argument("--slots", type=int, choices=(1, 2, 4), help="Concurrent requests sharing the CPU pool")
    p.add_argument("--ctx", type=int, choices=(256, 512, local.PREFIX_CTX), help="Context tokens per request")
    p.add_argument("--steps", type=int, default=64, help="Maximum generated tokens, overridable per line")
    p.add_argument("--weights", choices=("repack", "mapped"))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--reuse-prefix", dest="prefix_mode", action="store_const", const="reuse",
                       help="Reuse complete 256-token blocks shared with the preceding prompt.")
    modes.add_argument("--recompute-prefix", dest="prefix_mode", action="store_const", const="recompute",
                       help="Recompute every prompt using the same 256-token blocks.")
    p.add_argument("--prefix-window", type=int, metavar="N",
                   help="Group shared prompts within 4 to 64 input rows using --reuse-prefix. "
                        "Output stays in order. Later rows can wait for the window to fill.")
    p.add_argument("--raw", action="store_true", help="Complete plain text without applying the chat template")
    p.add_argument("--answer-only", action="store_true",
                   help="GPT-OSS prefix modes only. Change the prompt to start in the final channel. "
                        "Returns null with an answer_status if the answer is incomplete. May affect accuracy.")
    p.add_argument("--threads", type=int, help="Shared workers, up to 16 for parallel Granite and 64 for parallel Qwen2.5")
    p.add_argument("--mask", help="Hex CPU affinity mask")
    args = p.parse_args()
    prefix = args.prefix_mode is not None
    if args.answer_only and (args.model != local.PREFIX_OSS or args.raw or not prefix):
        p.error("--answer-only requires GPT-OSS chat with --reuse-prefix or --recompute-prefix.")
    args.slots = args.slots or (1 if prefix else 4)
    args.ctx = args.ctx or (local.PREFIX_CTX if prefix else 512)
    args.weights = args.weights or ("mapped" if prefix else "repack")
    if args.model == local.PREFIX_OSS:
        if not prefix:
            p.error("GPT-OSS requires --reuse-prefix or --recompute-prefix.")
        if args.threads is not None and args.threads > 16:
            p.error("Use at most 16 workers for GPT-OSS prefix blocks.")
        if args.prefix_window is not None:
            p.error("GPT-OSS prefix blocks use input order. Omit --prefix-window.")
    if prefix and (args.model not in (*local.PREFIX_MODELS, local.PREFIX_OSS) or args.slots != 1 or
                   args.ctx != local.PREFIX_CTX or args.weights != "mapped"):
        p.error("Prefix modes require --slots 1 --ctx 2048 --weights mapped and a supported model alias.")
    if not prefix and args.ctx == local.PREFIX_CTX:
        p.error("Use --reuse-prefix or --recompute-prefix with --ctx 2048.")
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
