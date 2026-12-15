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


def verify_pool(client, slots, ctx, model):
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


def complete(client, item, slot, ctx, raw):
    text = item.prompt
    if not raw:
        messages = local.user_turn([], text)
        text = client.json("/apply-template", local.chat_template(client, messages, False))["prompt"]
    ids = client.json("/tokenize", dict(content=text, add_special=True, parse_special=True))["tokens"]
    if not ids or len(ids) + item.steps + 2 > ctx:
        raise ValueError(f"Line {item.line} has {len(ids)} prompt tokens. "
                         f"Reserve {item.steps} output tokens and two spare positions within --ctx {ctx}.")
    result = client.json("/completion", dict(id_slot=slot, prompt=ids, n_predict=item.steps, seed=1,
                         temperature=0, cache_prompt=False, ignore_eos=False))
    n, reason = result["tokens_predicted"], result["stop_type"]
    t, settings = result["timings"], result["generation_settings"]
    if (result["id_slot"] != slot or result["index"] != 0 or not result["stop"] or result["truncated"] or
            reason not in ("eos", "limit", "word") or not 1 <= n <= item.steps or
            (reason == "limit" and n != item.steps) or not isinstance(result["content"], str) or
            t.get("cache_n", 0) or t.get("draft_n", 0) or t["prompt_n"] != len(ids) or t["predicted_n"] != n or
            settings["temperature"] != 0 or settings["n_predict"] != item.steps or settings["ignore_eos"] or
            settings["backend_sampling"]):
        raise RuntimeError(f"Unexpected completion or slot assignment for line {item.line}.")
    return dict(id=item.key, response=result["content"], stop=reason, prompt_tokens=len(ids), generated_tokens=n)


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


def run(args, lines):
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
    with local.running(model, "cpu", threads, args.ctx, weights=args.weights, mask=mask,
                       one_shot=True, independent_slots=args.slots, independent_alias=dense) as client:
        verify_pool(client, args.slots, args.ctx, model)
        items = itertools.chain((first,), rows)
        yield from process(client, items, args.slots, args.ctx, args.raw)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        'Each nonblank line takes a JSON object such as {"id":1,"prompt":"Name two planets."}. '
        'Outputs are JSON objects in the same order. Each prompt starts with an empty context.'))
    p.add_argument("model", choices=("granite-moe", "qwen3-0.6b", *local.DENSE_SLOT_WORKERS))
    p.add_argument("input", nargs="?", default="-", help="UTF-8 JSON Lines input file, or - for stdin")
    p.add_argument("--slots", type=int, choices=(1, 2, 4), default=4, help="Concurrent requests sharing the CPU pool")
    p.add_argument("--ctx", type=int, choices=(256, 512), default=512, help="Context tokens per request")
    p.add_argument("--steps", type=int, default=64, help="Maximum generated tokens, overridable per line")
    p.add_argument("--weights", choices=("repack", "mapped"), default="repack")
    p.add_argument("--raw", action="store_true", help="Complete plain text without applying the chat template")
    p.add_argument("--threads", type=int, help="Shared workers, up to 16 for parallel Granite and 64 for parallel Qwen2.5")
    p.add_argument("--mask", help="Hex CPU affinity mask")
    args = p.parse_args()
    if not 1 <= args.steps <= args.ctx - 3 or args.threads is not None and not 1 <= args.threads <= 256:
        p.error("Use a positive output limit that fits the context and 1–256 CPU workers.")
    try:
        if args.mask:
            value = int(args.mask, 16)
            if value < 0 or value.bit_length() > (64 if sys.platform == "win32" else 512):
                raise ValueError("Unsupported CPU mask.")
            args.mask = hex(value)

        def emit(lines):
            for result in run(args, lines):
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
