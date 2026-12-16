"""Prepare the Linux live pipe option on a clean, independent source export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def batch(text):
    text = once(text, "import json\nfrom pathlib import Path\nimport sys",
                "import json\nimport os\nfrom pathlib import Path\nimport select\nimport stat\nimport sys")
    text = once(text, "def requests(lines, steps, ctx):\n    for line, text in enumerate(lines, 1):",
                "def requests(lines, steps, ctx, *, start=1):\n    for line, text in enumerate(lines, start):")
    line = "def process(client, items, slots, ctx, raw):"
    text = once(text, line, (HERE/"live.inc").read_text().rstrip()+"\n\n\n"+line)
    text = once(text, "    rows = requests(lines, args.steps, args.ctx)", '''    problem = live_error(args, prefix_mode)
    if problem:
        raise ValueError(problem)
    poller = select.poll() if vars(args).get("live") else None
    if poller is None:
        rows = requests(lines, args.steps, args.ctx)
    else:
        rows = live_rows(lines, poller, args.steps, args.ctx)''')
    line = '''        else:
            yield from process(client, items, args.slots, args.ctx, args.raw)'''
    text = once(text, line, '''        elif poller is not None:
            yield from process_live(client, items, args.slots, args.ctx, args.raw, poller)
''' + line)
    line = '    p.add_argument("--raw", action="store_true", help="Complete plain text without applying the chat template")'
    text = once(text, line, '''    p.add_argument("--live", action="store_true",
                   help="Serve bursts on a Linux stdin pipe without waiting for another line or EOF. "
                        "Use 2, 4 or 8 independent slots. Replies stay in input order.")
''' + line)
    line = "    args.slots = args.slots or (1 if prefix else 4)"
    return once(text, line, line + '''
    problem = live_error(args, args.prefix_mode)
    if problem:
        p.error(problem)''')


def tests(text):
    text = once(text, "import io\nimport os\nfrom pathlib import Path\nimport sys",
                "from concurrent.futures import ThreadPoolExecutor\nfrom contextlib import contextmanager\n"
                "import io\nimport os\nfrom pathlib import Path\nfrom queue import Queue\nimport sys")
    line = 'if __name__ == "__main__":'
    return once(text, "\n"+line, (HERE/"cases.inc").read_text().rstrip()+"\n\n\n"+line)


def render(source):
    parts = []
    for path, edit in [("scripts/batch_prompts.py", batch), ("tests/test_batch_prompts.py", tests)]:
        old = (source/path).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("xb") as f:
        f.write(render(args.source))
