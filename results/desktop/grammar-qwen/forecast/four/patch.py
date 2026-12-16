"""Generate the Qwen3 4B full-score schema forecast extension for a private export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def edit(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} occurrences of {old!r}")
    return text.replace(old, new)


def native(text):
    line = '            !(set("LLMCPU_QWEN_GRAMMAR","qwen3-0.6b") ||\n'
    return edit(text, line, line + '              set("LLMCPU_QWEN_GRAMMAR","qwen3-4b") ||\n')


def launcher(text):
    text = edit(text, 'FORECAST_MODELS = (MODEL_FILES["qwen3-0.6b"], MODEL_FILES["qwen2.5-1.5b"])',
                'FORECAST_MODELS = (MODEL_FILES["qwen3-0.6b"], MODEL_FILES["qwen2.5-1.5b"], MODEL_FILES["qwen3-4b"])')
    return edit(text, "Qwen3 0.6B or Qwen2.5 1.5B", "Qwen3 0.6B, Qwen3 4B or Qwen2.5 1.5B", 3)


def tests(text):
    text = edit(text, 'for alias in ("qwen3-0.6b", "qwen2.5-1.5b"):',
                'for alias in ("qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b"):', 2)
    text = edit(text, '''            for name, args in [("qwen3-0.6b", []), ("qwen3-4b", ["--schema", "list.json"]),
                               *(("qwen3-0.6b", ["--schema", "list.json", *bad.split()]) for bad in invalid)]:''',
                '''            aliases = ("qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b")
            cases = [(alias, []) for alias in aliases]
            cases.append(("qwen2.5-1.5b-q5", ["--schema", "list.json"]))
            cases.extend((alias, ["--schema", "list.json", *bad.split()]) for alias in aliases for bad in invalid)
            for name, args in cases:''')
    text = edit(text, '''        base = dict(model=Path(local.MODEL_FILES["qwen3-0.6b"]), backend="cpu", threads=3, ctx=2048,
                    draft="schema", weights="mapped", schema_forecast=True)''',
                '''        base = dict(backend="cpu", threads=3, ctx=2048, draft="schema", weights="mapped", schema_forecast=True)''')
    return edit(text, r'''            for bad in invalid:
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "--schema-forecast"), \
                        local.running(**(base | bad)):
                    self.fail("Invalid width reached the server")''',
                r'''            for alias in ("qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b"):
                for bad in invalid:
                    with self.subTest(alias=alias, bad=bad), self.assertRaisesRegex(ValueError, "--schema-forecast"), \
                            local.running(model=Path(local.MODEL_FILES[alias]), **(base | bad)):
                        self.fail("Invalid width reached the server")''')


def render(source):
    edits = {"scripts/local.py": launcher, "src/desktop/schema_forecast.hpp": native, "tests/test_desktop.py": tests}
    blocks = []
    for path, change in sorted(edits.items()):
        before = (source/path).read_bytes().decode()
        after = change(before)
        if before == after or not after.endswith("\n"):
            raise ValueError(path)
        blocks.append(f"diff --git a/{path} b/{path}\n")
        blocks.extend(unified_diff(before.splitlines(True), after.splitlines(True), "a/"+path, "b/"+path))
    return "".join(blocks).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    patch = render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
