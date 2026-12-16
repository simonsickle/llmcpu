"""Add the finite-label client without touching prior launchers."""
from argparse import ArgumentParser
from pathlib import Path


def render(source):
    change = []
    for name in ("scripts/label_prompts.py", "tests/test_label_prompts.py"):
        if (source / name).exists():
            raise ValueError("Existing source " + name)
        data = Path(__file__).with_name(Path(name).name).read_text()
        if not data.endswith("\n"):
            raise ValueError("Missing newline")
        lines = data.splitlines(keepends=True)
        change.extend((f"diff --git a/{name} b/{name}\n", "new file mode 100644\n",
                       "--- /dev/null\n", f"+++ b/{name}\n", f"@@ -0,0 +1,{len(lines)} @@\n"))
        change.extend("+" + x for x in lines)
    return "".join(change).encode()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.out.open("xb") as f:
        f.write(render(a.source))
