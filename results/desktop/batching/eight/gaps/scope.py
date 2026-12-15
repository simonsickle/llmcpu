"""Compile a model-free test of the actual v3 process and execution guards."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PINS = {
    "gap_plan.hpp": "0ad362208f723bb10b09494c409c66d7743a84423220fcbc7abfc2a7a5178025",
    "slots.hpp": "f4dd96bcc693fdb8d7548a1e1be35252499e5adddddf59113c2b97571e26f950",
    "slot_context.inc": "6209afa3950fead7f62c36200eea3f8dcf4dead6125897ac15c2b2b161ea0646",
}


def extract(source, tmp):
    for filename, pin in PINS.items():
        raw = (source/"src/desktop"/filename).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Expected gapsafe62 "+filename)
        if filename.endswith(".inc"):
            # Preserve the unmodified process body and both levels of thread-local state.
            raw = b"namespace llmcpu_slots {\n" + raw[raw.index(b"struct active_rows {"):]
        (tmp/filename).write_bytes(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    with TemporaryDirectory() as td:
        tmp = Path(td)
        extract(parser.parse_args().source, tmp)
        exe = tmp/"scope"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-pthread", "-I", str(tmp), str(HERE/"scope.cpp"), "-o", str(exe)], check=True)
        for mode in (None, "01", "1"):
            env = dict(os.environ)
            env.pop("LLMCPU_SLOT_GAPS", None)
            if mode:
                env["LLMCPU_SLOT_GAPS"] = mode
            subprocess.run([str(exe), "on" if mode == "1" else "off"], env=env, check=True)
            print("Passed v3 scope checks with LLMCPU_SLOT_GAPS", mode or "unset", flush=True)
