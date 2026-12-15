"""Compile a model-free test of the fourgap64 KV probe, view and execution guards."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PINS = {
    "gap_plan.hpp": "0267d69e1ebb71cd5673aec1feeb6ea05146b0cfc78cb6ef6312ca5738986fec",
    "slots.hpp": "134ea87db97b85564988cc3643847d7ccbd4f3f26c76a8ae1d1ef90aac782478",
    "gap_matrix.inc": "409fe72af10372e9ef60c45f65a268aab9b2275a84b0f40a4d33d81739849d3b",
    "slot_context.inc": "bdcfb469afc239c75f7a67cd8cebfeeeb7f5b35b006b176fbff76c5c5ad42a60",
}


def extract(source, tmp):
    for filename, pin in PINS.items():
        raw = (source/"src/desktop"/filename).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Expected fourgap64 "+filename)
        if filename == "slot_context.inc":
            # Preserve the unmodified process body and both levels of thread-local state.
            raw = b"namespace llmcpu_slots {\n" + raw[raw.index(b"bool early_cache("):]
        (tmp/filename).write_bytes(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    with TemporaryDirectory() as td:
        tmp = Path(td)
        extract(parser.parse_args().source, tmp)
        exe = tmp/"scope"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-pthread", "-I", str(tmp), str(HERE/"scope4.cpp"), "-o", str(exe)], check=True)
        for mode in (None, "01", "1"):
            env = dict(os.environ)
            env.pop("LLMCPU_SLOT_GAPS", None)
            if mode:
                env["LLMCPU_SLOT_GAPS"] = mode
            subprocess.run([str(exe), "on" if mode == "1" else "off"], env=env, check=True)
            print("Passed fourgap64 scope and pitch checks with LLMCPU_SLOT_GAPS", mode or "unset", flush=True)
